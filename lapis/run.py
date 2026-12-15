"""Train the LAPIS student or score the two evaluation protocols."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .data import Dataset
from .model import (
    ImageLoaderCache,
    Qwen9BBPOScorer,
    exact_chunked_step,
    sample_bpo_batch,
)
from .prefix import cached_predictor

NEUTRAL = "Age: 35, Gender: Unspecified, Art background: General viewer"


def train(model, ds, cache, work, batch):
    ds.use_teacher()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    rng = np.random.default_rng(20261223)
    for stage, steps, lr in [("sft", 300, 0.0002), ("bpo", 600, 0.0001)]:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr / 10)
        for step in range(1, steps + 1):
            examples, labels, digits = sample_bpo_batch(ds, rng)
            opt.zero_grad(set_to_none=True)
            loss, _, _ = exact_chunked_step(
                model, ds, cache, examples, labels, digits, stage, micro_bs=batch
            )
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            if step % 50 == 0:
                print(stage, step, loss, flush=True)
        torch.save(
            {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad},
            work / (stage + ".pt"),
        )


@torch.inference_mode()
def predict(model, ds, cache, work, batch):
    state = torch.load(work / "bpo.pt", map_location="cpu", weights_only=True)
    if set(state) != {k for k, v in model.named_parameters() if v.requires_grad}:
        raise ValueError("Adapter keys differ")
    model.load_state_dict(state, strict=False)
    model.eval()
    original = ds.personas[0]
    ds.personas[0] = NEUTRAL
    hidden = []
    for start in range(0, len(ds.paths), batch):
        examples = [(0, None, i) for i in range(start, min(start + batch, len(ds.paths)))]
        model.forward_examples(ds, cache, examples)
        hidden.append(model._last_h[:, -1].half().cpu().numpy())
    ds.personas[0] = original
    np.save(work / "hidden.npy", np.concatenate(hidden))
    cached = cached_predictor(model, ds, cache, batch)
    for protocol in ("rny", "giaa"):
        for k in (10, 100):
            for split in ("dev", "test"):
                episodes = list(ds.episodes(protocol, k, split))
                queries = np.concatenate([q for _, _, q in episodes])
                support = np.stack([s for _, s, _ in episodes])
                if protocol == "giaa":
                    output = [cached(u, s, q) for u, s, q in episodes]
                else:
                    examples = [(u, s, int(ds.i[i])) for u, s, q in episodes for i in q]
                    output = []
                    for start in range(0, len(examples), batch):
                        logits, _ = model.forward_examples(ds, cache, examples[start : start + batch])
                        value = (logits.softmax(-1) * torch.arange(10, device="cuda")).sum(-1)
                        output.append(value.double().cpu().numpy())
                direct = np.concatenate(output) * (100 / 9)
                np.savez(
                    work / f"{protocol}_{k}_{split}.npz", support=support, query=queries, direct=direct
                )
                print(protocol, k, split, len(direct), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "predict"])
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--batch", type=int)
    args = p.parse_args()
    if args.batch is not None and args.batch < 1:
        p.error("Batch size must be positive")
    ds = Dataset(args.source, args.work)
    images = ImageLoaderCache(args.source, ds.paths)
    torch.manual_seed(20261123)
    model = Qwen9BBPOScorer(args.model)
    if args.stage == "train":
        train(model, ds, images, args.work, args.batch or 16)
    else:
        predict(model, ds, images, args.work, args.batch or 32)
