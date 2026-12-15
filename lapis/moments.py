"""Extract mean and population standard deviation of Qwen visual tokens."""

import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, Qwen2VLImageProcessor


def build_vision_tower(model_dir):
    base = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16)
    return base.model.visual.cuda().eval()


def load_ordered_paths(lapis_dir):
    paths = []
    for sp in ("train", "validation", "test"):
        with open(os.path.join(lapis_dir, "giaa", f"{sp}.csv"), newline="") as f:
            for row in csv.DictReader(f):
                paths.append(row["path"])
    paths = sorted(set(paths))
    assert len(paths) == 11723, len(paths)
    return paths


@torch.inference_mode()
def run_worker(args):
    paths = load_ordered_paths(args.lapis_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    (args.out_dir / "paths.txt").write_text("\n".join(paths) + "\n")

    sub_idx = list(range(len(paths)))
    vis = build_vision_tower(args.model_dir)
    proc = Qwen2VLImageProcessor.from_pretrained(args.model_dir)
    proc.min_pixels = 32 * 32 * 16
    proc.max_pixels = args.max_pixels
    proc.size = {"shortest_edge": 32 * 32 * 16, "longest_edge": args.max_pixels}
    merge = vis.config.spatial_merge_size

    means = np.zeros((len(sub_idx), 4096), dtype=np.float16)
    stds = np.zeros((len(sub_idx), 4096), dtype=np.float16)

    img_root = os.path.join(args.lapis_dir, "images")
    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=6)

    def open_rgb(rel_p):
        return Image.open(os.path.join(img_root, rel_p)).convert("RGB")

    bs = args.batch
    for start in range(0, len(sub_idx), bs):
        batch_i = sub_idx[start : start + bs]
        imgs = list(pool.map(open_rgb, [paths[i] for i in batch_i]))
        enc = proc(images=imgs, return_tensors="pt")
        pv = enc["pixel_values"].to("cuda", dtype=torch.bfloat16)
        thw = enc["image_grid_thw"].to("cuda")
        out = vis(pv, grid_thw=thw)
        # out.pooler_output (or out if tensor) holds post-merger 4096-D visual tokens
        tokens = out.pooler_output if hasattr(out, "pooler_output") else out
        counts = [(int(t[0] * t[1] * t[2]) // (merge * merge)) for t in thw.cpu()]
        chunks = (
            [c.float() for c in tokens]
            if isinstance(tokens, (list, tuple))
            else list(torch.split(tokens.float(), counts, dim=0))
        )
        for j, ch in enumerate(chunks):
            means[start + j] = ch.mean(dim=0).cpu().numpy().astype(np.float16)
            stds[start + j] = ch.std(dim=0, unbiased=False).cpu().numpy().astype(np.float16)
        if (start // bs) % 15 == 0 or start + bs >= len(sub_idx):
            print(
                f"{min(len(sub_idx), start + bs)}/{len(sub_idx)} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    pool.shutdown()
    np.savez(os.path.join(args.out_dir, "moments.npz"), means=means, stds=stds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", dest="lapis_dir", type=Path, required=True)
    parser.add_argument("--work", dest="out_dir", type=Path, required=True)
    parser.add_argument("--model", dest="model_dir", required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.set_defaults(max_pixels=200704)
    run_worker(parser.parse_args())
