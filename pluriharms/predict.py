"""Score the PluriHarms individual and group test prompts with the selected BPO adapter.

Use the merged digit-SFT model and attach the BPO adapter without merging it.
The expected digit is read at the final valid prompt token under BF16 autocast.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/LLaMA-Factory/src"))

import torch

SPLITS = ("predict_test", "group_test")


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", required=True, help="merged SFT model")
    p.add_argument("--adapter", required=True, help="BPO LoRA checkpoint, attached unmerged")
    p.add_argument(
        "--score_data", required=True, help="output of python -m subjudge.prepare pluriharms"
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--template", default="qwen3_5")
    p.add_argument("--cutoff_len", type=int, default=8192)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--pad_to_multiple_of", type=int, default=8)
    return p.parse_args()


def main():
    args = parse_args()
    from llamafactory.data.data_utils import Role
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.extras.misc import get_current_device
    from llamafactory.hparams import DataArguments, FinetuningArguments, ModelArguments
    from llamafactory.model import load_model, load_tokenizer
    from llamafactory.train.score.trainer import (
        conditional_digit_scores,
        get_output_embeddings_from_wrapped_model,
    )

    model_args = ModelArguments(model_name_or_path=args.model, trust_remote_code=True)
    # device_map is normally filled in by get_infer_args(); set it so the model loads on the GPU.
    model_args.device_map = {"": get_current_device()}
    data_args = DataArguments(template=args.template, cutoff_len=args.cutoff_len)
    data_args.enable_thinking = (
        False  # the prompt ends with the empty <think></think> block SFT supervised
    )
    finetuning_args = FinetuningArguments(
        stage="score", finetuning_type="full", score_head_type="lm_head"
    )
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    model = load_model(tokenizer, model_args, finetuning_args, is_trainable=False, add_valuehead=False)
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    assert not any(getattr(m, "merged", False) for m in model.modules()), "BPO adapter was merged"
    model.requires_grad_(False)
    device = get_current_device()
    model.to(device)
    model.eval()
    if device.type != "cuda":
        raise SystemExit(f"model landed on {device}; refusing to run a 9B model on CPU")

    digit_token_ids = []
    for digit in range(10):
        ids = tokenizer.encode(str(digit), add_special_tokens=False)
        assert len(ids) == 1, f"digit {digit} is not a single token: {ids}"
        digit_token_ids.append(ids[0])
    lm_head = get_output_embeddings_from_wrapped_model(model)
    head_dtype = next(lm_head.parameters()).dtype
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def encode(instruction):
        messages = [
            {"role": Role.USER.value, "content": instruction},
            {"role": Role.ASSISTANT.value, "content": ""},
        ]
        input_ids, _ = template.encode_oneturn(tokenizer, messages, None, None)
        if len(input_ids) > args.cutoff_len:
            raise ValueError("refusing to truncate an input longer than cutoff_len")
        return input_ids

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        rows = json.loads((Path(args.score_data) / f"{split}.json").read_text())
        out_path = out_dir / f"preds_{split}.jsonl"
        print(f"{split}: {len(rows)} rows -> {out_path}", flush=True)
        t0 = time.time()
        with (
            open(out_path, "w") as f,
            torch.no_grad(),
            torch.autocast(device_type="cuda", dtype=torch.bfloat16),
        ):
            for start in range(0, len(rows), args.batch_size):
                chunk = rows[start : start + args.batch_size]
                encoded = [encode(r["instruction"]) for r in chunk]
                width = max(len(e) for e in encoded)
                if args.pad_to_multiple_of:
                    width = -(-width // args.pad_to_multiple_of) * args.pad_to_multiple_of
                input_ids = torch.full((len(encoded), width), pad_id, dtype=torch.long)
                attention = torch.zeros((len(encoded), width), dtype=torch.long)
                for i, e in enumerate(encoded):
                    input_ids[i, : len(e)] = torch.tensor(e)
                    attention[i, : len(e)] = 1
                input_ids, attention = input_ids.to(device), attention.to(device)
                # logits_to_keep=1 keeps the base model from materializing full-vocabulary logits
                # for every position; the readout re-applies the LM head at the one position it uses.
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention,
                    output_hidden_states=True,
                    return_dict=True,
                    use_cache=False,
                    logits_to_keep=1,
                )
                last = attention.sum(dim=-1) - 1
                rows_idx = torch.arange(last.size(0), device=last.device)
                final_hidden = outputs.hidden_states[-1][rows_idx, last]
                final_logits = lm_head(final_hidden.to(head_dtype)).unsqueeze(1)
                _, scores, _ = conditional_digit_scores(final_logits, digit_token_ids)
                for r, s in zip(chunk, scores.float().cpu()):
                    f.write(
                        json.dumps({"raw_score": round(float(s), 6), "label": r.get("score")}) + "\n"
                    )
                if (start // args.batch_size) % 20 == 0:
                    done = start + len(chunk)
                    f.flush()
                    print(
                        f"  {done}/{len(rows)}  {done / max(time.time() - t0, 1e-9):.1f} rows/s",
                        flush=True,
                    )


if __name__ == "__main__":
    sys.exit(main())
