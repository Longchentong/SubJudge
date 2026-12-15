"""A 50-example profile compressed with two trainable mean-token projections."""

from __future__ import annotations

import inspect
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from .data import Dataset


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scale = alpha / float(r)
        dev, dt = base.weight.device, torch.bfloat16
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        lx = x.to(self.lora_A.dtype)
        delta = (lx @ self.lora_A.T @ self.lora_B.T) * self.scale
        return y + delta.to(y.dtype)


def inject_lora(root: nn.Module, target_suffixes, r: int = 16, alpha: float = 32.0):
    replaced = 0
    for name, module in list(root.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(full.endswith(sfx) for sfx in target_suffixes):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha))
                replaced += 1
    return replaced


class ResidualProjector(nn.Module):
    """Zero-initialized residual bottleneck 4096 -> 512 -> 4096 so step-0 output equals exact post-merger mean."""

    def __init__(self, d: int = 4096, bottleneck: int = 512):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, bottleneck)
        self.fc2 = nn.Linear(bottleneck, d)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, mean: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(self.ln(mean.float())))
        return (mean.float() + self.fc2(h)).to(torch.bfloat16)


class HistoryCompressor(nn.Module):
    """Project the patch mean to two tokens for each rated artwork."""

    def __init__(self):
        super().__init__()
        self.p1 = ResidualProjector(4096, 512)
        self.p2 = ResidualProjector(4096, 512)

    def forward(self, means: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.p1(means), self.p2(means)], dim=1)


class ImageLoaderCache:
    def __init__(self, lapis_dir: str, paths):
        self.img_root = os.path.join(lapis_dir, "images")
        self.paths = paths

    def get_native(self, img_idx: int) -> Image.Image:
        return Image.open(os.path.join(self.img_root, self.paths[img_idx])).convert("RGB")


class Qwen9BBPOScorer(nn.Module):
    def __init__(self, model_dir: str):
        super().__init__()
        self.proc = AutoProcessor.from_pretrained(model_dir)
        self.proc.tokenizer.padding_side = "left"
        self.proc.image_processor.min_pixels = 32 * 32 * 4
        self.proc.image_processor.max_pixels = 200704
        self.proc.image_processor.size = {"shortest_edge": 32 * 32 * 4, "longest_edge": 200704}

        self.vlm = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16).to(
            "cuda"
        )
        for p in self.vlm.parameters():
            p.requires_grad_(False)

        # Inject LM LoRA across all 32 layers (both linear_attn, self_attn, and mlp)
        lm_sfx = (
            "in_proj_qkv",
            "in_proj_z",
            "out_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        )
        inject_lora(self.vlm.model.language_model, lm_sfx, r=16, alpha=32.0)

        self.vlm.model.language_model.gradient_checkpointing_enable()
        self.compressor = HistoryCompressor().to("cuda")
        tok = self.proc.tokenizer
        self.digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
        assert len(set(self.digit_ids)) == 10
        self.img_pad_id = self.vlm.config.image_token_id
        self.vis_start_str = "<|vision_start|>"
        self.vis_pad_str = "<|image_pad|>"
        self.vis_end_str = "<|vision_end|>"

        # Float32 digit projection head weights (frozen LM head rows)
        head_w = self.vlm.get_output_embeddings().weight[self.digit_ids].detach().float().to("cuda")
        self.register_buffer("digit_w32", head_w)
        self._last_h = None
        self.vlm.get_output_embeddings().register_forward_pre_hook(
            lambda mod, inp: setattr(self, "_last_h", inp[0])
        )

    def encode_images_to_tokens(self, pil_images):
        """Encode list of PIL images through model.visual -> (list of (L_i, 4096) bf16, list of (3,) thw)."""
        if not pil_images:
            return [], []
        enc = self.proc.image_processor(images=pil_images, return_tensors="pt")
        pv = enc["pixel_values"].to("cuda", dtype=torch.bfloat16)
        thw = enc["image_grid_thw"].to("cuda")
        thw_cpu = [t.clone() for t in enc["image_grid_thw"]]
        merge = self.vlm.model.visual.config.spatial_merge_size
        counts = [(int(t[0] * t[1] * t[2]) // (merge * merge)) for t in thw_cpu]
        with torch.no_grad():
            out = self.vlm.model.visual(pv, grid_thw=thw)
        toks = out.pooler_output if hasattr(out, "pooler_output") else out
        # NOTE: in transformers 5.17 Qwen3_5VisionModel, out.pooler_output can be a tuple/list or concatenated tensor
        if isinstance(toks, (list, tuple)):
            chunks = list(toks)
        else:
            chunks = list(torch.split(toks, counts, dim=0))
        return chunks, thw_cpu

    def forward_examples(self, dataset: Dataset, img_cache: ImageLoaderCache, examples):
        """examples: list of (rater_k, history_row_array_or_None, target_img_idx).
        Returns digit_logits32: (B, 10) float32, total_seq_tokens_avg: float.
        """
        B = len(examples)

        # 1. Deduplicate and encode all live PIL images needed in this microbatch
        unique_targets = []
        target_map = {}
        for _, _, im in examples:
            if im not in target_map:
                target_map[im] = len(unique_targets)
                unique_targets.append(img_cache.get_native(im))
        target_tok_list, target_thw_list = self.encode_images_to_tokens(unique_targets)
        offsets = []
        history_images = []
        for _, h_rows, _ in examples:
            offsets.append(len(history_images))
            if h_rows is not None:
                history_images.extend(dataset.i[h_rows])
        if history_images:
            means = torch.from_numpy(dataset.exact_mean[history_images].astype(np.float32)).to("cuda")
            twotok_all = self.compressor(means)

        texts = []
        per_sample_vis_tensors = []
        all_thw_rows = []
        twotok_thw = torch.tensor([1, 2, 4], dtype=torch.long)  # (2//2)*(4//2) = 1x2 = 2 merged tokens
        for ex_idx, (k, h_rows, t_im) in enumerate(examples):
            t_im = int(t_im)
            vis_chunks = []
            lines = [f"Viewer background: {dataset.personas[k]}"]
            if h_rows is not None and len(h_rows) > 0:
                lines.append("Viewer's prior artwork ratings (0 to 9 scale):")
                p0 = offsets[ex_idx]
                for offset, r_id in enumerate(h_rows):
                    dig = int(min(9, max(0, math.floor(9.0 * float(dataset.y[r_id]) / 100.0 + 0.5))))
                    vt = twotok_all[p0 + offset]  # (2, 4096)
                    vis_chunks.append(vt)
                    all_thw_rows.append(twotok_thw)
                    vstr = self.vis_start_str + (self.vis_pad_str * 2) + self.vis_end_str
                    lines.append(f"{offset + 1}. [Score {dig}/9] {vstr}")
            vt_t = target_tok_list[target_map[t_im]]
            vis_chunks.append(vt_t)
            all_thw_rows.append(target_thw_list[target_map[t_im]])
            vstr_t = self.vis_start_str + (self.vis_pad_str * vt_t.shape[0]) + self.vis_end_str
            lines.append(f"\nTarget artwork: {vstr_t}")
            lines.append(
                "Predict this viewer's rating for the target artwork as a single integer from 0 to 9."
            )
            user_msg = "\n".join(lines)
            chat = self.proc.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": user_msg}]}],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            texts.append(chat + "Score (0-9): ")
            per_sample_vis_tensors.append(torch.cat(vis_chunks, dim=0) if vis_chunks else None)

        tok_enc = self.proc.tokenizer(texts, return_tensors="pt", padding=True)
        input_ids = tok_enc["input_ids"].to("cuda")
        attn_mask = tok_enc["attention_mask"].to("cuda")

        embed_tokens = self.vlm.model.get_input_embeddings()
        inputs_embeds = embed_tokens(input_ids).clone()

        # Scatter visual embeddings into <|image_pad|> slots per row
        for b_i in range(B):
            vt = per_sample_vis_tensors[b_i]
            if vt is not None:
                mask_i = input_ids[b_i] == self.img_pad_id
                n_slots = int(mask_i.sum().item())
                assert n_slots == vt.shape[0], f"slot mismatch {n_slots} vs {vt.shape[0]}"
                inputs_embeds[b_i, mask_i] = vt.to(inputs_embeds.dtype)

        if all_thw_rows:
            image_grid_thw = torch.stack(all_thw_rows, dim=0).to("cuda")
            mm_token_type_ids = (input_ids == self.img_pad_id).int()
            kwargs = {}
            if "mm_token_type_ids" in inspect.signature(self.vlm.model.get_rope_index).parameters:
                kwargs["mm_token_type_ids"] = mm_token_type_ids
            position_ids, _ = self.vlm.model.get_rope_index(
                input_ids, image_grid_thw=image_grid_thw, attention_mask=attn_mask, **kwargs
            )
        else:
            pos_1d = attn_mask.long().cumsum(-1) - 1
            pos_1d = pos_1d.masked_fill(attn_mask == 0, 0)
            position_ids = pos_1d.unsqueeze(0).expand(3, -1, -1).contiguous()

        _ = self.vlm(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attn_mask,
            use_cache=False,
            logits_to_keep=1,
        )
        h_last = self._last_h[:, -1, :].float()  # (B, 4096) float32
        digit_logits = h_last @ self.digit_w32.T  # (B, 10) float32
        avg_toks = float(attn_mask.sum().item()) / float(B)
        return digit_logits, avg_toks


def sample_bpo_batch(
    dataset: Dataset, rng: np.random.Generator, B_raters: int = 4, Q_per_rater: int = 4
):
    """Sample 4 train raters x 4 GIAA-train query paintings (including co-rated paintings for cross-person pairs),
    holding all 4 query paintings strictly disjoint from each rater's K history items.
    """
    K = 50
    eligible = [
        int(k) for k in dataset.train_r if len(dataset.train_rows(int(k))) >= K + Q_per_rater + 4
    ]

    # Pick a shared painting rated by >=2 eligible raters 75% of the time to enrich cross-person pairs in batch
    chosen_raters = []
    anchor_img = None
    if dataset.shared_train_imgs and rng.random() < 0.75:
        for _ in range(10):
            cand_im = int(rng.choice(dataset.shared_train_imgs))
            r_list = [rk for rk, _ in dataset.train_img_to_raters[cand_im] if rk in set(eligible)]
            if len(r_list) >= 2:
                anchor_img = cand_im
                pick_n = min(len(r_list), B_raters)
                chosen_raters = list(rng.choice(r_list, pick_n, replace=False))
                break
    while len(chosen_raters) < B_raters:
        rk = int(rng.choice(eligible))
        if rk not in chosen_raters:
            chosen_raters.append(rk)

    examples = []
    targets_t = []
    targets_q = []
    for rk in chosen_raters:
        trows = dataset.train_rows(rk)
        row_by_img = {int(dataset.i[r]): int(r) for r in trows}
        q_rows = []
        if anchor_img is not None and anchor_img in row_by_img:
            q_rows.append(row_by_img[anchor_img])
        rem_rows = [int(r) for r in trows if int(r) not in set(q_rows)]
        extra = list(rng.choice(rem_rows, Q_per_rater - len(q_rows), replace=False))
        q_rows.extend(extra)
        q_imgs = [int(dataset.i[r]) for r in q_rows]

        h_rows = dataset.select_history_rows(rk, K, rng=rng, exclude_imgs=q_imgs)
        for qr in q_rows:
            yv = float(dataset.y[qr])
            t_val = 9.0 * min(1.0, max(0.0, yv / 100.0))
            q_dig = int(min(9, max(0, math.floor(t_val + 0.5))))
            examples.append((rk, h_rows, int(dataset.i[qr])))
            targets_t.append(t_val)
            targets_q.append(q_dig)

    return (
        examples,
        torch.tensor(targets_t, device="cuda", dtype=torch.float32),
        torch.tensor(targets_q, device="cuda", dtype=torch.long),
    )


def compute_bpo_loss_from_scores(s_centered, t_targets, beta=1.0, lam=0.01):
    diff = t_targets[:, None] - t_targets[None, :]
    mask = diff > 0.45
    loss = -F.logsigmoid(beta * (s_centered[:, None] - s_centered[None, :]))
    return (mask * loss).sum() / mask.sum().clamp_min(1) + lam * s_centered.square().mean(), int(
        mask.sum()
    )


def exact_chunked_step(
    model: Qwen9BBPOScorer,
    dataset: Dataset,
    img_cache: ImageLoaderCache,
    examples,
    targets_t: torch.Tensor,
    targets_q: torch.Tensor,
    stage: str,
    micro_bs: int = 4,
):
    """Compute the 16-example objective in one or more microbatches."""
    B = len(examples)
    digits_arange = torch.arange(10, device="cuda", dtype=torch.float32)

    if stage == "sft":
        total_loss = 0.0
        toks_sum = 0.0
        for start in range(0, B, micro_bs):
            sub_ex = examples[start : start + micro_bs]
            sub_q = targets_q[start : start + micro_bs]
            logits, avg_toks = model.forward_examples(dataset, img_cache, sub_ex)
            loss = F.cross_entropy(logits, sub_q) * (len(sub_ex) / float(B))
            loss.backward()
            total_loss += float(loss.item())
            toks_sum += avg_toks * len(sub_ex)
        return total_loss, toks_sum / B, 0

    if micro_bs >= B:
        # Stage 2 in one forward pass over all B objects (same objective and gradient as the two-pass path)
        logits, avg_toks = model.forward_examples(dataset, img_cache, examples)
        pi = F.softmax(logits, dim=-1)
        s_hat = (pi * digits_arange).sum(dim=-1)
        loss, pairs = compute_bpo_loss_from_scores(s_hat - 4.5, targets_t)
        loss.backward()
        return float(loss.item()), avg_toks, pairs
    # Stage 2 BPO: Two-pass exact detached-score gradient (fallback when B does not fit in one micro-batch)
    # Pass 1 (no grad): compute all B continuous scores s_i = sum_k k pi_{i,k} - 4.5
    s_list = []
    toks_sum = 0.0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for start in range(0, B, micro_bs):
            sub_ex = examples[start : start + micro_bs]
            logits, avg_toks = model.forward_examples(dataset, img_cache, sub_ex)
            pi = F.softmax(logits, dim=-1)
            s_hat = (pi * digits_arange).sum(dim=-1) - 4.5
            s_list.append(s_hat)
            toks_sum += avg_toks * len(sub_ex)
    if was_training:
        model.train()

    s_det = torch.cat(s_list, dim=0).detach().requires_grad_(True)
    bpo_loss, n_pairs = compute_bpo_loss_from_scores(s_det, targets_t, beta=1.0, lam=0.01)
    bpo_loss.backward()
    grad_s = s_det.grad.detach()  # exact d L_BPO / d s_i for all i=1..B!

    # Pass 2 (with grad, microbatched): backprop sum_{i in chunk} grad_s[i] * s_i
    for start in range(0, B, micro_bs):
        sub_ex = examples[start : start + micro_bs]
        g_chunk = grad_s[start : start + micro_bs]
        if g_chunk.abs().max().item() == 0.0:
            continue
        logits, _ = model.forward_examples(dataset, img_cache, sub_ex)
        pi = F.softmax(logits, dim=-1)
        s_chunk = (pi * digits_arange).sum(dim=-1) - 4.5
        surrogate = (g_chunk * s_chunk).sum()
        surrogate.backward()
    return float(bpo_loss.item()), toks_sum / B, n_pairs
