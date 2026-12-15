"""Digit SFT: exact single-token cross-entropy without projecting every position to the vocabulary.

Each SFT row supervises exactly one token, the digit 0-9 that encodes the row's normalized Elo
score. The standard causal-LM loss would compute full-vocabulary logits for every position of a
long history prompt only to mask all but one of them. ``compute_loss`` below asks the model for
logits at the supervised positions only (``logits_to_keep``) and applies the same
cross-entropy there; ``validate`` checks loss and gradients against Transformers'
``ForCausalLMLoss``. The supervised position is also exactly the position the score stage reads,
so SFT and BPO train the same readout.

Selection is over positions, never over vocabulary entries: the softmax is still over the full
vocabulary. Gradient accumulation must be 1, because the mean over rows is taken per batch.
"""

import torch
import torch.nn.functional as F


def supervised_positions(labels):
    """Return (unique prediction positions, row -> position index, target token per row)."""
    if labels.ndim != 2:
        raise ValueError("expected batched token labels")
    mask = labels.ne(-100)
    if not torch.all(mask.sum(-1) == 1):
        raise ValueError("digit SFT must supervise exactly one token per row")
    positions = mask.long().argmax(-1)
    if torch.any(positions == 0):
        raise ValueError("digit has no preceding prediction position")
    keep, inverse = torch.unique(positions - 1, sorted=True, return_inverse=True)
    return keep, inverse, labels.gather(1, positions[:, None]).squeeze(1)


def selected_loss(logits, inverse, targets):
    row = torch.arange(len(targets), device=logits.device)
    selected = logits[row, inverse.to(logits.device), :].float()
    return F.cross_entropy(selected, targets.to(logits.device)), selected


def install_digit_sft_loss():
    """Replace the SFT trainer loss with the single-digit CE (idempotent)."""
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer

    if getattr(CustomSeq2SeqTrainer.compute_loss, "_subjudge_digit_ce", False):
        return

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        if self.args.gradient_accumulation_steps != 1:
            raise ValueError("digit SFT requires gradient_accumulation_steps=1")
        keep, inverse, targets = supervised_positions(inputs["labels"])
        if not hasattr(self, "_subjudge_digit_ids"):
            ids = [self.processing_class.encode(str(d), add_special_tokens=False) for d in range(10)]
            if any(len(v) != 1 for v in ids):
                raise ValueError("each digit must encode to one token")
            self._subjudge_digit_ids = [v[0] for v in ids]
        if not torch.isin(targets, torch.tensor(self._subjudge_digit_ids, device=targets.device)).all():
            raise ValueError("non-digit SFT target")
        values = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**values, logits_to_keep=keep, use_cache=False)
        loss, logits = selected_loss(outputs.logits, inverse, targets)
        return (loss, {"loss": loss, "logits": logits[:, None, :]}) if return_outputs else loss

    compute_loss._subjudge_digit_ce = True
    CustomSeq2SeqTrainer.compute_loss = compute_loss


def validate(device="cpu"):
    """Loss and gradients must match the full causal-LM loss on a random problem."""
    from transformers.loss.loss_utils import ForCausalLMLoss

    torch.manual_seed(503)
    hidden = torch.randn(4, 23, 16, device=device, requires_grad=True)
    weight = torch.randn(29, 16, device=device, requires_grad=True)
    labels = torch.full((4, 23), -100, device=device, dtype=torch.long)
    labels[torch.arange(4, device=device), torch.tensor([11, 22, 17, 11], device=device)] = (
        torch.tensor([1, 9, 0, 5], device=device)
    )
    reference = ForCausalLMLoss(hidden @ weight.T, labels, vocab_size=29)
    reference.backward()
    gradients = [hidden.grad.clone(), weight.grad.clone()]
    hidden.grad = weight.grad = None
    keep, inverse, targets = supervised_positions(labels)
    actual, _ = selected_loss(hidden[:, keep, :] @ weight.T, inverse, targets)
    actual.backward()
    torch.testing.assert_close(actual, reference, rtol=2e-6, atol=2e-6)
    for a, b in zip((hidden.grad, weight.grad), gradients):
        torch.testing.assert_close(a, b, rtol=3e-5, atol=2e-6)
    return {
        "passed": True,
        "loss_delta": abs(actual.item() - reference.item()),
        "gradient_max_delta": max(
            (a - b).abs().max().item() for a, b in zip((hidden.grad, weight.grad), gradients)
        ),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(validate("cpu")))
