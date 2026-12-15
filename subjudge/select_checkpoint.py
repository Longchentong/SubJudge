"""Select the PluriHarms BPO checkpoint by validation accuracy.

    python -m subjudge.select_checkpoint --lora-dir OUT/bpo --output-json OUT/selection.json

Every ``eval_accuracy`` record in ``trainer_state.json`` is a candidate. The accuracy rule ranks by
highest accuracy, then lowest loss, then the earliest step, and prints the chosen checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


def finite_number(value: Any, field: str, index: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"log_history[{index}].{field} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"log_history[{index}].{field} must be finite")
    return result


def positive_step(value: Any, index: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"log_history[{index}].step must be an integer")
    result = int(value)
    if float(value) != result or result <= 0:
        raise ValueError(f"log_history[{index}].step must be a positive integer")
    return result


def load_candidates(lora_dir: Path) -> list[dict[str, Any]]:
    state_path = lora_dir / "trainer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    history = state.get("log_history")
    if not isinstance(history, list):
        raise ValueError(f"{state_path} does not contain a log_history list")

    candidates = []
    for index, record in enumerate(history):
        if not isinstance(record, dict) or "eval_accuracy" not in record:
            continue
        missing = [name for name in ("step", "epoch", "eval_loss") if name not in record]
        if missing:
            raise ValueError(f"log_history[{index}] is missing required field(s): {', '.join(missing)}")
        step = positive_step(record["step"], index)
        candidates.append(
            {
                "checkpoint": str((lora_dir / f"checkpoint-{step}").resolve()),
                "step": step,
                "epoch": finite_number(record["epoch"], "epoch", index),
                "eval_accuracy": finite_number(record["eval_accuracy"], "eval_accuracy", index),
                "eval_loss": finite_number(record["eval_loss"], "eval_loss", index),
            }
        )
    if not candidates:
        raise ValueError(f"No eval_accuracy records found in {state_path}")
    return candidates


def validate_checkpoint(path: Path) -> None:
    if not any((path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        raise FileNotFoundError(f"Selected checkpoint has no BPO adapter in {path}")


def write_json_atomically(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def select_checkpoint(lora_dir: Path, output_json: Path) -> Path:
    candidates = load_candidates(lora_dir.expanduser().resolve())
    candidates.sort(key=lambda row: (-row["eval_accuracy"], row["eval_loss"], row["step"]))
    rule = ["highest eval_accuracy", "lowest eval_loss", "earliest step"]
    selected = candidates[0]
    checkpoint = Path(selected["checkpoint"])
    validate_checkpoint(checkpoint)
    write_json_atomically(
        output_json.expanduser().resolve(),
        {
            "primary": "accuracy",
            "selection_rule": rule,
            "selected_checkpoint": str(checkpoint),
            **{key: selected[key] for key in ("step", "epoch", "eval_accuracy", "eval_loss")},
            "candidates": candidates,
        },
    )
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    try:
        selected = select_checkpoint(args.lora_dir, args.output_json)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(selected)


if __name__ == "__main__":
    main()
