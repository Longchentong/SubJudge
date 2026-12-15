"""Merge a LoRA adapter into its base model with LLaMA-Factory's exporter.

    python -m subjudge.merge config.yaml model_name_or_path=BASE adapter_name_or_path=ADAPTER export_dir=OUT

Used between the two training stages: the digit-SFT adapter is merged into the base model and
the score stage (BPO) trains a fresh adapter on top of that merged model.
"""

import sys

from .train import read_config


def main(argv=None):
    from llamafactory.train.tuner import export_model

    export_model(read_config(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    main()
