"""Run PluriHarms digit SFT or BPO with LLaMA-Factory.

    torchrun --nproc_per_node 4 -m subjudge.train config.yaml key=value ...

Pass LLaMA-Factory arguments in the YAML file or as ``key=value`` overrides.
The single-digit loss applies only to the SFT stage.
"""

import sys
from pathlib import Path

from omegaconf import OmegaConf


def read_config(argv):
    if not argv or not argv[0].endswith((".yaml", ".yml")):
        raise SystemExit("usage: python -m subjudge.train config.yaml [key=value ...]")
    config = OmegaConf.merge(OmegaConf.load(Path(argv[0]).absolute()), OmegaConf.from_cli(argv[1:]))
    return OmegaConf.to_container(config)


def main(argv=None):
    args = read_config(sys.argv[1:] if argv is None else argv)

    from llamafactory.train.tuner import run_exp

    from .digit_sft import install_digit_sft_loss

    install_digit_sft_loss()
    run_exp(args=args)


if __name__ == "__main__":
    main()
