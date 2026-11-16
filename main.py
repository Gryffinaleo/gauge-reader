"""Single entry point for dataset export, training, validation, inference and checksum checks."""
from __future__ import annotations

import argparse

from tools import check, dataset, degrade, diagnose, evaluate, inference, synth_assets, training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="gauge-reader: export-labels / train / val / export-weight / infer / verify",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    dataset.add_export_labels_parser(sub)
    synth_assets.add_parser(sub)
    degrade.add_parser(sub)
    training.add_train_parser(sub)
    training.add_val_parser(sub)
    training.add_export_weight_parser(sub)
    inference.add_infer_parser(sub)
    diagnose.add_parser(sub)
    evaluate.add_parser(sub)
    check.add_verify_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
