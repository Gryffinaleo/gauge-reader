from __future__ import annotations

import argparse

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools",
        description="gauge-reader CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    from tools import check, dataset, degrade, evaluate, inference, synth_assets, training

    inference.add_parsers(sub)
    training.add_parsers(sub)
    dataset.add_parsers(sub)
    evaluate.add_parser(sub)
    synth_assets.add_parser(sub)
    degrade.add_parser(sub)
    check.add_parsers(sub)
    return parser

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
