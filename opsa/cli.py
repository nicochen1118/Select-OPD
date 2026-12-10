"""Command-line entry points for OPSA experiments."""

import argparse
from pathlib import Path


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def ratio(value):
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return number


def model_options(parser, inference=False):
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--revision", help="Prefer an immutable Hugging Face commit")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--min-pixels", type=positive, default=65536)
    parser.add_argument("--max-pixels", type=positive, default=2097152)
    parser.add_argument("--selector", type=Path)
    parser.add_argument("--cdpruner-ratio", type=ratio)
    parser.add_argument("--cdpruner-min", type=positive, default=1)
    if inference:
        parser.add_argument("--lora", type=Path)


def data_options(parser):
    parser.add_argument("--data", type=Path, required=True, help="OPSA JSONL manifest")
    parser.add_argument("--output", type=Path, required=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("convert-lt", help="Convert the verified LT-OPD data release")
    command.add_argument("--parquet", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("train", help="Run a stage or matched objective control")
    model_options(command)
    data_options(command)
    command.add_argument("--stage", type=int, choices=(1, 2), required=True)
    command.add_argument("--joint", action="store_true", help="Optimize selector and LoRA together")
    command.add_argument("--variant", choices=("vis", "fusion", "adaptive"), default="vis")
    command.add_argument("--ratio", type=ratio, default=0.25)
    command.add_argument("--bounds", type=ratio, nargs=2)
    command.add_argument("--objective", choices=("opd", "offline-kd", "sft"), default="opd")
    command.add_argument("--global-batch", type=positive, default=4)
    command.add_argument("--max-new-tokens", type=positive)
    command.add_argument("--jsd-chunk", type=positive, default=32)
    command.add_argument("--limit", type=positive)
    command.add_argument("--save-every", type=positive, default=500)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--resume", action="store_true")
    for name, default in (("predict", 128), ("profile", 32), ("diagnose", 256)):
        command = sub.add_parser(name)
        model_options(command, inference=True)
        data_options(command)
        command.add_argument("--max-new-tokens", type=positive, default=default)
        if name == "profile":
            command.add_argument("--warmup", type=positive, default=2)
            command.add_argument("--repeats", type=positive, default=3)
    command = sub.add_parser("benchmark", help="Generate answers for the nine paper benchmarks")
    model_options(command, inference=True)
    command.add_argument("--upstream", type=Path, required=True)
    command.add_argument("--data-config", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--datasets", nargs="+", choices=(
        "gqa", "mmbench_circular", "mme", "mmmu", "pope", "hrbench4k", "vstar", "textvqa", "ocrbench",
    ))
    command.add_argument("--rank", type=int, default=0)
    command.add_argument("--world-size", type=positive, default=1)
    command = sub.add_parser("score", help="Score a full benchmark split")
    command.add_argument("--upstream", type=Path, required=True)
    command.add_argument("--dataset", required=True, choices=(
        "gqa", "mmbench_circular", "mme", "mmmu", "pope", "hrbench4k", "vstar", "textvqa", "ocrbench",
    ))
    command.add_argument("--predictions", type=Path, required=True)
    command.add_argument("--sources", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command = sub.add_parser("retention", help="Aggregate nine complete benchmark score files")
    command.add_argument("--full", type=Path, required=True)
    command.add_argument("--compressed", type=Path, required=True)

    args = parser.parse_args(argv)
    if hasattr(args, "min_pixels") and args.min_pixels > args.max_pixels:
        parser.error("--min-pixels cannot exceed --max-pixels")
    if getattr(args, "selector", None) and getattr(args, "cdpruner_ratio", None):
        parser.error("Choose either a learned selector or CDPruner")
    if args.command == "convert-lt":
        from .data import convert_lt
        return convert_lt(args)
    if args.command == "train":
        if args.stage == 2 and (args.joint or not (args.selector or args.cdpruner_ratio)):
            parser.error("Stage II requires --selector or --cdpruner-ratio and freezes the selector")
        if args.stage == 1 and (args.selector or args.cdpruner_ratio):
            parser.error("Stage I initializes a new learned selector")
        from .train import train
        return train(args)
    if args.command == "retention":
        from .benchmark import retention
        return retention(args)
    if args.command == "score":
        from .benchmark import score
        return score(args)
    if args.command == "benchmark":
        if not 0 <= args.rank < args.world_size:
            parser.error("Require 0 <= rank < world-size")
        from .benchmark import DATASETS, benchmark
        args.datasets = args.datasets or DATASETS
        return benchmark(args)
    from .evaluate import diagnose, predict, profile
    return {"predict": predict, "profile": profile, "diagnose": diagnose}[args.command](args)


if __name__ == "__main__":
    main()
