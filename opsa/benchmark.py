"""Run OPSA against the pinned LT-OPD benchmark loaders and scorers."""

import json
import copy
import logging
import os
import re
import string
import sys
from collections import defaultdict
from pathlib import Path

from .evaluate import make_runner

DATASETS = ("gqa", "mmbench_circular", "mme", "mmmu", "pope",
            "hrbench4k", "vstar", "textvqa", "ocrbench")


def benchmark(args):
    sys.path.insert(0, str((args.upstream / "src").resolve()))
    from evaluation.data import public_row, row_messages, rows_for
    from evaluation.infer import PROTOCOLS, atomic_json, mme_rows
    from evaluation.mme import runtime_route_query
    from evaluation.runtime import build_route_query

    manifest = json.loads(args.data_config.read_text(encoding="utf-8"))
    runner = make_runner(args)
    for dataset in args.datasets:
        config = {key: str((args.data_config.parent / value).resolve())
                  for key, value in manifest[dataset].items()}
        settings = PROTOCOLS[dataset]
        output = args.output / dataset / f"rank{args.rank}"
        stamp = output / "config.json"
        identity = {key: str(value.resolve()) if isinstance(value, Path) else value
                    for key, value in vars(args).items() if key not in {"datasets", "output", "command"}}
        identity.update(dataset=dataset, data=config, settings=settings)
        if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"Evaluation settings changed for {output}")
        atomic_json(stamp, identity)
        rows = (mme_rows(config, args.rank, args.world_size) if dataset == "mme"
                else rows_for(dataset, config, rank=args.rank, world_size=args.world_size))
        count = 0
        for row in rows:
            count += 1
            index = row["source_index"]
            target = output / f"{index:06d}.json"
            public = public_row(row)
            if target.exists():
                if json.loads(target.read_text(encoding="utf-8"))["row"] != public:
                    raise ValueError(f"Dataset changed for {target}")
                continue
            messages, _ = row_messages(row)
            images = row["images"] if "images" in row else [row["image"]]
            query = (runtime_route_query(row["question"]) if dataset == "mme"
                     else build_route_query(row["prompt"]))["canonical_text"]
            query = re.sub(r"<image(?:\s+\d+)?>", "", query, flags=re.I).strip()
            prepared = runner.backbone.prepare(images, row["prompt"], query, messages=messages)
            tokens, _, total, kept = runner.run(prepared, settings["official_max_new_tokens"])
            prediction = runner.decode(tokens)
            for terminator in settings["until"]:
                prediction = prediction.split(terminator, 1)[0].strip()
            options = row.get("options")
            if isinstance(options, dict):
                leading = re.match(r"^\(?([A-Z])(?:[).:\s]|$)", prediction)
                if leading and leading[1] in options:
                    prediction = leading[1]
            atomic_json(target, {"dataset": dataset, "source_index": index, "uid": row["uid"],
                                 "row": public, "response": {"pred": prediction},
                                 "visual_tokens": total, "kept_tokens": kept})
        if dataset != "mme":
            expected = len(range(args.rank, settings["expected_count"], args.world_size))
            if count != expected:
                raise ValueError(f"{dataset}: expected {expected} rows, received {count}")
        print(json.dumps({"dataset": dataset, "rank": args.rank, "predictions": count}), flush=True)


def retention(args):
    def raw(path, name):
        item = json.loads((path / f"{name}.json").read_text(encoding="utf-8"))
        value = item.get("score")
        if item.get("dataset") != name or item.get("state") != "complete" or value is None:
            raise ValueError(f"Incomplete or wrong score file for {name} in {path}")
        return float(value), item["unit"]

    ratios = {}
    for name in DATASETS:
        dense, unit = raw(args.full, name)
        sparse, sparse_unit = raw(args.compressed, name)
        if dense <= 0 or unit != sparse_unit:
            raise ValueError(f"Undefined retention for {name}")
        ratios[name] = 100 * sparse / dense
    result = {"retention_percent": sum(ratios.values()) / len(ratios),
              "per_benchmark_percent": ratios}
    print(json.dumps(result, indent=2, allow_nan=False))


def score(args):
    sys.path.insert(0, str((args.upstream / "src").resolve()))
    from evaluation import score as upstream

    rows = upstream.load_records(args.predictions, args.dataset)
    scorers = {
        "mmmu": upstream.score_mmmu, "gqa": upstream.score_gqa,
        "textvqa": upstream.score_textvqa, "pope": upstream.score_pope,
        "ocrbench": upstream.score_ocrbench, "mme": upstream.score_mme,
    }
    if args.dataset in scorers:
        result = scorers[args.dataset](rows, args.sources)
    else:
        result = upstream.score_mcq(rows, args.dataset, args.sources)
        if result.get("state") == "pending_judge":
            result = score_without_judge(rows, args.dataset, args.sources, upstream)
    payload = {"dataset": args.dataset, "count": len(rows), "state": "complete", **result}
    from evaluation.infer import atomic_json
    atomic_json(args.output, payload)
    print(json.dumps(payload, allow_nan=False))


def score_without_judge(rows, dataset, sources, upstream):
    """Use pinned matchers and count unparseable responses as misses."""
    import numpy as np
    import pandas as pd

    logger = logging.getLogger("opsa.score")
    namespace = dict(np=np, pd=pd, re=re, os=os, cp=copy, string=string,
                     defaultdict=defaultdict, logger=logger, eval_logger=logger,
                     get_logger=lambda *args: logger)
    upstream.definitions(sources / "matching.py", ["can_infer_option", "can_infer_text", "can_infer"],
                         namespace, ["_VERBOSE_ANSWER_RE"])
    frame = upstream.choice_frame(rows)
    if dataset == "hrbench4k":
        upstream.definitions(sources / "hrbench.py", ["hrbench_score", "report_acc_hrbench"], namespace)
        predictions = [
            namespace["can_infer"](row["prediction"], {
                name: row[name] for name in string.ascii_uppercase if name in row and not pd.isna(row[name])
            }) for _, row in frame.iterrows()
        ]
        frame["hit"] = [int(prediction == gold) for prediction, gold in zip(predictions, frame["GT"], strict=True)]
        table = namespace["report_acc_hrbench"](frame)
        value = table[(table["cycle"] == "Average") & (table["type"] == "all")]["accuracy"].iloc[0]
        failures = sum(not prediction for prediction in predictions)
    else:
        upstream.definitions(sources / "multiple_choice.py",
                             ["build_choices", "prefetch_answer", "prefetch_circular_group", "report_acc"],
                             namespace, ["MMB_abbrs"])
        frame["g_index"] = frame["index"] % 1000000
        main = frame[frame["index"] == frame["g_index"]].copy()
        outcomes = [
            namespace["prefetch_circular_group"](frame[frame["g_index"] == index], verbose=False)
            for index in main["index"]
        ]
        main["hit"] = [int(result["hit"]) if result is not None else 0 for result in outcomes]
        value = namespace["report_acc"](main)["Overall"].iloc[0]
        failures = sum(result is None for result in outcomes)
    return {"score": float(value) * 100, "unit": "percent", "parse_failures": failures,
            "unparseable_policy": "count as incorrect"}
