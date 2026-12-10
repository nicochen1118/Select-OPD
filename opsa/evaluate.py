"""Inference and latency measurements with shared preprocessing and decoding."""

import json
import statistics
from contextlib import nullcontext
from time import perf_counter

import torch

from .backbone import QwenBackbone
from .baselines import CDPruner
from .train import jsd, load_selector, read_rows


class Runner:
    def __init__(self, model, device, min_pixels, max_pixels, revision, selector=None, lora=None,
                 cdpruner_ratio=None, cdpruner_min=1):
        self.backbone = QwenBackbone.load(model, device, min_pixels, max_pixels, revision)
        self.selector = (CDPruner(cdpruner_ratio, cdpruner_min) if cdpruner_ratio
                         else load_selector(selector, self.backbone) if selector else None)
        self.has_lora = bool(lora)
        if lora:
            self.backbone.load_lora(lora)
        self.device = device

    def prune(self, context):
        if self.selector and len(context.visual):
            indices, offset = [], 0
            for length in context.image_lengths:
                keep, _ = self.selector(context.visual[offset:offset + length], context.query, 0.15)
                indices.append(keep + offset)
                offset += length
            context = context.gather(torch.cat(indices))
        return context

    @torch.no_grad()
    def run(self, prepared, limit, profile=False):
        full = self.backbone.encode(*prepared)
        context = self.prune(full)
        tokens, first = self.backbone.generate(
            context, limit, stop=None if profile else "</answer>", profile=profile,
        )
        return tokens, first, len(full.visual), len(context.visual)

    def decode(self, tokens):
        value = self.backbone.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return value.removeprefix("<answer>").split("</answer>", 1)[0].strip()


def make_runner(args):
    return Runner(args.model, torch.device("cpu" if args.cpu else "cuda"),
                  args.min_pixels, args.max_pixels, args.revision, args.selector, args.lora,
                  args.cdpruner_ratio, args.cdpruner_min)


def predict(args):
    runner = make_runner(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        for row in read_rows(args.data):
            prepared = runner.backbone.prepare(row["image"], row.get("prompt", row["query"]), row["query"],
                                               messages=row.get("messages"),
                                               assistant_prefix=row.get("assistant_prefix", ""))
            tokens, _, total, kept = runner.run(prepared, args.max_new_tokens)
            result = {"id": row["id"], "prediction": runner.decode(tokens),
                      "visual_tokens": total, "kept_tokens": kept}
            target.write(json.dumps(result, ensure_ascii=False) + "\n")


def profile(args):
    runner = make_runner(args)
    if runner.device.type != "cuda":
        raise ValueError("The reported latency protocol requires a CUDA GPU")
    measurements = []
    for row in read_rows(args.data):
        prepared = runner.backbone.prepare(row["image"], row.get("prompt", row["query"]), row["query"],
                                           messages=row.get("messages"),
                                           assistant_prefix=row.get("assistant_prefix", ""))
        for _ in range(args.warmup):
            runner.run(prepared, args.max_new_tokens, profile=True)
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            tokens, first, total, kept = runner.run(prepared, args.max_new_tokens, profile=True)
            torch.cuda.synchronize()
            end = perf_counter()
            measurements.append({
                "id": row["id"], "ttft_ms": (first - start) * 1000, "total_ms": (end - start) * 1000,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "generated": len(tokens),
                "visual_tokens": total, "kept_tokens": kept,
            })
    if not measurements:
        raise ValueError("Profiling requires at least one image/question")
    summary = {key: statistics.mean(row[key] for row in measurements)
               for key in ("ttft_ms", "total_ms", "visual_tokens", "kept_tokens")}
    summary["peak_gib"] = max(row["peak_gib"] for row in measurements)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump({"gpu": torch.cuda.get_device_name(), "mean": summary, "runs": measurements}, target, indent=2)


@torch.no_grad()
def diagnose(args):
    runner = make_runner(args)
    backbone = runner.backbone
    rows = []
    for row in read_rows(args.data):
        prepared = backbone.prepare(
            row["image"], row.get("prompt", row["query"]), row["query"],
            messages=row.get("messages"), assistant_prefix=row.get("assistant_prefix", ""),
        )
        full = backbone.encode(*prepared)
        sparse = runner.prune(full)
        rollout, _ = backbone.generate(sparse, args.max_new_tokens)
        reference = backbone.processor.tokenizer(
            row["answer"], add_special_tokens=False, return_tensors="pt",
        ).input_ids.flatten()[:args.max_new_tokens].to(runner.device)
        if not len(reference):
            raise ValueError("The divergence diagnostic requires a non-empty reference")
        values = {"id": row["id"]}
        for name, answer in (("reference", reference), ("rollout", rollout)):
            disable = backbone.decoder.disable_adapter() if runner.has_lora else nullcontext()
            with disable:
                teacher = backbone.replay(full, answer)
            student = backbone.replay(sparse, answer)
            head = backbone.model.lm_head
            pieces = [jsd(head(t), head(s)) for t, s in zip(teacher.split(32), student.split(32), strict=True)]
            values[name] = torch.cat(pieces).mean().item()
        rows.append(values)
    if not rows:
        raise ValueError("The divergence diagnostic needs at least one row")
    averages = {name: statistics.mean(row[name] for row in rows) for name in ("reference", "rollout")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump({"mean_jsd": averages, "rows": rows}, target, indent=2)
