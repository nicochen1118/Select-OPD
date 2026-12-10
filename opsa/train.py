"""Two-stage OPSA training, with SFT and fixed-reference KD controls."""

import json
import math
import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .backbone import QwenBackbone
from .baselines import CDPruner
from .selector import Denoiser, Selector


def jsd(teacher, student):
    t = teacher.float().log_softmax(dim=-1)
    s = student.float().log_softmax(dim=-1)
    m = torch.logaddexp(t, s) - math.log(2)
    return 0.5 * ((t.exp() * (t - m)).sum(-1) + (s.exp() * (s - m)).sum(-1))


def response_loss(head, student, answer, teacher, chunk_size):
    def loss_piece(s, target, t=None):
        scores = head(s)
        if t is None:
            return F.cross_entropy(scores.float(), target, reduction="sum")
        with torch.no_grad():
            teacher_scores = head(t)
        return jsd(teacher_scores, scores).sum()

    teacher_chunks = (teacher.split(chunk_size) if teacher is not None
                      else [None] * math.ceil(len(answer) / chunk_size))
    return sum(
        checkpoint(loss_piece, s, y, t, use_reentrant=False)
        for s, y, t in zip(student.split(chunk_size), answer.split(chunk_size), teacher_chunks, strict=True)
    ) / len(answer)


def load_selector(path, backbone):
    state = torch.load(path, map_location="cpu", weights_only=True)
    selector = Selector(**state["settings"]).to(backbone.device)
    if selector.settings["hidden_size"] != backbone.hidden_size:
        raise ValueError("Selector hidden width differs from the backbone")
    selector.load_state_dict(state["selector"])
    return selector.eval()


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                images = row["image"]
                if isinstance(images, list):
                    row["image"] = [path.parent / image for image in images]
                else:
                    row["image"] = path.parent / images
                yield row


def save_atomic(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def train(args):
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cpu" if args.cpu else f"cuda:{local_rank}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo" if args.cpu else "nccl")
    try:
        run_training(args, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


def run_training(args, rank, world, device):
    rows = list(read_rows(args.data))
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows or args.global_batch % world or len(rows) % args.global_batch:
        raise ValueError("Data size must divide evenly into global batches, and batches across ranks")
    if not args.resume and (args.output / "last.pt").exists():
        raise ValueError("Output already contains a run. Select another directory or use --resume.")
    steps = len(rows) // args.global_batch
    limit = args.max_new_tokens or (1024 if args.stage == 1 else 256)
    torch.manual_seed(args.seed)
    backbone = QwenBackbone.load(args.model, device, args.min_pixels, args.max_pixels, args.revision)
    tune_selector = args.stage == 1 or args.joint
    tune_lora = args.stage == 2 or args.joint
    if tune_selector:
        selector = Selector(backbone.hidden_size, args.variant, args.ratio, args.bounds).to(device)
        denoiser = Denoiser(backbone.hidden_size).to(device)
        trainables = {"selector": selector, "denoiser": denoiser}
        lr = 3e-5
    else:
        selector = (CDPruner(args.cdpruner_ratio, args.cdpruner_min)
                    if args.cdpruner_ratio else load_selector(args.selector, backbone).requires_grad_(False))
        trainables = {}
        lr = 2e-5
    if tune_lora:
        backbone.add_lora()
    parameters = {
        f"{name}.{key}": parameter
        for name, module in {**trainables, "decoder": backbone.decoder}.items()
        for key, parameter in module.named_parameters() if parameter.requires_grad
    }
    backbone.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    groups = [{"params": [p for n, p in parameters.items() if not n.startswith("decoder.")], "lr": lr},
              {"params": [p for n, p in parameters.items() if n.startswith("decoder.")], "lr": 2e-5}]
    optimizer = torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.999),
                                  eps=1e-6, weight_decay=0.01)
    dual = torch.tensor(0.01, device=device)
    start = 0
    run_config = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items() if key not in {"resume", "output", "command"}
    }
    run_config["world_size"] = world
    if args.resume:
        saved = torch.load(args.output / "last.pt", map_location="cpu", weights_only=True)
        if saved["run"] != run_config:
            raise ValueError("Resume requires the original model, selector, data, and training settings")
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(saved["parameters"][name])
        optimizer.load_state_dict(saved["optimizer"])
        dual.copy_(saved["dual"])
        start = saved["step"]

    adaptive = tune_selector and args.variant == "adaptive"
    for step in range(start, steps):
        temperature = (0.15 + 0.35 * (1 + math.cos(math.pi * step / max(1, steps - 1))) / 2
                       if tune_selector else 0.15)
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(3, device=device)
        offset = step * args.global_batch
        for index in range(offset + rank, offset + args.global_batch, world):
            torch.manual_seed(args.seed + index + 1)
            row = rows[index]
            if isinstance(row["image"], list) and len(row["image"]) != 1:
                raise ValueError("Training requires single-image examples")
            inputs = backbone.prepare(row["image"], row.get("prompt", row["query"]), row["query"],
                                      messages=row.get("messages"), assistant_prefix=row.get("assistant_prefix", ""))
            context = backbone.encode(*inputs)
            with nullcontext() if tune_selector else torch.no_grad():
                keep, gates = selector(context.visual, context.query, temperature, soft=tune_selector)
            sparse = context.gather(keep)
            backbone.decoder.eval()
            if args.objective == "opd":
                answer, _ = backbone.generate(sparse, limit, sample=True)
            else:
                reference = row.get("answer")
                if not reference:
                    raise ValueError(f"{args.objective} requires a reference answer for row {index}")
                ids = backbone.processor.tokenizer(reference, add_special_tokens=False).input_ids
                if not ids:
                    raise ValueError(f"Reference answer tokenizes to an empty sequence at row {index}")
                answer = torch.tensor(ids[:limit], device=device, dtype=torch.long)

            teacher = None
            if args.objective != "sft":
                disable = backbone.decoder.disable_adapter() if tune_lora else nullcontext()
                with torch.no_grad(), disable:
                    teacher = backbone.replay(context, answer)
            student = context.with_surrogate(denoiser, gates) if tune_selector else sparse
            backbone.decoder.train()
            hidden = backbone.replay(student, answer)
            loss = response_loss(backbone.model.lm_head, hidden, answer, teacher, args.jsd_chunk)
            mean_gate = gates.detach().mean() if tune_selector else loss.new_zeros(())
            if adaptive:
                loss = loss + dual * (gates.mean() - args.ratio) + 0.001 * (gates * (1 - gates)).mean()
            (loss / args.global_batch).backward()
            totals += torch.stack((loss.detach(), mean_gate, loss.new_tensor(len(keep) / len(context.visual))))

        for parameter in parameters.values():
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            if world > 1:
                dist.all_reduce(parameter.grad)
        if world > 1:
            dist.all_reduce(totals)
        totals /= args.global_batch
        if adaptive:
            dual.add_(0.05 * (totals[1] - args.ratio)).clamp_min_(0)
        torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()

        processed = (step + 1) * args.global_batch
        if rank == 0:
            print(json.dumps({"step": step + 1, "samples": processed, "loss": totals[0].item(),
                              "hard_retention": totals[2].item(), "dual": dual.item()}), flush=True)
            if (step + 1 == steps
                    or processed // args.save_every > offset // args.save_every):
                args.output.mkdir(parents=True, exist_ok=True)
                run_state = {"run": run_config, "step": step + 1, "optimizer": optimizer.state_dict(),
                             "parameters": {k: p.detach().cpu() for k, p in parameters.items()}, "dual": dual.cpu()}
                if tune_selector:
                    payload = {"settings": selector.settings, "selector": selector.state_dict(),
                               "model": args.model, "revision": args.revision}
                    save_atomic(payload, args.output / "selector.pt")
                if tune_lora:
                    backbone.decoder.save_pretrained(args.output / "lora")
                save_atomic(run_state, args.output / "last.pt")
        if world > 1:
            # Keep all workers on the same optimizer step while rank zero saves.
            dist.barrier()
