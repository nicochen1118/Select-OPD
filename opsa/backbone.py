"""Qwen3-VL prefill, packed visual positions, cached rollout, and replay."""

from dataclasses import dataclass
from time import perf_counter

import torch
from PIL import Image
from torch import nn
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor


@dataclass
class Context:
    embeddings: torch.Tensor
    positions: torch.Tensor
    visual_mask: torch.Tensor
    visual: torch.Tensor
    levels: tuple
    query: torch.Tensor
    image_lengths: tuple = ()

    def gather(self, keep):
        retain = ~self.visual_mask.flatten()
        visual_positions = self.visual_mask.flatten().nonzero().flatten()
        retain[visual_positions[keep]] = True
        return Context(
            self.embeddings[:, retain], self.positions[..., retain], self.visual_mask[:, retain],
            self.visual[keep], tuple(level[keep] for level in self.levels), self.query,
        )

    def with_surrogate(self, denoiser, gates):
        visual = denoiser(self.visual, gates)
        embeds = self.embeddings.clone()
        embeds[self.visual_mask] = visual
        return Context(
            embeds, self.positions, self.visual_mask, visual,
            tuple(denoiser(level, gates) for level in self.levels), self.query, self.image_lengths,
        )


class QwenBackbone(nn.Module):
    def __init__(self, model, processor):
        super().__init__()
        self.model, self.processor = model, processor
        self.hidden_size = model.config.text_config.hidden_size
        self.model.requires_grad_(False).eval()

    @classmethod
    def load(cls, path, device, min_pixels=65536, max_pixels=2097152, revision=None):
        config = AutoConfig.from_pretrained(path, revision=revision)
        if config.model_type not in {"qwen3_vl", "internvl"}:
            raise ValueError(f"Unsupported backbone: {config.model_type}")
        processor = AutoProcessor.from_pretrained(path, revision=revision)
        if config.model_type == "qwen3_vl":
            processor.image_processor.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
        model = AutoModelForImageTextToText.from_pretrained(
            path, config=config, revision=revision,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="sdpa",
        ).to(device)
        wrapper = InternVLBackbone if config.model_type == "internvl" else cls
        return wrapper(model, processor)

    @property
    def device(self):
        return self.model.device

    @property
    def decoder(self):
        return self.model.model.language_model

    def add_lora(self):
        from peft import LoraConfig, get_peft_model

        self.model.model.language_model = get_peft_model(
            self.decoder,
            LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0,
                target_modules=[
                    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
                ],
            ),
        )

    def load_lora(self, path):
        from peft import PeftModel

        self.model.model.language_model = PeftModel.from_pretrained(self.decoder, path).eval()

    def prepare(self, image_input, prompt, query, *, messages=None, assistant_prefix=""):
        items = image_input if isinstance(image_input, list) else [image_input]
        images = []
        for item in items:
            if isinstance(item, Image.Image):
                images.append(item.convert("RGB"))
            else:
                with Image.open(item) as image:
                    images.append(image.convert("RGB"))
        if messages is None:
            messages = [{"role": "user", "content": [
                *({"type": "image"} for _ in images), {"type": "text", "text": prompt},
            ]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[text + assistant_prefix], images=images or None, return_tensors="pt",
        ).to(self.device)
        query_ids = self.processor.tokenizer(query, add_special_tokens=False, return_tensors="pt")
        if not query_ids.input_ids.numel():
            raise ValueError("The selector query must contain at least one token")
        return inputs, query_ids.input_ids.to(self.device)

    @torch.no_grad()
    def encode(self, inputs, query_ids):
        ids = inputs.input_ids
        if ids.shape[0] != 1:
            raise ValueError("OPSA expects one example per forward pass")
        base = self.model.model
        embeddings = self.model.get_input_embeddings()
        visual_mask = ids == self.model.config.image_token_id
        inputs_embeds = embeddings(ids)
        grid = inputs.get("image_grid_thw")
        positions, _ = base.get_rope_index(ids, image_grid_thw=grid, attention_mask=inputs.attention_mask)
        if grid is None:
            images, levels = [], []
            visual = inputs_embeds[visual_mask]
        else:
            images, levels = base.get_image_features(inputs.pixel_values, grid)
            visual = torch.cat(images)
            inputs_embeds[visual_mask] = visual
        query = embeddings(query_ids).mean(dim=1).squeeze(0)
        return Context(inputs_embeds, positions, visual_mask, visual, tuple(levels), query,
                       tuple(len(image) for image in images))

    def replay(self, context, answer):
        """Return the L states that predict the L answer tokens."""
        prefix = answer[:-1].reshape(1, -1)
        prefix_embeddings = self.model.get_input_embeddings()(prefix)
        embeddings = torch.cat((context.embeddings, prefix_embeddings), dim=1)
        additions = torch.arange(1, answer.numel(), device=answer.device)
        positions = torch.cat((context.positions, context.positions[..., -1:] + additions), dim=-1)
        mask = torch.cat((context.visual_mask, torch.zeros_like(prefix, dtype=torch.bool)), dim=1)
        visual_kwargs = self.visual_kwargs(mask, context.levels)
        # A single unpadded sequence. Explicit masking keeps RoPE gaps from
        # being interpreted as separate packed examples by Transformers.
        attention_mask = torch.ones_like(mask)
        out = self.decoder(inputs_embeds=embeddings, position_ids=positions,
                           attention_mask=attention_mask, use_cache=False, **visual_kwargs)
        return out.last_hidden_state[0, -answer.numel():]

    def visual_kwargs(self, mask, levels):
        return {"visual_pos_masks": mask, "deepstack_visual_embeds": levels}

    @torch.no_grad()
    def generate(self, context, limit, *, sample=False, stop="</answer>", profile=False):
        output = self.decoder(
            inputs_embeds=context.embeddings, position_ids=context.positions,
            attention_mask=torch.ones_like(context.visual_mask),
            use_cache=True, **self.visual_kwargs(context.visual_mask, context.levels),
        )
        last_position = context.positions[..., -1:]
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        tokens, first = [], None
        for index in range(limit):
            logits = self.model.lm_head(output.last_hidden_state[:, -1]).float().flatten()
            token = logits.softmax(dim=-1).multinomial(1) if sample else logits.argmax().reshape(1)
            tokens.append(token)
            if index == 0 and profile:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                first = perf_counter()
            if stop is not None:
                text = self.processor.tokenizer.decode(torch.cat(tokens), skip_special_tokens=True)
                if token.item() in eos or stop in text:
                    break
            if index + 1 < limit:
                output = self.decoder(
                    input_ids=token.reshape(1, 1), position_ids=last_position + index + 1,
                    past_key_values=output.past_key_values, use_cache=True,
                )
        return torch.cat(tokens), first


class InternVLBackbone(QwenBackbone):
    """InternVL HF checkpoint with its native dynamic image tiling."""

    @torch.no_grad()
    def encode(self, inputs, query_ids):
        ids = inputs.input_ids
        embeddings = self.model.get_input_embeddings()
        inputs_embeds = embeddings(ids)
        mask = ids == self.model.config.image_token_id
        positions = torch.arange(ids.shape[-1], device=ids.device).unsqueeze(0)
        visual = inputs_embeds[mask]
        lengths = ()
        if "pixel_values" in inputs:
            visual = self.model.get_image_features(inputs.pixel_values).flatten(0, 1)
            inputs_embeds[mask] = visual
            edges = torch.nn.functional.pad(mask.flatten().to(torch.int8), (1, 1)).diff()
            lengths = tuple(((edges == -1).nonzero() - (edges == 1).nonzero()).flatten().tolist())
        query = embeddings(query_ids).mean(dim=1).squeeze(0)
        return Context(inputs_embeds, positions, mask, visual, (), query, lengths)

    def visual_kwargs(self, mask, levels):
        return {}
