"""CPU regression tests using randomly initialized miniature backbones."""

from types import SimpleNamespace
import unittest

import torch
from transformers import InternVLConfig, InternVLForConditionalGeneration, Qwen3VLConfig
from transformers import Qwen3VLForConditionalGeneration

from opsa.backbone import InternVLBackbone, QwenBackbone
from opsa.baselines import CDPruner
from opsa.selector import Denoiser, Selector
from opsa.train import jsd, response_loss


class Tokenizer:
    def decode(self, *args, **kwargs):
        return ""


def qwen_fixture():
    config = Qwen3VLConfig(
        text_config={
            "vocab_size": 96, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "rope_scaling": {"rope_type": "default", "mrope_section": [2, 1, 1]},
        },
        vision_config={
            "depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4,
            "patch_size": 4, "spatial_merge_size": 2, "temporal_patch_size": 2,
            "out_hidden_size": 32, "deepstack_visual_indexes": [0, 1], "num_position_embeddings": 64,
        },
        image_token_id=91, video_token_id=92, vision_start_token_id=90, vision_end_token_id=93,
    )
    config._attn_implementation = "sdpa"
    model = Qwen3VLForConditionalGeneration(config)
    backbone = QwenBackbone(model, SimpleNamespace(tokenizer=Tokenizer()))
    ids = torch.tensor([[1, 90, 91, 91, 91, 91, 93, 4, 5]])
    inputs = {
        "input_ids": ids, "attention_mask": torch.ones_like(ids),
        "pixel_values": torch.randn(16, 96), "image_grid_thw": torch.tensor([[1, 4, 4]]),
    }
    context = backbone.encode(SimpleInput(inputs), torch.tensor([[4, 5]]))
    return backbone, context, inputs


class SimpleInput(dict):
    def __getattr__(self, key):
        return self[key]


class OPSATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_gates_and_budget(self):
        torch.manual_seed(42)
        visual, query = torch.randn(40, 32), torch.randn(32)
        for variant in ("vis", "fusion", "adaptive"):
            selector = Selector(32, variant, 0.25)
            keep, gates = selector(visual, query, 0.3, soft=True)
            self.assertTrue(torch.all(keep[1:] > keep[:-1]))
            if variant == "adaptive":
                self.assertTrue(4 <= len(keep) <= 20)
            else:
                self.assertEqual(len(keep), 10)
                self.assertAlmostEqual(gates.sum().item(), 10.0, places=4)
        keep, _ = CDPruner(0.05, 8)(visual, query)
        self.assertEqual(len(keep.unique()), 8)

    def test_qwen_full_parity_and_cached_rollout(self):
        backbone, full, inputs = qwen_fixture()
        answer = torch.tensor([6, 7, 8])
        with torch.no_grad():
            native = backbone.model(**inputs).logits[0, -1]
            wrapped = backbone.model.lm_head(backbone.replay(full, answer[:1]))[0]
            torch.testing.assert_close(native, wrapped, atol=1e-5, rtol=1e-4)
            keep = torch.tensor([1, 3])
            sparse = full.gather(keep)
            self.assertEqual(sparse.embeddings.shape[1], full.embeddings.shape[1] - 2)
            torch.testing.assert_close(sparse.positions[..., sparse.visual_mask[0]], full.positions[..., [3, 5]])
            torch.testing.assert_close(sparse.levels[0], full.levels[0][keep])
            generated, _ = backbone.generate(sparse, 4, stop=None)
            logits = backbone.model.lm_head(backbone.replay(sparse, generated))
            torch.testing.assert_close(logits.argmax(-1), generated)

    def test_stage_one_gradient_and_stage_two_isolation(self):
        backbone, full, _ = qwen_fixture()
        answer = torch.tensor([6, 7, 8])
        with torch.no_grad():
            teacher = backbone.replay(full, answer)
        selector, denoiser = Selector(32, "fusion", 0.5), Denoiser(32)
        keep, gates = selector(full.visual, full.query, 0.3, soft=True)
        backbone.decoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        backbone.decoder.train()
        proxy = backbone.replay(full.with_surrogate(denoiser, gates), answer)
        response_loss(backbone.model.lm_head, proxy, answer, teacher, 2).backward()
        self.assertGreater(selector.visual_score.weight.grad.norm().item(), 0)
        self.assertGreater(denoiser.residual[0].weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in backbone.parameters()))
        backbone.add_lora()
        backbone.decoder.eval()
        with backbone.decoder.disable_adapter(), torch.no_grad():
            restored = backbone.replay(full, answer)
        torch.testing.assert_close(teacher, restored)
        rollout, _ = backbone.generate(full.gather(keep), 2)
        with backbone.decoder.disable_adapter(), torch.no_grad():
            teacher = backbone.replay(full, rollout)
        backbone.decoder.train()
        sparse = backbone.replay(full.gather(keep), rollout)
        response_loss(backbone.model.lm_head, sparse, rollout, teacher, 1).backward()
        gradients = [n for n, p in backbone.named_parameters() if p.grad is not None]
        self.assertTrue(gradients and all("lora_" in name for name in gradients))
        self.assertTrue(torch.allclose(jsd(teacher, teacher), torch.zeros(len(teacher)), atol=1e-7))

    def test_internvl_native_and_sparse_logits(self):
        config = InternVLConfig(
            text_config={
                "model_type": "qwen3", "vocab_size": 96, "hidden_size": 32,
                "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
                "num_key_value_heads": 2, "head_dim": 8,
            },
            vision_config={
                "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                "num_attention_heads": 4, "image_size": 16, "patch_size": 4,
            },
            image_token_id=91,
        )
        config._attn_implementation = "sdpa"
        model = InternVLForConditionalGeneration(config)
        backbone = InternVLBackbone(model, SimpleNamespace(tokenizer=Tokenizer()))
        ids = torch.tensor([[1, 90, 91, 91, 91, 91, 93, 4]])
        inputs = SimpleInput(input_ids=ids, pixel_values=torch.randn(1, 3, 16, 16))
        context = backbone.encode(inputs, torch.tensor([[4]]))
        with torch.no_grad():
            full = model.lm_head(backbone.replay(context, torch.tensor([5])))[0]
            torch.testing.assert_close(full, model(**inputs).logits[0, -1], atol=1e-5, rtol=1e-4)
            sparse = context.gather(torch.tensor([1, 3]))
            generated, _ = backbone.generate(sparse, 4, stop=None)
            torch.testing.assert_close(model.lm_head(backbone.replay(sparse, generated)).argmax(-1), generated)


if __name__ == "__main__":
    unittest.main()
