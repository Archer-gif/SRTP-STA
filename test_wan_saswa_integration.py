"""Local bridge contract test; does not import Wan or load checkpoint weights."""

import types
import unittest
from unittest.mock import patch

import torch

from wan_saswa_integration import (
    SASWAFirstAttentionDone, SASWAPreflightDone, install_wan_saswa)


class FakeAttention:
    num_heads = 12
    head_dim = 128

    def q(self, x): return x
    def k(self, x): return x
    def v(self, x): return x
    def norm_q(self, x): return x
    def norm_k(self, x): return x
    def o(self, x): return x

    def forward(self, *_args):
        raise AssertionError("original self-attention should be replaced")


class FakeModel:
    model_type = "t2v"
    dim = 1536
    num_heads = 12

    def __init__(self):
        self.blocks = [None] * 30
        self.attention = FakeAttention()

    def forward(self, x, seq_lens, grid_sizes, freqs):
        return self.attention.forward(x, seq_lens, grid_sizes, freqs)


class BridgeTest(unittest.TestCase):
    def test_cfg_pairs_share_step_and_no_padding(self):
        module = types.SimpleNamespace(
            WanModel=FakeModel, WanSelfAttention=FakeAttention,
            rope_apply=lambda x, _grid, _freqs: x.float())
        seen = []

        def adapter(q, k, v, features, *, step, total_steps, token_grid):
            seen.append((step, total_steps, token_grid, q.dtype, v.dtype,
                         tuple(features.shape)))
            return v, {"stage": step, "candidate_qk_pairs": 10,
                       "final_qk_pairs": 20}

        with patch("wan_saswa_integration.saswa_wan13b_flat_attention", adapter):
            state = install_wan_saswa(module, mode="base", total_steps=2)
            model = FakeModel()
            x = torch.zeros(1, 4, 1536, dtype=torch.bfloat16)
            grid = torch.tensor([[1, 2, 2]])
            lens = torch.tensor([4])
            for _ in range(4):
                self.assertEqual(model.forward(x, lens, grid, None).shape, x.shape)
            self.assertEqual([entry[0] for entry in seen], [0, 0, 1, 1])
            self.assertTrue(all(entry[3] == torch.bfloat16 for entry in seen))
            self.assertEqual(state.model_calls, 4)
            self.assertEqual(state.attention_calls, 4)
            self.assertEqual(state.step_metrics[0]["candidate_qk_pairs"], 20)
            self.assertEqual(state.step_metrics[1]["final_qk_pairs"], 40)
            with self.assertRaisesRegex(RuntimeError, "more WanModel calls"):
                model.forward(x, lens, grid, None)
            with self.assertRaisesRegex(RuntimeError, "already installed"):
                install_wan_saswa(module, mode="base", total_steps=2)

    def test_padding_is_rejected(self):
        module = types.SimpleNamespace(
            WanModel=type("Model", (FakeModel,), {"_saswa_bridge_installed": False}),
            WanSelfAttention=type("Attention", (FakeAttention,), {}),
            rope_apply=lambda x, _grid, _freqs: x)
        module.WanModel.forward = lambda self, *a: module.WanSelfAttention().forward(*a)
        install_wan_saswa(module, mode="progressive", total_steps=1)
        model = module.WanModel()
        x = torch.zeros(1, 5, 1536)
        with self.assertRaisesRegex(ValueError, "padded"):
            model.forward(x, torch.tensor([4]), torch.tensor([[1, 2, 2]]), None)

    def test_preflight_stops_before_adapter(self):
        module = types.SimpleNamespace(
            WanModel=type("PreflightModel", (FakeModel,),
                          {"_saswa_bridge_installed": False}),
            WanSelfAttention=type("PreflightAttention", (FakeAttention,), {}),
            rope_apply=lambda x, _grid, _freqs: x.float())
        module.WanModel.forward = lambda self, *a: module.WanSelfAttention().forward(*a)
        install_wan_saswa(module, mode="base", total_steps=1,
                          preflight_only=True)
        with patch("wan_saswa_integration.saswa_wan13b_flat_attention",
                   side_effect=AssertionError("adapter must not run")):
            with self.assertRaisesRegex(SASWAPreflightDone, "grid=\\(1, 2, 2\\)"):
                module.WanModel().forward(
                    torch.zeros(1, 4, 1536), torch.tensor([4]),
                    torch.tensor([[1, 2, 2]]), None)

    def test_first_attention_probe_runs_adapter_once(self):
        module = types.SimpleNamespace(
            WanModel=type("OneAttentionModel", (FakeModel,),
                          {"_saswa_bridge_installed": False}),
            WanSelfAttention=type("OneAttention", (FakeAttention,), {}),
            rope_apply=lambda x, _grid, _freqs: x)
        module.WanModel.forward = lambda self, *a: module.WanSelfAttention().forward(*a)
        state = install_wan_saswa(module, mode="base", total_steps=1,
                                  first_attention_only=True)
        with patch("wan_saswa_integration.saswa_wan13b_flat_attention",
                   return_value=(torch.zeros(1, 4, 12, 128), {"stage": 0})):
            with self.assertRaisesRegex(SASWAFirstAttentionDone, "finished"):
                module.WanModel().forward(
                    torch.zeros(1, 4, 1536), torch.tensor([4]),
                    torch.tensor([[1, 2, 2]]), None)
        self.assertEqual(state.attention_calls, 1)

    def test_probe_can_select_later_stage_without_running_all_steps(self):
        module = types.SimpleNamespace(
            WanModel=type("StageProbeModel", (FakeModel,),
                          {"_saswa_bridge_installed": False}),
            WanSelfAttention=type("StageProbeAttention", (FakeAttention,), {}),
            rope_apply=lambda x, _grid, _freqs: x)
        module.WanModel.forward = lambda self, *a: module.WanSelfAttention().forward(*a)
        install_wan_saswa(module, mode="progressive", total_steps=50,
                          first_attention_only=True, probe_step=5)
        with patch("wan_saswa_integration.progressive_wan13b_flat_attention",
                   return_value=(torch.zeros(1, 4, 12, 128), {"stage": 1})) as adapter:
            with self.assertRaises(SASWAFirstAttentionDone):
                module.WanModel().forward(
                    torch.zeros(1, 4, 1536), torch.tensor([4]),
                    torch.tensor([[1, 2, 2]]), None)
        self.assertEqual(adapter.call_args.kwargs["step"], 5)

    def test_hybrid_collects_per_head_layer_metrics(self):
        class HybridAttention(FakeAttention):
            pass

        class HybridModel:
            model_type = "t2v"
            dim = 1536
            num_heads = 12

            def __init__(self):
                self.attention = HybridAttention()
                self.blocks = [types.SimpleNamespace(self_attn=self.attention)] + [None] * 29

            def forward(self, x, seq_lens, grid_sizes, freqs):
                return self.attention.forward(x, seq_lens, grid_sizes, freqs)

        module = types.SimpleNamespace(
            WanModel=HybridModel, WanSelfAttention=HybridAttention,
            rope_apply=lambda x, _grid, _freqs: x)
        strategy = {"total_steps": 1, "tile_size": [1, 1, 1],
                    "masks": [[ ["full"] * 12 for _ in range(30) ]]}
        state = install_wan_saswa(
            module, mode="hybrid", total_steps=1, sta_strategy=strategy,
            backend="flex")
        model = module.WanModel()
        diagnostics = {
            "stage": 0, "layer": 0, "head_qk_pairs": list(range(12)),
            "head_modes": ["full"] * 12,
            "chosen_histograms": [[0, 0, 0] for _ in range(12)],
            "final_qk_pairs": sum(range(12)), "candidate_qk_pairs": 0,
            "attention_kernel_calls": 1,
        }
        with patch("wan_hybrid_flex.hybrid_wan13b_flex_attention",
                   return_value=(torch.zeros(1, 4, 12, 128), diagnostics)):
            output = model.forward(
                torch.zeros(1, 4, 1536), torch.tensor([4]),
                torch.tensor([[1, 2, 2]]), None)
        self.assertEqual(output.shape, (1, 4, 1536))
        layer = state.step_metrics[0]["layers"]["0"]
        self.assertEqual(layer["calls"], 1)
        self.assertEqual(layer["head_qk_pairs"], list(range(12)))


if __name__ == "__main__":
    unittest.main()
