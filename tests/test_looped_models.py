"""Looped models (Inkling 2 Mini): layers 6-17 of 24 run three passes with the
same weights, so a forward makes 48 layer visits. Hidden states are read per
visit, directions come from any visit, and edits and strengths stay per layer."""

import json
from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn as nn

import abliterix.core.vllm_compat as compat
import abliterix.core.vllm_hidden_states as hs
import abliterix.core.vllm_moe_editor as me
from abliterix.core.fp4_repack import record_steering_plan
from abliterix.core.optimizer_support import vector_scope_choices
from abliterix.settings import AbliterixConfig

MINI = {"num_hidden_layers": 24, "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}}


def test_state_count_is_per_visit():
    assert hs.hidden_state_count({"num_hidden_layers": 48}) == 48  # Small: one per layer
    assert hs.hidden_state_count(MINI) == 48  # 6 + 12 x 3 + 6
    # transformers' Inkling2LoopTextConfig spells the loop out in its own fields.
    hf = {"num_hidden_layers": 24, "loop_layer_index_start": 6, "loop_layer_index_end": 18, "loop_num_passes": 3}
    assert hs.loop_core(hf) == (range(6, 18), 3)
    assert hs.hidden_state_count(hf) == 48


class _LoopModel(nn.Module):
    """vLLM's Inkling2LoopModel as far as the capture sees it: ``_run_layer`` writes
    the visit's output to the running block ``stack[num_blocks]`` and returns the
    blocks completed; a pass after the first restarts from the prelude's block, as
    the real model does before its aux states are read."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Identity() for _ in range(4))
        self.loop_core = range(1, 3)
        self.aux_hidden_state_layers = ()

    def _run_layer(self, i, pass_idx, stack, num_blocks, *rest):
        stack[num_blocks + 1] = stack[num_blocks] + 10 * (i + 1) + pass_idx
        return num_blocks + 1, None

    def forward(self, x):
        visits = [(0, 0)] + [(i, p) for p in range(2) for i in self.loop_core] + [(3, 0)]
        stack = x.new_zeros(8, *x.shape)
        stack[0] = x
        num_blocks = prelude = 0
        for i, p in visits:
            if i == self.loop_core.start:
                if p == 0:
                    prelude = num_blocks
                else:
                    num_blocks = prelude
            num_blocks, _ = self._run_layer(i, p, stack, num_blocks)
        return stack[num_blocks]


def test_capture_reads_every_visit_of_a_looped_model():
    model = _LoopModel()
    worker = NS(model_runner=NS(model=nn.Sequential(model)))
    hs._worker_install_aux_capture(worker, hs.aux_layer_ids(6), -1)
    assert model.aux_hidden_state_layers == ()  # not vLLM's aux ids: they lose the pass outputs
    x = torch.zeros(3, 2)  # 3 tokens
    model(x)
    rows = hs._worker_take_aux_rows(worker)
    assert len(rows) == 1 and rows[0].shape == (6, 2)
    after = rows[0][:, 0].tolist()
    # Prelude 10; pass 0: +20, +30; pass 1 restarts from the prelude's 10: +21, +31; coda +40.
    assert after == [10, 30, 60, 31, 62, 102]
    assert torch.equal(hs.layer_rows(rows[0].unsqueeze(0), 6, 0)[1:], rows[0])


def test_routing_counts_each_visit_of_a_core_layer():
    once = {"counts": {0: [1, 2]}, "tokens": {0: 3}}
    looped = {"counts": {0: [1, 2], 1: [4, 5]}, "tokens": {0: 3, 1: 9}}
    assert me.merge_rank_routing([looped], 3) is None  # 9 tokens on layer 1 for 3 prompts' tokens
    assert me.merge_rank_routing([looped], 3, {1: 3}) == looped
    assert me.merge_rank_routing([once, once], 3, {}) == once
    def layer(passes):
        mlp = nn.Module()
        mlp.gate = nn.Linear(2, 4)
        if passes:
            mlp.routing_captures = nn.ModuleList(nn.Identity() for _ in range(passes))
        out = nn.Module()
        out.mlp = mlp
        return out

    decoder = nn.Module()
    decoder.layers = nn.ModuleList([layer(0), layer(3)])
    worker = NS(model_runner=NS(model=nn.Sequential(decoder)))
    assert me._worker_layer_visits(worker) == {0: 1, 1: 3}


def test_per_visit_states_allow_only_a_global_direction():
    config = AbliterixConfig(model={"model_id": "dummy/model"})
    per_visit = torch.zeros(49, 8)
    assert vector_scope_choices(config, [torch.zeros(25, 8)], n_layers=24) == ["global", "per layer"]
    assert vector_scope_choices(config, [per_visit], n_layers=24) == ["global"]
    config.steering.fixed_vector_scope = "per layer"
    with pytest.raises(ValueError, match="layer visit"):
        vector_scope_choices(config, [per_visit], n_layers=24)


def test_plan_refuses_per_layer_vectors_from_visits():
    engine = NS(model=nn.Linear(2, 2), transformer_layers=[None] * 24)
    config = AbliterixConfig(model={"model_id": "dummy/model"})
    with pytest.raises(ValueError, match="visits"):
        record_steering_plan(engine, torch.zeros(49, 8), None, {}, config)


def test_looped_config_reads_as_inkling2(tmp_path, monkeypatch):
    seen = {}

    class Inkling2Config:
        @classmethod
        def from_dict(cls, d):
            seen.update(d)
            return cls()

    monkeypatch.setattr("transformers.Inkling2Config", Inkling2Config, raising=False)
    cfg = {"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
           "text_config": {"model_type": "inkling2_loop_text", "num_hidden_layers": 24,
                           "loop_config": MINI["loop_config"]}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert isinstance(compat._unlooped_inkling2_config(tmp_path), Inkling2Config)
    assert seen["architectures"] == ["Inkling2ForConditionalGeneration"]
    assert seen["text_config"] == {"model_type": "inkling2_text", "num_hidden_layers": 24}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert compat._unlooped_inkling2_config(tmp_path) is None
