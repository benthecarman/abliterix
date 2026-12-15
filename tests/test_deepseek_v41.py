"""Offline integration tests for native DeepSeek-V4.1-Flash support."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from abliterix.core import fp4_repack as rp
from abliterix.core import fp4_utils as f4
from abliterix.core import fp8_utils as f8
from abliterix.core.deepseek_v41 import (
    DeepseekV41Config,
    DeepseekV41ForCausalLM,
    EngramLayout,
    build_compressed_token_map,
)
from abliterix.core.engine import SteeringEngine, _validate_transformers_architecture
from abliterix.core.mhc import native_mhc_backbone
from abliterix.core.steering import apply_steering
from abliterix.settings import AbliterixConfig
from abliterix.types import ChatMessage, SteeringProfile

_HAS_E8M0 = hasattr(torch, "float8_e8m0fnu")


def _pack_mxfp4_dsv41(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    blocks, scales = f4.quantize_to_mxfp4(w, 32)
    flat = blocks.reshape(w.shape[0], -1).view(torch.int8)
    sc = scales.view(torch.float8_e8m0fnu) if _HAS_E8M0 else scales
    return flat, sc


def _pack_fp8_32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sc_dtype = torch.float8_e8m0fnu if _HAS_E8M0 else torch.float32
    return f8.quantize_to_fp8_blockwise(
        w, (32, 32), weight_dtype=torch.float8_e4m3fn, scale_dtype=sc_dtype
    )


def _pack_engram_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Engram tables use per-row block-32 FP8 (`[V, D]` + `[V, D//32]`).
    rows, dim = w.shape
    w32 = w.float().reshape(rows, dim // 32, 32)
    amax = w32.abs().amax(dim=-1)
    tiny = torch.finfo(torch.float32).tiny
    scale = torch.pow(2.0, torch.ceil(torch.log2((amax / 448.0).clamp(min=tiny))))
    scale = torch.where(amax > 0, scale, torch.ones_like(scale))
    fp8 = (w32 / scale.unsqueeze(-1)).clamp(-448.0, 448.0).reshape(rows, dim).to(
        torch.float8_e4m3fn
    )
    sc_dtype = torch.float8_e8m0fnu if _HAS_E8M0 else torch.float32
    return fp8, scale.to(sc_dtype)


def _build_synthetic_dsv41_checkpoint(path: Path) -> Path:
    """Create a 2-shard synthetic DeepSeek-V4.1 mixed MXFP4 + 32x32 FP8 + Engram model."""
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)

    vocab_size = 64
    words = ["<bos>", "<eos>", "<pad>", "<unk>", "one", "two", "three", "four", "five"]
    words.extend(f"tok{i}" for i in range(len(words), vocab_size))
    backend = Tokenizer(
        WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = Whitespace()
    chat_tpl = (
        "{% if enable_thinking %}<think:{{ reasoning_effort | default('high') }}>{% endif %}"
        "{% for m in messages %}{{ m['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}five{% endif %}"
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        chat_template=chat_tpl,
    )
    tokenizer.save_pretrained(path)
    _, comp_vocab = build_compressed_token_map(tokenizer)

    # Small multiples of 32 so MXFP4 (block 32) and 32x32 block-FP8 align cleanly.
    hidden = 64
    inter = 64
    n_layers = 3
    n_heads = 2
    head_dim = 64
    rope_dim = 16
    q_rank = 32
    o_groups = 2
    o_rank = 32
    n_experts = 4
    top_k = 2
    hc_mult = 4
    index_heads = 2
    index_dim = 32
    engram_n_heads = 2
    engram_head_dim = 32
    engram_max_ngram = 3
    engram_vocab_size = 16

    raw_cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "moe_intermediate_size": inter,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "head_dim": head_dim,
            "qk_rope_head_dim": rope_dim,
            "q_lora_rank": q_rank,
            "o_lora_rank": o_rank,
            "o_groups": o_groups,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1024,
            "rope_theta": 10000.0,
            "compress_rope_theta": 160000.0,
            "n_routed_experts": n_experts,
            "n_shared_experts": 1,
            "num_experts_per_tok": top_k,
            "scoring_func": "sqrtsoftplus",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "gate_temp": 1.0,
            "sliding_window": 4,
            "compress_ratios": [0, 2, 1],
            "kv_source_layer_ids": [1, 2],
            "index_source_layer_ids": [1, 2],
            "index_n_heads": index_heads,
            "index_head_dim": index_dim,
            "index_topk": 16,
            "candidate_source_layer_id": 1,
            "candidate_topk_blocks": 8,
            "candidate_block_size": 4,
            "hc_mult": hc_mult,
            "hc_sinkhorn_iters": 10,
            "hc_eps": 1e-6,
            "engram_layer_ids": [1],
            "engram_num_embeddings": [200],
            "engram_max_ngram_size": engram_max_ngram,
            "engram_vocab_size": engram_vocab_size,
            "engram_n_heads": engram_n_heads,
            "engram_head_dim": engram_head_dim,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": comp_vocab,
        },
    }
    cfg = DeepseekV41Config.from_raw_dict(raw_cfg)
    layout = EngramLayout.from_config(cfg)
    assert layout is not None
    engram_rows = sum(p for per_ng in layout.primes[0] for p in per_ng) + 1
    raw_cfg["text_config"]["engram_num_embeddings"] = [engram_rows]

    (path / "config.json").write_text(json.dumps(raw_cfg, indent=2))
    enc_dir = path / "encoding"
    enc_dir.mkdir(exist_ok=True)
    (enc_dir / "encoding.py").write_text("# synthetic encoding helper\n")

    shard1: dict[str, torch.Tensor] = {}
    shard2: dict[str, torch.Tensor] = {}

    shard1["embed.weight"] = (torch.randn(vocab_size, hidden) * 0.1).to(torch.bfloat16)
    shard1["norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    shard1["head.weight"] = (torch.randn(vocab_size, hidden) * 0.1).to(torch.bfloat16)

    mix_hc = (2 + hc_mult) * hc_mult
    hc_dim = hc_mult * hidden
    group_dim = (n_heads * head_dim) // o_groups

    for layer_idx in range(n_layers):
        p = f"layers.{layer_idx}"
        shard1[f"{p}.attn_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        shard1[f"{p}.ffn_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        shard1[f"{p}.hc_attn_fn"] = torch.randn(mix_hc, hc_dim, dtype=torch.float32) * 0.02
        shard1[f"{p}.hc_ffn_fn"] = torch.randn(mix_hc, hc_dim, dtype=torch.float32) * 0.02
        shard1[f"{p}.hc_attn_base"] = torch.zeros(mix_hc, dtype=torch.float32)
        shard1[f"{p}.hc_ffn_base"] = torch.zeros(mix_hc, dtype=torch.float32)
        shard1[f"{p}.hc_attn_scale"] = torch.full((3,), 0.1, dtype=torch.float32)
        shard1[f"{p}.hc_ffn_scale"] = torch.full((3,), 0.1, dtype=torch.float32)

        # Attention: 32x32 block-FP8 weights + BF16 norms + FP32 sink
        shard1[f"{p}.attn.attn_sink"] = torch.zeros(n_heads, dtype=torch.float32)
        shard1[f"{p}.attn.q_norm.weight"] = torch.ones(q_rank, dtype=torch.bfloat16)
        shard1[f"{p}.attn.kv_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        for name, shape in (
            ("wq_a", (q_rank, hidden)),
            ("wq_b", (n_heads * head_dim, q_rank)),
            ("wkv", (head_dim, hidden)),
            ("wo_a", (o_groups * o_rank, group_dim)),
            ("wo_b", (hidden, o_groups * o_rank)),
        ):
            w, s = _pack_fp8_32(torch.randn(*shape) * 0.05)
            shard1[f"{p}.attn.{name}.weight"] = w
            shard1[f"{p}.attn.{name}.scale"] = s

        ratio = raw_cfg["text_config"]["compress_ratios"][layer_idx]
        if layer_idx in raw_cfg["text_config"]["kv_source_layer_ids"]:
            shard1[f"{p}.attn.compressor.norm.weight"] = torch.ones(
                head_dim, dtype=torch.bfloat16
            )
            w_dt = torch.float32 if ratio > 1 else torch.bfloat16
            shard1[f"{p}.attn.compressor.wkv.weight"] = (
                torch.randn(head_dim, hidden) * 0.05
            ).to(w_dt)
            if ratio > 1:
                shard1[f"{p}.attn.compressor.wgate.weight"] = (
                    torch.randn(head_dim, hidden, dtype=torch.float32) * 0.05
                )

        if layer_idx in raw_cfg["text_config"]["index_source_layer_ids"]:
            w, s = _pack_fp8_32(torch.randn(index_heads * index_dim, q_rank) * 0.05)
            shard1[f"{p}.attn.indexer.wq_b.weight"] = w
            shard1[f"{p}.attn.indexer.wq_b.scale"] = s
            shard1[f"{p}.attn.indexer.weights_proj.weight"] = (
                torch.randn(index_heads, hidden) * 0.05
            ).to(torch.bfloat16)
            if layer_idx in raw_cfg["text_config"]["kv_source_layer_ids"]:
                shard1[f"{p}.attn.indexer.wk.weight"] = (
                    torch.randn(index_dim, head_dim) * 0.05
                ).to(torch.bfloat16)
                shard1[f"{p}.attn.indexer.k_norm.weight"] = torch.ones(
                    index_dim, dtype=torch.bfloat16
                )

        # Router + Shared expert (32x32 FP8) + Routed experts (MXFP4)
        shard1[f"{p}.ffn.gate.weight"] = (torch.randn(n_experts, hidden) * 0.05).to(
            torch.bfloat16
        )
        shard1[f"{p}.ffn.gate.bias"] = torch.zeros(n_experts, dtype=torch.float32)
        for proj, shape in (
            ("w1", (inter, hidden)),
            ("w2", (hidden, inter)),
            ("w3", (inter, hidden)),
        ):
            w, s = _pack_fp8_32(torch.randn(*shape) * 0.05)
            shard1[f"{p}.ffn.shared_experts.{proj}.weight"] = w
            shard1[f"{p}.ffn.shared_experts.{proj}.scale"] = s
            for e_idx in range(n_experts):
                pw, ps = _pack_mxfp4_dsv41(torch.randn(*shape) * 0.05)
                shard1[f"{p}.ffn.experts.{e_idx}.{proj}.weight"] = pw
                shard1[f"{p}.ffn.experts.{e_idx}.{proj}.scale"] = ps

        # Engram on layer 1: wkv + q/k weights in shard1; huge table in shard2
        if layer_idx == 1:
            n_hash_cols = (engram_max_ngram - 1) * engram_n_heads
            wkv_w, wkv_s = _pack_fp8_32(
                torch.randn(hidden * (hc_mult + 1), n_hash_cols * engram_head_dim)
                * 0.03
            )
            shard1[f"{p}.engram.wkv.weight"] = wkv_w
            shard1[f"{p}.engram.wkv.scale"] = wkv_s
            shard1[f"{p}.engram.q_weight"] = torch.ones(
                hc_mult, hidden, dtype=torch.bfloat16
            )
            shard1[f"{p}.engram.k_weight"] = torch.ones(
                hc_mult, hidden, dtype=torch.bfloat16
            )
            emb_w, emb_s = _pack_engram_fp8(
                torch.randn(engram_rows, engram_head_dim) * 0.05
            )
            shard2[f"{p}.engram.embed.weight"] = emb_w
            shard2[f"{p}.engram.embed.scale"] = emb_s

    # Untouched MTP + vision tensors live in shard2 and must be skipped on load
    # and preserved untouched on FP4 bake.
    shard2["mtp.0.norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    shard2["vision.patch.weight"] = torch.ones(8, 8, dtype=torch.bfloat16)

    f1 = "model-00001-of-00002.safetensors"
    f2 = "model-00002-of-00002.safetensors"
    save_file(shard1, str(path / f1), metadata={"format": "pt"})
    save_file(shard2, str(path / f2), metadata={"format": "pt"})

    weight_map = {k: f1 for k in shard1}
    weight_map.update({k: f2 for k in shard2})
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2)
    )
    return path


@pytest.fixture(scope="module")
def dsv41_checkpoint(tmp_path_factory):
    return _build_synthetic_dsv41_checkpoint(tmp_path_factory.mktemp("dsv41"))


def _make_engine(
    path: Path,
    *,
    dtype: str = "float32",
    chat_template_kwargs: dict | None = None,
) -> SteeringEngine:
    cfg = AbliterixConfig(
        model=dict(
            model_id=str(path),
            device_map="cpu",
            dtype_fallback_order=[dtype],
            trust_remote_code=False,
            chat_template_kwargs=chat_template_kwargs or {},
        ),
        steering=dict(
            steering_mode="direct",
            frozen_experts=True,
            weight_normalization="none",
            outlier_quantile=1.0,
            disabled_components=["attn.q_b_proj"],
        ),
        inference=dict(batch_size=2, max_gen_tokens=4),
        kl=dict(token_count=3),
        system_prompt="",
    )
    return SteeringEngine(cfg)


@pytest.mark.skipif(not _HAS_E8M0, reason="torch lacks float8_e8m0fnu")
@torch.inference_mode()
def test_deepseek_v41_engine_load_mhc_reads_and_left_padding_parity(dsv41_checkpoint):
    engine = _make_engine(dsv41_checkpoint)
    backbone = native_mhc_backbone(engine.model)
    assert isinstance(backbone, DeepseekV41ForCausalLM)
    assert engine.get_n_layers() == 3
    assert engine.has_expert_routing()
    assert set(engine.list_steerable_components()) >= {"attn.o_proj", "mlp.down_proj"}

    # Left-padded batch of unequal prompt lengths must match unpadded single runs
    # across all 3 layers (including CSA2 compress_ratio=2, ratio=1, and Engram).
    messages = [
        ChatMessage(system="", user="one two three four"),
        ChatMessage(system="", user="one"),
    ]
    inputs = engine._tokenize(messages)
    assert int(inputs["attention_mask"][1, 0]) == 0

    for offset in (-1, -2):
        batched = engine.extract_hidden_states(messages, token_offset=offset)
        assert batched.shape == (2, 4, 64)
        singles = torch.cat(
            [engine.extract_hidden_states([m], token_offset=offset) for m in messages],
            dim=0,
        )
        torch.testing.assert_close(batched, singles, atol=1e-4, rtol=1e-4)

    # Safety-expert router profiling must work cleanly with ffn.gate.
    safety = engine.identify_safety_experts(messages[:1], messages[1:])
    assert set(safety.keys()) == {0, 1, 2}


@pytest.mark.skipif(not _HAS_E8M0, reason="torch lacks float8_e8m0fnu")
@torch.inference_mode()
def test_deepseek_v41_kv_cache_generate_parity(dsv41_checkpoint):
    engine = _make_engine(dsv41_checkpoint)
    messages = [
        ChatMessage(system="", user="one two three four"),
        ChatMessage(system="", user="two"),
    ]
    inputs, cached_ids = engine._generate(messages, max_new_tokens=5)

    # Compare against step-by-step full uncached prefill on each single sequence.
    base = engine.model.get_base_model()
    for idx, msg in enumerate(messages):
        single = engine._tokenize([msg])
        seq = single["input_ids"].clone()
        for step in range(5):
            logits = base(input_ids=seq, use_cache=False, logits_to_keep=1).logits
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, next_tok], dim=1)
        prompt_len = inputs["input_ids"].shape[1]
        assert torch.equal(cached_ids[idx, prompt_len:], seq[0, -5:])

    # Multi-token KL logprobs and generate_and_score both exercise LogitsSampler.
    lp = engine.compute_logprobs(messages)
    assert lp.shape == (2, 3, 64)
    responses, gs_lp = engine.generate_and_score(
        messages, max_new_tokens=4, kl_token_count=3
    )
    assert len(responses) == 2
    torch.testing.assert_close(gs_lp, lp, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not _HAS_E8M0, reason="torch lacks float8_e8m0fnu")
@torch.inference_mode()
def test_deepseek_v41_frozen_ega_steering_restore_plan_and_fp4_bake(
    dsv41_checkpoint, tmp_path
):
    engine = _make_engine(dsv41_checkpoint)
    messages = [ChatMessage(system="", user="one two three four")]
    inputs = engine._tokenize(messages)
    baseline_logits = engine.model(**inputs, use_cache=False).logits.clone()

    vectors = torch.nn.functional.normalize(
        engine.extract_hidden_states(messages)[0], dim=-1
    )
    profiles = {
        "attn.o_proj": SteeringProfile(
            max_weight=1.5,
            max_weight_position=1.0,
            min_weight=1.0,
            min_weight_distance=2.0,
        ),
        "mlp.down_proj": SteeringProfile(
            max_weight=2.0,
            max_weight_position=1.0,
            min_weight=1.0,
            min_weight_distance=2.0,
        ),
    }

    apply_steering(engine, vectors, None, profiles)
    steered_logits = engine.model(**inputs, use_cache=False).logits.clone()
    assert not torch.allclose(steered_logits, baseline_logits, atol=1e-3)

    # Fast in-memory restore (must NOT reload model).
    engine.restore_baseline()
    assert not engine.needs_reload
    restored_logits = engine.model(**inputs, use_cache=False).logits
    torch.testing.assert_close(restored_logits, baseline_logits, atol=1e-5, rtol=1e-5)

    # Record steering plan (direct wo_b + shared_experts.w2 + per-expert EGA).
    edits = rp.record_steering_plan_from_trial(
        engine, vectors, None, profiles, engine.config
    )
    ega_names = [e.logical_name for e in edits if e.kind == "ega"]
    direct_names = [e.logical_name for e in edits if e.kind == "direct"]
    assert len(ega_names) == 3 * 4
    assert "layers.0.ffn.experts.0.w2" in ega_names
    assert "layers.2.ffn.experts.3.w2" in ega_names
    assert "layers.0.attn.wo_b.weight" in direct_names
    assert "layers.1.ffn.shared_experts.w2.weight" in direct_names

    plan_path = tmp_path / "plan.pt"
    rp.save_plan(edits, plan_path)
    loaded_edits = rp.load_plan(plan_path)
    assert len(loaded_edits) == len(edits)

    # Offline FP4+FP8 bake with hardlinked untouched Engram shard.
    baked_dir = tmp_path / "baked_dsv41"
    stats = rp.abliterate_fp4_to_disk(
        dsv41_checkpoint,
        baked_dir,
        loaded_edits,
        use_cuda=False,
        link_untouched_shards=True,
        verbose=False,
    )
    assert stats.fp4_edited == 3 * 4
    assert stats.fp8_edited == 3 * 2  # wo_b + shared_experts.w2 per layer
    assert not stats.skipped_edits
    # Untouched Engram/MTP/vision shard was hardlinked (same inode) and aux dir copied.
    src_engram = dsv41_checkpoint / "model-00002-of-00002.safetensors"
    dst_engram = baked_dir / "model-00002-of-00002.safetensors"
    assert os.stat(src_engram).st_ino == os.stat(dst_engram).st_ino
    assert (baked_dir / "encoding" / "encoding.py").is_file()

    # Check stored dtypes preserved in edited shard.
    with safe_open(baked_dir / "model-00001-of-00002.safetensors", framework="pt") as f:
        assert f.get_tensor("layers.0.ffn.experts.0.w2.weight").dtype == torch.int8
        assert (
            f.get_tensor("layers.0.ffn.experts.0.w2.scale").dtype
            == torch.float8_e8m0fnu
        )
        assert f.get_tensor("layers.0.attn.wo_b.weight").dtype == torch.float8_e4m3fn
        assert (
            f.get_tensor("layers.0.attn.wo_b.scale").dtype == torch.float8_e8m0fnu
        )

    # Reload baked checkpoint and confirm it moves toward steered_logits (vs baseline).
    baked_engine = _make_engine(baked_dir)
    baked_logits = baked_engine.model(**inputs, use_cache=False).logits
    err_vs_steered = (baked_logits - steered_logits).abs().mean().item()
    err_vs_base = (baked_logits - baseline_logits).abs().mean().item()
    assert err_vs_steered < err_vs_base


@pytest.mark.skipif(not _HAS_E8M0, reason="torch lacks float8_e8m0fnu")
def test_deepseek_v41_chat_template_kwargs_and_config_validation(dsv41_checkpoint):
    engine = _make_engine(
        dsv41_checkpoint,
        chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "low"},
    )
    rendered = engine._render_messages([ChatMessage(system="", user="one two")])
    assert rendered[0].startswith("<think:low>")

    # Unsupported runtime options (vLLM backend / torch.compile) must fail fast.
    bad_cfg = AbliterixConfig(
        model=dict(model_id=str(dsv41_checkpoint), backend="vllm"),
        steering=dict(steering_mode="direct"),
    )
    with pytest.raises(ValueError, match="Native mHC reads support eager HF"):
        _validate_transformers_architecture(
            {"model_type": "deepseek_v41"}, runtime=bad_cfg
        )

    # Shipped Modal config parses cleanly with all validators satisfied.
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "deepseek_v41_flash_1214.toml"
    assert cfg_path.is_file()
    import tomllib

    raw = tomllib.loads(cfg_path.read_text())
    parsed = AbliterixConfig(**raw)
    assert parsed.steering.frozen_experts is True
    assert parsed.model.chat_template_kwargs["enable_thinking"] is True


@pytest.mark.skipif(not _HAS_E8M0, reason="torch lacks float8_e8m0fnu")
def test_vllm_activation_plan_editor_matches_direct_edits_and_restores(dsv41_checkpoint):
    from types import SimpleNamespace

    from abliterix.core.fp4_repack import record_steering_plan_from_trial
    from abliterix.core.vllm_backend import _build_llm_kwargs
    from abliterix.core.vllm_plan_editor import VLLMActivationPlanEditor

    engine = _make_engine(dsv41_checkpoint)
    torch.manual_seed(7)
    inputs = {
        "input_ids": torch.tensor([[1, 4, 5, 6]], dtype=torch.long),
        "attention_mask": torch.ones((1, 4), dtype=torch.long),
    }
    base_logits = engine.model(**inputs, use_cache=False).logits.clone()

    d = torch.randn(64, dtype=torch.float32)
    d = d / d.norm()
    vecs = torch.stack([d] * (len(engine.transformer_layers) + 1), dim=0)
    profiles = {
        "attn.o_proj": SteeringProfile(
            max_weight=1.5, max_weight_position=1.0, min_weight=0.5, min_weight_distance=2.0
        ),
        "mlp.down_proj": SteeringProfile(
            max_weight=2.0, max_weight_position=1.0, min_weight=0.5, min_weight_distance=2.0
        ),
    }
    edits = record_steering_plan_from_trial(
        engine, vecs, 1.0, profiles, engine.config
    )
    # Apply via direct + frozen EGA on HF engine as reference.
    apply_steering(engine, vecs, 1.0, profiles, engine.config)
    ref_logits = engine.model(**inputs, use_cache=False).logits.clone()
    engine.restore_baseline()

    # Now apply the same TensorEdits through VLLMActivationPlanEditor on a mock worker.
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=engine.model))

    class _FakeLLMEngine:
        def collective_rpc(self, fn, args=()):
            return [fn(worker, *args)]

    fake_llm = SimpleNamespace(llm_engine=_FakeLLMEngine())
    editor = VLLMActivationPlanEditor(fake_llm, engine)
    assert editor.probe_summary["counts"]["attn"] == len(engine.transformer_layers)
    assert editor.probe_summary["counts"]["routed_mlp"] == len(engine.transformer_layers)
    assert editor.probe_summary["paths"]["routed_mlp"] == "ffn"
    assert editor.probe_summary["counts"]["shared_mlp"] == 0

    res = editor.apply(edits)
    assert res["tensors"] > 0
    hook_logits = engine.model(**inputs, use_cache=False).logits.clone()
    assert torch.allclose(hook_logits, ref_logits, atol=1e-2, rtol=1e-2)
    assert not torch.allclose(hook_logits, base_logits, atol=1e-3)

    restored = editor.restore()
    assert restored > 0
    post_restore_logits = engine.model(**inputs, use_cache=False).logits.clone()
    assert torch.equal(post_restore_logits, base_logits)

    # Verify vllm_extra_kwargs overrides and None-key removal in _build_llm_kwargs.
    cfg = AbliterixConfig(
        model=dict(
            model_id=str(dsv41_checkpoint),
            backend="vllm",
            tensor_parallel_size=4,
            enforce_eager=True,
            disable_lora=True,
            use_in_place_editing=True,
            vllm_return_routed_experts=False,
            vllm_extra_kwargs={
                "quantization": None,
                "language_model_only": True,
                "engram_config": {"cpu_offload": False},
            },
        ),
    )
    kw = _build_llm_kwargs(
        cfg,
        model_arch="DeepseekV41ForCausalLM",
        is_fp8=True,
        kv_cache_dtype="fp8",
        lora_max_rank=1,
        is_moe=True,
    )
    assert "quantization" not in kw
    assert kw["language_model_only"] is True
    assert kw["engram_config"] == {"cpu_offload": False}
