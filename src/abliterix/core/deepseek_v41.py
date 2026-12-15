# Abliterix
# Copyright (C) 2026  Wangzhang Wu <wangzhangwu1216@gmail.com>
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Native frozen-MXFP4 + HBM/mmap-Engram DeepSeek-V4.1-Flash loader.

DeepSeek-V4.1-Flash (``deepseek-ai/DeepSeek-V4.1-Flash-1214``, 552B backbone +
196B Engram, 510.3 GB / 475.25 GiB across 48 shards) is not registered in
upstream Hugging Face ``transformers`` and uses a three-way mixed format:

- Routed MoE experts (40 layers × 384 experts, 268.95 GiB): OCP MXFP4
  (flat 2-D ``int8`` packed E2M1 nibbles + ``float8_e8m0fnu`` block-32 scales).
- Engram conditional memory (layers 1 & 14, 189.13 GiB): ``float8_e4m3fn``
  embeddings + ``float8_e8m0fnu`` block-32 scales.
- Attention (``wq_a/wq_b/wkv/wo_a/wo_b``) + shared experts (~6.8 GB FP8):
  32×32 block-FP8 (``float8_e4m3fn`` + ``float8_e8m0fnu``), dequantised once
  on load to writable BF16 ``nn.Linear`` modules for direct/LoRA steering.
- Norms, embeddings, LM head, routers, and hyper-connections (~3.1 GB): BF16/FP32.
- DSpark/MTP draft layers (7.9 GB) and ViT/aligner (1.0 GB): skipped for text
  abliteration.

Keeping the routed experts packed in MXFP4 (executed via a fused Triton
grouped-GEMM forward kernel on CUDA, with a PyTorch fallback on CPU) and Engram
packed in FP8 (row-sharded in GPU HBM when total VRAM >= 640 GiB such as
4× B200 / 4× B300, else zero-copy CPU mmap) cuts the live footprint from
~1.5 TB BF16 down to ~476 GiB across 4 GPUs (~119 GiB/GPU). Paired with
``steering.frozen_experts = true`` (forward-time EGA on ``layer.ffn.experts``)
and ``abliterix-abliterate-fp4``, the full Optuna search and final FP4/FP8
checkpoint bake run end-to-end without ever expanding experts to BF16.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from . import fp4_utils as f4

_EXPERT_KEY_RE = re.compile(
    r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$"
)
_BLOCK_FP8_SIZE = 32
_ENGRAM_HBM_MIN_TOTAL_GIB = 640.0

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# Fused Triton MXFP4 grouped-GEMM forward kernel (CUDA) + PyTorch fallback
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _mxfp4_grouped_mm_fwd_kernel(
        x_ptr,
        packed_ptr,
        scale_ptr,
        e_ids_ptr,
        starts_ptr,
        ends_ptr,
        out_ptr,
        N,
        K,
        K_half,
        K_scale,
        stride_xm,
        stride_xk,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_BYTES: tl.constexpr,
    ):
        c = tl.program_id(0).to(tl.int64)
        pm = tl.program_id(1)
        pn = tl.program_id(2)
        m_start = tl.load(starts_ptr + c).to(tl.int64)
        m_end = tl.load(ends_ptr + c).to(tl.int64)
        m0 = m_start + pm * BLOCK_M
        if m0 >= m_end:
            return

        e = tl.load(e_ids_ptr + c).to(tl.int64)
        m_offs = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_offs < m_end
        n_offs = (pn * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        n_mask = n_offs < N
        src_rows = e * N + n_offs

        BLOCK_BYTES: tl.constexpr = BLOCK_K // 2
        N_G: tl.constexpr = BLOCK_BYTES // GROUP_BYTES

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            byte_offs = (k0 // 2) + tl.arange(0, BLOCK_BYTES)
            b_mask = n_mask[:, None] & (byte_offs[None, :] < K_half)
            b = tl.load(
                packed_ptr + src_rows[:, None] * K_half + byte_offs[None, :],
                mask=b_mask,
                other=0,
            ).to(tl.int32)
            lo = b & 0xF
            hi = b >> 4
            lo_e = (lo >> 1) & 3
            lo_m = lo & 1
            lo_f = (
                ((lo & 8) << 28)
                | tl.where(
                    lo_e != 0,
                    ((lo_e + 126) << 23) | (lo_m << 22),
                    tl.where(lo_m != 0, 0x3F000000, 0),
                )
            ).to(tl.float32, bitcast=True)
            hi_e = (hi >> 1) & 3
            hi_m = hi & 1
            hi_f = (
                ((hi & 8) << 28)
                | tl.where(
                    hi_e != 0,
                    ((hi_e + 126) << 23) | (hi_m << 22),
                    tl.where(hi_m != 0, 0x3F000000, 0),
                )
            ).to(tl.float32, bitcast=True)

            g_offs = (k0 // (2 * GROUP_BYTES)) + tl.arange(0, N_G)
            g_mask = n_mask[:, None] & (g_offs[None, :] < K_scale)
            s_i32 = tl.load(
                scale_ptr + src_rows[:, None] * K_scale + g_offs[None, :],
                mask=g_mask,
                other=127,
            ).to(tl.int32)
            exp_f = tl.where(s_i32 == 0, 0x00400000, s_i32 << 23).to(
                tl.float32, bitcast=True
            )
            lo_s = tl.reshape(
                tl.reshape(lo_f, [BLOCK_N, N_G, GROUP_BYTES]) * exp_f[:, :, None],
                [BLOCK_N, BLOCK_BYTES],
            )
            hi_s = tl.reshape(
                tl.reshape(hi_f, [BLOCK_N, N_G, GROUP_BYTES]) * exp_f[:, :, None],
                [BLOCK_N, BLOCK_BYTES],
            )
            w_f32 = tl.where(
                n_mask[:, None] & k_mask[None, :], tl.interleave(lo_s, hi_s), 0.0
            )
            acc = tl.dot(x_tile, tl.trans(w_f32.to(x_tile.dtype)), acc)

        tl.store(
            out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def _can_use_triton_mxfp4(
    x: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    e_ids: torch.Tensor,
) -> bool:
    if os.environ.get("ABLITERIX_DISABLE_TRITON_MXFP4", "") == "1":
        return False
    if not (
        _HAS_TRITON
        and x.is_cuda
        and packed.is_cuda
        and scale.is_cuda
        and e_ids.is_cuda
    ):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if x.shape[0] == 0 or e_ids.shape[0] == 0:
        return False
    if packed.dtype != torch.uint8 or scale.dtype != torch.uint8:
        return False
    k_half = packed.shape[2]
    k_scale = scale.shape[2]
    if k_scale <= 0 or k_half % k_scale != 0:
        return False
    gb = k_half // k_scale
    return gb > 0 and (gb & (gb - 1)) == 0 and (32 % gb == 0)


def _triton_mxfp4_grouped_linear(
    x: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    e_ids: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    max_m: int,
) -> torch.Tensor:
    c_cnt = e_ids.shape[0]
    m_tot, k_dim = x.shape
    _, n_dim, k_half = packed.shape
    k_scale = scale.shape[2]
    group_bytes = k_half // k_scale
    x_c = x.contiguous()
    with torch.cuda.device(x_c.device):
        out = torch.empty((m_tot, n_dim), dtype=x_c.dtype, device=x_c.device)
        if m_tot == 0 or c_cnt == 0 or max_m <= 0:
            return out
        block_m = 16 if max_m <= 16 else (32 if max_m <= 32 else 64)
        block_n, block_k = 64, 64
        max_m_tiles = (max_m + block_m - 1) // block_m
        grid = (c_cnt, max_m_tiles, (n_dim + block_n - 1) // block_n)
        _mxfp4_grouped_mm_fwd_kernel[grid](
            x_c,
            packed,
            scale,
            e_ids,
            starts,
            ends,
            out,
            n_dim,
            k_dim,
            k_half,
            k_scale,
            x_c.stride(0),
            x_c.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_BYTES=group_bytes,
        )
    return out


# ---------------------------------------------------------------------------
# E8M0 & dequant helpers
# ---------------------------------------------------------------------------


def e8m0_to_float(scale: torch.Tensor) -> torch.Tensor:
    """Convert ``uint8`` or ``float8_e8m0fnu`` E8M0 scale tensor to FP32 powers of two."""
    if scale.dtype == torch.uint8:
        s_i32 = scale.to(torch.int32)
        exp_bits = torch.where(
            s_i32 == 0, torch.full_like(s_i32, 0x00400000), s_i32 << 23
        )
        return exp_bits.view(torch.float32)
    return scale.float()


def scale_to_uint8(scale: torch.Tensor) -> torch.Tensor:
    """Bit-cast ``float8_e8m0fnu`` or ``uint8`` E8M0 scales to ``uint8``."""
    if scale.dtype == torch.uint8:
        return scale
    return scale.contiguous().view(torch.uint8)


def dequant_block_fp8_e8m0(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    block_size: int = _BLOCK_FP8_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantise 2-D block-FP8 (``F8_E4M3`` + ``F8_E8M0``) to ``out_dtype``."""
    if scale.dtype == torch.uint8:
        scale_f = e8m0_to_float(scale)
    else:
        scale_f = scale.float()
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    br = max(1, math.ceil(rows / scale_f.shape[0]))
    bc = max(1, math.ceil(cols / scale_f.shape[1]))
    if br == 1 and bc == 1 and block_size > 1:
        br = bc = block_size
    s_exp = (
        scale_f.repeat_interleave(br, dim=0)[:rows]
        .repeat_interleave(bc, dim=1)[:, :cols]
    )
    return (weight.float() * s_exp).to(out_dtype)


def _dequant_mxfp4_2d(
    packed: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """Dequantise one ``(N, K//2)`` uint8 + ``(N, K//32)`` uint8 MXFP4 expert."""
    n_blocks = scale.shape[-1]
    bytes_per_block = packed.shape[-1] // n_blocks
    blocked = packed.reshape(packed.shape[0], n_blocks, bytes_per_block)
    return f4.dequantize_mxfp4(
        blocked, scale, block_size=bytes_per_block * 2, out_dtype=out_dtype
    )


# ---------------------------------------------------------------------------
# Deterministic prime test & Engram hashing (matches DeepSeek-V4.1 inference)
# ---------------------------------------------------------------------------


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in small:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Build the Engram compressed vocabulary lookup table from ``tokenizer``."""
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def _compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, tokenizer_vocab_size: int
) -> torch.Tensor:
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64
        )
        rows.append(torch.tensor(values * 2 + 1, dtype=torch.int64))
    return torch.stack(rows)


# ---------------------------------------------------------------------------
# Configuration (PretrainedConfig subclass for HF / PEFT / Abliterix compat)
# ---------------------------------------------------------------------------


def is_deepseek_v41_config_dict(cfg: dict[str, Any] | None) -> bool:
    """Return True when a parsed ``config.json`` describes DeepSeek-V4.1."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("model_type") in {"deepseek_v41", "deepseek_v41_text"}:
        return True
    tc = cfg.get("text_config")
    return isinstance(tc, dict) and tc.get("model_type") in {
        "deepseek_v41",
        "deepseek_v41_text",
    }


class DeepseekV41Config(PretrainedConfig):
    """HuggingFace-compatible configuration for DeepSeek-V4.1-Flash."""

    model_type = "deepseek_v41"

    def __init__(
        self,
        vocab_size: int = 129280,
        hidden_size: int = 5120,
        moe_intermediate_size: int = 2304,
        num_hidden_layers: int = 40,
        num_attention_heads: int = 64,
        head_dim: int = 512,
        qk_rope_head_dim: int = 64,
        q_lora_rank: int = 1280,
        o_lora_rank: int = 1024,
        o_groups: int = 8,
        swiglu_limit: float = 10.0,
        rms_norm_eps: float = 1e-20,
        max_position_embeddings: int = 1048576,
        rope_theta: float = 10000.0,
        compress_rope_theta: float = 160000.0,
        rope_factor: float = 16.0,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        original_max_position_embeddings: int = 65536,
        n_routed_experts: int = 384,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 6,
        scoring_func: str = "sqrtsoftplus",
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 1.5,
        gate_temp: float = 1.0,
        sliding_window: int = 128,
        compress_ratios: list[int] | tuple[int, ...] | None = None,
        kv_source_layer_ids: list[int] | tuple[int, ...] = (2, 8, 14, 20),
        index_source_layer_ids: list[int] | tuple[int, ...] = (
            2,
            8,
            14,
            20,
            24,
            28,
            32,
            36,
        ),
        index_n_heads: int = 32,
        index_head_dim: int = 128,
        index_topk: int = 512,
        candidate_source_layer_id: int = 20,
        candidate_topk_blocks: int = 2048,
        candidate_block_size: int = 8,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        engram_layer_ids: list[int] | tuple[int, ...] = (),
        engram_num_embeddings: list[int] | tuple[int, ...] = (),
        engram_max_ngram_size: int = 4,
        engram_vocab_size: int = 16000000,
        engram_n_heads: int = 8,
        engram_head_dim: int = 256,
        engram_pad_token_id: int = 2,
        engram_compressed_vocab_size: int = 0,
        pad_token_id: int | None = 2,
        bos_token_id: int | None = 0,
        eos_token_id: int | None = 1,
        **kwargs: Any,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.head_dim = int(head_dim)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.q_lora_rank = int(q_lora_rank)
        self.o_lora_rank = int(o_lora_rank)
        self.o_groups = int(o_groups)
        self.swiglu_limit = float(swiglu_limit)
        self.rms_norm_eps = float(rms_norm_eps)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.compress_rope_theta = float(compress_rope_theta)
        self.rope_factor = float(rope_factor)
        self.beta_fast = float(beta_fast)
        self.beta_slow = float(beta_slow)
        self.original_max_position_embeddings = int(original_max_position_embeddings)
        self.n_routed_experts = int(n_routed_experts)
        self.n_shared_experts = int(n_shared_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.scoring_func = str(scoring_func)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.gate_temp = float(gate_temp)
        self.sliding_window = int(sliding_window)
        self.compress_ratios = tuple(
            int(x)
            for x in (
                compress_ratios
                if compress_ratios is not None
                else [0] * self.num_hidden_layers
            )
        )
        self.kv_source_layer_ids = tuple(int(x) for x in kv_source_layer_ids)
        self.index_source_layer_ids = tuple(int(x) for x in index_source_layer_ids)
        self.index_n_heads = int(index_n_heads)
        self.index_head_dim = int(index_head_dim)
        self.index_topk = int(index_topk)
        self.candidate_source_layer_id = int(candidate_source_layer_id)
        self.candidate_topk_blocks = int(candidate_topk_blocks)
        self.candidate_block_size = int(candidate_block_size)
        self.hc_mult = int(hc_mult)
        self.hc_sinkhorn_iters = int(hc_sinkhorn_iters)
        self.hc_eps = float(hc_eps)
        self.engram_layer_ids = tuple(int(x) for x in engram_layer_ids)
        self.engram_num_embeddings = tuple(int(x) for x in engram_num_embeddings)
        self.engram_max_ngram_size = int(engram_max_ngram_size)
        self.engram_vocab_size = int(engram_vocab_size)
        self.engram_n_heads = int(engram_n_heads)
        self.engram_head_dim = int(engram_head_dim)
        self.engram_pad_token_id = int(engram_pad_token_id)
        self.engram_compressed_vocab_size = int(engram_compressed_vocab_size)

    @classmethod
    def from_raw_dict(
        cls, raw: dict[str, Any], *, name_or_path: str = ""
    ) -> "DeepseekV41Config":
        tc = (
            raw.get("text_config")
            if isinstance(raw.get("text_config"), dict)
            else raw
        )
        rs = tc.get("rope_scaling") or {}
        n_layers = int(tc.get("num_hidden_layers", 40))
        cfg = cls(
            vocab_size=int(tc.get("vocab_size", 129280)),
            hidden_size=int(tc.get("hidden_size", 5120)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 2304)),
            num_hidden_layers=n_layers,
            num_attention_heads=int(tc.get("num_attention_heads", 64)),
            head_dim=int(tc.get("head_dim", 512)),
            qk_rope_head_dim=int(tc.get("qk_rope_head_dim", 64)),
            q_lora_rank=int(tc.get("q_lora_rank", 1280)),
            o_lora_rank=int(tc.get("o_lora_rank", 1024)),
            o_groups=int(tc.get("o_groups", 8)),
            swiglu_limit=float(tc.get("swiglu_limit", 10.0)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-20)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 1048576)),
            rope_theta=float(tc.get("rope_theta", 10000.0)),
            compress_rope_theta=float(tc.get("compress_rope_theta", 160000.0)),
            rope_factor=float(rs.get("factor", 16.0)),
            beta_fast=float(rs.get("beta_fast", 32.0)),
            beta_slow=float(rs.get("beta_slow", 1.0)),
            original_max_position_embeddings=int(
                rs.get("original_max_position_embeddings", 65536)
            ),
            n_routed_experts=int(tc.get("n_routed_experts", 384)),
            n_shared_experts=int(tc.get("n_shared_experts", 1)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 6)),
            scoring_func=str(tc.get("scoring_func", "sqrtsoftplus")),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", 1.5)),
            gate_temp=float(tc.get("gate_temp", 1.0)),
            sliding_window=int(tc.get("sliding_window", 128)),
            compress_ratios=tc.get("compress_ratios", [0] * n_layers),
            kv_source_layer_ids=tc.get("kv_source_layer_ids", ()),
            index_source_layer_ids=tc.get("index_source_layer_ids", ()),
            index_n_heads=int(tc.get("index_n_heads", 32)),
            index_head_dim=int(tc.get("index_head_dim", 128)),
            index_topk=int(tc.get("index_topk", 512)),
            candidate_source_layer_id=int(tc.get("candidate_source_layer_id", -1)),
            candidate_topk_blocks=int(tc.get("candidate_topk_blocks", 2048)),
            candidate_block_size=int(tc.get("candidate_block_size", 8)),
            hc_mult=int(tc.get("hc_mult", 4)),
            hc_sinkhorn_iters=int(tc.get("hc_sinkhorn_iters", 20)),
            hc_eps=float(tc.get("hc_eps", 1e-6)),
            engram_layer_ids=tc.get("engram_layer_ids", ()),
            engram_num_embeddings=tc.get("engram_num_embeddings", ()),
            engram_max_ngram_size=int(tc.get("engram_max_ngram_size", 4)),
            engram_vocab_size=int(tc.get("engram_vocab_size", 16000000)),
            engram_n_heads=int(tc.get("engram_n_heads", 8)),
            engram_head_dim=int(tc.get("engram_head_dim", 256)),
            engram_pad_token_id=int(tc.get("engram_pad_token_id", 2)),
            engram_compressed_vocab_size=int(
                tc.get("engram_compressed_vocab_size", 0)
            ),
            pad_token_id=raw.get("pad_token_id", tc.get("pad_token_id", 2)),
            bos_token_id=raw.get("bos_token_id", tc.get("bos_token_id", 0)),
            eos_token_id=raw.get("eos_token_id", tc.get("eos_token_id", 1)),
        )
        if name_or_path:
            cfg._name_or_path = name_or_path.rstrip("/")
        return cfg


# ---------------------------------------------------------------------------
# Incremental KV + Engram cache for fast left-padded batched generation
# ---------------------------------------------------------------------------


@dataclass
class DeepseekV41Cache:
    """Exact incremental state for CSA2 sliding-window, compressed KV, and Engram."""

    seq_len: int = 0
    pad_len: torch.Tensor | None = None  # [B] int64 leading pad count
    valid_len: torch.Tensor | None = None  # [B] int64 valid tokens seen
    engram_tail: torch.Tensor | None = None  # [B, max_ngram_size - 1] int64
    window_kv: dict[int, torch.Tensor] = field(default_factory=dict)
    compress_kv: dict[int, torch.Tensor | None] = field(default_factory=dict)
    compress_len: dict[int, torch.Tensor] = field(default_factory=dict)
    pending_x: dict[int, list[torch.Tensor]] = field(default_factory=dict)
    index_k: dict[int, torch.Tensor | None] = field(default_factory=dict)
    is_compileable: bool = False
    is_initialized: bool = True
    is_sliding: bool = False

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        return self.seq_len

    def get_max_cache_shape(self, layer_idx: int | None = 0) -> int | None:
        return None

    def crop(self, max_length: int) -> None:
        if max_length < self.seq_len:
            self.seq_len = max_length
            for k, v in list(self.window_kv.items()):
                self.window_kv[k] = v[:, :max_length]


# ---------------------------------------------------------------------------
# Engram conditional memory
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EngramLayout:
    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]
    n_heads: int
    head_dim: int

    @classmethod
    def from_config(cls, cfg: DeepseekV41Config) -> "EngramLayout | None":
        if not cfg.engram_layer_ids:
            return None
        primes, seen = [], set()
        for _ in cfg.engram_layer_ids:
            per_ngram = []
            for _ in range(cfg.engram_max_ngram_size - 1):
                sizes, current = [], cfg.engram_vocab_size - 1
                for _ in range(cfg.engram_n_heads):
                    current = _find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=cfg.engram_max_ngram_size,
            layer_ids=cfg.engram_layer_ids,
            num_embeddings=cfg.engram_num_embeddings,
            primes=tuple(primes),
            n_heads=cfg.engram_n_heads,
            head_dim=cfg.engram_head_dim,
        )


class NgramHashComputer(nn.Module):
    """Exact left-padding- and incremental-decode-aware n-gram hasher."""

    def __init__(
        self,
        cfg: DeepseekV41Config,
        layout: EngramLayout,
        token_map: list[int],
        vocab_size: int,
    ):
        super().__init__()
        self.layout = layout
        if (
            cfg.engram_compressed_vocab_size
            and vocab_size != cfg.engram_compressed_vocab_size
        ):
            raise ValueError(
                f"Engram compressed vocab size mismatch: got {vocab_size}, "
                f"expected {cfg.engram_compressed_vocab_size}"
            )
        self.pad_id = int(token_map[cfg.engram_pad_token_id])
        flat = [
            [p for per_ngram in layer for p in per_ngram] for layer in layout.primes
        ]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        multipliers = _compute_hash_multipliers(
            layout.layer_ids, layout.max_ngram_size, vocab_size
        )
        self.register_buffer(
            "primes", torch.tensor(layout.primes, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "offsets",
            torch.tensor(np.array(offsets), dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer("multipliers", multipliers, persistent=False)
        self.register_buffer(
            "token_map", torch.tensor(token_map, dtype=torch.int64), persistent=False
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        step_valid_mask: torch.Tensor | None = None,
        cache: DeepseekV41Cache | None = None,
    ) -> torch.Tensor:
        """Return hash IDs ``[B, S, n_engram_layers, n_hash_cols]``."""
        dev = self.token_map.device
        ids = input_ids.to(device=dev, dtype=torch.long)
        batch, seqlen = ids.shape
        compressed = self.token_map[ids]
        if step_valid_mask is not None:
            valid = step_valid_mask.to(device=dev, dtype=torch.bool)
            compressed = torch.where(valid, compressed, self.pad_id)

        tail_len = self.layout.max_ngram_size - 1
        if cache is not None and cache.engram_tail is not None:
            prefix = cache.engram_tail.to(device=dev, dtype=torch.long)
        else:
            prefix = torch.full((batch, tail_len), self.pad_id, dtype=torch.long, device=dev)

        full = torch.cat([prefix, compressed], dim=1)  # [B, tail_len + S]
        if cache is not None:
            cache.engram_tail = full[:, -tail_len:].detach().clone()

        base_pos = torch.arange(tail_len, tail_len + seqlen, device=dev).unsqueeze(0).expand(batch, seqlen)
        tokens = [full.gather(1, base_pos - shift) for shift in range(self.layout.max_ngram_size)]
        tokens_t = torch.stack(tokens, dim=-1)  # [B, S, max_ngram_size]
        products = tokens_t.unsqueeze(2) * self.multipliers
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


class FrozenFP8EngramEmbedding(nn.Module):
    """Frozen FP8 (``F8_E4M3`` + ``F8_E8M0``) Engram table (HBM-sharded or CPU mmap)."""

    def __init__(self, block_size: int = _BLOCK_FP8_SIZE):
        super().__init__()
        self.block_size = block_size
        self._shards: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        self._total_rows: int = 0
        self._dim: int = 0

    def load_single(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        n_rows, dim = int(weight.shape[0]), int(weight.shape[1])
        self._shards = [(0, n_rows, weight, scale_to_uint8(scale))]
        self._total_rows = n_rows
        self._dim = dim

    def load_sharded(
        self, weight: torch.Tensor, scale: torch.Tensor, devices: list[torch.device]
    ) -> None:
        n_rows, dim = int(weight.shape[0]), int(weight.shape[1])
        s_u8 = scale_to_uint8(scale)
        n_dev = len(devices)
        chunk = math.ceil(n_rows / n_dev)
        shards: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        for idx, dev in enumerate(devices):
            lo = idx * chunk
            hi = min(n_rows, lo + chunk)
            if lo >= hi:
                break
            w_s = weight[lo:hi].to(
                device=dev, non_blocking=(dev.type == "cuda")
            ).contiguous()
            sc_s = s_u8[lo:hi].to(
                device=dev, non_blocking=(dev.type == "cuda")
            ).contiguous()
            shards.append((lo, hi, w_s, sc_s))
        self._shards = shards
        self._total_rows = n_rows
        self._dim = dim

    @torch.no_grad()
    def forward(
        self, indices: torch.Tensor, out_device: torch.device, out_dtype: torch.dtype
    ) -> torch.Tensor:
        if len(self._shards) == 1:
            _, _, w, s = self._shards[0]
            idx = indices.to(device=w.device, dtype=torch.long)
            vals = (
                F.embedding(idx, w.view(torch.uint8))
                .view(w.dtype)
                .float()
                .unflatten(-1, (-1, self.block_size))
            )
            sc = e8m0_to_float(F.embedding(idx, s)).unsqueeze(-1)
            out = (vals * sc).flatten(-2).to(out_dtype)
            return out.to(device=out_device, non_blocking=(out_device.type == "cuda"))

        flat = indices.reshape(-1)
        out_flat = torch.zeros(
            (flat.numel(), self._dim), dtype=out_dtype, device=out_device
        )
        for lo, hi, w, s in self._shards:
            dev = w.device
            f_dev = flat.to(device=dev, dtype=torch.long)
            mask = (f_dev >= lo) & (f_dev < hi)
            if not bool(mask.any()):
                continue
            pos = mask.nonzero(as_tuple=False).squeeze(-1)
            local_ids = f_dev[pos] - lo
            vals = (
                F.embedding(local_ids, w.view(torch.uint8))
                .view(w.dtype)
                .float()
                .unflatten(-1, (-1, self.block_size))
            )
            sc = e8m0_to_float(F.embedding(local_ids, s)).unsqueeze(-1)
            gathered = (vals * sc).flatten(-2).to(out_dtype)
            out_flat.index_copy_(
                0, pos.to(device=out_device), gathered.to(device=out_device)
            )
        return out_flat.view(*indices.shape, self._dim)


class DeepseekV41Engram(nn.Module):
    """DeepSeek-V4.1 conditional n-gram memory layer."""

    def __init__(
        self,
        cfg: DeepseekV41Config,
        layer_id: int,
        layout: EngramLayout,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.layer_hash_index = layout.layer_ids.index(layer_id)
        self.dim = cfg.hidden_size
        self.hc_mult = cfg.hc_mult
        self.eps = cfg.rms_norm_eps
        self.clamp_value = 1e-6
        self.embed = FrozenFP8EngramEmbedding()
        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self.wkv = nn.Linear(
            n_hash_cols * layout.head_dim,
            self.dim * (self.hc_mult + 1),
            bias=False,
            dtype=dtype,
        )
        self.q_weight = nn.Parameter(
            torch.ones(self.hc_mult, self.dim, dtype=dtype), requires_grad=False
        )
        self.k_weight = nn.Parameter(
            torch.ones(self.hc_mult, self.dim, dtype=dtype), requires_grad=False
        )

    def forward(self, x: torch.Tensor, hash_ids: torch.Tensor) -> torch.Tensor:
        dev = self.wkv.weight.device
        emb = self.embed(
            hash_ids, out_device=dev, out_dtype=self.wkv.weight.dtype
        ).flatten(-2)
        kv = self.wkv(emb)
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        val_f = value.float().unsqueeze(-2)
        key_rstd = torch.rsqrt(key.square().mean(-1) + self.eps)
        wk = (self.q_weight.float() * self.k_weight.float()) * key

        h = x.float()
        h_rstd = torch.rsqrt(h.square().mean(-1) + self.eps)
        dot = (h * wk).sum(-1) * (h_rstd * key_rstd) * (self.dim ** -0.5)
        gate = torch.sigmoid(
            torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot)
        )
        return (h + gate.unsqueeze(-1) * val_f).to(x.dtype)


# ---------------------------------------------------------------------------
# Norms, RoPE (per-batch positions), Hyper-Connections
# ---------------------------------------------------------------------------


class DeepseekV41RMSNorm(nn.Module):
    def __init__(
        self, dim: int, eps: float = 1e-20, dtype: torch.dtype = torch.bfloat16
    ):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _precompute_freqs_cis(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    freqs = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    )
    if original_seq_len > 0:

        def _corrected_dim(rotations: float) -> float:
            return (
                dim
                * math.log(original_seq_len / (rotations * 2 * math.pi))
                / (2 * math.log(base))
            )

        low = max(math.floor(_corrected_dim(beta_fast)), 0)
        high = min(math.ceil(_corrected_dim(beta_slow)), dim - 1)
        ramp = (
            (torch.arange(dim // 2, dtype=torch.float32, device=device) - low)
            / max(high - low, 1e-3)
        ).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    t = torch.arange(seqlen, dtype=torch.float32, device=device)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    """Apply adjacent-pair RoPE. ``freqs_cis`` is ``[S, D/2]`` or ``[B, S, D/2]``."""
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if fc.ndim == 2:
        if xc.ndim == 3:
            fc = fc.view(1, xc.size(1), xc.size(-1))
        else:
            fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    else:
        if xc.ndim == 4:
            fc = fc.unsqueeze(2)
    return torch.view_as_real(xc * fc).flatten(-2).to(x.dtype)


def apply_rope_tail(
    x: torch.Tensor, rope_dim: int, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    nope, rope = x.split([x.size(-1) - rope_dim, rope_dim], dim=-1)
    return torch.cat([nope, apply_rotary_emb(rope, freqs_cis, inverse=inverse)], dim=-1)


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(
        mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1]
        + hc_base[hc_mult : 2 * hc_mult]
    )
    comb = (
        mixes[..., 2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult)) * hc_scale[2]
        + hc_base[2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult))
    )
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


# ---------------------------------------------------------------------------
# CSA2 Compressor, Two-Level Indexer, Sparse Attention with attn_sink
# ---------------------------------------------------------------------------


def _window_topk_idxs(
    window_size: int,
    q_raw_start: int,
    seqlen: int,
    pad_len: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Sliding-window key indices ``[B, S, W_eff]`` masking left-padded tokens."""
    bsz = pad_len.shape[0]
    total_raw = q_raw_start + seqlen
    w_eff = min(total_raw, window_size)
    q_raw = torch.arange(q_raw_start, total_raw, device=device)  # [S]
    offsets = torch.arange(w_eff, device=device)  # [W_eff]
    start = (q_raw - window_size + 1).clamp_min(0).unsqueeze(1)  # [S, 1]
    idxs = start + offsets.unsqueeze(0)  # [S, W_eff]
    # Broadcast across batch and mask out both causal future (> q_raw) and
    # leading left-pad slots (< pad_len[b]).
    idxs_b = idxs.unsqueeze(0).expand(bsz, -1, -1)
    valid = (idxs_b <= q_raw.view(1, seqlen, 1)) & (
        idxs_b >= pad_len.to(device).view(bsz, 1, 1)
    )
    return torch.where(valid, idxs_b, -1).int().contiguous()


class DeepseekV41Compressor(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, layer_id: int, dtype: torch.dtype):
        super().__init__()
        self.compress_ratio = cfg.compress_ratios[layer_id]
        self.head_dim = cfg.head_dim
        self.norm = DeepseekV41RMSNorm(self.head_dim, cfg.rms_norm_eps, dtype=dtype)
        w_dt = torch.float32 if self.compress_ratio > 1 else dtype
        self.wkv = nn.Linear(cfg.hidden_size, self.head_dim, bias=False, dtype=w_dt)
        self.wgate = (
            nn.Linear(cfg.hidden_size, self.head_dim, bias=False, dtype=torch.float32)
            if self.compress_ratio > 1
            else None
        )

    def compress_sequence(self, x_valid: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Compress a single unpadded valid sequence ``[L, H]``.

        Returns ``(latent [C, D] or None, leftover_x [L % ratio, H])``.
        """
        ratio = self.compress_ratio
        length = x_valid.shape[0]
        if ratio == 1:
            if length == 0:
                return None, x_valid
            return self.norm(self.wkv(x_valid.to(self.wkv.weight.dtype))), x_valid[:0]
        rem = length % ratio
        cutoff = length - rem
        leftover = x_valid[cutoff:]
        if cutoff == 0:
            return None, leftover
        xf = x_valid[:cutoff].float()
        kv = self.wkv(xf).unflatten(0, (-1, ratio))  # [C, ratio, D]
        score = self.wgate(xf).unflatten(0, (-1, ratio))
        pooled = (kv * score.softmax(dim=1)).sum(dim=1)
        return self.norm(pooled.to(x_valid.dtype)), leftover


def _select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1).clamp_min(0) // block_size
    block_ids = torch.arange(num_blocks, device=logits.device).view(1, 1, num_blocks)
    scores = scores.masked_fill(block_ids == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(
        -1, top.indices, top.values > -torch.inf
    )
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


class DeepseekV41Indexer(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, layer_id: int, dtype: torch.dtype):
        super().__init__()
        self.layer_id = layer_id
        self.owns_k = layer_id in cfg.kv_source_layer_ids
        self.compress_ratio = cfg.compress_ratios[layer_id]
        self.is_candidate_source = layer_id == cfg.candidate_source_layer_id
        self.uses_candidates = 0 <= cfg.candidate_source_layer_id < layer_id
        self.candidate_topk_blocks = cfg.candidate_topk_blocks
        self.candidate_block_size = cfg.candidate_block_size
        self.n_heads = cfg.index_n_heads
        self.index_head_dim = cfg.index_head_dim
        self.rope_head_dim = cfg.qk_rope_head_dim
        self.index_topk = cfg.index_topk
        self.softmax_scale = self.index_head_dim ** -0.5
        self.wq_b = nn.Linear(
            cfg.q_lora_rank,
            self.n_heads * self.index_head_dim,
            bias=False,
            dtype=dtype,
        )
        self.weights_proj = nn.Linear(
            cfg.hidden_size, self.n_heads, bias=False, dtype=dtype
        )
        if self.owns_k:
            self.wk = nn.Linear(
                cfg.head_dim, self.index_head_dim, bias=False, dtype=dtype
            )
            self.k_norm = DeepseekV41RMSNorm(
                self.index_head_dim, cfg.rms_norm_eps, dtype=dtype
            )

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        q_pos: torch.Tensor,  # [B, S] logical positions
        q_valid: torch.Tensor,  # [B, S] bool
        freqs_table: torch.Tensor,
        offset: int,
        shared: dict[str, Any],
        cache: DeepseekV41Cache | None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        ratio, rd = self.compress_ratio, self.rope_head_dim
        dev = x.device

        # Update cached index_k whenever this layer owns compressed KV keys.
        if self.owns_k:
            new_latent = shared.get("_new_latent_per_b")
            prev_k = cache.index_k.get(self.layer_id) if cache is not None else None
            c_lens = shared["compress_len"]  # [B] int64
            max_c = int(c_lens.max().item()) if c_lens.numel() > 0 else 0
            if max_c > 0 and isinstance(new_latent, tuple) and new_latent[0] == "batched_step":
                _, lat_all, start_c_t, b_idx_t = new_latent
                k_out = torch.zeros(
                    (bsz, max_c, self.index_head_dim), dtype=x.dtype, device=dev
                )
                if prev_k is not None and prev_k.shape[1] > 0:
                    copy_len = min(int(prev_k.shape[1]), max_c)
                    k_out[:, :copy_len] = prev_k[:, :copy_len].to(dev)
                if b_idx_t.numel() > 0:
                    lat_dev = lat_all.to(dev)
                    sc_dev = start_c_t.to(dev)
                    bi_dev = b_idx_t.to(dev)
                    kb = self.k_norm(self.wk(lat_dev))
                    kb = apply_rope_tail(
                        kb.unsqueeze(1), rd, freqs_table[sc_dev * ratio].unsqueeze(1)
                    ).squeeze(1)
                    k_out[bi_dev, sc_dev] = kb
                shared["index_k"] = k_out
                if cache is not None:
                    cache.index_k[self.layer_id] = k_out
            elif max_c > 0 and new_latent is not None:
                k_out = torch.zeros(
                    (bsz, max_c, self.index_head_dim), dtype=x.dtype, device=dev
                )
                if prev_k is not None and prev_k.shape[1] > 0:
                    prev_dev = prev_k.to(dev)
                    copy_len = min(int(prev_dev.shape[1]), max_c)
                    k_out[:, :copy_len] = prev_dev[:, :copy_len]
                for b in range(bsz):
                    lat_b, start_c = new_latent[b]
                    if lat_b is not None and lat_b.shape[0] > 0:
                        n_new = lat_b.shape[0]
                        kb = self.k_norm(self.wk(lat_b.to(dev)))
                        c_pos = (
                            torch.arange(start_c, start_c + n_new, device=dev) * ratio
                        )
                        kb = apply_rope_tail(
                            kb.unsqueeze(0), rd, freqs_table[c_pos]
                        ).squeeze(0)
                        k_out[b, start_c : start_c + n_new] = kb
                shared["index_k"] = k_out
                if cache is not None:
                    cache.index_k[self.layer_id] = k_out
            elif prev_k is not None:
                shared["index_k"] = prev_k.to(dev)
            else:
                shared["index_k"] = None

        c_kv = shared.get("compress_kv")
        compress_len = c_kv.shape[1] if c_kv is not None else 0
        if compress_len == 0:
            return torch.empty((bsz, seqlen, 0), dtype=torch.int32, device=dev)

        # Reachable compressed count per (b, s): (q_pos + 1) // ratio when valid else 0.
        reachable = torch.where(
            q_valid, (q_pos + 1) // ratio, torch.zeros_like(q_pos)
        ).unsqueeze(-1)  # [B, S, 1]

        # Exact dense causal shortcut when all compressed positions fit in index_topk.
        if (
            compress_len <= self.index_topk
            and not self.is_candidate_source
            and (not self.uses_candidates or shared.get("candidates") is None)
        ):
            grid = torch.arange(compress_len, device=dev).view(1, 1, compress_len)
            idxs = torch.where(grid < reachable, grid + offset, -1).int()
            return idxs.contiguous()

        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.index_head_dim))
        q = apply_rope_tail(q, rd, freqs_table[q_pos])
        index_k = shared["index_k"].to(device=dev, dtype=q.dtype)
        weights = self.weights_proj(x).float() * (
            self.softmax_scale * (self.n_heads ** -0.5)
        )
        index_score = torch.einsum("bshd,btd->bsht", q.float(), index_k.float())
        index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
        grid = torch.arange(compress_len, device=dev).view(1, 1, compress_len)
        index_score = index_score.masked_fill(grid >= reachable, -torch.inf)

        if self.is_candidate_source:
            if compress_len <= self.candidate_topk_blocks * self.candidate_block_size:
                shared["candidates"] = None
            else:
                shared["candidates"] = _select_candidate_blocks(
                    index_score,
                    reachable,
                    self.candidate_topk_blocks,
                    self.candidate_block_size,
                )
        elif self.uses_candidates and shared.get("candidates") is not None:
            index_score = index_score.masked_fill(
                ~shared["candidates"].to(dev), -torch.inf
            )

        topk = min(self.index_topk, compress_len)
        idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        return torch.where(idxs < reachable, idxs + offset, -1).int()


def sparse_attn_with_sink(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
    *,
    q_chunk: int = 64,
) -> torch.Tensor:
    """Exact MQA sparse attention with per-head ``attn_sink`` logit bias."""
    bsz, seqlen, n_heads, head_dim = q.shape
    sink = attn_sink.float().view(1, 1, n_heads, 1)
    out_chunks = []
    for s0 in range(0, seqlen, q_chunk):
        s1 = min(seqlen, s0 + q_chunk)
        q_c = q[:, s0:s1]
        idx_c = topk_idxs[:, s0:s1]
        valid = idx_c >= 0
        safe_idx = idx_c.clamp_min(0).long()
        flat_idx = safe_idx.reshape(bsz, -1)
        kv_g = kv.gather(
            1, flat_idx.unsqueeze(-1).expand(-1, -1, head_dim)
        ).view(bsz, s1 - s0, idx_c.size(-1), head_dim)
        scores = (
            torch.einsum("bchd,bckd->bchk", q_c.float(), kv_g.float()) * softmax_scale
        )
        scores = scores.masked_fill(~valid.unsqueeze(2), -torch.inf)
        max_s = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
        exp_s = torch.where(
            valid.unsqueeze(2), torch.exp(scores - max_s), torch.zeros_like(scores)
        )
        denom = exp_s.sum(dim=-1, keepdim=True) + torch.exp(sink - max_s)
        probs = (exp_s / denom).to(kv_g.dtype)
        o_c = torch.einsum("bchk,bckd->bchd", probs, kv_g)
        out_chunks.append(o_c)
    return torch.cat(out_chunks, dim=1)


class DeepseekV41GroupedWoA(nn.Module):
    """Block-diagonal grouped ``wo_a`` projection."""

    def __init__(
        self, n_groups: int, o_lora_rank: int, group_dim: int, dtype: torch.dtype
    ):
        super().__init__()
        self.n_groups = n_groups
        self.o_lora_rank = o_lora_rank
        self.group_dim = group_dim
        self.weight = nn.Parameter(
            torch.empty((n_groups * o_lora_rank, group_dim), dtype=dtype),
            requires_grad=False,
        )

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = o.shape[0], o.shape[1]
        o_g = o.view(bsz, seqlen, self.n_groups, self.group_dim)
        w = self.weight.view(self.n_groups, self.o_lora_rank, self.group_dim)
        return torch.einsum("bsgd,grd->bsgr", o_g, w).flatten(2)


class DeepseekV41Attention(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, layer_id: int, dtype: torch.dtype):
        super().__init__()
        self.layer_id = layer_id
        self.n_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.rope_head_dim = cfg.qk_rope_head_dim
        self.n_groups = cfg.o_groups
        self.o_lora_rank = cfg.o_lora_rank
        self.window_size = cfg.sliding_window
        self.compress_ratio = (
            cfg.compress_ratios[layer_id]
            if layer_id < len(cfg.compress_ratios)
            else 0
        )
        self.softmax_scale = self.head_dim ** -0.5

        self.attn_sink = nn.Parameter(
            torch.zeros(self.n_heads, dtype=torch.float32), requires_grad=False
        )
        self.wq_a = nn.Linear(
            cfg.hidden_size, cfg.q_lora_rank, bias=False, dtype=dtype
        )
        self.q_norm = DeepseekV41RMSNorm(
            cfg.q_lora_rank, cfg.rms_norm_eps, dtype=dtype
        )
        self.wq_b = nn.Linear(
            cfg.q_lora_rank, self.n_heads * self.head_dim, bias=False, dtype=dtype
        )
        self.wkv = nn.Linear(cfg.hidden_size, self.head_dim, bias=False, dtype=dtype)
        self.kv_norm = DeepseekV41RMSNorm(
            self.head_dim, cfg.rms_norm_eps, dtype=dtype
        )
        group_dim = (self.n_heads * self.head_dim) // self.n_groups
        self.wo_a = DeepseekV41GroupedWoA(
            self.n_groups, self.o_lora_rank, group_dim, dtype=dtype
        )
        self.wo_b = nn.Linear(
            self.n_groups * self.o_lora_rank, cfg.hidden_size, bias=False, dtype=dtype
        )

        self.is_kv_source = layer_id in cfg.kv_source_layer_ids
        self.is_index_source = layer_id in cfg.index_source_layer_ids
        self.compressor = (
            DeepseekV41Compressor(cfg, layer_id, dtype=dtype)
            if self.is_kv_source
            else None
        )
        self.indexer = (
            DeepseekV41Indexer(cfg, layer_id, dtype=dtype)
            if self.is_index_source
            else None
        )

        self._rope_orig_len = (
            cfg.original_max_position_embeddings if self.compress_ratio else 0
        )
        self._rope_theta = (
            cfg.compress_rope_theta if self.compress_ratio else cfg.rope_theta
        )
        self._rope_factor = cfg.rope_factor
        self._beta_fast = cfg.beta_fast
        self._beta_slow = cfg.beta_slow
        self._freqs_cache: torch.Tensor | None = None

    def _freqs(self, max_pos: int, device: torch.device) -> torch.Tensor:
        need = max_pos + 1
        if (
            self._freqs_cache is None
            or self._freqs_cache.size(0) < need
            or self._freqs_cache.device != device
        ):
            cap = max(need, 2048)
            self._freqs_cache = _precompute_freqs_cis(
                self.rope_head_dim,
                cap,
                self._rope_orig_len,
                self._rope_theta,
                self._rope_factor,
                self._beta_fast,
                self._beta_slow,
                device=device,
            )
        return self._freqs_cache

    def _update_compressed_kv(
        self,
        x: torch.Tensor,
        q_valid: torch.Tensor,
        freqs_table: torch.Tensor,
        cache: DeepseekV41Cache | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, Any]:
        assert self.compressor is not None
        bsz, seqlen, _ = x.shape
        dev = x.device
        ratio = self.compress_ratio
        rd = self.rope_head_dim

        prev_ckv = cache.compress_kv.get(self.layer_id) if cache is not None else None
        prev_clen = cache.compress_len.get(self.layer_id) if cache is not None else None
        prev_pending = (
            cache.pending_x.get(self.layer_id) if cache is not None else None
        )

        # Fast vectorized decode path (seqlen == 1) avoids O(B) per-item CUDA syncs.
        if seqlen == 1 and cache is not None and prev_clen is not None:
            prev_clen_dev = prev_clen.to(dev)
            valid_1d = q_valid[:, 0]
            if ratio == 1:
                b_idx = torch.arange(bsz, device=dev)[valid_1d]
                c_lens_t = prev_clen_dev + valid_1d.long()
                max_c = int(c_lens_t.max().item()) if bsz > 0 else 0
                lat_sel = (
                    self.compressor.norm(
                        self.compressor.wkv(x[b_idx, 0].to(self.compressor.wkv.weight.dtype))
                    )
                    if b_idx.numel() > 0
                    else x.new_empty((0, self.head_dim))
                )
                start_sel = prev_clen_dev[b_idx]
                if max_c == 0:
                    c_kv = None
                else:
                    c_kv = torch.zeros((bsz, max_c, self.head_dim), dtype=x.dtype, device=dev)
                    if prev_ckv is not None and prev_ckv.shape[1] > 0:
                        copy_len = min(int(prev_ckv.shape[1]), max_c)
                        c_kv[:, :copy_len] = prev_ckv[:, :copy_len].to(dev)
                    if b_idx.numel() > 0:
                        ckv_new = apply_rope_tail(
                            lat_sel.unsqueeze(1), rd, freqs_table[start_sel].unsqueeze(1)
                        ).squeeze(1)
                        c_kv[b_idx, start_sel] = ckv_new
                cache.compress_kv[self.layer_id] = c_kv
                cache.compress_len[self.layer_id] = c_lens_t
                return c_kv, c_lens_t, ("batched_step", lat_sel, start_sel, b_idx)

            if ratio == 2 and prev_pending is not None:
                valid_list = valid_1d.tolist()
                new_pending: list[torch.Tensor] = list(prev_pending)
                ready_bs: list[int] = []
                pair_prev: list[torch.Tensor] = []
                for b in range(bsz):
                    if not valid_list[b]:
                        continue
                    pb = prev_pending[b]
                    if pb.shape[0] == 1:
                        ready_bs.append(b)
                        pair_prev.append(pb[0])
                        new_pending[b] = x[b, :0].detach()
                    else:
                        new_pending[b] = x[b, :1].detach()

                if ready_bs:
                    b_idx = torch.tensor(ready_bs, dtype=torch.long, device=dev)
                    x0 = torch.stack(pair_prev, dim=0).to(device=dev, dtype=torch.float32)
                    x1 = x[b_idx, 0].float()
                    xp = torch.stack([x0, x1], dim=1)  # [K, 2, H]
                    kv = self.compressor.wkv(xp)  # [K, 2, D]
                    score = self.compressor.wgate(xp)  # [K, 2, D]
                    pooled = (kv * score.softmax(dim=1)).sum(dim=1)
                    lat_sel = self.compressor.norm(pooled.to(x.dtype))
                    start_sel = prev_clen_dev[b_idx]
                    c_lens_t = prev_clen_dev.clone()
                    c_lens_t[b_idx] += 1
                else:
                    b_idx = torch.empty((0,), dtype=torch.long, device=dev)
                    lat_sel = x.new_empty((0, self.head_dim))
                    start_sel = torch.empty((0,), dtype=torch.long, device=dev)
                    c_lens_t = prev_clen_dev

                max_c = int(c_lens_t.max().item()) if bsz > 0 else 0
                if max_c == 0:
                    c_kv = None
                elif not ready_bs and prev_ckv is not None:
                    c_kv = prev_ckv.to(dev)
                else:
                    c_kv = torch.zeros((bsz, max_c, self.head_dim), dtype=x.dtype, device=dev)
                    if prev_ckv is not None and prev_ckv.shape[1] > 0:
                        copy_len = min(int(prev_ckv.shape[1]), max_c)
                        c_kv[:, :copy_len] = prev_ckv[:, :copy_len].to(dev)
                    if ready_bs:
                        ckv_new = apply_rope_tail(
                            lat_sel.unsqueeze(1), rd, freqs_table[start_sel * ratio].unsqueeze(1)
                        ).squeeze(1)
                        c_kv[b_idx, start_sel] = ckv_new
                cache.compress_kv[self.layer_id] = c_kv
                cache.compress_len[self.layer_id] = c_lens_t
                cache.pending_x[self.layer_id] = new_pending
                return c_kv, c_lens_t, ("batched_step", lat_sel, start_sel, b_idx)

        prev_clen_list = prev_clen.tolist() if prev_clen is not None else [0] * bsz
        new_latents: list[tuple[torch.Tensor | None, int]] = []
        new_pending = []
        new_clens: list[int] = []

        for b in range(bsz):
            start_c = int(prev_clen_list[b])
            valid_b = q_valid[b]
            xb = x[b][valid_b]  # [L_new_valid, H]
            if prev_pending is not None and prev_pending[b].shape[0] > 0:
                xb = torch.cat([prev_pending[b].to(dev), xb], dim=0)
            lat_b, left_b = self.compressor.compress_sequence(xb)
            n_new = int(lat_b.shape[0]) if lat_b is not None else 0
            new_latents.append((lat_b, start_c))
            new_pending.append(left_b.detach())
            new_clens.append(start_c + n_new)

        c_lens_t = torch.tensor(new_clens, dtype=torch.long, device=dev)
        max_c = max(new_clens) if new_clens else 0
        if max_c == 0:
            c_kv = None
        else:
            c_kv = torch.zeros((bsz, max_c, self.head_dim), dtype=x.dtype, device=dev)
            if prev_ckv is not None and prev_ckv.shape[1] > 0:
                prev_dev = prev_ckv.to(dev)
                copy_len = min(int(prev_dev.shape[1]), max_c)
                c_kv[:, :copy_len] = prev_dev[:, :copy_len]
            for b in range(bsz):
                lat_b, start_c = new_latents[b]
                if lat_b is not None and lat_b.shape[0] > 0:
                    n_new = lat_b.shape[0]
                    c_pos = (
                        torch.arange(start_c, start_c + n_new, device=dev) * ratio
                    )
                    ckv_b = apply_rope_tail(
                        lat_b.unsqueeze(0), rd, freqs_table[c_pos]
                    ).squeeze(0)
                    c_kv[b, start_c : start_c + n_new] = ckv_b

        if cache is not None:
            cache.compress_kv[self.layer_id] = c_kv
            cache.compress_len[self.layer_id] = c_lens_t
            cache.pending_x[self.layer_id] = new_pending

        return c_kv, c_lens_t, new_latents

    def forward(
        self,
        x: torch.Tensor,
        q_pos: torch.Tensor,
        q_valid: torch.Tensor,
        pad_len: torch.Tensor,
        q_raw_start: int,
        shared: dict[str, Any],
        cache: DeepseekV41Cache | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        dev = x.device
        max_pos = int(q_pos.max().item()) if q_pos.numel() > 0 else 0
        freqs_table = self._freqs(max_pos, dev)
        q_freqs = freqs_table[q_pos]  # [B, S, rd/2]
        rd = self.rope_head_dim

        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        q = apply_rope_tail(q, rd, q_freqs)

        kv_new = self.kv_norm(self.wkv(x))
        kv_new = apply_rope_tail(kv_new, rd, q_freqs)
        if cache is not None and self.layer_id in cache.window_kv:
            kv = torch.cat([cache.window_kv[self.layer_id].to(dev), kv_new], dim=1)
        else:
            kv = kv_new
        if cache is not None:
            cache.window_kv[self.layer_id] = kv

        topk_idxs = _window_topk_idxs(
            self.window_size, q_raw_start, seqlen, pad_len, dev
        )

        if self.compress_ratio:
            if self.is_kv_source and self.compressor is not None:
                c_kv, c_lens, new_latents = self._update_compressed_kv(
                    x, q_valid, freqs_table, cache
                )
                shared["compress_kv"] = c_kv
                shared["compress_len"] = c_lens
                shared["_new_latent_per_b"] = new_latents
            else:
                shared["_new_latent_per_b"] = None

            if self.is_index_source and self.indexer is not None:
                c_idxs = self.indexer(
                    x,
                    qr,
                    q_pos,
                    q_valid,
                    freqs_table,
                    kv.size(1),
                    shared,
                    cache,
                )
                shared["topk_idxs"] = c_idxs
            else:
                c_idxs = shared["topk_idxs"].to(dev)

            c_kv_cur = shared.get("compress_kv")
            if c_kv_cur is not None and c_idxs.size(-1) > 0:
                c_kv_cur = c_kv_cur.to(device=dev, dtype=kv.dtype)
                kv = torch.cat([kv, c_kv_cur], dim=1)
                topk_idxs = torch.cat([topk_idxs, c_idxs], dim=-1)

        o = sparse_attn_with_sink(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        o = apply_rope_tail(o, rd, q_freqs, inverse=True)
        return self.wo_b(self.wo_a(o))


# ---------------------------------------------------------------------------
# Frozen MXFP4 Routed MoE + BF16 Shared Expert
# ---------------------------------------------------------------------------


def _clamped_swiglu(
    g_raw: torch.Tensor, u_raw: torch.Tensor, limit: float
) -> torch.Tensor:
    g = g_raw.float()
    u = u_raw.float()
    if limit > 0:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return F.silu(g) * u


class DeepseekV41Gate(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, dtype: torch.dtype):
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.score_func = cfg.scoring_func
        self.gate_temp = cfg.gate_temp
        self.norm_topk_prob = cfg.norm_topk_prob
        self.route_scale = cfg.routed_scaling_factor
        self.weight = nn.Parameter(
            torch.empty((cfg.n_routed_experts, cfg.hidden_size), dtype=dtype),
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            torch.zeros(cfg.n_routed_experts, dtype=torch.float32),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.linear(x.float(), self.weight.float()) / self.gate_temp
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        indices = (scores + self.bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.route_scale
        return weights, indices


class DeepseekV41SharedExpert(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, dtype: torch.dtype):
        super().__init__()
        self.swiglu_limit = cfg.swiglu_limit
        self.w1 = nn.Linear(
            cfg.hidden_size, cfg.moe_intermediate_size, bias=False, dtype=dtype
        )
        self.w2 = nn.Linear(
            cfg.moe_intermediate_size, cfg.hidden_size, bias=False, dtype=dtype
        )
        self.w3 = nn.Linear(
            cfg.hidden_size, cfg.moe_intermediate_size, bias=False, dtype=dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        act = _clamped_swiglu(self.w1(x), self.w3(x), self.swiglu_limit)
        return self.w2(act.to(x.dtype))


class FrozenMXFP4Experts(nn.Module):
    """Frozen OCP MXFP4 routed experts container.

    Exposing the combined routed output from this dedicated submodule lets
    ``abliterix.core.frozen_experts`` attach forward-time EGA directly onto
    ``layer.ffn.experts`` without unpacking or mutating the 269 GiB 4-bit
    expert weights.
    """

    per_expert_name_template: str = "layers.{layer}.ffn.experts.{expert}.w2"

    def __init__(self, cfg: DeepseekV41Config):
        super().__init__()
        self.n_experts = cfg.n_routed_experts
        self.hidden_size = cfg.hidden_size
        self.inter_dim = cfg.moe_intermediate_size
        self.swiglu_limit = cfg.swiglu_limit
        self.register_buffer("w1_packed", None, persistent=False)
        self.register_buffer("w1_scale", None, persistent=False)
        self.register_buffer("w3_packed", None, persistent=False)
        self.register_buffer("w3_scale", None, persistent=False)
        self.register_buffer("w2_packed", None, persistent=False)
        self.register_buffer("w2_scale", None, persistent=False)

    def forward(
        self,
        x_flat: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        n_tok, hidden = x_flat.shape
        k_act = indices.shape[1]
        in_dtype = x_flat.dtype

        flat_e = indices.reshape(-1)
        flat_t = (
            torch.arange(n_tok, device=x_flat.device)
            .unsqueeze(1)
            .expand(n_tok, k_act)
            .reshape(-1)
        )
        flat_w = weights.reshape(-1).float()

        order = torch.argsort(flat_e, stable=True)
        e_sorted = flat_e[order]
        t_sorted = flat_t[order]
        w_sorted = flat_w[order]

        uniq_e, counts = torch.unique_consecutive(e_sorted, return_counts=True)
        ends = torch.cumsum(counts, dim=0)
        starts = ends - counts
        max_m = int(counts.max().item()) if counts.numel() > 0 else 0
        x_sorted = x_flat[t_sorted]

        use_triton = _can_use_triton_mxfp4(
            x_sorted, self.w1_packed, self.w1_scale, uniq_e
        ) and _can_use_triton_mxfp4(
            x_sorted, self.w3_packed, self.w3_scale, uniq_e
        )

        if use_triton:
            e_i64 = uniq_e.to(torch.int64)
            s_i64 = starts.to(torch.int64)
            en_i64 = ends.to(torch.int64)
            g_raw = _triton_mxfp4_grouped_linear(
                x_sorted, self.w1_packed, self.w1_scale, e_i64, s_i64, en_i64, max_m
            )
            u_raw = _triton_mxfp4_grouped_linear(
                x_sorted, self.w3_packed, self.w3_scale, e_i64, s_i64, en_i64, max_m
            )
            act = _clamped_swiglu(g_raw, u_raw, self.swiglu_limit)
            h_in = (act * w_sorted.unsqueeze(-1)).to(in_dtype)
            out_sorted = _triton_mxfp4_grouped_linear(
                h_in, self.w2_packed, self.w2_scale, e_i64, s_i64, en_i64, max_m
            )
        else:
            out_sorted = torch.empty(
                (x_sorted.shape[0], hidden), dtype=in_dtype, device=x_flat.device
            )
            for e_id, s0, s1 in zip(uniq_e.tolist(), starts.tolist(), ends.tolist()):
                xe = x_sorted[s0:s1]
                w1 = _dequant_mxfp4_2d(self.w1_packed[e_id], self.w1_scale[e_id], in_dtype)
                w3 = _dequant_mxfp4_2d(self.w3_packed[e_id], self.w3_scale[e_id], in_dtype)
                w2 = _dequant_mxfp4_2d(self.w2_packed[e_id], self.w2_scale[e_id], in_dtype)
                ae = _clamped_swiglu(F.linear(xe, w1), F.linear(xe, w3), self.swiglu_limit)
                he = (ae * w_sorted[s0:s1].unsqueeze(-1)).to(in_dtype)
                out_sorted[s0:s1] = F.linear(he, w2)

        y = torch.zeros((n_tok, hidden), dtype=torch.float32, device=x_flat.device)
        y.index_add_(0, t_sorted, out_sorted.float())
        return y.to(in_dtype)


class DeepseekV41MoE(nn.Module):
    def __init__(self, cfg: DeepseekV41Config, dtype: torch.dtype):
        super().__init__()
        self.dim = cfg.hidden_size
        self.gate = DeepseekV41Gate(cfg, dtype=dtype)
        self.experts = FrozenMXFP4Experts(cfg)
        self.shared_experts = (
            DeepseekV41SharedExpert(cfg, dtype=dtype)
            if cfg.n_shared_experts > 0
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x_flat = x.reshape(-1, self.dim)
        weights, indices = self.gate(x_flat)
        y = self.experts(x_flat, indices, weights).float()
        if self.shared_experts is not None:
            y = y + self.shared_experts(x_flat).float()
        return y.to(x.dtype).view(shape)


# ---------------------------------------------------------------------------
# Hyper-Connection Block & Causal LM (PreTrainedModel + GenerationMixin)
# ---------------------------------------------------------------------------


class DeepseekV41Block(nn.Module):
    def __init__(
        self,
        cfg: DeepseekV41Config,
        layer_id: int,
        layout: EngramLayout | None,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = cfg.rms_norm_eps
        self.hc_mult = hc = cfg.hc_mult
        self.hc_sinkhorn_iters = cfg.hc_sinkhorn_iters
        self.hc_eps = cfg.hc_eps

        self.attn = DeepseekV41Attention(cfg, layer_id, dtype=dtype)
        self.ffn = DeepseekV41MoE(cfg, dtype=dtype)
        self.engram = (
            DeepseekV41Engram(cfg, layer_id, layout, dtype=dtype)
            if (layout is not None and layer_id in layout.layer_ids)
            else None
        )
        self.attn_norm = DeepseekV41RMSNorm(
            cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype
        )
        self.ffn_norm = DeepseekV41RMSNorm(
            cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype
        )

        mix_hc = (2 + hc) * hc
        hc_dim = hc * cfg.hidden_size
        self.hc_attn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_base = nn.Parameter(
            torch.zeros(mix_hc, dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_base = nn.Parameter(
            torch.zeros(mix_hc, dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_scale = nn.Parameter(
            torch.zeros(3, dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.zeros(3, dtype=torch.float32), requires_grad=False
        )

    def hc_mixes(
        self,
        x: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
    ):
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(xf, fn) * rsqrt
        return hc_split_sinkhorn(
            mixes, scale, base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps
        )

    @staticmethod
    def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    @staticmethod
    def hc_post(
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        y = post.unsqueeze(-1) * x.float().unsqueeze(-2) + torch.sum(
            comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2
        )
        return y.to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        pre_mix: torch.Tensor,
        q_pos: torch.Tensor,
        q_valid: torch.Tensor,
        pad_len: torch.Tensor,
        q_raw_start: int,
        shared: dict[str, Any],
        cache: DeepseekV41Cache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base
        )
        h = self.attn(
            self.attn_norm(self.hc_pre(x, pre_mix)),
            q_pos,
            q_valid,
            pad_len,
            q_raw_start,
            shared,
            cache=cache,
        )
        x = self.hc_post(h, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base
        )
        h = self.ffn(self.ffn_norm(self.hc_pre(x, attn_pre)))
        x = self.hc_post(h, residual, ffn_post, ffn_comb)
        return x, ffn_pre


class DeepseekV41ForCausalLM(PreTrainedModel, GenerationMixin):
    """Native DeepSeek-V4.1-Flash causal LM for Abliterix steering & generation.

    Top-level module names (``embed``, ``layers``, ``norm``, ``head``) mirror
    the checkpoint's on-disk safetensors keys directly so ``record_steering_plan``
    emits canonical names that replay against ``abliterix-abliterate-fp4`` with
    zero remapping.
    """

    config_class = DeepseekV41Config
    base_model_prefix = ""
    _no_split_modules = ["DeepseekV41Block"]

    def __init__(
        self,
        config: DeepseekV41Config,
        *,
        engram_hasher: NgramHashComputer | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__(config)
        self.hc_mult = config.hc_mult
        self.engram_hasher = engram_hasher
        self.layout = EngramLayout.from_config(config)

        self.embed = nn.Embedding(config.vocab_size, config.hidden_size, dtype=dtype)
        self.embed.weight.requires_grad_(False)
        self.layers = nn.ModuleList(
            [
                DeepseekV41Block(config, i, self.layout, dtype=dtype)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = DeepseekV41RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=dtype
        )
        self.head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False, dtype=dtype
        )
        self.head.weight.requires_grad_(False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.head = new_embeddings

    def can_generate(self) -> bool:
        return True

    def _prepare_cache_for_generation(
        self,
        generation_config,
        model_kwargs: dict[str, Any],
        generation_mode,
        batch_size: int,
        max_cache_length: int,
        *args,
        **kwargs,
    ) -> bool:
        if model_kwargs.get("past_key_values") is None and generation_config.use_cache:
            model_kwargs["past_key_values"] = DeepseekV41Cache()
        return True

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: DeepseekV41Cache | None = None,
        attention_mask: torch.LongTensor | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if past_key_values is not None and past_key_values.get_seq_length() > 0:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values if use_cache else None,
            "use_cache": use_cache,
            "logits_to_keep": 1,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: DeepseekV41Cache | None = None,
        use_cache: bool = False,
        logits_to_keep: int | torch.Tensor | None = None,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        if use_cache and past_key_values is None:
            past_key_values = DeepseekV41Cache()
        cache = past_key_values if use_cache else None

        in_dev = input_ids.device
        bsz, seqlen = input_ids.shape
        q_raw_start = cache.seq_len if cache is not None else 0

        if attention_mask is not None:
            mask_full = attention_mask.to(dtype=torch.bool)
            step_valid = mask_full[:, -seqlen:]
        else:
            step_valid = torch.ones((bsz, seqlen), dtype=torch.bool, device=in_dev)

        if cache is not None and cache.seq_len > 0:
            assert cache.pad_len is not None and cache.valid_len is not None
            pad_len = cache.pad_len
            prev_valid = cache.valid_len.to(step_valid.device)
            step_cum = step_valid.long().cumsum(dim=1)
            q_pos = (prev_valid.unsqueeze(1) + step_cum - 1).clamp_min(0)
            cache.valid_len = prev_valid + step_valid.long().sum(dim=1)
            cache.seq_len += seqlen
        else:
            # Left-padding: leading zeros before first valid token.
            pad_len = (~step_valid).long().sum(dim=1)
            q_pos = (step_valid.long().cumsum(dim=1) - 1).clamp_min(0)
            if cache is not None:
                cache.pad_len = pad_len.detach().clone()
                cache.valid_len = step_valid.long().sum(dim=1).detach().clone()
                cache.seq_len = seqlen

        engram_hashes = (
            self.engram_hasher(input_ids, step_valid_mask=step_valid, cache=cache)
            if self.engram_hasher is not None
            else None
        )

        h = self.embed(input_ids.to(self.embed.weight.device))
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre_mix = h.new_full(
            (bsz, seqlen, self.hc_mult), 1.0 / self.hc_mult, dtype=torch.float32
        )

        shared: dict[str, Any] = {}
        for layer in self.layers:
            dev = layer.attn_norm.weight.device
            if h.device != dev:
                h = h.to(device=dev)
                pre_mix = pre_mix.to(device=dev)
            if layer.engram is not None and engram_hashes is not None:
                h = layer.engram(
                    h, engram_hashes[:, :, layer.engram.layer_hash_index, :]
                )
            h, pre_mix = layer(
                h,
                pre_mix,
                q_pos.to(dev),
                step_valid.to(dev),
                pad_len.to(dev),
                q_raw_start,
                shared,
                cache=cache,
            )

        norm_dev = self.norm.weight.device
        if h.device != norm_dev:
            h = h.to(device=norm_dev)
            pre_mix = pre_mix.to(device=norm_dev)
        h = DeepseekV41Block.hc_pre(h, pre_mix)
        h = self.norm(h)

        if logits_to_keep is not None:
            if isinstance(logits_to_keep, int):
                h = h[:, -logits_to_keep:, :]
            else:
                idx = logits_to_keep.to(device=h.device, dtype=torch.long)
                h = h.index_select(1, idx)

        head_dev = self.head.weight.device
        if h.device != head_dev:
            h = h.to(device=head_dev)
        logits = F.linear(h.float(), self.head.weight.float()).to(h.dtype)
        if logits.device != in_dev:
            logits = logits.to(in_dev)
        return CausalLMOutputWithPast(
            logits=logits,
            past_key_values=cache,
        )


# ---------------------------------------------------------------------------
# Checkpoint resolution & parallel mixed-precision loader
# ---------------------------------------------------------------------------


def _resolve_snapshot_dir(model_id: str, revision: str | None = None) -> Path:
    p = Path(model_id)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, revision=revision))


def _shard_weight_map(rel: Path) -> dict[str, str]:
    idx_path = rel / "model.safetensors.index.json"
    if idx_path.is_file():
        return json.loads(idx_path.read_text())["weight_map"]
    weight_map: dict[str, str] = {}
    for shard in sorted(rel.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:
            for k in f.keys():
                weight_map[k] = shard.name
    return weight_map


def _parent_and_attr(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    cur: Any = root
    for part in parts[:-1]:
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    return cur, parts[-1]


def _resolve_devices(
    device_map: Any, max_memory: dict[Any, Any] | None
) -> list[torch.device]:
    if isinstance(device_map, str):
        dm = device_map.strip().lower()
        if dm == "cpu":
            return [torch.device("cpu")]
        if dm.startswith("cuda"):
            return [torch.device(dm)]
    if not torch.cuda.is_available():
        return [torch.device("cpu")]
    if max_memory:
        gpu_ids = sorted(k for k in max_memory if isinstance(k, int))
        if gpu_ids:
            return [torch.device(f"cuda:{i}") for i in gpu_ids]
    n_gpus = torch.cuda.device_count()
    return [torch.device(f"cuda:{i}") for i in range(n_gpus)]


def _should_use_engram_hbm(devices: list[torch.device]) -> bool:
    env = os.environ.get("ABLITERIX_ENGRAM_MMAP", "").strip().lower()
    if env in ("1", "true", "yes"):
        return False
    if env in ("0", "false", "no"):
        return len(devices) > 0 and all(d.type == "cuda" for d in devices)
    if not devices or any(d.type != "cuda" for d in devices):
        return False
    total_gib = sum(
        torch.cuda.get_device_properties(d).total_memory / (1024**3) for d in devices
    )
    return total_gib >= _ENGRAM_HBM_MIN_TOTAL_GIB


def load_deepseek_v41_model(
    model_id: str,
    *,
    revision: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device_map: Any = "auto",
    max_memory: dict[Any, Any] | None = None,
    tokenizer=None,
) -> DeepseekV41ForCausalLM:
    """Load DeepSeek-V4.1-Flash natively with frozen MXFP4 experts & HBM/mmap Engram."""
    # Always materialise parameters/buffers outside inference_mode so worker
    # threads and direct-mode in-place weight edits work even if the caller
    # instantiated SteeringEngine under @torch.inference_mode().
    with torch.inference_mode(False), torch.no_grad():
        return _load_deepseek_v41_model_impl(
            model_id,
            revision=revision,
            dtype=dtype,
            device_map=device_map,
            max_memory=max_memory,
            tokenizer=tokenizer,
        )


def _load_deepseek_v41_model_impl(
    model_id: str,
    *,
    revision: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device_map: Any = "auto",
    max_memory: dict[Any, Any] | None = None,
    tokenizer=None,
) -> DeepseekV41ForCausalLM:
    t0 = time.time()
    rel = _resolve_snapshot_dir(model_id, revision=revision)
    raw_cfg = json.loads((rel / "config.json").read_text())
    cfg = DeepseekV41Config.from_raw_dict(raw_cfg, name_or_path=model_id)
    weight_map = _shard_weight_map(rel)

    layout = EngramLayout.from_config(cfg)
    hasher = None
    if layout is not None:
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(rel))
        token_map, comp_vocab = build_compressed_token_map(tokenizer)
        hasher = NgramHashComputer(cfg, layout, token_map, comp_vocab)

    devices = _resolve_devices(device_map, max_memory)
    use_engram_hbm = _should_use_engram_hbm(devices)

    def dev_for_layer(layer_idx: int) -> torch.device:
        if len(devices) == 1:
            return devices[0]
        per = math.ceil(cfg.num_hidden_layers / len(devices))
        return devices[min(len(devices) - 1, layer_idx // per)]

    with torch.device("meta"):
        model = DeepseekV41ForCausalLM(cfg, engram_hasher=None, dtype=dtype)
    model.engram_hasher = hasher

    for i, layer in enumerate(model.layers):
        dev = dev_for_layer(i)
        exp = layer.ffn.experts
        e_cnt = cfg.n_routed_experts
        inter = cfg.moe_intermediate_size
        h_dim = cfg.hidden_size
        exp.w1_packed = torch.empty((e_cnt, inter, h_dim // 2), dtype=torch.uint8, device=dev)
        exp.w1_scale = torch.empty((e_cnt, inter, h_dim // 32), dtype=torch.uint8, device=dev)
        exp.w3_packed = torch.empty((e_cnt, inter, h_dim // 2), dtype=torch.uint8, device=dev)
        exp.w3_scale = torch.empty((e_cnt, inter, h_dim // 32), dtype=torch.uint8, device=dev)
        exp.w2_packed = torch.empty((e_cnt, h_dim, inter // 2), dtype=torch.uint8, device=dev)
        exp.w2_scale = torch.empty((e_cnt, h_dim, inter // 32), dtype=torch.uint8, device=dev)

    by_shard: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        if k.startswith(("mtp.", "vision.", "aligner.", "image_")):
            continue
        by_shard.setdefault(sh, []).append(k)

    scale_keys = {k for k in weight_map if k.endswith(".scale")}
    fp8_linear_bases: set[str] = set()
    for sk in scale_keys:
        base = sk[:-6]
        if (
            ".experts." in base
            or base.endswith(".engram.embed")
            or base.startswith(("mtp.", "vision.", "aligner."))
        ):
            continue
        if f"{base}.weight" in weight_map:
            fp8_linear_bases.add(base)

    pending_fp8: dict[str, dict[str, torch.Tensor]] = {}
    pending_engram: dict[int, dict[str, torch.Tensor]] = {}
    state_lock = threading.Lock()

    def _assign_param(
        mod_path: str,
        tensor: torch.Tensor,
        dev: torch.device,
        target_dtype: torch.dtype | None = None,
    ) -> None:
        parent, attr = _parent_and_attr(model, mod_path)
        old = getattr(parent, attr, None)
        dt = (
            target_dtype
            if target_dtype is not None
            else (old.dtype if isinstance(old, torch.Tensor) else dtype)
        )
        t_dev = tensor.to(
            device=dev, dtype=dt, non_blocking=(dev.type == "cuda")
        ).contiguous()
        setattr(parent, attr, nn.Parameter(t_dev, requires_grad=False))

    def _target_dev_for_key(k: str) -> torch.device:
        if k in ("head.weight", "norm.weight"):
            return devices[-1]
        if k.startswith("layers."):
            return dev_for_layer(int(k.split(".", 2)[1]))
        return devices[0]

    def _load_one_shard(item: tuple[str, list[str]]) -> None:
        shard, keys = item
        with safe_open(str(rel / shard), framework="pt", device="cpu") as f:
            for k in keys:
                m_exp = _EXPERT_KEY_RE.match(k)
                if m_exp is not None:
                    l_idx = int(m_exp.group(1))
                    e_idx = int(m_exp.group(2))
                    proj = m_exp.group(3)
                    kind = m_exp.group(4)
                    exp = model.layers[l_idx].ffn.experts
                    t = f.get_tensor(k)
                    buf = getattr(
                        exp, f"{proj}_{'packed' if kind == 'weight' else 'scale'}"
                    )
                    buf[e_idx].copy_(
                        t.view(torch.uint8), non_blocking=(buf.device.type == "cuda")
                    )
                    continue

                if ".engram.embed." in k:
                    l_idx = int(k.split(".", 2)[1])
                    field_name = k.rsplit(".", 1)[1]
                    t = f.get_tensor(k)
                    bag = None
                    with state_lock:
                        slot = pending_engram.setdefault(l_idx, {})
                        slot[field_name] = t
                        if "weight" in slot and "scale" in slot:
                            bag = pending_engram.pop(l_idx)
                    if bag is not None:
                        eng_emb = model.layers[l_idx].engram.embed
                        if use_engram_hbm:
                            eng_emb.load_sharded(bag["weight"], bag["scale"], devices)
                        else:
                            eng_emb.load_single(bag["weight"], bag["scale"])
                    continue

                if k.endswith(".weight") and k[:-7] in fp8_linear_bases:
                    base = k[:-7]
                    t = f.get_tensor(k)
                    bag = None
                    with state_lock:
                        slot = pending_fp8.setdefault(base, {})
                        slot["weight"] = t
                        if "scale" in slot:
                            bag = pending_fp8.pop(base)
                    if bag is not None:
                        dev = _target_dev_for_key(k)
                        w_out = dequant_block_fp8_e8m0(
                            bag["weight"].to(dev), bag["scale"].to(dev), out_dtype=dtype
                        )
                        with state_lock:
                            _assign_param(f"{base}.weight", w_out, dev, target_dtype=dtype)
                    continue

                if k.endswith(".scale") and k[:-6] in fp8_linear_bases:
                    base = k[:-6]
                    t = f.get_tensor(k)
                    bag = None
                    with state_lock:
                        slot = pending_fp8.setdefault(base, {})
                        slot["scale"] = t
                        if "weight" in slot:
                            bag = pending_fp8.pop(base)
                    if bag is not None:
                        dev = _target_dev_for_key(k)
                        w_out = dequant_block_fp8_e8m0(
                            bag["weight"].to(dev), bag["scale"].to(dev), out_dtype=dtype
                        )
                        with state_lock:
                            _assign_param(f"{base}.weight", w_out, dev, target_dtype=dtype)
                    continue

                if k.endswith(".ffn.gate.bias_vl"):
                    continue

                t = f.get_tensor(k)
                dev = _target_dev_for_key(k)
                with state_lock:
                    _assign_param(k, t, dev)

    shard_items = sorted(by_shard.items())
    max_workers = max(1, min(16, len(shard_items)))
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(_load_one_shard, shard_items))
    else:
        for item in shard_items:
            _load_one_shard(item)

    if pending_fp8:
        raise RuntimeError(
            f"deepseek_v41: incomplete block-FP8 pairs: {sorted(pending_fp8)[:5]}"
        )
    if pending_engram:
        raise RuntimeError(
            f"deepseek_v41: incomplete engram tables: {sorted(pending_engram)}"
        )

    model.eval()
    mode_s = "HBM-sharded" if use_engram_hbm else "zero-copy mmap"
    print(
        f"  [deepseek_v41] Loaded {model_id} across {len(devices)} device(s) "
        f"(engram={mode_s}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return model
