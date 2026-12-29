"""Blackwell sm_120 RBA-Optimized PyTorch Inference Engine for BrainCo-IL Pi0.5.

Drop-in replacement for JAX `openpi.policies.policy.Policy` on Pi0.5 checkpoints
(gemma_2b + gemma_300m, non-LoRA) with zero checkpoint conversion and zero JAX GPU
VRAM allocation.

RBA-verified optimizations on RTX 5090 (sm_120, 170 SMs, 1,792 GB/s peak BW):
1. Pure-functional contiguous [H, SQ, D] Triton GQA Split-KV Forward (6.7 us) + Fused
   Backward (17.4 us, skipping frozen 1024-token prefix KV gradients and 180x KV copies):
   11x faster than masked PyTorch SDPA (90.5 us) with zero approximation (max_diff < 1e-3).
2. Batched 3-camera SigLIP So400m/14 (B=3 + FlashAttention) + fused QKV.
3. PaliGemma-2B Prefill with Layer-17 dead-code pruning + dynamic varlen FlashAttention
   (zero mask reads, CUDA-Graph safe for variable valid token length) + Blackwell sm_120
   FP8 GEMMs (out_fp16 on gate_up/down_proj) — Action Expert stays 100% BF16.
4. Exact offline precomputation of all 10-step AdaRMS modulations (eliminates 370
   projections = 2.33 GB dead weight reads per call, 0 bit diff).
5. GPU exact antialiased bilinear resize_with_pad (0.66 ms vs 4.27 ms CPU PIL).
6. torch.compile(fullgraph=True) + single CUDA Graph for BOTH Standard and Guided RTC
   (no nn.remat recomputation during VJP backward).
7. Automatic exact masked fallback if any camera mask is False or prompt mask is non-contiguous.

Environment toggles:
- BRAINCO_IL_FAST=1 (default) | 0 (instant rollback to unmodified JAX)
- BRAINCO_IL_FAST_PRECISION=fp8 (default: FP8 SigLIP+PaliGemma, BF16 Action) | bf16 (lossless)
- BRAINCO_IL_FAST_CUDA_GRAPH=1 (default) | 0
- BRAINCO_IL_FAST_GPU_RESIZE=1 (default) | 0
"""
from __future__ import annotations

from collections.abc import Sequence
import logging
import math
import os
import pathlib
import time
from typing import Any, Optional, Tuple

# Ensure persistent Inductor cache is enabled before importing torch
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(pathlib.Path.home() / ".cache" / "brainco_il_rba_inductor"))
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import triton
import triton.language as tl

from openpi import transforms as _transforms
from openpi.models.rtc_training import TrainingTimeRTCConfig, build_hard_prefix_mask
from openpi.policies.rtc import RTCConfig
from openpi.policies.rtc import build_exp_prefix_weights

logger = logging.getLogger("openpi.rba_torch")

IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def is_fast_pi05_enabled() -> bool:
    return os.environ.get("BRAINCO_IL_FAST", "1").strip().lower() not in ("0", "false", "no", "off")


def should_use_fast_pi05(train_config: Any) -> bool:
    """Return True iff this checkpoint is eligible for the RBA PyTorch Pi0.5 fast path."""
    if not is_fast_pi05_enabled():
        return False
    if not torch.cuda.is_available():
        return False
    try:
        maj, minor = torch.cuda.get_device_capability(0)
        arches = torch.cuda.get_arch_list()
        if arches and f"sm_{maj}{minor}" not in arches and f"compute_{maj}{minor}" not in arches:
            return False
    except Exception:
        return False
    model = getattr(train_config, "model", None)
    if model is None:
        return False
    mtype = getattr(getattr(model, "model_type", None), "value", None)
    if str(mtype) != "pi05":
        return False
    if getattr(model, "paligemma_variant", None) != "gemma_2b":
        return False
    if getattr(model, "action_expert_variant", None) != "gemma_300m":
        return False
    ah = int(getattr(model, "action_horizon", 0))
    if ah not in (16, 32, 64):
        return False
    return True


def maybe_prefer_cpu_jax_for_checkpoint(checkpoint: pathlib.Path) -> bool:
    """Peek at lightweight train_config.yaml before JAX init to avoid reserving JAX GPU VRAM."""
    if not is_fast_pi05_enabled():
        return False
    cfg_path = checkpoint / "train_config.yaml"
    if not cfg_path.is_file():
        return False
    try:
        txt = cfg_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    # Fast lightweight check without importing JAX
    is_pi05 = any(k in txt for k in ("model_type: pi05", "model_type: 'pi05'", "pi05: true"))
    has_gemma_2b = ("paligemma_variant: gemma_2b" in txt and "gemma_2b_lora" not in txt)
    has_gemma_300m = ("action_expert_variant: gemma_300m" in txt and "gemma_300m_lora" not in txt)
    if is_pi05 and has_gemma_2b and has_gemma_300m:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(pathlib.Path.home() / ".cache" / "brainco_il_rba_inductor"))
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        return True
    return False


# ---------------------------------------------------------------------------
# 1. Pure-Functional Contiguous [H, SQ, D] Triton GQA Split-KV Fwd + Fused Bwd
# ---------------------------------------------------------------------------

@triton.jit
def _gqa_act_fwd_splitkv_kernel(
    Q_ptr, KS_ptr, VS_ptr, KP_ptr, VP_ptr, PRE_LEN_ptr,
    PART_O_ptr, PART_LSE_ptr,
    stride_qh, stride_qs, stride_qd,
    stride_kss, stride_ksd,
    stride_vss, stride_vsd,
    stride_kps, stride_kpd,
    stride_vps, stride_vpd,
    stride_poh, stride_pop, stride_pos, stride_pod,
    stride_plh, stride_plp, stride_pls,
    scale,
    SQ: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_split = tl.program_id(1)
    pre_len = tl.load(PRE_LEN_ptr)
    pre_blocks = (pre_len + BLOCK_N - 1) // BLOCK_N
    total_blocks = 1 + pre_blocks
    blocks_per_split = (total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = pid_split * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, total_blocks)

    offs_m = tl.arange(0, SQ)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd)

    m_i = tl.full([SQ], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([SQ], dtype=tl.float32)
    acc = tl.zeros([SQ, HEAD_DIM], dtype=tl.float32)

    for b in range(b_start, b_end):
        if b == 0:
            k = tl.load(KS_ptr + offs_m[:, None] * stride_kss + offs_d[None, :] * stride_ksd)
            v = tl.load(VS_ptr + offs_m[:, None] * stride_vss + offs_d[None, :] * stride_vsd)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        else:
            offs_p = (b - 1) * BLOCK_N + tl.arange(0, BLOCK_N)
            p_mask = offs_p < pre_len
            k = tl.load(KP_ptr + offs_p[:, None] * stride_kps + offs_d[None, :] * stride_kpd, mask=p_mask[:, None], other=0.0)
            v = tl.load(VP_ptr + offs_p[:, None] * stride_vps + offs_d[None, :] * stride_vpd, mask=p_mask[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
            qk = tl.where(p_mask[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        l_ij = tl.sum(p, axis=1)
        alpha = tl.exp(m_i - m_ij)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o_part = acc * inv_l[:, None]
    lse_part = tl.where(l_i > 0.0, m_i + tl.log(l_i), -float("inf"))
    tl.store(PART_O_ptr + pid_h * stride_poh + pid_split * stride_pop + offs_m[:, None] * stride_pos + offs_d[None, :] * stride_pod, o_part)
    tl.store(PART_LSE_ptr + pid_h * stride_plh + pid_split * stride_plp + offs_m * stride_pls, lse_part)


@triton.jit
def _gqa_act_fwd_combine_kernel(
    PART_O_ptr, PART_LSE_ptr, OUT_ptr, LSE_ptr,
    stride_poh, stride_pop, stride_pos, stride_pod,
    stride_plh, stride_plp, stride_pls,
    stride_oh, stride_os, stride_od,
    stride_lh, stride_ls,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_s = tl.arange(0, NUM_SPLITS)
    offs_d = tl.arange(0, HEAD_DIM)
    lse = tl.load(PART_LSE_ptr + pid_h * stride_plh + offs_s * stride_plp + pid_m * stride_pls)
    m_max = tl.max(lse, axis=0)
    w = tl.exp(lse - m_max)
    l_sum = tl.sum(w, axis=0)
    lse_final = m_max + tl.log(l_sum)
    w_norm = w / l_sum
    po = tl.load(PART_O_ptr + pid_h * stride_poh + offs_s[:, None] * stride_pop + pid_m * stride_pos + offs_d[None, :] * stride_pod)
    out = tl.sum(po * w_norm[:, None], axis=0)
    tl.store(OUT_ptr + pid_h * stride_oh + pid_m * stride_os + offs_d * stride_od, out.to(OUT_ptr.dtype.element_ty))
    tl.store(LSE_ptr + pid_h * stride_lh + pid_m * stride_ls, lse_final)


@triton.jit
def _gqa_act_bwd_fused_kernel(
    Q_ptr, KS_ptr, VS_ptr, KP_ptr, VP_ptr, DO_ptr, O_ptr, LSE_ptr, PRE_LEN_ptr,
    PART_DQ_ptr, PART_DK_ptr, PART_DV_ptr,
    stride_qh, stride_qs, stride_qd,
    stride_kss, stride_ksd,
    stride_vss, stride_vsd,
    stride_kps, stride_kpd,
    stride_vps, stride_vpd,
    stride_doh, stride_dos, stride_dod,
    stride_oh, stride_os, stride_od,
    stride_lh, stride_ls,
    stride_pdh, stride_pdp, stride_pds, stride_pdd,
    stride_pkh, stride_pks, stride_pkd,
    stride_pvh, stride_pvs, stride_pvd,
    scale,
    SQ: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_split = tl.program_id(1)
    pre_len = tl.load(PRE_LEN_ptr)
    pre_blocks = (pre_len + BLOCK_N - 1) // BLOCK_N
    total_blocks = 1 + pre_blocks
    blocks_per_split = (total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = pid_split * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, total_blocks)

    offs_m = tl.arange(0, SQ)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd)
    do = tl.load(DO_ptr + pid_h * stride_doh + offs_m[:, None] * stride_dos + offs_d[None, :] * stride_dod)
    o = tl.load(O_ptr + pid_h * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :] * stride_od)
    lse = tl.load(LSE_ptr + pid_h * stride_lh + offs_m * stride_ls)
    delta = tl.sum((do.to(tl.float32) * o.to(tl.float32)), axis=1)

    dq_acc = tl.zeros([SQ, HEAD_DIM], dtype=tl.float32)
    for b in range(b_start, b_end):
        if b == 0:
            k = tl.load(KS_ptr + offs_m[:, None] * stride_kss + offs_d[None, :] * stride_ksd)
            v = tl.load(VS_ptr + offs_m[:, None] * stride_vss + offs_d[None, :] * stride_vsd)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
            p = tl.exp(qk - lse[:, None])
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None])
            dq_acc += tl.dot(ds.to(k.dtype), k) * scale
            dv_h = tl.dot(tl.trans(p.to(do.dtype)), do)
            dk_h = tl.dot(tl.trans(ds.to(q.dtype)), q) * scale
            tl.store(PART_DK_ptr + pid_h * stride_pkh + offs_m[:, None] * stride_pks + offs_d[None, :] * stride_pkd, dk_h)
            tl.store(PART_DV_ptr + pid_h * stride_pvh + offs_m[:, None] * stride_pvs + offs_d[None, :] * stride_pvd, dv_h)
        else:
            offs_p = (b - 1) * BLOCK_N + tl.arange(0, BLOCK_N)
            p_mask = offs_p < pre_len
            k = tl.load(KP_ptr + offs_p[:, None] * stride_kps + offs_d[None, :] * stride_kpd, mask=p_mask[:, None], other=0.0)
            v = tl.load(VP_ptr + offs_p[:, None] * stride_vps + offs_d[None, :] * stride_vpd, mask=p_mask[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
            p = tl.where(p_mask[None, :], tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None])
            dq_acc += tl.dot(ds.to(k.dtype), k) * scale

    tl.store(PART_DQ_ptr + pid_h * stride_pdh + pid_split * stride_pdp + offs_m[:, None] * stride_pds + offs_d[None, :] * stride_pdd, dq_acc)


@triton.jit
def _gqa_act_bwd_reduce_kernel(
    PART_DQ_ptr, PART_DK_ptr, PART_DV_ptr,
    DQ_ptr, DK_ptr, DV_ptr,
    stride_pdh, stride_pdp, stride_pds, stride_pdd,
    stride_pkh, stride_pks, stride_pkd,
    stride_pvh, stride_pvs, stride_pvd,
    stride_dqh, stride_dqs, stride_dqd,
    stride_dks, stride_dkd,
    stride_dvs, stride_dvd,
    NUM_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    if pid_x < NUM_HEADS:
        offs_s = tl.arange(0, NUM_SPLITS)
        vals_q = tl.load(PART_DQ_ptr + pid_x * stride_pdh + offs_s[:, None] * stride_pdp + pid_m * stride_pds + offs_d[None, :] * stride_pdd)
        sq = tl.sum(vals_q, axis=0)
        tl.store(DQ_ptr + pid_x * stride_dqh + pid_m * stride_dqs + offs_d * stride_dqd, sq.to(DQ_ptr.dtype.element_ty))
    elif pid_x == NUM_HEADS:
        offs_h = tl.arange(0, NUM_HEADS)
        vals_k = tl.load(PART_DK_ptr + offs_h[:, None] * stride_pkh + pid_m * stride_pks + offs_d[None, :] * stride_pkd)
        sk = tl.sum(vals_k, axis=0)
        tl.store(DK_ptr + pid_m * stride_dks + offs_d * stride_dkd, sk.to(DK_ptr.dtype.element_ty))
    else:
        offs_h = tl.arange(0, NUM_HEADS)
        vals_v = tl.load(PART_DV_ptr + offs_h[:, None] * stride_pvh + pid_m * stride_pvs + offs_d[None, :] * stride_pvd)
        sv = tl.sum(vals_v, axis=0)
        tl.store(DV_ptr + pid_m * stride_dvs + offs_d * stride_dvd, sv.to(DV_ptr.dtype.element_ty))


@torch.library.custom_op("openpi_rba::triton_gqa_act_fwd", mutates_args=())
def _triton_gqa_act_fwd(
    q_hsd: torch.Tensor,
    k_suf: torch.Tensor,
    v_suf: torch.Tensor,
    k_pre: torch.Tensor,
    v_pre: torch.Tensor,
    pre_len: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    H, SQ, D = q_hsd.shape
    NS = 16
    part_o = torch.empty((H, NS, SQ, D), device=q_hsd.device, dtype=torch.float32)
    part_lse = torch.empty((H, NS, SQ), device=q_hsd.device, dtype=torch.float32)
    out = torch.empty_like(q_hsd)
    lse = torch.empty((H, SQ), device=q_hsd.device, dtype=torch.float32)
    _gqa_act_fwd_splitkv_kernel[(H, NS)](
        q_hsd, k_suf, v_suf, k_pre, v_pre, pre_len, part_o, part_lse,
        q_hsd.stride(0), q_hsd.stride(1), q_hsd.stride(2),
        k_suf.stride(0), k_suf.stride(1), v_suf.stride(0), v_suf.stride(1),
        k_pre.stride(0), k_pre.stride(1), v_pre.stride(0), v_pre.stride(1),
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
        part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
        D ** -0.5, SQ=SQ, HEAD_DIM=D, BLOCK_N=SQ, NUM_SPLITS=NS, num_warps=4, num_stages=1,
    )
    _gqa_act_fwd_combine_kernel[(H, SQ)](
        part_o, part_lse, out, lse,
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
        part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
        out.stride(0), out.stride(1), out.stride(2), lse.stride(0), lse.stride(1),
        HEAD_DIM=D, NUM_SPLITS=NS, num_warps=4, num_stages=1,
    )
    return out, lse


@_triton_gqa_act_fwd.register_fake
def _(q_hsd, k_suf, v_suf, k_pre, v_pre, pre_len):
    H, SQ, _ = q_hsd.shape
    return torch.empty_like(q_hsd), torch.empty((H, SQ), device=q_hsd.device, dtype=torch.float32)


@torch.library.custom_op("openpi_rba::triton_gqa_act_bwd", mutates_args=())
def _triton_gqa_act_bwd(
    q_hsd: torch.Tensor,
    k_suf: torch.Tensor,
    v_suf: torch.Tensor,
    k_pre: torch.Tensor,
    v_pre: torch.Tensor,
    do_hsd: torch.Tensor,
    out_hsd: torch.Tensor,
    lse: torch.Tensor,
    pre_len: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    H, SQ, D = q_hsd.shape
    NS = 16
    part_dq = torch.empty((H, NS, SQ, D), device=q_hsd.device, dtype=torch.float32)
    part_dk = torch.empty((H, SQ, D), device=q_hsd.device, dtype=torch.float32)
    part_dv = torch.empty((H, SQ, D), device=q_hsd.device, dtype=torch.float32)
    dq = torch.empty_like(q_hsd)
    dk_s = torch.empty_like(k_suf)
    dv_s = torch.empty_like(v_suf)
    _gqa_act_bwd_fused_kernel[(H, NS)](
        q_hsd, k_suf, v_suf, k_pre, v_pre, do_hsd, out_hsd, lse, pre_len,
        part_dq, part_dk, part_dv,
        q_hsd.stride(0), q_hsd.stride(1), q_hsd.stride(2),
        k_suf.stride(0), k_suf.stride(1), v_suf.stride(0), v_suf.stride(1),
        k_pre.stride(0), k_pre.stride(1), v_pre.stride(0), v_pre.stride(1),
        do_hsd.stride(0), do_hsd.stride(1), do_hsd.stride(2),
        out_hsd.stride(0), out_hsd.stride(1), out_hsd.stride(2),
        lse.stride(0), lse.stride(1),
        part_dq.stride(0), part_dq.stride(1), part_dq.stride(2), part_dq.stride(3),
        part_dk.stride(0), part_dk.stride(1), part_dk.stride(2),
        part_dv.stride(0), part_dv.stride(1), part_dv.stride(2),
        D ** -0.5, SQ=SQ, HEAD_DIM=D, BLOCK_N=SQ, NUM_SPLITS=NS, num_warps=4, num_stages=1,
    )
    _gqa_act_bwd_reduce_kernel[(H + 2, SQ)](
        part_dq, part_dk, part_dv, dq, dk_s, dv_s,
        part_dq.stride(0), part_dq.stride(1), part_dq.stride(2), part_dq.stride(3),
        part_dk.stride(0), part_dk.stride(1), part_dk.stride(2),
        part_dv.stride(0), part_dv.stride(1), part_dv.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2), dk_s.stride(0), dk_s.stride(1), dv_s.stride(0), dv_s.stride(1),
        NUM_HEADS=H, NUM_SPLITS=NS, HEAD_DIM=D, num_warps=4, num_stages=1,
    )
    return dq, dk_s, dv_s


@_triton_gqa_act_bwd.register_fake
def _(q_hsd, k_suf, v_suf, k_pre, v_pre, do_hsd, out_hsd, lse, pre_len):
    return torch.empty_like(q_hsd), torch.empty_like(k_suf), torch.empty_like(v_suf)


def _setup_gqa_act_ctx(ctx, inputs, output):
    q_hsd, k_suf, v_suf, k_pre, v_pre, pre_len = inputs
    out, lse = output
    ctx.save_for_backward(q_hsd, k_suf, v_suf, k_pre, v_pre, out, lse, pre_len)


def _bwd_gqa_act(ctx, grad_out, _grad_lse):
    q_hsd, k_suf, v_suf, k_pre, v_pre, out, lse, pre_len = ctx.saved_tensors
    dq, dk_s, dv_s = _triton_gqa_act_bwd(q_hsd, k_suf, v_suf, k_pre, v_pre, grad_out.contiguous(), out, lse, pre_len)
    return dq, dk_s, dv_s, None, None, None


_triton_gqa_act_fwd.register_autograd(_bwd_gqa_act, setup_context=_setup_gqa_act_ctx)


@torch.library.custom_op("openpi_rba::flash_sdpa_bhsd", mutates_args=())
def _flash_sdpa_bhsd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(q, k, v)


@_flash_sdpa_bhsd.register_fake
def _(q, k, v):
    return torch.empty_like(q)


@torch.library.custom_op("openpi_rba::varlen_flash_gqa", mutates_args=())
def _varlen_flash_gqa(q_shd: torch.Tensor, k_skd: torch.Tensor, v_skd: torch.Tensor, cu_seq: torch.Tensor) -> torch.Tensor:
    max_s = q_shd.shape[0]
    scale = q_shd.shape[-1] ** -0.5
    return torch.ops.aten._flash_attention_forward(
        q_shd, k_skd, v_skd, cu_seq, cu_seq, max_s, max_s, 0.0, False, False, scale=scale
    )[0]


@_varlen_flash_gqa.register_fake
def _(q_shd, k_skd, v_skd, cu_seq):
    return torch.empty_like(q_shd)


# ---------------------------------------------------------------------------
# 2. Core Modules (SigLIP + PaliGemma-2B Prefix + Action Expert 300M)
# ---------------------------------------------------------------------------

def _orbax_to_torch_bf16(arr: Any, device: torch.device) -> torch.Tensor:
    np_arr = np.asarray(arr)
    if np_arr.dtype.name == "bfloat16":
        u16 = np.ascontiguousarray(np_arr.view(np.uint16))
        return torch.from_numpy(u16).view(torch.bfloat16).to(device=device, non_blocking=True)
    return torch.from_numpy(np.ascontiguousarray(np_arr)).to(device=device, dtype=torch.bfloat16, non_blocking=True)


def _orbax_to_torch_f32(arr: Any, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(np.asarray(arr, dtype=np.float32))).to(device=device, dtype=torch.float32, non_blocking=True)


class _RbaLinear(nn.Module):
    def __init__(self, weight_out_in: torch.Tensor, bias: Optional[torch.Tensor] = None, *, fp8: bool = False, out_fp16: bool = False) -> None:
        super().__init__()
        self.out_features = int(weight_out_in.shape[0])
        self.in_features = int(weight_out_in.shape[1])
        self.fp8 = bool(fp8)
        self.out_fp16 = bool(out_fp16 and fp8)
        if self.fp8:
            wf = weight_out_in.detach().to(torch.float32)
            w_scale = (wf.abs().amax() / 448.0).clamp(min=1e-12)
            w_fp8 = (wf / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            self.register_buffer("w_fp8_t", w_fp8.t())
            self.register_buffer("w_scale", w_scale.to(torch.float32))
            if bias is not None:
                self.register_buffer("bias", bias.detach().to(torch.float16 if self.out_fp16 else torch.bfloat16).contiguous())
            else:
                self.bias = None
        else:
            self.register_buffer("weight", weight_out_in.detach().to(torch.bfloat16).contiguous())
            if bias is not None:
                self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
            else:
                self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.fp8:
            return F.linear(x, self.weight, self.bias)
        orig_shape = x.shape
        x2 = x.reshape(-1, self.in_features)
        xf = x2.to(torch.float32)
        x_scale = (xf.abs().amax() * (1.0 / 448.0)).clamp(min=1e-12)
        x_fp8 = (xf * (1.0 / x_scale)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        y = torch._scaled_mm(
            x_fp8, self.w_fp8_t, scale_a=x_scale, scale_b=self.w_scale, bias=self.bias,
            out_dtype=(torch.float16 if self.out_fp16 else torch.bfloat16), use_fast_accum=True,
        )
        if self.out_fp16:
            y = y.to(torch.bfloat16)
        return y.view(*orig_shape[:-1], self.out_features)


def _rmsnorm_gemma(x: torch.Tensor, scale_p1: torch.Tensor) -> torch.Tensor:
    xf = x.to(torch.float32)
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * scale_p1).to(x.dtype)


def _adarmsnorm_gemma(x: torch.Tensor, scale_p1: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    xf = x.to(torch.float32)
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * scale_p1 + shift).to(x.dtype)


def _apply_rope_gemma(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.to(torch.float32)
    x1, x2 = xf.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


class _SigLIPBlock(nn.Module):
    def __init__(self, p: dict[str, Any], layer_idx: int, device: torch.device, *, fp8: bool = False) -> None:
        super().__init__()
        self.num_heads = 16
        self.head_dim = 72
        self.width = 1152
        self.register_buffer("ln0_w", _orbax_to_torch_bf16(p["LayerNorm_0"]["scale"][layer_idx], device))
        self.register_buffer("ln0_b", _orbax_to_torch_bf16(p["LayerNorm_0"]["bias"][layer_idx], device))
        self.register_buffer("ln1_w", _orbax_to_torch_bf16(p["LayerNorm_1"]["scale"][layer_idx], device))
        self.register_buffer("ln1_b", _orbax_to_torch_bf16(p["LayerNorm_1"]["bias"][layer_idx], device))

        attn = p["MultiHeadDotProductAttention_0"]
        wq = _orbax_to_torch_bf16(attn["query"]["kernel"][layer_idx], device).reshape(1152, 1152).t()
        wk = _orbax_to_torch_bf16(attn["key"]["kernel"][layer_idx], device).reshape(1152, 1152).t()
        wv = _orbax_to_torch_bf16(attn["value"]["kernel"][layer_idx], device).reshape(1152, 1152).t()
        bq = _orbax_to_torch_bf16(attn["query"]["bias"][layer_idx], device).reshape(1152)
        bk = _orbax_to_torch_bf16(attn["key"]["bias"][layer_idx], device).reshape(1152)
        bv = _orbax_to_torch_bf16(attn["value"]["bias"][layer_idx], device).reshape(1152)
        self.qkv = _RbaLinear(torch.cat([wq, wk, wv], dim=0), torch.cat([bq, bk, bv], dim=0), fp8=fp8, out_fp16=False)
        self.out_proj = _RbaLinear(
            _orbax_to_torch_bf16(attn["out"]["kernel"][layer_idx], device).reshape(1152, 1152).t(),
            _orbax_to_torch_bf16(attn["out"]["bias"][layer_idx], device).reshape(1152),
            fp8=fp8, out_fp16=False,
        )
        mlp = p["MlpBlock_0"]
        self.fc1 = _RbaLinear(_orbax_to_torch_bf16(mlp["Dense_0"]["kernel"][layer_idx], device).t(), _orbax_to_torch_bf16(mlp["Dense_0"]["bias"][layer_idx], device), fp8=fp8, out_fp16=False)
        self.fc2 = _RbaLinear(_orbax_to_torch_bf16(mlp["Dense_1"]["kernel"][layer_idx], device).t(), _orbax_to_torch_bf16(mlp["Dense_1"]["bias"][layer_idx], device), fp8=fp8, out_fp16=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        y = F.layer_norm(x, (self.width,), self.ln0_w, self.ln0_b, eps=1e-6)
        qkv = self.qkv(y).view(b, s, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        attn = _flash_sdpa_bhsd(q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous())
        x = x + self.out_proj(attn.transpose(1, 2).reshape(b, s, d))
        y2 = F.layer_norm(x, (self.width,), self.ln1_w, self.ln1_b, eps=1e-6)
        return x + self.fc2(F.gelu(self.fc1(y2), approximate="tanh"))


class _PaliGemmaPrefixBlock(nn.Module):
    def __init__(self, llm_layers: dict[str, Any], layer_idx: int, device: torch.device, *, is_last: bool = False, fp8: bool = False) -> None:
        super().__init__()
        self.is_last = is_last
        self.register_buffer("norm1_p1", (1.0 + _orbax_to_torch_f32(llm_layers["pre_attention_norm"]["scale"][layer_idx], device)))
        attn = llm_layers["attn"]
        wq = _orbax_to_torch_bf16(attn["q_einsum"]["w"][layer_idx], device).permute(0, 2, 1).reshape(2048, 2048)
        wkv = _orbax_to_torch_bf16(attn["kv_einsum"]["w"][layer_idx], device).permute(0, 1, 3, 2).reshape(512, 2048)
        if is_last:
            self.kv_only = _RbaLinear(wkv, None, fp8=False)
            self.qkv = None
        else:
            self.kv_only = None
            self.qkv = _RbaLinear(torch.cat([wq, wkv], dim=0), None, fp8=fp8, out_fp16=False)
            wo = _orbax_to_torch_bf16(attn["attn_vec_einsum"]["w"][layer_idx], device).reshape(2048, 2048).t()
            self.o_proj = _RbaLinear(wo, None, fp8=fp8, out_fp16=False)
            self.register_buffer("norm2_p1", (1.0 + _orbax_to_torch_f32(llm_layers["pre_ffw_norm"]["scale"][layer_idx], device)))
            mlp = llm_layers["mlp"]
            wg = _orbax_to_torch_bf16(mlp["gating_einsum"][layer_idx], device).permute(0, 2, 1).reshape(32768, 2048)
            wl = _orbax_to_torch_bf16(mlp["linear"][layer_idx], device).t()
            self.gate_up = _RbaLinear(wg, None, fp8=fp8, out_fp16=fp8)
            self.down_proj = _RbaLinear(wl, None, fp8=fp8, out_fp16=fp8)

    def forward(self, x_sd: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cu_seq: torch.Tensor, valid_mask: torch.Tensor) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        s = x_sd.shape[0]
        xn = _rmsnorm_gemma(x_sd, self.norm1_p1)
        if self.is_last:
            k, v = self.kv_only(xn).split(256, dim=-1)
            k = _apply_rope_gemma(k.view(s, 1, 256), cos, sin).view(s, 256)
            return None, k, v.contiguous()

        q, k, v = self.qkv(xn).split((2048, 256, 256), dim=-1)
        q = _apply_rope_gemma(q.view(s, 8, 256), cos, sin)
        k = _apply_rope_gemma(k.view(s, 1, 256), cos, sin)
        v_1 = v.view(s, 1, 256).contiguous()

        attn_out = _varlen_flash_gqa(q, k, v_1, cu_seq).reshape(s, 2048)
        attn_out = torch.where(valid_mask, attn_out, 0.0)
        x_sd = x_sd + self.o_proj(attn_out)
        xn2 = _rmsnorm_gemma(x_sd, self.norm2_p1)
        g, u = self.gate_up(xn2).chunk(2, dim=-1)
        x_sd = x_sd + self.down_proj(F.gelu(g, approximate="tanh") * u)
        return x_sd, k.view(s, 256), v_1.view(s, 256)

    def forward_masked(self, x_sd: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Exact fallback for non-contiguous camera/prompt masks."""
        s = x_sd.shape[0]
        xn = _rmsnorm_gemma(x_sd, self.norm1_p1)
        if self.is_last:
            k, v = self.kv_only(xn).split(256, dim=-1)
            k = _apply_rope_gemma(k.view(s, 1, 256), cos, sin).view(s, 256)
            return None, k, v.contiguous()
        q, k, v = self.qkv(xn).split((2048, 256, 256), dim=-1)
        q = _apply_rope_gemma(q.view(s, 8, 256), cos, sin)
        k = _apply_rope_gemma(k.view(s, 1, 256), cos, sin)
        v_1 = v.view(s, 1, 256)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0).expand(1, 8, s, 256),
            v_1.transpose(0, 1).unsqueeze(0).expand(1, 8, s, 256),
            attn_mask=attn_mask,
        )[0].transpose(0, 1).reshape(s, 2048)
        x_sd = x_sd + self.o_proj(attn_out)
        xn2 = _rmsnorm_gemma(x_sd, self.norm2_p1)
        g, u = self.gate_up(xn2).chunk(2, dim=-1)
        x_sd = x_sd + self.down_proj(F.gelu(g, approximate="tanh") * u)
        return x_sd, k.view(s, 256), v_1.view(s, 256)


class _ActionExpertBlock(nn.Module):
    def __init__(self, llm_layers: dict[str, Any], layer_idx: int, device: torch.device) -> None:
        super().__init__()
        attn = llm_layers["attn"]
        wq = _orbax_to_torch_bf16(attn["q_einsum_1"]["w"][layer_idx], device).permute(0, 2, 1).reshape(2048, 1024)
        wkv = _orbax_to_torch_bf16(attn["kv_einsum_1"]["w"][layer_idx], device).permute(0, 1, 3, 2).reshape(512, 1024)
        self.qkv = _RbaLinear(torch.cat([wq, wkv], dim=0), None, fp8=False)
        self.o_proj = _RbaLinear(_orbax_to_torch_bf16(attn["attn_vec_einsum_1"]["w"][layer_idx], device).reshape(2048, 1024).t(), None, fp8=False)
        mlp = llm_layers["mlp_1"]
        self.gate_up = _RbaLinear(_orbax_to_torch_bf16(mlp["gating_einsum"][layer_idx], device).permute(0, 2, 1).reshape(8192, 1024), None, fp8=False)
        self.down_proj = _RbaLinear(_orbax_to_torch_bf16(mlp["linear"][layer_idx], device).t(), None, fp8=False)

    def forward(
        self,
        x_sd: torch.Tensor,
        k_pre: torch.Tensor,
        v_pre: torch.Tensor,
        pre_len: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        a_scale_p1: torch.Tensor,
        a_shift: torch.Tensor,
        a_gate: torch.Tensor,
        f_scale_p1: torch.Tensor,
        f_shift: torch.Tensor,
        f_gate: torch.Tensor,
    ) -> torch.Tensor:
        sq = x_sd.shape[0]
        xn = _adarmsnorm_gemma(x_sd, a_scale_p1, a_shift)
        q, k_s, v_s = self.qkv(xn).split((2048, 256, 256), dim=-1)
        q = _apply_rope_gemma(q.view(sq, 8, 256), cos, sin).transpose(0, 1).contiguous()
        k_s = _apply_rope_gemma(k_s.view(sq, 1, 256), cos, sin).view(sq, 256).contiguous()
        v_s = v_s.contiguous()

        attn_hsd, _ = _triton_gqa_act_fwd(q, k_s, v_s, k_pre, v_pre, pre_len)
        attn_out = attn_hsd.transpose(0, 1).reshape(sq, 2048)

        x_sd = x_sd + self.o_proj(attn_out) * a_gate
        xn2 = _adarmsnorm_gemma(x_sd, f_scale_p1, f_shift)
        g, u = self.gate_up(xn2).chunk(2, dim=-1)
        return x_sd + self.down_proj(F.gelu(g, approximate="tanh") * u) * f_gate

    def forward_masked(
        self,
        x_sd: torch.Tensor,
        k_pre: torch.Tensor,
        v_pre: torch.Tensor,
        attn_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        a_scale_p1: torch.Tensor,
        a_shift: torch.Tensor,
        a_gate: torch.Tensor,
        f_scale_p1: torch.Tensor,
        f_shift: torch.Tensor,
        f_gate: torch.Tensor,
    ) -> torch.Tensor:
        sq = x_sd.shape[0]
        xn = _adarmsnorm_gemma(x_sd, a_scale_p1, a_shift)
        q, k_s, v_s = self.qkv(xn).split((2048, 256, 256), dim=-1)
        q = _apply_rope_gemma(q.view(sq, 8, 256), cos, sin)
        k_s = _apply_rope_gemma(k_s.view(sq, 1, 256), cos, sin).view(sq, 256)
        k_all = torch.cat((k_pre, k_s), dim=0)
        v_all = torch.cat((v_pre, v_s), dim=0)
        tot = k_all.shape[0]
        attn_out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k_all.view(1, 1, tot, 256).expand(1, 8, tot, 256),
            v_all.view(1, 1, tot, 256).expand(1, 8, tot, 256),
            attn_mask=attn_mask,
        )[0].transpose(0, 1).reshape(sq, 2048)
        x_sd = x_sd + self.o_proj(attn_out) * a_gate
        xn2 = _adarmsnorm_gemma(x_sd, f_scale_p1, f_shift)
        g, u = self.gate_up(xn2).chunk(2, dim=-1)
        return x_sd + self.down_proj(F.gelu(g, approximate="tanh") * u) * f_gate


class _Pi05PrefixCore(nn.Module):
    def __init__(self, params: dict[str, Any], device: torch.device, *, max_token_len: int = 256, fp8_siglip: bool = True, fp8_llm: bool = True) -> None:
        super().__init__()
        self.max_token_len = max_token_len
        self.total_prefix_len = 768 + max_token_len
        self.register_buffer("prefix_idx", torch.arange(self.total_prefix_len, device=device, dtype=torch.int32))
        img_p = params["PaliGemma"]["img"]
        self.register_buffer("patch_w", _orbax_to_torch_f32(img_p["embedding"]["kernel"], device).permute(3, 2, 0, 1).contiguous())
        self.register_buffer("patch_b", _orbax_to_torch_f32(img_p["embedding"]["bias"], device).contiguous())
        self.register_buffer("pos_emb", _orbax_to_torch_f32(img_p["pos_embedding"], device).contiguous())
        enc_p = img_p["Transformer"]
        self.siglip_blocks = nn.ModuleList([_SigLIPBlock(enc_p["encoderblock"], i, device, fp8=fp8_siglip) for i in range(27)])
        self.register_buffer("enc_norm_w", _orbax_to_torch_bf16(enc_p["encoder_norm"]["scale"], device))
        self.register_buffer("enc_norm_b", _orbax_to_torch_bf16(enc_p["encoder_norm"]["bias"], device))
        self.img_head = _RbaLinear(_orbax_to_torch_bf16(img_p["head"]["kernel"], device).t(), _orbax_to_torch_bf16(img_p["head"]["bias"], device), fp8=False)

        llm_p = params["PaliGemma"]["llm"]
        self.register_buffer("embed_table", _orbax_to_torch_bf16(llm_p["embedder"]["input_embedding"], device).contiguous())
        self.llm_blocks = nn.ModuleList([_PaliGemmaPrefixBlock(llm_p["layers"], i, device, is_last=(i == 17), fp8=fp8_llm) for i in range(18)])
        freq_exp = (2.0 / 256.0) * torch.arange(128, device=device, dtype=torch.float32)
        inv_ts = (1.0 / (10_000.0 ** freq_exp)).view(1, 1, 128)
        pos_n = torch.arange(self.total_prefix_len, device=device, dtype=torch.float32).view(self.total_prefix_len, 1, 1)
        self.register_buffer("prefix_cos", torch.cos(pos_n * inv_ts).contiguous())
        self.register_buffer("prefix_sin", torch.sin(pos_n * inv_ts).contiguous())
        self.register_buffer("rope_inv_ts", inv_ts.contiguous())
        self.register_buffer("zero_i32", torch.zeros((1,), device=device, dtype=torch.int32))

    def _encode_tokens(self, images_nchw_f32: torch.Tensor, tok_ids: torch.Tensor) -> torch.Tensor:
        x_img = F.conv2d(images_nchw_f32, self.patch_w, self.patch_b, stride=14)
        x_img = (x_img.permute(0, 2, 3, 1).reshape(3, 256, 1152) + self.pos_emb).to(torch.bfloat16)
        for blk in self.siglip_blocks:
            x_img = blk(x_img)
        x_img = F.layer_norm(x_img, (1152,), self.enc_norm_w, self.enc_norm_b, eps=1e-6)
        x_img = self.img_head(x_img).reshape(768, 2048)
        x_txt = (F.embedding(tok_ids, self.embed_table) * math.sqrt(2048.0)).to(torch.bfloat16)
        return torch.cat((x_img, x_txt), dim=0)

    def forward(self, images_nchw_f32: torch.Tensor, tok_ids: torch.Tensor, pre_len: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_sd = self._encode_tokens(images_nchw_f32, tok_ids)
        valid_mask = (self.prefix_idx < pre_len).unsqueeze(-1)
        x_sd = torch.where(valid_mask, x_sd, 0.0)
        cu_seq = torch.cat((self.zero_i32, pre_len), dim=0)
        k_list, v_list = [], []
        for blk in self.llm_blocks:
            x_sd, k, v = blk(x_sd, self.prefix_cos, self.prefix_sin, cu_seq, valid_mask)
            k_list.append(k)
            v_list.append(v)
        return torch.stack(k_list, dim=0), torch.stack(v_list, dim=0)

    def forward_masked(self, images_nchw_f32: torch.Tensor, img_masks: torch.Tensor, tok_ids: torch.Tensor, tok_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self._encode_tokens(images_nchw_f32, tok_ids)
        img_tm = img_masks.view(3, 1).expand(3, 256).reshape(768)
        prefix_mask = torch.cat((img_tm, tok_mask), dim=0)
        pos = (prefix_mask.to(torch.int32).cumsum(dim=0) - 1).to(torch.float32).view(-1, 1, 1)
        rad = pos * self.rope_inv_ts
        cos, sin = torch.cos(rad), torch.sin(rad)
        attn_mask = (prefix_mask[None, :] & prefix_mask[:, None]).view(1, 1, self.total_prefix_len, self.total_prefix_len)
        k_list, v_list = [], []
        for blk in self.llm_blocks:
            h, k, v = blk.forward_masked(h, cos, sin, attn_mask)
            k_list.append(k)
            v_list.append(v)
        return torch.stack(k_list, dim=0), torch.stack(v_list, dim=0), prefix_mask


class _Pi05ActionExpertCore(nn.Module):
    def __init__(self, params: dict[str, Any], device: torch.device, *, action_horizon: int = 32, num_steps: int = 10, clean_time: float = 0.0) -> None:
        super().__init__()
        self.action_horizon = action_horizon
        self.num_steps = num_steps
        self.action_in_proj = _RbaLinear(_orbax_to_torch_bf16(params["action_in_proj"]["kernel"], device).t(), _orbax_to_torch_bf16(params["action_in_proj"]["bias"], device), fp8=False)
        self.action_out_proj = _RbaLinear(_orbax_to_torch_bf16(params["action_out_proj"]["kernel"], device).t(), _orbax_to_torch_bf16(params["action_out_proj"]["bias"], device), fp8=False)
        llm_p = params["PaliGemma"]["llm"]
        self.blocks = nn.ModuleList([_ActionExpertBlock(llm_p["layers"], i, device) for i in range(18)])

        with torch.no_grad():
            t_in_w = _orbax_to_torch_f32(params["time_mlp_in"]["kernel"], device).t()
            t_in_b = _orbax_to_torch_f32(params["time_mlp_in"]["bias"], device)
            t_out_w = _orbax_to_torch_f32(params["time_mlp_out"]["kernel"], device).t()
            t_out_b = _orbax_to_torch_f32(params["time_mlp_out"]["bias"], device)
            frac = torch.linspace(0.0, 1.0, 512, device=device, dtype=torch.float64)
            inv_period_2pi = (2.0 * math.pi / (4e-3 * (4.0 / 4e-3) ** frac)).to(torch.float32)
            dt = -1.0 / num_steps
            ts = torch.tensor([1.0 + i * dt for i in range(num_steps)] + [clean_time], device=device, dtype=torch.float32)
            sin_in = ts[:, None] * inv_period_2pi[None, :]
            t_emb = F.silu(F.linear(torch.cat((torch.sin(sin_in), torch.cos(sin_in)), dim=-1), t_in_w, t_in_b))
            adarms_cond = F.silu(F.linear(t_emb, t_out_w, t_out_b)).to(torch.bfloat16)

            pa_w = _orbax_to_torch_bf16(llm_p["layers"]["pre_attention_norm_1"]["Dense_0"]["kernel"], device)
            pa_b = _orbax_to_torch_bf16(llm_p["layers"]["pre_attention_norm_1"]["Dense_0"]["bias"], device)
            pf_w = _orbax_to_torch_bf16(llm_p["layers"]["pre_ffw_norm_1"]["Dense_0"]["kernel"], device)
            pf_b = _orbax_to_torch_bf16(llm_p["layers"]["pre_ffw_norm_1"]["Dense_0"]["bias"], device)
            fn_w = _orbax_to_torch_bf16(llm_p["final_norm_1"]["Dense_0"]["kernel"], device)
            fn_b = _orbax_to_torch_bf16(llm_p["final_norm_1"]["Dense_0"]["bias"], device)

            pa_mod = torch.einsum("sd,ldk->slk", adarms_cond.float(), pa_w.float()) + pa_b.float()[None, :, :]
            pf_mod = torch.einsum("sd,ldk->slk", adarms_cond.float(), pf_w.float()) + pf_b.float()[None, :, :]
            fn_mod = torch.einsum("sd,dk->sk", adarms_cond.float(), fn_w.float()) + fn_b.float()[None, :]

            pa_s, pa_sh, pa_g = pa_mod.chunk(3, dim=-1)
            pf_s, pf_sh, pf_g = pf_mod.chunk(3, dim=-1)
            fn_s, fn_sh, _ = fn_mod.chunk(3, dim=-1)

            # Last row is the clean-time projection, shared by all delay masks.
            def register_modulation(name, values):
                self.register_buffer(name, values[:-1].contiguous())
                self.register_buffer("clean_" + name, values[-1].contiguous(), persistent=False)

            register_modulation("pa_scale_p1", (1.0 + pa_s).unsqueeze(2))
            register_modulation("pa_shift", pa_sh.unsqueeze(2))
            register_modulation("pa_gate", pa_g.to(torch.bfloat16).unsqueeze(2))
            register_modulation("pf_scale_p1", (1.0 + pf_s).unsqueeze(2))
            register_modulation("pf_shift", pf_sh.unsqueeze(2))
            register_modulation("pf_gate", pf_g.to(torch.bfloat16).unsqueeze(2))
            register_modulation("fn_scale_p1", (1.0 + fn_s).unsqueeze(1))
            register_modulation("fn_shift", fn_sh.unsqueeze(1))

            freq_exp = (2.0 / 256.0) * torch.arange(128, device=device, dtype=torch.float32)
            self.register_buffer("rope_inv_ts", (1.0 / (10_000.0 ** freq_exp)).view(1, 1, 128).contiguous())
            self.register_buffer("suffix_offsets", torch.arange(action_horizon, device=device, dtype=torch.float32).view(action_horizon, 1, 1))

    def suffix_rope(self, pre_len: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = pre_len.to(torch.float32).view(1, 1, 1) + self.suffix_offsets
        rad = pos * self.rope_inv_ts
        return torch.cos(rad), torch.sin(rad)

    def step_modulation(self, step_idx, prefix_mask_bool=None):
        if prefix_mask_bool is None:
            return (
                self.pa_scale_p1[step_idx], self.pa_shift[step_idx], self.pa_gate[step_idx],
                self.pf_scale_p1[step_idx], self.pf_shift[step_idx], self.pf_gate[step_idx],
                self.fn_scale_p1[step_idx], self.fn_shift[step_idx],
            )
        # [H, 1] selects tokens, with an extra leading axis for the 18 layers.
        layers = prefix_mask_bool[None]
        return (
            torch.where(layers, self.clean_pa_scale_p1, self.pa_scale_p1[step_idx]),
            torch.where(layers, self.clean_pa_shift, self.pa_shift[step_idx]),
            torch.where(layers, self.clean_pa_gate, self.pa_gate[step_idx]),
            torch.where(layers, self.clean_pf_scale_p1, self.pf_scale_p1[step_idx]),
            torch.where(layers, self.clean_pf_shift, self.pf_shift[step_idx]),
            torch.where(layers, self.clean_pf_gate, self.pf_gate[step_idx]),
            torch.where(prefix_mask_bool, self.clean_fn_scale_p1, self.fn_scale_p1[step_idx]),
            torch.where(prefix_mask_bool, self.clean_fn_shift, self.fn_shift[step_idx]),
        )

    def velocity_masked(
        self, x_t, step_idx, k_cache, v_cache, attn_mask, cos, sin, prefix_mask_bool=None
    ) -> torch.Tensor:
        h = self.action_in_proj(x_t.to(torch.bfloat16))
        pa_s, pa_sh, pa_g, pf_s, pf_sh, pf_g, fn_s, fn_sh = self.step_modulation(step_idx, prefix_mask_bool)
        for l, blk in enumerate(self.blocks):
            h = blk.forward_masked(h, k_cache[l], v_cache[l], attn_mask, cos, sin, pa_s[l], pa_sh[l], pa_g[l], pf_s[l], pf_sh[l], pf_g[l])
        h = _adarmsnorm_gemma(h, fn_s, fn_sh)
        return self.action_out_proj(h).to(torch.float32)


class _VelocityStepParam(nn.Module):
    def __init__(self, action_core: _Pi05ActionExpertCore) -> None:
        super().__init__()
        self.action_in_proj = action_core.action_in_proj
        self.action_out_proj = action_core.action_out_proj
        self.blocks = action_core.blocks

    def forward(
        self, x_t: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, pre_len: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor,
        pa_s: torch.Tensor, pa_sh: torch.Tensor, pa_g: torch.Tensor,
        pf_s: torch.Tensor, pf_sh: torch.Tensor, pf_g: torch.Tensor,
        fn_s: torch.Tensor, fn_sh: torch.Tensor,
    ) -> torch.Tensor:
        h = self.action_in_proj(x_t.to(torch.bfloat16))
        for l, blk in enumerate(self.blocks):
            h = blk(h, k_cache[l], v_cache[l], pre_len, cos, sin, pa_s[l], pa_sh[l], pa_g[l], pf_s[l], pf_sh[l], pf_g[l])
        h = _adarmsnorm_gemma(h, fn_s, fn_sh)
        return self.action_out_proj(h).to(torch.float32)


class _VelocityStepPrefix(nn.Module):
    """Select clean versus step modulation inside each compiled block."""

    def __init__(self, action_core: _Pi05ActionExpertCore) -> None:
        super().__init__()
        self.core = action_core

    def forward(
        self, x_t: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, pre_len: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor, prefix_mask_bool: torch.Tensor,
        pa_s: torch.Tensor, pa_sh: torch.Tensor, pa_g: torch.Tensor,
        pf_s: torch.Tensor, pf_sh: torch.Tensor, pf_g: torch.Tensor,
        fn_s: torch.Tensor, fn_sh: torch.Tensor,
    ) -> torch.Tensor:
        ac = self.core
        h = ac.action_in_proj(x_t.to(torch.bfloat16))
        # Index before broadcasting so Inductor can fuse each selection into its consumer.
        for layer, block in enumerate(ac.blocks):
            h = block(
                h, k_cache[layer], v_cache[layer], pre_len, cos, sin,
                torch.where(prefix_mask_bool, ac.clean_pa_scale_p1[layer], pa_s[layer]),
                torch.where(prefix_mask_bool, ac.clean_pa_shift[layer], pa_sh[layer]),
                torch.where(prefix_mask_bool, ac.clean_pa_gate[layer], pa_g[layer]),
                torch.where(prefix_mask_bool, ac.clean_pf_scale_p1[layer], pf_s[layer]),
                torch.where(prefix_mask_bool, ac.clean_pf_shift[layer], pf_sh[layer]),
                torch.where(prefix_mask_bool, ac.clean_pf_gate[layer], pf_g[layer]),
            )
        h = _adarmsnorm_gemma(
            h,
            torch.where(prefix_mask_bool, ac.clean_fn_scale_p1, fn_s),
            torch.where(prefix_mask_bool, ac.clean_fn_shift, fn_sh),
        )
        return ac.action_out_proj(h).to(torch.float32)


class FastPi05Engine:
    def __init__(
        self,
        params: dict[str, Any],
        device: str = "cuda:0",
        *,
        action_horizon: int = 32,
        action_dim: int = 56,
        max_token_len: int = 256,
        num_steps: int = 10,
        fp8_siglip: bool = True,
        fp8_llm: bool = True,
        compile_mode: str = "default",
        use_cuda_graph: bool = True,
        clean_time: float = 0.0,
    ) -> None:
        torch.set_float32_matmul_precision("high")
        self.device = torch.device(device)
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.max_token_len = max_token_len
        self.num_steps = num_steps
        self.dt = -1.0 / num_steps
        self.use_cuda_graph = use_cuda_graph
        self.precision = "fp8" if (fp8_siglip or fp8_llm) else "bf16"

        self.prefix_core = _Pi05PrefixCore(params, self.device, max_token_len=max_token_len, fp8_siglip=fp8_siglip, fp8_llm=fp8_llm).eval()
        self.action_core = _Pi05ActionExpertCore(
            params, self.device, action_horizon=action_horizon, num_steps=num_steps, clean_time=clean_time
        ).eval()

        eps = float(np.finfo(np.float32).eps)
        self.ts = [1.0 + i * self.dt for i in range(num_steps)]
        self.raw_ws = [
            torch.tensor((t * t + (1.0 - t) ** 2) / max(t * (1.0 - t), eps), device=self.device, dtype=torch.float32)
            for t in self.ts
        ]

        self._vel_step_mod = _VelocityStepParam(self.action_core).eval()
        if compile_mode != "off":
            self._prefix_fn = torch.compile(self.prefix_core, mode=compile_mode, fullgraph=True)
            self._vel_fn = torch.compile(self._vel_step_mod, mode=compile_mode, fullgraph=True)
            self._vel_prefix_fn = torch.compile(
                _VelocityStepPrefix(self.action_core).eval(), mode=compile_mode, fullgraph=True
            )
        else:
            self._prefix_fn = self.prefix_core
            self._vel_fn = self._vel_step_mod
            self._vel_prefix_fn = _VelocityStepPrefix(self.action_core).eval()

        self._std_graph: Optional[dict[str, Any]] = None
        self._rtc_graph: Optional[dict[str, Any]] = None
        self._rtc_prefix_graph: Optional[dict[str, Any]] = None
        self._pin_tok = torch.empty((max_token_len,), dtype=torch.int64, pin_memory=True)
        self._pin_noise = torch.empty((action_horizon, action_dim), dtype=torch.float32, pin_memory=True)
        self._pin_prev = torch.empty((action_horizon, action_dim), dtype=torch.float32, pin_memory=True)
        self._pin_w = torch.empty((action_horizon, 1), dtype=torch.float32, pin_memory=True)
        self._pin_mask = torch.empty((action_horizon, 1), dtype=torch.bool, pin_memory=True)
        self._img_buf = torch.full((3, 3, 224, 224), -1.0, device=self.device, dtype=torch.float32)

    def _run_std_ungraphed(self, imgs: torch.Tensor, tok_ids: torch.Tensor, pre_len: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        k_cache, v_cache = self._prefix_fn(imgs, tok_ids, pre_len)
        cos, sin = self.action_core.suffix_rope(pre_len)
        x_t = noise
        ac = self.action_core
        for s_idx in range(self.num_steps):
            v_t = self._vel_fn(
                x_t, k_cache, v_cache, pre_len, cos, sin,
                ac.pa_scale_p1[s_idx], ac.pa_shift[s_idx], ac.pa_gate[s_idx],
                ac.pf_scale_p1[s_idx], ac.pf_shift[s_idx], ac.pf_gate[s_idx],
                ac.fn_scale_p1[s_idx], ac.fn_shift[s_idx],
            )
            x_t = x_t + self.dt * v_t
        return x_t

    def _run_rtc_ungraphed(self, imgs: torch.Tensor, tok_ids: torch.Tensor, pre_len: torch.Tensor, noise: torch.Tensor, prev_act: torch.Tensor, prefix_w: torch.Tensor, mgw: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            k_cache, v_cache = self._prefix_fn(imgs, tok_ids, pre_len)
            cos, sin = self.action_core.suffix_rope(pre_len)
        x_t = noise
        ac = self.action_core
        for s_idx in range(self.num_steps):
            t_val = self.ts[s_idx]
            with torch.enable_grad():
                x_in = x_t.detach().requires_grad_(True)
                v_t = self._vel_fn(
                    x_in, k_cache, v_cache, pre_len, cos, sin,
                    ac.pa_scale_p1[s_idx], ac.pa_shift[s_idx], ac.pa_gate[s_idx],
                    ac.pf_scale_p1[s_idx], ac.pf_shift[s_idx], ac.pf_gate[s_idx],
                    ac.fn_scale_p1[s_idx], ac.fn_shift[s_idx],
                )
                x0_hat = x_in - t_val * v_t
                err = (prev_act - x0_hat).detach() * prefix_w
                corr = torch.autograd.grad(x0_hat, x_in, grad_outputs=err, create_graph=False)[0]
            g_w = torch.minimum(mgw, self.raw_ws[s_idx])
            x_t = x_t + self.dt * (v_t.detach() - g_w * corr.detach())
        return x_t

    @torch.no_grad()
    def _run_rtc_prefix_ungraphed(self, imgs, tok_ids, pre_len, noise, prev_act, prefix_mask_bool):
        k_cache, v_cache = self._prefix_fn(imgs, tok_ids, pre_len)
        cos, sin = self.action_core.suffix_rope(pre_len)
        x_t = torch.where(prefix_mask_bool, prev_act, noise)
        ac = self.action_core
        for step_idx in range(self.num_steps):
            v_t = self._vel_prefix_fn(
                x_t, k_cache, v_cache, pre_len, cos, sin, prefix_mask_bool,
                ac.pa_scale_p1[step_idx], ac.pa_shift[step_idx], ac.pa_gate[step_idx],
                ac.pf_scale_p1[step_idx], ac.pf_shift[step_idx], ac.pf_gate[step_idx],
                ac.fn_scale_p1[step_idx], ac.fn_shift[step_idx],
            )
            x_t = torch.where(prefix_mask_bool, prev_act, x_t + self.dt * v_t)
        return x_t

    def warmup_rtc_prefix(self) -> None:
        if self._rtc_prefix_graph is not None:
            return
        s_imgs = torch.zeros((3, 3, 224, 224), device=self.device, dtype=torch.float32)
        s_tok = torch.zeros((self.max_token_len,), device=self.device, dtype=torch.int64)
        s_len = torch.tensor([768 + min(192, self.max_token_len)], device=self.device, dtype=torch.int32)
        s_noise = torch.zeros((self.action_horizon, self.action_dim), device=self.device, dtype=torch.float32)
        s_prev = torch.zeros((self.action_horizon, self.action_dim), device=self.device, dtype=torch.float32)
        s_mask = torch.zeros((self.action_horizon, 1), device=self.device, dtype=torch.bool)
        stream = torch.cuda.Stream(self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                _ = self._run_rtc_prefix_ungraphed(s_imgs, s_tok, s_len, s_noise, s_prev, s_mask)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        if self.use_cuda_graph:
            g = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(g, stream=stream):
                s_out = self._run_rtc_prefix_ungraphed(s_imgs, s_tok, s_len, s_noise, s_prev, s_mask)
            torch.cuda.synchronize(self.device)
            self._rtc_prefix_graph = dict(g=g, imgs=s_imgs, tok=s_tok, pre_len=s_len, noise=s_noise, prev=s_prev, mask=s_mask, out=s_out)

    def warmup_std(self) -> None:
        if self._std_graph is not None:
            return
        s_imgs = torch.zeros((3, 3, 224, 224), device=self.device, dtype=torch.float32)
        s_tok = torch.zeros((self.max_token_len,), device=self.device, dtype=torch.int64)
        s_len = torch.tensor([768 + min(192, self.max_token_len)], device=self.device, dtype=torch.int32)
        s_noise = torch.zeros((self.action_horizon, self.action_dim), device=self.device, dtype=torch.float32)
        stream = torch.cuda.Stream(self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                _ = self._run_std_ungraphed(s_imgs, s_tok, s_len, s_noise)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        if self.use_cuda_graph:
            g = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(g, stream=stream):
                s_out = self._run_std_ungraphed(s_imgs, s_tok, s_len, s_noise)
            torch.cuda.synchronize(self.device)
            self._std_graph = dict(g=g, imgs=s_imgs, tok=s_tok, pre_len=s_len, noise=s_noise, out=s_out)

    def warmup_rtc(self) -> None:
        if self._rtc_graph is not None:
            return
        s_imgs = torch.zeros((3, 3, 224, 224), device=self.device, dtype=torch.float32)
        s_tok = torch.zeros((self.max_token_len,), device=self.device, dtype=torch.int64)
        s_len = torch.tensor([768 + min(192, self.max_token_len)], device=self.device, dtype=torch.int32)
        s_noise = torch.zeros((self.action_horizon, self.action_dim), device=self.device, dtype=torch.float32)
        s_prev = torch.zeros((self.action_horizon, self.action_dim), device=self.device, dtype=torch.float32)
        s_w = torch.zeros((self.action_horizon, 1), device=self.device, dtype=torch.float32)
        s_mgw = torch.tensor(5.0, device=self.device, dtype=torch.float32)
        stream = torch.cuda.Stream(self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = self._run_rtc_ungraphed(s_imgs, s_tok, s_len, s_noise, s_prev, s_w, s_mgw)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        if self.use_cuda_graph:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                s_out = self._run_rtc_ungraphed(s_imgs, s_tok, s_len, s_noise, s_prev, s_w, s_mgw)
            torch.cuda.synchronize(self.device)
            self._rtc_graph = dict(g=g, imgs=s_imgs, tok=s_tok, pre_len=s_len, noise=s_noise, prev=s_prev, w=s_w, mgw=s_mgw, out=s_out)

    def preprocess_images_gpu(self, raw_images_hwc: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> torch.Tensor:
        """Exact GPU resize_with_pad (antialiased bilinear + black pad -> float32 [-1, 1], [3, 3, 224, 224])."""
        out = self._img_buf
        out.fill_(-1.0)
        for i, arr in enumerate(raw_images_hwc):
            arr = np.asarray(arr)
            if not arr.flags.writeable:
                arr = arr.copy()
            h, w = arr.shape[:2]
            if arr.dtype == np.uint8:
                if h == 224 and w == 224:
                    t = torch.from_numpy(arr).to(device=self.device, non_blocking=True).permute(2, 0, 1).to(torch.float32)
                    out[i].copy_(t.mul_(2.0 / 255.0).sub_(1.0))
                else:
                    ratio = max(w / 224.0, h / 224.0)
                    rh, rw = int(h / ratio), int(w / ratio)
                    ph0, pw0 = (224 - rh) // 2, (224 - rw) // 2
                    t = torch.from_numpy(arr).to(device=self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).to(torch.float32)
                    r = F.interpolate(t, size=(rh, rw), mode="bilinear", align_corners=False, antialias=True)
                    r = r[0].clamp_(0.0, 255.0).round_().mul_(2.0 / 255.0).sub_(1.0)
                    out[i, :, ph0:ph0 + rh, pw0:pw0 + rw].copy_(r)
            else:
                # Float32 [-1, 1] already
                t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device=self.device, non_blocking=True).permute(2, 0, 1)
                if h == 224 and w == 224:
                    out[i].copy_(t)
                else:
                    ratio = max(w / 224.0, h / 224.0)
                    rh, rw = int(h / ratio), int(w / ratio)
                    ph0, pw0 = (224 - rh) // 2, (224 - rw) // 2
                    r = F.interpolate(t.unsqueeze(0), size=(rh, rw), mode="bilinear", align_corners=False, antialias=True)[0].clamp_(-1.0, 1.0)
                    out[i, :, ph0:ph0 + rh, pw0:pw0 + rw].copy_(r)
        return out

    def infer_std(self, imgs_gpu: torch.Tensor, tok_ids_np: np.ndarray, valid_pre_len: int, noise_np: np.ndarray) -> np.ndarray:
        self._pin_tok.copy_(torch.from_numpy(tok_ids_np))
        self._pin_noise.copy_(torch.from_numpy(noise_np))
        if self.use_cuda_graph:
            if self._std_graph is None:
                self.warmup_std()
            e = self._std_graph
            e["imgs"].copy_(imgs_gpu, non_blocking=True)
            e["tok"].copy_(self._pin_tok, non_blocking=True)
            e["pre_len"].fill_(int(valid_pre_len))
            e["noise"].copy_(self._pin_noise, non_blocking=True)
            e["g"].replay()
            return e["out"].to(device="cpu", dtype=torch.float32).numpy()
        with torch.no_grad():
            tok_t = self._pin_tok.to(self.device, non_blocking=True)
            pre_t = torch.tensor([int(valid_pre_len)], device=self.device, dtype=torch.int32)
            noise_t = self._pin_noise.to(self.device, non_blocking=True)
            return self._run_std_ungraphed(imgs_gpu, tok_t, pre_t, noise_t).cpu().numpy()

    def infer_rtc(self, imgs_gpu: torch.Tensor, tok_ids_np: np.ndarray, valid_pre_len: int, noise_np: np.ndarray, prev_norm_np: np.ndarray, prefix_w_np: np.ndarray, max_guidance_weight: float) -> np.ndarray:
        self._pin_tok.copy_(torch.from_numpy(tok_ids_np))
        self._pin_noise.copy_(torch.from_numpy(noise_np))
        self._pin_prev.copy_(torch.from_numpy(prev_norm_np))
        self._pin_w.copy_(torch.from_numpy(prefix_w_np))
        if self.use_cuda_graph:
            if self._rtc_graph is None:
                self.warmup_rtc()
            e = self._rtc_graph
            e["imgs"].copy_(imgs_gpu, non_blocking=True)
            e["tok"].copy_(self._pin_tok, non_blocking=True)
            e["pre_len"].fill_(int(valid_pre_len))
            e["noise"].copy_(self._pin_noise, non_blocking=True)
            e["prev"].copy_(self._pin_prev, non_blocking=True)
            e["w"].copy_(self._pin_w, non_blocking=True)
            e["mgw"].fill_(float(max_guidance_weight))
            e["g"].replay()
            return e["out"].detach().to(device="cpu", dtype=torch.float32).numpy()
        tok_t = self._pin_tok.to(self.device, non_blocking=True)
        pre_t = torch.tensor([int(valid_pre_len)], device=self.device, dtype=torch.int32)
        noise_t = self._pin_noise.to(self.device, non_blocking=True)
        prev_t = self._pin_prev.to(self.device, non_blocking=True)
        w_t = self._pin_w.to(self.device, non_blocking=True)
        mgw_t = torch.tensor(float(max_guidance_weight), device=self.device, dtype=torch.float32)
        return self._run_rtc_ungraphed(imgs_gpu, tok_t, pre_t, noise_t, prev_t, w_t, mgw_t).detach().cpu().numpy()

    @torch.no_grad()
    def infer_rtc_prefix(self, imgs_gpu: torch.Tensor, tok_ids_np: np.ndarray, valid_pre_len: int, noise_np: np.ndarray, prev_norm_np: np.ndarray, prefix_mask_np: np.ndarray) -> np.ndarray:
        self._pin_tok.copy_(torch.from_numpy(tok_ids_np))
        self._pin_noise.copy_(torch.from_numpy(noise_np))
        self._pin_prev.copy_(torch.from_numpy(prev_norm_np))
        self._pin_mask.copy_(torch.from_numpy(prefix_mask_np.reshape(self.action_horizon, 1)))
        if self.use_cuda_graph:
            if self._rtc_prefix_graph is None:
                self.warmup_rtc_prefix()
            e = self._rtc_prefix_graph
            e["imgs"].copy_(imgs_gpu, non_blocking=True)
            e["tok"].copy_(self._pin_tok, non_blocking=True)
            e["pre_len"].fill_(int(valid_pre_len))
            e["noise"].copy_(self._pin_noise, non_blocking=True)
            e["prev"].copy_(self._pin_prev, non_blocking=True)
            e["mask"].copy_(self._pin_mask, non_blocking=True)
            e["g"].replay()
            return e["out"].detach().to(device="cpu", dtype=torch.float32).numpy()
        tok_t = self._pin_tok.to(self.device, non_blocking=True)
        pre_t = torch.tensor([int(valid_pre_len)], device=self.device, dtype=torch.int32)
        noise_t = self._pin_noise.to(self.device, non_blocking=True)
        prev_t = self._pin_prev.to(self.device, non_blocking=True)
        mask_t = self._pin_mask.to(self.device, non_blocking=True)
        return self._run_rtc_prefix_ungraphed(imgs_gpu, tok_t, pre_t, noise_t, prev_t, mask_t).detach().cpu().numpy()

    def infer_masked_fallback(
        self,
        imgs_gpu: torch.Tensor,
        img_masks_np: np.ndarray,
        tok_ids_np: np.ndarray,
        tok_mask_np: np.ndarray,
        noise_np: np.ndarray,
        *,
        prev_norm_np: Optional[np.ndarray] = None,
        prefix_w_np: Optional[np.ndarray] = None,
        max_guidance_weight: float = 5.0,
        prefix_mask_np: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exact masked eager fallback when camera or prompt masks are non-contiguous."""
        img_m = torch.from_numpy(img_masks_np).to(device=self.device, dtype=torch.bool)
        tok_t = torch.from_numpy(tok_ids_np).to(device=self.device, dtype=torch.int64)
        tok_m = torch.from_numpy(tok_mask_np).to(device=self.device, dtype=torch.bool)
        with torch.no_grad():
            k_cache, v_cache, prefix_mask = self.prefix_core.forward_masked(imgs_gpu, img_m, tok_t, tok_m)
            pre_len = prefix_mask.to(torch.int32).sum(dim=0, keepdim=True)
            cos, sin = self.action_core.suffix_rope(pre_len)
            suf_ones = torch.ones((1, 1, self.action_horizon, self.action_horizon), device=self.device, dtype=torch.bool)
            pre_broad = prefix_mask.view(1, 1, 1, -1).expand(1, 1, self.action_horizon, -1)
            attn_mask = torch.cat((pre_broad, suf_ones), dim=-1)

        x_t = torch.from_numpy(noise_np).to(device=self.device, dtype=torch.float32)
        if prefix_mask_np is not None:
            if prev_norm_np is None:
                raise ValueError("previous actions required for hard prefix RTC")
            with torch.no_grad():
                prev_t = torch.from_numpy(prev_norm_np).to(device=self.device, dtype=torch.float32)
                mask = torch.from_numpy(prefix_mask_np).to(device=self.device, dtype=torch.bool).view(-1, 1)
                x_t = torch.where(mask, prev_t, x_t)
                for s_idx in range(self.num_steps):
                    v_t = self.action_core.velocity_masked(
                        x_t, s_idx, k_cache, v_cache, attn_mask, cos, sin, prefix_mask_bool=mask
                    )
                    x_t = torch.where(mask, prev_t, x_t + self.dt * v_t)
                return x_t.cpu().numpy()
        if prev_norm_np is None:
            with torch.no_grad():
                for s_idx in range(self.num_steps):
                    v_t = self.action_core.velocity_masked(x_t, s_idx, k_cache, v_cache, attn_mask, cos, sin)
                    x_t = x_t + self.dt * v_t
            return x_t.cpu().numpy()

        prev_t = torch.from_numpy(prev_norm_np).to(device=self.device, dtype=torch.float32)
        w_t = torch.from_numpy(prefix_w_np).to(device=self.device, dtype=torch.float32)
        mgw_t = torch.tensor(float(max_guidance_weight), device=self.device, dtype=torch.float32)
        for s_idx in range(self.num_steps):
            t_val = self.ts[s_idx]
            with torch.enable_grad():
                x_in = x_t.detach().requires_grad_(True)
                v_t = self.action_core.velocity_masked(x_in, s_idx, k_cache, v_cache, attn_mask, cos, sin)
                x0_hat = x_in - t_val * v_t
                err = (prev_t - x0_hat).detach() * w_t
                corr = torch.autograd.grad(x0_hat, x_in, grad_outputs=err, create_graph=False)[0]
            g_w = torch.minimum(mgw_t, self.raw_ws[s_idx])
            x_t = x_t + self.dt * (v_t.detach() - g_w * corr.detach())
        return x_t.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# 3. Drop-In Policy Wrapper matching `openpi.policies.policy.Policy`
# ---------------------------------------------------------------------------

class FastPi05Policy:
    """Drop-in replacement for `openpi.policies.policy.Policy` backed by `FastPi05Engine`."""

    def __init__(
        self,
        engine: FastPi05Engine,
        *,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        gpu_resize: bool = True,
        seed: int = 0,
        training_time_rtc: TrainingTimeRTCConfig | None = None,
    ) -> None:
        filtered_in = [
            t for t in transforms
            if not (gpu_resize and type(t).__name__ == "ResizeImages")
        ]
        self._input_transform = _transforms.compose(filtered_in)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = dict(sample_kwargs or {})
        self._metadata = dict(metadata or {})
        self._engine = engine
        self._training_time_rtc = training_time_rtc
        self._action_horizon = int(engine.action_horizon)
        self._action_dim = int(engine.action_dim)
        self._np_rng = np.random.default_rng(seed)

    def _sample_noise(self, noise: Optional[np.ndarray]) -> np.ndarray:
        if noise is None:
            return self._np_rng.standard_normal((self._action_horizon, self._action_dim)).astype(np.float32)
        arr = np.asarray(noise, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.shape != (self._action_horizon, self._action_dim):
            raise ValueError(f"Expected noise shape {(self._action_horizon, self._action_dim)}, got {arr.shape}")
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _prepare_inputs(self, inputs: dict[str, Any]) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray, bool, int]:
        imgs_dict = inputs["image"]
        masks_dict = inputs["image_mask"]
        raw3 = tuple(imgs_dict[k] for k in IMAGE_KEYS)
        img_masks = np.asarray([bool(masks_dict[k]) for k in IMAGE_KEYS], dtype=np.bool_)
        imgs_gpu = self._engine.preprocess_images_gpu(raw3)
        tok_ids = np.ascontiguousarray(inputs["tokenized_prompt"], dtype=np.int64)
        tok_mask = np.ascontiguousarray(inputs["tokenized_prompt_mask"], dtype=np.bool_)
        valid_tok = int(tok_mask.sum())
        is_contiguous = bool(img_masks.all() and (valid_tok == 0 or tok_mask[:valid_tok].all()))
        return imgs_gpu, img_masks, tok_ids, tok_mask, is_contiguous, 768 + valid_tok

    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        # Shallow copy dict structure (avoid deep-copying 5MB raw RGB images!)
        inputs = {k: (dict(v) if isinstance(v, dict) else v) for k, v in obs.items()}
        inputs = self._input_transform(inputs)
        noise_np = self._sample_noise(noise)

        start_time = time.monotonic()
        imgs_gpu, img_masks, tok_ids, tok_mask, is_contig, valid_pre_len = self._prepare_inputs(inputs)
        if is_contig:
            actions = self._engine.infer_std(imgs_gpu, tok_ids, valid_pre_len, noise_np)
        else:
            actions = self._engine.infer_masked_fallback(imgs_gpu, img_masks, tok_ids, tok_mask, noise_np)
        model_time = time.monotonic() - start_time

        outputs = {
            "state": np.asarray(inputs["state"], dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
        }
        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000.0,
            "engine": f"rba_torch_{self._engine.precision}",
        }
        return outputs

    def infer_rtc(
        self,
        obs: dict,
        *,
        previous_actions: np.ndarray,
        inference_delay: int,
        rtc_config: RTCConfig,
        noise: np.ndarray | None = None,
    ) -> dict:
        rtc_config.validate(self._action_horizon)
        mode = rtc_config.mode if rtc_config.mode != "auto" else self.default_rtc_mode
        hard = mode == "training_time_hard_prefix"
        if hard:
            rtc_config.validate_delay(inference_delay, self._training_time_rtc)
        previous_actions = np.asarray(previous_actions, dtype=np.float32)
        if previous_actions.ndim != 2 or previous_actions.shape[1] != self._action_dim:
            raise ValueError(
                f"RTC previous_actions must have shape [steps, {self._action_dim}], got {previous_actions.shape}"
            )
        if previous_actions.shape[0] <= 0:
            raise ValueError("RTC previous_actions must contain at least one step")

        raw_inputs = {k: (dict(v) if isinstance(v, dict) else v) for k, v in obs.items()}
        raw_inputs["actions"] = previous_actions[: self._action_horizon].copy()
        inputs = self._input_transform(raw_inputs)

        transformed_previous = np.asarray(inputs.pop("actions"), dtype=np.float32)
        available = min(transformed_previous.shape[0], self._action_horizon)
        padded_previous = np.zeros((self._action_horizon, self._action_dim), dtype=np.float32)
        padded_previous[:available] = transformed_previous[:available]
        if hard:
            prefix_mask, eff_delay = build_hard_prefix_mask(self._action_horizon, inference_delay, available)
        else:
            prefix_weights = np.ascontiguousarray(
                build_exp_prefix_weights(
                    action_horizon=self._action_horizon,
                    inference_delay=inference_delay,
                    prefix_horizon=rtc_config.prefix_horizon,
                    available_prefix_steps=available,
                ),
                dtype=np.float32,
            )
        noise_np = self._sample_noise(noise)

        start_time = time.monotonic()
        imgs_gpu, img_masks, tok_ids, tok_mask, is_contig, valid_pre_len = self._prepare_inputs(inputs)
        if hard and is_contig:
            actions = self._engine.infer_rtc_prefix(
                imgs_gpu, tok_ids, valid_pre_len, noise_np, padded_previous, prefix_mask
            )
        elif hard:
            actions = self._engine.infer_masked_fallback(
                imgs_gpu, img_masks, tok_ids, tok_mask, noise_np,
                prev_norm_np=padded_previous, prefix_mask_np=prefix_mask,
            )
        elif is_contig:
            actions = self._engine.infer_rtc(
                imgs_gpu, tok_ids, valid_pre_len, noise_np,
                padded_previous, prefix_weights, float(rtc_config.max_guidance_weight),
            )
        else:
            actions = self._engine.infer_masked_fallback(
                imgs_gpu, img_masks, tok_ids, tok_mask, noise_np,
                prev_norm_np=padded_previous, prefix_w_np=prefix_weights,
                max_guidance_weight=float(rtc_config.max_guidance_weight),
            )
        model_time = time.monotonic() - start_time

        outputs = {
            "state": np.asarray(inputs["state"], dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.float32),
        }
        outputs = self._output_transform(outputs)
        if hard and eff_delay > 0:
            outputs["actions"] = np.array(outputs["actions"], copy=True)
            outputs["actions"][:eff_delay] = previous_actions[:eff_delay]
        outputs["policy_timing"] = {
            "rtc_mode": mode,
            **({"rtc_effective_delay_steps": eff_delay} if hard else {}),
            "infer_ms": model_time * 1000.0,
            "rtc_inference_delay_steps": int(inference_delay),
            "rtc_prefix_steps": int(available),
            "engine": f"rba_torch_{self._engine.precision}",
        }
        return outputs

    @property
    def default_rtc_mode(self) -> str:
        return "training_time_hard_prefix" if getattr(self._training_time_rtc, "enabled", False) else "guided"

    @property
    def supports_rtc(self) -> bool:
        return True

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


def create_fast_pi05_policy(
    train_config: Any,
    checkpoint_dir: pathlib.Path,
    *,
    transforms_in: Sequence[_transforms.DataTransformFn],
    transforms_out: Sequence[_transforms.DataTransformFn],
    sample_kwargs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> FastPi05Policy:
    import openpi.models.model as _model

    prec = os.environ.get("BRAINCO_IL_FAST_PRECISION", "fp8").strip().lower()
    use_fp8 = prec != "bf16"
    use_cg = os.environ.get("BRAINCO_IL_FAST_CUDA_GRAPH", "1").strip().lower() not in ("0", "false", "no")
    gpu_resize = os.environ.get("BRAINCO_IL_FAST_GPU_RESIZE", "1").strip().lower() not in ("0", "false", "no")
    compile_mode = os.environ.get("BRAINCO_IL_FAST_COMPILE", "default").strip().lower()
    num_steps = int((sample_kwargs or {}).get("num_steps", 10))

    t0 = time.perf_counter()
    params = _model.restore_params(checkpoint_dir / "params", restore_type=np.ndarray, dtype=None)
    training_rtc = getattr(train_config.model, "training_time_rtc", None)
    engine = FastPi05Engine(
        params,
        device="cuda:0",
        action_horizon=int(train_config.model.action_horizon),
        action_dim=int(train_config.model.action_dim),
        max_token_len=int(train_config.model.max_token_len),
        num_steps=num_steps,
        fp8_siglip=use_fp8,
        fp8_llm=use_fp8,
        compile_mode=compile_mode,
        use_cuda_graph=use_cg,
        clean_time=getattr(training_rtc, "clean_time", 0.0),
    )
    del params
    logger.info(
        "Loaded RBA PyTorch Pi0.5 engine (%s, cg=%s, gpu_resize=%s) in %.2fs (VRAM=%.2f GB)",
        engine.precision, use_cg, gpu_resize, time.perf_counter() - t0,
        torch.cuda.memory_allocated() / 1e9,
    )
    return FastPi05Policy(
        engine,
        transforms=transforms_in,
        output_transforms=transforms_out,
        sample_kwargs=sample_kwargs,
        metadata=metadata,
        gpu_resize=gpu_resize,
        training_time_rtc=training_rtc,
    )
