#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Streaming clean-room Hugging Face safetensors to GGUF converter for Agnes-3.1-Flash.

Converts an Agnes-AI/Agnes-3.1-Flash checkpoint (model_type=agnes_moe) without
loading the full 127 GB model into RAM:
  1. Main text shard (<stem>-00001-of-00002.gguf or single GGUF):
     - 48 trunk layers (36 GDN + 12 QSA), embeddings, LM head, output HC mixer,
       layer 1 PLE projections/norms/conv, and optional in-file 1-layer MTP (blk.48).
     - Strict high-precision keep-list: RMSNorms and routers in F32; hyper-connections,
       PLE projections, and sensitive MTP dense weights in BF16; GDN/QSA/shared experts
       in BF16 or Q8_0; routed trunk experts in BF16, Q8_0, FROST3, FROST3.5, or FROST4.
  2. Standalone / split PLE n-gram table shard (<stem>-00002-of-00002.gguf):
     - Streams the 128 split n-gram shards one shard at a time into
       per_layer_token_embd.weight in BF16, Q8_0, or IQ4_NL for RAM/mmap offload.
  3. Vision mmproj GGUF (--mmproj-out):
     - Streams model.visual.* to clip / qwen3vl_merger GGUF for CPU and GPU Vision.
  4. Optional MTP runtime pack (--mtp-rt-dir):
     - Exports dense.bin, dense.txt, experts.bin, experts.txt directly for --mtp.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import mmap
import os
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np


# GGUF v3 scalar/array metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# Standard GGUF tensor storage type IDs
TENSOR_F32 = 0
TENSOR_F16 = 1
TENSOR_Q4_0 = 2
TENSOR_Q8_0 = 8
TENSOR_IQ4_NL = 20
TENSOR_BF16 = 30
TENSOR_FROST3 = 160
TENSOR_FROST4 = 161

IQ4_NL_GRID = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.int16,
)

# Default Tundra FROST v1 codebooks (matching engine/include/strata/quant/frost.hpp)
FROST3_FREE = np.array(
    [
        [-69, -35, -19, -5, 7, 21, 38, 74],
        [-8, -6, -3, 0, 1, 3, 5, 9],
        [-15, -9, -4, -1, 1, 4, 8, 13],
        [-18, -12, -6, -2, 1, 6, 11, 17],
        [-21, -13, -7, -2, 3, 7, 13, 20],
        [-24, -16, -9, -3, 2, 8, 16, 24],
        [-28, -17, -9, -1, 5, 10, 18, 28],
        [-31, -20, -11, -4, 2, 11, 20, 32],
        [-38, -22, -11, -3, 3, 12, 22, 34],
        [-37, -25, -13, -3, 6, 15, 26, 39],
        [-47, -26, -16, -7, 2, 13, 26, 41],
        [-43, -30, -16, -4, 8, 19, 31, 46],
        [-50, -34, -17, -4, 4, 15, 29, 53],
        [-53, -32, -20, -8, 7, 19, 36, 50],
        [-54, -35, -17, -6, 4, 21, 37, 62],
        [-64, -41, -22, -9, 5, 18, 34, 55],
        [-59, -43, -25, -4, 11, 26, 41, 61],
        [-66, -42, -28, -12, 3, 23, 47, 65],
        [-74, -50, -21, -3, 13, 29, 46, 68],
        [-72, -47, -27, -12, 3, 22, 43, 88],
        [-85, -43, -24, -5, 10, 24, 53, 77],
        [-84, -56, -31, -12, 12, 28, 46, 74],
        [-79, -56, -36, -12, 8, 34, 60, 84],
        [-88, -54, -25, -11, 5, 27, 58, 97],
        [-106, -60, -29, -7, 13, 31, 50, 85],
        [-111, -47, -26, -8, 7, 25, 52, 123],
        [-92, -68, -31, -2, 18, 39, 59, 110],
        [-97, -58, -39, -13, 16, 43, 69, 98],
        [-108, -75, -43, -19, 3, 30, 67, 105],
        [-127, -59, -34, -15, 11, 35, 66, 111],
        [-122, -67, -33, -9, 11, 45, 77, 127],
        [-114, -80, -43, -11, 18, 42, 83, 117],
        [-74, -38, -21, -7, 5, 19, 35, 69],
        [-11, -6, -2, -1, 0, 3, 6, 10],
        [-13, -8, -4, -1, 1, 4, 9, 14],
        [-17, -11, -6, -1, 2, 6, 12, 18],
        [-20, -13, -7, -3, 2, 7, 13, 21],
        [-24, -16, -8, -2, 3, 9, 16, 24],
        [-28, -18, -10, -5, 1, 9, 17, 28],
        [-32, -20, -11, -2, 4, 11, 20, 31],
        [-34, -22, -12, -3, 3, 11, 22, 37],
        [-39, -26, -15, -6, 3, 13, 25, 37],
        [-41, -26, -13, -2, 7, 16, 26, 46],
        [-46, -31, -19, -8, 4, 16, 30, 43],
        [-53, -29, -15, -4, 4, 17, 34, 50],
        [-50, -36, -19, -7, 8, 20, 32, 53],
        [-63, -37, -21, -4, 6, 17, 35, 54],
        [-55, -34, -18, -5, 9, 22, 41, 64],
        [-61, -41, -26, -11, 4, 25, 43, 59],
        [-65, -47, -23, -3, 12, 28, 42, 66],
        [-68, -46, -28, -13, 3, 21, 50, 74],
        [-89, -44, -22, -3, 12, 27, 47, 72],
        [-77, -53, -24, -10, 5, 24, 42, 85],
        [-74, -46, -28, -12, 12, 31, 56, 84],
        [-84, -60, -34, -8, 12, 36, 56, 78],
        [-97, -58, -27, -5, 11, 25, 54, 89],
        [-83, -50, -31, -13, 7, 29, 60, 108],
        [-125, -52, -25, -7, 8, 26, 47, 111],
        [-101, -59, -39, -18, 2, 31, 70, 93],
        [-98, -69, -43, -16, 13, 39, 58, 96],
        [-110, -67, -32, -3, 19, 43, 75, 107],
        [-111, -60, -35, -12, 15, 34, 61, 127],
        [-127, -77, -45, -13, 8, 35, 65, 127],
        [-117, -84, -42, -18, 16, 43, 82, 114],
    ],
    dtype=np.int8,
)

FROST3_ZERO = np.array(
    [
        [-69, -35, -17, 0, 9, 21, 38, 75],
        [-8, -5, -2, 0, 1, 3, 6, 9],
        [-15, -9, -4, 0, 2, 4, 8, 13],
        [-18, -12, -6, -2, 0, 6, 11, 17],
        [-21, -13, -7, 0, 3, 7, 13, 20],
        [-24, -16, -9, -4, 0, 8, 16, 24],
        [-28, -17, -9, 0, 5, 10, 18, 28],
        [-31, -20, -12, -5, 0, 11, 20, 32],
        [-37, -22, -10, 0, 5, 12, 22, 34],
        [-37, -25, -13, 0, 6, 15, 26, 39],
        [-46, -26, -16, -7, 0, 13, 26, 41],
        [-43, -30, -16, 0, 8, 19, 31, 46],
        [-51, -34, -16, 0, 7, 16, 29, 55],
        [-53, -32, -20, -9, 0, 18, 36, 50],
        [-54, -35, -19, -8, 0, 21, 37, 65],
        [-64, -41, -23, -10, 0, 15, 34, 55],
        [-59, -43, -25, 0, 11, 26, 41, 61],
        [-66, -42, -28, -12, 0, 23, 47, 65],
        [-75, -50, -18, 0, 13, 28, 46, 68],
        [-72, -47, -27, -12, 0, 23, 44, 87],
        [-89, -43, -21, 0, 13, 30, 53, 77],
        [-84, -56, -31, 0, 12, 28, 45, 76],
        [-79, -56, -36, -14, 0, 34, 59, 84],
        [-88, -54, -29, -12, 0, 22, 58, 97],
        [-110, -60, -24, 0, 13, 31, 50, 87],
        [-110, -48, -28, -12, 0, 20, 45, 116],
        [-94, -70, -25, 0, 18, 39, 59, 110],
        [-97, -58, -37, 0, 16, 43, 69, 98],
        [-107, -75, -43, -19, 0, 28, 64, 103],
        [-127, -60, -34, -16, 0, 32, 66, 112],
        [-127, -57, -25, 0, 18, 45, 77, 127],
        [-114, -80, -42, 0, 19, 42, 81, 117],
        [-75, -38, -21, -9, 0, 17, 35, 69],
        [-10, -5, -2, -1, 0, 3, 6, 9],
        [-13, -8, -4, 0, 2, 5, 9, 15],
        [-17, -11, -6, 0, 3, 7, 12, 18],
        [-20, -13, -7, -3, 0, 7, 13, 22],
        [-24, -16, -8, 0, 4, 9, 16, 24],
        [-28, -18, -11, -5, 0, 9, 17, 28],
        [-32, -20, -10, 0, 5, 11, 20, 31],
        [-34, -22, -12, 0, 5, 12, 22, 39],
        [-39, -26, -15, -6, 0, 13, 25, 37],
        [-41, -26, -13, 0, 7, 16, 26, 47],
        [-46, -31, -19, -8, 0, 16, 30, 43],
        [-54, -28, -12, 0, 7, 17, 34, 50],
        [-50, -36, -18, 0, 9, 20, 32, 53],
        [-64, -37, -20, 0, 8, 19, 35, 54],
        [-55, -34, -16, 0, 10, 22, 41, 64],
        [-61, -41, -26, -11, 0, 25, 43, 59],
        [-65, -47, -22, 0, 12, 28, 42, 66],
        [-68, -46, -28, -13, 0, 19, 50, 75],
        [-88, -43, -23, 0, 12, 27, 47, 71],
        [-77, -53, -29, -12, 0, 23, 42, 85],
        [-75, -45, -24, 0, 13, 31, 56, 90],
        [-84, -60, -34, 0, 15, 36, 56, 79],
        [-97, -58, -19, 0, 12, 27, 52, 85],
        [-86, -51, -31, -13, 0, 26, 60, 110],
        [-116, -45, -21, 0, 12, 28, 47, 109],
        [-111, -59, -38, -18, 0, 28, 70, 93],
        [-98, -69, -43, -16, 0, 38, 58, 95],
        [-101, -66, -27, 0, 19, 43, 75, 107],
        [-112, -64, -32, 0, 16, 35, 62, 127],
        [-127, -77, -45, -17, 0, 25, 57, 127],
        [-117, -81, -41, -19, 0, 42, 81, 116],
    ],
    dtype=np.int8,
)

FROST4_MAG = np.array(
    [
        [1, 4, 7, 11, 15, 20, 26, 33],
        [3, 11, 19, 29, 39, 50, 68, 82],
        [2, 5, 9, 13, 18, 24, 31, 38],
        [4, 12, 21, 31, 41, 55, 74, 88],
        [2, 6, 11, 16, 22, 29, 37, 45],
        [4, 12, 21, 32, 44, 62, 79, 95],
        [2, 7, 12, 18, 25, 33, 42, 51],
        [4, 13, 23, 34, 47, 58, 83, 104],
        [2, 8, 13, 20, 27, 37, 48, 57],
        [4, 15, 25, 35, 48, 70, 87, 112],
        [3, 8, 15, 22, 30, 40, 53, 63],
        [6, 15, 26, 38, 51, 70, 93, 114],
        [3, 9, 16, 24, 33, 44, 57, 69],
        [4, 14, 25, 38, 52, 68, 101, 127],
        [3, 10, 18, 26, 35, 48, 63, 76],
        [7, 18, 29, 42, 59, 76, 113, 127],
        [1, 5, 8, 11, 15, 21, 25, 34],
        [2, 9, 19, 31, 40, 51, 69, 83],
        [1, 4, 10, 14, 18, 23, 29, 40],
        [5, 13, 21, 33, 41, 55, 74, 87],
        [1, 6, 11, 16, 24, 30, 36, 46],
        [3, 13, 22, 31, 42, 64, 79, 97],
        [3, 8, 13, 17, 24, 33, 42, 49],
        [4, 11, 24, 35, 49, 59, 80, 113],
        [2, 7, 14, 19, 26, 37, 48, 56],
        [4, 13, 26, 35, 47, 67, 87, 113],
        [4, 8, 14, 24, 31, 41, 51, 62],
        [7, 17, 27, 40, 53, 67, 95, 113],
        [2, 10, 17, 23, 35, 42, 57, 67],
        [5, 15, 26, 39, 52, 70, 101, 127],
        [3, 10, 18, 26, 33, 46, 62, 74],
        [7, 19, 30, 42, 61, 76, 104, 126],
    ],
    dtype=np.int8,
)


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def tensor_storage_bytes(shape_gguf: tuple[int, ...], ttype: int) -> int:
    """Exact payload byte size for a tensor whose GGUF dimensions are shape_gguf (ne0 fastest)."""
    ne0 = int(shape_gguf[0])
    rows = 1
    for d in shape_gguf[1:]:
        rows *= int(d)
    if ttype == TENSOR_F32:
        return rows * ne0 * 4
    if ttype in (TENSOR_F16, TENSOR_BF16):
        return rows * ne0 * 2
    if ttype == TENSOR_Q4_0:
        if ne0 % 32 != 0:
            raise ValueError(f"Q4_0 requires ne0 % 32 == 0, got {ne0}")
        return rows * (ne0 // 32) * 18
    if ttype == TENSOR_Q8_0:
        if ne0 % 32 != 0:
            raise ValueError(f"Q8_0 requires ne0 % 32 == 0, got {ne0}")
        return rows * (ne0 // 32) * 34
    if ttype == TENSOR_IQ4_NL:
        if ne0 % 32 != 0:
            raise ValueError(f"IQ4_NL requires ne0 % 32 == 0, got {ne0}")
        return rows * (ne0 // 32) * 18
    if ttype == TENSOR_FROST3:
        if ne0 % 128 != 0 or rows % 16 != 0:
            raise ValueError(f"FROST3 requires ne0 % 128 == 0 and rows % 16 == 0, got {shape_gguf}")
        return rows * (ne0 // 128) * 60
    if ttype == TENSOR_FROST4:
        if ne0 % 128 != 0 or rows % 16 != 0:
            raise ValueError(f"FROST4 requires ne0 % 128 == 0 and rows % 16 == 0, got {shape_gguf}")
        return rows * (ne0 // 128) * 74
    raise ValueError(f"Unsupported tensor type id: {ttype}")


def encode_bf16(arr: np.ndarray) -> bytes:
    """Round float32 array to IEEE bfloat16 (round-to-nearest-even)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    rounded = (u + ((u >> 16) & np.uint32(1)) + np.uint32(0x7FFF)) >> np.uint32(16)
    return np.ascontiguousarray(rounded.astype("<u2")).tobytes()


def decode_bf16(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape)


def encode_q8_0(arr: np.ndarray) -> bytes:
    """Quantize float32 array along last axis into 34-byte Q8_0 blocks (fp16 d + 32 int8)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.shape[-1] % 32 != 0:
        raise ValueError(f"Q8_0 requires last dim divisible by 32, got {a.shape}")
    blocks = a.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    d_f32 = amax / 127.0
    d_f16 = d_f32.astype("<f2")
    inv = np.where(d_f16.astype(np.float32) != 0.0, 1.0 / np.where(d_f16.astype(np.float32) != 0.0, d_f16.astype(np.float32), 1.0), 0.0)
    q = np.clip(np.rint(blocks * inv), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def encode_q4_0(arr: np.ndarray) -> bytes:
    """Quantize float32 array along last axis into 18-byte Q4_0 blocks (fp16 d + 16 split-half bytes)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.shape[-1] % 32 != 0:
        raise ValueError(f"Q4_0 requires last dim divisible by 32, got {a.shape}")
    blocks = a.reshape(-1, 32)
    # Match signed-max Q4_0 convention: scale = max_signed_extreme / -8.0
    idx = np.argmax(np.abs(blocks), axis=1)
    max_v = blocks[np.arange(blocks.shape[0]), idx]
    d_f16 = (max_v / -8.0).astype("<f2")
    d_f32 = d_f16.astype(np.float32)[:, None]
    inv = np.where(d_f32 != 0.0, 1.0 / np.where(d_f32 != 0.0, d_f32, 1.0), 0.0)
    q = np.clip(np.floor(blocks * inv + 8.5), 0, 15).astype(np.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def encode_iq4_nl(arr: np.ndarray) -> bytes:
    """Quantize float32 array along last axis into 18-byte IQ4_NL blocks (split-half nibbles)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.shape[-1] % 32 != 0:
        raise ValueError(f"IQ4_NL requires last dim divisible by 32, got {a.shape}")
    blocks = a.reshape(-1, 32)
    grid = IQ4_NL_GRID.astype(np.float32)
    # Choose initial scale from max magnitude / 127, refine with 1 least-squares step
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    d = np.where(amax > 0.0, amax / 127.0, 0.0)
    inv = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0)
    scaled = blocks * inv
    # Nearest grid entry per element
    codes = np.argmin(np.abs(scaled[:, :, None] - grid[None, None, :]), axis=2)
    qvals = grid[codes]
    denom = np.sum(qvals * qvals, axis=1, keepdims=True)
    numer = np.sum(blocks * qvals, axis=1, keepdims=True)
    d_opt = np.where(denom > 0.0, numer / np.where(denom > 0.0, denom, 1.0), 0.0)
    d_f16 = d_opt.astype("<f2")
    d_eff = d_f16.astype(np.float32)
    inv2 = np.where(d_eff != 0.0, 1.0 / np.where(d_eff != 0.0, d_eff, 1.0), 0.0)
    codes = np.argmin(np.abs((blocks * inv2)[:, :, None] - grid[None, None, :]), axis=2).astype(np.uint8)
    packed = (codes[:, :16] & 0x0F) | ((codes[:, 16:] & 0x0F) << 4)
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def frost_pack_tiles(
    codes: np.ndarray,
    selectors: np.ndarray,
    scales_f16: np.ndarray,
    banks: np.ndarray,
    bits: int,
) -> bytes:
    """Pack per-tile FROST codes, selectors, scales, and bank bits into Tundra Tile<3>/Tile<4> bytes.

    Shapes:
      codes:      (n_tiles, 16, 128) uint8 in 0..7 (bits==3) or 0..15 (bits==4, bit 3 = sign)
      selectors:  (n_tiles, 16, 16)  uint8 in 0..31 (bits==3) or 0..15 (bits==4)
      scales_f16: (n_tiles, 16)      uint16 positive fp16 bit patterns (bit 15 clear)
      banks:      (n_tiles, 16)      uint8 in {0, 1}
    """
    if bits not in (3, 4):
        raise ValueError(f"bits must be 3 or 4, got {bits}")
    n_tiles = codes.shape[0]
    tile_bytes = 16 * (60 if bits == 3 else 74)
    out = np.zeros((n_tiles, tile_bytes), dtype=np.uint8)

    # Reshape codes into (n_tiles, row_hi=2, r=8, half=2, k32=2, grp=4, elem=8)
    c7 = codes.reshape(n_tiles, 2, 8, 2, 2, 4, 8).astype(np.uint32)
    # Reshape selectors into (n_tiles, row_hi=2, r=8, half=2, k32=2, grp=4)
    s6 = selectors.reshape(n_tiles, 2, 8, 2, 2, 4).astype(np.uint32)

    # Reorder axes to (n_tiles, half=2, j_k32=2, j_rowhi=2, r=8, grp=4, elem=8)
    # lane = 4 * r + grp in 0..31, j = 2 * k32 + row_hi in 0..3
    c_hjle = np.transpose(c7, (0, 3, 4, 1, 2, 5, 6)).reshape(n_tiles, 2, 4, 32, 8)
    s_hjl = np.transpose(s6, (0, 3, 4, 1, 2, 5)).reshape(n_tiles, 2, 4, 32)

    # Pack 8 nibbles into one uint32 word per (tile, half, j, lane)
    shifts = (np.arange(8, dtype=np.uint32) * 4).reshape(1, 1, 1, 1, 8)
    words = np.bitwise_or.reduce((c_hjle & np.uint32(15)) << shifts, axis=-1)  # (n_tiles, 2, 4, 32)

    # Pack low 4 bits of selector j=0..3 into one uint16 per (tile, half, lane)
    sel_lo = (
        (s_hjl[:, :, 0, :] & 15)
        | ((s_hjl[:, :, 1, :] & 15) << 4)
        | ((s_hjl[:, :, 2, :] & 15) << 8)
        | ((s_hjl[:, :, 3, :] & 15) << 12)
    ).astype("<u2")  # (n_tiles, 2, 32)

    if bits == 3:
        # For 3-bit tiles, j=3's 3-bit codes live in bit 3 of each nibble of j=0, 1, 2.
        w3 = words[:, :, 3, :]
        w0 = (words[:, :, 0, :] & np.uint32(0x77777777)) | ((w3 & np.uint32(0x11111111)) << np.uint32(3))
        w1 = (words[:, :, 1, :] & np.uint32(0x77777777)) | ((w3 & np.uint32(0x22222222)) << np.uint32(2))
        w2 = (words[:, :, 2, :] & np.uint32(0x77777777)) | ((w3 & np.uint32(0x44444444)) << np.uint32(1))

        for half in range(2):
            base = half * 448
            xy = np.ascontiguousarray(np.stack([w0[:, half, :], w1[:, half, :]], axis=-1), dtype="<u4")
            out[:, base : base + 256] = xy.view(np.uint8).reshape(n_tiles, 256)
            out[:, base + 256 : base + 384] = np.ascontiguousarray(w2[:, half, :], dtype="<u4").view(np.uint8).reshape(n_tiles, 128)
            out[:, base + 384 : base + 448] = np.ascontiguousarray(sel_lo[:, half, :], dtype="<u2").view(np.uint8).reshape(n_tiles, 64)

        # Bit 4 of each selector lives at tile[896 + lane], bit (4*half + j)
        hi_bits = np.zeros((n_tiles, 32), dtype=np.uint8)
        for half in range(2):
            for j in range(4):
                hi_bits |= (((s_hjl[:, half, j, :] >> 4) & 1).astype(np.uint8)) << (4 * half + j)
        out[:, 896:928] = hi_bits
    else:
        for half in range(2):
            base = half * 576
            # part + 16*lane + 4*j -> (n_tiles, 32, 4) uint32
            q4 = np.ascontiguousarray(np.transpose(words[:, half, :, :], (0, 2, 1)), dtype="<u4")
            out[:, base : base + 512] = q4.view(np.uint8).reshape(n_tiles, 512)
            out[:, base + 512 : base + 576] = np.ascontiguousarray(sel_lo[:, half, :], dtype="<u2").view(np.uint8).reshape(n_tiles, 64)

    # Final 32 bytes: pairs of uint16 scales for rows r and r+8 at offset 4*r + 2*row_hi
    s_u16 = (scales_f16.astype(np.uint16) & np.uint16(0x7FFF)) | (
        (banks.astype(np.uint16) & np.uint16(1)) << np.uint16(15)
    )
    # s_u16 has shape (n_tiles, 16) = (n_tiles, row_hi=2, r=8) -> transpose to (n_tiles, r=8, row_hi=2)
    s_pairs = np.ascontiguousarray(np.transpose(s_u16.reshape(n_tiles, 2, 8), (0, 2, 1)), dtype="<u2")
    out[:, tile_bytes - 32 : tile_bytes] = s_pairs.view(np.uint8).reshape(n_tiles, 32)
    return out.tobytes()


def frost_quantize_matrix_cpu(
    w: np.ndarray,
    bits: int,
    codebook: np.ndarray | None = None,
) -> bytes:
    """Clean-room CPU RTN FROST3/FROST4 quantizer for a 2D matrix [N_out, K_in].

    Exact bit-compatible tile layout with tundra::frost::decode (frost.hpp).
    For production 48-layer quantization on CUDA, prefer CUDA fit via tundra_frost_fit.cu.
    """
    arr = np.ascontiguousarray(w, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {arr.shape}")
    n_out, k_in = arr.shape
    if n_out % 16 != 0 or k_in % 128 != 0:
        raise ValueError(f"FROST requires N % 16 == 0 and K % 128 == 0, got {arr.shape}")
    if codebook is None:
        codebook = FROST3_FREE if bits == 3 else FROST4_MAG
    book_f = codebook.astype(np.float32)
    n_banks = 2
    tables_per_bank = 32 if bits == 3 else 16

    # Tile order: (r // 16) * (K // 128) + (c // 128)
    tiles = arr.reshape(n_out // 16, 16, k_in // 128, 128)
    tiles = np.transpose(tiles, (0, 2, 1, 3)).reshape(-1, 16, 128)
    n_tiles = tiles.shape[0]
    # Flatten across (tile, row) = M rows of 128 elements (16 groups of 8)
    rows = tiles.reshape(-1, 16, 8)  # (M, 16, 8)
    m_rows = rows.shape[0]

    best_err = np.full(m_rows, np.inf, dtype=np.float64)
    best_bank = np.zeros(m_rows, dtype=np.uint8)
    best_scale = np.zeros(m_rows, dtype=np.uint16)
    best_sel = np.zeros((m_rows, 16), dtype=np.uint8)
    best_code = np.zeros((m_rows, 16, 8), dtype=np.uint8)

    row_amax = np.max(np.abs(rows), axis=(1, 2))  # (M,)
    scale_mults = (0.90, 1.00, 1.12) if bits == 3 else (0.88, 0.96, 1.04, 1.12)

    for bank in range(n_banks):
        tab = book_f[bank * tables_per_bank : (bank + 1) * tables_per_bank]  # (T, 8)
        tab_max = float(np.max(np.abs(tab)))
        base_s = np.where(row_amax > 0.0, row_amax / max(tab_max, 1.0), 0.0)
        for mult in scale_mults:
            s_f16 = np.clip(base_s * mult, 0.0, 65504.0).astype("<f2")
            s_u16 = s_f16.view(np.uint16) & np.uint16(0x7FFF)
            s_eff = s_u16.view("<f2").astype(np.float32)  # (M,)
            inv = np.where(s_eff > 0.0, 1.0 / np.where(s_eff > 0.0, s_eff, 1.0), 0.0)
            normed = rows * inv[:, None, None]  # (M, 16, 8)

            # Evaluate every table in this bank over all (M, 16) 8-element groups.
            # Process in chunks of M to bound temporary memory.
            chunk = 128
            row_err = np.empty(m_rows, dtype=np.float64)
            row_sel = np.empty((m_rows, 16), dtype=np.uint8)
            row_code = np.empty((m_rows, 16, 8), dtype=np.uint8)
            for i0 in range(0, m_rows, chunk):
                i1 = min(i0 + chunk, m_rows)
                x = normed[i0:i1]  # (B, 16, 8)
                if bits == 3:
                    # diff: (B, 16, T, 8_elem, 8_level)
                    diff = x[:, :, None, :, None] - tab[None, None, :, None, :]
                    sq = diff * diff
                    idx = np.argmin(sq, axis=-1)  # (B, 16, T, 8)
                    grp_err = np.sum(np.take_along_axis(sq, idx[..., None], axis=-1)[..., 0], axis=-1)  # (B, 16, T)
                    sel = np.argmin(grp_err, axis=-1)  # (B, 16)
                    sel_codes = np.take_along_axis(idx, sel[:, :, None, None], axis=2)[:, :, 0, :]
                    sel_vals = tab[sel]  # (B, 16, 8_level)
                    recon = np.take_along_axis(sel_vals, sel_codes, axis=-1) * s_eff[i0:i1, None, None]
                else:
                    ax = np.abs(x)
                    signs = (x < 0.0).astype(np.uint8)  # (B, 16, 8)
                    diff = ax[:, :, None, :, None] - tab[None, None, :, None, :]
                    sq = diff * diff
                    idx = np.argmin(sq, axis=-1)  # (B, 16, T, 8)
                    grp_err = np.sum(np.take_along_axis(sq, idx[..., None], axis=-1)[..., 0], axis=-1)
                    sel = np.argmin(grp_err, axis=-1)
                    mag_codes = np.take_along_axis(idx, sel[:, :, None, None], axis=2)[:, :, 0, :]
                    sel_codes = (mag_codes.astype(np.uint8) & 7) | (signs << 3)
                    sel_vals = tab[sel]
                    mag_vals = np.take_along_axis(sel_vals, mag_codes, axis=-1)
                    recon = np.where(signs != 0, -mag_vals, mag_vals) * s_eff[i0:i1, None, None]
                err = np.sum((rows[i0:i1] - recon).astype(np.float64) ** 2, axis=(1, 2))
                row_err[i0:i1] = err
                row_sel[i0:i1] = sel.astype(np.uint8)
                row_code[i0:i1] = sel_codes.astype(np.uint8)

            better = row_err < best_err
            best_err = np.where(better, row_err, best_err)
            best_bank = np.where(better, bank, best_bank)
            best_scale = np.where(better, s_u16, best_scale)
            best_sel = np.where(better[:, None], row_sel, best_sel)
            best_code = np.where(better[:, None, None], row_code, best_code)

    return frost_pack_tiles(
        best_code.reshape(n_tiles, 16, 128),
        best_sel.reshape(n_tiles, 16, 16),
        best_scale.reshape(n_tiles, 16),
        best_bank.reshape(n_tiles, 16),
        bits,
    )


def frost_dequantize_matrix_cpu(
    raw: bytes,
    n_out: int,
    k_in: int,
    bits: int,
    codebook: np.ndarray | None = None,
) -> np.ndarray:
    """Reference CPU decoder mirroring tundra::frost::decode (frost.hpp) for verification."""
    if codebook is None:
        codebook = FROST3_FREE if bits == 3 else FROST4_MAG
    book_f = codebook.astype(np.float32)
    b_per_row = 60 if bits == 3 else 74
    tile_bytes = 16 * b_per_row
    n_tiles = (n_out // 16) * (k_in // 128)
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_tiles, tile_bytes)
    out = np.empty((n_out, k_in), dtype=np.float32)
    k_tiles = k_in // 128
    three = bits == 3
    for tr in range(n_out // 16):
        for tc in range(k_tiles):
            tile = buf[tr * k_tiles + tc]
            for row in range(16):
                r = row % 8
                row_hi = row // 8
                s_off = tile_bytes - 32 + 4 * r + 2 * row_hi
                s_u16 = int(tile[s_off]) | (int(tile[s_off + 1]) << 8)
                scale = float(np.uint16(s_u16 & 0x7FFF).view("<f2"))
                bank = s_u16 >> 15
                for col in range(128):
                    lane = 4 * r + (col % 32) // 8
                    half = col // 64
                    j = ((col % 64) // 32) * 2 + row_hi
                    part_off = half * (448 if three else 576)
                    sel_off = part_off + (384 if three else 512) + lane * 2
                    sel_word = int(tile[sel_off]) | (int(tile[sel_off + 1]) << 8)
                    t = (sel_word >> (4 * j)) & 15
                    if three:
                        t |= ((int(tile[896 + lane]) >> (4 * half + j)) & 1) << 4
                        x = int.from_bytes(tile[part_off + 8 * lane : part_off + 8 * lane + 4], "little")
                        y = int.from_bytes(tile[part_off + 8 * lane + 4 : part_off + 8 * lane + 8], "little")
                        z = int.from_bytes(tile[part_off + 256 + 4 * lane : part_off + 256 + 4 * lane + 4], "little")
                        if j == 0:
                            q = x
                        elif j == 1:
                            q = y
                        elif j == 2:
                            q = z
                        else:
                            q = ((x >> 3) & 0x11111111) | ((y >> 2) & 0x22222222) | ((z >> 1) & 0x44444444)
                    else:
                        q = int.from_bytes(tile[part_off + 16 * lane + 4 * j : part_off + 16 * lane + 4 * j + 4], "little")
                    code = (q >> (4 * (col % 8))) & 15
                    tab_idx = t + bank * (32 if three else 16)
                    val = float(book_f[tab_idx, code & 7])
                    if not three and (code & 8):
                        val = -val
                    out[tr * 16 + row, tc * 128 + col] = val * scale
    return out


# ---------------------------------------------------------------------------
# Clean-room PLE hash constant generator (exact match to AgnesMoeTextNGramEmbedding)
# ---------------------------------------------------------------------------
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(val: int) -> int:
    val = (val + _SPLITMIX_GAMMA) & _MASK64
    val = ((val ^ (val >> 30)) * _SPLITMIX_M1) & _MASK64
    val = ((val ^ (val >> 27)) * _SPLITMIX_M2) & _MASK64
    return (val ^ (val >> 31)) & _MASK64


def _is_prime(val: int) -> bool:
    if val < 2:
        return False
    if val % 2 == 0:
        return val == 2
    for d in range(3, math.isqrt(val) + 1, 2):
        if val % d == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


def compute_ple_constants(tc: dict[str, Any], ple_layer_index: int = 0) -> dict[str, Any]:
    """Compute exact PLE multipliers, head vocab sizes, head offsets, and padded row count."""
    ngram_size = int(tc.get("ngram_size", 3))
    heads_per_ngram = int(tc.get("heads_per_ngram", 8))
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    vocab_size = int(tc["vocab_size"])
    base = int(tc.get("ngram_vocab_size_base", 10_000_000))
    seed = int(tc.get("seed", 1234))
    divisor = int(tc.get("make_ngram_vocab_size_divisible_by", 512))

    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(vocab_size, 1)) // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = [
        2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
        for i in range(ngram_size)
    ]

    head_vocab_sizes: list[int] = []
    head_offsets: list[int] = []
    total = 0
    for h in range(ngram_heads):
        global_h = ple_layer_index * ngram_heads + h
        sz = _find_nth_prime_after(base - 1, global_h + 1)
        head_vocab_sizes.append(sz)
        head_offsets.append(total)
        total += sz
    padded = math.ceil(total / divisor) * divisor
    return {
        "layer_multipliers": multipliers,
        "head_vocab_sizes": head_vocab_sizes,
        "head_offsets": head_offsets,
        "total_vocab_size": total,
        "padded_vocab_size": padded,
    }


def gdn_vhead_perm(num_k_heads: int, num_v_heads: int) -> np.ndarray:
    """HF grouped V-head order -> GGUF tiled V-head order (k_head = v_head % num_k_heads)."""
    if num_v_heads % num_k_heads != 0:
        raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})")
    ratio = num_v_heads // num_k_heads
    return np.array([ratio * (p % num_k_heads) + (p // num_k_heads) for p in range(num_v_heads)], dtype=np.int64)


# ---------------------------------------------------------------------------
# Pure-Python streaming safetensors reader (zero external C deps, low RAM)
# ---------------------------------------------------------------------------
class SafetensorsStore:
    """Read tensors on demand from either a single model.safetensors or an indexed HF directory."""

    def __init__(self, hf_dir: Path, max_open: int = 2):
        self.hf_dir = hf_dir
        self.max_open = max(1, max_open)
        index_path = hf_dir / "model.safetensors.index.json"
        single_path = hf_dir / "model.safetensors"
        if index_path.is_file():
            self.weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        elif single_path.is_file():
            hdr, _ = self._read_header(single_path)
            self.weight_map = {k: single_path.name for k in hdr if k != "__metadata__"}
        else:
            raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json in {hf_dir}")
        self._headers: dict[str, tuple[dict[str, Any], int]] = {}
        self._open_order: list[str] = []
        self._files: dict[str, tuple[Any, mmap.mmap]] = {}

    @staticmethod
    def _read_header(path: Path) -> tuple[dict[str, Any], int]:
        with path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return hdr, 8 + hdr_len

    def _get_file(self, rel: str) -> tuple[dict[str, Any], int, mmap.mmap]:
        if rel not in self._headers:
            self._headers[rel] = self._read_header(self.hf_dir / rel)
        hdr, base = self._headers[rel]
        if rel not in self._files:
            while len(self._open_order) >= self.max_open:
                old = self._open_order.pop(0)
                fh, mm = self._files.pop(old)
                mm.close()
                fh.close()
            fh = (self.hf_dir / rel).open("rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._files[rel] = (fh, mm)
            self._open_order.append(rel)
        return hdr, base, self._files[rel][1]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def meta(self, name: str) -> tuple[str, tuple[int, ...]]:
        rel = self.weight_map[name]
        if rel not in self._headers:
            self._headers[rel] = self._read_header(self.hf_dir / rel)
        info = self._headers[rel][0][name]
        return str(info["dtype"]), tuple(int(x) for x in info["shape"])

    def raw_bytes(self, name: str) -> tuple[str, tuple[int, ...], bytes]:
        rel = self.weight_map[name]
        hdr, base, mm = self._get_file(rel)
        info = hdr[name]
        o0, o1 = info["data_offsets"]
        return str(info["dtype"]), tuple(int(x) for x in info["shape"]), bytes(mm[base + o0 : base + o1])

    def get_f32(self, name: str) -> np.ndarray:
        dtype, shape, raw = self.raw_bytes(name)
        if dtype == "BF16":
            return decode_bf16(raw, shape)
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
        if dtype == "I64":
            return np.frombuffer(raw, dtype="<i8").astype(np.float32).reshape(shape)
        raise ValueError(f"{name}: unsupported safetensors dtype {dtype}")

    def get_i64(self, name: str) -> list[int]:
        dtype, shape, raw = self.raw_bytes(name)
        if dtype == "I64":
            return [int(x) for x in np.frombuffer(raw, dtype="<i8").reshape(-1)]
        if dtype == "I32":
            return [int(x) for x in np.frombuffer(raw, dtype="<i4").reshape(-1)]
        raise ValueError(f"{name}: expected integer tensor, got {dtype}")

    def close(self) -> None:
        for fh, mm in self._files.values():
            mm.close()
            fh.close()
        self._files.clear()
        self._open_order.clear()

    def __enter__(self) -> "SafetensorsStore":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Clean-room streaming GGUF v3 binary writer
# ---------------------------------------------------------------------------
def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_scalar(vtype: int, value: Any) -> bytes:
    if vtype == GGUF_TYPE_UINT8:
        return struct.pack("<B", int(value))
    if vtype == GGUF_TYPE_INT8:
        return struct.pack("<b", int(value))
    if vtype == GGUF_TYPE_UINT16:
        return struct.pack("<H", int(value))
    if vtype == GGUF_TYPE_INT16:
        return struct.pack("<h", int(value))
    if vtype == GGUF_TYPE_UINT32:
        return struct.pack("<I", int(value))
    if vtype == GGUF_TYPE_INT32:
        return struct.pack("<i", int(value))
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.pack("<f", float(value))
    if vtype == GGUF_TYPE_BOOL:
        return struct.pack("<?", bool(value))
    if vtype == GGUF_TYPE_STRING:
        return _gguf_str(str(value))
    if vtype == GGUF_TYPE_UINT64:
        return struct.pack("<Q", int(value))
    if vtype == GGUF_TYPE_INT64:
        return struct.pack("<q", int(value))
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.pack("<d", float(value))
    raise ValueError(f"Unsupported GGUF scalar type {vtype}")


def _gguf_kv_bytes(key: str, vtype: int, value: Any, subtype: int | None = None) -> bytes:
    parts = [_gguf_str(key), struct.pack("<I", vtype)]
    if vtype == GGUF_TYPE_ARRAY:
        if subtype is None:
            raise ValueError(f"{key}: array metadata requires subtype")
        items = list(value)
        parts.append(struct.pack("<IQ", subtype, len(items)))
        if subtype == GGUF_TYPE_STRING:
            parts.extend(_gguf_str(str(x)) for x in items)
        elif subtype == GGUF_TYPE_INT8:
            parts.append(bytes(int(x) & 0xFF for x in items))
        elif subtype == GGUF_TYPE_INT32:
            parts.append(np.asarray(items, dtype="<i4").tobytes())
        elif subtype == GGUF_TYPE_UINT32:
            parts.append(np.asarray(items, dtype="<u4").tobytes())
        elif subtype == GGUF_TYPE_UINT64:
            parts.append(np.asarray(items, dtype="<u8").tobytes())
        elif subtype == GGUF_TYPE_FLOAT32:
            parts.append(np.asarray(items, dtype="<f4").tobytes())
        elif subtype == GGUF_TYPE_BOOL:
            parts.append(np.asarray(items, dtype=np.bool_).tobytes())
        else:
            parts.extend(_gguf_scalar(subtype, x) for x in items)
    else:
        parts.append(_gguf_scalar(vtype, value))
    return b"".join(parts)


@dataclass
class TensorPlan:
    name: str
    shape_gguf: tuple[int, ...]  # fastest-first (GGUF ne0, ne1, ...)
    ttype: int
    writer: Callable[[Any], None]  # receives open binary file handle, writes exact nbytes
    nbytes: int = 0
    offset: int = 0


def write_streaming_gguf(
    out_path: Path,
    metadata: list[tuple[str, int, Any, int | None]],
    tensors: list[TensorPlan],
    alignment: int = 32,
) -> int:
    """Write a complete GGUF v3 file sequentially using streaming tensor callbacks."""
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a power of 2, got {alignment}")
    offset = 0
    for tp in tensors:
        tp.nbytes = tensor_storage_bytes(tp.shape_gguf, tp.ttype)
        tp.offset = offset
        offset = align_up(offset + tp.nbytes, alignment)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".part")
    try:
        with tmp_path.open("wb") as f:
            f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
            for k, vt, val, sub in metadata:
                f.write(_gguf_kv_bytes(k, vt, val, sub))
            for tp in tensors:
                f.write(_gguf_str(tp.name))
                f.write(struct.pack("<I", len(tp.shape_gguf)))
                for dim in tp.shape_gguf:
                    f.write(struct.pack("<Q", int(dim)))
                f.write(struct.pack("<IQ", tp.ttype, tp.offset))
            pad = align_up(f.tell(), alignment) - f.tell()
            if pad:
                f.write(b"\x00" * pad)
            data_base = f.tell()
            for tp in tensors:
                target = data_base + tp.offset
                cur = f.tell()
                if cur != target:
                    if cur > target:
                        raise IOError(f"Tensor {tp.name} overran offset {target} (at {cur})")
                    f.write(b"\x00" * (target - cur))
                before = f.tell()
                tp.writer(f)
                written = f.tell() - before
                if written != tp.nbytes:
                    raise IOError(f"Tensor {tp.name}: wrote {written} bytes, planned {tp.nbytes}")
            total_size = f.tell()
        os.replace(tmp_path, out_path)
        return total_size
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Tokenizer & metadata extraction
# ---------------------------------------------------------------------------
def load_tokenizer_metadata(hf_dir: Path, vocab_size: int) -> tuple[list[str], list[int], list[str], int, str]:
    """Read tokenizer-compat/{tokenizer.json, tokenizer_config.json, chat_template.jinja} if present."""
    compat = hf_dir / "tokenizer-compat"
    tok_json = compat / "tokenizer.json"
    if not tok_json.is_file():
        tok_json = hf_dir / "tokenizer.json"
    if tok_json.is_file():
        t = json.loads(tok_json.read_text(encoding="utf-8"))
        vocab = t["model"]["vocab"]
        tokens: list[str | None] = [None] * vocab_size
        types = [1] * vocab_size
        for s, i in vocab.items():
            idx = int(i)
            if idx < vocab_size:
                tokens[idx] = s
        for a in t.get("added_tokens", []):
            idx = int(a["id"])
            if idx < vocab_size:
                tokens[idx] = a["content"]
                types[idx] = 3
        for i in range(vocab_size):
            if tokens[i] is None:
                tokens[i] = f"[PAD{i}]"
                types[i] = 5
        merges = [m if isinstance(m, str) else " ".join(m) for m in t["model"].get("merges", [])]
        tokens_str = [str(x) for x in tokens]
    else:
        tokens_str = [f"tok{i}" for i in range(vocab_size)]
        types = [1] * vocab_size
        merges = []

    tcfg_path = compat / "tokenizer_config.json"
    if not tcfg_path.is_file():
        tcfg_path = hf_dir / "tokenizer_config.json"
    tcfg = json.loads(tcfg_path.read_text(encoding="utf-8")) if tcfg_path.is_file() else {}
    eos = tcfg.get("eos_token")
    if isinstance(eos, dict):
        eos = eos.get("content")
    if isinstance(eos, str) and eos in tokens_str:
        eos_id = tokens_str.index(eos)
    else:
        eos_id = min(248046, vocab_size - 1)

    ct_path = compat / "chat_template.jinja"
    if not ct_path.is_file():
        ct_path = hf_dir / "chat_template.jinja"
    chat = ct_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n") if ct_path.is_file() else ""
    return tokens_str, types, merges, eos_id, chat


def is_full_attn_layer(layer_type: str) -> bool:
    return layer_type in ("agnes_global_attention", "full_attention", "indexed_attention")


def encode_matrix_bytes(arr: np.ndarray, ttype: int) -> bytes:
    if ttype == TENSOR_F32:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if ttype == TENSOR_BF16:
        return encode_bf16(arr)
    if ttype == TENSOR_Q8_0:
        return encode_q8_0(arr)
    if ttype == TENSOR_Q4_0:
        return encode_q4_0(arr)
    if ttype == TENSOR_IQ4_NL:
        return encode_iq4_nl(arr)
    raise ValueError(f"Unsupported matrix type {ttype}")


def _dense_ttype(name: str, cols: int) -> int:
    if name == "bf16":
        return TENSOR_BF16
    if name == "f32":
        return TENSOR_F32
    if name == "q8_0":
        return TENSOR_Q8_0 if cols % 32 == 0 else TENSOR_BF16
    raise ValueError(f"Unknown dense type {name!r}")


def _expert_types(expert_mode: str, n_embd: int, n_ff: int) -> tuple[int, int]:
    if expert_mode == "bf16":
        return TENSOR_BF16, TENSOR_BF16
    if expert_mode == "f32":
        return TENSOR_F32, TENSOR_F32
    if expert_mode == "q8_0":
        return TENSOR_Q8_0, TENSOR_Q8_0
    if expert_mode == "frost3":
        if n_embd % 128 != 0 or n_ff % 128 != 0 or n_ff % 16 != 0 or n_embd % 16 != 0:
            raise ValueError(f"FROST requires dims divisible by 128/16, got ({n_embd}, {n_ff})")
        return TENSOR_FROST3, TENSOR_FROST3
    if expert_mode == "frost3.5":
        if n_embd % 128 != 0 or n_ff % 128 != 0 or n_ff % 16 != 0 or n_embd % 16 != 0:
            raise ValueError(f"FROST requires dims divisible by 128/16, got ({n_embd}, {n_ff})")
        return TENSOR_FROST3, TENSOR_FROST4
    if expert_mode == "frost4":
        if n_embd % 128 != 0 or n_ff % 128 != 0 or n_ff % 16 != 0 or n_embd % 16 != 0:
            raise ValueError(f"FROST requires dims divisible by 128/16, got ({n_embd}, {n_ff})")
        return TENSOR_FROST4, TENSOR_FROST4
    raise ValueError(f"Unknown expert mode {expert_mode!r}")


def _maybe_compile_frost_cuda() -> Any | None:
    """Compile tools/tundra_frost_fit.cu if CUDA + PyTorch + nvcc are available."""
    cu = Path(__file__).with_name("tundra_frost_fit.cu")
    if not cu.is_file():
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability()
        tmp = Path(tempfile.mkdtemp(prefix="agnes_frost_fit_"))
        so = tmp / "fit.so"
        subprocess.run(
            ["nvcc", "-std=c++17", f"-arch=sm_{major}{minor}", "-O3", "-shared", "-Xcompiler=-fPIC", str(cu), "-o", str(so)],
            check=True,
            capture_output=True,
        )
        fit = ct.CDLL(str(so)).quantize
        fit.argtypes = [ct.c_int] * 6 + [ct.c_void_p] * 11
        return fit
    except Exception:
        return None


def _encode_frost_experts(
    arr_3d: np.ndarray,
    bits: int,
    codebook: np.ndarray,
    cuda_fit: Any | None = None,
) -> bytes:
    """Quantize [E, N_out, K_in] routed experts to FROST3 or FROST4 bytes."""
    e_cnt, n_out, k_in = arr_3d.shape
    if cuda_fit is not None and e_cnt % 32 == 0:
        import torch as t
        book = t.tensor(codebook, device="cuda", dtype=t.int8)
        chunks: list[bytes] = []
        for s0 in range(0, e_cnt, 32):
            v = t.from_numpy(np.ascontiguousarray(arr_3d[s0 : s0 + 32], dtype=np.float32)).cuda()
            h = t.ones((32, k_in), dtype=t.float32, device="cuda")
            groups = v.numel() // 8
            sc = t.empty(groups // 16, dtype=t.float16, device="cuda")
            indices = t.empty(groups, dtype=t.uint8, device="cuda")
            codes = t.empty(v.numel(), dtype=t.uint8, device="cuda")
            dst = t.empty(groups // 16 * (60 if bits == 3 else 74), dtype=t.uint8, device="cuda")
            err = cuda_fit(
                bits, n_out, k_in, groups, 0, 0,
                v.data_ptr(), h.data_ptr(), None, None, None,
                book.data_ptr(), sc.data_ptr(), indices.data_ptr(), codes.data_ptr(), dst.data_ptr(),
                t.cuda.current_stream().cuda_stream,
            )
            if err:
                raise RuntimeError(f"CUDA FROST fit failed with status {err}")
            chunks.append(dst.cpu().numpy().tobytes())
        return b"".join(chunks)
    return b"".join(frost_quantize_matrix_cpu(arr_3d[e], bits, codebook) for e in range(e_cnt))


# ---------------------------------------------------------------------------
# Main model, PLE table, Vision mmproj, and MTP rt/ converters
# ---------------------------------------------------------------------------
def _extract_ple_constants(store: SafetensorsStore, tc: dict[str, Any], ple_layer: int) -> dict[str, Any]:
    prefix = f"model.language_model.layers.{ple_layer}.ple.ple_embedding."
    computed = compute_ple_constants(tc, ple_layer_index=0)
    if store.has(prefix + "layer_multipliers"):
        computed["layer_multipliers"] = store.get_i64(prefix + "layer_multipliers")
    if store.has(prefix + "ngram_heads_vocab_sizes"):
        computed["head_vocab_sizes"] = store.get_i64(prefix + "ngram_heads_vocab_sizes")
    if store.has(prefix + "ngram_heads_offsets"):
        computed["head_offsets"] = store.get_i64(prefix + "ngram_heads_offsets")
    return computed


def _ple_shard_keys(store: SafetensorsStore, tc: dict[str, Any], ple_layer: int) -> list[str]:
    base = f"model.language_model.layers.{ple_layer}.ple.ple_embedding.ngram_embedding."
    n_parts = int(tc.get("split_ngram_parts", 0) or 0)
    if n_parts > 0 and store.has(base + "shard_0.weight"):
        return [f"{base}shard_{i}.weight" for i in range(n_parts)]
    if store.has(base + "weight"):
        return [base + "weight"]
    return []


def _detect_tied_layers(store: SafetensorsStore, tc: dict[str, Any], ple_layers: list[int]) -> list[int]:
    """Detect byte-identical trunk layers in HF safetensors using two-stage SHA-256 verification.

    Stage 1 fingerprints all compact per-layer tensors (<= 16 MiB, excluding PLE).
    Stage 2 verifies byte-for-byte SHA-256 equality of every tensor in candidate layers
    (including 3D expert tensors) directly from mmap before aliasing layer `l` to `c < l`.
    """
    n_layers = int(tc["num_hidden_layers"])
    ple_set = set(ple_layers)
    lm = "model.language_model.layers."

    per_layer_keys: list[list[tuple[str, str]]] = [[] for _ in range(n_layers)]
    for k in store.weight_map:
        if not k.startswith(lm):
            continue
        rest = k[len(lm) :]
        dot = rest.find(".")
        if dot <= 0:
            continue
        l_str = rest[:dot]
        if not l_str.isdigit():
            continue
        l_idx = int(l_str)
        if 0 <= l_idx < n_layers:
            suf = rest[dot + 1 :]
            if suf.startswith("ple."):
                continue
            per_layer_keys[l_idx].append((suf, k))
    for keys in per_layer_keys:
        keys.sort(key=lambda item: item[0])

    def _layer_digest(l_idx: int, include_large: bool) -> str:
        h = hashlib.sha256()
        for suf, full_k in per_layer_keys[l_idx]:
            dt, shape = store.meta(full_k)
            is_large = (".experts." in suf)
            if not include_large and is_large:
                h.update(f"{suf}|{dt}|{shape}\n".encode("utf-8"))
                continue
            dt2, shape2, raw = store.raw_bytes(full_k)
            h.update(f"{suf}|{dt2}|{shape2}|{len(raw)}\n".encode("utf-8"))
            h.update(raw)
        return h.hexdigest()

    quick_map: dict[str, list[int]] = {}
    full_cache: dict[int, str] = {}
    canon = list(range(n_layers))
    for l_idx in range(n_layers):
        if l_idx in ple_set or not per_layer_keys[l_idx]:
            continue
        qd = _layer_digest(l_idx, include_large=False)
        candidates = quick_map.get(qd)
        if candidates:
            fd_l = _layer_digest(l_idx, include_large=True)
            matched = -1
            for c_idx in candidates:
                if c_idx not in full_cache:
                    full_cache[c_idx] = _layer_digest(c_idx, include_large=True)
                if full_cache[c_idx] == fd_l:
                    matched = c_idx
                    break
            if matched >= 0:
                canon[l_idx] = matched
                continue
            full_cache[l_idx] = fd_l
            candidates.append(l_idx)
        else:
            quick_map[qd] = [l_idx]
    return canon


def convert_ple_shard(
    hf_dir: Path,
    out_path: Path,
    ple_type: str = "bf16",
    alignment: int = 32,
    split_total_tensors: int | None = None,
    split_mode: bool = True,
) -> dict[str, Any]:
    """Stream PLE n-gram shards from HF safetensors to a RAM/mmap-friendly GGUF shard."""
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    ple_layers = [int(x) - 1 for x in tc.get("ple_layer_ids", [2])]
    ple_layer = ple_layers[0]
    ttype = {"bf16": TENSOR_BF16, "q8_0": TENSOR_Q8_0, "iq4_nl": TENSOR_IQ4_NL, "f32": TENSOR_F32}[ple_type]

    with SafetensorsStore(hf_dir, max_open=2) as store:
        ple = _extract_ple_constants(store, tc, ple_layer)
        keys = _ple_shard_keys(store, tc, ple_layer)
        if not keys:
            raise FileNotFoundError(f"No PLE n-gram embedding shards found for layer {ple_layer} in {hf_dir}")

        total_rows = 0
        head_dim = 0
        for k in keys:
            _, shape = store.meta(k)
            if len(shape) != 2:
                raise ValueError(f"{k}: expected 2D n-gram shard, got {shape}")
            if head_dim == 0:
                head_dim = shape[1]
            elif head_dim != shape[1]:
                raise ValueError(f"{k}: head_dim {shape[1]} != {head_dim}")
            total_rows += shape[0]

        def stream_ple(fh: Any) -> None:
            for idx, key in enumerate(keys):
                if ttype == TENSOR_BF16:
                    dt, _, raw = store.raw_bytes(key)
                    if dt == "BF16":
                        fh.write(raw)
                    else:
                        fh.write(encode_bf16(store.get_f32(key)))
                else:
                    arr = store.get_f32(key)
                    # Chunk rows to bound peak quantization memory below ~128 MB
                    step = max(1, (16 << 20) // max(1, head_dim * 4))
                    for r0 in range(0, arr.shape[0], step):
                        fh.write(encode_matrix_bytes(arr[r0 : r0 + step], ttype))
                if (idx + 1) % 32 == 0 or idx + 1 == len(keys):
                    print(f"[agnes-ple] streamed {idx + 1}/{len(keys)} shards", flush=True)

        meta: list[tuple[str, int, Any, int | None]] = [
            ("general.alignment", GGUF_TYPE_UINT32, alignment, None),
            ("general.architecture", GGUF_TYPE_STRING, "qwen4exp", None),
            ("general.name", GGUF_TYPE_STRING, f"Agnes-3.1-Flash-PLE-{ple_type.upper()}", None),
            ("general.type", GGUF_TYPE_STRING, "model", None),
            ("general.license", GGUF_TYPE_STRING, "apache-2.0", None),
            ("agnes.source_model_type", GGUF_TYPE_STRING, str(cfg.get("model_type", "agnes_moe")), None),
            ("qwen4exp.ple.conv_kernel", GGUF_TYPE_UINT32, int(tc["ple_conv_kernel_size"]), None),
            ("qwen4exp.ple.eos_token_id", GGUF_TYPE_UINT32, int(tc["eos_token_id"]), None),
            ("qwen4exp.ple.head_offsets", GGUF_TYPE_ARRAY, ple["head_offsets"], GGUF_TYPE_UINT64),
            ("qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_ARRAY, ple["head_vocab_sizes"], GGUF_TYPE_UINT64),
            ("qwen4exp.ple.heads_per_ngram", GGUF_TYPE_UINT32, int(tc["heads_per_ngram"]), None),
            ("qwen4exp.ple.layer_multipliers", GGUF_TYPE_ARRAY, ple["layer_multipliers"], GGUF_TYPE_UINT64),
            ("qwen4exp.ple.layers", GGUF_TYPE_ARRAY, ple_layers, GGUF_TYPE_INT32),
            ("qwen4exp.ple.ngram_size", GGUF_TYPE_UINT32, int(tc["ngram_size"]), None),
        ]
        if split_mode:
            meta.extend([
                ("split.no", GGUF_TYPE_UINT16, 1, None),
                ("split.count", GGUF_TYPE_UINT16, 2, None),
            ])
            if split_total_tensors is not None:
                meta.append(("split.tensors.count", GGUF_TYPE_INT32, int(split_total_tensors), None))

        plan = [TensorPlan("per_layer_token_embd.weight", (head_dim, total_rows), ttype, stream_ple)]
        size = write_streaming_gguf(out_path, meta, plan, alignment=alignment)
    return {"path": str(out_path), "rows": total_rows, "head_dim": head_dim, "type": ple_type, "bytes": size}


def convert_vision_mmproj(hf_dir: Path, out_path: Path, alignment: int = 32) -> dict[str, Any]:
    """Stream model.visual.* from HF safetensors into a clip/qwen3vl_merger mmproj GGUF."""
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    vc = cfg.get("vision_config")
    if not vc:
        raise ValueError(f"{hf_dir / 'config.json'} has no vision_config")

    depth = int(vc["depth"])
    w_dim = int(vc["hidden_size"])
    n_heads = int(vc["num_heads"])
    ff = int(vc["intermediate_size"])
    out_dim = int(vc["out_hidden_size"])
    patch = int(vc["patch_size"])
    merge = int(vc["spatial_merge_size"])
    num_pos = int(vc["num_position_embeddings"])
    img_size = int(round(math.sqrt(num_pos))) * patch
    deepstack = set(int(x) for x in vc.get("deepstack_visual_indexes", []))

    pre_path = hf_dir / "preprocessor_config.json"
    pre = json.loads(pre_path.read_text(encoding="utf-8")) if pre_path.is_file() else {}
    img_mean = [float(x) for x in pre.get("image_mean", [0.5, 0.5, 0.5])]
    img_std = [float(x) for x in pre.get("image_std", [0.5, 0.5, 0.5])]

    meta: list[tuple[str, int, Any, int | None]] = [
        ("general.alignment", GGUF_TYPE_UINT32, alignment, None),
        ("general.architecture", GGUF_TYPE_STRING, "clip", None),
        ("general.type", GGUF_TYPE_STRING, "mmproj", None),
        ("general.name", GGUF_TYPE_STRING, "Agnes-3.1-Flash-Vision", None),
        ("general.license", GGUF_TYPE_STRING, "apache-2.0", None),
        ("general.quantization_version", GGUF_TYPE_UINT32, 2, None),
        ("general.file_type", GGUF_TYPE_UINT32, 32, None),
        ("clip.has_vision_encoder", GGUF_TYPE_BOOL, True, None),
        ("clip.vision.projection_dim", GGUF_TYPE_UINT32, out_dim, None),
        ("clip.vision.image_size", GGUF_TYPE_UINT32, img_size, None),
        ("clip.vision.patch_size", GGUF_TYPE_UINT32, patch, None),
        ("clip.vision.embedding_length", GGUF_TYPE_UINT32, w_dim, None),
        ("clip.vision.feed_forward_length", GGUF_TYPE_UINT32, ff, None),
        ("clip.vision.block_count", GGUF_TYPE_UINT32, depth, None),
        ("clip.vision.attention.head_count", GGUF_TYPE_UINT32, n_heads, None),
        ("clip.vision.image_mean", GGUF_TYPE_ARRAY, img_mean, GGUF_TYPE_FLOAT32),
        ("clip.vision.image_std", GGUF_TYPE_ARRAY, img_std, GGUF_TYPE_FLOAT32),
        ("clip.projector_type", GGUF_TYPE_STRING, "qwen3vl_merger", None),
        ("clip.use_gelu", GGUF_TYPE_BOOL, True, None),
        ("clip.vision.spatial_merge_size", GGUF_TYPE_UINT32, merge, None),
        ("clip.vision.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32, float(np.float32(1e-6)), None),
        ("clip.vision.is_deepstack_layers", GGUF_TYPE_ARRAY, [i in deepstack for i in range(depth)], GGUF_TYPE_BOOL),
    ]

    v0 = "model.visual."
    with SafetensorsStore(hf_dir, max_open=2) as store:
        plans: list[TensorPlan] = []

        def add_f32(gname: str, shape_np: tuple[int, ...], fn: Callable[[], np.ndarray]) -> None:
            plans.append(
                TensorPlan(
                    gname,
                    tuple(reversed(shape_np)),
                    TENSOR_F32,
                    lambda fh, _fn=fn: fh.write(np.ascontiguousarray(_fn(), dtype="<f4").tobytes()),
                )
            )

        def add_bf16(gname: str, hf_key: str, shape_np: tuple[int, ...]) -> None:
            def _write(fh: Any, _k: str = hf_key) -> None:
                dt, _, raw = store.raw_bytes(_k)
                if dt == "BF16":
                    fh.write(raw)
                else:
                    fh.write(encode_bf16(store.get_f32(_k)))
            plans.append(TensorPlan(gname, tuple(reversed(shape_np)), TENSOR_BF16, _write))

        _, pe_shape = store.meta(v0 + "patch_embed.proj.weight")  # [W, 3, T=2, P, P]
        patch_2d = (pe_shape[0], pe_shape[1], pe_shape[3], pe_shape[4])
        add_f32("v.patch_embd.weight", patch_2d, lambda: store.get_f32(v0 + "patch_embed.proj.weight")[:, :, 0])
        add_f32("v.patch_embd.weight.1", patch_2d, lambda: store.get_f32(v0 + "patch_embed.proj.weight")[:, :, 1])
        add_f32("v.patch_embd.bias", (w_dim,), lambda: store.get_f32(v0 + "patch_embed.proj.bias"))
        add_f32("v.position_embd.weight", (num_pos, w_dim), lambda: store.get_f32(v0 + "pos_embed.weight"))

        for i in range(depth):
            p, q = f"{v0}blocks.{i}.", f"v.blk.{i}."
            for a, b in (("norm1", "ln1"), ("norm2", "ln2")):
                add_f32(q + b + ".weight", (w_dim,), lambda _k=p + a + ".weight": store.get_f32(_k))
                add_f32(q + b + ".bias", (w_dim,), lambda _k=p + a + ".bias": store.get_f32(_k))
            for a, b, s_w, s_b in (
                ("attn.qkv", "attn_qkv", (3 * w_dim, w_dim), (3 * w_dim,)),
                ("attn.proj", "attn_out", (w_dim, w_dim), (w_dim,)),
                ("mlp.linear_fc1", "ffn_up", (ff, w_dim), (ff,)),
                ("mlp.linear_fc2", "ffn_down", (w_dim, ff), (w_dim,)),
            ):
                add_bf16(q + b + ".weight", p + a + ".weight", s_w)
                add_f32(q + b + ".bias", s_b, lambda _k=p + a + ".bias": store.get_f32(_k))

        merge_dim = w_dim * merge * merge
        add_f32("v.post_ln.weight", (w_dim,), lambda: store.get_f32(v0 + "merger.norm.weight"))
        add_f32("v.post_ln.bias", (w_dim,), lambda: store.get_f32(v0 + "merger.norm.bias"))
        add_bf16("mm.0.weight", v0 + "merger.linear_fc1.weight", (merge_dim, merge_dim))
        add_f32("mm.0.bias", (merge_dim,), lambda: store.get_f32(v0 + "merger.linear_fc1.bias"))
        add_bf16("mm.2.weight", v0 + "merger.linear_fc2.weight", (out_dim, merge_dim))
        add_f32("mm.2.bias", (out_dim,), lambda: store.get_f32(v0 + "merger.linear_fc2.bias"))

        size = write_streaming_gguf(out_path, meta, plans, alignment=alignment)
    return {"path": str(out_path), "tensors": len(plans), "bytes": size}


def export_mtp_rt_from_hf(
    hf_dir: Path,
    out_dir: Path,
    experts_fmt: str = "q8_0",
) -> dict[str, Any]:
    """Export Agnes 1-layer MTP directly from HF safetensors to Tundra's rt/ pack layout."""
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    n_embd = int(tc["hidden_size"])
    n_ff = int(tc["moe_intermediate_size"])
    n_ff_sh = int(tc["shared_expert_intermediate_size"])
    n_exp = int(tc["num_experts"])
    hc = int(tc["hc_count"])
    lr = int(tc["hc_lowrank"])
    nh = int(tc["num_attention_heads"])
    nkv = int(tc["num_key_value_heads"])
    hd = int(tc["head_dim"])
    hc_dim = hc * n_embd

    exp_ttype = {"q8_0": TENSOR_Q8_0, "q4_0": TENSOR_Q4_0, "iq4_nl": TENSOR_IQ4_NL}[experts_fmt]

    out_dir.mkdir(parents=True, exist_ok=True)
    with SafetensorsStore(hf_dir, max_open=2) as store:
        if not store.has("mtp.fc_embedding.weight"):
            raise FileNotFoundError(f"No mtp.* weights found in {hf_dir}")

        dense_entries: list[tuple[str, str, int, int, bytes]] = []

        def add_norm(dst: str, key: str, size: int) -> None:
            arr = (1.0 + store.get_f32(key)).reshape(size)
            dense_entries.append((dst, "f32", 1, size, np.ascontiguousarray(arr, dtype="<f4").tobytes()))

        def add_q8(dst: str, key: str, rows: int, cols: int) -> None:
            arr = store.get_f32(key).reshape(rows, cols)
            dense_entries.append((dst, "q8_0", rows, cols, encode_q8_0(arr)))

        def add_bf16(dst: str, key: str, rows: int, cols: int) -> None:
            arr = store.get_f32(key).reshape(rows, cols)
            dense_entries.append((dst, "bf16", rows, cols, encode_bf16(arr)))

        add_norm("pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding.weight", n_embd)
        add_norm("pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight", hc_dim)
        add_q8("fc_embedding.weight", "mtp.fc_embedding.weight", n_embd, n_embd)
        add_q8("fc_hidden.weight", "mtp.fc_hidden.weight", n_embd, n_embd)

        l0 = "mtp.layers.0."
        for dst_p, src_p in (
            ("attn_hyper_connection", l0 + "attn_hyper_connection"),
            ("mlp_hyper_connection", l0 + "mlp_hyper_connection"),
        ):
            add_norm(dst_p + ".hc_norm.weight", src_p + ".hc_norm.weight", hc_dim)
            add_bf16(dst_p + ".input_mix_weight_down.weight", src_p + ".input_mix_weight_down.weight", lr, hc_dim)
            add_bf16(dst_p + ".block_inject_weight.weight", src_p + ".block_inject_weight.weight", hc, hc_dim)
            add_bf16(dst_p + ".input_mix_weight_up.weight", src_p + ".input_mix_weight_up.weight", hc_dim, lr)

        add_q8("self_attn.q_proj.weight", l0 + "self_attn.q_proj.weight", nh * 2 * hd, n_embd)
        add_q8("self_attn.k_proj.weight", l0 + "self_attn.k_proj.weight", nkv * hd, n_embd)
        add_q8("self_attn.v_proj.weight", l0 + "self_attn.v_proj.weight", nkv * hd, n_embd)
        add_q8("self_attn.o_proj.weight", l0 + "self_attn.o_proj.weight", n_embd, nh * hd)
        add_norm("self_attn.q_norm.weight", l0 + "self_attn.q_norm.weight", hd)
        add_norm("self_attn.k_norm.weight", l0 + "self_attn.k_norm.weight", hd)
        if store.has(l0 + "self_attn.indexer.index_qk_proj.weight"):
            idx_rows = int(store.meta(l0 + "self_attn.indexer.index_qk_proj.weight")[1][0])
            idx_dim = int(store.meta(l0 + "self_attn.indexer.q_layernorm.weight")[1][0])
            add_bf16("self_attn.indexer.index_qk_proj.weight", l0 + "self_attn.indexer.index_qk_proj.weight", idx_rows, n_embd)
            add_norm("self_attn.indexer.q_layernorm.weight", l0 + "self_attn.indexer.q_layernorm.weight", idx_dim)
            add_norm("self_attn.indexer.k_layernorm.weight", l0 + "self_attn.indexer.k_layernorm.weight", idx_dim)

        add_bf16("mlp.gate.weight", l0 + "mlp.gate.weight", n_exp, n_embd)
        add_bf16("mlp.shared_expert_gate.weight", l0 + "mlp.shared_expert_gate.weight", 1, n_embd)
        add_q8("mlp.shared_expert.gate_proj.weight", l0 + "mlp.shared_expert.gate_proj.weight", n_ff_sh, n_embd)
        add_q8("mlp.shared_expert.up_proj.weight", l0 + "mlp.shared_expert.up_proj.weight", n_ff_sh, n_embd)
        add_q8("mlp.shared_expert.down_proj.weight", l0 + "mlp.shared_expert.down_proj.weight", n_embd, n_ff_sh)

        add_norm("hyper_connection_mixer.hc_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", hc_dim)
        add_bf16("hyper_connection_mixer.input_mix_weight_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight", lr, hc_dim)
        add_bf16("hyper_connection_mixer.input_mix_weight_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight", hc_dim, lr)

        dense_lines: list[str] = []
        off = 0
        with (out_dir / "dense.bin").open("wb") as f:
            for name, kind, rows, cols, raw in dense_entries:
                pad = (-off) % 256
                if pad:
                    f.write(b"\x00" * pad)
                    off += pad
                f.write(raw)
                dense_lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
                off += len(raw)
        (out_dir / "dense.txt").write_text("\n".join(dense_lines) + "\n", encoding="utf-8")

        gu_row = tensor_storage_bytes((n_embd,), exp_ttype)
        d_row = tensor_storage_bytes((n_ff,), exp_ttype)
        blob_bytes = 2 * n_ff * gu_row + n_embd * d_row
        gu = store.get_f32(l0 + "mlp.experts.gate_up_proj")
        dn = store.get_f32(l0 + "mlp.experts.down_proj")
        with (out_dir / "experts.bin").open("wb") as f:
            for e in range(n_exp):
                blob = (
                    encode_matrix_bytes(gu[e, :n_ff, :], exp_ttype)
                    + encode_matrix_bytes(gu[e, n_ff:, :], exp_ttype)
                    + encode_matrix_bytes(dn[e], exp_ttype)
                )
                if len(blob) != blob_bytes:
                    raise ValueError(f"MTP expert {e}: size {len(blob)} != {blob_bytes}")
                f.write(blob)
        (out_dir / "experts.txt").write_text(
            f"format native\ngu_type {exp_ttype}\nd_type {exp_ttype}\nn_expert {n_exp}\n"
            f"n_embd {n_embd}\nn_ff {n_ff}\nblob_bytes {blob_bytes}\n",
            encoding="utf-8",
        )
    return {"out_dir": str(out_dir), "dense_tensors": len(dense_entries), "dense_bytes": off, "experts_bytes": n_exp * blob_bytes}


def convert_agnes_hf_to_gguf(
    hf_dir: Path,
    out_path: Path,
    *,
    ple_out: Path | None = None,
    ple_type: str = "bf16",
    mmproj_out: Path | None = None,
    mtp_rt_dir: Path | None = None,
    mtp_rt_experts: str = "q8_0",
    dense_type: str = "bf16",
    head_type: str = "auto",
    expert_type: str = "bf16",
    include_mtp: bool = True,
    dedup_layers: bool = True,
    frost_zero: bool = False,
    use_cuda_frost: bool = True,
    alignment: int = 32,
) -> dict[str, Any]:
    """Convert Agnes-3.1-Flash HF safetensors to GGUF main shard (+ optional PLE, mmproj, MTP rt)."""
    t0 = time.monotonic()
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    gen_path = hf_dir / "generation_config.json"
    gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}

    n_layers = int(tc["num_hidden_layers"])
    n_embd = int(tc["hidden_size"])
    n_head = int(tc["num_attention_heads"])
    n_head_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    idx_n_heads = int(tc["indexer_n_heads"])
    idx_kv_heads = int(tc.get("indexer_kv_heads", 1))
    idx_head_dim = int(tc["indexer_head_dim"])
    idx_budget = int(tc["indexer_budget"])
    idx_ratio = int(tc["indexer_compress_ratio"])
    hc = int(tc["hc_count"])
    lr = int(tc["hc_lowrank"])
    hc_dim = hc * n_embd
    n_expert = int(tc["num_experts"])
    n_used = int(tc["num_experts_per_tok"])
    n_ff = int(tc["moe_intermediate_size"])
    n_ff_sh = int(tc["shared_expert_intermediate_size"])
    vocab_size = int(tc["vocab_size"])
    ssm_k_heads = int(tc["linear_num_key_heads"])
    ssm_v_heads = int(tc["linear_num_value_heads"])
    ssm_k_dim = int(tc["linear_key_head_dim"])
    ssm_v_dim = int(tc["linear_value_head_dim"])
    ssm_conv_k = int(tc["linear_conv_kernel_dim"])
    ssm_key_dim = ssm_k_heads * ssm_k_dim
    ssm_val_dim = ssm_v_heads * ssm_v_dim
    ssm_conv_dim = 2 * ssm_key_dim + ssm_val_dim
    ple_embed_dim = int(tc["ple_embed_dim"])
    ple_layers = [int(x) - 1 for x in tc.get("ple_layer_ids", [2])]
    ple_layer = ple_layers[0]
    ple_conv_k = int(tc["ple_conv_kernel_size"])
    ngram_size = int(tc["ngram_size"])
    heads_per_ngram = int(tc["heads_per_ngram"])
    layer_types = list(tc["layer_types"])
    rp = tc.get("rope_parameters", {})
    partial_rot = float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
    rope_dim = int(round(head_dim * partial_rot))
    mrope_sec = [int(x) for x in rp.get("mrope_section", [11, 11, 10])] + [0]
    rope_theta = float(rp.get("rope_theta", tc.get("rope_theta", 10_000_000.0)))

    jp = gdn_vhead_perm(ssm_k_heads, ssm_v_heads)
    gu_ttype, down_ttype = _expert_types(expert_type, n_embd, n_ff)
    is_frost = expert_type in ("frost3", "frost3.5", "frost4")
    zero_book = frost_zero or expert_type == "frost3.5"
    book3 = FROST3_ZERO if zero_book else FROST3_FREE
    book4 = FROST4_MAG
    cuda_fit = _maybe_compile_frost_cuda() if (is_frost and use_cuda_frost) else None

    if head_type == "auto":
        head_ttype = TENSOR_Q8_0 if (dense_type == "q8_0" or is_frost) and n_embd % 32 == 0 else TENSOR_BF16
    else:
        head_ttype = _dense_ttype(head_type, n_embd)

    # Keep-list policy:
    #   - F32: all RMSNorms (pre-shifted +1.0 except GDN ssm_norm), routers (ffn_gate_inp,
    #     ffn_gate_inp_shexp), conv1d weights, ssm_a, ssm_dt.bias.
    #   - BF16: token_embd, all hyper-connection matrices (hc_*_{down,up,inject}, output_hc_*),
    #     PLE projections (ple_key, ple_value), QSA indexer projections (when dense=bf16) or Q8_0.
    #   - MTP block (blk.<trunk>.*): never quantized to 3-bit FROST; experts stay BF16 or Q8_0.
    proj_type = lambda cols: _dense_ttype(dense_type, cols)
    hc_type = TENSOR_BF16 if dense_type != "f32" else TENSOR_F32
    ple_proj_type = TENSOR_BF16 if dense_type != "f32" else TENSOR_F32
    mtp_exp_type = TENSOR_Q8_0 if (is_frost or dense_type == "q8_0") and n_embd % 32 == 0 and n_ff % 32 == 0 else (TENSOR_F32 if dense_type == "f32" else TENSOR_BF16)

    tokens_str, token_types, merges, eos_id, chat = load_tokenizer_metadata(hf_dir, vocab_size)

    with SafetensorsStore(hf_dir, max_open=2) as store:
        has_mtp = include_mtp and store.has("mtp.fc_embedding.weight")
        n_mtp = 1 if has_mtp else 0
        block_count = n_layers + n_mtp
        ple_consts = _extract_ple_constants(store, tc, ple_layer)
        layer_weight_map = _detect_tied_layers(store, tc, ple_layers) if dedup_layers else list(range(n_layers))
        has_layer_alias = any(c != i for i, c in enumerate(layer_weight_map))
        unique_trunk_layers = sum(1 for i, c in enumerate(layer_weight_map) if i == c)
        if has_layer_alias:
            print(
                f"[agnes-gguf] verified byte-identical tied layers: {unique_trunk_layers}/{n_layers} unique trunk layers",
                flush=True,
            )

        plans: list[TensorPlan] = []
        lm = "model.language_model."

        def add_tensor(gname: str, shape_np: tuple[int, ...], ttype: int, fn: Callable[[], np.ndarray]) -> None:
            plans.append(
                TensorPlan(
                    gname,
                    tuple(reversed(shape_np)),
                    ttype,
                    lambda fh, _fn=fn, _tt=ttype: fh.write(encode_matrix_bytes(_fn(), _tt)),
                )
            )

        def add_raw_or_enc(gname: str, hf_key: str, shape_np: tuple[int, ...], ttype: int) -> None:
            def _write(fh: Any, _k: str = hf_key, _tt: int = ttype) -> None:
                if _tt == TENSOR_BF16:
                    dt, _, raw = store.raw_bytes(_k)
                    if dt == "BF16":
                        fh.write(raw)
                        return
                fh.write(encode_matrix_bytes(store.get_f32(_k), _tt))
            plans.append(TensorPlan(gname, tuple(reversed(shape_np)), ttype, _write))

        def add_norm_plus1(gname: str, hf_key: str, size: int) -> None:
            add_tensor(gname, (size,), TENSOR_F32, lambda _k=hf_key: (1.0 + store.get_f32(_k)).reshape(size))

        def add_experts(blk_prefix: str, hf_prefix: str, g_tt: int, d_tt: int) -> None:
            gu_key = hf_prefix + "mlp.experts.gate_up_proj"
            dn_key = hf_prefix + "mlp.experts.down_proj"

            def _write_gu(fh: Any, is_up: bool, _k: str = gu_key, _tt: int = g_tt) -> None:
                arr = store.get_f32(_k)
                part = np.ascontiguousarray(arr[:, n_ff:, :] if is_up else arr[:, :n_ff, :])
                if _tt in (TENSOR_FROST3, TENSOR_FROST4):
                    bits = 3 if _tt == TENSOR_FROST3 else 4
                    fh.write(_encode_frost_experts(part, bits, book3 if bits == 3 else book4, cuda_fit))
                else:
                    for e in range(n_expert):
                        fh.write(encode_matrix_bytes(part[e], _tt))

            def _write_dn(fh: Any, _k: str = dn_key, _tt: int = d_tt) -> None:
                arr = store.get_f32(_k)
                if _tt in (TENSOR_FROST3, TENSOR_FROST4):
                    bits = 3 if _tt == TENSOR_FROST3 else 4
                    fh.write(_encode_frost_experts(arr, bits, book3 if bits == 3 else book4, cuda_fit))
                else:
                    for e in range(n_expert):
                        fh.write(encode_matrix_bytes(arr[e], _tt))

            plans.append(TensorPlan(blk_prefix + "ffn_gate_exps.weight", (n_embd, n_ff, n_expert), g_tt, lambda fh: _write_gu(fh, False)))
            plans.append(TensorPlan(blk_prefix + "ffn_up_exps.weight", (n_embd, n_ff, n_expert), g_tt, lambda fh: _write_gu(fh, True)))
            plans.append(TensorPlan(blk_prefix + "ffn_down_exps.weight", (n_ff, n_embd, n_expert), d_tt, _write_dn))

        # Global tensors (untied embed_tokens + lm_head follow head_ttype per keep-list)
        add_raw_or_enc("token_embd.weight", lm + "embed_tokens.weight", (vocab_size, n_embd), head_ttype)
        add_raw_or_enc("output.weight", "lm_head.weight", (vocab_size, n_embd), head_ttype)
        add_norm_plus1("output_hc_norm.weight", lm + "hyper_connection_mixer.hc_norm.weight", hc_dim)
        add_raw_or_enc("output_hc_down.weight", lm + "hyper_connection_mixer.input_mix_weight_down.weight", (lr, hc_dim), hc_type)
        add_raw_or_enc("output_hc_up.weight", lm + "hyper_connection_mixer.input_mix_weight_up.weight", (hc_dim, lr), hc_type)

        # Trunk layers (only canonical weight layers are written when dedup_layers is enabled)
        for l_idx in range(n_layers):
            if layer_weight_map[l_idx] != l_idx:
                continue
            p = f"{lm}layers.{l_idx}."
            b = f"blk.{l_idx}."

            for hf_hc, gg_hc in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
                add_norm_plus1(f"{b}{gg_hc}_norm.weight", f"{p}{hf_hc}.hc_norm.weight", hc_dim)
                add_raw_or_enc(f"{b}{gg_hc}_down.weight", f"{p}{hf_hc}.input_mix_weight_down.weight", (lr, hc_dim), hc_type)
                add_raw_or_enc(f"{b}{gg_hc}_up.weight", f"{p}{hf_hc}.input_mix_weight_up.weight", (hc_dim, lr), hc_type)
                add_raw_or_enc(f"{b}{gg_hc}_inject.weight", f"{p}{hf_hc}.block_inject_weight.weight", (hc, hc_dim), hc_type)

            # Routers & shared expert
            add_tensor(b + "ffn_gate_inp.weight", (n_expert, n_embd), TENSOR_F32, lambda _k=p + "mlp.gate.weight": store.get_f32(_k))
            add_tensor(b + "ffn_gate_inp_shexp.weight", (n_embd,), TENSOR_F32, lambda _k=p + "mlp.shared_expert_gate.weight": store.get_f32(_k).reshape(n_embd))
            add_raw_or_enc(b + "ffn_gate_shexp.weight", p + "mlp.shared_expert.gate_proj.weight", (n_ff_sh, n_embd), proj_type(n_embd))
            add_raw_or_enc(b + "ffn_up_shexp.weight", p + "mlp.shared_expert.up_proj.weight", (n_ff_sh, n_embd), proj_type(n_embd))
            add_raw_or_enc(b + "ffn_down_shexp.weight", p + "mlp.shared_expert.down_proj.weight", (n_embd, n_ff_sh), proj_type(n_ff_sh))

            if not is_full_attn_layer(layer_types[l_idx]):
                q = p + "linear_attn."
                add_tensor(
                    b + "attn_qkv.weight",
                    (ssm_conv_dim, n_embd),
                    proj_type(n_embd),
                    lambda _k=q + "in_proj_qkv.weight": np.concatenate(
                        [
                            store.get_f32(_k)[: 2 * ssm_key_dim],
                            store.get_f32(_k)[2 * ssm_key_dim :].reshape(ssm_v_heads, ssm_v_dim, n_embd)[jp].reshape(ssm_val_dim, n_embd),
                        ],
                        axis=0,
                    ),
                )
                add_tensor(
                    b + "attn_gate.weight",
                    (ssm_val_dim, n_embd),
                    proj_type(n_embd),
                    lambda _k=q + "in_proj_z.weight": store.get_f32(_k).reshape(ssm_v_heads, ssm_v_dim, n_embd)[jp].reshape(ssm_val_dim, n_embd),
                )
                add_tensor(
                    b + "ssm_out.weight",
                    (n_embd, ssm_val_dim),
                    proj_type(ssm_val_dim),
                    lambda _k=q + "out_proj.weight": store.get_f32(_k).reshape(n_embd, ssm_v_heads, ssm_v_dim)[:, jp, :].reshape(n_embd, ssm_val_dim),
                )
                add_tensor(b + "ssm_alpha.weight", (ssm_v_heads, n_embd), hc_type, lambda _k=q + "in_proj_a.weight": store.get_f32(_k)[jp])
                add_tensor(b + "ssm_beta.weight", (ssm_v_heads, n_embd), hc_type, lambda _k=q + "in_proj_b.weight": store.get_f32(_k)[jp])
                add_tensor(b + "ssm_a", (ssm_v_heads,), TENSOR_F32, lambda _k=q + "A_log": (-np.exp(store.get_f32(_k)))[jp])
                add_tensor(b + "ssm_dt.bias", (ssm_v_heads,), TENSOR_F32, lambda _k=q + "dt_bias": store.get_f32(_k)[jp])
                add_tensor(
                    b + "ssm_conv1d.weight",
                    (ssm_conv_dim, ssm_conv_k),
                    TENSOR_F32,
                    lambda _k=q + "conv1d.weight": (
                        lambda cv: np.concatenate(
                            [cv[: 2 * ssm_key_dim], cv[2 * ssm_key_dim :].reshape(ssm_v_heads, ssm_v_dim, ssm_conv_k)[jp].reshape(ssm_val_dim, ssm_conv_k)],
                            axis=0,
                        )
                    )(store.get_f32(_k).reshape(ssm_conv_dim, ssm_conv_k)),
                )
                # AgnesMoeTextRMSNormGated initializes to ones and multiplies directly (no +1.0 shift).
                add_tensor(b + "ssm_norm.weight", (ssm_v_dim,), TENSOR_F32, lambda _k=q + "norm.weight": store.get_f32(_k).reshape(ssm_v_dim))
            else:
                a = p + "self_attn."
                add_raw_or_enc(b + "attn_q.weight", a + "q_proj.weight", (n_head * 2 * head_dim, n_embd), proj_type(n_embd))
                add_raw_or_enc(b + "attn_k.weight", a + "k_proj.weight", (n_head_kv * head_dim, n_embd), proj_type(n_embd))
                add_raw_or_enc(b + "attn_v.weight", a + "v_proj.weight", (n_head_kv * head_dim, n_embd), proj_type(n_embd))
                add_raw_or_enc(b + "attn_output.weight", a + "o_proj.weight", (n_embd, n_head * head_dim), proj_type(n_head * head_dim))
                add_norm_plus1(b + "attn_q_norm.weight", a + "q_norm.weight", head_dim)
                add_norm_plus1(b + "attn_k_norm.weight", a + "k_norm.weight", head_dim)
                idx_q_rows = idx_n_heads * idx_head_dim
                idx_k_rows = idx_kv_heads * idx_head_dim
                add_tensor(
                    b + "indexer.q_proj.weight",
                    (idx_q_rows, n_embd),
                    hc_type,
                    lambda _k=a + "indexer.index_qk_proj.weight", _q=idx_q_rows: store.get_f32(_k)[:_q],
                )
                add_tensor(
                    b + "indexer.k_proj.weight",
                    (idx_k_rows, n_embd),
                    hc_type,
                    lambda _k=a + "indexer.index_qk_proj.weight", _q=idx_q_rows: store.get_f32(_k)[_q:],
                )
                add_norm_plus1(b + "indexer.q_norm.weight", a + "indexer.q_layernorm.weight", idx_head_dim)
                add_norm_plus1(b + "indexer.k_norm.weight", a + "indexer.k_layernorm.weight", idx_head_dim)

            if l_idx in ple_layers:
                pp = p + "ple."
                add_raw_or_enc(b + "ple_key.weight", pp + "key_proj.weight", (hc_dim, ple_embed_dim), ple_proj_type)
                add_raw_or_enc(b + "ple_value.weight", pp + "value_proj.weight", (n_embd, ple_embed_dim), ple_proj_type)
                add_tensor(b + "ple_conv1d.weight", (hc_dim, ple_conv_k), TENSOR_F32, lambda _k=pp + "conv1d.weight": store.get_f32(_k).reshape(hc_dim, ple_conv_k))
                for n_suf in ("norm_key", "norm_query", "norm_conv"):
                    add_norm_plus1(f"{b}ple_{n_suf}.weight", f"{pp}{n_suf}.weight", hc_dim)

            add_experts(b, p, gu_ttype, down_ttype)

        # In-file 1-layer MTP block (blk.<n_layers>.*)
        if has_mtp:
            mb = f"blk.{n_layers}."
            mp = "mtp.layers.0."
            add_norm_plus1(mb + "nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight", n_embd)
            add_norm_plus1(mb + "nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight", hc_dim)
            add_tensor(
                mb + "nextn.eh_proj.weight",
                (n_embd, 2 * n_embd),
                proj_type(2 * n_embd),
                lambda: np.concatenate([store.get_f32("mtp.fc_embedding.weight"), store.get_f32("mtp.fc_hidden.weight")], axis=1),
            )
            add_norm_plus1(mb + "nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", hc_dim)
            add_raw_or_enc(mb + "nextn.hc_head_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight", (lr, hc_dim), hc_type)
            add_raw_or_enc(mb + "nextn.hc_head_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight", (hc_dim, lr), hc_type)
            for hf_hc, gg_hc in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
                add_norm_plus1(f"{mb}{gg_hc}_norm.weight", f"{mp}{hf_hc}.hc_norm.weight", hc_dim)
                add_raw_or_enc(f"{mb}{gg_hc}_down.weight", f"{mp}{hf_hc}.input_mix_weight_down.weight", (lr, hc_dim), hc_type)
                add_raw_or_enc(f"{mb}{gg_hc}_up.weight", f"{mp}{hf_hc}.input_mix_weight_up.weight", (hc_dim, lr), hc_type)
                add_raw_or_enc(f"{mb}{gg_hc}_inject.weight", f"{mp}{hf_hc}.block_inject_weight.weight", (hc, hc_dim), hc_type)

            ma = mp + "self_attn."
            add_raw_or_enc(mb + "attn_q.weight", ma + "q_proj.weight", (n_head * 2 * head_dim, n_embd), proj_type(n_embd))
            add_raw_or_enc(mb + "attn_k.weight", ma + "k_proj.weight", (n_head_kv * head_dim, n_embd), proj_type(n_embd))
            add_raw_or_enc(mb + "attn_v.weight", ma + "v_proj.weight", (n_head_kv * head_dim, n_embd), proj_type(n_embd))
            add_raw_or_enc(mb + "attn_output.weight", ma + "o_proj.weight", (n_embd, n_head * head_dim), proj_type(n_head * head_dim))
            add_norm_plus1(mb + "attn_q_norm.weight", ma + "q_norm.weight", head_dim)
            add_norm_plus1(mb + "attn_k_norm.weight", ma + "k_norm.weight", head_dim)
            if store.has(ma + "indexer.index_qk_proj.weight"):
                idx_q_rows = idx_n_heads * idx_head_dim
                add_tensor(mb + "indexer.q_proj.weight", (idx_q_rows, n_embd), hc_type, lambda _k=ma + "indexer.index_qk_proj.weight", _q=idx_q_rows: store.get_f32(_k)[:_q])
                add_tensor(mb + "indexer.k_proj.weight", (idx_kv_heads * idx_head_dim, n_embd), hc_type, lambda _k=ma + "indexer.index_qk_proj.weight", _q=idx_q_rows: store.get_f32(_k)[_q:])
                add_norm_plus1(mb + "indexer.q_norm.weight", ma + "indexer.q_layernorm.weight", idx_head_dim)
                add_norm_plus1(mb + "indexer.k_norm.weight", ma + "indexer.k_layernorm.weight", idx_head_dim)

            add_tensor(mb + "ffn_gate_inp.weight", (n_expert, n_embd), TENSOR_F32, lambda _k=mp + "mlp.gate.weight": store.get_f32(_k))
            add_tensor(mb + "ffn_gate_inp_shexp.weight", (n_embd,), TENSOR_F32, lambda _k=mp + "mlp.shared_expert_gate.weight": store.get_f32(_k).reshape(n_embd))
            add_raw_or_enc(mb + "ffn_gate_shexp.weight", mp + "mlp.shared_expert.gate_proj.weight", (n_ff_sh, n_embd), proj_type(n_embd))
            add_raw_or_enc(mb + "ffn_up_shexp.weight", mp + "mlp.shared_expert.up_proj.weight", (n_ff_sh, n_embd), proj_type(n_embd))
            add_raw_or_enc(mb + "ffn_down_shexp.weight", mp + "mlp.shared_expert.down_proj.weight", (n_embd, n_ff_sh), proj_type(n_ff_sh))
            add_experts(mb, mp, mtp_exp_type, mtp_exp_type)

        compress_ratios = [idx_ratio if is_full_attn_layer(x) else 0 for x in layer_types]
        recurrent_layers = [not is_full_attn_layer(x) for x in layer_types]
        if has_mtp:
            compress_ratios.append(idx_ratio)
            recurrent_layers.append(False)

        name_tag = expert_type.upper() if expert_type != "bf16" else "BF16"
        meta: list[tuple[str, int, Any, int | None]] = [
            ("general.alignment", GGUF_TYPE_UINT32, alignment, None),
            ("general.architecture", GGUF_TYPE_STRING, "qwen4exp", None),
            ("general.name", GGUF_TYPE_STRING, f"Agnes-3.1-Flash-{name_tag}", None),
            ("general.type", GGUF_TYPE_STRING, "model", None),
            ("general.license", GGUF_TYPE_STRING, "apache-2.0", None),
            ("general.quantization_version", GGUF_TYPE_UINT32, 2, None),
            ("agnes.source_model_type", GGUF_TYPE_STRING, str(cfg.get("model_type", "agnes_moe")), None),
            ("general.sampling.temp", GGUF_TYPE_FLOAT32, float(gen.get("temperature", 1.0)), None),
            ("general.sampling.top_k", GGUF_TYPE_INT32, int(gen.get("top_k", 20)), None),
            ("general.sampling.top_p", GGUF_TYPE_FLOAT32, float(gen.get("top_p", 0.95)), None),
            ("qwen4exp.attention.compress_ratios", GGUF_TYPE_ARRAY, compress_ratios, GGUF_TYPE_INT32),
            ("qwen4exp.attention.head_count", GGUF_TYPE_UINT32, n_head, None),
            ("qwen4exp.attention.head_count_kv", GGUF_TYPE_UINT32, n_head_kv, None),
            ("qwen4exp.attention.indexer.head_count", GGUF_TYPE_UINT32, idx_n_heads, None),
            ("qwen4exp.attention.indexer.key_length", GGUF_TYPE_UINT32, idx_head_dim, None),
            ("qwen4exp.attention.indexer.top_k", GGUF_TYPE_UINT32, idx_budget, None),
            ("qwen4exp.attention.key_length", GGUF_TYPE_UINT32, head_dim, None),
            ("qwen4exp.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, float(np.float32(tc["rms_norm_eps"])), None),
            ("qwen4exp.attention.recurrent_layers", GGUF_TYPE_ARRAY, recurrent_layers, GGUF_TYPE_BOOL),
            ("qwen4exp.attention.value_length", GGUF_TYPE_UINT32, head_dim, None),
            ("qwen4exp.block_count", GGUF_TYPE_UINT32, block_count, None),
            ("qwen4exp.context_length", GGUF_TYPE_UINT32, int(tc["max_position_embeddings"]), None),
            ("qwen4exp.embedding_length", GGUF_TYPE_UINT32, n_embd, None),
            ("qwen4exp.embedding_length_per_layer_input", GGUF_TYPE_UINT32, ple_embed_dim // ((ngram_size - 1) * heads_per_ngram), None),
            ("qwen4exp.expert_count", GGUF_TYPE_UINT32, n_expert, None),
            ("qwen4exp.expert_feed_forward_length", GGUF_TYPE_UINT32, n_ff, None),
            ("qwen4exp.expert_shared_feed_forward_length", GGUF_TYPE_UINT32, n_ff_sh, None),
            ("qwen4exp.expert_used_count", GGUF_TYPE_UINT32, n_used, None),
            ("qwen4exp.full_attention_interval", GGUF_TYPE_UINT32, int(tc["full_attention_interval"]), None),
            ("qwen4exp.hyper_connection.count", GGUF_TYPE_UINT32, hc, None),
            ("qwen4exp.hyper_connection.low_rank", GGUF_TYPE_UINT32, lr, None),
            ("qwen4exp.ple.conv_kernel", GGUF_TYPE_UINT32, ple_conv_k, None),
            ("qwen4exp.ple.eos_token_id", GGUF_TYPE_UINT32, int(tc["eos_token_id"]), None),
            ("qwen4exp.ple.head_offsets", GGUF_TYPE_ARRAY, ple_consts["head_offsets"], GGUF_TYPE_UINT64),
            ("qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_ARRAY, ple_consts["head_vocab_sizes"], GGUF_TYPE_UINT64),
            ("qwen4exp.ple.heads_per_ngram", GGUF_TYPE_UINT32, heads_per_ngram, None),
            ("qwen4exp.ple.image_token_id", GGUF_TYPE_UINT32, int(cfg.get("image_token_id", 248056)), None),
            ("qwen4exp.ple.layer_multipliers", GGUF_TYPE_ARRAY, ple_consts["layer_multipliers"], GGUF_TYPE_UINT64),
            ("qwen4exp.ple.layers", GGUF_TYPE_ARRAY, ple_layers, GGUF_TYPE_INT32),
            ("qwen4exp.ple.ngram_size", GGUF_TYPE_UINT32, ngram_size, None),
            ("qwen4exp.rope.dimension_count", GGUF_TYPE_UINT32, rope_dim, None),
            ("qwen4exp.rope.dimension_sections", GGUF_TYPE_ARRAY, mrope_sec, GGUF_TYPE_INT32),
            ("qwen4exp.rope.freq_base", GGUF_TYPE_FLOAT32, float(np.float32(rope_theta)), None),
            ("qwen4exp.ssm.conv_kernel", GGUF_TYPE_UINT32, ssm_conv_k, None),
            ("qwen4exp.ssm.group_count", GGUF_TYPE_UINT32, ssm_k_heads, None),
            ("qwen4exp.ssm.inner_size", GGUF_TYPE_UINT32, ssm_val_dim, None),
            ("qwen4exp.ssm.state_size", GGUF_TYPE_UINT32, ssm_k_dim, None),
            ("qwen4exp.ssm.time_step_rank", GGUF_TYPE_UINT32, ssm_v_heads, None),
            ("tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, False, None),
            ("tokenizer.ggml.add_eos_token", GGUF_TYPE_BOOL, False, None),
            ("tokenizer.ggml.clean_spaces", GGUF_TYPE_BOOL, False, None),
            ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, eos_id, None),
            ("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, merges, GGUF_TYPE_STRING),
            ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2", None),
            ("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, int(tc.get("pad_token_id") or tc["eos_token_id"]), None),
            ("tokenizer.ggml.pre", GGUF_TYPE_STRING, "qwen4", None),
            ("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, token_types, GGUF_TYPE_INT32),
            ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, tokens_str, GGUF_TYPE_STRING),
        ]
        if chat:
            meta.append(("tokenizer.chat_template", GGUF_TYPE_STRING, chat, None))
        if has_layer_alias:
            meta.append(("qwen4exp.layer_weight_map", GGUF_TYPE_ARRAY, layer_weight_map, GGUF_TYPE_UINT32))
        if has_mtp:
            meta.append(("qwen4exp.nextn_predict_layers", GGUF_TYPE_UINT32, n_mtp, None))
        if is_frost:
            meta.extend([
                ("tundra.frost.version", GGUF_TYPE_UINT32, 1, None),
                ("tundra.frost.profile", GGUF_TYPE_STRING, expert_type, None),
                ("tundra.frost.method", GGUF_TYPE_STRING, "rtn", None),
                ("tundra.frost.codebook3", GGUF_TYPE_ARRAY, book3.reshape(-1).tolist(), GGUF_TYPE_INT8),
                ("tundra.frost.codebook4", GGUF_TYPE_ARRAY, book4.reshape(-1).tolist(), GGUF_TYPE_INT8),
            ])

        split_mode = ple_out is not None
        if split_mode:
            meta.extend([
                ("split.no", GGUF_TYPE_UINT16, 0, None),
                ("split.count", GGUF_TYPE_UINT16, 2, None),
                ("split.tensors.count", GGUF_TYPE_INT32, len(plans) + 1, None),
            ])

        main_bytes = write_streaming_gguf(out_path, meta, plans, alignment=alignment)

    summary: dict[str, Any] = {
        "main_gguf": str(out_path),
        "main_tensors": len(plans),
        "main_bytes": main_bytes,
        "trunk_layers": n_layers,
        "unique_trunk_layers": unique_trunk_layers,
        "layer_weight_map": layer_weight_map if has_layer_alias else None,
        "mtp_layers": n_mtp,
        "expert_type": expert_type,
        "dense_type": dense_type,
    }
    if ple_out is not None:
        summary["ple"] = convert_ple_shard(
            hf_dir,
            ple_out,
            ple_type=ple_type,
            alignment=alignment,
            split_total_tensors=len(plans) + 1,
            split_mode=True,
        )
    if mmproj_out is not None:
        summary["mmproj"] = convert_vision_mmproj(hf_dir, mmproj_out, alignment=alignment)
    if mtp_rt_dir is not None:
        summary["mtp_rt"] = export_mtp_rt_from_hf(hf_dir, mtp_rt_dir, experts_fmt=mtp_rt_experts)
    summary["elapsed_s"] = round(time.monotonic() - t0, 2)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", type=Path, required=True, help="HF Agnes-3.1-Flash safetensors directory")
    ap.add_argument("--out", type=Path, help="Output main GGUF path (e.g. Agnes-3.1-Flash-BF16-00001-of-00002.gguf)")
    ap.add_argument("--ple-out", type=Path, help="Output split/standalone PLE n-gram table GGUF path")
    ap.add_argument("--ple-type", choices=("bf16", "q8_0", "iq4_nl", "f32"), default="bf16",
                    help="PLE n-gram storage format for RAM/mmap offload (default: bf16)")
    ap.add_argument("--mmproj-out", type=Path, help="Output Vision mmproj GGUF path (CPU and GPU Vision)")
    ap.add_argument("--mtp-rt-dir", type=Path, help="Optional directory to export direct MTP rt/ pack")
    ap.add_argument("--mtp-rt-experts", choices=("q8_0", "iq4_nl", "q4_0"), default="q8_0")
    ap.add_argument("--dense-type", choices=("bf16", "q8_0", "f32"), default="bf16",
                    help="Storage type for GDN/QSA/shared-expert matrices (HC/PLE/indexer/ssm_ab stay BF16, norms/routers F32)")
    ap.add_argument("--head-type", choices=("auto", "bf16", "q8_0", "f32"), default="auto")
    ap.add_argument("--expert-type", choices=("bf16", "q8_0", "f32", "frost3", "frost3.5", "frost4"), default="bf16",
                    help="Storage/quant format for trunk layers routed experts")
    ap.add_argument("--no-mtp", action="store_true", help="Omit in-file blk.<trunk>.* MTP tensors from main GGUF")
    ap.add_argument("--dedup-layers", action=argparse.BooleanOptionalAction, default=True,
                    help="Deduplicate verified byte-identical tied layers via qwen4exp.layer_weight_map (default: on)")
    ap.add_argument("--frost-zero", action="store_true", help="Use zero-containing FROST3 codebook (always on for frost3.5)")
    ap.add_argument("--no-cuda-frost", action="store_true", help="Force clean-room CPU FROST packer even if CUDA is available")
    ap.add_argument("--alignment", type=int, default=32)
    args = ap.parse_args(argv)

    if not args.out and not args.ple_out and not args.mmproj_out and not args.mtp_rt_dir:
        ap.error("Specify at least one of --out, --ple-out, --mmproj-out, or --mtp-rt-dir")

    result: dict[str, Any] = {}
    if args.out:
        result = convert_agnes_hf_to_gguf(
            args.hf_dir,
            args.out,
            ple_out=args.ple_out,
            ple_type=args.ple_type,
            mmproj_out=args.mmproj_out,
            mtp_rt_dir=args.mtp_rt_dir,
            mtp_rt_experts=args.mtp_rt_experts,
            dense_type=args.dense_type,
            head_type=args.head_type,
            expert_type=args.expert_type,
            include_mtp=not args.no_mtp,
            dedup_layers=args.dedup_layers,
            frost_zero=args.frost_zero,
            use_cuda_frost=not args.no_cuda_frost,
            alignment=args.alignment,
        )
    else:
        if args.ple_out:
            result["ple"] = convert_ple_shard(args.hf_dir, args.ple_out, ple_type=args.ple_type, alignment=args.alignment, split_mode=False)
        if args.mmproj_out:
            result["mmproj"] = convert_vision_mmproj(args.hf_dir, args.mmproj_out, alignment=args.alignment)
        if args.mtp_rt_dir:
            result["mtp_rt"] = export_mtp_rt_from_hf(args.hf_dir, args.mtp_rt_dir, experts_fmt=args.mtp_rt_experts)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
