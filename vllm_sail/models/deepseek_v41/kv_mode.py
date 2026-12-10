# SPDX-License-Identifier: Apache-2.0
"""Select the MegaAttn KV mode from model weight quantization.

When ``uses_int8_w8a8(vllm_config)`` is True, use direct integer reads:
SWA INT8/528B and ratio=2 compressed INT4/288B, regardless of NVFP4 switches.
非 INT8 权重默认保留 SWA 和压缩 KV 的 MXFP8/528B 编码；
只有显式启用 NVFP4 时才使用压缩 NVFP4/288B。
Device capability only validates gates; it neither selects the default KV
encoding nor reuses another model's quantization state.
"""

from __future__ import annotations

import vllm_sail.envs as ppu_envs
from vllm_sail.models.deepseek_v41.config import uses_int8_w8a8


def direct_int_kv_enabled(vllm_config) -> bool:
    """Only INT8 W8A8 weights use integer KV."""
    return uses_int8_w8a8(vllm_config)


def nvfp4_kv_enabled(vllm_config) -> bool:
    """Prioritize integer weights; retain NVFP4 switches and legacy aliases otherwise."""
    if direct_int_kv_enabled(vllm_config):
        return False
    if ppu_envs.is_set("VLLM_SAIL_PPU_KV_NVFP4"):
        return bool(ppu_envs.VLLM_SAIL_PPU_KV_NVFP4)
    return False
