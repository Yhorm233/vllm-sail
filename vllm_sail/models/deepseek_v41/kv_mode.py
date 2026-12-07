# SPDX-License-Identifier: Apache-2.0
"""Select the MegaAttn KV mode from model weight quantization.

When ``uses_int8_w8a8(vllm_config)`` is True, use direct integer reads:
SWA INT8/528B and ratio=2 compressed INT4/288B, regardless of NVFP4 switches.
Otherwise retain SWA MXFP8/528B with compressed NVFP4/288B by default,
or compressed MXFP8/528B when NVFP4 is explicitly disabled.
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
    return True
