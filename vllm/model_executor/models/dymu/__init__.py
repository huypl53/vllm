# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
DyMU (Dynamic Merging and Virtual Unmerging) integration for vLLM.

This module provides dynamic visual token optimization for vision-language models,
implementing the DyMU algorithm for efficient inference without retraining.

Based on: "DyMU: Dynamic Merging and Virtual Unmerging for Efficient VLMs"
Paper: https://arxiv.org/abs/2504.17040

Usage:
------
1. Using the DyMU-enabled model class:

    from vllm.model_executor.models.dymu import (
        Qwen3VLForConditionalGenerationWithDyMU,
        DyMUConfig,
    )

    # With preset
    model = Qwen3VLForConditionalGenerationWithDyMU.from_pretrained_with_dymu(
        vllm_config=vllm_config,
        dymu_preset="moderate",  # or "aggressive", "conservative"
    )

    # Or with custom config
    config = DyMUConfig(target_token_ratio=0.3)
    model = Qwen3VLForConditionalGenerationWithDyMU(
        vllm_config=vllm_config,
        dymu_config=config,
    )

2. Applying DyMU to an existing model:

    from vllm.model_executor.models.dymu import apply_dymu_to_qwen3vl, DyMUConfig

    # After model is loaded
    apply_dymu_to_qwen3vl(model, DyMUConfig.aggressive())

3. Environment variable configuration (for production):

    Set VLLM_DYMU_TOKEN_RATIO=0.5 to enable DyMU with 50% token retention.
"""

from .config import DyMUConfig
from .token_merger import (
    DyMUTokenMerger,
    DyMUAttentionWrapper,
    bipartite_soft_matching,
    merge_wavg,
)
from .qwen3_vl_dymu import (
    Qwen3VLForConditionalGenerationWithDyMU,
    Qwen3_VisionTransformerWithDyMU,
    DyMUPostEncoderMerger,
    apply_dymu_to_qwen3vl,
)

__all__ = [
    # Configuration
    "DyMUConfig",
    # Token merging utilities
    "DyMUTokenMerger",
    "DyMUAttentionWrapper",
    "DyMUPostEncoderMerger",
    "bipartite_soft_matching",
    "merge_wavg",
    # Model classes
    "Qwen3VLForConditionalGenerationWithDyMU",
    "Qwen3_VisionTransformerWithDyMU",
    # Helper functions
    "apply_dymu_to_qwen3vl",
]
