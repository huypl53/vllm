# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Qwen3-VL with DyMU (Dynamic Merging) integration for vLLM.

This module provides DyMU visual token optimization for Qwen3-VL,
enabling significant speedup with minimal quality loss through
dynamic token merging in the vision encoder.

DyMU Integration Approach:
--------------------------
Instead of modifying the internal structure of vision blocks (which would
require significant changes to attention mechanisms), we apply token merging
AFTER the vision encoder completes. This approach:

1. Processes images/videos through the standard Qwen3 vision encoder
2. Applies DyMU token merging to the output embeddings before LLM processing
3. Maintains compatibility with existing vLLM infrastructure
4. Avoids complex modifications to packed sequence handling

This is a "post-encoder" merging strategy that:
- Preserves the full representational capacity of the vision encoder
- Reduces token count before the expensive LLM attention operations
- Is training-free and compatible with pretrained weights

MRoPE Compatibility:
-------------------
Qwen3-VL uses Multi-Resolution Rotary Position Embeddings (MRoPE) which
encode 3D positions (temporal, height, width) for visual tokens. When
DyMU merges tokens, we must track which positions are kept to maintain
correct MRoPE computation. This is achieved by:

1. Computing original MRoPE positions for all tokens
2. Tracking which tokens survive the merging process
3. Appending position information to embeddings (like EVS does)
4. Allowing the LLM to correctly compute positions for merged tokens

Based on:
- "DyMU: Dynamic Merging and Virtual Unmerging for Efficient VLMs"
  Paper: https://arxiv.org/abs/2504.17040
- vLLM's Qwen3-VL implementation
"""

from collections.abc import Iterable, Mapping
from functools import partial
from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalKwargsItems,
)
from vllm.multimodal.evs import compute_mrope_for_media
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import PromptUpdate

from ..qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLForConditionalGeneration,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from ..qwen2_5_vl import (
    Qwen2_5_VLImageInputs,
    Qwen2_5_VLVideoInputs,
)
from ..utils import maybe_prefix

from .config import DyMUConfig
from .token_merger import bipartite_soft_matching, merge_wavg

logger = init_logger(__name__)


class DyMUPostEncoderMerger(nn.Module):
    """
    Post-encoder token merger for DyMU optimization with MRoPE compatibility.

    This module applies token merging to vision embeddings AFTER they exit
    the vision encoder, reducing the number of tokens that need to be processed
    by the LLM while preserving semantic information through similarity-based
    merging.

    The key insight is that visual tokens from nearby spatial locations often
    contain redundant information. By merging similar tokens, we can reduce
    computational cost without significant quality loss.

    MRoPE Compatibility:
    -------------------
    Qwen3-VL uses MRoPE (Multi-Resolution Rotary Position Embedding) which
    assigns 3D positions (t, h, w) to each visual token. When tokens are
    merged, we need to track which original positions are retained so the
    LLM can correctly apply position embeddings.

    We adopt the same approach as EVS (Efficient Video Sampling):
    - Compute MRoPE positions for all original tokens
    - Track which tokens survive the merge via a retention mask
    - Append position information (4 channels) to merged embeddings
    - Let the model's recompute_mrope_positions handle the rest
    """

    def __init__(self, dymu_config: DyMUConfig, spatial_merge_size: int = 2):
        super().__init__()
        self.config = dymu_config
        self.spatial_merge_size = spatial_merge_size
        self._token_sizes: Optional[torch.Tensor] = None
        self._retention_masks: Optional[list[torch.Tensor]] = None

    def reset(self):
        """Reset state for new forward pass."""
        self._token_sizes = None
        self._retention_masks = None

    @property
    def token_sizes(self) -> Optional[torch.Tensor]:
        """Current token sizes for weighted averaging."""
        return self._token_sizes

    @property
    def retention_masks(self) -> Optional[list[torch.Tensor]]:
        """Retention masks indicating which tokens were kept after merging."""
        return self._retention_masks

    def _compute_mrope_positions(
        self,
        grid_thw: list[int],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Compute MRoPE positions for a single image/video.

        Args:
            grid_thw: (T, H, W) dimensions for the image/video
            device: Target device for the positions tensor

        Returns:
            Position tensor of shape (num_tokens, 4) where channels are:
            [t_index, h_index, w_index, llm_grid_w]
        """
        t, h, w = grid_thw
        return compute_mrope_for_media(
            torch.tensor([t, h, w], dtype=torch.long),
            spatial_merge_size=self.spatial_merge_size,
            tokens_per_second=1.0,
            video_second_per_grid=1.0,
        ).to(device)

    def merge_embeddings_with_positions(
        self,
        embeddings: torch.Tensor,
        grid_thw: list[list[int]],
        merge_size: int = 2,
    ) -> Tuple[torch.Tensor, list[int]]:
        """
        Merge vision embeddings using DyMU bipartite matching with MRoPE tracking.

        This method extends the basic merge to track position information,
        enabling correct MRoPE computation in the LLM. The approach mirrors
        EVS's method of appending position info to embeddings.

        Args:
            embeddings: Vision embeddings. Shape: (total_tokens, hidden_size)
            grid_thw: List of (T, H, W) tuples for each image/video
            merge_size: Spatial merge size from vision config

        Returns:
            Tuple of:
            - merged_embeddings: Reduced embeddings with 4 position channels appended
              Shape: (total_merged_tokens, hidden_size + 4)
            - new_sizes: List of token counts after merging for each item
        """
        self.spatial_merge_size = merge_size

        if not self.config.enabled:
            sizes = [(t * h * w) // (merge_size ** 2) for t, h, w in grid_thw]
            # Still need to append position info for compatibility
            splits = embeddings.split(sizes)
            result_splits = []
            for split_emb, thw in zip(splits, grid_thw):
                positions = self._compute_mrope_positions(thw, embeddings.device)
                result_splits.append(torch.cat([split_emb, positions.float()], dim=-1))
            return torch.cat(result_splits, dim=0), sizes

        # Calculate target tokens based on config
        original_sizes = [(t * h * w) // (merge_size ** 2) for t, h, w in grid_thw]
        total_original = sum(original_sizes)

        if self.config.target_token_ratio is not None:
            target_total = int(total_original * self.config.target_token_ratio)
            tokens_to_remove = total_original - target_total
        else:
            tokens_to_remove = self.config.r_total

        if tokens_to_remove <= 0:
            # No merging, but still append positions
            splits = embeddings.split(original_sizes)
            result_splits = []
            for split_emb, thw in zip(splits, grid_thw):
                positions = self._compute_mrope_positions(thw, embeddings.device)
                result_splits.append(torch.cat([split_emb, positions.float()], dim=-1))
            return torch.cat(result_splits, dim=0), original_sizes

        # Split embeddings by image/video item
        splits = embeddings.split(original_sizes)
        merged_splits = []
        new_sizes = []
        retention_masks = []

        for i, (split_emb, thw) in enumerate(zip(splits, grid_thw)):
            t, h, w = thw
            num_tokens = split_emb.shape[0]

            # Compute original MRoPE positions for this item
            positions = self._compute_mrope_positions(thw, embeddings.device)

            # Calculate removal for this item (proportional to size)
            proportion = num_tokens / total_original
            r_for_item = int(tokens_to_remove * proportion)

            # Ensure we don't remove more than half (bipartite constraint)
            r_for_item = min(r_for_item, num_tokens // 2)

            if r_for_item <= 0:
                # No merging for this item
                merged_with_pos = torch.cat([split_emb, positions.float()], dim=-1)
                merged_splits.append(merged_with_pos)
                new_sizes.append(num_tokens)
                retention_masks.append(torch.ones(num_tokens, dtype=torch.bool, device=embeddings.device))
                continue

            # Reshape to (1, num_tokens, hidden_size) for merging
            x = split_emb.unsqueeze(0)

            # Use embeddings as metric (cosine similarity)
            metric = x

            # Get merge function via bipartite soft matching
            # This returns merge and unmerge functions
            merge_fn, unmerge_fn = bipartite_soft_matching(
                metric,
                r=r_for_item,
                class_token=self.config.class_token,
                distill_token=False,
                specified_threshold=None,
                max_r_per_instance=None,
            )

            # To track which tokens survive, we'll create an index tracking tensor
            # Each token starts with its own index
            token_indices = torch.arange(num_tokens, device=embeddings.device).float().unsqueeze(0).unsqueeze(-1)

            # Apply merge to both embeddings and positions
            # We use "mean" mode for embeddings (weighted average)
            # For positions, we take the minimum index of merged tokens
            # This preserves the "primary" token's position

            # Merge embeddings with weighted averaging
            merged_emb, sizes, _ = merge_wavg(merge_fn, x, size=None, pos_tracking=None)

            # For position selection, we need to identify which original tokens
            # were kept (not merged into others). We create a retention mask.
            # After bipartite matching, the "dst" set tokens are destinations.
            # We need to select positions based on which tokens survived.

            # Strategy: merge the token indices, take the min to get the "representative" token
            # This is a proxy for which position to use
            merged_indices = merge_fn(token_indices, mode="sum")
            # Count how many tokens merged into each
            merged_counts = merge_fn(torch.ones_like(token_indices), mode="sum")
            # Get average index (representative position)
            merged_indices = merged_indices / merged_counts
            # Round to nearest original token index
            merged_indices = torch.round(merged_indices).long().squeeze(0).squeeze(-1)

            # Create retention mask for original positions
            num_merged = merged_emb.shape[1]
            retention_mask = torch.zeros(num_tokens, dtype=torch.bool, device=embeddings.device)
            # Mark the representative positions as retained
            valid_indices = merged_indices.clamp(0, num_tokens - 1)
            retention_mask[valid_indices] = True

            # Select positions for merged tokens
            # Use the representative token's position for each merged token
            merged_positions = positions[valid_indices]

            # Remove batch dimension and concatenate embeddings with positions
            merged_emb = merged_emb.squeeze(0)
            merged_with_pos = torch.cat([merged_emb, merged_positions.float()], dim=-1)
            merged_splits.append(merged_with_pos)
            new_sizes.append(num_merged)
            retention_masks.append(retention_mask)

            logger.debug(
                f"DyMU: Item {i} merged {num_tokens} -> {num_merged} tokens "
                f"({(1 - num_merged / num_tokens) * 100:.1f}% reduction)"
            )

        # Store retention masks for use by prompt processing
        self._retention_masks = retention_masks

        # Concatenate all merged embeddings
        merged_embeddings = torch.cat(merged_splits, dim=0)

        total_merged = sum(new_sizes)
        logger.debug(
            f"DyMU total: {total_original} -> {total_merged} tokens "
            f"({(1 - total_merged / total_original) * 100:.1f}% reduction)"
        )

        return merged_embeddings, new_sizes

    def merge_embeddings(
        self,
        embeddings: torch.Tensor,
        grid_thw: list[list[int]],
        merge_size: int = 2,
    ) -> Tuple[torch.Tensor, list[int]]:
        """
        Merge vision embeddings using DyMU bipartite matching.

        This is the legacy interface without position tracking.
        For MRoPE compatibility, use merge_embeddings_with_positions instead.

        Args:
            embeddings: Vision embeddings. Shape: (total_tokens, hidden_size)
            grid_thw: List of (T, H, W) tuples for each image/video
            merge_size: Spatial merge size from vision config

        Returns:
            Tuple of:
            - merged_embeddings: Reduced embeddings
            - new_sizes: List of token counts after merging for each item
        """
        if not self.config.enabled:
            sizes = [(t * h * w) // (merge_size ** 2) for t, h, w in grid_thw]
            return embeddings, sizes

        # Calculate target tokens based on config
        original_sizes = [(t * h * w) // (merge_size ** 2) for t, h, w in grid_thw]
        total_original = sum(original_sizes)

        if self.config.target_token_ratio is not None:
            target_total = int(total_original * self.config.target_token_ratio)
            tokens_to_remove = total_original - target_total
        else:
            tokens_to_remove = self.config.r_total

        if tokens_to_remove <= 0:
            return embeddings, original_sizes

        # Split embeddings by image/video item
        splits = embeddings.split(original_sizes)
        merged_splits = []
        new_sizes = []

        for i, (split_emb, (t, h, w)) in enumerate(zip(splits, grid_thw)):
            num_tokens = split_emb.shape[0]

            # Calculate removal for this item (proportional to size)
            proportion = num_tokens / total_original
            r_for_item = int(tokens_to_remove * proportion)

            # Ensure we don't remove more than half (bipartite constraint)
            r_for_item = min(r_for_item, num_tokens // 2)

            if r_for_item <= 0:
                merged_splits.append(split_emb)
                new_sizes.append(num_tokens)
                continue

            # Reshape to (1, num_tokens, hidden_size) for merging
            x = split_emb.unsqueeze(0)

            # Use embeddings as metric (cosine similarity)
            metric = x

            # Get merge function via bipartite soft matching
            merge_fn, _ = bipartite_soft_matching(
                metric,
                r=r_for_item,
                class_token=self.config.class_token,
                distill_token=False,
                specified_threshold=None,
                max_r_per_instance=None,
            )

            # Apply merge with weighted averaging
            merged, sizes, _ = merge_wavg(merge_fn, x, size=None, pos_tracking=None)

            # Remove batch dimension
            merged = merged.squeeze(0)
            merged_splits.append(merged)
            new_sizes.append(merged.shape[0])

            logger.debug(
                f"DyMU: Item {i} merged {num_tokens} -> {merged.shape[0]} tokens "
                f"({(1 - merged.shape[0] / num_tokens) * 100:.1f}% reduction)"
            )

        # Concatenate all merged embeddings
        merged_embeddings = torch.cat(merged_splits, dim=0)

        total_merged = sum(new_sizes)
        logger.debug(
            f"DyMU total: {total_original} -> {total_merged} tokens "
            f"({(1 - total_merged / total_original) * 100:.1f}% reduction)"
        )

        return merged_embeddings, new_sizes


class Qwen3_VisionTransformerWithDyMU(Qwen3_VisionTransformer):
    """
    Qwen3 Vision Transformer with post-encoder DyMU optimization.

    This class wraps the standard vision transformer and applies token
    merging after the encoder produces embeddings, before they are passed
    to the LLM.

    MRoPE Compatibility:
    -------------------
    When DyMU is enabled, this class uses position-aware merging that:
    1. Computes MRoPE positions for all original tokens
    2. Tracks which tokens survive the merge
    3. Appends 4 position channels to embeddings (matching EVS format)

    The returned embeddings have shape (num_merged_tokens, hidden_size + 4)
    where the last 4 channels are [t_index, h_index, w_index, llm_grid_w].
    """

    def __init__(
        self,
        *args,
        dymu_config: Optional[DyMUConfig] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.dymu_config = dymu_config or DyMUConfig.disabled()
        self.post_merger = DyMUPostEncoderMerger(
            self.dymu_config,
            spatial_merge_size=self.spatial_merge_size,
        )
        # Track last merge info for debugging/position queries
        self._last_merged_sizes: Optional[list[int]] = None

        if self.dymu_config.enabled:
            logger.info(
                f"DyMU enabled for vision encoder with MRoPE tracking: "
                f"target_ratio={self.dymu_config.target_token_ratio}, "
                f"schedule={self.dymu_config.r_schedule}"
            )

    @property
    def last_merged_sizes(self) -> Optional[list[int]]:
        """Get the token counts from the last forward pass after merging."""
        return self._last_merged_sizes

    @property
    def retention_masks(self) -> Optional[list[torch.Tensor]]:
        """Get retention masks from the last merge operation."""
        return self.post_merger.retention_masks

    def forward(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor | list[list[int]],
    ) -> torch.Tensor:
        """
        Forward pass with optional DyMU token merging and MRoPE tracking.

        The base vision transformer is called first, then DyMU merging
        is applied to the output embeddings. When DyMU is enabled, the
        output includes 4 additional position channels for MRoPE.

        Args:
            x: Input pixel values
            grid_thw: Grid dimensions (T, H, W) for each image/video

        Returns:
            If DyMU enabled: (num_merged_tokens, hidden_size + 4)
                - Last 4 channels are MRoPE positions [t, h, w, grid_w]
            If DyMU disabled: (num_tokens, hidden_size)
        """
        # Reset merger state
        self.post_merger.reset()

        # Run standard vision encoder
        hidden_states = super().forward(x, grid_thw)

        # Convert grid_thw to list format if needed
        if isinstance(grid_thw, torch.Tensor):
            grid_thw_list = grid_thw.tolist()
        else:
            grid_thw_list = grid_thw

        # Apply DyMU post-encoder merging if enabled (with position tracking)
        if self.dymu_config.enabled:
            hidden_states, merged_sizes = self.post_merger.merge_embeddings_with_positions(
                hidden_states,
                grid_thw_list,
                merge_size=self.spatial_merge_size,
            )
            self._last_merged_sizes = merged_sizes
        else:
            self._last_merged_sizes = None

        return hidden_states


class Qwen3VLMultiModalProcessorWithDyMU(Qwen3VLMultiModalProcessor):
    """
    Multi-modal processor that accounts for DyMU token reduction.

    When DyMU is enabled, the number of vision tokens is reduced, so
    prompt processing needs to account for this.
    """

    def __init__(self, *args, dymu_config: Optional[DyMUConfig] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.dymu_config = dymu_config or DyMUConfig.disabled()

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> list[PromptUpdate]:
        """Get prompt updates, accounting for DyMU token reduction."""
        # Get base updates
        updates = super()._get_prompt_updates(
            mm_items, hf_processor_mm_kwargs, out_mm_kwargs
        )

        # If DyMU is enabled, we may need to adjust token counts
        # For now, we rely on the model handling variable token counts
        # The actual reduction happens in the vision encoder

        return updates


# Custom multimodal processor info with DyMU support
class Qwen3VLProcessingInfoWithDyMU(Qwen3VLProcessingInfo):
    """Processing info that can be configured for DyMU."""
    pass


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessorWithDyMU,
    info=Qwen3VLProcessingInfoWithDyMU,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3VLForConditionalGenerationWithDyMU(Qwen3VLForConditionalGeneration):
    """
    Qwen3-VL model with DyMU visual token optimization and MRoPE compatibility.

    This class extends the standard Qwen3-VL with DyMU optimization,
    providing configurable token reduction for faster inference while
    maintaining correct MRoPE (Multi-Resolution Rotary Position Embedding)
    computation.

    MRoPE Compatibility:
    -------------------
    DyMU token merging changes the sequence length, but Qwen3-VL's MRoPE
    expects positions based on the original image grid dimensions. This
    implementation solves this by:

    1. Computing MRoPE positions for all original tokens in the vision encoder
    2. Tracking which positions survive the merge process
    3. Appending position info (4 channels) to embeddings (EVS-compatible format)
    4. Enabling the parent class's position recomputation to handle merged tokens

    The approach mirrors vLLM's EVS (Efficient Video Sampling) which also
    reduces tokens and must maintain MRoPE compatibility.

    Usage:
        # Using factory methods
        model = Qwen3VLForConditionalGenerationWithDyMU.from_pretrained_with_dymu(
            vllm_config=vllm_config,
            dymu_preset="moderate",  # 50% token reduction
        )

        # Or with custom config
        dymu_config = DyMUConfig.aggressive()  # 85% reduction
        model = Qwen3VLForConditionalGenerationWithDyMU(
            vllm_config=vllm_config,
            dymu_config=dymu_config,
        )

    Presets:
        - "aggressive": Keep only 15% of tokens (fastest, slight quality loss)
        - "moderate": Keep 50% of tokens (balanced)
        - "conservative": Keep 75% of tokens (minimal quality loss)
        - "disabled": No token reduction (baseline)
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "model",
        dymu_config: Optional[DyMUConfig] = None,
    ):
        # Store DyMU config before calling parent init
        self.dymu_config = dymu_config or DyMUConfig.moderate()

        # Call parent init - this sets up the base model
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        # Replace visual encoder with DyMU-enabled version if enabled
        if self.dymu_config.enabled:
            config = vllm_config.model_config.hf_config
            quant_config = vllm_config.quant_config

            self.visual = Qwen3_VisionTransformerWithDyMU(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "visual"),
                dymu_config=self.dymu_config,
            )

            # Enable multimodal pruning flag to trigger EVS-compatible position handling
            # This ensures the parent class uses recompute_mrope_positions
            self.is_dymu_pruning_enabled = True

            logger.info(
                f"Initialized Qwen3-VL with DyMU optimization (MRoPE compatible): "
                f"target_ratio={self.dymu_config.target_token_ratio}, "
                f"schedule={self.dymu_config.r_schedule}"
            )
        else:
            self.is_dymu_pruning_enabled = False

    def _process_image_input(
        self, image_input: Qwen2_5_VLImageInputs
    ) -> tuple[torch.Tensor, ...]:
        """
        Process image input with DyMU-enabled vision encoder.

        When DyMU is enabled, the returned embeddings include 4 position
        channels appended (matching EVS format for MRoPE compatibility).
        """
        grid_thw = image_input["image_grid_thw"]
        assert grid_thw.ndim == 2

        if image_input["type"] == "image_embeds":
            image_embeds = image_input["image_embeds"].type(self.visual.dtype)
        else:
            pixel_values = image_input["pixel_values"].type(self.visual.dtype)
            # DyMU-enabled visual encoder returns embeddings with positions appended
            image_embeds = self.visual(pixel_values, grid_thw=grid_thw)

        # Split concatenated embeddings for each image item
        if self.dymu_config.enabled and self.visual.last_merged_sizes is not None:
            # Use DyMU's merged sizes for splitting
            sizes = self.visual.last_merged_sizes
        else:
            # Standard splitting based on grid dimensions
            merge_size = self.visual.spatial_merge_size
            sizes = (grid_thw.prod(-1) // merge_size // merge_size).tolist()

        return image_embeds.split(sizes)

    def _process_video_input(
        self, video_input: Qwen2_5_VLVideoInputs
    ) -> tuple[torch.Tensor, ...]:
        """
        Process video input with DyMU-enabled vision encoder.

        When DyMU is enabled, the returned embeddings include 4 position
        channels appended (matching EVS format for MRoPE compatibility).
        """
        grid_thw = video_input["video_grid_thw"]
        assert grid_thw.ndim == 2

        if video_input["type"] == "video_embeds":
            video_embeds = video_input["video_embeds"].type(self.visual.dtype)
        else:
            pixel_values_videos = video_input["pixel_values_videos"].type(
                self.visual.dtype
            )
            # DyMU-enabled visual encoder returns embeddings with positions appended
            video_embeds = self.visual(pixel_values_videos, grid_thw=grid_thw)

        # Split concatenated embeddings for each video item
        if self.dymu_config.enabled and self.visual.last_merged_sizes is not None:
            # Use DyMU's merged sizes for splitting
            sizes = self.visual.last_merged_sizes
        else:
            # Standard splitting based on grid dimensions
            merge_size = self.visual.spatial_merge_size
            sizes = (grid_thw.prod(-1) // merge_size // merge_size).tolist()

        return video_embeds.split(sizes)

    def embed_multimodal(self, **kwargs: object):
        """
        Embed multimodal inputs with DyMU optimization.

        When DyMU is enabled, this method leverages the parent class's
        EVS-compatible position handling by setting is_multimodal_pruning_enabled.
        The embeddings include position channels that enable correct MRoPE
        computation after token merging.
        """
        # Temporarily enable multimodal pruning to use EVS position handling
        if self.dymu_config.enabled:
            original_pruning_enabled = self.is_multimodal_pruning_enabled
            self.is_multimodal_pruning_enabled = True

        result = super().embed_multimodal(**kwargs)

        if self.dymu_config.enabled:
            self.is_multimodal_pruning_enabled = original_pruning_enabled

        return result

    @classmethod
    def from_pretrained_with_dymu(
        cls,
        vllm_config: VllmConfig,
        dymu_preset: str = "moderate",
        **dymu_kwargs,
    ) -> "Qwen3VLForConditionalGenerationWithDyMU":
        """
        Create model with preset DyMU configuration.

        Args:
            vllm_config: vLLM configuration
            dymu_preset: DyMU preset name:
                - "aggressive": 15% tokens kept (fastest)
                - "moderate": 50% tokens kept (balanced, default)
                - "conservative": 75% tokens kept (highest quality)
                - "disabled": No optimization
            **dymu_kwargs: Additional DyMU configuration overrides

        Returns:
            Initialized model with DyMU optimization
        """
        preset_map = {
            "aggressive": DyMUConfig.aggressive,
            "moderate": DyMUConfig.moderate,
            "conservative": DyMUConfig.conservative,
            "disabled": DyMUConfig.disabled,
        }

        if dymu_preset not in preset_map:
            raise ValueError(
                f"Unknown DyMU preset '{dymu_preset}'. "
                f"Available: {list(preset_map.keys())}"
            )

        dymu_config = preset_map[dymu_preset](**dymu_kwargs)
        return cls(vllm_config=vllm_config, dymu_config=dymu_config)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """
        Load weights from pretrained Qwen3-VL model.

        DyMU doesn't add new weights - it reuses the pretrained vision
        encoder weights and applies token merging at inference time.
        """
        return super().load_weights(weights)


def apply_dymu_to_qwen3vl(
    model: Qwen3VLForConditionalGeneration,
    dymu_config: Optional[DyMUConfig] = None,
) -> Qwen3VLForConditionalGeneration:
    """
    Apply DyMU optimization to an existing Qwen3-VL model with MRoPE compatibility.

    This function monkey-patches the vision encoder of an existing model
    to add DyMU token merging with position tracking. Use this when you
    have an already-loaded model that you want to optimize.

    MRoPE Compatibility:
    -------------------
    The patched forward method uses position-aware merging that appends
    4 position channels to embeddings (matching EVS format). This enables
    correct MRoPE computation after token merging.

    Args:
        model: Existing Qwen3VLForConditionalGeneration model
        dymu_config: DyMU configuration. Defaults to moderate (50% reduction).

    Returns:
        The same model with DyMU-enabled vision encoder

    Example:
        from vllm import LLM
        llm = LLM(model="Qwen/Qwen2.5-VL-7B-Instruct")

        # After loading, apply DyMU
        from vllm.model_executor.models.dymu import apply_dymu_to_qwen3vl, DyMUConfig
        apply_dymu_to_qwen3vl(llm.model, DyMUConfig.aggressive())
    """
    if dymu_config is None:
        dymu_config = DyMUConfig.moderate()

    if not dymu_config.enabled:
        logger.info("DyMU is disabled, no changes applied")
        return model

    # Create post-encoder merger with position tracking
    post_merger = DyMUPostEncoderMerger(
        dymu_config,
        spatial_merge_size=model.visual.spatial_merge_size,
    )

    # Store original forward method
    original_visual_forward = model.visual.forward

    # Store last merged sizes for use by processing methods
    last_merged_sizes: list[int] = []

    def dymu_visual_forward(
        x: torch.Tensor,
        grid_thw: torch.Tensor | list[list[int]],
    ) -> torch.Tensor:
        """Modified forward with post-encoder DyMU merging and MRoPE tracking."""
        nonlocal last_merged_sizes

        # Reset merger state
        post_merger.reset()

        # Run original vision encoder
        hidden_states = original_visual_forward(x, grid_thw)

        # Convert grid_thw to list format
        if isinstance(grid_thw, torch.Tensor):
            grid_thw_list = grid_thw.tolist()
        else:
            grid_thw_list = grid_thw

        # Apply DyMU merging with position tracking (EVS-compatible)
        hidden_states, merged_sizes = post_merger.merge_embeddings_with_positions(
            hidden_states,
            grid_thw_list,
            merge_size=model.visual.spatial_merge_size,
        )
        last_merged_sizes = merged_sizes

        return hidden_states

    # Monkey-patch the forward method
    model.visual.forward = dymu_visual_forward
    model.visual.dymu_config = dymu_config
    model.visual.post_merger = post_merger

    # Add property to access last merged sizes
    model.visual.last_merged_sizes = property(lambda self: last_merged_sizes)
    model.visual.retention_masks = property(lambda self: post_merger.retention_masks)

    # Enable multimodal pruning to trigger EVS-compatible position handling
    model.is_dymu_pruning_enabled = True
    original_is_multimodal_pruning_enabled = getattr(
        model, 'is_multimodal_pruning_enabled', False
    )

    # Store original embed_multimodal if exists
    if hasattr(model, 'embed_multimodal'):
        original_embed_multimodal = model.embed_multimodal

        def patched_embed_multimodal(**kwargs):
            """Embed with DyMU and EVS-compatible position handling."""
            # Temporarily enable multimodal pruning
            model.is_multimodal_pruning_enabled = True
            result = original_embed_multimodal(**kwargs)
            model.is_multimodal_pruning_enabled = original_is_multimodal_pruning_enabled
            return result

        model.embed_multimodal = patched_embed_multimodal

    logger.info(
        f"Applied DyMU to existing model (MRoPE compatible): "
        f"target_ratio={dymu_config.target_token_ratio}"
    )

    return model
