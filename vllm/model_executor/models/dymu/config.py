# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Configuration classes for DyMU (Dynamic Merging and Virtual Unmerging).

DyMU is a training-free framework for dynamic visual token optimization
that reduces computational burden while maintaining performance.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Literal


@dataclass
class DyMUConfig:
    """
    Configuration for DyMU visual token optimization.

    DyMU uses two key components:
    1. Dynamic Token Merging (DToMe): Merges similar visual tokens based on
       image complexity, reducing token count dynamically.
    2. Virtual Token Unmerging (VTU): Reconstructs attention dynamics to
       maintain compatibility with pretrained LLM weights.

    Attributes:
        enabled: Whether DyMU optimization is enabled.
        r_total: Total number of tokens to remove across all layers.
                 Higher values mean more aggressive compression.
        r_schedule: How to distribute token removal across layers.
                   - "constant": Equal removal per layer
                   - "linear": More removal in early layers
                   - "reverse_linear": More removal in later layers
        merge_mode: Token merging strategy.
                   - "instance_level": Merge within each image independently
                   - "batch_level": Merge across batch for better statistics
        use_threshold: Use learned/computed thresholds for adaptive merging.
        thresholds: Pre-computed per-layer thresholds for merging decisions.
                   If None, uses r_total for fixed-ratio merging.
        max_r_per_instance_ratio: Maximum proportion of tokens to remove per
                                  image (e.g., 1.5 means up to 1.5x average).
        prop_attn: Use proportional attention (weight by merged token counts).
        class_token: Whether the model uses a class token (CLS).
        enable_vtu: Enable Virtual Token Unmerging for attention reconstruction.
        target_token_ratio: Target ratio of tokens to keep (e.g., 0.15 for 15%).
                           Overrides r_total if specified.
    """

    enabled: bool = True
    r_total: int = 0
    r_schedule: Literal["constant", "linear", "reverse_linear"] = "constant"
    merge_mode: Literal["instance_level", "batch_level"] = "batch_level"
    use_threshold: bool = True
    thresholds: Optional[List[float]] = None
    max_r_per_instance_ratio: Optional[float] = None
    prop_attn: bool = True
    class_token: bool = False  # Qwen3-VL doesn't use CLS token
    enable_vtu: bool = False  # VTU disabled by default (simpler method is faster)
    target_token_ratio: Optional[float] = None

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.target_token_ratio is not None:
            if not 0 < self.target_token_ratio <= 1.0:
                raise ValueError(
                    f"target_token_ratio must be in (0, 1], got {self.target_token_ratio}"
                )

        if self.r_schedule not in ("constant", "linear", "reverse_linear"):
            raise ValueError(
                f"r_schedule must be one of 'constant', 'linear', 'reverse_linear', "
                f"got {self.r_schedule}"
            )

        if self.merge_mode not in ("instance_level", "batch_level"):
            raise ValueError(
                f"merge_mode must be one of 'instance_level', 'batch_level', "
                f"got {self.merge_mode}"
            )

    @classmethod
    def for_qwen3_vl_4b(
        cls,
        target_token_ratio: float = 0.5,
        **kwargs
    ) -> "DyMUConfig":
        """
        Create optimized DyMU config for Qwen3-VL-4B model.

        Qwen3-VL-4B has:
        - Vision transformer with 32 blocks
        - Patch size 14, spatial merge size 2
        - No class token
        - RoPE position embeddings

        Args:
            target_token_ratio: Target ratio of visual tokens to keep (0.0-1.0).
                               Default 0.5 keeps 50% of tokens.
            **kwargs: Additional config overrides.

        Returns:
            DyMUConfig optimized for Qwen3-VL-4B.
        """
        # Qwen3-VL-4B vision config
        depth = 32

        # Estimate r_total based on target ratio
        # For a 384x384 image with patch_size=14 and merge_size=2:
        # grid = 384/14 = 27.4 -> rounded to 28 patches per side
        # After spatial merge: 28/2 = 14 patches per side -> 196 tokens
        # For videos, tokens per frame varies with resolution

        default_kwargs = {
            "enabled": True,
            "r_schedule": "constant",
            "merge_mode": "batch_level",
            "use_threshold": True,
            "prop_attn": True,
            "class_token": False,
            "enable_vtu": False,
            "target_token_ratio": target_token_ratio,
        }
        default_kwargs.update(kwargs)

        return cls(**default_kwargs)

    @classmethod
    def disabled(cls) -> "DyMUConfig":
        """Create a disabled DyMU config (no token merging)."""
        return cls(enabled=False, r_total=0)

    @classmethod
    def aggressive(cls, **kwargs) -> "DyMUConfig":
        """
        Create aggressive DyMU config keeping only ~15% of tokens.

        This matches the DyMU-low setting from the paper, achieving
        97.7% of baseline performance with only 15% of tokens.
        """
        return cls.for_qwen3_vl_4b(target_token_ratio=0.15, **kwargs)

    @classmethod
    def moderate(cls, **kwargs) -> "DyMUConfig":
        """
        Create moderate DyMU config keeping ~50% of tokens.

        Good balance between speed and quality for most use cases.
        """
        return cls.for_qwen3_vl_4b(target_token_ratio=0.5, **kwargs)

    @classmethod
    def conservative(cls, **kwargs) -> "DyMUConfig":
        """
        Create conservative DyMU config keeping ~75% of tokens.

        Minimal quality impact, good for quality-sensitive applications.
        """
        return cls.for_qwen3_vl_4b(target_token_ratio=0.75, **kwargs)

    def get_r_per_layer(self, num_layers: int, num_tokens: int) -> List[int]:
        """
        Calculate tokens to remove per layer.

        Args:
            num_layers: Number of transformer layers.
            num_tokens: Initial number of visual tokens.

        Returns:
            List of r values (tokens to remove) for each layer.
        """
        # Calculate total tokens to remove
        if self.target_token_ratio is not None:
            target_tokens = int(num_tokens * self.target_token_ratio)
            r_total = num_tokens - target_tokens
        else:
            r_total = self.r_total

        if r_total <= 0:
            return [0] * num_layers

        # Maximum removable per layer is half the current tokens
        # (bipartite matching constraint)
        r_total = min(r_total, num_tokens // 2 * num_layers)

        if self.r_schedule == "constant":
            base_r = r_total // num_layers
            remainder = r_total % num_layers
            rs = [base_r] * num_layers
            for i in range(remainder):
                rs[i] += 1
            return rs

        elif self.r_schedule == "linear":
            # More removal in early layers, tapering to zero
            r0 = (2 * r_total) // num_layers
            step = r0 / num_layers if num_layers > 0 else 0
            rs = []
            remaining = r_total
            for i in range(num_layers):
                r = min(int(r0 - i * step), remaining)
                r = max(r, 0)
                rs.append(r)
                remaining -= r
            # Distribute any remaining
            if remaining > 0:
                for i in range(min(remaining, num_layers)):
                    rs[i] += 1
            return rs

        elif self.r_schedule == "reverse_linear":
            # Less removal in early layers, more in later layers
            linear_rs = self.get_r_per_layer_with_schedule(
                num_layers, num_tokens, "linear"
            )
            return linear_rs[::-1]

        return [0] * num_layers

    def get_r_per_layer_with_schedule(
        self,
        num_layers: int,
        num_tokens: int,
        schedule: str
    ) -> List[int]:
        """Helper to get r values with a specific schedule."""
        original_schedule = self.r_schedule
        self.r_schedule = schedule
        result = self.get_r_per_layer(num_layers, num_tokens)
        self.r_schedule = original_schedule
        return result
