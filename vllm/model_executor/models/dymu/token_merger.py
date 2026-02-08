# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Token merging implementation for DyMU.

This module implements the Dynamic Token Merging (DToMe) algorithm from the
DyMU paper. It provides bipartite soft matching for merging similar visual
tokens based on key similarity.

Based on: "DyMU: Dynamic Merging and Virtual Unmerging for Efficient VLMs"
Paper: https://arxiv.org/abs/2504.17040
"""

import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def do_nothing(x: torch.Tensor, mode: Optional[str] = None) -> torch.Tensor:
    """Identity function for when no merging should occur."""
    return x


def bipartite_soft_matching(
    metric: torch.Tensor,
    r: int,
    class_token: bool = False,
    distill_token: bool = False,
    specified_threshold: Optional[float] = None,
    max_r_per_instance: Optional[int] = None,
) -> Tuple[Callable, Callable]:
    """
    Bipartite soft matching for token merging.

    Applies Token Merging (ToMe) with a balanced matching set (50%, 50%).
    Tokens are split into two sets (even/odd indices), and the most similar
    pairs are merged based on key similarity.

    Args:
        metric: Token features for similarity computation. Shape: (B, N, C)
        r: Number of tokens to remove (max 50% of tokens).
        class_token: Whether there's a class token to protect from merging.
        distill_token: Whether there's a distillation token to protect.
        specified_threshold: Optional similarity threshold for adaptive merging.
                            Only merge pairs above this threshold.
        max_r_per_instance: Maximum tokens to remove per instance.

    Returns:
        Tuple of (merge_fn, unmerge_fn) functions.
    """
    protected = 0
    if class_token:
        protected += 1
    if distill_token:
        protected += 1

    # Can only reduce by maximum 50% of tokens (bipartite constraint)
    t = metric.shape[1]
    r = min(r, (t - protected) // 2)

    if r <= 0:
        return do_nothing, do_nothing

    with torch.no_grad():
        # Normalize metrics for cosine similarity
        metric = metric / metric.norm(dim=-1, keepdim=True)

        # Split into two sets for bipartite matching
        a, b = metric[..., ::2, :], metric[..., 1::2, :]

        # Compute similarity scores
        scores = a @ b.transpose(-1, -2)

        # Protect special tokens from being merged
        if class_token:
            scores[..., 0, :] = -math.inf
        if distill_token:
            scores[..., :, 0] = -math.inf

        # Find best matching pairs
        node_max, node_idx = scores.max(dim=-1)

        # Apply threshold-based adaptive merging
        if specified_threshold is not None:
            # Count pairs exceeding threshold
            merge_counts = (node_max > specified_threshold).sum(dim=-1)
            r_effective = int(merge_counts[0].item()) if metric.shape[0] == 1 else r
            r = min(r_effective, (t - protected) // 2)

            if r <= 0:
                return do_nothing, do_nothing

        if max_r_per_instance is not None:
            r = min(r, max_r_per_instance)

        # Sort by similarity to get top-r pairs for merging
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

        unm_idx = edge_idx[..., r:, :]  # Unmerged tokens
        src_idx = edge_idx[..., :r, :]  # Source tokens (to be merged)
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)  # Destination

        if class_token:
            # Ensure class token stays at the start
            unm_idx = unm_idx.sort(dim=1)[0]

    def merge(x: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        """
        Merge tokens from source to destination.

        Args:
            x: Token tensor to merge. Shape: (B, N, C)
            mode: Merge mode - "mean" or "sum"

        Returns:
            Merged tensor with reduced token count.
        """
        src, dst = x[..., ::2, :], x[..., 1::2, :]
        n, t1, c = src.shape

        # Gather unmerged and source tokens
        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src_tokens = src.gather(dim=-2, index=src_idx.expand(n, r, c))

        # Merge source tokens into destination using scatter_reduce
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src_tokens, reduce=mode)

        # Concatenate unmerged and merged destination tokens
        if distill_token:
            return torch.cat([unm[:, :1], dst[:, :1], unm[:, 1:], dst[:, 1:]], dim=1)
        else:
            return torch.cat([unm, dst], dim=1)

    def unmerge(x: torch.Tensor) -> torch.Tensor:
        """
        Unmerge tokens back to original positions.

        Args:
            x: Merged token tensor.

        Returns:
            Unmerged tensor with original token positions.
        """
        unm_len = unm_idx.shape[1]
        unm, dst = x[..., :unm_len, :], x[..., unm_len:, :]
        n, _, c = unm.shape

        # Reconstruct source tokens from destinations
        src = dst.gather(dim=-2, index=dst_idx.expand(n, r, c))

        # Create output tensor
        out = torch.zeros(n, metric.shape[1], c, device=x.device, dtype=x.dtype)

        # Place tokens back at original positions
        out[..., 1::2, :] = dst
        out.scatter_(dim=-2, index=(2 * unm_idx).expand(n, unm_len, c), src=unm)
        out.scatter_(dim=-2, index=(2 * src_idx).expand(n, r, c), src=src)

        return out

    return merge, unmerge


def merge_wavg(
    merge: Callable,
    x: torch.Tensor,
    size: Optional[torch.Tensor] = None,
    pos_tracking: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Apply merge function with weighted averaging based on token sizes.

    When tokens are merged, their representations are combined using a
    weighted average where the weight is the "size" (number of original
    tokens each merged token represents).

    Args:
        merge: Merge function from bipartite_soft_matching.
        x: Token tensor to merge. Shape: (B, N, C)
        size: Token size weights. Shape: (B, N, 1). If None, all sizes = 1.
        pos_tracking: Position tracking tensor for VTU. Shape: (B, N, N_orig)

    Returns:
        Tuple of (merged_x, new_sizes, merged_pos_tracking)
    """
    if size is None:
        size = torch.ones_like(x[..., 0, None])

    # Merge with size-weighted sum, then divide by new sizes
    x = merge(x * size, mode="sum")
    size = merge(size, mode="sum")
    x = x / size

    if pos_tracking is not None:
        pos_tracking = merge(pos_tracking, mode="sum")

    return x, size, pos_tracking


class DyMUTokenMerger(nn.Module):
    """
    DyMU Token Merger module for vision transformer blocks.

    This module can be integrated into vision transformer attention blocks
    to perform dynamic token merging after attention computation.

    The merger uses the key tensor from attention as a similarity metric
    to identify and merge similar tokens.

    Attributes:
        r: Base number of tokens to remove per block.
        merge_mode: "instance_level" or "batch_level" merging.
        prop_attn: Whether to use proportional attention weighting.
        class_token: Whether the model uses a class token.
        use_threshold: Whether to use adaptive thresholding.
        threshold: Learned/computed threshold for merging decisions.
    """

    def __init__(
        self,
        r: int = 0,
        merge_mode: str = "batch_level",
        prop_attn: bool = True,
        class_token: bool = False,
        use_threshold: bool = True,
        threshold: Optional[float] = None,
        max_r_per_instance_ratio: Optional[float] = None,
    ):
        super().__init__()
        self.r = r
        self.merge_mode = merge_mode
        self.prop_attn = prop_attn
        self.class_token = class_token
        self.use_threshold = use_threshold
        self.max_r_per_instance_ratio = max_r_per_instance_ratio

        # Token sizes for proportional attention
        self._size: Optional[torch.Tensor] = None

        # Threshold for adaptive merging
        if threshold is not None:
            self.register_buffer("threshold", torch.tensor(threshold))
        else:
            self.register_buffer("threshold", torch.tensor(1.0))

        self._threshold_count = 1.0

    def reset(self):
        """Reset merger state for new forward pass."""
        self._size = None

    @property
    def size(self) -> Optional[torch.Tensor]:
        """Get current token sizes for proportional attention."""
        return self._size

    @size.setter
    def size(self, value: Optional[torch.Tensor]):
        """Set token sizes."""
        self._size = value

    def forward(
        self,
        hidden_states: torch.Tensor,
        metric: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        pos_tracking: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Merge tokens based on similarity metric.

        Args:
            hidden_states: Token representations. Shape: (B, N, C)
            metric: Similarity metric (typically averaged keys). Shape: (B, N, D)
            padding_mask: Mask for padded tokens. Shape: (B, N)
            pos_tracking: Position tracking for VTU. Shape: (B, N, N_orig)

        Returns:
            Tuple of (merged_hidden_states, new_padding_mask, merged_pos_tracking)
        """
        if self.r <= 0:
            return hidden_states, padding_mask, pos_tracking

        # Determine threshold for adaptive merging
        if self.use_threshold and not self.training:
            specified_threshold = self.threshold.item()
        else:
            specified_threshold = None

        # Calculate max_r_per_instance if ratio is specified
        max_r_per_instance = None
        if self.max_r_per_instance_ratio is not None:
            max_r_per_instance = int(self.max_r_per_instance_ratio * self.r)

        # Perform bipartite matching
        merge, _ = bipartite_soft_matching(
            metric,
            self.r,
            class_token=self.class_token,
            distill_token=False,
            specified_threshold=specified_threshold,
            max_r_per_instance=max_r_per_instance,
        )

        # Apply weighted average merge
        hidden_states, self._size, pos_tracking = merge_wavg(
            merge,
            hidden_states,
            self._size,
            pos_tracking,
        )

        # Update padding mask if provided
        if padding_mask is not None:
            # Tokens that are merged should be marked as padding
            padding_mask = merge(padding_mask.unsqueeze(-1), mode="sum").squeeze(-1)
            padding_mask = (padding_mask > 0.5).float()

        return hidden_states, padding_mask, pos_tracking

    def update_threshold(self, batch_threshold: torch.Tensor):
        """
        Update threshold with running average.

        Called during threshold calibration to compute optimal thresholds
        from a batch of images.

        Args:
            batch_threshold: Threshold computed from current batch.
        """
        if batch_threshold is None:
            return

        with torch.no_grad():
            if torch.all(self.threshold == 1.0):
                self.threshold.copy_(batch_threshold)
            else:
                # Running average
                new_threshold = (
                    self.threshold * self._threshold_count + batch_threshold
                ) / (self._threshold_count + 1)
                self.threshold.copy_(new_threshold)
                self._threshold_count += 1


class DyMUAttentionWrapper:
    """
    Wrapper to add DyMU functionality to attention outputs.

    This wrapper can be applied to extract the metric (key tensor) from
    attention computation for use in token merging.
    """

    @staticmethod
    def extract_metric_from_keys(
        key: torch.Tensor,
        num_heads: int,
    ) -> torch.Tensor:
        """
        Extract merging metric from attention keys.

        The metric is computed as the mean of keys across attention heads,
        following the ToMe approach.

        Args:
            key: Key tensor. Shape: (B, N, num_heads, head_dim) or (B, num_heads, N, head_dim)
            num_heads: Number of attention heads.

        Returns:
            Metric tensor. Shape: (B, N, head_dim)
        """
        if key.dim() == 4:
            # Handle different tensor layouts
            if key.shape[1] == num_heads:
                # (B, num_heads, N, head_dim) -> (B, N, head_dim)
                metric = key.mean(dim=1)
            else:
                # (B, N, num_heads, head_dim) -> (B, N, head_dim)
                metric = key.mean(dim=2)
        else:
            # Assume already (B, N, D)
            metric = key

        return metric
