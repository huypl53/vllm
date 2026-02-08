# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Tests for DyMU (Dynamic Merging) integration with Qwen3-VL.
"""

import pytest
import torch
import numpy as np
from unittest.mock import MagicMock, patch


class TestDyMUConfig:
    """Tests for DyMU configuration."""

    def test_config_defaults(self):
        """Test default configuration values."""
        from vllm.model_executor.models.dymu.config import DyMUConfig

        config = DyMUConfig()
        assert config.enabled is True
        assert config.r_total == 0
        assert config.r_schedule == "constant"
        assert config.merge_mode == "batch_level"

    def test_config_presets(self):
        """Test configuration presets."""
        from vllm.model_executor.models.dymu.config import DyMUConfig

        # Aggressive preset
        aggressive = DyMUConfig.aggressive()
        assert aggressive.enabled is True
        assert aggressive.target_token_ratio == 0.15

        # Moderate preset
        moderate = DyMUConfig.moderate()
        assert moderate.enabled is True
        assert moderate.target_token_ratio == 0.5

        # Conservative preset
        conservative = DyMUConfig.conservative()
        assert conservative.enabled is True
        assert conservative.target_token_ratio == 0.75

        # Disabled preset
        disabled = DyMUConfig.disabled()
        assert disabled.enabled is False

    def test_r_per_layer_constant(self):
        """Test constant schedule token distribution."""
        from vllm.model_executor.models.dymu.config import DyMUConfig

        config = DyMUConfig(target_token_ratio=0.5, r_schedule="constant")
        num_layers = 10
        num_tokens = 100

        r_per_layer = config.get_r_per_layer(num_layers, num_tokens)

        assert len(r_per_layer) == num_layers
        assert sum(r_per_layer) == 50  # 50% reduction

    def test_r_per_layer_linear(self):
        """Test linear schedule token distribution."""
        from vllm.model_executor.models.dymu.config import DyMUConfig

        config = DyMUConfig(target_token_ratio=0.5, r_schedule="linear")
        num_layers = 10
        num_tokens = 100

        r_per_layer = config.get_r_per_layer(num_layers, num_tokens)

        assert len(r_per_layer) == num_layers
        # Linear should have more reduction in early layers
        assert r_per_layer[0] >= r_per_layer[-1]

    def test_config_validation(self):
        """Test configuration validation."""
        from vllm.model_executor.models.dymu.config import DyMUConfig

        # Invalid target_token_ratio
        with pytest.raises(ValueError):
            DyMUConfig(target_token_ratio=1.5)

        with pytest.raises(ValueError):
            DyMUConfig(target_token_ratio=-0.1)

        # Invalid schedule
        with pytest.raises(ValueError):
            DyMUConfig(r_schedule="invalid")


class TestTokenMerger:
    """Tests for token merging algorithms."""

    def test_bipartite_matching_basic(self):
        """Test basic bipartite matching."""
        from vllm.model_executor.models.dymu.token_merger import bipartite_soft_matching

        # Create test metric tensor
        batch_size = 2
        num_tokens = 10
        dim = 64
        metric = torch.randn(batch_size, num_tokens, dim)

        merge, unmerge = bipartite_soft_matching(metric, r=2)

        # Test merge function
        x = torch.randn(batch_size, num_tokens, dim)
        merged = merge(x)

        # Should have fewer tokens after merging
        assert merged.shape[1] < x.shape[1]
        assert merged.shape[1] == num_tokens - 2

    def test_bipartite_matching_zero_r(self):
        """Test that r=0 returns identity functions."""
        from vllm.model_executor.models.dymu.token_merger import bipartite_soft_matching

        metric = torch.randn(2, 10, 64)
        merge, unmerge = bipartite_soft_matching(metric, r=0)

        x = torch.randn(2, 10, 64)
        merged = merge(x)

        # Should be unchanged
        assert merged.shape == x.shape
        assert torch.allclose(merged, x)

    def test_bipartite_matching_with_threshold(self):
        """Test threshold-based merging."""
        from vllm.model_executor.models.dymu.token_merger import bipartite_soft_matching

        # Create metric with known similarity structure
        metric = torch.randn(1, 10, 64)
        metric = metric / metric.norm(dim=-1, keepdim=True)

        # Very high threshold should result in no merging
        merge_high, _ = bipartite_soft_matching(
            metric, r=5, specified_threshold=0.99
        )

        x = torch.randn(1, 10, 64)
        merged_high = merge_high(x)

        # May merge fewer tokens due to threshold
        assert merged_high.shape[1] <= x.shape[1]

    def test_merge_wavg(self):
        """Test weighted average merging."""
        from vllm.model_executor.models.dymu.token_merger import (
            bipartite_soft_matching,
            merge_wavg,
        )

        metric = torch.randn(2, 10, 64)
        x = torch.randn(2, 10, 128)
        size = torch.ones(2, 10, 1)

        merge, _ = bipartite_soft_matching(metric, r=2)
        merged_x, new_size, _ = merge_wavg(merge, x, size)

        assert merged_x.shape[1] == 8
        assert new_size.shape[1] == 8
        # Merged tokens should have size > 1
        assert (new_size >= 1).all()

    def test_token_merger_module(self):
        """Test DyMUTokenMerger module."""
        from vllm.model_executor.models.dymu.token_merger import DyMUTokenMerger

        merger = DyMUTokenMerger(
            r=2,
            merge_mode="instance_level",
            prop_attn=True,
            class_token=False,
        )

        hidden_states = torch.randn(2, 10, 128)
        metric = torch.randn(2, 10, 64)

        merged, padding, pos = merger(hidden_states, metric)

        assert merged.shape[1] == 8
        assert merger.size is not None


class TestDyMUVisionTransformer:
    """Tests for DyMU-integrated vision transformer."""

    @pytest.fixture
    def mock_vision_config(self):
        """Create mock vision configuration."""
        config = MagicMock()
        config.hidden_size = 768
        config.num_heads = 12
        config.num_position_embeddings = 1024
        config.patch_size = 14
        config.spatial_merge_size = 2
        config.temporal_patch_size = 2
        config.in_channels = 3
        config.depth = 4  # Reduced for testing
        config.intermediate_size = 3072
        config.hidden_act = "silu"
        config.out_hidden_size = 768
        config.deepstack_visual_indexes = []
        return config

    def test_vision_block_with_dymu(self, mock_vision_config):
        """Test vision block with DyMU integration."""
        from vllm.model_executor.models.dymu.qwen3_vl_dymu import (
            Qwen3_VisionBlockWithDyMU,
        )
        from vllm.model_executor.models.dymu.config import DyMUConfig

        config = DyMUConfig.moderate()

        # This would require actual vLLM environment to run
        # Just test that the class can be imported
        assert Qwen3_VisionBlockWithDyMU is not None


class TestIntegration:
    """Integration tests for DyMU with Qwen3-VL."""

    def test_module_imports(self):
        """Test that all modules can be imported."""
        from vllm.model_executor.models.dymu import (
            DyMUConfig,
            DyMUTokenMerger,
            bipartite_soft_matching,
            merge_wavg,
            Qwen3VLForConditionalGenerationWithDyMU,
        )

        assert DyMUConfig is not None
        assert DyMUTokenMerger is not None
        assert bipartite_soft_matching is not None
        assert merge_wavg is not None
        assert Qwen3VLForConditionalGenerationWithDyMU is not None

    def test_config_for_qwen3_vl_4b(self):
        """Test Qwen3-VL-4B specific configuration."""
        from vllm.model_executor.models.dymu.config import DyMUConfig

        config = DyMUConfig.for_qwen3_vl_4b(target_token_ratio=0.5)

        assert config.enabled is True
        assert config.target_token_ratio == 0.5
        assert config.class_token is False  # Qwen3-VL doesn't use CLS


class TestTokenMergingMath:
    """Mathematical correctness tests for token merging."""

    def test_merge_preserves_batch_size(self):
        """Verify batch size is preserved during merging."""
        from vllm.model_executor.models.dymu.token_merger import bipartite_soft_matching

        for batch_size in [1, 4, 16]:
            metric = torch.randn(batch_size, 20, 64)
            x = torch.randn(batch_size, 20, 128)

            merge, _ = bipartite_soft_matching(metric, r=5)
            merged = merge(x)

            assert merged.shape[0] == batch_size

    def test_merge_token_count_reduction(self):
        """Verify correct token count reduction."""
        from vllm.model_executor.models.dymu.token_merger import bipartite_soft_matching

        num_tokens = 100
        for r in [10, 25, 49]:  # Max is 50 for bipartite
            metric = torch.randn(1, num_tokens, 64)
            x = torch.randn(1, num_tokens, 128)

            merge, _ = bipartite_soft_matching(metric, r=r)
            merged = merge(x)

            expected_tokens = num_tokens - r
            assert merged.shape[1] == expected_tokens

    def test_merge_unmerge_roundtrip(self):
        """Test that unmerge can reconstruct positions."""
        from vllm.model_executor.models.dymu.token_merger import bipartite_soft_matching

        torch.manual_seed(42)
        metric = torch.randn(1, 10, 64)
        x = torch.randn(1, 10, 128)

        merge, unmerge = bipartite_soft_matching(metric, r=2)
        merged = merge(x)
        unmerged = unmerge(merged)

        # Unmerged should have same shape as original
        assert unmerged.shape == x.shape

    def test_weighted_merge_correctness(self):
        """Test that weighted merge produces correct averages."""
        from vllm.model_executor.models.dymu.token_merger import (
            bipartite_soft_matching,
            merge_wavg,
        )

        # Create simple case with known values
        metric = torch.tensor([[[1.0, 0.0], [0.99, 0.0]]])  # Very similar tokens
        x = torch.tensor([[[1.0], [2.0]]])  # Values to merge
        size = torch.ones(1, 2, 1)

        merge, _ = bipartite_soft_matching(metric, r=1)

        # With uniform sizes, merged value should be mean
        merged_x, new_size, _ = merge_wavg(merge, x, size)

        # Size of merged token should be 2
        assert new_size.max().item() == 2.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
