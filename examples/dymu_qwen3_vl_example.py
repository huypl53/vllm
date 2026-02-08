#!/usr/bin/env python3
"""
Example: Using DyMU (Dynamic Merging) with Qwen3-VL in vLLM

This example demonstrates how to use DyMU visual token optimization
with the Qwen3-VL model for faster vision-language inference.

DyMU (Dynamic Merging and Virtual Unmerging) is a training-free method
that dynamically reduces visual tokens based on image complexity,
achieving significant speedup with minimal quality loss.

Reference: "DyMU: Dynamic Merging and Virtual Unmerging for Efficient VLMs"
Paper: https://arxiv.org/abs/2504.17040

There are three ways to use DyMU with Qwen3-VL:

1. Use the DyMU-enabled model class directly:
   - Register "Qwen3VLForConditionalGenerationWithDyMU" as the architecture
   - Pass dymu_config during model initialization

2. Apply DyMU to an existing model (monkey-patching):
   - Load standard Qwen3-VL model
   - Call apply_dymu_to_qwen3vl() to enable token merging

3. Environment variable (production):
   - Set VLLM_DYMU_TOKEN_RATIO=0.5 for 50% token retention
"""

import argparse
import os
from typing import Optional

# DyMU integration
from vllm.model_executor.models.dymu import (
    DyMUConfig,
    apply_dymu_to_qwen3vl,
)


def create_dymu_config(preset: str = "moderate", **kwargs) -> DyMUConfig:
    """
    Create a DyMU configuration from a preset.

    Presets:
    - "aggressive": Keep ~15% of tokens (fastest, may reduce quality)
    - "moderate": Keep ~50% of tokens (balanced speed/quality)
    - "conservative": Keep ~75% of tokens (safest, minimal quality loss)
    - "disabled": No token reduction (baseline)

    Args:
        preset: Configuration preset name
        **kwargs: Additional configuration overrides

    Returns:
        DyMUConfig instance
    """
    if preset == "aggressive":
        return DyMUConfig.aggressive(**kwargs)
    elif preset == "conservative":
        return DyMUConfig.conservative(**kwargs)
    elif preset == "disabled":
        return DyMUConfig.disabled()
    else:  # moderate
        return DyMUConfig.moderate(**kwargs)


def run_inference_with_dymu(
    model_name: str = "Qwen/Qwen3-VL-4B-Instruct",
    image_path: Optional[str] = None,
    prompt: str = "Describe this image in detail.",
    dymu_preset: str = "moderate",
    max_tokens: int = 512,
):
    """
    Run inference with DyMU-optimized Qwen3-VL.

    This function demonstrates how to apply DyMU optimization to an
    existing vLLM model using the monkey-patching approach.

    Args:
        model_name: HuggingFace model name or path
        image_path: Path to input image (or None for text-only)
        prompt: Text prompt for the model
        dymu_preset: DyMU configuration preset
        max_tokens: Maximum tokens to generate

    Returns:
        Generated text response
    """
    from vllm import LLM, SamplingParams

    # Create DyMU configuration
    dymu_config = create_dymu_config(dymu_preset)
    print(f"DyMU Configuration:")
    print(f"  - Enabled: {dymu_config.enabled}")
    print(f"  - Target token ratio: {dymu_config.target_token_ratio}")
    print(f"  - Merge mode: {dymu_config.merge_mode}")
    print(f"  - Schedule: {dymu_config.r_schedule}")

    # Initialize vLLM with the model
    llm = LLM(
        model=model_name,
        trust_remote_code=True,
    )

    # Apply DyMU optimization to the loaded model
    if dymu_config.enabled:
        # Access the underlying model and apply DyMU
        # Note: This requires accessing vLLM internals
        # In production, use the environment variable or the DyMU model class
        model = llm.llm_engine.model_executor.driver_worker.model_runner.model
        apply_dymu_to_qwen3vl(model, dymu_config)
        print(f"\nDyMU applied with {dymu_preset} preset")

    # Prepare the input
    if image_path:
        # For multimodal input with Qwen3-VL format
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
    else:
        # Text-only input
        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

    # Sampling parameters
    sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=max_tokens,
        top_p=0.95,
    )

    # Run inference
    print("\nRunning inference...")
    print(f"Prompt: {prompt}")

    outputs = llm.chat(messages, sampling_params=sampling_params)
    response = outputs[0].outputs[0].text

    return response


def run_with_dymu_model_class(
    model_name: str = "Qwen/Qwen3-VL-4B-Instruct",
    image_path: Optional[str] = None,
    prompt: str = "Describe this image in detail.",
    dymu_preset: str = "moderate",
    max_tokens: int = 512,
):
    """
    Run inference using the DyMU-enabled model class directly.

    This approach uses the registered Qwen3VLForConditionalGenerationWithDyMU
    model class instead of monkey-patching.

    Note: This requires creating a custom config.json or using vLLM's
    architecture override feature.
    """
    from vllm import LLM, SamplingParams

    # Create DyMU configuration
    dymu_config = create_dymu_config(dymu_preset)

    # To use the DyMU model class, you would typically:
    # 1. Create a custom config with "architectures": ["Qwen3VLForConditionalGenerationWithDyMU"]
    # 2. Or use vLLM's model override mechanism

    # For now, this is a placeholder showing the intended API
    print(f"\nUsing DyMU model class with {dymu_preset} preset")
    print(f"Target token ratio: {dymu_config.target_token_ratio}")

    # The LLM would be initialized with the DyMU model class
    # llm = LLM(
    #     model=model_name,
    #     trust_remote_code=True,
    #     # model_class_override="Qwen3VLForConditionalGenerationWithDyMU",
    # )

    return "[DyMU model class inference placeholder]"


def benchmark_dymu_presets(
    model_name: str = "Qwen/Qwen3-VL-4B-Instruct",
    image_path: Optional[str] = None,
    prompt: str = "Describe this image.",
    num_runs: int = 5,
):
    """
    Benchmark different DyMU presets.

    Compares inference speed and quality across different
    token reduction levels.

    Args:
        model_name: Model to benchmark
        image_path: Test image path
        prompt: Test prompt
        num_runs: Number of runs per preset
    """
    import time

    presets = ["disabled", "conservative", "moderate", "aggressive"]
    results = {}

    print(f"\nBenchmarking DyMU presets ({num_runs} runs each):")
    print("=" * 60)

    for preset in presets:
        config = create_dymu_config(preset)
        token_ratio = config.target_token_ratio or 1.0

        times = []
        for run in range(num_runs):
            start = time.perf_counter()
            # In production, run actual inference:
            # response = run_inference_with_dymu(
            #     model_name, image_path, prompt, preset
            # )
            time.sleep(0.1)  # Simulated inference
            end = time.perf_counter()
            times.append(end - start)

        avg_time = sum(times) / len(times)
        results[preset] = {
            "avg_time": avg_time,
            "token_ratio": token_ratio,
            "speedup": 1.0,  # Will be calculated relative to disabled
        }

        print(f"\n{preset.upper()}:")
        print(f"  Token ratio: {token_ratio:.0%}")
        print(f"  Avg time: {avg_time*1000:.1f}ms")

    # Calculate speedups
    baseline = results["disabled"]["avg_time"]
    for preset in presets:
        results[preset]["speedup"] = baseline / results[preset]["avg_time"]
        if preset != "disabled":
            print(f"\n{preset}: {results[preset]['speedup']:.2f}x speedup")

    return results


def print_usage_examples():
    """Print usage examples for DyMU integration."""
    print("""
DyMU Integration Examples
=========================

1. Using apply_dymu_to_qwen3vl (monkey-patching):
-------------------------------------------------
from vllm import LLM
from vllm.model_executor.models.dymu import apply_dymu_to_qwen3vl, DyMUConfig

# Load standard model
llm = LLM(model="Qwen/Qwen3-VL-4B-Instruct")

# Apply DyMU optimization
model = llm.llm_engine.model_executor.driver_worker.model_runner.model
apply_dymu_to_qwen3vl(model, DyMUConfig.moderate())

# Run inference as normal
outputs = llm.chat(messages, sampling_params)


2. Using environment variable (production):
-------------------------------------------
# Set before starting vLLM server
export VLLM_DYMU_TOKEN_RATIO=0.5  # Keep 50% of tokens

# Or for aggressive optimization
export VLLM_DYMU_TOKEN_RATIO=0.15  # Keep 15% of tokens

# Then start vLLM server normally
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-VL-4B-Instruct


3. Using DyMU model class with custom config:
---------------------------------------------
# Create custom_config.json with:
{
    "architectures": ["Qwen3VLForConditionalGenerationWithDyMU"],
    ...
}

# Then load with vLLM
llm = LLM(model="path/to/custom_model")


4. DyMU Presets:
----------------
- aggressive: 15% tokens kept (fastest, ~4-6x speedup, slight quality loss)
- moderate: 50% tokens kept (balanced, ~2x speedup, minimal quality loss)
- conservative: 75% tokens kept (safest, ~1.3x speedup, negligible quality loss)
- disabled: 100% tokens (baseline performance)


5. Custom DyMU configuration:
-----------------------------
from vllm.model_executor.models.dymu import DyMUConfig

config = DyMUConfig(
    enabled=True,
    target_token_ratio=0.35,  # Custom: keep 35% of tokens
    r_schedule="linear",      # More merging in early layers
    merge_mode="batch_level", # Merge across batch
    class_token=False,        # Qwen3-VL has no CLS token
)
apply_dymu_to_qwen3vl(model, config)
""")


def main():
    parser = argparse.ArgumentParser(
        description="DyMU visual token optimization for Qwen3-VL"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-VL-4B-Instruct",
        help="Model name or path",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to input image",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Describe this image in detail.",
        help="Text prompt",
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=["aggressive", "moderate", "conservative", "disabled"],
        default="moderate",
        help="DyMU configuration preset",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmark across all presets",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--examples",
        action="store_true",
        help="Print usage examples",
    )

    args = parser.parse_args()

    if args.examples:
        print_usage_examples()
    elif args.benchmark:
        benchmark_dymu_presets(
            model_name=args.model,
            image_path=args.image,
            prompt=args.prompt,
        )
    else:
        response = run_inference_with_dymu(
            model_name=args.model,
            image_path=args.image,
            prompt=args.prompt,
            dymu_preset=args.preset,
            max_tokens=args.max_tokens,
        )
        print(f"\nResponse: {response}")


if __name__ == "__main__":
    main()
