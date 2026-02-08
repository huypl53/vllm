# vLLM Project Analysis Report

Based on analysis of the vLLM v0.15.0 codebase, this report covers production usage, contribution guidelines, and model modification patterns.

---

## Table of Contents

1. [Using vLLM in Production](#1-using-vllm-in-production)
2. [Contributing to vLLM](#2-contributing-to-vllm)
3. [Adding/Modifying Models](#3-addingmodifying-models)

---

## 1. Using vLLM in Production

### 1.1 Installation

**Using UV (recommended):**
```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install vllm --torch-backend=auto
```

**Using pip:**
```bash
pip install vllm
```

**Supported Platforms:**
- NVIDIA CUDA (12.x)
- AMD ROCm (7.0)
- Intel XPU
- Google TPU
- CPU (x86, ARM, Apple Silicon)

**Requirements:**
- Python 3.10 - 3.13
- Linux (including WSL) or macOS

### 1.2 Deployment Options

#### Docker Deployment

```bash
docker run --runtime nvidia --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -e HF_TOKEN=$HF_TOKEN \
    -p 8000:8000 \
    --ipc=host \
    vllm/vllm-openai:latest \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.9
```

**Important Docker Notes:**
- Use `--ipc=host` or `--shm-size` for shared memory (required for tensor parallelism)
- Model cache mounted at `/root/.cache/huggingface`
- Platform-specific Dockerfiles available: `Dockerfile.rocm`, `Dockerfile.cpu`, `Dockerfile.xpu`

#### Kubernetes Deployment

- Native Kubernetes manifests with GPU support
- Helm charts available at `/examples/online_serving/chart-helm/`
- Health check endpoint: `/health` (port 8000)
- Supports NVIDIA, AMD, and CPU deployments

**Resource Configuration Example:**
```yaml
resources:
  limits:
    cpu: "10"
    memory: 20G
    nvidia.com/gpu: "1"
  requests:
    cpu: "2"
    memory: 6G
    nvidia.com/gpu: "1"
```

### 1.3 API Usage

#### OpenAI-Compatible Server

**Start the server:**
```bash
vllm serve NousResearch/Meta-Llama-3-8B-Instruct \
    --dtype auto \
    --api-key token-abc123 \
    --host 0.0.0.0 \
    --port 8000
```

**Python client usage:**
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="token-abc123",
)

completion = client.chat.completions.create(
    model="NousResearch/Meta-Llama-3-8B-Instruct",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(completion.choices[0].message)
```

**Supported API Endpoints:**
| Endpoint | Purpose |
|----------|---------|
| `/v1/chat/completions` | Chat completions (requires chat template) |
| `/v1/completions` | Text generation |
| `/v1/embeddings` | Text embeddings |
| `/v1/audio/transcriptions` | Speech-to-text (ASR models) |
| `/tokenize`, `/detokenize` | Tokenization utilities |
| `/health` | Health check |

#### Offline Inference (Python SDK)

```python
from vllm import LLM, SamplingParams

# Initialize the model
llm = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    dtype="bfloat16",
    gpu_memory_utilization=0.9,
)

# Generate text
prompts = ["Hello, my name is", "The capital of France is"]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=128)
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Output: {output.outputs[0].text}")
```

### 1.4 Production Configuration

#### Key Engine Parameters

| Parameter | Purpose | Recommendation |
|-----------|---------|----------------|
| `tensor_parallel_size` | GPU sharding for large models | Use for 70B+ models |
| `pipeline_parallel_size` | Pipeline parallelism | For very large models |
| `max_model_len` | Context window limit | Reduce to save memory |
| `max_num_seqs` | Concurrent requests | Lower = less memory |
| `max_num_batched_tokens` | Batch token limit | Higher = better throughput |
| `gpu_memory_utilization` | GPU memory fraction | 0.9 default, reduce if OOM |
| `dtype` | Weight precision | auto, bfloat16, float16 |
| `enforce_eager` | Disable CUDA graphs | Use for debugging |

#### Memory Optimization

**Quantization Options:**
- GPTQ, AWQ - 4-bit quantization
- INT4 W4A16, INT8 W8A8
- FP8 W8A8
- BitsAndBytes
- GGUF format
- Quantized KV Cache

**Other Optimization Techniques:**
```bash
# CPU offload
vllm serve model --cpu-offload-gb 10

# Reduce context length
vllm serve model --max-model-len 2048

# Multi-GPU tensor parallelism
vllm serve model --tensor-parallel-size 2
```

#### Server Configuration Example

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --max-num-seqs 256 \
    --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.9 \
    --tensor-parallel-size 1 \
    --enable-chunked-prefill \
    --api-key your-token \
    --host 0.0.0.0 \
    --port 8000
```

### 1.5 Key File Locations

| Purpose | Path |
|---------|------|
| Installation Guide | `/docs/getting_started/installation/README.md` |
| Quick Start | `/docs/getting_started/quickstart.md` |
| Docker Deployment | `/docs/deployment/docker.md` |
| Kubernetes Deployment | `/docs/deployment/k8s.md` |
| OpenAI API Server | `/docs/serving/openai_compatible_server.md` |
| Engine Configuration | `/docs/configuration/engine_args.md` |
| Memory Optimization | `/docs/configuration/conserving_memory.md` |
| Quantization | `/docs/features/quantization/README.md` |
| Examples | `/examples/offline_inference/basic/` |

---

## 2. Contributing to vLLM

### 2.1 Development Setup

**Clone and setup:**
```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
```

**Python-only development (faster):**
```bash
VLLM_USE_PRECOMPILED=1 uv pip install -e .
```

**C++/CUDA development:**
```bash
uv pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu129
uv pip install -e . --no-build-isolation
```

**Recommended Python version:** 3.12 (matches CI environment)

### 2.2 Code Style & Linting

**Setup pre-commit hooks:**
```bash
uv pip install pre-commit
pre-commit install
```

**Run linting:**
```bash
pre-commit run --all-files                      # All hooks
pre-commit run --hook-stage manual mypy-3.10    # MyPy only
pre-commit run --hook-stage manual markdownlint # Markdown only
```

**Linting Tools:**
| Tool | Purpose |
|------|---------|
| Ruff | Python formatting & linting |
| Clang-format | C++/CUDA formatting |
| MyPy | Type checking |
| Typos | Typo detection |
| Markdownlint | Markdown linting |
| Actionlint | GitHub Actions validation |

**Style Guides:**
- Python: Google Python Style Guide
- C++: Google C++ Style Guide

### 2.3 Testing

**Install test dependencies:**
```bash
uv pip install -r requirements/dev.txt
```

**Run tests:**
```bash
pytest tests/                          # All tests
pytest -s -v tests/test_logger.py     # Single file with verbose output
```

**Test Markers:**
- `@pytest.mark.slow_test` - Slow tests
- `@pytest.mark.core_model` - Model tests run in each PR
- `@pytest.mark.distributed` - Distributed GPU tests
- `@pytest.mark.skip_v1` - Skip with v1 engine
- `@pytest.mark.optional` - Optional tests (run with `--optional`)

### 2.4 PR Submission Requirements

#### DCO Sign-off (Required)

All commits must include `Signed-off-by:` header:
```bash
git commit -s -m "Your commit message"
```

#### PR Title Format

Use appropriate prefix:
| Prefix | Purpose |
|--------|---------|
| `[Bugfix]` | Bug fixes |
| `[Model]` | New/improved model (include model name) |
| `[Core]` | Core logic (LLMEngine, Scheduler) |
| `[Frontend]` | vLLM frontend (OpenAI API, LLM class) |
| `[Kernel]` | CUDA/compute kernel changes |
| `[Doc]` | Documentation fixes |
| `[CI/Build]` | Build/CI improvements |
| `[Hardware][Vendor]` | Hardware-specific (e.g., `[Hardware][AMD]`) |
| `[Misc]` | Doesn't fit above categories |

#### Code Quality Standards

- Pass all linter checks
- Well-documented code
- Sufficient unit and integration tests
- Add docs if modifying user-facing behavior
- For >500 LOC changes: GitHub issue or RFC required

### 2.5 Issue Templates

| Template | Purpose |
|----------|---------|
| `bug-report.yml` | Bug reports (requires `python collect_env.py` output) |
| `feature-request.yml` | Feature requests |
| `new-model.yml` | New model requests |
| `RFC.yml` | Request for Comments (major changes) |
| `documentation.yml` | Documentation issues |
| `installation.yml` | Installation problems |

### 2.6 Community Resources

| Resource | Link/Location |
|----------|---------------|
| Contribution Guide | `/docs/contributing/README.md` |
| Code of Conduct | `/CODE_OF_CONDUCT.md` |
| Security Policy | `/SECURITY.md` |
| Slack | `https://slack.vllm.ai` |
| Forum | `https://discuss.vllm.ai` |
| Good First Issues | GitHub labels |

---

## 3. Adding/Modifying Models

### 3.1 Model Architecture Location

Models are implemented in `/vllm/model_executor/models/` containing ~230 implementations:

| Model Type | Examples |
|------------|----------|
| Text Generation | `llama.py`, `mistral.py`, `qwen.py` |
| Embedding | `bert.py`, `roberta.py` |
| Multimodal | `llava.py`, `qwen2_vl.py` |
| Encoder-Decoder | `whisper.py`, `bart.py` |

### 3.2 Model Registration System

Models are registered in `/vllm/model_executor/models/registry.py`:

```python
_TEXT_GENERATION_MODELS = {
    "LlamaForCausalLM": ("llama", "LlamaForCausalLM"),
    "MistralForCausalLM": ("mistral", "MistralForCausalLM"),
    "Qwen2ForCausalLM": ("qwen2", "Qwen2ForCausalLM"),
    # ... more models
}

_EMBEDDING_MODELS = { ... }
_MULTIMODAL_MODELS = { ... }
_CROSS_ENCODER_MODELS = { ... }
```

**Format:** `"HFArchitectureName": ("module_name", "VllmClassName")`

### 3.3 Step-by-Step Model Addition

#### Step 1: Implement the Model

Create `/vllm/model_executor/models/my_model.py`:

```python
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
import torch
import torch.nn as nn


class MyModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList([
            MyDecoderLayer(vllm_config, prefix=f"{prefix}.layers.{i}")
            for i in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions)
        return self.norm(hidden_states)


class MyForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config

        self.model = MyModel(vllm_config, prefix=f"{prefix}.model")
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.lm_head",
        )

    def forward(self, input_ids, positions, intermediate_tensors=None):
        hidden_states = self.model(input_ids, positions)
        logits = self.lm_head(hidden_states)
        return logits

    def load_weights(self, weights):
        """Map HuggingFace checkpoint weights to vLLM module names."""
        stacked_params_mapping = [
            # (vllm_name, hf_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
        ]

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            # Weight mapping logic here
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
```

#### Step 2: Register the Model

In `/vllm/model_executor/models/registry.py`:

```python
_TEXT_GENERATION_MODELS = {
    # ... existing models ...
    "MyForCausalLM": ("my_model", "MyForCausalLM"),
}
```

#### Step 3: Add Config Handler (Optional)

In `/vllm/model_executor/models/config.py`:

```python
class MyModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        # Custom configuration adjustments
        hf_config = model_config.hf_config
        # Example: Set specific cache format
        if hasattr(hf_config, "use_cache"):
            hf_config.use_cache = True

MODELS_CONFIG_MAP["MyForCausalLM"] = MyModelConfig
```

#### Step 4: Add Tests

In `/tests/models/registry.py`, add example HuggingFace model:

```python
_EXAMPLE_MODELS = {
    # ... existing models ...
    "MyForCausalLM": "organization/my-model-name",
}
```

#### Step 5: Update Documentation

- Add to `/docs/models/supported_models.md`
- Add architecture-specific notes to `/docs/contributing/model/basic.md`

### 3.4 Minimal Example: Extending Existing Model

For models similar to existing architectures, use inheritance:

**`phi3.py` (18 lines):**
```python
from vllm.model_executor.models.llama import LlamaForCausalLM


class Phi3ForCausalLM(LlamaForCausalLM):
    packed_modules_mapping = {
        "qkv_proj": ["qkv_proj"],
        "gate_up_proj": ["gate_up_proj"],
    }
```

**Registration:**
```python
"Phi3ForCausalLM": ("phi3", "Phi3ForCausalLM"),
```

### 3.5 Required Interfaces

#### Base Protocol (Required)

```python
class VllmModel(Protocol):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        ...

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        ...
```

#### Optional Interfaces

| Interface | Purpose | When to Use |
|-----------|---------|-------------|
| `SupportsLoRA` | LoRA fine-tuning | Models with adapter support |
| `SupportsPP` | Pipeline parallelism | Very large models |
| `SupportsMultiModal` | Vision/audio inputs | Multimodal models |
| `IsAttentionFree` | State-space models | Mamba-style architectures |
| `IsHybrid` | Mixed attention/Mamba | Hybrid architectures |
| `SupportsEagle` | Speculative decoding | Draft models |

### 3.6 Tensor Parallelism Support

Use parallelized layers for multi-GPU support:

| Layer | Purpose |
|-------|---------|
| `ColumnParallelLinear` | Input replicated, output sharded |
| `RowParallelLinear` | Input sharded, output replicated |
| `QKVParallelLinear` | Specialized for attention QKV |
| `MergedColumnParallelLinear` | Merges multiple column parallels |
| `VocabParallelEmbedding` | Sharded vocabulary embeddings |
| `ParallelLMHead` | Sharded language model head |

### 3.7 Plugin Registration (Out-of-Tree Models)

For models outside the vLLM repository:

```python
# In your plugin entrypoint
def register():
    from vllm import ModelRegistry
    from your_package import YourModelForCausalLM

    # Direct registration
    ModelRegistry.register_model("YourModelForCausalLM", YourModelForCausalLM)

    # Or lazy string registration (avoids CUDA init)
    ModelRegistry.register_model(
        "YourModelForCausalLM",
        "your_package:YourModelForCausalLM"
    )
```

### 3.8 Key File Locations

| Purpose | Path |
|---------|------|
| Model implementations | `/vllm/model_executor/models/*.py` |
| Model registry | `/vllm/model_executor/models/registry.py` |
| Model config handlers | `/vllm/model_executor/models/config.py` |
| Model interfaces | `/vllm/model_executor/models/interfaces*.py` |
| Model loader | `/vllm/model_executor/model_loader/` |
| Linear layers | `/vllm/model_executor/layers/linear.py` |
| Contributing guide | `/docs/contributing/model/basic.md` |
| Registration guide | `/docs/contributing/model/registration.md` |
| Test models | `/tests/models/registry.py` |

### 3.9 Important Considerations

1. **Prefix System:** Every module receives a `prefix` argument matching HuggingFace state dict names for correct weight loading

2. **Quantization Support:** Ensure linear layers accept `linear_method` parameter for quantization compatibility

3. **Automatic Fallback:** If a model isn't in vLLM, it may still work via Transformers backend

4. **Caching:** Model info is cached at `$VLLM_CACHE_ROOT/modelinfos/` to avoid CUDA initialization during inspection

5. **Weight Loading:** The `load_weights()` method must handle mapping between HuggingFace and vLLM parameter names

---

## Summary

| Task | Key Entry Points |
|------|------------------|
| **Production Use** | `vllm serve`, Docker image, `/v1/chat/completions` API |
| **Contributing** | `pre-commit`, pytest, DCO sign-off, PR title labels |
| **Model Addition** | `/vllm/model_executor/models/`, `registry.py`, `config.py` |

For detailed information, refer to the official documentation at [docs.vllm.ai](https://docs.vllm.ai).
