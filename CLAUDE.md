# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Mini-SGLang is a lightweight (~5,000 LOC) inference framework for Large Language Models. It's a compact implementation of [SGLang](https://github.com/sgl-project/sglang) designed for high-performance LLM serving with features like Radix Cache, Chunked Prefill, Overlap Scheduling, and Tensor Parallelism.

**Platform**: Linux only (x86_64 and aarch64). Requires NVIDIA CUDA Toolkit.

## Development Commands

### Installation
```bash
uv venv --python=3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
```

### Running the Server
```bash
python -m minisgl --model "Qwen/Qwen3-0.6B"                    # Single GPU
python -m minisgl --model "model-name" --tp 4 --port 30000    # Multi-GPU with tensor parallelism
python -m minisgl --model "Qwen/Qwen3-0.6B" --shell           # Interactive shell mode
```

### Testing
```bash
pytest                          # Run all tests with coverage
pytest tests/core/              # Run specific test directory
pytest tests/kernel/test_store.py  # Run single test file
pytest -k "test_name"           # Run tests matching pattern
```

### Linting & Formatting
```bash
ruff check .                    # Lint check
ruff check --fix .              # Lint with auto-fix
black .                         # Format code
pre-commit run --all-files      # Run all pre-commit hooks
```

## Architecture

Mini-SGLang is a distributed system with independent processes communicating via ZeroMQ (control messages) and NCCL (tensor data):

```
User → API Server → Tokenizer → Scheduler (Rank 0) → [All Schedulers] → Detokenizer → API Server → User
```

### Core Modules (in `python/minisgl/`)

| Module | Purpose |
|--------|---------|
| `core.py` | Core dataclasses: `Req`, `Batch`, `Context`, `SamplingParams` |
| `server/` | CLI args, FastAPI server (`/v1/chat/completions`), process launcher |
| `scheduler/` | Request scheduling, batch management, coordinates with Engine |
| `engine/` | TP worker managing model inference, KVCache, attention backend, CUDA graphs |
| `models/` | LLM implementations (Llama, Qwen3), weight loading and sharding |
| `layers/` | TP-aware building blocks (linear, layernorm, embedding, RoPE) |
| `attention/` | Attention backends (FlashAttention, FlashInfer) |
| `kvcache/` | KVCache pool and managers (Naive, Radix) |
| `message/` | ZMQ message definitions with auto-serialization |
| `tokenizer/` | Tokenization/detokenization worker |
| `llm/` | Python API for programmatic access |
| `kernel/` | Custom CUDA kernels via TVM FFI |
| `distributed/` | Tensor parallelism utilities (all-reduce, all-gather) |

### Key Configuration

- `--attn fa,fi`: Set prefill/decode attention backends (FlashAttention, FlashInfer)
- `--cache naive|radix`: KVCache management strategy
- `--cuda-graph-max-bs N`: Max batch size for CUDA graph capture (0 to disable)
- `--max-prefill-length N`: Chunk size for chunked prefill

### Environment Variables

- `MINISGL_DISABLE_OVERLAP_SCHEDULING=1`: Disable overlap scheduling (for benchmarking)
