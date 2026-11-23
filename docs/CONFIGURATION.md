# Configuration Guide

This guide covers all configuration options for Shimmy.

## HTTP access policy

- `SHIMMY_API_KEY`: at least 16 printable ASCII characters, without spaces.
  Required for any non-loopback bind. When set, clients authenticate using
  `Authorization: Bearer <key>` or Anthropic's `x-api-key` header.
- `SHIMMY_ALLOWED_ORIGINS`: comma-separated exact browser origins. Accepts
  `http(s)://host[:port]` and extension origins such as
  `chrome-extension://amkbmndfnliijdhojkpoglbnaaahippg` (`moz-extension://` and
  `safari-web-extension://` work too). Empty by default; wildcards and URL
  paths are rejected. Origin permission does not bypass authentication.
- `GET /health` remains available to health probes. Other API, diagnostics,
  model-management and WebSocket routes require credentials when configured.
- Use a TLS reverse proxy for remote traffic. See the
  [deployment examples](quickstart.md#network-access-and-api-keys).

## Environment Variables

### Required

- **`SHIMMY_BASE_GGUF`**: Path to the base GGUF model file
  ```bash
  export SHIMMY_BASE_GGUF=/path/to/your/model.gguf
  ```

### Optional

- **`SHIMMY_MAX_CTX`**: Maximum context window in tokens (same as `--ctx`). Default: 8192, capped at the model's trained context by the llama.cpp engine.
  Going past the trained context needs `--rope-scaling yarn` and related options.
  ```bash
  export SHIMMY_MAX_CTX=4096   # 4K context
  export SHIMMY_MAX_CTX=16384  # 16K context
  ```

- **`SHIMMY_LORA_GGUF`**: Path to LoRA adapter file (llama.cpp legacy path only)
  ```bash
  export SHIMMY_LORA_GGUF=/path/to/your/lora.gguf
  ```

- **`SHIMMY_LOG_LEVEL`**: Logging level (error, warn, info, debug, trace)
  ```bash
  export SHIMMY_LOG_LEVEL=info
  ```

- **`SHIMMY_BIND_ADDRESS`**: Default bind address for server
  ```bash
  export SHIMMY_BIND_ADDRESS=127.0.0.1:11435
  ```

## Command Line Options

Run `shimmy --help` for the commands and `shimmy <command> --help` for their
options. Options are grouped by where they apply:

- **Global options** (every command, before or after it): `--model-dirs`.
- **Server** (`serve` only): `--bind`, `--model-path`, `--lazy-load`, `--dry-run`.

With `--model-path`, `serve` prints a memory estimate (weights, KV cache,
recurrent state, compute buffers) against the free VRAM and RAM, in red when it
will not fit; `--dry-run` stops right after it. If a shimmy already answers on the
address `serve` would use (`auto` means 127.0.0.1:11435), no second server is
started: without `--model-path` it says so and exits, with `--model-path` it asks
the running one to load the model (`POST /api/models/load {"path": ...}`) and
exits. A different `--bind` port starts a separate instance.
- **Engine** (commands that load a model: `serve`, `probe`, `bench`,
  `generate`): `--gpu-backend`, `--ctx`, `--kv-quant`.
- **llama.cpp: model loading**: `--n-gpu-layers`/`--ngl`, `--main-gpu`,
  `--split-mode`, `--tensor-split`, `--devices`, `--cpu-moe`, `--n-cpu-moe`,
  `--cpu-tensor`, `--no-mmap`, `--mlock`.
- **llama.cpp: context**: `--batch-size`, `--ubatch-size`, `--threads`,
  `--threads-batch`, `--flash-attn`, `--no-kv-offload`, `--no-op-offload`,
  `--rope-scaling`, `--rope-freq-base`, `--rope-freq-scale`, `--yarn-*`.
- **llama.cpp: speculative decoding**: `--mtp`, `--mtp-p-min`.

Engine options follow the command: `shimmy serve --kv-quant q8_0`, not
`shimmy --kv-quant q8_0 serve`. Unset llama.cpp options keep llama.cpp's
defaults; `shimmy gpu-info` lists the device indices `--devices` takes.

## Model Setup

### GGUF Models

Place your GGUF model files in a accessible location and set the environment variable:

```bash
# Example model locations
export SHIMMY_BASE_GGUF=~/.cache/models/phi3-mini.gguf
export SHIMMY_BASE_GGUF=/models/llama2-7b.gguf
export SHIMMY_BASE_GGUF=./models/mistral-7b.gguf
```

### LoRA Adapters

If using LoRA adapters, ensure they are compatible with your base model:

```bash
export SHIMMY_LORA_GGUF=~/.cache/adapters/coding-adapter.gguf
```

## Templates

Shimmy supports multiple prompt templates:

### Available Templates

- **`chatml`**: ChatML format for chat-based models
- **`llama3`**: Llama 3 instruction format
- **`openchat`**: OpenChat conversation format

### Template Selection

Templates are automatically selected based on model detection, but can be overridden:

```bash
shimmy generate --template chatml --prompt "Hello"
```

## Performance Tuning

### CPU Optimization

```bash
# Set number of threads for inference
export OMP_NUM_THREADS=8

# Enable CPU optimizations
export SHIMMY_CPU_THREADS=8
```

### Memory Management

The llama.cpp engine memory-maps model files. With every layer on the GPU the
mapped file still shows up in the process working set (the OS can reclaim it);
`--no-mmap` reads the file instead and frees the host copy after upload.
`--kv-quant q8_0` (or `q4_0`) shrinks the KV cache.

### GPU Support

The GPU backend is chosen when building: `--features llama-cuda`,
`llama-vulkan`, `llama-metal` or `llama-opencl` (no feature: CPU only).
On Windows, `scripts/build-cuda.bat` builds the CUDA variant.

`shimmy gpu-info` shows the compiled backend and the devices llama.cpp sees, with
the indices `--devices` takes.

## Security Considerations

### Network Security

- Bind to localhost (`127.0.0.1`) for local-only access
- Use a reverse proxy (nginx, caddy) for external access
- Consider authentication middleware for production use

### Model Security

- Verify model file integrity before loading
- Use trusted model sources
- Monitor resource usage for potential abuse

## Logging Configuration

### Log Levels

```bash
# Minimal logging (errors only)
export SHIMMY_LOG_LEVEL=error

# Standard logging (info and above)
export SHIMMY_LOG_LEVEL=info

# Debug logging (all messages)
export SHIMMY_LOG_LEVEL=debug
```

### Log Output

```bash
# Log to file
shimmy serve 2>&1 | tee shimmy.log

# Structured JSON logging
export SHIMMY_LOG_FORMAT=json
```

## Troubleshooting

### Common Issues

1. **Model not loading**
   - Check file path and permissions
   - Verify GGUF format compatibility
   - Check available memory

2. **Server not starting**
   - Verify port is not in use
   - Check bind address format
   - Review log output for errors

3. **Slow inference**
   - Increase CPU thread count
   - Verify model size vs available memory
   - Consider model quantization

### Debug Mode

Enable verbose logging for troubleshooting:

```bash
SHIMMY_LOG_LEVEL=debug shimmy serve --verbose
```
