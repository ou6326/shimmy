<div align="center">
  <img src="assets/shimmy-logo.png" alt="Shimmy Logo" width="300" height="auto" />

  # Shimmy — Local Inference, OpenAI-Compatible

  ### 🔒 Local GGUF inference on llama.cpp — one binary 🚀

  [![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
  [![CI](https://github.com/ou6326/shimmy/actions/workflows/ci.yml/badge.svg)](https://github.com/ou6326/shimmy/actions/workflows/ci.yml)
  [![Rust](https://img.shields.io/badge/rust-stable-brightgreen.svg)](https://rustup.rs/)
  [![Trans rights](https://pride-badges.pony.workers.dev/static/v1?label=trans%20rights&stripeWidth=6&stripeColors=5BCEFA,F5A9B8,FFFFFF,F5A9B8,5BCEFA)](https://translifeline.org/)
  [![LGBTQ+ friendly](https://pride-badges.pony.workers.dev/static/v1?label=lgbtq%2B%20friendly&stripeWidth=6&stripeColors=E40303,FF8C00,FFED00,008026,24408E,732982)](https://www.thetrevorproject.org/)

  **Languages:** [简体中文](docs/zh-CN/README.md) · [繁體中文](docs/zh-TW/README.md)
</div>

> This is a fork of [Shimmy](https://github.com/Michael-A-Kuykendall/shimmy) by Michael A. Kuykendall, maintained by
> Owen ([@ou6326](https://github.com/ou6326)). Upstream moved to its own WebGPU
> engine (Airframe); this fork runs llama.cpp instead and adds the features
> listed below. It is not affiliated with upstream releases, crates.io or
> package-manager builds of `shimmy`.

---

## What Is Shimmy?

Shimmy is a **single-binary** inference server for GGUF models with OpenAI,
Ollama and Anthropic compatible APIs. Point your existing AI tools at Shimmy and
they just work — locally, privately, and free.

Under the hood Shimmy runs [llama.cpp](https://github.com/ggml-org/llama.cpp)
through the [`llama-cpp-2`](https://crates.io/crates/llama-cpp-2) bindings. The GPU
backend (CUDA, Vulkan, Metal, OpenCL) is chosen at build time.

- Any GGUF model llama.cpp can run; chat templates come from the GGUF and are
  rendered with minijinja like `transformers.apply_chat_template`
- Multi-token-prediction (MTP) speculative decoding for models that bundle MTP
  layers, KV cache quantisation (`--kv-quant`), MoE expert offload to the CPU
- One resident context per model with prompt-prefix reuse, so a chat turn only
  processes what is new (checkpointed for recurrent/hybrid models like Qwen3.5)
- A built-in chat page at `/`, plus discovery of models from Ollama, Hugging Face
  and LM Studio

---

## Features

- **🚀 [OpenAI SDK Compatibility](docs/INTEGRATION.md)** — Chat completions, text completions, streaming, and model endpoints. Works with OpenAI SDKs and tools using that surface.
- **🔧 Configuration** — every llama.cpp model and context parameter is a `shimmy serve` option; see [docs/CONFIGURATION.md](docs/CONFIGURATION.md) or `shimmy serve --help`.

---

## Quick Start

Local loopback access needs no key. Network binds require `SHIMMY_API_KEY`;
browser clients must also be listed in `SHIMMY_ALLOWED_ORIGINS`.
See the [network-access instructions](docs/quickstart.md#network-access-and-api-keys).


```bash
git clone https://github.com/ou6326/shimmy
cd shimmy
cargo build --release --features llama-cuda   # or llama-vulkan / llama-metal; none = CPU
./target/release/shimmy serve --model-path /absolute/path/to/model.gguf --bind 127.0.0.1:11435
```

On Windows, `scripts\build-cuda.bat` builds the CUDA variant (CUDA toolkit, CMake and
the Visual Studio C++ tools are required for any llama.cpp build).
The chat page is then at http://127.0.0.1:11435/.

Then in another terminal:

```bash
shimmy list --short
curl -s http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"<a name from shimmy list>","messages":[{"role":"user","content":"Say hi in 5 words."}],"max_tokens":32}'
```

Full install, model acquisition, GPU, VRAM sizing, platform-specific builds: **[docs/quickstart.md](docs/quickstart.md)**

---

## Documentation

| Start here | What you need |
|---|---|
| [Quick Start](docs/quickstart.md) | Install, models, GPU, VRAM |
| [Supported Models](docs/SUPPORTED_MODELS.md) | Certified models and quantization |
| [API Compatibility](docs/OPENAI_COMPAT.md) | Endpoints, SDKs, integration |
| [Configuration](docs/CONFIGURATION.md) | Env vars and config options |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | GPU errors, model failures |

<details>
<summary>Complete documentation index</summary>

| Section | Documents |
|---|---|
| **Models & Performance** | [Configuration](docs/CONFIGURATION.md) — llama.cpp options, KV cache, memory |
| **API & Integration** | [API Reference](docs/API.md) · [OpenAPI / Swagger UI](docs/OPENAPI.md) · [Integration Guides](docs/INTEGRATION.md) · [Examples](docs/EXAMPLES.md) · [Cross-Compilation](docs/CROSS_COMPILATION.md) |
| **Engine** | [Architecture](docs/ARCHITECTURE.md) · [Chat Templates](docs/CHAT_TEMPLATES.md) |
| **Testing** | [Methodology](docs/METHODOLOGY.md) · [Regression Testing](docs/REGRESSION_TESTING.md) · [PPT Testing](docs/ppt-invariant-testing.md) · [Metrics](docs/METRICS.md) |
| **FAQ** | [FAQ](docs/FAQ.md) · [Features](docs/FEATURES.md) |

</details>

---

## Development Testing

```bash
# Full test suite (the default build runs llama.cpp on the CPU; no GPU or model needed)
cargo test --release --locked
```

See [docs/ppt-invariant-testing.md](docs/ppt-invariant-testing.md) for technical details.

---

## Community & Support

- **🐛 Bug Reports**: [GitHub Issues](https://github.com/ou6326/shimmy/issues)
- **📖 Security**: [Security Policy](SECURITY.md)

---

## Credits

Shimmy was created by Michael A. Kuykendall. If the original project helps you,
consider [sponsoring him](https://github.com/sponsors/Michael-A-Kuykendall).
This fork builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) and
[llama-cpp-2](https://github.com/utilityai/llama-cpp-rs).

---

## License & Philosophy

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Versions up to 1.8.x were released under MIT. **Shimmy will be free forever.**

**Promise**: This will never become a paid product.

Shimmy is infrastructure: it should be invisible. Reliability through comprehensive validation and property-based testing.

---

**Maintainer of this fork**: Owen ([@ou6326](https://github.com/ou6326)) · **Original author**: Michael A. Kuykendall

---

## Support

This project is a safe space. Trans rights are human rights.

If you or someone you love needs support:

- [The Trevor Project](https://www.thetrevorproject.org/) — 24/7 for LGBTQ+ young people. Call 1-866-488-7386 or text START to 678-678
- [Trans Lifeline](https://translifeline.org/) — peer support run by and for trans people. US: 877-565-8860
- [988 Suicide & Crisis Lifeline](https://988lifeline.org/) — call or text 988
