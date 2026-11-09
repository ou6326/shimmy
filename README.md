<div align="center">
  <img src="https://raw.githubusercontent.com/Michael-A-Kuykendall/shimmy/main/assets/shimmy-logo.png" alt="Shimmy Logo" width="300" height="auto" />

  # Shimmy — Local Inference, OpenAI-Compatible

  ### 🔒 Local GPU inference — one binary, 100% Rust 🚀

  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
  [![Security](https://img.shields.io/badge/Security-Audited-green)](https://github.com/Michael-A-Kuykendall/shimmy/security)
  [![CI](https://github.com/Michael-A-Kuykendall/shimmy/actions/workflows/ci.yml/badge.svg)](https://github.com/Michael-A-Kuykendall/shimmy/actions/workflows/ci.yml)
  [![Crates.io](https://img.shields.io/crates/v/shimmy.svg)](https://crates.io/crates/shimmy)
  [![Downloads](https://img.shields.io/crates/d/shimmy.svg)](https://crates.io/crates/shimmy)
  [![Rust](https://img.shields.io/badge/rust-stable-brightgreen.svg)](https://rustup.rs/)
  [![GitHub Stars](https://img.shields.io/github/stars/Michael-A-Kuykendall/shimmy?style=social)](https://github.com/Michael-A-Kuykendall/shimmy/stargazers)
  [![💝 Sponsor this project](https://img.shields.io/badge/💝_Sponsor_this_project-ea4aaa?style=for-the-badge&logo=github&logoColor=white)](https://github.com/sponsors/Michael-A-Kuykendall)
  [![Trans rights](https://pride-badges.pony.workers.dev/static/v1?label=trans%20rights&stripeWidth=6&stripeColors=5BCEFA,F5A9B8,FFFFFF,F5A9B8,5BCEFA)](https://translifeline.org/)
  [![LGBTQ+ friendly](https://pride-badges.pony.workers.dev/static/v1?label=lgbtq%2B%20friendly&stripeWidth=6&stripeColors=E40303,FF8C00,FFED00,008026,24408E,732982)](https://www.thetrevorproject.org/)

  **Languages:** [简体中文](docs/zh-CN/README.md) · [繁體中文](docs/zh-TW/README.md)
</div>

Shimmy is independently maintained and free forever. [Sponsorship](https://github.com/sponsors/Michael-A-Kuykendall) funds certification, compatibility work, and releases.

**Shimmy will be free forever.** No asterisks. No "free for now." No pivot to paid.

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
cargo install shimmy --locked
shimmy serve --model-path /absolute/path/to/model.gguf --bind 127.0.0.1:11435
```

Then in another terminal:

```bash
shimmy list --short
curl -s http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tinyllama-1.1b","messages":[{"role":"user","content":"Say hi in 5 words."}],"max_tokens":32}'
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

Shimmy maintains high code quality through comprehensive testing:

```bash
# Full test suite (default features = GPU engine)
cargo test --release --locked

# Quick CPU-only tests (no GPU required)
cargo test --release --locked --no-default-features --features fast
```

See [docs/ppt-invariant-testing.md](docs/ppt-invariant-testing.md) for technical details.

---

## Community & Support

- **🐛 Bug Reports**: [GitHub Issues](https://github.com/Michael-A-Kuykendall/shimmy/issues)
- **💬 Discussions**: [GitHub Discussions](https://github.com/Michael-A-Kuykendall/shimmy/discussions)
- **📖 Security**: [Security Policy](https://github.com/Michael-A-Kuykendall/shimmy/security)

### 🚀 Momentum Snapshot

🌟 **![GitHub stars](https://img.shields.io/github/stars/Michael-A-Kuykendall/shimmy?style=flat&color=yellow) stars and climbing fast**
⏱ **<1s startup**
🦀 **100% Rust, no Python**

### 📰 As Featured On

🔥 [**Hacker News**](https://news.ycombinator.com/item?id=45130322) · [**Front Page Again**](https://news.ycombinator.com/item?id=45199898) · [**IPE Newsletter**](https://ipenewsletter.substack.com/p/the-strange-new-side-hustles-of-openai)

**Companies**: Need invoicing? Email [michaelallenkuykendall@gmail.com](mailto:michaelallenkuykendall@gmail.com)

---

## Performance

| Tool | Startup | Memory | API |
|------|---------|--------|-----|
| **Shimmy** | **<1s** | **~50MB** | Chat, completions, streaming, models |
| Ollama | 5-10s | 200MB+ | Partial |

_Measured on RTX 3060, Shimmy v2.6.0, TinyLlama-1.1B. Your results vary by hardware._

---

## Support

This project is independently maintained and free forever. Sponsorship helps fund ongoing development, certification, compatibility work, and releases.

[Sponsor on GitHub](https://github.com/sponsors/Michael-A-Kuykendall) · [Buy Me a Coffee](https://www.buymeacoffee.com/michaelakuykendall)

Any amount is appreciated. Suggested tiers:

- **$5/month** — Thanks
- **$15/month** — Supporter
- **$50/month** — Backer
- **Custom** — [Email for invoicing](mailto:michaelallenkuykendall@gmail.com)

---

## License & Philosophy

MIT License — see [LICENSE](LICENSE). **Shimmy will be free forever.**

**Promise**: This will never become a paid product.

Shimmy is infrastructure: it should be invisible. Reliability through comprehensive validation and property-based testing.

---

**Maintainer**: Michael A. Kuykendall · **Mission**: Making local model inference simple and reliable

---

## Support

This project is a safe space. Trans rights are human rights.

If you or someone you love needs support:

- [The Trevor Project](https://www.thetrevorproject.org/) — 24/7 for LGBTQ+ young people. Call 1-866-488-7386 or text START to 678-678
- [Trans Lifeline](https://translifeline.org/) — peer support run by and for trans people. US: 877-565-8860
- [988 Suicide & Crisis Lifeline](https://988lifeline.org/) — call or text 988
