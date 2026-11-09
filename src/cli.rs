use clap::{Args, Parser, Subcommand, ValueEnum};

#[derive(Parser, Debug)]
#[command(
    name = "shimmy",
    version,
    about = "Shimmy: single-binary GGUF + LoRA server",
    after_help = "Engine and llama.cpp options belong to the commands that load a model \
                  (serve, probe, bench, generate): see `shimmy serve --help`."
)]
pub struct Cli {
    #[command(subcommand)]
    pub cmd: Command,

    #[command(flatten)]
    pub global: GlobalArgs,
}

/// Options every command accepts.
#[derive(Args, Debug, Clone, Default)]
#[command(next_help_heading = "Global options")]
pub struct GlobalArgs {
    /// Extra model directories to search, separated by ';' (e.g. 'D:\models;E:\ollama\models')
    #[arg(long, global = true, value_name = "DIRS")]
    pub model_dirs: Option<String>,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Run the HTTP server
    Serve {
        /// Address to listen on, or `auto` to pick a free local port
        #[arg(
            long,
            default_value = "auto",
            env = "SHIMMY_BIND_ADDRESS",
            help_heading = "Server"
        )]
        bind: String,
        /// Serve this model file (auto-discovered models stay available)
        #[arg(long, value_name = "PATH", help_heading = "Server")]
        model_path: Option<String>,
        /// Load the --model-path weights on the first request instead of at startup
        #[arg(long, env = "SHIMMY_LAZY_LOAD", help_heading = "Server")]
        lazy_load: bool,
        #[command(flatten)]
        engine: EngineArgs,
    },
    /// List registered and auto-discovered models
    List {
        /// Output short list format (model names only)
        #[arg(short, long)]
        short: bool,
    },
    /// Refresh auto-discovery and list all available models
    Discover {
        /// Show only LLM models (filter out text-to-image, video, clip models, etc.)
        #[arg(long)]
        llm_only: bool,
    },
    /// Load a model once (verifies base + optional LoRA)
    Probe {
        name: String,
        #[command(flatten)]
        engine: EngineArgs,
    },
    /// Simple throughput benchmark
    Bench {
        name: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[command(flatten)]
        engine: EngineArgs,
    },
    /// One-off generation (non-streaming) for quick manual testing
    Generate {
        name: String,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        /// Grammar mode: "none" or "developer"
        #[arg(long, default_value = "none")]
        grammar_mode: String,
        /// FSE reject patterns (comma-separated)
        #[arg(long, default_value = "")]
        fse_reject: String,
        /// Enable math bypass detection
        #[arg(long, default_value_t = false)]
        math_bypass: bool,
        /// Path for step-level trace output
        #[arg(long, default_value = "")]
        trace_path: String,
        /// Session ID for rolling window
        #[arg(long, default_value = "")]
        session_id: String,
        /// Force raw completion (bypass chat template)
        #[arg(long, default_value_t = false)]
        raw: bool,
        #[command(flatten)]
        engine: EngineArgs,
    },
    /// Show GPU backend information and the devices llama.cpp can use
    GpuInfo,
    /// Initialize integration templates for deployment platforms
    Init {
        /// Template type: docker, kubernetes, railway, fly, fastapi, express
        #[arg(short, long)]
        template: String,
        /// Output directory for generated files
        #[arg(short, long, default_value = ".")]
        output: String,
        /// Project name for template customization
        #[arg(short, long)]
        name: Option<String>,
    },
}

impl Command {
    /// Engine options of the commands that load a model.
    pub fn engine_args(&self) -> Option<&EngineArgs> {
        match self {
            Command::Serve { engine, .. }
            | Command::Probe { engine, .. }
            | Command::Bench { engine, .. }
            | Command::Generate { engine, .. } => Some(engine),
            _ => None,
        }
    }
}

/// Engine selection plus options shared by the engines.
#[derive(Args, Debug, Clone)]
pub struct EngineArgs {
    /// Inference engine: auto (llama.cpp when compiled in, else Airframe), llama, airframe
    #[arg(
        long,
        env = "SHIMMY_ENGINE",
        default_value = "auto",
        value_parser = ["auto", "llama", "airframe"],
        help_heading = "Engine"
    )]
    pub engine: String,

    /// Use the legacy CPU adapter instead of the llama.cpp / Airframe engines
    #[arg(long, help_heading = "Engine")]
    pub legacy: bool,

    /// GPU backend: auto, or cpu to run on the CPU (llama.cpp: same as --n-gpu-layers 0)
    #[arg(long, value_name = "BACKEND", help_heading = "Engine")]
    pub gpu_backend: Option<String>,

    /// Context window in tokens [default: 8192, capped at the model's trained context]
    #[arg(
        long,
        value_name = "N",
        env = "SHIMMY_MAX_CTX",
        help_heading = "Engine"
    )]
    pub ctx: Option<u32>,

    /// KV cache type.
    ///
    /// llama.cpp: auto (F16), f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, or
    /// `K,V` such as `q8_0,q4_0`; `int4` means q4_0. A quantized V cache needs Flash
    /// Attention, which llama.cpp then turns on. Airframe: only `int4` (TurboShimmy)
    /// changes anything.
    #[arg(
        long,
        value_name = "TYPE",
        env = "SHIMMY_KV_QUANT",
        default_value = "auto",
        help_heading = "Engine"
    )]
    pub kv_quant: String,

    #[command(flatten)]
    pub llama: LlamaArgs,

    /// Prefill chunk size [default: 64]; use 8 or 16 if long prompts crash the GPU (Windows TDR)
    #[arg(
        long,
        value_name = "N",
        env = "SHIMMY_PREFILL_CHUNK",
        help_heading = "Airframe"
    )]
    pub prefill_chunk: Option<u32>,
}

impl Default for EngineArgs {
    fn default() -> Self {
        Self {
            engine: "auto".into(),
            legacy: false,
            gpu_backend: None,
            ctx: None,
            kv_quant: "auto".into(),
            llama: LlamaArgs::default(),
            prefill_chunk: None,
        }
    }
}

const LLAMA_MODEL: &str = "llama.cpp: model loading";
const LLAMA_CONTEXT: &str = "llama.cpp: context";
const LLAMA_SPEC: &str = "llama.cpp: speculative decoding";

/// llama.cpp model-loading and context parameters. Unset values keep llama.cpp's
/// defaults.
#[derive(Args, Debug, Clone, Default)]
pub struct LlamaArgs {
    /// Layers to offload to the GPU [default: all]
    #[arg(long, visible_alias = "ngl", value_name = "N", env = "SHIMMY_N_GPU_LAYERS", help_heading = LLAMA_MODEL)]
    pub n_gpu_layers: Option<u32>,

    /// GPU for the whole model (--split-mode none) or for intermediate results (row)
    #[arg(long, value_name = "INDEX", help_heading = LLAMA_MODEL)]
    pub main_gpu: Option<i32>,

    /// How to spread the model over several GPUs [default: layer]
    #[arg(long, value_enum, help_heading = LLAMA_MODEL)]
    pub split_mode: Option<SplitMode>,

    /// Share of the model per GPU, e.g. 3,1
    #[arg(long, value_name = "LIST", value_delimiter = ',', help_heading = LLAMA_MODEL)]
    pub tensor_split: Vec<f32>,

    /// Devices to use, by index (see `shimmy gpu-info`) [default: all]
    #[arg(long, value_name = "LIST", value_delimiter = ',', help_heading = LLAMA_MODEL)]
    pub devices: Vec<usize>,

    /// Keep all MoE expert tensors on the CPU (saves VRAM for large MoE models)
    #[arg(long, help_heading = LLAMA_MODEL)]
    pub cpu_moe: bool,

    /// Keep the expert tensors of the first N layers on the CPU
    #[arg(long, value_name = "N", conflicts_with = "cpu_moe", help_heading = LLAMA_MODEL)]
    pub n_cpu_moe: Option<usize>,

    /// Keep tensors whose name matches this regex on the CPU (repeatable),
    /// e.g. 'blk\.(2[0-9])\.ffn_.*'
    #[arg(long, value_name = "REGEX", help_heading = LLAMA_MODEL)]
    pub cpu_tensor: Vec<String>,

    /// Read the model into memory instead of memory-mapping it. With every layer on
    /// the GPU this frees the host copy after upload; loading reads the whole file.
    #[arg(long, env = "SHIMMY_NO_MMAP", help_heading = LLAMA_MODEL)]
    pub no_mmap: bool,

    /// Lock the model in RAM so the OS cannot swap it out
    #[arg(long, env = "SHIMMY_MLOCK", help_heading = LLAMA_MODEL)]
    pub mlock: bool,

    /// Logical batch for prompt processing [default: min(ctx, 2048)]
    #[arg(long, value_name = "N", help_heading = LLAMA_CONTEXT)]
    pub batch_size: Option<u32>,

    /// Physical batch submitted to the backend [default: min(batch, 512)]
    #[arg(long, value_name = "N", help_heading = LLAMA_CONTEXT)]
    pub ubatch_size: Option<u32>,

    /// CPU threads for generation [default: physical cores]
    #[arg(long, value_name = "N", help_heading = LLAMA_CONTEXT)]
    pub threads: Option<i32>,

    /// CPU threads for prompt processing [default: --threads]
    #[arg(long, value_name = "N", help_heading = LLAMA_CONTEXT)]
    pub threads_batch: Option<i32>,

    /// Flash Attention
    #[arg(long, value_enum, default_value_t = FlashAttn::Auto, help_heading = LLAMA_CONTEXT)]
    pub flash_attn: FlashAttn,

    /// Keep the KV cache in host memory instead of VRAM
    #[arg(long, help_heading = LLAMA_CONTEXT)]
    pub no_kv_offload: bool,

    /// Don't offload host tensor operations to the GPU
    #[arg(long, help_heading = LLAMA_CONTEXT)]
    pub no_op_offload: bool,

    /// RoPE scaling method [default: from the model]
    #[arg(long, value_enum, help_heading = LLAMA_CONTEXT)]
    pub rope_scaling: Option<RopeScaling>,

    /// RoPE base frequency [default: from the model]
    #[arg(long, value_name = "F", help_heading = LLAMA_CONTEXT)]
    pub rope_freq_base: Option<f32>,

    /// RoPE frequency scale; e.g. 0.25 stretches the context 4x [default: from the model]
    #[arg(long, value_name = "F", help_heading = LLAMA_CONTEXT)]
    pub rope_freq_scale: Option<f32>,

    /// YaRN extrapolation mix factor [default: from the model]
    #[arg(long, value_name = "F", help_heading = LLAMA_CONTEXT)]
    pub yarn_ext_factor: Option<f32>,

    /// YaRN attention magnitude scale [default: from the model]
    #[arg(long, value_name = "F", help_heading = LLAMA_CONTEXT)]
    pub yarn_attn_factor: Option<f32>,

    /// YaRN low correction dimension [default: from the model]
    #[arg(long, value_name = "F", help_heading = LLAMA_CONTEXT)]
    pub yarn_beta_fast: Option<f32>,

    /// YaRN high correction dimension [default: from the model]
    #[arg(long, value_name = "F", help_heading = LLAMA_CONTEXT)]
    pub yarn_beta_slow: Option<f32>,

    /// YaRN original context size [default: the model's trained context]
    #[arg(long, value_name = "N", help_heading = LLAMA_CONTEXT)]
    pub yarn_orig_ctx: Option<u32>,

    /// Multi-token prediction for models that bundle MTP layers: auto (3 draft tokens), off, or 1-16 [default: auto]
    #[arg(long, value_name = "MODE", env = "SHIMMY_MTP", help_heading = LLAMA_SPEC)]
    pub mtp: Option<String>,

    /// Stop drafting once the MTP head's top probability drops below this (0-1) [default: 0]
    #[arg(long, value_name = "P", env = "SHIMMY_MTP_P_MIN", help_heading = LLAMA_SPEC)]
    pub mtp_p_min: Option<f32>,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitMode {
    /// One GPU only
    None,
    /// Whole layers per GPU
    Layer,
    /// Rows of each tensor across GPUs
    Row,
    /// Tensor parallelism
    Tensor,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlashAttn {
    /// Let llama.cpp decide per model and device
    #[default]
    Auto,
    On,
    Off,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeScaling {
    None,
    Linear,
    Yarn,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, Parser};

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn test_cli_serve_command_default() {
        let cli = Cli::try_parse_from(["shimmy", "serve"]).unwrap();
        match cli.cmd {
            Command::Serve { bind, .. } => assert_eq!(bind, "auto"),
            _ => panic!("Expected Serve command"),
        }
    }

    #[test]
    fn test_cli_serve_command_manual_bind() {
        let cli = Cli::try_parse_from(["shimmy", "serve", "--bind", "127.0.0.1:8080"]).unwrap();
        match cli.cmd {
            Command::Serve { bind, .. } => assert_eq!(bind, "127.0.0.1:8080"),
            _ => panic!("Expected Serve command"),
        }
    }

    #[test]
    fn llama_options_parse_on_model_commands_only() {
        let cli = Cli::try_parse_from([
            "shimmy",
            "serve",
            "--ngl",
            "20",
            "--no-mmap",
            "--tensor-split",
            "3,1",
            "--flash-attn",
            "off",
            "--cpu-tensor",
            "a",
            "--cpu-tensor",
            "b",
            "--model-dirs",
            "D:/m",
        ])
        .unwrap();
        let llama = &cli.cmd.engine_args().unwrap().llama;
        assert_eq!(llama.n_gpu_layers, Some(20));
        assert!(llama.no_mmap);
        assert_eq!(llama.tensor_split, vec![3.0, 1.0]);
        assert_eq!(llama.flash_attn, FlashAttn::Off);
        assert_eq!(llama.cpu_tensor, vec!["a", "b"]);
        assert_eq!(cli.global.model_dirs.as_deref(), Some("D:/m"));

        // Global options work before or after the subcommand; engine options don't
        // apply to commands that never load a model.
        assert!(Cli::try_parse_from(["shimmy", "--model-dirs", "D:/m", "list"]).is_ok());
        assert!(Cli::try_parse_from(["shimmy", "list", "--no-mmap"]).is_err());
    }

    #[test]
    fn test_cli_list_command() {
        let cli = Cli::try_parse_from(["shimmy", "list"]).unwrap();
        assert!(matches!(cli.cmd, Command::List { short: false }));
    }

    #[test]
    fn test_cli_list_short_command() {
        let cli = Cli::try_parse_from(["shimmy", "list", "--short"]).unwrap();
        assert!(matches!(cli.cmd, Command::List { short: true }));

        let cli = Cli::try_parse_from(["shimmy", "list", "-s"]).unwrap();
        assert!(matches!(cli.cmd, Command::List { short: true }));
    }

    #[test]
    fn test_cli_generate_command() {
        let cli = Cli::try_parse_from([
            "shimmy",
            "generate",
            "model",
            "--prompt",
            "test",
            "--max-tokens",
            "100",
        ])
        .unwrap();
        match cli.cmd {
            Command::Generate {
                name,
                prompt,
                max_tokens,
                ..
            } => {
                assert_eq!(name, "model");
                assert_eq!(prompt, "test");
                assert_eq!(max_tokens, 100);
            }
            _ => panic!("Expected Generate command"),
        }
    }

    #[test]
    fn test_cli_discover_command() {
        let cli = Cli::try_parse_from(["shimmy", "discover"]).unwrap();
        assert!(matches!(cli.cmd, Command::Discover { .. }));
    }

    #[test]
    fn test_cli_probe_command() {
        let cli = Cli::try_parse_from(["shimmy", "probe", "test-model"]).unwrap();
        match cli.cmd {
            Command::Probe { name, .. } => assert_eq!(name, "test-model"),
            _ => panic!("Expected Probe command"),
        }
    }

    #[test]
    fn test_cli_bench_command() {
        let cli =
            Cli::try_parse_from(["shimmy", "bench", "test-model", "--max-tokens", "128"]).unwrap();
        match cli.cmd {
            Command::Bench {
                name, max_tokens, ..
            } => {
                assert_eq!(name, "test-model");
                assert_eq!(max_tokens, 128);
            }
            _ => panic!("Expected Bench command"),
        }
    }

    #[test]
    fn test_cli_bench_command_default_tokens() {
        let cli = Cli::try_parse_from(["shimmy", "bench", "test-model"]).unwrap();
        match cli.cmd {
            Command::Bench {
                name, max_tokens, ..
            } => {
                assert_eq!(name, "test-model");
                assert_eq!(max_tokens, 64); // Default value
            }
            _ => panic!("Expected Bench command"),
        }
    }
}
