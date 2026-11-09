//! Minimal GGUF header reader: the metadata shimmy needs before loading a model
//! (architecture, kind, chat template, BOS/EOS, ...), without reading tensors or
//! depending on an engine.
//!
//! Layout (GGUF v2/v3, little endian): magic `GGUF`, u32 version, u64 tensor count,
//! u64 KV count, then KV pairs `{string key, u32 type, value}`; strings are
//! `{u64 len, bytes}`; arrays are `{u32 elem type, u64 len, elems}`.

use std::collections::HashMap;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
/// Sanity limit for a single string (chat templates are a few KB).
const MAX_STRING: u64 = 16 * 1024 * 1024;

/// Byte width of fixed-size GGUF value types; `None` for string/array/unknown.
fn fixed_size(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1), // u8, i8, bool
        2 | 3 => Some(2),     // u16, i16
        4..=6 => Some(4),     // u32, i32, f32
        10..=12 => Some(8),   // u64, i64, f64
        _ => None,
    }
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u64(r)?;
    if len > MAX_STRING {
        return Err(invalid("GGUF string too long"));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_string<R: Read + Seek>(r: &mut R) -> io::Result<()> {
    let len = read_u64(r)?;
    r.seek(SeekFrom::Current(
        i64::try_from(len).map_err(|_| invalid("GGUF string too long"))?,
    ))?;
    Ok(())
}

fn skip_value<R: Read + Seek>(r: &mut R, ty: u32) -> io::Result<()> {
    if let Some(n) = fixed_size(ty) {
        r.seek(SeekFrom::Current(n as i64))?;
        return Ok(());
    }
    match ty {
        GGUF_TYPE_STRING => skip_string(r),
        GGUF_TYPE_ARRAY => {
            let elem = read_u32(r)?;
            let count = read_u64(r)?;
            if let Some(n) = fixed_size(elem) {
                let bytes = n
                    .checked_mul(count)
                    .and_then(|b| i64::try_from(b).ok())
                    .ok_or_else(|| invalid("GGUF array too large"))?;
                r.seek(SeekFrom::Current(bytes))?;
                Ok(())
            } else {
                // Arrays of strings (tokenizer vocab) or nested arrays.
                for _ in 0..count {
                    skip_value(r, elem)?;
                }
                Ok(())
            }
        }
        _ => Err(invalid("unknown GGUF value type")),
    }
}

fn read_uint<R: Read>(r: &mut R, ty: u32) -> io::Result<Option<u64>> {
    let n = fixed_size(ty).unwrap_or(0);
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf[..n as usize])?;
    let v = u64::from_le_bytes(buf);
    Ok(match ty {
        0 | 2 | 4 | 10 => Some(v), // unsigned
        // signed: only non-negative values are meaningful counts
        1 | 3 | 5 | 11 => (v & (1u64 << (n * 8 - 1)) == 0).then_some(v),
        _ => None,
    })
}

/// What a GGUF file is, judged from its metadata rather than its file name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufKind {
    /// Text-generation model (chat / instruct / base).
    TextGeneration,
    /// Embedding model (`<arch>.pooling_type` set).
    Embedding,
    /// Vision/audio projector for a multimodal model (`general.type = mmproj`, `clip`).
    Mmproj,
    /// LoRA / control-vector adapter (`general.type = adapter`).
    Adapter,
    /// No tokenizer or a non-text architecture (image, speech, ...).
    Other,
}

/// Header metadata shimmy uses before loading a model. Read in one pass; the
/// tokenizer vocabulary is skipped except for the BOS/EOS strings.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GgufInfo {
    pub architecture: Option<String>,
    /// `general.type` (`model`, `mmproj`, `adapter`).
    pub general_type: Option<String>,
    pub name: Option<String>,
    /// `general.size_label`, e.g. `9.2B`.
    pub size_label: Option<String>,
    /// `general.file_type` (llama.cpp `llama_ftype`).
    pub file_type: Option<u32>,
    pub context_length: Option<u64>,
    pub nextn_predict_layers: u32,
    pub pooling_type: Option<u64>,
    pub vocab_size: Option<u64>,
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub chat_template: Option<String>,
}

/// Architectures llama.cpp can load that do not generate text.
const NON_TEXT_ARCHS: &[&str] = &[
    "clip",
    "wavtokenizer-dec",
    "t5encoder",
    "qwen3tts",
    "pockettts",
    "cohere_asr",
    "whisper",
];

impl GgufInfo {
    pub fn kind(&self) -> GgufKind {
        let arch = self.architecture.as_deref().unwrap_or("");
        match self.general_type.as_deref() {
            Some("mmproj") => return GgufKind::Mmproj,
            Some("adapter") => return GgufKind::Adapter,
            _ => {}
        }
        if arch == "clip" {
            return GgufKind::Mmproj;
        }
        if self.vocab_size.is_none() || NON_TEXT_ARCHS.contains(&arch) {
            return GgufKind::Other;
        }
        if self.pooling_type.is_some_and(|p| p != 0) {
            return GgufKind::Embedding;
        }
        GgufKind::TextGeneration
    }

    /// `general.file_type` as a quantization name (`Q4_K_S`, `F16`, ...).
    pub fn quantization(&self) -> Option<&'static str> {
        Some(match self.file_type? {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            7 => "Q8_0",
            8 => "Q5_0",
            9 => "Q5_1",
            10 => "Q2_K",
            11 => "Q3_K_S",
            12 => "Q3_K_M",
            13 => "Q3_K_L",
            14 => "Q4_K_S",
            15 => "Q4_K_M",
            16 => "Q5_K_S",
            17 => "Q5_K_M",
            18 => "Q6_K",
            19 => "IQ2_XXS",
            20 => "IQ2_XS",
            21 => "Q2_K_S",
            22 => "IQ3_XS",
            23 => "IQ3_XXS",
            24 => "IQ1_S",
            25 => "IQ4_NL",
            26 => "IQ3_S",
            27 => "IQ3_M",
            28 => "IQ2_S",
            29 => "IQ2_M",
            30 => "IQ4_XS",
            31 => "IQ1_M",
            32 => "BF16",
            36 => "TQ1_0",
            37 => "TQ2_0",
            38 => "MXFP4_MOE",
            _ => return None,
        })
    }
}

fn read_scalar_u64<R: Read>(r: &mut R, ty: u32) -> io::Result<Option<u64>> {
    if matches!(ty, 0..=5 | 10 | 11) {
        read_uint(r, ty)
    } else {
        skip_fixed(r, ty).map(|_| None)
    }
}

fn skip_fixed<R: Read>(r: &mut R, ty: u32) -> io::Result<()> {
    let n = fixed_size(ty).ok_or_else(|| invalid("not a fixed-size GGUF value"))?;
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf[..n as usize])
}

/// Read the header metadata from a GGUF stream.
pub fn read_info<R: Read + Seek>(r: &mut R) -> io::Result<GgufInfo> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(invalid("not a GGUF file"));
    }
    if read_u32(r)? < 2 {
        return Err(invalid("GGUF v1 is not supported"));
    }
    let _n_tensors = read_u64(r)?;
    let n_kv = read_u64(r)?;

    let mut info = GgufInfo::default();
    // Keys under the architecture prefix may come before `general.architecture`,
    // so collect them by suffix and resolve the prefix afterwards.
    let mut arch_keys: Vec<(String, u64)> = Vec::new();
    let mut tokens_at: Option<u64> = None;
    let (mut bos_id, mut eos_id) = (None, None);

    for _ in 0..n_kv {
        let key = read_string(r)?;
        let ty = read_u32(r)?;
        match key.as_str() {
            "general.architecture"
            | "general.type"
            | "general.name"
            | "general.size_label"
            | "tokenizer.chat_template"
                if ty == GGUF_TYPE_STRING =>
            {
                let v = read_string(r)?;
                match key.as_str() {
                    "general.architecture" => info.architecture = Some(v),
                    "general.type" => info.general_type = Some(v),
                    "general.name" => info.name = Some(v),
                    "general.size_label" => info.size_label = Some(v),
                    _ => info.chat_template = Some(v),
                }
            }
            "general.file_type" if fixed_size(ty).is_some() => {
                info.file_type = read_scalar_u64(r, ty)?.and_then(|v| u32::try_from(v).ok());
            }
            "tokenizer.ggml.bos_token_id" if fixed_size(ty).is_some() => {
                bos_id = read_scalar_u64(r, ty)?;
            }
            "tokenizer.ggml.eos_token_id" if fixed_size(ty).is_some() => {
                eos_id = read_scalar_u64(r, ty)?;
            }
            "tokenizer.ggml.tokens" if ty == GGUF_TYPE_ARRAY => {
                tokens_at = Some(r.stream_position()?);
                let elem = read_u32(r)?;
                let count = read_u64(r)?;
                if elem == GGUF_TYPE_STRING {
                    info.vocab_size = Some(count);
                }
                r.seek(SeekFrom::Start(tokens_at.unwrap_or_default()))?;
                skip_value(r, ty)?;
            }
            _ if fixed_size(ty).is_some()
                && [".context_length", ".nextn_predict_layers", ".pooling_type"]
                    .iter()
                    .any(|s| key.ends_with(s)) =>
            {
                if let Some(v) = read_scalar_u64(r, ty)? {
                    arch_keys.push((key, v));
                }
            }
            _ => skip_value(r, ty)?,
        }
    }

    if let Some(arch) = info.architecture.clone() {
        for (key, v) in arch_keys {
            match key.strip_prefix(&arch).and_then(|k| k.strip_prefix('.')) {
                Some("context_length") => info.context_length = Some(v),
                Some("nextn_predict_layers") => {
                    info.nextn_predict_layers = u32::try_from(v).unwrap_or(0)
                }
                Some("pooling_type") => info.pooling_type = Some(v),
                _ => {}
            }
        }
    }

    // Resolve the BOS/EOS strings with a second walk over the vocabulary.
    if let (Some(at), Some(n)) = (tokens_at, info.vocab_size) {
        let wanted = bos_id.into_iter().chain(eos_id).filter(|&id| id < n).max();
        if let Some(last) = wanted {
            r.seek(SeekFrom::Start(at + 4 + 8))?;
            for id in 0..=last {
                if Some(id) == bos_id || Some(id) == eos_id {
                    let s = read_string(r)?;
                    if Some(id) == bos_id {
                        info.bos_token = Some(s.clone());
                    }
                    if Some(id) == eos_id {
                        info.eos_token = Some(s);
                    }
                } else {
                    skip_string(r)?;
                }
            }
        }
    }
    Ok(info)
}

/// Header metadata for a GGUF file, cached per path (invalidated when the file's
/// size or modification time changes). `None` for unreadable / non-GGUF files.
pub fn info(path: &Path) -> Option<Arc<GgufInfo>> {
    type Key = (PathBuf, u64, Option<std::time::SystemTime>);
    type Cache = Mutex<HashMap<PathBuf, (Key, Option<Arc<GgufInfo>>)>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let meta = std::fs::metadata(path).ok()?;
    let key: Key = (path.to_path_buf(), meta.len(), meta.modified().ok());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some((k, hit)) = cache.lock().ok()?.get(path) {
        if *k == key {
            return hit.clone();
        }
    }
    let value = std::fs::File::open(path)
        .ok()
        .and_then(|f| read_info(&mut BufReader::new(f)).ok())
        .map(Arc::new);
    cache
        .lock()
        .ok()?
        .insert(path.to_path_buf(), (key, value.clone()));
    value
}

/// Shape facts and per-tensor byte sizes, for estimating memory before loading.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GgufLayout {
    pub architecture: String,
    /// `<arch>.block_count` (includes bundled NextN/MTP layers).
    pub n_layer: u32,
    pub n_embd: u64,
    pub vocab_size: u64,
    /// KV heads per layer (`attention.head_count_kv`, a scalar or per-layer array);
    /// 0 marks a layer without attention (recurrent / hybrid models).
    pub n_head_kv: Vec<u64>,
    pub n_head: Vec<u64>,
    pub key_length: Option<u64>,
    pub value_length: Option<u64>,
    /// Hybrid models with attention every N layers (Qwen3.5 Gated DeltaNet).
    pub full_attention_interval: Option<u64>,
    /// `attention.recurrent_layers`: per layer, true for a recurrent (non-attention) block.
    pub recurrent_layers: Vec<bool>,
    /// SSM / linear-attention state shape (`ssm.*`).
    pub ssm_inner_size: u64,
    pub ssm_state_size: u64,
    pub ssm_conv_kernel: u64,
    pub ssm_group_count: u64,
    pub nextn_predict_layers: u32,
    /// `(name, bytes)` for every tensor.
    pub tensors: Vec<(String, u64)>,
}

impl GgufLayout {
    fn per_layer(v: &[u64], n: usize) -> Vec<u64> {
        match v {
            [] => vec![0; n],
            [x] => vec![*x; n],
            _ => v
                .iter()
                .copied()
                .chain(std::iter::repeat(0))
                .take(n)
                .collect(),
        }
    }

    /// Attention layers among the first `n` blocks and their KV width (elements per
    /// token for K and for V).
    pub fn kv_per_token(&self, layers: std::ops::Range<usize>) -> (u64, u64) {
        let n = self.n_layer as usize;
        let heads_kv = Self::per_layer(&self.n_head_kv, n);
        let heads = Self::per_layer(&self.n_head, n);
        let (mut k, mut v) = (0u64, 0u64);
        for il in layers.filter(|&il| il < n) {
            if let Some(&recurrent) = self.recurrent_layers.get(il) {
                if recurrent {
                    continue;
                }
            } else if let Some(interval) = self.full_attention_interval.filter(|&i| i > 1) {
                if !(il as u64 + 1).is_multiple_of(interval) {
                    continue;
                }
            }
            let kv = heads_kv[il];
            if kv == 0 {
                continue;
            }
            let head_dim = self.n_embd / heads[il].max(1);
            k += kv * self.key_length.unwrap_or(head_dim);
            v += kv * self.value_length.unwrap_or(head_dim);
        }
        (k, v)
    }

    /// Bytes of recurrent state per sequence (Mamba / Gated DeltaNet layers):
    /// the SSM state plus the convolution window, in F32.
    pub fn recurrent_state_bytes(&self) -> u64 {
        let layers = self.recurrent_layers.iter().filter(|&&r| r).count() as u64;
        let layers = if layers == 0 && self.ssm_inner_size > 0 && self.recurrent_layers.is_empty() {
            u64::from(self.n_layer) // pure SSM models
        } else {
            layers
        };
        let conv_channels = self.ssm_inner_size + 2 * self.ssm_group_count * self.ssm_state_size;
        let per_layer = self.ssm_inner_size * self.ssm_state_size
            + self.ssm_conv_kernel.saturating_sub(1) * conv_channels;
        layers * per_layer * 4
    }
}

fn read_numbers<R: Read + Seek>(r: &mut R, ty: u32) -> io::Result<Vec<u64>> {
    if ty == GGUF_TYPE_ARRAY {
        let elem = read_u32(r)?;
        let count = read_u64(r)?;
        if fixed_size(elem).is_none() || count > 1 << 20 {
            for _ in 0..count {
                skip_value(r, elem)?;
            }
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(count as usize);
        for _ in 0..count {
            out.push(if elem == 7 {
                // bool
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                u64::from(b[0])
            } else {
                read_scalar_u64(r, elem)?.unwrap_or(0)
            });
        }
        Ok(out)
    } else if fixed_size(ty).is_some() {
        Ok(read_scalar_u64(r, ty)?.into_iter().collect())
    } else {
        skip_value(r, ty).map(|()| Vec::new())
    }
}

/// Read the shape metadata and tensor table of a GGUF stream; `file_len` sizes the
/// last tensor.
pub fn read_layout<R: Read + Seek>(r: &mut R, file_len: u64) -> io::Result<GgufLayout> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(invalid("not a GGUF file"));
    }
    if read_u32(r)? < 2 {
        return Err(invalid("GGUF v1 is not supported"));
    }
    let n_tensors = read_u64(r)?;
    let n_kv = read_u64(r)?;
    let mut layout = GgufLayout::default();
    let mut alignment = 32u64;
    let mut arch_keys: Vec<(String, Vec<u64>)> = Vec::new();
    const SUFFIXES: [&str; 13] = [
        ".attention.recurrent_layers",
        ".ssm.inner_size",
        ".ssm.state_size",
        ".ssm.conv_kernel",
        ".ssm.group_count",
        ".block_count",
        ".embedding_length",
        ".attention.head_count_kv",
        ".attention.head_count",
        ".attention.key_length",
        ".attention.value_length",
        ".full_attention_interval",
        ".nextn_predict_layers",
    ];
    for _ in 0..n_kv {
        let key = read_string(r)?;
        let ty = read_u32(r)?;
        if key == "general.architecture" && ty == GGUF_TYPE_STRING {
            layout.architecture = read_string(r)?;
        } else if key == "general.alignment" {
            alignment = read_numbers(r, ty)?.first().copied().unwrap_or(32).max(1);
        } else if key == "tokenizer.ggml.tokens" && ty == GGUF_TYPE_ARRAY {
            let at = r.stream_position()?;
            let _elem = read_u32(r)?;
            layout.vocab_size = read_u64(r)?;
            r.seek(SeekFrom::Start(at))?;
            skip_value(r, ty)?;
        } else if SUFFIXES.iter().any(|s| key.ends_with(s)) {
            let v = read_numbers(r, ty)?;
            arch_keys.push((key, v));
        } else {
            skip_value(r, ty)?;
        }
    }
    let arch = layout.architecture.clone();
    for (key, v) in arch_keys {
        let Some(k) = key.strip_prefix(&arch).and_then(|k| k.strip_prefix('.')) else {
            continue;
        };
        let first = v.first().copied();
        match k {
            "block_count" => layout.n_layer = first.unwrap_or(0) as u32,
            "embedding_length" => layout.n_embd = first.unwrap_or(0),
            "attention.head_count_kv" => layout.n_head_kv = v,
            "attention.head_count" => layout.n_head = v,
            "attention.key_length" => layout.key_length = first,
            "attention.value_length" => layout.value_length = first,
            "full_attention_interval" => layout.full_attention_interval = first,
            "nextn_predict_layers" => layout.nextn_predict_layers = first.unwrap_or(0) as u32,
            "attention.recurrent_layers" => {
                layout.recurrent_layers = v.iter().map(|&b| b != 0).collect()
            }
            "ssm.inner_size" => layout.ssm_inner_size = first.unwrap_or(0),
            "ssm.state_size" => layout.ssm_state_size = first.unwrap_or(0),
            "ssm.conv_kernel" => layout.ssm_conv_kernel = first.unwrap_or(0),
            "ssm.group_count" => layout.ssm_group_count = first.unwrap_or(0),
            _ => {}
        }
    }
    if layout.n_head_kv.is_empty() {
        layout.n_head_kv = layout.n_head.clone();
    }

    // Tensor infos: name, n_dims, dims, type, offset (relative to the data section).
    let mut offsets: Vec<(String, u64)> = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = read_string(r)?;
        let n_dims = read_u32(r)?;
        r.seek(SeekFrom::Current(8 * i64::from(n_dims)))?;
        let _ty = read_u32(r)?;
        offsets.push((name, read_u64(r)?));
    }
    let header_end = r.stream_position()?;
    let data_start = header_end.div_ceil(alignment) * alignment;
    let data_len = file_len.saturating_sub(data_start);
    let mut order: Vec<usize> = (0..offsets.len()).collect();
    order.sort_by_key(|&i| offsets[i].1);
    let mut sizes = vec![0u64; offsets.len()];
    for (pos, &i) in order.iter().enumerate() {
        let end = order.get(pos + 1).map_or(data_len, |&next| offsets[next].1);
        sizes[i] = end.saturating_sub(offsets[i].1);
    }
    layout.tensors = offsets
        .into_iter()
        .zip(sizes)
        .map(|((name, _), size)| (name, size))
        .collect();
    Ok(layout)
}

/// Shape and tensor table of a GGUF file (not cached; used once at startup).
pub fn layout(path: &Path) -> io::Result<GgufLayout> {
    let len = std::fs::metadata(path)?.len();
    read_layout(&mut BufReader::new(std::fs::File::open(path)?), len)
}

/// Number of bundled multi-token-prediction (NextN / MTP) layers; 0 when absent.
pub fn nextn_predict_layers(path: &Path) -> u32 {
    info(path).map_or(0, |i| i.nextn_predict_layers)
}

/// The model's `tokenizer.chat_template` (Jinja).
pub fn chat_template(path: &Path) -> Option<String> {
    info(path)?.chat_template.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn string(buf: &mut Vec<u8>, s: &str) {
        buf.extend((s.len() as u64).to_le_bytes());
        buf.extend(s.as_bytes());
    }

    type WriteValue<'a> = &'a dyn Fn(&mut Vec<u8>);

    fn header(kvs: &[(&str, WriteValue)]) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend((kvs.len() as u64).to_le_bytes());
        for (key, write) in kvs {
            string(&mut b, key);
            write(&mut b);
        }
        b
    }

    #[test]
    fn finds_template_after_skipping_scalars_and_string_arrays() {
        let data = header(&[
            ("general.architecture", &|b: &mut Vec<u8>| {
                b.extend(GGUF_TYPE_STRING.to_le_bytes());
                string(b, "llama");
            }),
            ("llama.block_count", &|b: &mut Vec<u8>| {
                b.extend(4u32.to_le_bytes());
                b.extend(28u32.to_le_bytes());
            }),
            ("tokenizer.ggml.tokens", &|b: &mut Vec<u8>| {
                b.extend(GGUF_TYPE_ARRAY.to_le_bytes());
                b.extend(GGUF_TYPE_STRING.to_le_bytes());
                b.extend(3u64.to_le_bytes());
                for t in ["<s>", "你好", "</s>"] {
                    string(b, t);
                }
            }),
            ("tokenizer.ggml.scores", &|b: &mut Vec<u8>| {
                b.extend(GGUF_TYPE_ARRAY.to_le_bytes());
                b.extend(6u32.to_le_bytes());
                b.extend(3u64.to_le_bytes());
                b.extend([0u8; 12]);
            }),
            ("tokenizer.chat_template", &|b: &mut Vec<u8>| {
                b.extend(GGUF_TYPE_STRING.to_le_bytes());
                string(b, "{{ bos_token }}{% for m in messages %}{% endfor %}");
            }),
            ("tokenizer.ggml.bos_token_id", &|b: &mut Vec<u8>| {
                b.extend(4u32.to_le_bytes());
                b.extend(0u32.to_le_bytes());
            }),
            ("tokenizer.ggml.eos_token_id", &|b: &mut Vec<u8>| {
                b.extend(4u32.to_le_bytes());
                b.extend(2u32.to_le_bytes());
            }),
        ]);
        let info = read_info(&mut Cursor::new(data)).unwrap();
        assert_eq!(
            info.chat_template.as_deref(),
            Some("{{ bos_token }}{% for m in messages %}{% endfor %}")
        );
        assert_eq!(info.architecture.as_deref(), Some("llama"));
        assert_eq!(info.vocab_size, Some(3));
        assert_eq!(info.bos_token.as_deref(), Some("<s>"));
        assert_eq!(info.eos_token.as_deref(), Some("</s>"));
        assert_eq!(info.kind(), GgufKind::TextGeneration);
    }

    fn u32_kv(v: u32) -> impl Fn(&mut Vec<u8>) {
        move |b: &mut Vec<u8>| {
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        }
    }

    fn str_kv(v: &'static str) -> impl Fn(&mut Vec<u8>) {
        move |b: &mut Vec<u8>| {
            b.extend(GGUF_TYPE_STRING.to_le_bytes());
            string(b, v);
        }
    }

    fn tokens_kv(b: &mut Vec<u8>) {
        b.extend(GGUF_TYPE_ARRAY.to_le_bytes());
        b.extend(GGUF_TYPE_STRING.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        string(b, "a");
    }

    #[test]
    fn arch_prefixed_keys_resolve_even_before_architecture() {
        let mtp = u32_kv(1);
        let ctx = u32_kv(262_144);
        let arch = str_kv("qwen35");
        let ftype = u32_kv(14);
        let data = header(&[
            ("qwen35.nextn_predict_layers", &mtp),
            ("general.architecture", &arch),
            ("qwen35.context_length", &ctx),
            ("general.file_type", &ftype),
            ("tokenizer.ggml.tokens", &tokens_kv),
        ]);
        let info = read_info(&mut Cursor::new(data)).unwrap();
        assert_eq!(info.nextn_predict_layers, 1);
        assert_eq!(info.context_length, Some(262_144));
        assert_eq!(info.quantization(), Some("Q4_K_S"));
        assert_eq!(info.bos_token, None);
    }

    #[test]
    fn kinds_from_metadata() {
        let clip = str_kv("clip");
        let mmproj = str_kv("mmproj");
        let qwen3 = str_kv("qwen3");
        let pool = u32_kv(3);
        let image = str_kv("lumina2");

        let info = |kvs: &[(&str, WriteValue)]| read_info(&mut Cursor::new(header(kvs))).unwrap();
        assert_eq!(
            info(&[("general.architecture", &clip), ("general.type", &mmproj)]).kind(),
            GgufKind::Mmproj
        );
        assert_eq!(
            info(&[
                ("general.architecture", &qwen3),
                ("qwen3.pooling_type", &pool),
                ("tokenizer.ggml.tokens", &tokens_kv),
            ])
            .kind(),
            GgufKind::Embedding
        );
        assert_eq!(
            info(&[("general.architecture", &image)]).kind(),
            GgufKind::Other
        );
    }

    #[test]
    fn absent_key_and_non_gguf_are_handled() {
        let data = header(&[("general.name", &|b: &mut Vec<u8>| {
            b.extend(GGUF_TYPE_STRING.to_le_bytes());
            string(b, "x");
        })]);
        assert_eq!(
            read_info(&mut Cursor::new(data)).unwrap().chat_template,
            None
        );
        assert!(read_info(&mut Cursor::new(b"NOPE....".to_vec())).is_err());
        assert!(chat_template(Path::new("/definitely/not/here.gguf")).is_none());
        assert!(info(Path::new("/definitely/not/here.gguf")).is_none());
    }
}
