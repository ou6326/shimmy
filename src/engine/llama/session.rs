//! A model's resident llama.cpp context and the prompt it already holds.
//!
//! Each request keeps the longest prefix it shares with the previous one and
//! decodes only the rest, so a multi-turn chat no longer re-reads its whole
//! history every turn.
//!
//! Attention KV can be cut at any position. Recurrent and hybrid models
//! (Mamba, RWKV, Qwen3.5's Gated DeltaNet) cannot: their state only describes the
//! last token. For those, prefill saves partial-state checkpoints and a rewind
//! restores the latest one at or before the shared prefix.

use anyhow::{anyhow, Context as _, Result};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::speculative::MtpSpeculative;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::{LlamaStateSeqFlags, SeqState};
use tracing::debug;

/// A checkpoint this many tokens before the end of every prompt. The next turn
/// of a chat diverges inside the previous generation prompt: Qwen3.5 opens the
/// reply with an empty `<think>\n\n</think>\n\n` that the history rendering of
/// that reply leaves out, 4 tokens before the prompt's end. A recurrent-state
/// checkpoint is ~50 MB for a 9B model, so they are taken sparingly.
const CHECKPOINT_TAIL: usize = 8;
/// Further checkpoints every this many tokens of a long prompt.
const CHECKPOINT_EVERY: usize = 4096;
const MAX_CHECKPOINTS: usize = 8;

pub(super) enum Ctx {
    Plain(LlamaContext<'static>),
    Mtp(MtpSpeculative<'static>),
}

pub(super) struct Session {
    pub ctx: Ctx,
    /// Tokens whose state is in sequence 0: position `i` holds `cached[i]`.
    pub cached: Vec<LlamaToken>,
    /// `(n, state)`: partial (recurrent) state after decoding `cached[..n]`,
    /// ascending by `n`.
    checkpoints: Vec<(usize, SeqState)>,
    /// The model's state cannot be truncated at arbitrary positions.
    recurrent: bool,
}

impl Ctx {
    pub fn target(&mut self) -> &mut LlamaContext<'static> {
        match self {
            Ctx::Plain(ctx) => ctx,
            Ctx::Mtp(spec) => spec.target_context_mut(),
        }
    }

    fn target_ref(&self) -> &LlamaContext<'static> {
        match self {
            Ctx::Plain(ctx) => ctx,
            Ctx::Mtp(spec) => spec.target_context(),
        }
    }

    /// Drop positions `>= n` from the target and (for MTP) the draft context.
    fn truncate(&mut self, n: usize) -> Result<()> {
        let p0 = Some(u32::try_from(n)?);
        self.target()
            .kv_cache_seq_rm(0, p0, None)
            .map_err(|e| anyhow!("{e}"))?;
        if let Ctx::Mtp(spec) = self {
            spec.draft_context_mut()
                .kv_cache_seq_rm(0, p0, None)
                .map_err(|e| anyhow!("{e}"))?;
        }
        Ok(())
    }

    fn clear(&mut self) {
        self.target().clear_kv_cache();
        if let Ctx::Mtp(spec) = self {
            spec.draft_context_mut().clear_kv_cache();
        }
    }

    /// Decode one prefill batch; MTP's draft head sees it right after the target.
    fn decode(&mut self, batch: &mut LlamaBatch) -> Result<()> {
        match self {
            Ctx::Plain(ctx) => ctx.decode(batch).context("prompt decode failed"),
            Ctx::Mtp(spec) => {
                spec.target_context_mut()
                    .decode(batch)
                    .context("prompt decode failed")?;
                spec.process(batch).map_err(|e| anyhow!("MTP: {e}"))
            }
        }
    }
}

impl Session {
    pub fn new(ctx: Ctx, recurrent: bool) -> Self {
        Self {
            ctx,
            cached: Vec::new(),
            checkpoints: Vec::new(),
            recurrent,
        }
    }

    /// Forget everything; the next request starts from an empty context.
    pub fn clear(&mut self) {
        self.ctx.clear();
        self.cached.clear();
        self.checkpoints.clear();
    }

    /// Whether the target holds exactly `cached` (positions `0..cached.len()`).
    fn in_sync(&self) -> bool {
        let max = self.ctx.target_ref().kv_cache_seq_pos_max(0);
        i64::from(max) + 1 == self.cached.len() as i64
    }

    /// Keep the longest cached prefix of `tokens` and return its length. The last
    /// prompt token is always decoded again, since sampling needs its logits.
    pub fn reuse(&mut self, tokens: &[LlamaToken]) -> usize {
        let common = self
            .cached
            .iter()
            .zip(tokens)
            .take_while(|(a, b)| a == b)
            .count()
            .min(tokens.len().saturating_sub(1));
        let kept = self.rewind(common);
        debug!(
            cached = self.cached.len(),
            common,
            kept,
            checkpoints = self.checkpoints.len(),
            "prefix reuse"
        );
        kept
    }

    /// Rewind the context to at most `n` tokens; returns the length kept.
    fn rewind(&mut self, n: usize) -> usize {
        if n == self.cached.len() && self.in_sync() {
            return n;
        }
        let kept = if n == 0 {
            None
        } else if !self.recurrent {
            self.ctx.truncate(n).ok().map(|()| n)
        } else {
            self.restore_checkpoint(n)
        };
        match kept {
            Some(k) => {
                self.cached.truncate(k);
                self.checkpoints.retain(|(p, _)| *p <= k);
                if self.in_sync() {
                    return k;
                }
                tracing::warn!("llama.cpp context out of sync after rewind; clearing it");
            }
            None if n > 0 => debug!("no usable checkpoint at or before {n}; clearing context"),
            None => {}
        }
        self.clear();
        0
    }

    /// Restore the latest checkpoint at or before `n`, then cut the attention KV.
    fn restore_checkpoint(&mut self, n: usize) -> Option<usize> {
        let idx = self.checkpoints.iter().rposition(|(p, _)| *p <= n)?;
        let (pos, ref state) = self.checkpoints[idx];
        let result = self
            .ctx
            .target()
            .state_seq_set(state, 0)
            .map_err(|e| anyhow!("{e}"))
            .and_then(|()| self.ctx.truncate(pos));
        match result {
            Ok(()) => Some(pos),
            Err(e) => {
                tracing::warn!("restoring checkpoint at {pos} failed: {e:#}");
                None
            }
        }
    }

    /// Decode `tokens[from..]` (with `from` from [`Self::reuse`]), producing logits
    /// for the last token only, and append them to `cached`.
    pub fn prefill(&mut self, tokens: &[LlamaToken], from: usize, n_batch: usize) -> Result<()> {
        let len = tokens.len();
        let mut cuts: Vec<usize> = Vec::new();
        if self.recurrent {
            cuts.extend((1..).map(|i| i * CHECKPOINT_EVERY).take_while(|&c| c < len));
            cuts.push(len.saturating_sub(CHECKPOINT_TAIL));
            cuts.retain(|&c| c > from && c < len);
            cuts.sort_unstable();
            cuts.dedup();
        }
        let mut cuts = cuts.into_iter().peekable();

        let mut batch = LlamaBatch::new(n_batch, 1);
        let mut pos = from;
        while pos < len {
            let mut end = (pos + n_batch).min(len);
            if let Some(&cut) = cuts.peek() {
                end = end.min(cut);
            }
            batch.clear();
            for (i, &token) in tokens.iter().enumerate().take(end).skip(pos) {
                batch.add(token, i as i32, &[0], i == len - 1)?;
            }
            self.ctx.decode(&mut batch)?;
            self.cached.extend_from_slice(&tokens[pos..end]);
            pos = end;
            if cuts.peek() == Some(&pos) {
                cuts.next();
                self.checkpoint(pos)?;
            }
        }
        Ok(())
    }

    fn checkpoint(&mut self, pos: usize) -> Result<()> {
        let state = self
            .ctx
            .target()
            .state_seq_get(0, LlamaStateSeqFlags::PARTIAL_ONLY)
            .map_err(|e| anyhow!("saving checkpoint at {pos} failed: {e}"))?;
        debug!(pos, bytes = state.byte_len(), "checkpoint");
        self.checkpoints.push((pos, state));
        if self.checkpoints.len() > MAX_CHECKPOINTS {
            self.checkpoints.remove(0);
        }
        Ok(())
    }

    /// After generation: drop rows the target decoded beyond `cached` (an MTP
    /// verify batch cut short by a stop). Clears the context if that fails.
    pub fn settle(&mut self) {
        if self.in_sync() {
            return;
        }
        let n = self.cached.len();
        if self.ctx.truncate(n).is_err() || !self.in_sync() {
            tracing::warn!("llama.cpp context out of sync after generation; clearing it");
            self.clear();
        }
    }
}
