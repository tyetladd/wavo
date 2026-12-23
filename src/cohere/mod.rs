// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Cohere Transcribe 2 (`cohere_v2`): Parakeet's log-mel frontend, a Conformer encoder and an
//! autoregressive decoder told the language in its prompt, as transcribe.cpp's
//! `src/arch/cohere_v2/`, on the CPU or with the encoder outside. A CTC head on a middle block
//! gives the tokens their times.

mod align;
mod cpu;

use crate::ane::Target;
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::half;
use crate::parakeet::frontend::{self, Frontend};
use crate::sentencepiece::{self, Tokenizer};
use crate::{Token, Transcript, repeat};

/// Encoder frame length: 10 ms hop × subsampling 8.
const FRAME_MS: u32 = 80;
/// `tokenizer.ggml.token_type` of the tokens that are no text.
const CONTROL: i32 = 3;

#[derive(Clone, Copy)]
struct Config {
  layers: usize,
  d: usize,
  heads: usize,
  head_dim: usize,
  d_ff: usize,
  kernel: usize,
  /// Subsampling channels.
  channels: usize,
  theta: f64,
  /// The block whose output the CTC head reads.
  ctc_layer: usize,
  dec_layers: usize,
  dec_d: usize,
  dec_heads: usize,
  dec_kv_heads: usize,
  dec_head_dim: usize,
  dec_d_ff: usize,
  dec_theta: f64,
  vocab: usize,
  /// Tokens in all, the prompt's included.
  context: usize,
  /// RMSNorm's, the same in both.
  eps: f32,
}

impl Config {
  fn load(g: &Gguf) -> Result<Self> {
    let u = |key: &str| g.get::<u32>(&format!("stt.cohere_v2.{key}")).map(|v| v as usize);
    let f = |key: &str| g.get::<f32>(&format!("stt.cohere_v2.{key}"));
    for (key, want) in [
      ("stt.frontend.type", "mel"),
      ("stt.frontend.window", "hann"),
      ("stt.frontend.normalize", "per_feature"),
      ("stt.cohere_v2.encoder.ffn_act", "swiglu_silu"),
      ("stt.cohere_v2.encoder.norm", "rms_norm"),
      ("stt.cohere_v2.encoder.rope_style", "neox"),
      ("stt.cohere_v2.encoder.conv_act", "silu"),
      ("stt.cohere_v2.encoder.subsampling_act", "silu"),
      ("stt.cohere_v2.decoder.ffn_act", "swiglu_silu"),
      ("stt.cohere_v2.decoder.rope_style", "neox"),
    ] {
      g.check(key, &[want])?;
    }
    for (key, want) in [
      ("stt.frontend.sample_rate", 16000),
      ("stt.frontend.num_mels", frontend::MELS),
      ("stt.frontend.n_fft", frontend::N_FFT),
      ("stt.frontend.win_length", frontend::WINDOW),
      ("stt.frontend.hop_length", frontend::HOP),
      ("stt.cohere_v2.encoder.subsampling_factor", 8),
      ("stt.cohere_v2.encoder.subsampling_kernel", 3),
    ] {
      g.check(key, &[want as u32])?;
    }
    g.check("stt.frontend.pre_emphasis", &[frontend::PRE_EMPHASIS])?;
    for (key, want) in [
      ("encoder.mlp_bias", true),
      ("encoder.conv_bias", true),
      ("encoder.attention_bias", false),
      ("encoder.attention_output_bias", true),
      ("encoder.qk_norm", true),
      ("decoder.mlp_bias", false),
      ("decoder.attention_bias", false),
      ("decoder.qk_norm", true),
      ("decoder.tied_head", true),
    ] {
      g.check(&format!("stt.cohere_v2.{key}"), &[want])?;
    }
    g.check("stt.cohere_v2.encoder.ffn_residual_scale", &[0.5f32])?;
    let c = Self {
      layers: u("encoder.n_layers")?,
      d: u("encoder.d_model")?,
      heads: u("encoder.n_heads")?,
      head_dim: u("encoder.head_dim")?,
      d_ff: u("encoder.d_ff")?,
      kernel: u("encoder.conv_kernel")?,
      channels: u("encoder.subsampling_channels")?,
      theta: f("encoder.rope_theta")? as f64,
      ctc_layer: u("ts.ctc.layer")?,
      dec_layers: u("decoder.n_layers")?,
      dec_d: u("decoder.d_model")?,
      dec_heads: u("decoder.n_heads")?,
      dec_kv_heads: u("decoder.n_kv_heads")?,
      dec_head_dim: u("decoder.head_dim")?,
      dec_d_ff: u("decoder.d_ff")?,
      dec_theta: f("decoder.rope_theta")? as f64,
      vocab: u("decoder.vocab_size")?,
      context: u("generation.max_length")?,
      eps: f("encoder.rms_norm_eps")?,
    };
    let fits = c.heads * c.head_dim == c.d
      && c.head_dim > 0
      && c.head_dim.is_multiple_of(crate::cpu::gemm::NR)
      && c.dec_heads * c.dec_head_dim == c.dec_d
      && c.dec_head_dim > 0
      && c.dec_head_dim.is_multiple_of(2)
      && c.dec_kv_heads > 0
      && c.dec_heads.is_multiple_of(c.dec_kv_heads)
      && u("decoder.cross_n_heads")? == c.dec_heads
      && f("decoder.rms_norm_eps")? == c.eps
      && c.kernel % 2 == 1
      && c.ctc_layer < c.layers;
    if !fits {
      bail!("unsupported Cohere shape: {} × {} and {} × {}", c.layers, c.d, c.dec_layers, c.dec_d);
    }
    Ok(c)
  }
}

/// Encoder frames of `mel` frames: three convs of stride 2.
fn frames(mel: usize) -> usize {
  half(half(half(mel)))
}

/// Per position `head_dim` / 2 cosines, then as many sines, of `pos · theta^(−2i / head_dim)`.
fn rope_table(positions: usize, head_dim: usize, theta: f64) -> Vec<f32> {
  let mut table = Vec::with_capacity(positions * head_dim);
  for pos in 0..positions {
    let angle = |i: usize| pos as f64 * theta.powf(-2.0 * i as f64 / head_dim as f64);
    table.extend((0..head_dim / 2).map(|i| angle(i).cos() as f32));
    table.extend((0..head_dim / 2).map(|i| angle(i).sin() as f32));
  }
  table
}

enum On {
  Cpu(Box<cpu::Encoder>),
  External(Box<dyn crate::Encoder>),
}

pub struct Cohere {
  cfg: Config,
  frontend: Frontend,
  encoder: On,
  decoder: cpu::Decoder,
  aligner: align::Aligner,
  tok: Tokenizer,
  /// Whether each token is a control token, which prints nothing.
  control: Vec<bool>,
  /// The prompt before the language.
  prompt: Vec<usize>,
  /// The prompt's token for each of `general.languages`.
  languages: Vec<usize>,
  /// The prompt's token for a language it isn't told.
  auto: usize,
  eos: usize,
}

impl Cohere {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let cfg = Config::load(g)?;
    let ids = |key: &str| {
      let ids = g.array::<i32>(&format!("stt.cohere_v2.prompt.{key}"))?;
      let ids = ids.into_iter().map(|id| usize::try_from(id).ok().filter(|&id| id < cfg.vocab));
      match ids.collect::<Option<Vec<_>>>() {
        Some(ids) => Ok(ids),
        None => bail!("prompt.{key} is out of the vocabulary of {}", cfg.vocab),
      }
    };
    let tok = Tokenizer::new(&g.array("tokenizer.ggml.tokens")?);
    let control: Vec<bool> =
      g.array::<i32>("tokenizer.ggml.token_type")?.into_iter().map(|t| t == CONTROL).collect();
    if tok.len() != cfg.vocab || control.len() != cfg.vocab {
      bail!("vocabulary of {} tokens, decoder.vocab_size {}", tok.len(), cfg.vocab);
    }
    let style = g.get::<&str>("stt.cohere_v2.prompt.default_transcript_style")?;
    let styles = g.array::<&str>("stt.cohere_v2.prompt.transcript_styles")?;
    let mut prompt = ids("prefix_token_ids")?;
    match styles.iter().zip(ids("transcript_style_token_ids")?).find(|(s, _)| **s == style) {
      Some((_, id)) => prompt.push(id),
      None => bail!("no prompt token for the transcript style {style:?}"),
    }
    let codes = g.array::<&str>("stt.cohere_v2.prompt.languages")?;
    let tokens = ids("language_token_ids")?;
    let languages = (g.array::<&str>("general.languages")?.into_iter())
      .map(|code| match codes.iter().zip(&tokens).find(|(c, _)| **c == code) {
        Some((_, &id)) => Ok(id),
        None => bail!("no prompt token for the language {code:?}"),
      })
      .collect::<Result<_>>()?;
    let auto = g.get::<u32>("stt.cohere_v2.prompt.auto_language_token_id")? as usize;
    let eos = g.get::<u32>("tokenizer.ggml.eos_token_id")? as usize;
    if auto >= cfg.vocab || eos >= cfg.vocab || prompt.len() + 1 >= cfg.context {
      bail!("special tokens {auto} and {eos} or a prompt of {} don't fit", prompt.len());
    }
    // No GPU or Neural Engine kernels yet: those targets run it on the CPU.
    let encoder = match target {
      Target::External(encoder) => On::External(encoder),
      _ => On::Cpu(Box::new(cpu::Encoder::load(g, cfg)?)),
    };
    Ok(Self {
      cfg,
      frontend: Frontend::new(),
      encoder,
      decoder: cpu::Decoder::load(g, cfg)?,
      aligner: align::Aligner::load(g, cfg.d, cfg.vocab)?,
      tok,
      control,
      prompt,
      languages,
      auto,
      eos,
    })
  }

  pub fn device(&self) -> &crate::Device {
    match &self.encoder {
      On::Cpu(_) => crate::cpu::device(),
      On::External(encoder) => encoder.device(),
    }
  }

  /// The encoder on `mel`, its valid frames alone.
  fn encode(&self, mel: &[f32]) -> Result<cpu::Encoded> {
    let encoder = match &self.encoder {
      On::Cpu(encoder) => return Ok(encoder.run(mel)),
      On::External(encoder) => encoder,
    };
    let out = encoder.encode(mel, frontend::MELS).map_err(crate::Error::Encoder)?;
    let (t, d, dec_d) = (frames(mel.len() / frontend::MELS), self.cfg.d, self.cfg.dec_d);
    if out.len() != t * (dec_d + d) {
      let n = out.len();
      return Err(crate::Error::Encoder(format!("{n} outputs, not {t} frames of {dec_d} + {d}")));
    }
    let (mut states, mut ctc) = (Vec::with_capacity(t * dec_d), Vec::with_capacity(t * d));
    for row in out.chunks_exact(dec_d + d) {
      states.extend_from_slice(&row[..dec_d]);
      ctc.extend_from_slice(&row[dec_d..]);
    }
    Ok(cpu::Encoded { t, states, ctc })
  }

  /// Transcribes in `language`, an index into `general.languages`, or one the model hears itself.
  pub fn transcribe(&self, pcm: &[f32], language: Option<usize>) -> Result<Transcript> {
    let mel = self.frontend.compute(pcm);
    if mel.is_empty() {
      return Ok(Transcript::default());
    }
    // The last frame is padding.
    let enc = self.encode(&mel[..mel.len() - frontend::MELS])?;
    let mut cache = self.decoder.cache(&enc.states, enc.t);
    let mut state = Vec::new();
    let mut pos = 0;
    let told = language.map_or(self.auto, |i| self.languages[i]);
    for &token in self.prompt.iter().chain([&told]) {
      state = self.decoder.step(&mut cache, token, pos);
      pos += 1;
    }
    let mut ids = Vec::new();
    loop {
      let token = argmax(&self.decoder.logits(&state));
      if token == self.eos {
        break;
      }
      ids.push(token);
      if repeat::stop(&mut ids) {
        break;
      }
      if pos + 1 >= self.cfg.context {
        repeat::trim_at_budget(&mut ids);
        break;
      }
      state = self.decoder.step(&mut cache, token, pos);
      pos += 1;
    }
    ids.retain(|&id| !self.control[id]);

    let starts = self.aligner.starts(&enc.ctc, &ids);
    let pieces = self.tok.pieces(&ids);
    let text = sentencepiece::text(&pieces);
    let tokens = (ids.iter().zip(starts).zip(pieces))
      .map(|((&id, frame), piece)| Token {
        id: id as u32,
        piece,
        start_ms: frame as u32 * FRAME_MS,
      })
      .collect();
    Ok(Transcript { text, tokens, language: None })
  }
}

/// The index of the largest logit, the lowest on a tie.
fn argmax(logits: &[f32]) -> usize {
  (0..logits.len()).fold(0, |best, i| if logits[i] > logits[best] { i } else { best })
}
