// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM v3: log-mel frontend on the CPU, Conformer encoder with rotary attention on the GPU or
//! the Neural Engine, and one of two heads: RNN-T (greedy decoding on the CPU) or CTC (logits as
//! the encoder's last layer, greedy collapse on the CPU). The e2e variants use SentencePiece
//! pieces, the others characters.

pub mod ane;
mod cpu;
pub(crate) mod decoder;
mod encoder;
mod frontend;
pub mod vad;
pub(crate) mod zap;

use decoder::Decoder;
use encoder::Encoder;
use frontend::Frontend;

use crate::ane::{Backend, Target};
use crate::conformer::{self, Attention};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::sentencepiece::{self, Tokenizer};
use crate::{Token, Transcript};

/// Encoder frame length: 10 ms hop × subsampling 4.
const FRAME_MS: u32 = 40;

enum Head {
  /// The encoder outputs the joint's encoder projection.
  Rnnt(Box<Decoder>),
  /// The encoder outputs the logits.
  Ctc { blank: usize },
}

/// The encoder on the CPU: v3's Conformer or v4's Zapformer.
enum CpuEncoder {
  Conformer(Box<cpu::Encoder>),
  Zapformer(Box<crate::cpu::zapformer::Zapformer>),
}

impl CpuEncoder {
  fn run(&self, mel: &[f32]) -> Vec<f32> {
    match self {
      Self::Conformer(e) => e.run(mel),
      Self::Zapformer(e) => e.run(mel),
    }
  }
}

pub struct Gigaam {
  backend: Backend<Encoder, CpuEncoder>,
  frontend: Frontend,
  head: Head,
  tok: Tokenizer,
  /// A character vocabulary (`ctc`, `rnnt`): words have no `▁`, a space token goes between them.
  chars: bool,
  /// Each token's text, for [`crate::hotwords`].
  texts: Vec<Vec<char>>,
  /// v4 (Zapformer): trained on pieces of up to 30 s, not v3's 25.
  zapformer: bool,
}

/// The encoder's checked metadata.
struct Config {
  conformer: conformer::Config,
  /// The subsampling convs' kernel: 5, or 3 for the VAD.
  subs: usize,
  mels: usize,
  /// RoPE base: GigaAM passes `pos_emb_max_len` (5000) as theta.
  theta: f64,
  /// The head's last linear layer and its weight's dims.
  head: (&'static str, Vec<usize>),
}

fn config(g: &Gguf) -> Result<Config> {
  g.check("general.architecture", &["gigaam"])?;
  g.check("stt.gigaam.encoder.self_attention_model", &["rotary"])?;
  g.check("tokenizer.ggml.model", &["bpe", "char"])?;
  // 5 for GigaAM's ASR models; 3 for Sber's VAD, which runs on the CPU only.
  g.check("stt.gigaam.encoder.subs_kernel_size", &[5u32, 3])?;
  g.check("stt.gigaam.encoder.subsampling_factor", &[4u32])?;
  g.check("stt.frontend.sample_rate", &[16000u32])?;
  g.check("stt.frontend.n_fft", &[frontend::N_FFT as u32])?;
  g.check("stt.frontend.win_length", &[frontend::N_FFT as u32])?;
  g.check("stt.frontend.hop_length", &[frontend::HOP as u32])?;
  let u = |key: &str| g.get::<u32>(&format!("stt.gigaam.{key}")).map(|v| v as usize);
  let cfg = conformer::Config::load(g, "gigaam", Attention::Rotary, true)?;
  let d = cfg.d;
  let kind = g.get::<&str>("stt.gigaam.head_kind")?;
  let head = match kind {
    "rnnt" => ("joint.enc", vec![d, u("joint.hidden")?]),
    "ctc" => {
      g.check("stt.gigaam.head.feat_in", &[d as u32])?;
      ("head.ctc", vec![1, d, u("head.num_classes")?])
    }
    _ => bail!("stt.gigaam.head_kind is {kind:?}, only \"rnnt\" and \"ctc\" are supported"),
  };
  Ok(Config {
    conformer: cfg,
    subs: g.get::<u32>("stt.gigaam.encoder.subs_kernel_size")? as usize,
    mels: g.get::<u32>("stt.frontend.num_mels")? as usize,
    theta: u("encoder.pos_emb_max_len")? as f64,
    head,
  })
}

/// The rotary table for `frames` positions: per position head_dim / 2 cosines, then as many sines.
/// Computed in f64 because Metal's fast-math sin/cos are inaccurate for large angles.
fn rope(frames: usize, hd: usize, theta: f64) -> Vec<f32> {
  (0..frames)
    .flat_map(|t| {
      let angles: Vec<f64> =
        (0..hd / 2).map(|i| t as f64 * theta.powf(-2.0 * i as f64 / hd as f64)).collect();
      let cos = angles.iter().map(|a| a.cos() as f32);
      cos.chain(angles.iter().map(|a| a.sin() as f32)).collect::<Vec<_>>()
    })
    .collect()
}

impl Gigaam {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let u = |key: &str| g.get::<u32>(&format!("stt.gigaam.{key}")).map(|v| v as usize);
    let zapformer = zap::is_zapformer(g)?;
    let rnnt = match g.get::<&str>("stt.gigaam.head_kind")? {
      "rnnt" => true,
      "ctc" => false,
      kind => bail!("stt.gigaam.head_kind is {kind:?}, only \"rnnt\" and \"ctc\" are supported"),
    };
    let tok = Tokenizer::new(&g.array("tokenizer.ggml.tokens")?);
    let chars = g.get::<&str>("tokenizer.ggml.model")? == "char";
    let blank = g.get::<u32>("tokenizer.ggml.blank_token_id")? as usize;
    let classes = if rnnt { u("joint.num_classes")? } else { u("head.num_classes")? };
    if tok.len() != classes || blank >= classes {
      bail!("vocabulary of {} tokens, {classes} classes, blank {blank}", tok.len());
    }
    let head = if rnnt {
      g.check("stt.gigaam.joint.activation", &["relu"])?;
      g.check("stt.gigaam.predictor.n_layers", &[1u32])?;
      g.check("stt.gigaam.predictor.vocab", &[classes as u32])?;
      let joint = u("joint.hidden")?;
      // Measured on v4 only.
      let penalty = if zapformer { decoder::Penalty::V4 } else { decoder::Penalty::default() };
      let hidden = u("predictor.hidden")?;
      let kinds = (0..tok.len()).map(|id| decoder::Kind::of(&tok.pieces(&[id])[0])).collect();
      Head::Rnnt(Box::new(Decoder::new(g, hidden, joint, classes, blank, penalty, kinds)?))
    } else {
      Head::Ctc { blank }
    };
    let backend = if zapformer {
      let zc = zap::Config::load(g)?;
      let d = *zc.dims.last().unwrap();
      let mels = g.get::<u32>("stt.frontend.num_mels")? as usize;
      if mels != 64 {
        bail!("GigaAM v4 takes 64 mels, not {mels}");
      }
      let head = if rnnt {
        ("joint.enc", vec![d, u("joint.hidden")?])
      } else {
        g.check("stt.gigaam.head.feat_in", &[d as u32])?;
        ("head.ctc", vec![1, d, classes])
      };
      let cpu = || -> Result<CpuEncoder> {
        let z = crate::cpu::zapformer::Zapformer::load(g, zc.clone(), (head.0, &head.1))?;
        Ok(CpuEncoder::Zapformer(Box::new(z)))
      };
      // Zapformer has no GPU or Neural Engine kernels yet: those targets run it on the CPU.
      match target {
        Target::External(encoder) => Backend::External(encoder),
        _ => Backend::Cpu(Box::new(cpu()?)),
      }
    } else {
      let cfg = config(g)?;
      Backend::new(
        target,
        |gpu| {
          if cfg.subs != 5 {
            bail!("a subsampling kernel of {} runs on the CPU only", cfg.subs);
          }
          let (name, dims) = &cfg.head;
          Encoder::new(gpu, g, cfg.conformer, cfg.mels, cfg.theta, (name, dims))
        },
        || Ok(CpuEncoder::Conformer(Box::new(cpu::Encoder::new(g, config(g)?)?))),
      )?
    };
    let frontend = Frontend::new(g, g.get::<u32>("stt.frontend.num_mels")? as usize)?;
    let texts = (0..tok.len()).map(|id| tok.pieces(&[id])[0].chars().collect()).collect();
    Ok(Self { backend, frontend, head, tok, chars, texts, zapformer })
  }

  /// The longest piece the model was trained on: 25 s for v3, 30 s for v4.
  pub fn max_audio_ms(&self) -> u32 {
    if self.zapformer { 30_000 } else { 25_000 }
  }

  pub fn chars(&self) -> bool {
    self.chars
  }

  pub fn device(&self) -> &crate::Device {
    self.backend.device()
  }

  /// Whether the head decodes with [`crate::Hotwords`]: both do.
  pub fn takes_hotwords(&self) -> bool {
    true
  }

  pub fn transcribe(&self, pcm: &[f32], hotwords: Option<&crate::Hotwords>) -> Result<Transcript> {
    let mel = self.frontend.compute(pcm);
    if mel.is_empty() {
      return Ok(Transcript::default());
    }
    let enc = match &self.backend {
      Backend::Gpu(gpu) => gpu.1.run(&gpu.0, &mel)?,
      Backend::Ane(model) => ane::run(model, &mel, self.frontend.mels())?,
      Backend::Cpu(encoder) => encoder.run(&mel),
      Backend::External(encoder) => {
        encoder.encode(&mel, self.frontend.mels()).map_err(crate::Error::Encoder)?
      }
    };
    let trie = hotwords.map(|h| (h, crate::hotwords::Trie::new(&h.words)));
    let trie = trie.filter(|(_, t)| !t.is_empty());
    let ids = match (&self.head, trie) {
      (Head::Rnnt(decoder), None) => decoder.decode(&enc),
      (Head::Rnnt(decoder), Some((h, trie))) => {
        decoder.beam(&enc, &self.texts, &trie, h.boost, h.beam)
      }
      (Head::Ctc { blank }, None) => decoder::ctc(&enc, self.tok.len(), *blank),
      (Head::Ctc { blank }, Some((h, trie))) => {
        crate::hotwords::ctc(&enc, self.tok.len(), *blank, &self.texts, &trie, h.boost, h.beam)
      }
    };
    let (ids, frames): (Vec<usize>, Vec<u32>) =
      ids.into_iter().map(|(id, frame)| (id as usize, frame)).unzip();
    let pieces = self.tok.pieces(&ids);
    // Character vocabularies have a plain space and no `▁`.
    let text = sentencepiece::text(&pieces);
    let tokens: Vec<Token> = (ids.iter().zip(frames).zip(pieces))
      .map(|((&id, frame), piece)| Token { id: id as u32, piece, start_ms: frame * FRAME_MS })
      .collect();
    Ok(Transcript { text, tokens, language: None })
  }
}
