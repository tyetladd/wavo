// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Sber's GigaAM VAD (`ai-sage/GigaAM-v4`'s `vad.safetensors`, converted by wavoscribe's core to a
//! GigaAM v3-style GGUF): a small rotary Conformer (5 layers, 128 wide) on GigaAM's 64-mel frontend
//! with a one-class head, whose sigmoid is the probability of speech every 40 ms. As Sber's
//! `speech_probabilities`: independent windows of 10 s (1000 mel frames), the last one as long as
//! what's left. On the CPU.

use std::path::Path;

use super::frontend::Frontend;
use super::{config, cpu};
use crate::error::{Result, bail};
use crate::gguf::Gguf;

/// Mel frames in one of the VAD's windows: 10 s at 10 ms.
const WINDOW: usize = 1000;

/// Sber's GigaAM VAD on the CPU: [`Vad::probs`] gives the probability of speech every 40 ms.
pub struct Vad {
  frontend: Frontend,
  encoder: cpu::Encoder,
}

impl Vad {
  /// Loads the VAD's GGUF (wavoscribe's core converts Sber's `vad.safetensors` to it).
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    let g = Gguf::open(path.as_ref())?;
    if g.get::<u32>("stt.gigaam.head.num_classes")? != 1 {
      bail!("not a VAD: its head isn't one class");
    }
    let cfg = config(&g)?;
    let mels = cfg.mels;
    Ok(Self { frontend: Frontend::new(&g, mels)?, encoder: cpu::Encoder::new(&g, cfg)? })
  }

  /// The probability of speech in each 40 ms of 16 kHz mono `pcm`: one value per 4 mel frames of a
  /// window (none for audio too short for a mel frame).
  pub fn probs(&self, pcm: &[f32]) -> Vec<f32> {
    let mel = self.frontend.compute(pcm);
    let mels = self.frontend.mels();
    let mut out = Vec::new();
    for window in mel.chunks(WINDOW * mels) {
      out.extend(self.encoder.run(window).iter().map(|x| 1.0 / (1.0 + (-x).exp())));
    }
    out
  }
}

#[cfg(test)]
mod tests {
  use std::path::PathBuf;

  use super::*;

  /// Against Sber's `speech_probs` (`WAVO_TEST_VAD`: `gigaam-vad-F32.gguf` and, per clip,
  /// `<stem>.wav` with `<stem>.probs` as little-endian f32).
  #[test]
  #[ignore]
  fn matches_sbers_speech_probs() {
    let root = PathBuf::from(std::env::var("WAVO_TEST_VAD").expect("WAVO_TEST_VAD"));
    let vad = Vad::load(root.join("gigaam-vad-F32.gguf")).unwrap();
    let mut clips = 0;
    for entry in std::fs::read_dir(&root).unwrap() {
      let wav = entry.unwrap().path();
      if wav.extension().is_none_or(|e| e != "wav") {
        continue;
      }
      let want: Vec<f32> = std::fs::read(wav.with_extension("probs"))
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
      let mut r = hound::WavReader::open(&wav).unwrap();
      let pcm: Vec<f32> = match r.spec().sample_format {
        hound::SampleFormat::Int => {
          r.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect()
        }
        hound::SampleFormat::Float => r.samples::<f32>().map(|s| s.unwrap()).collect(),
      };
      let got = vad.probs(&pcm);
      assert_eq!(got.len(), want.len(), "{}", wav.display());
      let err = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
      eprintln!("{}: {} steps, max |Δ| {err:.4}", wav.display(), got.len());
      assert!(err <= 0.02, "{}: off by {err}", wav.display());
      clips += 1;
    }
    assert!(clips > 0);
  }
}
