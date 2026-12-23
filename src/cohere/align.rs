// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! When each token was said: the best path of the written tokens through the model's CTC head,
//! which reads a middle block of the encoder. transcribe.cpp then moves the word edges to 10 ms
//! with a second head (`src/arch/cohere_v2/align.cpp`); the starts here stay on the encoder's 80 ms
//! frames.

use half::f16;

use crate::cpu::dot;
use crate::error::{Result, bail};
use crate::gguf::Gguf;

pub struct Aligner {
  d: usize,
  /// `[classes][d]`
  w: Vec<f16>,
  b: Vec<f32>,
  blank: usize,
  /// Per vocabulary token its CTC label, negative for a token the head doesn't have.
  labels: Vec<i32>,
}

impl Aligner {
  pub fn load(g: &Gguf, d: usize, vocab: usize) -> Result<Self> {
    let classes = g.get::<u32>("stt.cohere_v2.ts.ctc.n_classes")? as usize;
    let blank = g.get::<u32>("stt.cohere_v2.ctc.blank_id")? as usize;
    let labels = g.array::<i32>("stt.cohere_v2.ctc.token_to_label")?;
    if labels.len() != vocab || blank >= classes || labels.iter().any(|&l| l >= classes as i32) {
      bail!("CTC labels don't match the vocabulary of {vocab} and {classes} classes");
    }
    let w = g.tensor("ts.ctc.weight", &[d, classes])?.to_f32()?;
    let w = w.into_iter().map(f16::from_f32).collect();
    Ok(Self { d, w, b: g.tensor("ts.ctc.bias", &[classes])?.to_f32()?, blank, labels })
  }

  /// The frame each of `ids` starts at, over the head's input `x` `[t][d]`. A token without a label
  /// starts with the one before it.
  pub fn starts(&self, x: &[f32], ids: &[usize]) -> Vec<usize> {
    let labels: Vec<usize> =
      ids.iter().filter_map(|&id| usize::try_from(self.labels[id]).ok()).collect();
    // Paths are compared over the same frames, so the softmax's sum falls out of the comparison
    // and only the labels in the text are computed.
    let mut used = labels.clone();
    used.push(self.blank);
    used.sort_unstable();
    used.dedup();
    let rows: Vec<(Vec<f32>, f32)> = used
      .iter()
      .map(|&l| (self.w[l * self.d..][..self.d].iter().map(|w| w.to_f32()).collect(), self.b[l]))
      .collect();
    let scores: Vec<f32> =
      x.chunks_exact(self.d).flat_map(|x| rows.iter().map(|(w, b)| dot(w, x) + b)).collect();
    let column = |l: usize| used.binary_search(&l).unwrap();
    let columns: Vec<usize> = labels.into_iter().map(column).collect();
    let mut frames = path(&scores, used.len(), column(self.blank), &columns).into_iter();
    let mut at = 0;
    ids
      .iter()
      .map(|&id| {
        if self.labels[id] >= 0 {
          at = frames.next().unwrap_or(at);
        }
        at
      })
      .collect()
  }
}

/// The first frame of each of `labels` on the best CTC path through `scores` `[t][n]`; spread
/// evenly when there are too few frames for a path.
fn path(scores: &[f32], n: usize, blank: usize, labels: &[usize]) -> Vec<usize> {
  let t = scores.len() / n;
  let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
  if labels.is_empty() || labels.len() + repeats > t {
    return (0..labels.len()).map(|i| i * t / labels.len()).collect();
  }
  // States: a blank before each label and one after the last. `back` is how many states a frame's
  // best way in came from.
  let states = 2 * labels.len() + 1;
  let label = |s: usize| if s % 2 == 1 { labels[s / 2] } else { blank };
  let mut best = vec![f32::NEG_INFINITY; states];
  (best[0], best[1]) = (scores[blank], scores[labels[0]]);
  let mut back = vec![0u8; t * states];
  for f in 1..t {
    let row = &scores[f * n..][..n];
    // From the last state down, so `best` still holds the frame before.
    for s in (0..states).rev() {
      let mut from = (best[s], 0);
      if s >= 1 && best[s - 1] > from.0 {
        from = (best[s - 1], 1);
      }
      let skips = s >= 3 && s % 2 == 1 && label(s) != label(s - 2);
      if skips && best[s - 2] > from.0 {
        from = (best[s - 2], 2);
      }
      best[s] = from.0 + row[label(s)];
      back[f * states + s] = from.1;
    }
  }
  let mut s = if best[states - 1] > best[states - 2] { states - 1 } else { states - 2 };
  let mut starts = vec![0; labels.len()];
  for f in (0..t).rev() {
    if s % 2 == 1 {
      starts[s / 2] = f;
    }
    s -= back[f * states + s] as usize;
  }
  starts
}

#[cfg(test)]
mod tests {
  use super::path;

  /// Scores of `n` classes where each frame's class is 5 and the others 0.
  fn frames(classes: &[usize], n: usize) -> Vec<f32> {
    classes.iter().flat_map(|&c| (0..n).map(move |i| if i == c { 5.0 } else { 0.0 })).collect()
  }

  #[test]
  fn follows_the_peaks() {
    // Blank 0; a repeated label needs the blank between its two.
    let s = frames(&[0, 1, 1, 0, 2, 0, 0, 2, 3, 0], 4);
    assert_eq!(path(&s, 4, 0, &[1, 2, 2, 3]), [1, 4, 7, 8]);
    assert_eq!(path(&s, 4, 0, &[1, 2, 3]).len(), 3);
    assert!(path(&s, 4, 0, &[]).is_empty());
  }

  #[test]
  fn too_few_frames_spread() {
    let s = frames(&[1, 1], 2);
    assert_eq!(path(&s, 2, 0, &[1, 1]), [0, 1]);
    assert_eq!(path(&s, 2, 0, &[1, 1, 1, 1]), [0, 0, 1, 1]);
  }
}
