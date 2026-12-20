// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Greedy decoding on the CPU. RNN-T: embedding + one LSTM layer as the predictor, joint network
//! `out(relu(enc + pred(h)))`; the encoder side of the joint is projected on the GPU. CTC: argmax
//! per frame over logits computed on the GPU, then collapse.

use crate::cpu::{matmul, rows4};
use crate::error::Result;
use crate::gguf::Gguf;

/// At most this many tokens per encoder frame.
const MAX_SYMBOLS: usize = 10;
/// Frames scored at once while the predictor output stays fixed.
const SPAN: usize = 2;

/// What is taken off blank's logit, so that a word the encoder heard isn't lost to a blank ahead
/// of it by a hair.
#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) struct Penalty {
  /// In the first [START_FRAMES] until the first token.
  pub start: f32,
  /// On any other frame, for its first token only: for the tokens after it too, it writes letters
  /// twice ("смержилл"). Not where the token goes on with a number: it writes more digits than
  /// were said (19 for 17 grades read out), and a comma or a space among them changes the rest.
  pub frame: f32,
}

/// What a token writes, as far as [Penalty] cares.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
  Letters,
  Digits,
  /// A space or punctuation alone.
  Mark,
}

impl Kind {
  pub fn of(piece: &str) -> Self {
    match piece {
      p if p.contains(|c: char| c.is_ascii_digit()) => Self::Digits,
      p if p.contains(char::is_alphabetic) => Self::Letters,
      _ => Self::Mark,
    }
  }

  /// Whether the token is part of a number, `after` one or not.
  pub fn in_number(self, after: bool) -> bool {
    self == Self::Digits || (self == Self::Mark && after)
  }
}

/// The frames [Penalty::start] covers, a multiple of [SPAN]: 160 ms. Longer, it writes words into
/// silence.
const START_FRAMES: usize = 4;
const _: () = assert!(START_FRAMES.is_multiple_of(SPAN));

impl Penalty {
  /// GigaAM v4's, from wavo's #138 and #146: audio that starts right on the speech lost its first
  /// word, and short words mid-phrase went missing.
  pub const V4: Self = Self { start: 2.0, frame: 1.0 };

  /// The penalty on frame `t` with `symbols` tokens emitted on it, `started` once any token is
  /// out, where the likeliest token but blank is part of a `number` or isn't.
  pub fn at(&self, t: usize, started: bool, symbols: usize, number: bool) -> f32 {
    match (symbols, started) {
      (0, false) if t < START_FRAMES => self.start,
      (0, _) if !number => self.frame,
      _ => 0.0,
    }
  }
}

pub struct Decoder {
  hidden: usize,
  joint: usize,
  blank: usize,
  penalty: Penalty,
  kinds: Vec<Kind>,
  /// [hidden]`
  embed: Vec<f32>,
  /// `[4·hidden][hidden]`, gates i, f, g, o.
  wx: Vec<f32>,
  wh: Vec<f32>,
  /// `bias_ih + bias_hh`
  bias: Vec<f32>,
  /// `[joint][hidden]`, rows padded to a multiple of 4.
  pred_w: Vec<f32>,
  pred_b: Vec<f32>,
  /// `[vocab][joint]`, rows padded to a multiple of 4.
  out_w: Vec<f32>,
  out_b: Vec<f32>,
}

struct State {
  h: Vec<f32>,
  c: Vec<f32>,
}

impl Decoder {
  pub fn new(
    g: &Gguf,
    hidden: usize,
    joint: usize,
    vocab: usize,
    blank: usize,
    penalty: Penalty,
    kinds: Vec<Kind>,
  ) -> Result<Self> {
    let t = |name: &str, dims: &[usize]| g.tensor(name, dims).and_then(|t| t.to_f32());
    Ok(Self {
      hidden,
      joint,
      blank,
      penalty,
      kinds,
      embed: t("pred.embed.weight", &[hidden, vocab])?,
      wx: t("pred.lstm.0.Wx", &[hidden, 4 * hidden])?,
      wh: t("pred.lstm.0.Wh", &[hidden, 4 * hidden])?,
      bias: t("pred.lstm.0.bias", &[4 * hidden])?,
      pred_w: rows4(t("joint.pred.weight", &[hidden, joint])?, hidden),
      pred_b: t("joint.pred.bias", &[joint])?,
      out_w: rows4(t("joint.out.weight", &[joint, vocab])?, joint),
      out_b: t("joint.out.bias", &[vocab])?,
    })
  }

  /// Greedy search over `enc` `[frames][joint]` (encoder projection with bias). Returns
  /// `(token, frame)` pairs. The first predictor input is zero; the predictor state advances
  /// only when a token is emitted, so frames are scored `SPAN` at a time against one predictor
  /// output, and the frames after a token are scored again.
  pub fn decode(&self, enc: &[f32]) -> Vec<(u32, u32)> {
    let (n, j) = (self.hidden, self.joint);
    let zero = State { h: vec![0.0; n], c: vec![0.0; n] };
    let mut next = self.lstm(&vec![0.0; n], &zero);
    let mut pred = self.predict(&next.h);
    let mut out = Vec::new();
    let frames = enc.len() / j;
    let mut t = 0;
    let mut number = false;
    while t < frames {
      // Until a token `t` steps by `SPAN`, so the span ends within `START_FRAMES` too.
      let penalty = |kind: Kind| self.penalty.at(t, !out.is_empty(), 0, kind.in_number(number));
      let span = self.joint(&enc[t * j..(t + SPAN).min(frames) * j], &pred, penalty);
      let Some(skip) = span.iter().position(|&token| token != self.blank) else {
        t += span.len();
        continue;
      };
      t += skip;
      let mut token = span[skip];
      for symbols in 1..=MAX_SYMBOLS {
        out.push((token as u32, t as u32));
        number = self.kinds[token].in_number(number);
        next = self.lstm(&self.embed[token * n..][..n], &next);
        pred = self.predict(&next.h);
        token = self.joint(&enc[t * j..][..j], &pred, |kind| {
          self.penalty.at(t, true, symbols, kind.in_number(number))
        })[0];
        if token == self.blank {
          break;
        }
      }
      t += 1;
    }
    out
  }

  /// [`Decoder::decode`]'s search with the bonus of `trie` ([`crate::hotwords::transducer`]).
  pub fn beam(
    &self,
    enc: &[f32],
    texts: &[Vec<char>],
    trie: &crate::hotwords::Trie,
    boost: f32,
    beam: usize,
  ) -> Vec<(u32, u32)> {
    let steps = crate::hotwords::Steps {
      blank: self.blank,
      penalty: self.penalty,
      kinds: &self.kinds,
      durations: &[],
      max_symbols: MAX_SYMBOLS,
    };
    let model = Beam { decoder: self, enc };
    let frames = enc.len() / self.joint;
    crate::hotwords::transducer(&model, frames, &steps, texts, trie, boost, beam)
  }

  fn lstm(&self, x: &[f32], s: &State) -> State {
    let n = self.hidden;
    let (gx, gh) = (matmul(&self.wx, x, n), matmul(&self.wh, &s.h, n));
    let gate = |i: usize| self.bias[i] + gx[i] + gh[i];
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let mut next = State { h: vec![0.0; n], c: vec![0.0; n] };
    for j in 0..n {
      let (i, f, g, o) = (gate(j), gate(n + j), gate(2 * n + j), gate(3 * n + j));
      next.c[j] = sigmoid(f) * s.c[j] + sigmoid(i) * g.tanh();
      next.h[j] = sigmoid(o) * next.c[j].tanh();
    }
    next
  }

  fn predict(&self, h: &[f32]) -> Vec<f32> {
    let d = matmul(&self.pred_w, h, self.hidden);
    d.iter().zip(&self.pred_b).map(|(d, b)| b + d).collect()
  }

  /// Argmax of the joint logits for each frame in `enc`, blank's lowered by `penalty` (of the
  /// likeliest other token's kind); ties go to the lowest id.
  fn joint(&self, enc: &[f32], pred: &[f32], penalty: impl Fn(Kind) -> f32) -> Vec<usize> {
    let z: Vec<f32> = (enc.chunks_exact(self.joint))
      .flat_map(|e| e.iter().zip(pred).map(|(e, p)| (e + p).max(0.0)))
      .collect();
    let logits = matmul(&self.out_w, &z, self.joint);
    (logits.chunks_exact(self.out_w.len() / self.joint))
      .map(|l| {
        let (mut best, mut blank) = ((0, f32::NEG_INFINITY), f32::NEG_INFINITY);
        for (v, (d, b)) in l.iter().zip(&self.out_b).enumerate() {
          let logit = d + b;
          if v == self.blank {
            blank = logit;
          } else if logit > best.1 {
            best = (v, logit);
          }
        }
        blank -= penalty(self.kinds[best.0]);
        let blank_first = blank == best.1 && self.blank < best.0;
        if blank > best.1 || blank_first { self.blank } else { best.0 }
      })
      .collect()
  }
}

/// The predictor and joint over one clip's `enc`, for the beam search.
struct Beam<'a> {
  decoder: &'a Decoder,
  enc: &'a [f32],
}

impl crate::hotwords::Transducer for Beam<'_> {
  type State = State;

  fn start(&self) -> (State, Vec<f32>) {
    let d = self.decoder;
    let zero = State { h: vec![0.0; d.hidden], c: vec![0.0; d.hidden] };
    let next = d.lstm(&vec![0.0; d.hidden], &zero);
    let pred = d.predict(&next.h);
    (next, pred)
  }

  fn step(&self, state: &State, token: usize) -> (State, Vec<f32>) {
    let d = self.decoder;
    let next = d.lstm(&d.embed[token * d.hidden..][..d.hidden], state);
    let pred = d.predict(&next.h);
    (next, pred)
  }

  /// The LSTM and the joint's projection for all `steps` in one product per matrix.
  fn steps(&self, steps: &[(&State, usize)]) -> Vec<(State, Vec<f32>)> {
    let (d, n) = (self.decoder, self.decoder.hidden);
    let x: Vec<f32> =
      steps.iter().flat_map(|&(_, token)| &d.embed[token * n..][..n]).copied().collect();
    let h: Vec<f32> = steps.iter().flat_map(|(s, _)| &s.h).copied().collect();
    let (gx, gh) = (matmul(&d.wx, &x, n), matmul(&d.wh, &h, n));
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let states: Vec<State> = (steps.iter().enumerate())
      .map(|(k, (s, _))| {
        let gate = |i: usize| d.bias[i] + gx[k * 4 * n + i] + gh[k * 4 * n + i];
        let mut next = State { h: vec![0.0; n], c: vec![0.0; n] };
        for j in 0..n {
          let (i, f, g, o) = (gate(j), gate(n + j), gate(2 * n + j), gate(3 * n + j));
          next.c[j] = sigmoid(f) * s.c[j] + sigmoid(i) * g.tanh();
          next.h[j] = sigmoid(o) * next.c[j].tanh();
        }
        next
      })
      .collect();
    let hs: Vec<f32> = states.iter().flat_map(|s| &s.h).copied().collect();
    let pred = matmul(&d.pred_w, &hs, n);
    let rows = d.pred_w.len() / n;
    (states.into_iter().zip(pred.chunks_exact(rows)))
      .map(|(s, p)| (s, p.iter().zip(&d.pred_b).map(|(p, b)| p + b).collect()))
      .collect()
  }

  /// The joint's log probabilities of the tokens for frame `t`, all predictions in one product.
  fn joint(&self, t: usize, preds: &[&[f32]]) -> Vec<(Vec<f32>, Vec<f32>)> {
    let (d, j) = (self.decoder, self.decoder.joint);
    let enc = &self.enc[t * j..][..j];
    let z: Vec<f32> =
      preds.iter().flat_map(|p| enc.iter().zip(*p).map(|(e, p)| (e + p).max(0.0))).collect();
    let logits = matmul(&d.out_w, &z, j);
    (logits.chunks_exact(d.out_w.len() / j))
      .map(|l| {
        let mut l: Vec<f32> = l.iter().zip(&d.out_b).map(|(l, b)| l + b).collect();
        crate::hotwords::log_softmax(&mut l);
        (l, Vec::new())
      })
      .collect()
  }
}

/// Greedy CTC over `logits` `[frames][classes]`: per-frame argmax (ties go to the lowest id; the
/// reference takes it after a log-softmax, which only shifts each row), repeats of the previous
/// frame's label dropped, then blanks. Returns `(token, frame)` pairs; a token's frame is the
/// first of its run.
pub fn ctc(logits: &[f32], classes: usize, blank: usize) -> Vec<(u32, u32)> {
  let mut out = Vec::new();
  let mut prev = None;
  for (t, row) in logits.chunks_exact(classes).enumerate() {
    let mut best = (0, row[0]);
    for (v, &x) in row.iter().enumerate().skip(1) {
      if x > best.1 {
        best = (v, x);
      }
    }
    if prev != Some(best.0) && best.0 != blank {
      out.push((best.0 as u32, t as u32));
    }
    prev = Some(best.0);
  }
  out
}

#[cfg(test)]
mod tests {
  use super::*;

  const TOKENS: [&str; 4] = ["<blk>", "▁да", "▁нет", "5"];

  /// A decoder whose logits are `enc` itself, whatever came before.
  fn plain(penalty: Penalty) -> Decoder {
    let mut out_w = vec![0.0; 16];
    (0..4).for_each(|i| out_w[i * 5] = 1.0);
    Decoder {
      hidden: 4,
      joint: 4,
      blank: 0,
      penalty,
      kinds: TOKENS.map(Kind::of).to_vec(),
      embed: vec![0.0; 16],
      wx: vec![0.0; 64],
      wh: vec![0.0; 64],
      bias: vec![0.0; 16],
      pred_w: vec![0.0; 16],
      pred_b: vec![0.0; 4],
      out_w: rows4(out_w, 4),
      out_b: vec![0.0; 4],
    }
  }

  /// The tokens and frames greedy decoding writes, the same as the dictionary's search with a word
  /// that is nowhere near.
  fn decode(penalty: Penalty, frames: &[[f32; 4]]) -> Vec<(u32, u32)> {
    let (decoder, enc) = (plain(penalty), frames.concat());
    let texts: Vec<Vec<char>> = TOKENS.iter().map(|t| t.chars().collect()).collect();
    let trie = crate::hotwords::Trie::new(&["паровоз".to_string()]);
    let greedy = decoder.decode(&enc);
    assert_eq!(decoder.beam(&enc, &texts, &trie, 1.5, 8), greedy, "the dictionary's search");
    greedy
  }

  const SILENCE: [f32; 4] = [9.0, 0.0, 0.0, 0.0];

  /// Blank leads by 1.5 on the first frame and again, after a word, on the sixth.
  #[test]
  fn the_first_word_is_kept_at_the_start_of_audio() {
    let close = [5.0, 3.5, 0.0, 0.0];
    let frames = [close, SILENCE, SILENCE, SILENCE, SILENCE, close];
    assert_eq!(decode(Penalty::V4, &frames), [(1, 0)]);
    assert_eq!(decode(Penalty::default(), &frames), []);
    // Past the first 160 ms it is as anywhere else, though nothing was heard yet.
    assert_eq!(decode(Penalty::V4, &frames[1..]), []);
  }

  /// Blank leads by 0.5 mid-phrase: the word is written, and once.
  #[test]
  fn a_word_blank_beats_by_a_hair_is_kept_mid_phrase() {
    let phrase = [SILENCE, SILENCE, SILENCE, SILENCE, [5.0, 0.0, 4.5, 0.0]];
    let frames = [phrase, phrase].concat();
    assert_eq!(decode(Penalty::V4, &frames), [(2, 4), (2, 9)]);
    assert_eq!(decode(Penalty::default(), &frames), []);
  }

  /// A digit blank beats by a hair mid-phrase stays out; one it doesn't beat is written.
  #[test]
  fn no_digits_are_added() {
    let frames = [SILENCE, SILENCE, SILENCE, SILENCE, [5.0, 0.0, 0.0, 4.5], [5.0, 0.0, 0.0, 5.5]];
    let once: Vec<(u32, u32)> = decode(Penalty::default(), &frames);
    assert_eq!(once.first(), Some(&(3, 5)));
    assert_eq!(decode(Penalty::V4, &frames), once);
    // The first word of the audio may be a number.
    assert_eq!(decode(Penalty::V4, &[[5.0, 0.0, 0.0, 3.5], SILENCE]), [(3, 0)]);
  }

  /// Nor a space or a comma among digits; after a word, and for a word after digits, as anywhere.
  #[test]
  fn nothing_is_added_inside_a_number() {
    let number = |after| Kind::of("▁").in_number(Kind::of(after).in_number(false));
    assert!(number("▁9") && Kind::of(",").in_number(number("5")));
    assert!(!number("▁да") && !Kind::of("▁а").in_number(number("5")));
    assert_eq!((Penalty::V4.at(9, true, 0, true), Penalty::V4.at(9, true, 0, false)), (0.0, 1.0));
  }

  #[test]
  fn silence_stays_empty() {
    assert_eq!(decode(Penalty::V4, &[SILENCE; 30]), []);
  }
}
