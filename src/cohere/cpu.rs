// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Cohere Transcribe 2 on the CPU, as transcribe.cpp's `src/arch/cohere_v2/{encoder,decoder}.cpp`:
//! the 8× conv subsampling with SiLU, the RMSNorm Conformer blocks with SwiGLU and rotary attention
//! over normalized queries and keys, and the decoder with grouped keys and values.
//!
//! The reference pads the mel by one frame and masks it after every conv, in the attention's keys
//! and in the conv modules. A masked frame is zero wherever a valid one reads it, which is what the
//! convs' own padding gives, so here the encoder runs on the valid frames alone.

use half::f16;

use super::Config;
use crate::cpu::gemm::{Linear, gemm, gemv};
use crate::cpu::ops::{attend, attention, conv_glu, rope, silu};
use crate::cpu::par_each;
use crate::cpu::transformer::{linear, parallel};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{Epilogue, half};
use crate::parakeet::frontend::MELS;

/// A 3×3 conv's taps `[9][ch]` (time tap, then frequency tap) and biases.
type Taps = (Vec<f32>, Vec<f32>);

/// RMSNorm over rows of `w.len()` in place: x / √(mean(x²) + eps) · w.
fn rms_in_place(x: &mut [f32], w: &[f32], eps: f32) {
  let n = w.len() as f32;
  for row in x.chunks_exact_mut(w.len()) {
    let mut acc = [0.0f32; 8];
    for (i, v) in row.iter().enumerate() {
      acc[i % 8] += v * v;
    }
    let scale = 1.0 / (acc.iter().sum::<f32>() / n + eps).sqrt();
    row.iter_mut().zip(w).for_each(|(x, w)| *x *= scale * w);
  }
}

fn rms(x: &[f32], w: &[f32], eps: f32, y: &mut [f32]) {
  y.copy_from_slice(x);
  rms_in_place(y, w, eps);
}

/// `{prefix}.{name}.weight` for `names` stacked along the output, with their biases when `bias`.
fn stacked(
  g: &Gguf,
  prefix: &str,
  names: &[(&str, usize)],
  k: usize,
  bias: bool,
) -> Result<Linear> {
  let tensor = |n: &str, p: &str, dims: &[usize]| g.tensor(&format!("{prefix}.{n}.{p}"), dims);
  let w =
    names.iter().map(|(n, out)| tensor(n, "weight", &[k, *out])).collect::<Result<Vec<_>>>()?;
  let mut b = Vec::new();
  for (n, out) in names.iter().filter(|_| bias) {
    b.extend(tensor(n, "bias", &[*out])?.to_f32()?);
  }
  Linear::new(&w, b)
}

/// down(SiLU(gate(x)) · up(x)), gate and up stacked in one product.
struct SwiGlu {
  gate_up: Linear,
  down: Linear,
}

impl SwiGlu {
  fn load(g: &Gguf, prefix: &str, d: usize, f: usize, bias: bool) -> Result<Self> {
    Ok(Self {
      gate_up: stacked(g, prefix, &[("gate_proj", f), ("up_proj", f)], d, bias)?,
      down: linear(g, &format!("{prefix}.down_proj"), &[f, d], bias)?,
    })
  }

  /// `x += alpha · down(…)` for `t` normalized rows `y`; `h` holds `[t][2·f]`.
  fn add(&self, y: &[f32], h: &mut [f32], x: &mut [f32], t: usize, alpha: f32) {
    let f = self.down.k;
    let h = &mut h[..t * 2 * f];
    if t == 1 {
      gemv(y, &self.gate_up, h, Epilogue::Bias);
    } else {
      gemm(y, &self.gate_up, h, t, Epilogue::Bias);
    }
    // The products land in the first half of each row, then the rows close up.
    for i in 0..t {
      for j in 0..f {
        h[i * f + j] = silu(h[i * 2 * f + j]) * h[(i * 2 + 1) * f + j];
      }
    }
    if t == 1 {
      gemv(&h[..f], &self.down, x, Epilogue::Residual(alpha));
    } else {
      gemm(&h[..t * f], &self.down, x, t, Epilogue::Residual(alpha));
    }
  }
}

struct Block {
  norm_ff1: Vec<f32>,
  ff1: SwiGlu,
  norm_attn: Vec<f32>,
  qkv: Linear,
  q_norm: Vec<f32>,
  k_norm: Vec<f32>,
  out: Linear,
  norm_conv: Vec<f32>,
  pw1: Linear,
  /// Depthwise taps `[kernel][d]` and bias.
  dw: Taps,
  /// BatchNorm as a scale and a shift.
  bn: (Vec<f32>, Vec<f32>),
  pw2: Linear,
  norm_ff2: Vec<f32>,
  ff2: SwiGlu,
}

pub struct Encoder {
  cfg: Config,
  conv0: Taps,
  conv2: Taps,
  conv3: Linear,
  conv5: Taps,
  conv6: Linear,
  out: Linear,
  blocks: Vec<Block>,
  norm: Vec<f32>,
  /// To the decoder's width.
  proj: Linear,
}

/// What the encoder gives for `t` frames.
pub struct Encoded {
  pub t: usize,
  /// For the decoder's cross attention, `[t][decoder d]`.
  pub states: Vec<f32>,
  /// The output of the block the CTC head reads, `[t][d]`.
  pub ctc: Vec<f32>,
}

impl Encoder {
  pub fn load(g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, f, ch) = (cfg.d, cfg.d_ff, cfg.channels);
    let f32s = |name: &str, dims: &[usize]| g.tensor(name, dims)?.to_f32();
    // Weights from [ch][time tap][frequency tap] to [tap][ch].
    let conv = |i: usize| {
      let p = format!("enc.pre_encode.conv.{i}");
      let w = f32s(&format!("{p}.weight"), &[3, 3, 1, ch])?;
      let w = (0..9 * ch).map(|e| w[e % ch * 9 + e / ch]).collect();
      Ok::<_, crate::Error>((w, f32s(&format!("{p}.bias"), &[ch])?))
    };
    let blocks = parallel(cfg.layers, |i| {
      let p = |name: &str| format!("enc.blocks.{i}.{name}");
      let norm = |name: &str| f32s(&p(&format!("{name}.weight")), &[d]);
      let w = f32s(&p("conv.depthwise.weight"), &[cfg.kernel, 1, d])?;
      let taps =
        (0..cfg.kernel).flat_map(|k| w.iter().skip(k).step_by(cfg.kernel).copied()).collect();
      Ok(Block {
        norm_ff1: norm("norm_ff1")?,
        ff1: SwiGlu::load(g, &p("ff1"), d, f, true)?,
        norm_attn: norm("norm_attn")?,
        qkv: stacked(
          g,
          &p("attn"),
          &[("linear_q", d), ("linear_k", d), ("linear_v", d)],
          d,
          false,
        )?,
        q_norm: f32s(&p("attn.q_norm.weight"), &[cfg.head_dim])?,
        k_norm: f32s(&p("attn.k_norm.weight"), &[cfg.head_dim])?,
        out: linear(g, &p("attn.linear_out"), &[d, d], true)?,
        norm_conv: norm("norm_conv")?,
        pw1: linear(g, &p("conv.pointwise1"), &[d, 2 * d], true)?,
        dw: (taps, f32s(&p("conv.depthwise.bias"), &[d])?),
        bn: crate::conformer::batch_norm(g, &p("conv.bn"), d)?,
        pw2: linear(g, &p("conv.pointwise2"), &[d, d], true)?,
        norm_ff2: norm("norm_ff2")?,
        ff2: SwiGlu::load(g, &p("ff2"), d, f, true)?,
      })
    })?;
    Ok(Self {
      conv0: conv(0)?,
      conv2: conv(2)?,
      conv3: linear(g, "enc.pre_encode.conv.3", &[1, 1, ch, ch], true)?,
      conv5: conv(5)?,
      conv6: linear(g, "enc.pre_encode.conv.6", &[1, 1, ch, ch], true)?,
      out: linear(g, "enc.pre_encode.out", &[ch * half(half(half(MELS))), d], true)?,
      blocks,
      norm: f32s("enc.final_norm.weight", &[d])?,
      proj: linear(g, "enc_dec_proj", &[d, cfg.dec_d], false)?,
      cfg,
    })
  }

  /// Encodes `mel` `[frames][MELS]`, valid frames only.
  pub fn run(&self, mel: &[f32]) -> Encoded {
    let c = &self.cfg;
    let (d, hd, eps) = (c.d, c.head_dim, c.eps);
    let (mut x, t) = self.subsample(mel);
    let table = super::rope_table(t, hd, c.theta);
    let mut y = vec![0.0; t * d];
    let mut qkv = vec![0.0; t * 3 * d];
    let mut h = vec![0.0; t * 2 * c.d_ff];
    let mut ctc = Vec::new();
    for (i, b) in self.blocks.iter().enumerate() {
      rms(&x, &b.norm_ff1, eps, &mut y);
      b.ff1.add(&y, &mut h, &mut x, t, 0.5);

      rms(&x, &b.norm_attn, eps, &mut y);
      gemm(&y, &b.qkv, &mut qkv, t, Epilogue::Bias);
      for row in qkv.chunks_exact_mut(3 * d) {
        rms_in_place(&mut row[..d], &b.q_norm, eps);
        rms_in_place(&mut row[d..2 * d], &b.k_norm, eps);
      }
      rope(&mut qkv, &table, [c.heads, hd, hd], true);
      attention(&qkv, 3 * d, &qkv[2 * d..], 3 * d, &mut y, t, c.heads);
      gemm(&y, &b.out, &mut x, t, Epilogue::Residual(1.0));

      rms(&x, &b.norm_conv, eps, &mut y);
      let glu = &mut qkv[..t * 2 * d];
      gemm(&y, &b.pw1, glu, t, Epilogue::Bias);
      conv_glu(glu, (&b.dw.0, &b.dw.1), (&b.bn.0, &b.bn.1), false, &mut y);
      gemm(&y, &b.pw2, &mut x, t, Epilogue::Residual(1.0));

      rms(&x, &b.norm_ff2, eps, &mut y);
      b.ff2.add(&y, &mut h, &mut x, t, 0.5);
      if i == c.ctc_layer {
        ctc.clone_from(&x);
      }
    }

    rms_in_place(&mut x, &self.norm, eps);
    let mut states = vec![0.0; t * c.dec_d];
    gemm(&x, &self.proj, &mut states, t, Epilogue::Bias);
    Encoded { t, states, ctc }
  }

  /// The 8× subsampling: rows `[t][d]` and their number.
  fn subsample(&self, mel: &[f32]) -> (Vec<f32>, usize) {
    let ch = self.cfg.channels;
    let t1 = half(mel.len() / MELS);
    let (t2, f2) = (half(t1), half(half(MELS)));
    let (t, f) = (half(t2), half(f2));
    let mut a = vec![0.0; t2 * f2 * ch];
    self.first(mel, t1, &mut a);
    let mut b = vec![0.0; a.len()];
    gemm(&a, &self.conv3, &mut b, t2 * f2, Epilogue::Silu);
    drop(a);
    let mut h = vec![0.0; t * f * ch];
    depthwise(&b, &self.conv5, [t2, f2, ch], &mut h);
    drop(b);
    let mut y = vec![0.0; h.len()];
    gemm(&h, &self.conv6, &mut y, t * f, Epilogue::Silu);
    // [t][f][ch] to [t][ch · f].
    for (h, y) in h.chunks_exact_mut(f * ch).zip(y.chunks_exact(f * ch)) {
      for (e, h) in h.iter_mut().enumerate() {
        *h = y[e % f * ch + e / f];
      }
    }
    let mut x = vec![0.0; t * self.cfg.d];
    gemm(&h, &self.out, &mut x, t, Epilogue::Bias);
    (x, t)
  }

  /// conv0 + SiLU, then conv2, into `y` `[t2][MELS / 4][ch]`. conv0's rows are computed per output
  /// row and never stored whole: 30 s of them would take 100 MB.
  fn first(&self, mel: &[f32], t1: usize, y: &mut [f32]) {
    let ch = self.cfg.channels;
    let (frames, f1) = (mel.len() / MELS, half(MELS));
    let f2 = half(f1);
    let ((w0, b0), conv2) = (&self.conv0, &self.conv2);
    par_each(
      y.chunks_exact_mut(f2 * ch).enumerate(),
      || vec![0.0; 3 * f1 * ch],
      |c0, (k, y)| {
        for (i, row) in c0.chunks_exact_mut(f1 * ch).enumerate() {
          let r = (2 * k + i).wrapping_sub(1);
          if r >= t1 {
            row.fill(0.0);
            continue;
          }
          for (c, px) in row.chunks_exact_mut(ch).enumerate() {
            px.copy_from_slice(b0);
            for (tap, w) in w0.chunks_exact(ch).enumerate() {
              let (tm, fm) = ((2 * r + tap / 3).wrapping_sub(1), (2 * c + tap % 3).wrapping_sub(1));
              if tm < frames && fm < MELS {
                let x = mel[tm * MELS + fm];
                px.iter_mut().zip(w).for_each(|(p, w)| *p += w * x);
              }
            }
            px.iter_mut().for_each(|p| *p = silu(*p));
          }
        }
        conv_row(c0, conv2, f1, y);
      },
    );
  }
}

/// One output row `[⌈f/2⌉][ch]` of a depthwise 3×3 conv of stride 2 and padding 1 over frequency,
/// from its three input rows `x` `[3][f][ch]`.
fn conv_row(x: &[f32], (w, b): &Taps, f: usize, y: &mut [f32]) {
  let ch = b.len();
  for (fo, y) in y.chunks_exact_mut(ch).enumerate() {
    y.copy_from_slice(b);
    for (tap, w) in w.chunks_exact(ch).enumerate() {
      let Some(c) = (2 * fo + tap % 3).checked_sub(1).filter(|&c| c < f) else { continue };
      let x = &x[(tap / 3 * f + c) * ch..][..ch];
      y.iter_mut().zip(w).zip(x).for_each(|((y, w), x)| *y += w * x);
    }
  }
}

/// Depthwise 3×3 conv, stride 2, padding 1, + bias over the image `[t][f][ch]`.
fn depthwise(x: &[f32], taps: &Taps, [t, f, ch]: [usize; 3], y: &mut [f32]) {
  let row = f * ch;
  par_each(
    y.chunks_exact_mut(half(f) * ch).enumerate(),
    || vec![0.0; 3 * row],
    |rows, (k, y)| {
      for (i, to) in rows.chunks_exact_mut(row).enumerate() {
        match (2 * k + i).checked_sub(1).filter(|&r| r < t) {
          Some(r) => to.copy_from_slice(&x[r * row..][..row]),
          None => to.fill(0.0),
        }
      }
      conv_row(rows, taps, f, y);
    },
  );
}

struct Layer {
  norm_self: Vec<f32>,
  /// `[q | k | v]`, k and v of the grouped heads.
  qkv: Linear,
  self_norms: [Vec<f32>; 2],
  self_out: Linear,
  norm_cross: Vec<f32>,
  cross_q: Linear,
  /// `[k | v]` of the encoder's states.
  cross_kv: Linear,
  cross_norms: [Vec<f32>; 2],
  cross_out: Linear,
  norm_ff: Vec<f32>,
  ff: SwiGlu,
}

pub struct Decoder {
  cfg: Config,
  /// The token embedding, also the output layer.
  embed: Linear,
  layers: Vec<Layer>,
  norm: Vec<f32>,
  table: Vec<f32>,
}

/// The caches of a decoding, per layer K then V, each `[heads][positions][head_dim]`.
pub struct Cache {
  own: Vec<Vec<f32>>,
  cross: Vec<Vec<f32>>,
  frames: usize,
}

impl Decoder {
  pub fn load(g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, hd) = (cfg.dec_d, cfg.dec_head_dim);
    let grouped = cfg.dec_kv_heads * hd;
    let layers = |i: usize| {
      let p = |name: &str| format!("dec.blocks.{i}.{name}");
      let f32s = |name: &str, n: usize| g.tensor(&p(name), &[n])?.to_f32();
      let norms = |a: &str| {
        Ok::<_, crate::Error>([
          f32s(&format!("{a}.q_norm.weight"), hd)?,
          f32s(&format!("{a}.k_norm.weight"), hd)?,
        ])
      };
      Ok(Layer {
        norm_self: f32s("norm_self.weight", d)?,
        qkv: stacked(g, &p("self_attn"), &[("q", d), ("k", grouped), ("v", grouped)], d, false)?,
        self_norms: norms("self_attn")?,
        self_out: linear(g, &p("self_attn.out"), &[d, d], false)?,
        norm_cross: f32s("norm_cross.weight", d)?,
        cross_q: linear(g, &p("cross_attn.q"), &[d, d], false)?,
        cross_kv: stacked(g, &p("cross_attn"), &[("k", d), ("v", d)], d, false)?,
        cross_norms: norms("cross_attn")?,
        cross_out: linear(g, &p("cross_attn.out"), &[d, d], false)?,
        norm_ff: f32s("norm_ff.weight", d)?,
        ff: SwiGlu::load(g, &p("ffn"), d, cfg.dec_d_ff, false)?,
      })
    };
    Ok(Self {
      embed: linear(g, "dec.embed.token", &[d, cfg.vocab], false)?,
      layers: parallel(cfg.dec_layers, layers)?,
      norm: g.tensor("dec.final_norm.weight", &[d])?.to_f32()?,
      table: super::rope_table(cfg.context, hd, cfg.dec_theta),
      cfg,
    })
  }

  /// The caches for a decoding over the encoder's `states` (`t` rows).
  pub fn cache(&self, states: &[f32], t: usize) -> Cache {
    let d = self.cfg.dec_d;
    let mut kv = vec![0.0; t * 2 * d];
    let cross = (self.layers.iter())
      .map(|l| {
        gemm(states, &l.cross_kv, &mut kv, t, Epilogue::Bias);
        let mut cache = vec![0.0; t * 2 * d];
        for (pos, row) in kv.chunks_exact_mut(2 * d).enumerate() {
          rms_in_place(&mut row[..d], &l.cross_norms[1], self.cfg.eps);
          self.pack(row, &mut cache, t, pos);
        }
        cache
      })
      .collect();
    let own = self.layers.iter().map(|_| vec![0.0; self.cfg.context * 2 * d]).collect();
    Cache { own, cross, frames: t }
  }

  /// One position's `[k | v]` into `cache` (of `cols` positions) at `pos`, rounded to f16 as the
  /// other families' caches; grouped heads are repeated for the queries that share them.
  fn pack(&self, kv: &[f32], cache: &mut [f32], cols: usize, pos: usize) {
    let (heads, hd) = (self.cfg.dec_heads, self.cfg.dec_head_dim);
    let have = kv.len() / 2 / hd;
    for (part, x) in kv.chunks_exact(have * hd).enumerate() {
      for h in 0..heads {
        let from = &x[h * have / heads * hd..][..hd];
        let at = ((part * heads + h) * cols + pos) * hd;
        for (c, x) in cache[at..][..hd].iter_mut().zip(from) {
          *c = f16::from_f32(*x).to_f32();
        }
      }
    }
  }

  /// The decoder on `token` at position `pos`: its last hidden state, for [`logits`](Self::logits).
  pub fn step(&self, c: &mut Cache, token: usize, pos: usize) -> Vec<f32> {
    let cfg = &self.cfg;
    let (d, heads, hd, eps) = (cfg.dec_d, cfg.dec_heads, cfg.dec_head_dim, cfg.eps);
    let grouped = cfg.dec_kv_heads * hd;
    let mut x = self.embed.row(token);
    let (mut y, mut att) = (vec![0.0; d], vec![0.0; d]);
    let mut qkv = vec![0.0; d + 2 * grouped];
    let mut h = vec![0.0; 2 * cfg.dec_d_ff];
    let (cos, sin) = self.table[pos * hd..][..hd].split_at(hd / 2);
    for (l, (own, cross)) in self.layers.iter().zip(c.own.iter_mut().zip(&c.cross)) {
      rms(&x, &l.norm_self, eps, &mut y);
      gemv(&y, &l.qkv, &mut qkv, Epilogue::Bias);
      rms_in_place(&mut qkv[..d], &l.self_norms[0], eps);
      rms_in_place(&mut qkv[d..d + grouped], &l.self_norms[1], eps);
      for head in qkv[..d + grouped].chunks_exact_mut(hd) {
        let (a, b) = head.split_at_mut(hd / 2);
        for i in 0..hd / 2 {
          (a[i], b[i]) = (a[i] * cos[i] - b[i] * sin[i], b[i] * cos[i] + a[i] * sin[i]);
        }
      }
      self.pack(&qkv[d..], own, cfg.context, pos);
      attend(&qkv[..d], own, cfg.context, pos + 1, &mut att, heads);
      gemv(&att, &l.self_out, &mut x, Epilogue::Residual(1.0));

      rms(&x, &l.norm_cross, eps, &mut y);
      gemv(&y, &l.cross_q, &mut qkv[..d], Epilogue::Bias);
      rms_in_place(&mut qkv[..d], &l.cross_norms[0], eps);
      attend(&qkv[..d], cross, c.frames, c.frames, &mut att, heads);
      gemv(&att, &l.cross_out, &mut x, Epilogue::Residual(1.0));

      rms(&x, &l.norm_ff, eps, &mut y);
      l.ff.add(&y, &mut h, &mut x, 1, 1.0);
    }
    rms_in_place(&mut x, &self.norm, eps);
    x
  }

  pub fn logits(&self, state: &[f32]) -> Vec<f32> {
    let mut logits = vec![0.0; self.cfg.vocab];
    gemv(state, &self.embed, &mut logits, Epilogue::Bias);
    logits
  }
}
