// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM v4's Zapformer encoder on the CPU, full context, one utterance: the reference is Sber's
//! `gigaam/encoder.py` `ZapformerEncoder.forward` with chunk −1 (no streaming).
//!
//! - Frontend: a causal 2-D conv stack over `[time][mel]` (3×3, then two 3×3 at stride 2 in both
//!   axes, each with SiLU), a ConvNeXt block, and a linear layer over the flattened channels: one
//!   frame every 40 ms. Kept channels-last (`[t][f][c]`), so 1×1 convs are plain GEMMs.
//! - Stacks at their own frame rates: `merge` consecutive frames side by side become one, the
//!   stack's orthogonal projection maps them to its width, its layers run, and the transposed
//!   projection of a weighted bypass of every layer's output is added back to the stack's input.
//! - A layer: `r = x; x += ff1(x); x += attention(qk from r, v from x); x += conv(x); x += ff2(x);
//!   x = rms_norm(r + (x − r) / 4)`, with gated values, gated outputs and interleaved RoPE.
//!
//! With one utterance the only frame outside it is the zero frame a merging stack's input is padded
//! with: the other stacks run on the utterance's own frames, which is the same as the reference's
//! masking (the padded frame is no attention key and convolves as zero padding).

use super::gemm::{Linear, gemm};
use super::ops::{exp, silu};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gigaam::zap::Config;
use crate::gpu::Epilogue;

fn sigmoid(x: f32) -> f32 {
  1.0 / (1.0 + exp(-x))
}

/// RMSNorm in place over rows of `w.len()`: `x / √(mean(x²) + eps) · w`.
fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
  for row in x.chunks_exact_mut(w.len()) {
    let ms = row.iter().map(|v| v * v).sum::<f32>() / w.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    row.iter_mut().zip(w).for_each(|(v, w)| *v *= inv * w);
  }
}

/// `c = a·Wᵀ + b` for the rows of `a`.
fn linear(a: &[f32], l: &Linear, epilogue: Epilogue) -> Vec<f32> {
  let m = a.len() / l.k;
  let mut c = vec![0.0; m * l.n];
  gemm(a, l, &mut c, m, epilogue);
  c
}

/// A 2-D convolution over channels-last `x` `[t][f][cin]`, zero-padded by `pad` (time before,
/// time after, frequency on each side), kernel 3×3 at `stride` in both axes: im2col with columns
/// in PyTorch's weight order (input channel, kernel row, kernel column), then one GEMM.
fn conv2d(
  x: &[f32],
  (t, f, cin): (usize, usize, usize),
  l: &Linear,
  (before, after, side): (usize, usize, usize),
  stride: usize,
) -> (Vec<f32>, usize, usize) {
  let (tp, fp) = (t + before + after, f + 2 * side);
  let (to, fo) = ((tp - 3) / stride + 1, (fp - 3) / stride + 1);
  let k = cin * 9;
  let mut cols = vec![0.0; to * fo * k];
  for ot in 0..to {
    for of in 0..fo {
      let row = &mut cols[(ot * fo + of) * k..][..k];
      for kt in 0..3 {
        let it = (ot * stride + kt) as isize - before as isize;
        if it < 0 || it >= t as isize {
          continue;
        }
        for kf in 0..3 {
          let jf = (of * stride + kf) as isize - side as isize;
          if jf < 0 || jf >= f as isize {
            continue;
          }
          let src = &x[(it as usize * f + jf as usize) * cin..][..cin];
          for (c, v) in src.iter().enumerate() {
            row[c * 9 + kt * 3 + kf] = *v;
          }
        }
      }
    }
  }
  let mut y = vec![0.0; to * fo * l.n];
  gemm(&cols, l, &mut y, to * fo, Epilogue::Silu);
  (y, to, fo)
}

struct Layer {
  ff1: (Linear, Linear),
  ff2: Option<(Linear, Linear)>,
  attn_norm: Vec<f32>,
  qk: Linear,
  vg: Linear,
  out: Linear,
  conv: Option<Conv>,
  norm: Vec<f32>,
}

/// The conv module: in (values and gates), depthwise weights `[ch][kernel]` and bias, the mean's
/// weights, out.
struct Conv {
  inp: Linear,
  w: Vec<f32>,
  b: Vec<f32>,
  mean_w: Vec<f32>,
  out: Linear,
}

struct Stack {
  merge: usize,
  heads: usize,
  proj: Linear,
  proj_t: Linear,
  residual_scales: Vec<f32>,
  input_scale: f32,
  layers: Vec<Layer>,
}

pub struct Zapformer {
  cfg: Config,
  conv: [Linear; 3],
  /// ConvNeXt: depthwise 3×3 `[ch][9]` and bias, then the two 1×1.
  dw: (Vec<f32>, Vec<f32>),
  pw: (Linear, Linear),
  embed: Linear,
  stacks: Vec<Stack>,
  out_norm: (f32, f32),
  head: Linear,
}

impl Zapformer {
  /// The encoder from the file, with `head` the head's last linear layer and its dims (the RNN-T
  /// joint's encoder projection or the CTC layer), as v3's.
  pub fn load(g: &Gguf, cfg: Config, (head, head_dims): (&str, &[usize])) -> Result<Self> {
    let f32s = |name: &str, dims: &[usize]| g.tensor(name, dims)?.to_f32();
    let lin = |name: &str, dims: &[usize]| -> Result<Linear> {
      let bias = match g.tensor(&format!("{name}.bias"), &dims[dims.len() - 1..]) {
        Ok(b) => b.to_f32()?,
        Err(_) => Vec::new(),
      };
      Linear::new(&[g.tensor(&format!("{name}.weight"), dims)?], bias)
    };
    let [c1, c2, c3] = cfg.channels;
    let embed_dim = cfg.dims[0];
    let flat = c3 * (((64 - 1) / 2 - 1) / 2);
    let conv = [
      lin("zap.embed.conv1", &[3, 3, 1, c1])?,
      lin("zap.embed.conv2", &[3, 3, c1, c2])?,
      lin("zap.embed.conv3", &[3, 3, c2, c3])?,
    ];
    let dw = (
      f32s("zap.embed.convnext.dw.weight", &[3, 3, 1, c3])?,
      f32s("zap.embed.convnext.dw.bias", &[c3])?,
    );
    let pw = (
      lin("zap.embed.convnext.pw1", &[1, 1, c3, 3 * c3])?,
      lin("zap.embed.convnext.pw2", &[1, 1, 3 * c3, c3])?,
    );
    let embed = lin("zap.embed.out", &[flat, embed_dim])?;

    let mut stacks = Vec::new();
    for k in 0..cfg.dims.len() {
      let (d, m, heads) = (cfg.dims[k], cfg.merge[k], cfg.heads[k]);
      let h = heads * cfg.head_dim;
      let ff = cfg.ff[k] * d;
      let input = m * embed_dim;
      let s = format!("zap.s{k}");
      let mut layers = Vec::new();
      for i in 0..cfg.layers[k] {
        let l = format!("{s}.l{i}");
        let pair = |n: &str| -> Result<(Linear, Linear)> {
          Ok((lin(&format!("{l}.{n}.in"), &[d, ff])?, lin(&format!("{l}.{n}.out"), &[ff, d])?))
        };
        let kernel = cfg.kernel[k];
        let conv = if kernel > 0 {
          Some(Conv {
            inp: lin(&format!("{l}.conv.in"), &[d, 2 * d])?,
            w: f32s(&format!("{l}.conv.dw.weight"), &[kernel, 1, d])?,
            b: f32s(&format!("{l}.conv.dw.bias"), &[d])?,
            mean_w: f32s(&format!("{l}.conv.mean.weight"), &[d])?,
            out: lin(&format!("{l}.conv.out"), &[d, d])?,
          })
        } else {
          None
        };
        layers.push(Layer {
          ff1: pair("ff1")?,
          ff2: if kernel > 0 { Some(pair("ff2")?) } else { None },
          attn_norm: f32s(&format!("{l}.attn.norm.weight"), &[d])?,
          qk: lin(&format!("{l}.attn.qk"), &[d, 2 * h])?,
          vg: lin(&format!("{l}.attn.vg"), &[d, 3 * h])?,
          out: lin(&format!("{l}.attn.out"), &[h, d])?,
          conv,
          norm: f32s(&format!("{l}.norm.weight"), &[d])?,
        });
      }
      stacks.push(Stack {
        merge: m,
        heads,
        proj: Linear::new(&[g.tensor(&format!("{s}.proj.weight"), &[input, d])?], Vec::new())?,
        proj_t: Linear::new(&[g.tensor(&format!("{s}.proj_t.weight"), &[d, input])?], Vec::new())?,
        residual_scales: f32s(&format!("{s}.residual_scales"), &[cfg.layers[k] + 1])?,
        input_scale: f32s(&format!("{s}.input_scale"), &[1])?[0],
        layers,
      });
    }
    let out_norm = (f32s("zap.out_norm.scale", &[1])?[0], f32s("zap.out_norm.eps", &[1])?[0]);
    Ok(Self { conv, dw, pw, embed, stacks, out_norm, head: lin(head, head_dims)?, cfg })
  }

  /// Encodes `mel` `[mel frames][64]` and returns the head's outputs `[frames][outputs]`.
  pub fn run(&self, mel: &[f32]) -> Vec<f32> {
    self.trace(mel, |_, _| {})
  }

  /// [run](Self::run), handing `f` each stage's output by the reference dump's names: `embed`,
  /// `layer.<i>`, `stack<k>` (back at 40 ms), `encoded` and `head`.
  pub fn trace(&self, mel: &[f32], mut f: impl FnMut(&str, &[f32])) -> Vec<f32> {
    let mels = 64;
    let frames = mel.len() / mels;
    if frames < 4 {
      return Vec::new();
    }
    let mut x = self.frontend(mel, frames);
    f("embed", &x);
    let embed = self.cfg.dims[0];
    let t = x.len() / embed;
    let mut layer = 0;
    for (k, stack) in self.stacks.iter().enumerate() {
      // A merging stack's input is padded to whole groups; the others drop the padding.
      let m = stack.merge;
      x.resize(t.next_multiple_of(m) * embed, 0.0);
      x = stack.run(x, self.cfg.head_dim, self.cfg.theta, &mut |out| {
        f(&format!("layer.{layer}"), out);
        layer += 1;
      });
      f(&format!("stack{k}"), &x);
      if self.stacks.get(k + 1).is_none_or(|next| next.merge == 1) {
        x.truncate(t * embed);
      }
    }
    x.truncate(t * embed);
    let (scale, eps) = self.out_norm;
    for row in x.chunks_exact_mut(embed) {
      let ms = row.iter().map(|v| v * v).sum::<f32>() / embed as f32;
      let k = scale / (ms + eps * eps).sqrt();
      row.iter_mut().for_each(|v| *v *= k);
    }
    f("encoded", &x);
    let out = linear(&x, &self.head, Epilogue::Bias);
    f("head", &out);
    out
  }

  /// The frontend: `[t][embed]` at 40 ms.
  fn frontend(&self, mel: &[f32], frames: usize) -> Vec<f32> {
    let [_, _, c3] = self.cfg.channels;
    // conv1: causal in time (2 frames before), 1 mel on each side.
    let (x, t, f) = conv2d(mel, (frames, 64, 1), &self.conv[0], (2, 0, 1), 1);
    let (x, t, f) = conv2d(&x, (t, f, self.conv[0].n), &self.conv[1], (1, 1, 0), 2);
    let (x, t, f) = conv2d(&x, (t, f, self.conv[1].n), &self.conv[2], (1, 1, 0), 2);
    // ConvNeXt: causal depthwise 3×3, 1×1 to 3×, SiLU, 1×1 back, plus the input.
    let (w, b) = &self.dw;
    let mut y = vec![0.0; x.len()];
    for ot in 0..t {
      for of in 0..f {
        let out = &mut y[(ot * f + of) * c3..][..c3];
        out.copy_from_slice(b);
        for kt in 0..3 {
          let Some(it) = (ot + kt).checked_sub(2) else { continue };
          for kf in 0..3 {
            let Some(jf) = (of + kf).checked_sub(1).filter(|&j| j < f) else { continue };
            let src = &x[(it * f + jf) * c3..][..c3];
            for (c, o) in out.iter_mut().enumerate() {
              *o += w[c * 9 + kt * 3 + kf] * src[c];
            }
          }
        }
      }
    }
    let h = linear(&y, &self.pw.0, Epilogue::Silu);
    let mut x = x;
    gemm(&h, &self.pw.1, &mut x, t * f, Epilogue::Residual(1.0));
    // `[t][f][c]` to the reference's flattening, `[t][c][f]`.
    let mut flat = vec![0.0; t * c3 * f];
    for ot in 0..t {
      for of in 0..f {
        for c in 0..c3 {
          flat[ot * c3 * f + c * f + of] = x[(ot * f + of) * c3 + c];
        }
      }
    }
    linear(&flat, &self.embed, Epilogue::Bias)
  }
}

impl Stack {
  /// The stack over `x` `[frames][embed]` (frames a multiple of `merge`), returning the same shape;
  /// `each` gets every layer's output.
  fn run(&self, x_in: Vec<f32>, hd: usize, theta: f64, each: &mut dyn FnMut(&[f32])) -> Vec<f32> {
    let input = self.proj.k;
    let t = x_in.len() / input;
    let d = self.proj.n;
    let x0 = linear(&x_in, &self.proj, Epilogue::Bias);
    let mut bypass: Vec<f32> = x0.iter().map(|v| v * self.residual_scales[0]).collect();
    let mut x: Vec<f32> = x0.iter().map(|v| v * self.input_scale).collect();
    drop(x0);
    let rope = rope_table(t, hd, theta);
    for (i, layer) in self.layers.iter().enumerate() {
      x = layer.run(x, d, self.heads, hd, &rope);
      each(&x);
      let s = self.residual_scales[i + 1];
      bypass.iter_mut().zip(&x).for_each(|(b, v)| *b += s * v);
    }
    let mut out = x_in;
    gemm(&bypass, &self.proj_t, &mut out, t, Epilogue::Residual(1.0));
    out
  }
}

/// Per position `hd / 2` cosines then as many sines of `pos · θ^(−2i/hd)`, in f64 as v3's.
fn rope_table(t: usize, hd: usize, theta: f64) -> Vec<f32> {
  let half = hd / 2;
  let mut table = Vec::with_capacity(t * hd);
  for p in 0..t {
    let angles: Vec<f64> =
      (0..half).map(|i| p as f64 * theta.powf(-2.0 * i as f64 / hd as f64)).collect();
    table.extend(angles.iter().map(|a| a.cos() as f32));
    table.extend(angles.iter().map(|a| a.sin() as f32));
  }
  table
}

impl Layer {
  fn run(&self, mut x: Vec<f32>, d: usize, heads: usize, hd: usize, rope: &[f32]) -> Vec<f32> {
    let t = x.len() / d;
    let r = x.clone();
    let h = heads * hd;

    let a = linear(&x, &self.ff1.0, Epilogue::Silu);
    gemm(&a, &self.ff1.1, &mut x, t, Epilogue::Residual(1.0));

    // Attention: q and k from the normed layer input, v and both gates from x.
    let mut n = r.clone();
    rms_norm(&mut n, &self.attn_norm, 1e-6);
    let mut qk = linear(&n, &self.qk, Epilogue::Bias);
    drop(n);
    let half = hd / 2;
    for (row, table) in qk.chunks_exact_mut(2 * h).zip(rope.chunks_exact(hd)) {
      let (cos, sin) = table.split_at(half);
      for head in row.chunks_exact_mut(hd) {
        for i in 0..half {
          let (x0, x1) = (head[2 * i], head[2 * i + 1]);
          head[2 * i] = x0 * cos[i] - x1 * sin[i];
          head[2 * i + 1] = x0 * sin[i] + x1 * cos[i];
        }
      }
    }
    let vg = linear(&x, &self.vg, Epilogue::Bias);
    let mut v = vec![0.0; t * h];
    for (v, row) in v.chunks_exact_mut(h).zip(vg.chunks_exact(3 * h)) {
      let (val, gi) = (&row[..h], &row[h..2 * h]);
      v.iter_mut().zip(val.iter().zip(gi)).for_each(|(o, (a, g))| *o = a * sigmoid(*g));
    }
    let mut o = vec![0.0; t * h];
    super::ops::attention(&qk, 2 * h, &v, h, &mut o, t, heads);
    drop((qk, v));
    for (o, row) in o.chunks_exact_mut(h).zip(vg.chunks_exact(3 * h)) {
      o.iter_mut().zip(&row[2 * h..]).for_each(|(o, g)| *o *= sigmoid(*g));
    }
    drop(vg);
    gemm(&o, &self.out, &mut x, t, Epilogue::Residual(1.0));

    if let Some(Conv { inp, w, b, mean_w, out }) = &self.conv {
      let yg = linear(&x, inp, Epilogue::Bias);
      let kernel = w.len() / d;
      let pad = (kernel - 1) / 2;
      let mut mean = vec![0f64; d];
      for row in yg.chunks_exact(2 * d) {
        mean.iter_mut().zip(&row[..d]).for_each(|(m, y)| *m += *y as f64);
      }
      let mean: Vec<f32> =
        mean.iter().zip(mean_w).map(|(m, w)| (*m / t as f64) as f32 * w).collect();
      let mut u = vec![0.0; t * d];
      for ti in 0..t {
        let gate = &yg[ti * 2 * d + d..][..d];
        let out = &mut u[ti * d..][..d];
        for c in 0..d {
          let mut z = b[c];
          for j in 0..kernel {
            let Some(s) = (ti + j).checked_sub(pad).filter(|&s| s < t) else { continue };
            z += w[c * kernel + j] * yg[s * 2 * d + c];
          }
          out[c] = silu((z + mean[c]) * sigmoid(gate[c]));
        }
      }
      drop(yg);
      gemm(&u, out, &mut x, t, Epilogue::Residual(1.0));
    }

    if let Some((a, b)) = &self.ff2 {
      let hdn = linear(&x, a, Epilogue::Silu);
      gemm(&hdn, b, &mut x, t, Epilogue::Residual(1.0));
    }

    x.iter_mut().zip(&r).for_each(|(v, r)| *v = r + 0.25 * (*v - r));
    rms_norm(&mut x, &self.norm, 1e-6);
    x
  }
}

#[cfg(test)]
mod tests {
  use std::path::{Path, PathBuf};

  use super::*;

  fn read(dir: &Path, name: &str) -> (Vec<usize>, Vec<f32>) {
    // `shapes.json` is `{"name": [dims], ...}`: read the one list.
    let shapes = std::fs::read_to_string(dir.join("shapes.json")).unwrap();
    let at = shapes.find(&format!("\"{name}\":")).unwrap_or_else(|| panic!("{name} not dumped"));
    let list = &shapes[at..];
    let list = &list[list.find('[').unwrap() + 1..list.find(']').unwrap()];
    let shape: Vec<usize> = list.split(',').map(|d| d.trim().parse().unwrap()).collect();
    let bytes = std::fs::read(dir.join(format!("{name}.f32"))).unwrap();
    (shape, bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
  }

  /// Each traced stage against Sber's reference (`scripts/reference-gigaam.py dump`): max |Δ| over
  /// max |reference| within `bound`, over the reference's rows (a stack's output holds the padded
  /// frame the reference has too).
  fn compare(variant: &str, gguf: &str, bound: f32) {
    let root = PathBuf::from(std::env::var("WAVO_TEST_ZAP").expect("WAVO_TEST_ZAP"));
    let g = Gguf::open(&root.join(gguf)).unwrap();
    let cfg = Config::load(&g).unwrap();
    let head = if variant == "v4_ctc" {
      (
        "head.ctc",
        vec![1, cfg.dims[0], g.get::<u32>("stt.gigaam.head.num_classes").unwrap() as usize],
      )
    } else {
      ("joint.enc", vec![cfg.dims[0], g.get::<u32>("stt.gigaam.joint.hidden").unwrap() as usize])
    };
    let z = Zapformer::load(&g, cfg, (head.0, &head.1)).unwrap();
    let clips = std::fs::read_dir(root.join(variant)).unwrap();
    for clip in clips.map(|c| c.unwrap().path()).filter(|p| p.is_dir()) {
      let (_, mel) = read(&clip, "mel");
      let mut worst = (0f32, String::new());
      z.trace(&mel, |name, got| {
        let (shape, want) = read(&clip, name);
        // The reference carries the padded frame through every stack; this encoder only through
        // the merging one: compare the frames both have.
        let width = shape.last().copied().unwrap_or(1);
        let n = want.len().min(got.len());
        assert!(
          n >= want.len() - width,
          "{}: {name} has {} values, the reference {}",
          clip.display(),
          got.len(),
          want.len()
        );
        let (want, got) = (&want[..n], &got[..n]);
        let max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let (at, err) = want
          .iter()
          .zip(got)
          .map(|(a, b)| (a - b).abs())
          .enumerate()
          .fold((0, 0f32), |m, (i, e)| if e > m.1 { (i, e) } else { m });
        let err = err / max;
        let (row, col) = (at / width, at % width);
        let clip_name = clip.file_name().unwrap().to_string_lossy().into_owned();
        eprintln!("{clip_name} {name}: {err:.2e} at frame {row} of {}, channel {col}", n / width);
        if err > worst.0 {
          worst = (err, name.to_string());
        }
      });
      assert!(worst.0 <= bound, "{}: {} off by {:.2e}", clip.display(), worst.1, worst.0);
      if variant == "v4_ctc" {
        // What decoding sees: each frame's best class, as the reference's.
        let (shape, want) = read(&clip, "head");
        let got = z.run(&mel);
        let n = shape[1];
        let best = |row: &[f32]| {
          row
            .iter()
            .enumerate()
            .fold((0, f32::MIN), |m, (i, &v)| if v > m.1 { (i, v) } else { m })
            .0
        };
        let same =
          want.chunks_exact(n).zip(got.chunks_exact(n)).filter(|(a, b)| best(a) == best(b)).count();
        let share = same as f32 / shape[0] as f32;
        eprintln!("{}: best class agrees on {same} of {} frames", clip.display(), shape[0]);
        assert!(share >= 0.995, "{}: best class agrees on {share}", clip.display());
      }
    }
  }

  /// Every stage of the F32 conversion matches the reference within 3e-2 of its largest value
  /// (`WAVO_TEST_ZAP`: the dumps in `v4_rnnt/` and `v4_ctc/`, and
  /// `gigaam-v4-e2e-{rnnt,ctc}-F32.gguf`). Not closer: wavo's GEMM rounds its inputs to f16, as the
  /// GPU's does (`cpu/gemm.rs`), about 3e-4 a stage, more where a layer amplifies it; a wrong
  /// operation is off by the order of the values. CTC's best class per frame must also agree.
  #[test]
  #[ignore]
  fn matches_the_reference_per_layer() {
    compare("v4_rnnt", "gigaam-v4-e2e-rnnt-F32.gguf", 3e-2);
  }

  /// CTC's last layer amplifies the f16 rounding more than RNN-T's (3.4e-2 on the 29 s clip,
  /// against 3.7e-4 for RNN-T's with the same code): its bound is looser, and the check that
  /// matters is the best class per frame.
  #[test]
  #[ignore]
  fn matches_the_reference_head() {
    compare("v4_ctc", "gigaam-v4-e2e-ctc-F32.gguf", 5e-2);
  }

  /// Silence and audio too short for a frame don't panic, and RNN-T gives no text (`WAVO_TEST_ZAP`
  /// with the Q8 files). CTC writes `Д.` for a second or more of digital zeros: Sber's own code
  /// does too (and v3 e2e-ctc doesn't), so the app must keep silence from it.
  #[test]
  #[ignore]
  fn v4_gives_nothing_for_silence() {
    let root = PathBuf::from(std::env::var("WAVO_TEST_ZAP").expect("WAVO_TEST_ZAP"));
    for name in ["gigaam-v4-e2e-rnnt-Q8_0.gguf", "gigaam-v4-e2e-ctc-Q8_0.gguf"] {
      let model = crate::Model::load_with(root.join(name), crate::Backend::Cpu).unwrap();
      for samples in [0, 800, 16_000] {
        let text = model.transcribe(&vec![0.0; samples]).unwrap().text;
        if name.contains("rnnt") || samples < 16_000 {
          assert_eq!(text.trim(), "", "{name}, {samples} samples of silence");
        } else {
          assert!(text.trim().chars().count() <= 2, "{name}, {samples} samples of silence: {text}");
        }
      }
    }
  }
}
