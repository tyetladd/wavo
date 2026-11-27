// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM v4's encoder shape: Zapformer, as wavoscribe's converter writes it from Sber's
//! `config.json` (`stt.gigaam.encoder.model = zapformer`, the shape under `stt.zapformer.*`).
//! Stacks of layers at their own frame rates (`merge` frames into one), each `dims[k]` wide.

use crate::error::{Result, bail};
use crate::gguf::Gguf;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
  /// The frontend's three 2-D convolutions' channels.
  pub channels: [usize; 3],
  pub dims: Vec<usize>,
  pub layers: Vec<usize>,
  pub heads: Vec<usize>,
  /// Query, key and value head width, the same in every stack.
  pub head_dim: usize,
  /// How many 40 ms frames one of the stack's frames is.
  pub merge: Vec<usize>,
  /// Feed-forward width over the stack's width.
  pub ff: Vec<usize>,
  /// The conv module's kernel; 0 for a stack without one (and without its second feed-forward).
  pub kernel: Vec<usize>,
  pub theta: f64,
}

/// Whether the file's encoder is Zapformer (GigaAM v4) rather than v3's Conformer.
pub fn is_zapformer(g: &Gguf) -> Result<bool> {
  Ok(g.optional::<&str>("stt.gigaam.encoder.model")? == Some("zapformer"))
}

impl Config {
  pub fn load(g: &Gguf) -> Result<Self> {
    let list = |key: &str| -> Result<Vec<usize>> {
      Ok(g.array::<u32>(&format!("stt.zapformer.{key}"))?.into_iter().map(|v| v as usize).collect())
    };
    let channels = list("frontend_channels")?;
    let Ok(channels) = <[usize; 3]>::try_from(channels.as_slice()) else {
      bail!("stt.zapformer.frontend_channels has {} values, not 3", channels.len());
    };
    if !g.get::<bool>("stt.zapformer.causal_frontend")? {
      bail!("only Zapformer's causal frontend is supported");
    }
    let cfg = Self {
      channels,
      dims: list("dims")?,
      layers: list("layers")?,
      heads: list("heads")?,
      head_dim: g.get::<u32>("stt.zapformer.head_dim")? as usize,
      merge: list("merge")?,
      ff: list("ff_multiple")?,
      kernel: list("conv_kernel")?,
      theta: g.get::<u32>("stt.zapformer.rope_theta")? as f64,
    };
    let n = cfg.dims.len();
    let lists = [&cfg.layers, &cfg.heads, &cfg.merge, &cfg.ff, &cfg.kernel];
    if n == 0 || lists.iter().any(|l| l.len() != n) {
      bail!("stt.zapformer's lists aren't all {n} long");
    }
    if cfg.merge.contains(&0) {
      bail!("stt.zapformer.merge has a 0");
    }
    if !cfg.head_dim.is_multiple_of(2) {
      bail!("stt.zapformer.head_dim is {}, not even", cfg.head_dim);
    }
    Ok(cfg)
  }
}

#[cfg(test)]
pub(crate) mod tests {
  use std::path::PathBuf;

  use super::*;

  fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
  }

  /// A metadata-only GGUF with the tiny model's Zapformer keys (wavoscribe's converter test model:
  /// one layer per stack, 64 wide, 2 heads), or v3's keys without them.
  pub(crate) fn metadata(zapformer: bool) -> Gguf {
    let mut kv = Vec::new();
    let mut n = 0u64;
    let s = |kv: &mut Vec<u8>, key: &str, v: &str| {
      string(kv, key);
      kv.extend(8u32.to_le_bytes());
      string(kv, v);
    };
    s(&mut kv, "general.architecture", "gigaam");
    n += 1;
    if zapformer {
      s(&mut kv, "stt.gigaam.encoder.model", "zapformer");
      n += 1;
      for (key, values) in [
        ("frontend_channels", &[16u32, 32, 64][..]),
        ("dims", &[64, 64, 64]),
        ("layers", &[1, 1, 1]),
        ("heads", &[2, 2, 2]),
        ("merge", &[1, 2, 1]),
        ("ff_multiple", &[4, 4, 4]),
        ("conv_kernel", &[5, 0, 5]),
      ] {
        string(&mut kv, &format!("stt.zapformer.{key}"));
        kv.extend(9u32.to_le_bytes());
        kv.extend(4u32.to_le_bytes());
        kv.extend((values.len() as u64).to_le_bytes());
        values.iter().for_each(|v| kv.extend(v.to_le_bytes()));
        n += 1;
      }
      for (key, v) in [("head_dim", 32u32), ("rope_theta", 10_000)] {
        string(&mut kv, &format!("stt.zapformer.{key}"));
        kv.extend(4u32.to_le_bytes());
        kv.extend(v.to_le_bytes());
        n += 1;
      }
      string(&mut kv, "stt.zapformer.causal_frontend");
      kv.extend(7u32.to_le_bytes());
      kv.push(1);
      n += 1;
    }
    let mut f = b"GGUF".to_vec();
    f.extend(3u32.to_le_bytes());
    f.extend(0u64.to_le_bytes());
    f.extend(n.to_le_bytes());
    f.extend(kv);
    f.resize(f.len().next_multiple_of(32), 0);
    let len = f.len();
    Gguf::parse(f, len, PathBuf::new()).unwrap()
  }

  #[test]
  fn loads_a_v4_config() {
    let g = metadata(true);
    assert!(is_zapformer(&g).unwrap());
    let cfg = Config::load(&g).unwrap();
    assert_eq!(cfg.channels, [16, 32, 64]);
    assert_eq!((cfg.dims, cfg.layers, cfg.heads), (vec![64; 3], vec![1; 3], vec![2; 3]));
    assert_eq!((cfg.merge, cfg.kernel, cfg.head_dim), (vec![1, 2, 1], vec![5, 0, 5], 32));
    assert_eq!(cfg.theta, 10_000.0);
    assert!(!is_zapformer(&metadata(false)).unwrap());
  }
}
