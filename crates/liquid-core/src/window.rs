// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! One detached TBPTT window. The caller owns all storage.
use crate::{Error, Kind, Model, Objective};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Trainable {
    #[default]
    Full,
    Readout,
    Cell,
    CellAndReadout,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Optimizer {
    #[default]
    Sgd,
    Momentum,
    Adam,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TrainConfig {
    pub trainable: Trainable,
    pub optimizer: Optimizer,
    pub cache: bool,
    /// Maximum global L2 norm of the selected gradients. Zero disables clipping.
    pub clip: f32,
}

/// All counts are in f32 elements. Parameters is included in scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WindowSize {
    pub scratch: usize,
    pub persistent: usize,
    pub parameters: usize,
}

impl Model<'_> {
    pub fn cfc_window_size(&self, steps: usize, cfg: TrainConfig) -> Result<WindowSize, Error> {
        let s = self.shape();
        if s.kind != Kind::CfC {
            return Err(Error::Format);
        }
        if !cfg.clip.is_finite() || cfg.clip < 0. {
            return Err(Error::Numeric);
        }
        let (i, h, b, o) = (s.inputs, s.hidden, s.backbone, s.outputs);
        let limit = isize::MAX as usize / 4;
        if steps == 0 || steps > limit / i.max(o) {
            return Err(Error::Size);
        }
        let backbone = b * (i + h + 1);
        let head = o * (h + 1);
        let p = self.parameter_count();
        let parameters = match cfg.trainable {
            Trainable::Full => p,
            Trainable::Readout => head,
            Trainable::Cell => p - backbone - head,
            Trainable::CellAndReadout => p - backbone,
        };
        let persistent = h + match cfg.optimizer {
            Optimizer::Sgd => 0,
            Optimizer::Momentum => parameters,
            Optimizer::Adam => 2 * parameters + 2,
        };
        let mut scratch = parameters + s.workspace_len();
        if cfg.trainable != Trainable::Readout {
            let stride = h + if cfg.cache { 3 * h + b + o } else { 0 };
            scratch = steps
                .checked_mul(stride)
                .and_then(|n| n.checked_add(scratch + 3 * h + b))
                .ok_or(Error::Size)?;
        }
        if scratch > limit || persistent > limit {
            return Err(Error::Size);
        }
        Ok(WindowSize {
            scratch,
            persistent,
            parameters,
        })
    }
}

// Use the largest component to keep the norm finite even for very large gradients.
pub(crate) fn clip_scale(g: &[f32], clip: f32) -> f32 {
    if clip == 0. {
        return 1.;
    }
    let max = g.iter().fold(0.0f32, |a, x| a.max(x.abs()));
    if max == 0. {
        return 1.;
    }
    let sum = g
        .iter()
        .map(|v| {
            let r = v / max;
            r * r
        })
        .sum::<f32>();
    ((clip / max) / libm::sqrtf(sum)).min(1.)
}

/// One call advances a stream by dt.len() frames, then updates the selected
/// weights once. Start with zeroed persistent storage and keep the same model,
/// optimizer and selection. Zero just the first H floats at episode boundaries.
/// Failures leave weights and persistent storage unchanged. The scratch prefix
/// contains the selected raw gradients in file order on success.
#[allow(clippy::too_many_arguments)]
pub fn cfc_train_window(
    blob: &mut [u8],
    x: &[f32],
    dt: &[f32],
    signal: &[f32],
    mode: Objective,
    cfg: TrainConfig,
    lr: f32,
    persistent: &mut [f32],
    scratch: &mut [f32],
) -> Result<f32, Error> {
    let m = Model::from_bytes(blob)?;
    let layout = m.cfc_window_size(dt.len(), cfg)?;
    if persistent.len() != layout.persistent || scratch.len() < layout.scratch {
        return Err(Error::Size);
    }
    if !lr.is_finite() || lr <= 0. || persistent.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numeric);
    }
    let s = m.shape();
    let (state, opt) = persistent.split_at_mut(s.hidden);
    let n = layout.parameters;
    let start = m.parameter_count()
        - n
        - if cfg.trainable == Trainable::Cell {
            s.outputs * (s.hidden + 1)
        } else {
            0
        };
    let loss = m.window_gradient(x, dt, signal, mode, cfg, state, scratch)?;
    let (grad, tail) = scratch.split_at(n);
    let scale = clip_scale(grad, cfg.clip);
    update(
        &mut blob[12 + 4 * start..12 + 4 * (start + n)],
        grad,
        scale,
        lr,
        opt,
        cfg.optimizer,
    )?;
    state.copy_from_slice(&tail[..s.hidden]);
    Ok(loss)
}

pub(crate) fn update(
    weights: &mut [u8],
    grad: &[f32],
    scale: f32,
    lr: f32,
    opt: &mut [f32],
    kind: Optimizer,
) -> Result<(), Error> {
    let n = grad.len();
    // Adam stores 1-beta^t directly, including two bias-correction scalars.
    let (d1, d2) = if kind == Optimizer::Adam {
        let a = opt[2 * n];
        let b = opt[2 * n + 1];
        if !(0.0..=1.).contains(&a)
            || !(0.0..=1.).contains(&b)
            || opt[n..2 * n].iter().any(|&v| v < 0.)
        {
            return Err(Error::State);
        }
        (0.9 * a + 0.1, 0.999 * b + 0.001)
    } else {
        (1., 1.)
    };
    // Two passes avoid a second parameter buffer and keep failures atomic.
    for commit in [false, true] {
        for (j, bytes) in weights.chunks_exact_mut(4).enumerate() {
            let w = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let g = grad[j] * scale;
            let step = match kind {
                Optimizer::Sgd => g,
                Optimizer::Momentum => {
                    let v = 0.9 * opt[j] + g;
                    if commit {
                        opt[j] = v;
                    }
                    v
                }
                Optimizer::Adam => {
                    let m = 0.9 * opt[j] + 0.1 * g;
                    let v = 0.999 * opt[n + j] + 0.001 * g * g;
                    let vhat = v / d2;
                    if !vhat.is_finite() {
                        return Err(Error::Numeric);
                    }
                    if commit {
                        opt[j] = m;
                        opt[n + j] = v;
                    }
                    (m / d1) / (libm::sqrtf(vhat) + 1e-8)
                }
            };
            let next = w - lr * step;
            if !next.is_finite() {
                return Err(Error::Numeric);
            }
            if commit {
                bytes.copy_from_slice(&next.to_le_bytes());
            }
        }
    }
    if kind == Optimizer::Adam {
        opt[2 * n] = d1;
        opt[2 * n + 1] = d2;
    }
    Ok(())
}
