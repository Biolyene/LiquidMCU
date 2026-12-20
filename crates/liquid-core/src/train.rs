// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Sequence gradients for dense default-mode CFC1. No heap or per-frame stack arrays.
use crate::{sigmoid, Error, Kind, Model, TrainConfig, Trainable};

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum Objective {
    /// Mean over time of half the sum of squared errors.
    Squared,
    /// Exact vector-Jacobian product. Supply dL/dy, without extra normalization.
    Upstream,
}

impl Model<'_> {
    #[inline]
    fn add_derivative(&self, start: usize, delta: f32, dst: &mut [f32]) {
        let row = &self.params.as_chunks::<4>().0[start..start + dst.len()];
        for (g, &bytes) in dst.iter_mut().zip(row) {
            *g += f32::from_le_bytes(bytes) * delta;
        }
    }

    pub fn parameter_count(&self) -> usize {
        self.params.len() / 4
    }

    /// Float count including the gradient prefix, hidden tape and scratch.
    pub fn cfc_train_len(&self, steps: usize) -> Result<usize, Error> {
        Ok(self.cfc_window_size(steps, TrainConfig::default())?.scratch)
    }

    /// A fresh zero-state rollout. x and supervision are time-major. On success
    /// work[..parameter_count()] holds gradients in the original CFC1 row order.
    /// On failure discard the scratch. The model is immutable throughout.
    pub fn cfc_backward(
        &self,
        x: &[f32],
        dt: &[f32],
        signal: &[f32],
        mode: Objective,
        work: &mut [f32],
    ) -> Result<f32, Error> {
        self.window_gradient(x, dt, signal, mode, TrainConfig::default(), &[], work)
    }

    // The gradient prefix is followed by the rollout workspace. Its first H
    // elements hold the final pre-update state until the caller commits it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn window_gradient(
        &self,
        x: &[f32],
        dt: &[f32],
        signal: &[f32],
        mode: Objective,
        cfg: TrainConfig,
        initial: &[f32],
        work: &mut [f32],
    ) -> Result<f32, Error> {
        let s = self.shape();
        let (i, h, o, b) = (s.inputs, s.hidden, s.outputs, s.backbone);
        let t = dt.len();
        let layout = self.cfc_window_size(t, cfg)?;
        let size = layout.scratch;
        if t.checked_mul(i) != Some(x.len())
            || t.checked_mul(o) != Some(signal.len())
            || work.len() < size
        {
            return Err(Error::Size);
        }
        self.validate()?;
        let count = self.parameter_count();
        let (grad, rest) = work[..size].split_at_mut(layout.parameters);
        let first = if cfg.trainable == Trainable::Cell {
            b * (i + h + 1)
        } else {
            count - grad.len()
        };
        let train_head = cfg.trainable != Trainable::Cell;
        let readout = cfg.trainable == Trainable::Readout;
        let (tmp, rest) = rest.split_at_mut(s.workspace_len());
        let (tape, rest) = rest.split_at_mut(if readout { 0 } else { (t + 1) * h });
        let (mut dh, rest) = rest.split_at_mut(if readout { 0 } else { h });
        let (mut prev, rest) = rest.split_at_mut(if readout { 0 } else { h });
        let (df, cache) = rest.split_at_mut(if readout { 0 } else { b });
        let width = cache.len() / t;
        grad.fill(0.);
        dh.fill(0.);
        tmp.fill(0.);
        if !initial.is_empty() {
            tmp[..h].copy_from_slice(initial);
        }
        if !readout {
            tape[..h].copy_from_slice(&tmp[..h]);
        }
        let head = count - o * (1 + h);
        let mut result = 0.;
        for n in 0..t {
            let input = &x[n * i..n * i + i];
            let y = if width == 0 {
                self.step(tmp, input, dt[n])?
            } else {
                if !dt[n].is_finite() || dt[n] <= 0. || input.iter().any(|v| !v.is_finite()) {
                    return Err(Error::Numeric);
                }
                self.cfc_step(
                    tmp,
                    input,
                    dt[n],
                    None,
                    &mut cache[n * width..(n + 1) * width],
                )?
            };
            for (j, &v) in y.iter().enumerate() {
                let q = signal[n * o + j];
                result += match mode {
                    Objective::Squared => 0.5 * (v - q) * (v - q) / t as f32,
                    Objective::Upstream => v * q,
                };
            }
            if readout {
                // A frozen recurrent network needs neither a tape nor a reverse pass.
                for (j, row) in grad.chunks_exact_mut(h + 1).enumerate() {
                    let q = signal[n * o + j];
                    let e = match mode {
                        Objective::Squared => (tmp[s.workspace_len() - o + j] - q) / t as f32,
                        Objective::Upstream => q,
                    };
                    row[0] += e;
                    for (g, &v) in row[1..].iter_mut().zip(&tmp[..h]) {
                        *g += e * v;
                    }
                }
            } else {
                tape[(n + 1) * h..(n + 2) * h].copy_from_slice(&tmp[..h]);
            }
        }
        if !result.is_finite() {
            return Err(Error::Numeric);
        }
        let f = &mut tmp[2 * h..2 * h + b];
        let reverse_steps = if readout { 0 } else { t };
        for n in (0..reverse_steps).rev() {
            let saved = &cache[n * width..(n + 1) * width];
            let input = &x[n * i..n * i + i];
            let old = &tape[n * h..n * h + h];
            let state = &tape[(n + 1) * h..(n + 2) * h];
            for j in 0..o {
                let k = head + j * (1 + h);
                let q = signal[n * o + j];
                let e = match mode {
                    Objective::Squared if width != 0 => (saved[3 * h + b + j] - q) / t as f32,
                    Objective::Squared => (self.dot(self.get(k), k + 1, state) - q) / t as f32,
                    Objective::Upstream => q,
                };
                if train_head {
                    grad[k - first] += e;
                }
                for l in 0..h {
                    if train_head {
                        grad[k - first + 1 + l] += e * state[l];
                    }
                    dh[l] += e * self.get(k + 1 + l);
                }
            }
            if width == 0 {
                for (j, v) in f.iter_mut().enumerate() {
                    *v = 1.7159 * libm::tanhf(0.666 * self.affine(j * (i + h + 1), input, old)?);
                }
            } else {
                f.copy_from_slice(&saved[3 * h..3 * h + b]);
            }
            let (left, right): (&[f32], &[f32]) = if b == 0 { (input, old) } else { (f, &[]) };
            let stride = 1 + left.len() + right.len();
            df.fill(0.);
            prev.fill(0.);
            for (j, &d) in dh.iter().enumerate() {
                let k = b * (i + h + 1) + 4 * j * stride;
                let (a, c, g) = if width != 0 {
                    (saved[3 * j], saved[3 * j + 1], saved[3 * j + 2])
                } else {
                    let z = |l: usize| self.affine(k + l * stride, left, right);
                    let a = libm::tanhf(z(0)?);
                    let c = libm::tanhf(z(1)?);
                    let g = sigmoid(z(2)? * dt[n] + z(3)?);
                    (a, c, g)
                };
                let dg = d * (c - a) * g * (1. - g);
                let deltas = [
                    d * (1. - g) * (1. - a * a),
                    d * g * (1. - c * c),
                    dg * dt[n],
                    dg,
                ];
                for (r, delta) in deltas.into_iter().enumerate() {
                    let p = k + r * stride;
                    let row = &mut grad[p - first..p - first + stride];
                    row[0] += delta;
                    for (g, &v) in row[1..].iter_mut().zip(left.iter().chain(right)) {
                        *g += delta * v;
                    }
                    // x is an observation. Only the previous state needs a derivative.
                    if b == 0 {
                        self.add_derivative(p + 1 + i, delta, prev);
                    } else {
                        self.add_derivative(p + 1, delta, df);
                    }
                }
            }
            for j in 0..b {
                let p = j * (i + h + 1);
                let u = f[j] / 1.7159;
                let d = df[j] * 1.7159 * 0.666 * (1. - u * u);
                if first == 0 {
                    grad[p] += d;
                    for (g, &v) in grad[p + 1..p + 1 + i + h]
                        .iter_mut()
                        .zip(input.iter().chain(old))
                    {
                        *g += d * v;
                    }
                }
                self.add_derivative(p + 1 + i, d, prev);
            }
            core::mem::swap(&mut dh, &mut prev);
        }
        if grad.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numeric);
        }
        Ok(result)
    }
}

/// Update a writable RAM copy in place. Preflight every coefficient before writing.
pub fn cfc_apply(blob: &mut [u8], gradient: &[f32], lr: f32) -> Result<(), Error> {
    let m = Model::from_bytes(blob)?;
    if m.shape().kind != Kind::CfC {
        return Err(Error::Format);
    }
    if m.parameter_count() != gradient.len() {
        return Err(Error::Size);
    }
    if !lr.is_finite()
        || lr <= 0.
        || gradient
            .iter()
            .enumerate()
            .any(|(j, &g)| !(m.get(j) - lr * g).is_finite())
    {
        return Err(Error::Numeric);
    }
    for (bytes, &g) in blob[12..].chunks_exact_mut(4).zip(gradient) {
        let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        bytes.copy_from_slice(&(v - lr * g).to_le_bytes());
    }
    Ok(())
}
