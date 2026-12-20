// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Experimental fixed-shape CFC1 trainer for examples/cfc.lnn.
//! Recompute activations during reverse traversal to store only 13 floats per step.
use crate::{sigmoid, Error, Kind, Model};

pub const PARAMS: usize = 578;
pub const HEAD: usize = 560;
pub const H: usize = 8;
const B: usize = 12;
const CELL: usize = B * 12;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Sample {
    pub xh: [f32; 11], // x_t followed by h_{t-1}
    pub target: [f32; 2],
}

#[repr(C)]
pub struct Trainer {
    pub weights: [f32; PARAMS],
    pub gradient: [f32; PARAMS],
    pub state: [f32; H],
}

struct Cache {
    f: [f32; B],
    cell: [[f32; 3]; H],
    h: [f32; H],
    y: [f32; 2],
}

fn affine(row: &[f32], x: &[f32]) -> f32 {
    x.iter().zip(&row[1..]).fold(row[0], |a, (v, w)| a + v * w)
}

// Add the parameter derivatives and propagate to the shared inputs of a row.
fn back(w: &[f32], grad: &mut [f32], p: usize, x: &[f32], dx: &mut [f32], d: f32) {
    grad[p] += d;
    for (j, v) in x.iter().enumerate() {
        grad[p + 1 + j] += d * v;
        dx[j] += d * w[p + 1 + j];
    }
}

impl Trainer {
    pub fn load(&mut self, model: Model<'_>) -> Result<(), Error> {
        let sh = model.shape();
        if (sh.kind, sh.inputs, sh.hidden, sh.outputs, sh.backbone) != (Kind::CfC, 3, H, 2, B) {
            return Err(Error::Format);
        }
        model.validate()?;
        for (k, w) in self.weights.iter_mut().enumerate() {
            *w = model.get(k);
        }
        self.state.fill(0.);
        self.gradient.fill(0.);
        Ok(())
    }

    fn forward(&self, xh: &[f32; 11], dt: f32) -> Result<Cache, Error> {
        if !dt.is_finite() || dt <= 0. || xh.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numeric);
        }
        let w = &self.weights;
        let mut c = Cache {
            f: [0.; B],
            cell: [[0.; 3]; H],
            h: [0.; H],
            y: [0.; 2],
        };
        for (i, v) in c.f.iter_mut().enumerate() {
            let z = affine(&w[i * 12..], xh);
            if !z.is_finite() {
                return Err(Error::Numeric);
            }
            *v = 1.7159 * libm::tanhf(0.666 * z);
        }
        for i in 0..H {
            let p = CELL + i * 52;
            let z = |j: usize| affine(&w[p + j * 13..], &c.f);
            let (a, b, t, u) = (z(0), z(1), z(2), z(3));
            let g = t * dt + u;
            if !a.is_finite() || !b.is_finite() || !g.is_finite() {
                return Err(Error::Numeric);
            }
            let (a, b, g) = (libm::tanhf(a), libm::tanhf(b), sigmoid(g));
            c.cell[i] = [a, b, g];
            c.h[i] = (1. - g) * a + g * b;
        }
        for (j, y) in c.y.iter_mut().enumerate() {
            *y = affine(&w[HEAD + j * 9..], &c.h);
            if !y.is_finite() {
                return Err(Error::Numeric);
            }
        }
        Ok(c)
    }

    /// Capture before assigning the label. A window must contain one contiguous,
    /// constant-weight rollout. Gradients stop at its initial hidden state.
    pub fn step(&mut self, x: &[f32; 3], dt: f32, s: &mut Sample) -> Result<[f32; 2], Error> {
        s.xh[..3].copy_from_slice(x);
        s.xh[3..].copy_from_slice(&self.state);
        let c = self.forward(&s.xh, dt)?;
        self.state = c.h;
        Ok(c.y)
    }

    /// Mean over time of half the sum of squared output errors.
    pub fn backward(&mut self, samples: &[Sample], dt: f32) -> Result<f32, Error> {
        if samples.is_empty() {
            return Err(Error::Size);
        }
        self.gradient.fill(0.);
        let inv = 1. / samples.len() as f32;
        let mut loss = 0.;
        let mut dh = [0.; H];
        for s in samples.iter().rev() {
            let c = self.forward(&s.xh, dt)?;
            let w = &self.weights;
            let grad = &mut self.gradient;
            for j in 0..2 {
                let e = c.y[j] - s.target[j];
                loss += 0.5 * e * e;
                back(w, grad, HEAD + j * 9, &c.h, &mut dh, e * inv);
            }
            let mut df = [0.; B];
            for (i, &d) in dh.iter().enumerate() {
                let [a, b, g] = c.cell[i];
                let dz = d * (b - a) * g * (1. - g);
                let ds = [
                    d * (1. - g) * (1. - a * a),
                    d * g * (1. - b * b),
                    dz * dt,
                    dz,
                ];
                for (j, v) in ds.iter().enumerate() {
                    back(w, grad, CELL + i * 52 + j * 13, &c.f, &mut df, *v);
                }
            }
            let mut dxh = [0.; 11];
            for (j, d) in df.iter().enumerate() {
                let tanh = c.f[j] / 1.7159;
                let dz = d * 1.7159 * 0.666 * (1. - tanh * tanh);
                back(w, grad, j * 12, &s.xh, &mut dxh, dz);
            }
            // This adjoint carries later losses across the recurrent edge.
            dh.copy_from_slice(&dxh[3..]);
        }
        if !loss.is_finite() || self.gradient.iter().any(|g| !g.is_finite()) {
            return Err(Error::Numeric);
        }
        Ok(loss * inv)
    }

    pub fn train(&mut self, samples: &[Sample], dt: f32, lr: f32, all: bool) -> Result<f32, Error> {
        if !lr.is_finite() || lr <= 0. {
            return Err(Error::Numeric);
        }
        let loss = self.backward(samples, dt)?;
        let start = if all { 0 } else { HEAD };
        let grad = &self.gradient[start..];
        let w = &mut self.weights[start..];
        if w.iter().zip(grad).any(|(v, g)| !(v - lr * g).is_finite()) {
            return Err(Error::Numeric);
        }
        for (v, g) in w.iter_mut().zip(grad) {
            *v -= lr * g;
        }
        Ok(loss)
    }
}
