// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Dense CfC and LTC inference with borrowed weights and caller-owned memory.
//! Weights are borrowed directly from flash. Each stream owns its workspace.
#![no_std]
#![forbid(unsafe_code)]
pub mod ac;
pub mod actor_critic;
pub mod bptt;
mod cfc;
mod train;
mod window;
pub use train::{cfc_apply, Objective};
pub use window::{cfc_train_window, Optimizer, TrainConfig, Trainable, WindowSize};
mod online;
pub use online::Online;
mod ltc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    CfC,
    Ltc,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum Error {
    Buffer = -1,
    Format = -2,
    Size = -3,
    Numeric = -4,
    State = -5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub inputs: usize,
    pub hidden: usize,
    pub outputs: usize,
    pub substeps: usize,
    pub kind: Kind,
    pub backbone: usize,
}

impl Shape {
    pub fn workspace_len(self) -> usize {
        match self.kind {
            Kind::Ltc => 3 * self.hidden + self.outputs,
            Kind::CfC => 2 * self.hidden + self.backbone + self.outputs,
        }
    }
}

/// CFC1 or LNN1 model. All offsets in the parameter block are measured in floats.
#[derive(Clone, Copy)]
pub struct Model<'a> {
    shape: Shape,
    params: &'a [u8],
}

impl<'a> Model<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, Error> {
        if bytes.len() < 12 {
            return Err(Error::Format);
        }
        let field = |k: usize| u16::from_le_bytes([bytes[k], bytes[k + 1]]) as usize;
        let (i, h, o, s) = (field(4), field(6), field(8), field(10));
        // These bounds keep all offsets representable even on 32-bit MCUs.
        if [i, h, o].iter().any(|n| !(1..=4096).contains(n)) {
            return Err(Error::Format);
        }
        if &bytes[..4] == b"CFC1" {
            return Self::parse_cfc(bytes, i, h, o, s);
        }
        if &bytes[..4] != b"LNN1" || !(1..=64).contains(&s) {
            return Err(Error::Format);
        }
        if bytes.len() != 12 + 4 * (h * (i + h + 3) + o * (h + 1)) {
            return Err(Error::Format);
        }
        let model = Self {
            shape: Shape {
                inputs: i,
                hidden: h,
                outputs: o,
                substeps: s,
                kind: Kind::Ltc,
                backbone: 0,
            },
            params: &bytes[12..],
        };
        // Per neuron: inverse time constant, equilibrium A, bias, input and recurrent row.
        for j in 0..h {
            let leak = model.get(j * (i + h + 3));
            if !leak.is_finite() || leak <= 0.0 {
                return Err(Error::Format);
            }
        }
        Ok(model)
    }

    /// Full scan for invalid coefficients. Use once when loading a new model.
    pub fn validate(&self) -> Result<(), Error> {
        if (0..self.params.len() / 4).all(|j| self.get(j).is_finite()) {
            Ok(())
        } else {
            Err(Error::Format)
        }
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    #[inline]
    fn get(&self, k: usize) -> f32 {
        f32::from_le_bytes(self.params.as_chunks::<4>().0[k])
    }

    #[inline]
    fn dot(&self, mut sum: f32, offset: usize, x: &[f32]) -> f32 {
        // Check the complete row once. CFC1 permits unaligned byte storage.
        let row = &self.params.as_chunks::<4>().0[offset..offset + x.len()];
        for (&bytes, &v) in row.iter().zip(x) {
            sum += f32::from_le_bytes(bytes) * v;
        }
        sum
    }

    /// Start with zeroed work. The first H elements hold persistent state.
    /// Output is borrowed until the workspace is reused. Errors preserve state.
    pub fn step<'b>(
        &self,
        work: &'b mut [f32],
        input: &[f32],
        dt: f32,
    ) -> Result<&'b [f32], Error> {
        self.forward(work, input, dt, None)
    }

    fn forward<'b>(
        &self,
        work: &'b mut [f32],
        input: &[f32],
        dt: f32,
        head: Option<&[f32]>,
    ) -> Result<&'b [f32], Error> {
        let sh = self.shape;
        if work.len() < sh.workspace_len() || input.len() != sh.inputs {
            return Err(Error::Size);
        }
        if !dt.is_finite() || dt <= 0.0 || input.iter().any(|x| !x.is_finite()) {
            return Err(Error::Numeric);
        }
        match sh.kind {
            Kind::CfC => self.cfc_step(work, input, dt, head, &mut []),
            Kind::Ltc => self.ltc_step(work, input, dt, head),
        }
    }

    fn readout(
        &self,
        head: Option<&[f32]>,
        offset: usize,
        state: &[f32],
        out: &mut [f32],
    ) -> Result<(), Error> {
        for (j, y) in out.iter_mut().enumerate() {
            let k = offset + j * (state.len() + 1);
            *y = if let Some(head) = head {
                let row = &head[k - offset..];
                row[1..]
                    .iter()
                    .zip(state)
                    .fold(row[0], |s, (w, x)| s + w * x)
            } else {
                self.dot(self.get(k), k + 1, state)
            };
            if !y.is_finite() {
                return Err(Error::Numeric);
            }
        }
        Ok(())
    }
}

fn sigmoid(x: f32) -> f32 {
    let e = libm::expf(-x.abs());
    (if x >= 0.0 { 1.0 } else { e }) / (1.0 + e)
}
