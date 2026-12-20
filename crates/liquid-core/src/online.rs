// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Per-stream supervised learning. Frozen recurrent weights stay in flash.
use crate::{Error, Model, Shape};

impl Shape {
    /// Number of floats for the inference workspace, one pending flag and the readout.
    pub fn online_len(self) -> usize {
        self.workspace_len() + 1 + self.outputs * (self.hidden + 1)
    }
}

/// One trainable stream. Rows in RAM are [bias, w0, ..., wH-1].
/// A successful step permits exactly one SGD update. A new step replaces that sample.
pub struct Online<'a> {
    model: Model<'a>,
    work: &'a mut [f32],
    ready: &'a mut f32,
    head: &'a mut [f32],
}

impl<'a> Online<'a> {
    pub fn new(blob: &'a [u8], arena: &'a mut [f32]) -> Result<Self, Error> {
        let model = Model::from_bytes(blob)?;
        model.validate()?;
        let mut stream = Self::resume(model, arena)?;
        stream.restart();
        Ok(stream)
    }

    /// Reborrow an initialized arena for the same immutable model (e.g. C ABI).
    pub fn resume(model: Model<'a>, arena: &'a mut [f32]) -> Result<Self, Error> {
        let sh = model.shape();
        let used = arena.get_mut(..sh.online_len()).ok_or(Error::Size)?;
        let (work, extra) = used.split_at_mut(sh.workspace_len());
        let (flag, head) = extra.split_at_mut(1);
        Ok(Self {
            model,
            work,
            ready: &mut flag[0],
            head,
        })
    }

    /// Forget the sequence, keeping the learned output weights.
    pub fn reset(&mut self) {
        self.work.fill(0.0);
        *self.ready = 0.0;
    }

    /// Forget both sequence and updates. Both model formats end with the readout.
    pub fn restart(&mut self) {
        self.reset();
        let base = self.model.params.len() / 4 - self.head.len();
        for (j, w) in self.head.iter_mut().enumerate() {
            *w = self.model.get(base + j);
        }
    }

    pub fn state(&self) -> &[f32] {
        &self.work[..self.model.shape.hidden]
    }
    pub fn readout(&self) -> &[f32] {
        self.head
    }

    pub fn step(&mut self, x: &[f32], dt: f32, y: &mut [f32]) -> Result<(), Error> {
        *self.ready = 0.0;
        if y.len() != self.model.shape.outputs {
            return Err(Error::Size);
        }
        y.copy_from_slice(self.predict(x, dt)?);
        Ok(())
    }

    /// The returned slice borrows the last output until the next mutable operation.
    pub fn predict(&mut self, x: &[f32], dt: f32) -> Result<&[f32], Error> {
        *self.ready = 0.0;
        let values = self.model.forward(self.work, x, dt, Some(self.head))?;
        *self.ready = 1.0;
        Ok(values)
    }

    /// Minimize 0.5 * sum((y-target)^2). Returns the pre-update loss.
    /// Reject the whole update before writing if any output or coefficient overflows.
    pub fn learn(&mut self, target: &[f32], lr: f32) -> Result<f32, Error> {
        let sh = self.model.shape;
        if target.len() != sh.outputs {
            return Err(Error::Size);
        }
        if !lr.is_finite() || lr <= 0.0 {
            return Err(Error::Numeric);
        }
        if *self.ready != 1.0 {
            return Err(Error::State);
        }
        let state = &self.work[..sh.hidden];
        let y = &self.work[self.work.len() - sh.outputs..];
        let stride = sh.hidden + 1;
        let mut loss = 0.0;
        // Preflight, then commit. No gradient buffer and no partial row updates.
        for (j, row) in self.head.chunks_exact(stride).enumerate() {
            let e = y[j] - target[j];
            loss += 0.5 * e * e;
            let scale = lr * e;
            if !loss.is_finite()
                || !(row[0] - scale).is_finite()
                || row[1..]
                    .iter()
                    .zip(state)
                    .any(|(w, h)| !(w - scale * h).is_finite())
            {
                return Err(Error::Numeric);
            }
        }
        for (j, row) in self.head.chunks_exact_mut(stride).enumerate() {
            let scale = lr * (y[j] - target[j]);
            row[0] -= scale;
            for (w, h) in row[1..].iter_mut().zip(state) {
                *w -= scale * h;
            }
        }
        *self.ready = 0.0;
        Ok(loss)
    }
}
