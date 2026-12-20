// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

use crate::{sigmoid, Error, Model};

impl Model<'_> {
    pub(super) fn ltc_step<'b>(
        &self,
        work: &'b mut [f32],
        input: &[f32],
        dt: f32,
        head: Option<&[f32]>,
    ) -> Result<&'b [f32], Error> {
        let sh = self.shape;
        let h = sh.hidden;
        let d = dt / sh.substeps as f32;
        if !d.is_finite() || d <= 0.0 {
            return Err(Error::Numeric);
        }
        let (state, tmp) = work.split_at_mut(h);
        let (mut prev, rest) = tmp.split_at_mut(h);
        let (mut next, out) = rest.split_at_mut(h);
        prev.copy_from_slice(state);
        let stride = 3 + sh.inputs + h;
        for _ in 0..sh.substeps {
            // Synchronous recurrent update, with the input held constant.
            for (j, y) in next.iter_mut().enumerate() {
                let k = j * stride;
                let z = self.dot(self.get(k + 2), k + 3, input);
                let z = self.dot(z, k + 3 + sh.inputs, prev);
                if !z.is_finite() {
                    return Err(Error::Numeric);
                }
                let gate = sigmoid(z);
                let denom = 1.0 + d * (self.get(k) + gate);
                *y = (prev[j] + d * gate * self.get(k + 1)) / denom;
                if !denom.is_finite() || !y.is_finite() {
                    return Err(Error::Numeric);
                }
            }
            core::mem::swap(&mut prev, &mut next);
        }
        self.readout(head, h * stride, prev, &mut out[..sh.outputs])?;
        state.copy_from_slice(prev);
        Ok(&out[..sh.outputs])
    }
}
