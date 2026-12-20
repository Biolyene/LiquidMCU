// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

use crate::{sigmoid, Error, Kind, Model, Shape};

// Dense default-mode ncps CfCCell. Optional single LeCun-tanh backbone.
// Rows are encoded [bias, weights...], with four contiguous heads per neuron.
impl<'a> Model<'a> {
    pub(super) fn parse_cfc(
        bytes: &'a [u8],
        i: usize,
        h: usize,
        o: usize,
        b: usize,
    ) -> Result<Self, Error> {
        if b > 4096 {
            return Err(Error::Format);
        }
        let width = if b == 0 { i + h } else { b };
        let count = b * (i + h + 1) + 4 * h * (width + 1) + o * (h + 1);
        if bytes.len() != 12 + count * 4 {
            return Err(Error::Format);
        }
        Ok(Self {
            shape: Shape {
                inputs: i,
                hidden: h,
                outputs: o,
                kind: Kind::CfC,
                backbone: b,
                substeps: 1,
            },
            params: &bytes[12..],
        })
    }

    pub(super) fn affine(&self, offset: usize, x: &[f32], h: &[f32]) -> Result<f32, Error> {
        let v = self.dot(self.get(offset), offset + 1, x);
        let v = self.dot(v, offset + 1 + x.len(), h);
        if !v.is_finite() {
            return Err(Error::Numeric);
        }
        Ok(v)
    }

    pub(super) fn cfc_step<'b>(
        &self,
        work: &'b mut [f32],
        input: &[f32],
        dt: f32,
        head: Option<&[f32]>,
        cache: &mut [f32],
    ) -> Result<&'b [f32], Error> {
        let sh = self.shape;
        let (state, rest) = work.split_at_mut(sh.hidden);
        let (next, rest) = rest.split_at_mut(sh.hidden);
        let (features, rest) = rest.split_at_mut(sh.backbone);
        let out = &mut rest[..sh.outputs];
        let mut p = 0;
        for value in features.iter_mut() {
            *value = 1.7159 * libm::tanhf(0.666 * self.affine(p, input, state)?);
            p += sh.inputs + sh.hidden + 1;
        }
        // Use two slices in place of allocating concat([x, state]).
        let (x, h): (&[f32], &[f32]) = if features.is_empty() {
            (input, state)
        } else {
            (features, &[])
        };
        let stride = 1 + x.len() + h.len();
        for (j, y) in next.iter_mut().enumerate() {
            let a = libm::tanhf(self.affine(p, x, h)?);
            let b = libm::tanhf(self.affine(p + stride, x, h)?);
            let z = self.affine(p + 2 * stride, x, h)? * dt + self.affine(p + 3 * stride, x, h)?;
            if !z.is_finite() {
                return Err(Error::Numeric);
            }
            let gate = sigmoid(z);
            if !cache.is_empty() {
                cache[3 * j..3 * j + 3].copy_from_slice(&[a, b, gate]);
            }
            *y = (1.0 - gate) * a + gate * b;
            p += 4 * stride;
        }
        self.readout(head, p, next, out)?;
        if !cache.is_empty() {
            let (f, y) = cache[3 * sh.hidden..].split_at_mut(sh.backbone);
            f.copy_from_slice(features);
            y.copy_from_slice(out);
        }
        state.copy_from_slice(next);
        Ok(out)
    }
}
