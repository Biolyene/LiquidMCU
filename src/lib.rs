// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Stateful API for a single independent sensor stream.
#![no_std]
#![forbid(unsafe_code)]

pub use liquid_core::actor_critic;
pub use liquid_core::{
    cfc_apply, cfc_train_window, Error, Kind, Model, Objective, Online, Optimizer, Shape,
    TrainConfig, Trainable, WindowSize,
};

pub struct Stream<'a, const IS_CFC: bool> {
    model: Model<'a>,
    arena: &'a mut [f32],
}
pub type CfC<'a> = Stream<'a, true>;
pub type Ltc<'a> = Stream<'a, false>;

impl<'a, const IS_CFC: bool> Stream<'a, IS_CFC> {
    /// Borrow an immutable model and initialize one zero-state stream.
    pub fn new(weights: &'a [u8], workspace: &'a mut [f32]) -> Result<Self, Error> {
        let model = Model::from_bytes(weights)?;
        if (model.shape().kind == Kind::CfC) != IS_CFC {
            return Err(Error::Format);
        }
        let size = model.shape().workspace_len();
        let arena = workspace.get_mut(..size).ok_or(Error::Size)?;
        model.validate()?;
        arena.fill(0.0);
        Ok(Self { model, arena })
    }
    pub fn shape(&self) -> Shape {
        self.model.shape()
    }
    pub fn reset(&mut self) {
        self.arena.fill(0.0);
    }
    pub fn state(&self) -> &[f32] {
        &self.arena[..self.shape().hidden]
    }
    pub fn restore(&mut self, state: &[f32]) -> Result<(), Error> {
        if state.len() != self.shape().hidden {
            return Err(Error::Size);
        }
        if !state.iter().all(|v| v.is_finite()) {
            return Err(Error::Numeric);
        }
        self.arena[..state.len()].copy_from_slice(state);
        Ok(())
    }
    pub fn step(&mut self, x: &[f32], dt: f32, y: &mut [f32]) -> Result<(), Error> {
        if y.len() != self.shape().outputs {
            return Err(Error::Size);
        }
        y.copy_from_slice(self.model.step(self.arena, x, dt)?);
        Ok(())
    }
    /// Row-major sequence. Bad dimensions/times are rejected before starting.
    /// A numeric fault during inference keeps the successfully committed prefix.
    pub fn sequence(&mut self, x: &[f32], dt: &[f32], y: &mut [f32]) -> Result<(), Error> {
        let s = self.shape();
        if dt.len().checked_mul(s.inputs) != Some(x.len())
            || dt.len().checked_mul(s.outputs) != Some(y.len())
        {
            return Err(Error::Size);
        }
        if dt.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(Error::Numeric);
        }
        for ((a, d), b) in x
            .chunks_exact(s.inputs)
            .zip(dt)
            .zip(y.chunks_exact_mut(s.outputs))
        {
            self.step(a, *d, b)?;
        }
        Ok(())
    }
}
