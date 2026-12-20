// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

use super::*;
use liquid_core::{cfc_train_window, Objective, Optimizer, TrainConfig, Trainable, WindowSize};

#[repr(C)]
pub struct Config {
    trainable: u32,
    optimizer: u32,
    cache: u32,
    clip: f32,
}

impl Config {
    pub(super) fn parse(self) -> Result<TrainConfig, Error> {
        Ok(TrainConfig {
            trainable: match self.trainable {
                0 => Trainable::Full,
                1 => Trainable::Readout,
                2 => Trainable::Cell,
                3 => Trainable::CellAndReadout,
                _ => return Err(Error::Format),
            },
            optimizer: match self.optimizer {
                0 => Optimizer::Sgd,
                1 => Optimizer::Momentum,
                2 => Optimizer::Adam,
                _ => return Err(Error::Format),
            },
            cache: match self.cache {
                0 => false,
                1 => true,
                _ => return Err(Error::Format),
            },
            clip: self.clip,
        })
    }
}

/// # Safety
/// data is readable, out points to one disjoint writable WindowSize.
#[no_mangle]
pub unsafe extern "C" fn lnn_cfc_window_size(
    data: *const u8,
    len: usize,
    t: usize,
    cfg: Config,
    out: *mut WindowSize,
) -> i32 {
    status((|| {
        if overlaps(region(data, len)?, region(out, 1)?) {
            return Err(Error::Buffer);
        }
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        out.write(m.cfc_window_size(t, cfg.parse()?)?);
        Ok(())
    })())
}

/// # Safety
/// All buffers are valid and initialized except result, which is output only.
/// Writable buffers must be disjoint from each other and every input.
#[no_mangle]
pub unsafe extern "C" fn lnn_cfc_train_window(
    data: *mut u8,
    len: usize,
    x: *const f32,
    nx: usize,
    dt: *const f32,
    t: usize,
    signal: *const f32,
    ns: usize,
    mode: i32,
    cfg: Config,
    lr: f32,
    persistent: *mut f32,
    np: usize,
    scratch: *mut f32,
    n: usize,
    result: *mut f32,
) -> i32 {
    status((|| {
        let writes = [
            region(data, len)?,
            region(persistent, np)?,
            region(scratch, n)?,
            region(result, 1)?,
        ];
        let reads = [region(x, nx)?, region(dt, t)?, region(signal, ns)?];
        for (j, &a) in writes.iter().enumerate() {
            if writes[..j].iter().chain(&reads).any(|&b| overlaps(a, b)) {
                return Err(Error::Buffer);
            }
        }
        let objective = match mode {
            0 => Objective::Squared,
            1 => Objective::Upstream,
            _ => return Err(Error::Format),
        };
        let loss = cfc_train_window(
            slice::from_raw_parts_mut(data, len),
            slice::from_raw_parts(x, nx),
            slice::from_raw_parts(dt, t),
            slice::from_raw_parts(signal, ns),
            objective,
            cfg.parse()?,
            lr,
            slice::from_raw_parts_mut(persistent, np),
            slice::from_raw_parts_mut(scratch, n),
        )?;
        result.write(loss);
        Ok(())
    })())
}
