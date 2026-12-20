// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

use super::*;
use liquid_core::actor_critic::{ac_train, explore, AcConfig, AcSize};

#[repr(C)]
pub struct Config {
    train: window::Config,
    ridge: f32,
    natural: u32,
}
impl Config {
    fn parse(self) -> Result<AcConfig, Error> {
        if self.natural > 1 {
            return Err(Error::Format);
        }
        Ok(AcConfig {
            train: self.train.parse()?,
            ridge: self.ridge,
            natural: self.natural == 1,
        })
    }
}

fn disjoint(writes: &[Range], reads: &[Range]) -> Result<(), Error> {
    for (j, &a) in writes.iter().enumerate() {
        if writes[..j].iter().chain(reads).any(|&b| overlaps(a, b)) {
            return Err(Error::Buffer);
        }
    }
    Ok(())
}

/// # Safety
/// Valid readable model and disjoint writable size.
#[no_mangle]
pub unsafe extern "C" fn lnn_ac_size(
    data: *const u8,
    len: usize,
    t: usize,
    cfg: Config,
    out: *mut AcSize,
) -> i32 {
    status((|| {
        disjoint(&[region(out, 1)?], &[region(data, len)?])?;
        out.write(Model::from_bytes(slice::from_raw_parts(data, len))?.ac_size(t, cfg.parse()?)?);
        Ok(())
    })())
}

/// # Safety
/// Disjoint valid buffers. seed and mean must be initialized.
#[no_mangle]
pub unsafe extern "C" fn lnn_ac_explore(
    seed: *mut u32,
    mean: *const f32,
    n: usize,
    radius: f32,
    out: *mut f32,
) -> i32 {
    status((|| {
        disjoint(&[region(seed, 1)?, region(out, n)?], &[region(mean, n)?])?;
        ptr::write_bytes(out, 0, n);
        explore(
            &mut *seed,
            slice::from_raw_parts(mean, n),
            radius,
            slice::from_raw_parts_mut(out, n),
        )
    })())
}

/// # Safety
/// Valid initialized buffers of specified lengths. Disjoint outputs, result is write-only.
#[no_mangle]
pub unsafe extern "C" fn lnn_ac_train(
    data: *mut u8,
    len: usize,
    rows: *const f32,
    nr: usize,
    dt: *const f32,
    t: usize,
    cfg: Config,
    lr: f32,
    critic: *mut f32,
    nc: usize,
    state: *mut f32,
    np: usize,
    work: *mut f32,
    n: usize,
    result: *mut f32,
) -> i32 {
    status((|| {
        disjoint(
            &[
                region(data, len)?,
                region(critic, nc)?,
                region(state, np)?,
                region(work, n)?,
                region(result, 1)?,
            ],
            &[region(rows, nr)?, region(dt, t)?],
        )?;
        let loss = ac_train(
            slice::from_raw_parts_mut(data, len),
            slice::from_raw_parts(rows, nr),
            slice::from_raw_parts(dt, t),
            cfg.parse()?,
            lr,
            slice::from_raw_parts_mut(critic, nc),
            slice::from_raw_parts_mut(state, np),
            slice::from_raw_parts_mut(work, n),
        )?;
        result.write(loss);
        Ok(())
    })())
}
