// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

use super::*;
use liquid_core::{cfc_apply, Objective};

/// # Safety
/// data is readable, floats points at one disjoint writable size_t.
#[no_mangle]
pub unsafe extern "C" fn lnn_cfc_train_size(
    data: *const u8,
    len: usize,
    t: usize,
    floats: *mut usize,
) -> i32 {
    status((|| {
        if overlaps(region(data, len)?, region(floats, 1)?) {
            return Err(Error::Buffer);
        }
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        floats.write(m.cfc_train_len(t)?);
        Ok(())
    })())
}
/// # Safety
/// Valid buffers of the specified lengths. work and result are disjoint outputs.
#[no_mangle]
pub unsafe extern "C" fn lnn_cfc_backward(
    data: *const u8,
    len: usize,
    x: *const f32,
    nx: usize,
    dt: *const f32,
    t: usize,
    sig: *const f32,
    ns: usize,
    mode: i32,
    work: *mut f32,
    n: usize,
    result: *mut f32,
) -> i32 {
    status((|| {
        let out = region(work, n)?;
        let loss = region(result, 1)?;
        let inputs = [
            region(data, len)?,
            region(x, nx)?,
            region(dt, t)?,
            region(sig, ns)?,
        ];
        if overlaps(out, loss)
            || inputs
                .iter()
                .any(|&b| overlaps(out, b) || overlaps(loss, b))
        {
            return Err(Error::Buffer);
        }
        let objective = match mode {
            0 => Objective::Squared,
            1 => Objective::Upstream,
            _ => return Err(Error::Format),
        };
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        let used = m.cfc_train_len(t)?;
        if n < used {
            return Err(Error::Size);
        }
        ptr::write_bytes(work, 0, used);
        let v = m.cfc_backward(
            slice::from_raw_parts(x, nx),
            slice::from_raw_parts(dt, t),
            slice::from_raw_parts(sig, ns),
            objective,
            slice::from_raw_parts_mut(work, used),
        )?;
        result.write(v);
        Ok(())
    })())
}
/// # Safety
/// data is writable and initialized, grad is readable and disjoint.
#[no_mangle]
pub unsafe extern "C" fn lnn_cfc_apply(
    data: *mut u8,
    len: usize,
    grad: *const f32,
    n: usize,
    lr: f32,
) -> i32 {
    status((|| {
        if overlaps(region(data, len)?, region(grad, n)?) {
            return Err(Error::Buffer);
        }
        cfc_apply(
            slice::from_raw_parts_mut(data, len),
            slice::from_raw_parts(grad, n),
            lr,
        )
    })())
}
