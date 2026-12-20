// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

#![no_std]
//! Static library boundary. See bindings/c/lnn.h for the complete pointer contract.
use core::{mem::size_of, ptr, slice};
use liquid_core::{Error, Model, Online};

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[repr(C)]
pub struct Info {
    inputs: usize,
    hidden: usize,
    outputs: usize,
    substeps: usize,
    workspace: usize,
}

type Range = (usize, usize);
fn region<T>(p: *const T, len: usize) -> Result<Range, Error> {
    if p.is_null() || !p.is_aligned() || len > isize::MAX as usize / size_of::<T>() {
        return Err(Error::Buffer);
    }
    let start = p as usize;
    Ok((
        start,
        start
            .checked_add(len * size_of::<T>())
            .ok_or(Error::Buffer)?,
    ))
}
fn overlaps(a: Range, b: Range) -> bool {
    a.0 < b.1 && b.0 < a.1
}
fn status(res: Result<(), Error>) -> i32 {
    res.map_or_else(|e| e as i32, |_| 0)
}

/// # Safety
/// data must be readable for len bytes and info writable for one Info.
#[no_mangle]
pub unsafe extern "C" fn lnn_info(data: *const u8, len: usize, info: *mut Info) -> i32 {
    status((|| {
        if overlaps(region(data, len)?, region(info, 1)?) {
            return Err(Error::Buffer);
        }
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        m.validate()?;
        let s = m.shape();
        info.write(Info {
            inputs: s.inputs,
            hidden: s.hidden,
            outputs: s.outputs,
            substeps: s.substeps,
            workspace: s.workspace_len(),
        });
        Ok(())
    })())
}

/// # Safety
/// work must be writable for n floats.
#[no_mangle]
pub unsafe extern "C" fn lnn_reset(work: *mut f32, n: usize) -> i32 {
    status(region(work, n).map(|_| ptr::write_bytes(work, 0, n)))
}

/// # Safety
/// All buffers must be valid for their declared lengths for the call.
/// Initialize work first. work and output must be exclusively writable.
#[no_mangle]
pub unsafe extern "C" fn lnn_step(
    data: *const u8,
    len: usize,
    work: *mut f32,
    n: usize,
    input: *const f32,
    ni: usize,
    dt: f32,
    output: *mut f32,
    no: usize,
) -> i32 {
    infer(false, data, len, work, n, input, ni, dt, output, no)
}

/// # Safety
/// All buffers must be valid for their declared lengths for the call.
/// Initialize work first. work and output must be exclusively writable.
#[no_mangle]
pub unsafe extern "C" fn lnn_online_step(
    data: *const u8,
    len: usize,
    work: *mut f32,
    n: usize,
    input: *const f32,
    ni: usize,
    dt: f32,
    output: *mut f32,
    no: usize,
) -> i32 {
    infer(true, data, len, work, n, input, ni, dt, output, no)
}

#[allow(clippy::too_many_arguments)]
unsafe fn infer(
    online: bool,
    data: *const u8,
    len: usize,
    work: *mut f32,
    n: usize,
    input: *const f32,
    ni: usize,
    dt: f32,
    output: *mut f32,
    no: usize,
) -> i32 {
    status((|| {
        let blob = region(data, len)?;
        let w = region(work, n)?;
        let x = region(input, ni)?;
        let y = region(output, no)?;
        if overlaps(w, blob)
            || overlaps(w, x)
            || overlaps(w, y)
            || overlaps(y, blob)
            || overlaps(y, x)
        {
            return Err(Error::Buffer);
        }
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        if no != m.shape().outputs {
            return Err(Error::Size);
        }
        if online {
            let mut stream = Online::resume(m, slice::from_raw_parts_mut(work, n))?;
            let values = stream.predict(slice::from_raw_parts(input, ni), dt)?;
            ptr::copy_nonoverlapping(values.as_ptr(), output, no);
            return Ok(());
        }
        let values = m.step(
            slice::from_raw_parts_mut(work, n),
            slice::from_raw_parts(input, ni),
            dt,
        )?;
        ptr::copy_nonoverlapping(values.as_ptr(), output, no);
        Ok(())
    })())
}
/// # Safety
/// data and work must be valid disjoint buffers of the declared lengths.
#[no_mangle]
pub unsafe extern "C" fn lnn_online_init(
    data: *const u8,
    len: usize,
    work: *mut f32,
    n: usize,
) -> i32 {
    status((|| {
        if overlaps(region(data, len)?, region(work, n)?) {
            return Err(Error::Buffer);
        }
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        m.validate()?;
        let used = m.shape().online_len();
        if n < used {
            return Err(Error::Size);
        }
        ptr::write_bytes(work, 0, n);
        Online::resume(m, slice::from_raw_parts_mut(work, used))?.restart();
        Ok(())
    })())
}

/// # Safety
/// Initialize work with lnn_online_init for this blob. Loss is one writable float.
/// Every buffer must remain valid for its declared length.
#[no_mangle]
pub unsafe extern "C" fn lnn_learn(
    data: *const u8,
    len: usize,
    work: *mut f32,
    n: usize,
    target: *const f32,
    nt: usize,
    lr: f32,
    loss: *mut f32,
) -> i32 {
    status((|| {
        let blob = region(data, len)?;
        let w = region(work, n)?;
        let t = region(target, nt)?;
        let l = region(loss, 1)?;
        if overlaps(w, blob)
            || overlaps(w, t)
            || overlaps(w, l)
            || overlaps(l, blob)
            || overlaps(l, t)
        {
            return Err(Error::Buffer);
        }
        let m = Model::from_bytes(slice::from_raw_parts(data, len))?;
        let mut stream = Online::resume(m, slice::from_raw_parts_mut(work, n))?;
        loss.write(stream.learn(slice::from_raw_parts(target, nt), lr)?);
        Ok(())
    })())
}

mod actor_critic;
mod train;
mod window;

#[cfg(feature = "experiments")]
mod experiments {
    use super::*;
    // Experimental, private firmware ABI. The C caller owns non-overlapping, aligned
    // and initialized Trainer, Sample and float arrays (see sim/bptt/main/main.c).
    use liquid_core::bptt::{Sample, Trainer};

    /// # Safety
    /// trainer is writable and data is readable for len bytes.
    #[no_mangle]
    pub unsafe extern "C" fn bp_load(trainer: &mut Trainer, data: *const u8, len: usize) -> i32 {
        status(Model::from_bytes(slice::from_raw_parts(data, len)).and_then(|m| trainer.load(m)))
    }

    #[no_mangle]
    pub extern "C" fn bp_step(
        t: &mut Trainer,
        x: &[f32; 3],
        s: &mut Sample,
        y: &mut [f32; 2],
    ) -> i32 {
        status(t.step(x, 0.01, s).map(|v| *y = v))
    }

    /// # Safety
    /// samples contains n chronological records captured with these frozen weights.
    #[no_mangle]
    pub unsafe extern "C" fn bp_train(
        t: &mut Trainer,
        samples: *const Sample,
        n: usize,
        all: i32,
        loss: &mut f32,
    ) -> i32 {
        status(
            t.train(slice::from_raw_parts(samples, n), 0.01, 0.04, all != 0)
                .map(|v| *loss = v),
        )
    }

    // Private single-owner ABI for the RAM-only cart-pole experiment.
    use liquid_core::ac::Agent;
    const _: () = assert!(size_of::<Agent>() <= 16384 && core::mem::align_of::<Agent>() <= 8);

    /// # Safety
    /// Storage is 8-byte aligned, exclusively owned and at least 16384 bytes.
    #[no_mangle]
    pub unsafe extern "C" fn ac_reset(storage: *mut Agent, seed: u32) -> usize {
        // Agent has only floats, integers, bools and arrays/records of those types.
        storage.write_bytes(0, 1);
        (*storage).reset(seed);
        size_of::<Agent>()
    }
    #[no_mangle]
    pub extern "C" fn ac_begin(a: &mut Agent, train: i32) {
        a.begin(train == 1);
    }
    #[no_mangle]
    pub extern "C" fn ac_observe(a: &mut Agent, n: usize, x: &[i32; 4], out: &mut [i32; 4]) -> i32 {
        status(a.observe(n, x.map(|v| v as f32 / 1e6)).map(|(u, r, done)| {
            *out = [
                (u * 1e6) as i32,
                (r * 1e6) as i32,
                a.updates as i32,
                done as i32,
            ];
        }))
    }
    #[no_mangle]
    pub extern "C" fn ac_param(a: &Agent, n: usize) -> u32 {
        a.actor
            .iter()
            .chain(a.critic.iter())
            .nth(n)
            .map_or(0, |v| v.to_bits())
    }
}
