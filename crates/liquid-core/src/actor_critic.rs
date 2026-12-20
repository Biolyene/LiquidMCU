// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Deterministic continuous-action Actor-Critic on caller-owned buffers.
//! One fitted TD step, then one policy improvement with the new critic.
use crate::{cfc_train_window, window, Error, Model, Objective, TrainConfig, Trainable};

#[derive(Clone, Copy, Debug)]
pub struct AcConfig {
    pub train: TrainConfig,
    /// Positive ridge for the Q fit.
    pub ridge: f32,
    /// Independent replay rows, frozen CfC encoder, covariance-preconditioned readout.
    /// Otherwise rows are one continuous TBPTT window.
    pub natural: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct AcSize {
    pub row: usize,
    pub critic: usize,
    pub persistent: usize,
    pub scratch: usize,
}

impl Model<'_> {
    pub fn ac_size(&self, t: usize, cfg: AcConfig) -> Result<AcSize, Error> {
        let s = self.shape();
        let win = self.cfc_window_size(t, cfg.train)?;
        if cfg.natural && cfg.train.trainable != Trainable::Readout {
            return Err(Error::Format);
        }
        if !(cfg.ridge > 0. && cfg.ridge.is_finite()) {
            return Err(Error::Numeric);
        }
        let (i, h, o) = (s.inputs, s.hidden, s.outputs);
        let d = i + o;
        let p = d * (d + 1) / 2;
        let row = d + 2 + i;
        let limit = isize::MAX as usize / 4;
        if t > limit / row {
            return Err(Error::Size);
        }
        let head = if cfg.natural {
            (h + 1) * (h + 1) + o * (h + 1)
        } else {
            win.scratch
        };
        let scratch = p
            .checked_mul(p)
            .and_then(|n| n.checked_add(2 * p + 2 * s.workspace_len() + head))
            .and_then(|n| n.checked_add(t * d))
            .filter(|&n| n <= limit)
            .ok_or(Error::Size)?;
        Ok(AcSize {
            row,
            critic: p,
            persistent: win.persistent,
            scratch,
        })
    }
}

// Upper triangle of [state, action] outer product, in row-major order.
fn features(x: &[f32], u: &[f32], phi: &mut [f32]) {
    let mut k = 0;
    for (j, &v) in x.iter().enumerate() {
        for &z in x[j..].iter().chain(u) {
            phi[k] = v * z;
            k += 1;
        }
    }
    for (j, &v) in u.iter().enumerate() {
        for &z in &u[j..] {
            phi[k] = v * z;
            k += 1;
        }
    }
}

fn outer(a: &mut [f32], v: &[f32]) {
    for (row, &x) in a.chunks_exact_mut(v.len()).zip(v) {
        for (cell, &y) in row.iter_mut().zip(v) {
            *cell += x * y;
        }
    }
}

// Symmetric positive definite Gram matrix, multiple contiguous right hand sides.
fn solve(a: &mut [f32], rhs: &mut [f32], n: usize, ridge: f32) -> Result<(), Error> {
    for i in 0..n {
        a[i * n + i] += ridge;
        for j in 0..=i {
            let mut v = a[i * n + j];
            for k in 0..j {
                v -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = if i == j {
                if !v.is_finite() || v <= 0. {
                    return Err(Error::Numeric);
                }
                libm::sqrtf(v)
            } else {
                v / a[j * n + j]
            };
        }
    }
    for b in rhs.chunks_exact_mut(n) {
        for i in 0..n {
            let mut v = b[i];
            for k in 0..i {
                v -= a[i * n + k] * b[k];
            }
            b[i] = v / a[i * n + i];
        }
        for i in (0..n).rev() {
            let mut v = b[i];
            for k in i + 1..n {
                v -= a[k * n + i] * b[k];
            }
            b[i] = v / a[i * n + i];
            if !b[i].is_finite() {
                return Err(Error::Numeric);
            }
        }
    }
    Ok(())
}

// Negative dQ/du at the current policy, including cross-action terms.
// The natural readout path uses diagonal action curvature, as in the scalar prototype.
fn derivative(q: &[f32], x: &[f32], u: &[f32], g: &mut [f32], natural: bool) {
    let d = x.len() + u.len();
    for j in 0..u.len() {
        let mut v = 0.;
        let mut diag = 0.;
        let c = x.len() + j;
        for (l, &z) in x.iter().chain(u).enumerate() {
            let (r, k) = (c.min(l), c.max(l));
            let coeff = q[r * (2 * d - r + 1) / 2 + k - r];
            if c == l {
                diag = 2. * coeff;
                v += diag * z;
            } else {
                v += coeff * z;
            }
        }
        g[j] = if natural { -v / (-diag).max(1e-4) } else { -v };
    }
}

/// Sample normalized exploratory actions from a policy mean. The caller applies
/// physical limits and records the action actually applied in the transition.
pub fn explore(seed: &mut u32, mean: &[f32], radius: f32, out: &mut [f32]) -> Result<(), Error> {
    if mean.is_empty() || mean.len() != out.len() {
        return Err(Error::Size);
    }
    if !radius.is_finite() || radius < 0. || mean.iter().any(|x| !(x.abs() + radius).is_finite()) {
        return Err(Error::Numeric);
    }
    let mut s = (*seed).max(1);
    for (a, &m) in out.iter_mut().zip(mean) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        *a = m + radius * ((s >> 8) as f32 * (2. / 16777216.) - 1.);
    }
    *seed = s;
    Ok(())
}

/// Each row is [state, executed action, reward, discount, next state].
/// Zero discount disables bootstrap. Returns pre-fit mean squared TD error.
/// Initialize critic and persistent to zero. On error discard scratch only.
#[allow(clippy::too_many_arguments)]
pub fn ac_train(
    blob: &mut [u8],
    rows: &[f32],
    dt: &[f32],
    cfg: AcConfig,
    lr: f32,
    critic: &mut [f32],
    persistent: &mut [f32],
    scratch: &mut [f32],
) -> Result<f32, Error> {
    let m = Model::from_bytes(blob)?;
    let t = dt.len();
    let size = m.ac_size(t, cfg)?;
    if rows.len() != size.row * t
        || critic.len() != size.critic
        || persistent.len() != size.persistent
        || scratch.len() < size.scratch
    {
        return Err(Error::Size);
    }
    if !lr.is_finite()
        || lr <= 0.
        || rows
            .iter()
            .chain(critic.iter())
            .chain(persistent.iter())
            .any(|x| !x.is_finite())
    {
        return Err(Error::Numeric);
    }
    m.validate()?;
    let s = m.shape();
    let (i, h, o, w, p) = (
        s.inputs,
        s.hidden,
        s.outputs,
        s.workspace_len(),
        size.critic,
    );
    let (gram, rest) = scratch.split_at_mut(p * p);
    let (q, rest) = rest.split_at_mut(p);
    let (phi, rest) = rest.split_at_mut(p);
    let (stream, rest) = rest.split_at_mut(w);
    let (next, rest) = rest.split_at_mut(w);
    let (states, rest) = rest.split_at_mut(t * i);
    let (actions, workspace) = rest.split_at_mut(t * o);
    stream[..h].copy_from_slice(&persistent[..h]);
    gram.fill(0.);
    q.fill(0.);
    let mut err = 0.;
    for (k, row) in rows.chunks_exact(size.row).enumerate() {
        let (x, tail) = row.split_at(i);
        let (u, tail) = tail.split_at(o);
        let (r, gamma, xn) = (tail[0], tail[1], &tail[2..]);
        if !(0.0..=1.0).contains(&gamma) {
            return Err(Error::Numeric);
        }
        if !cfg.natural && gamma == 0. && k + 1 < t {
            return Err(Error::State);
        }
        if cfg.natural {
            stream[..h].fill(0.);
        }
        states[k * i..(k + 1) * i].copy_from_slice(x);
        actions[k * o..(k + 1) * o].copy_from_slice(m.step(stream, x, dt[k])?);
        let mut target = r;
        if gamma != 0. {
            if cfg.natural {
                next[..h].fill(0.);
            } else {
                next[..h].copy_from_slice(&stream[..h]);
            }
            let u_next = m.step(
                next,
                xn,
                dt.get(k + 1)
                    .copied()
                    .filter(|_| !cfg.natural)
                    .unwrap_or(dt[k]),
            )?;
            features(xn, u_next, phi);
            target += gamma
                * critic
                    .iter()
                    .zip(phi.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f32>();
        }
        features(x, u, phi);
        let delta = target
            - critic
                .iter()
                .zip(phi.iter())
                .map(|(a, b)| a * b)
                .sum::<f32>();
        err += delta * delta;
        outer(gram, phi);
        for (b, &v) in q.iter_mut().zip(phi.iter()) {
            *b += target * v;
        }
    }
    if !err.is_finite() {
        return Err(Error::Numeric);
    }
    solve(gram, q, p, cfg.ridge)?;
    let (samples, _) = states.split_at_mut(t * i);
    if cfg.natural {
        let width = h + 1;
        let (cov, rest) = workspace.split_at_mut(width * width);
        let grad = &mut rest[..width * o];
        cov.fill(0.);
        grad.fill(0.);
        // Feature vector [1,h] includes the output bias.
        for (k, x) in samples.chunks_exact(i).enumerate() {
            stream[..h].fill(0.);
            let mu = m.step(stream, x, dt[k])?;
            derivative(q, x, mu, &mut phi[..o], true);
            next[0] = 1.;
            next[1..width].copy_from_slice(&stream[..h]);
            outer(cov, &next[..width]);
            for (row, &g) in grad.chunks_exact_mut(width).zip(phi.iter()) {
                for (v, &z) in row.iter_mut().zip(&next[..width]) {
                    *v += g * z;
                }
            }
        }
        solve(cov, grad, width, cfg.ridge)?;
        let scale = window::clip_scale(grad, cfg.train.clip);
        let start = blob.len() - 4 * grad.len();
        window::update(
            &mut blob[start..],
            grad,
            scale,
            lr,
            &mut persistent[h..],
            cfg.train.optimizer,
        )?;
        persistent[..h].fill(0.);
    } else {
        for (x, u) in samples.chunks_exact(i).zip(actions.chunks_exact_mut(o)) {
            derivative(q, x, u, &mut phi[..o], false);
            for (v, &g) in u.iter_mut().zip(phi.iter()) {
                *v = g / t as f32;
            }
        }
        cfc_train_window(
            blob,
            samples,
            dt,
            actions,
            Objective::Upstream,
            cfg.train,
            lr,
            persistent,
            workspace,
        )?;
    }
    critic.copy_from_slice(q);
    Ok(err / t as f32)
}
