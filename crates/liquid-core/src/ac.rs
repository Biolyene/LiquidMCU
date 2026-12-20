// Copyright (c) 2026 TEE YOKKY
// SPDX-License-Identifier: MIT

//! Local cart-pole policy learning. No environment model, reference action or load input.
//! Four-state CfC actor, scalar continuous action, quadratic fitted TD critic.
use crate::{sigmoid, Error};
const DT: f32 = 0.05;
pub const FRAGMENT: usize = 4;
pub const BATCH: usize = 96;
const GAMMA: f32 = 0.98;
type V = [f32; 4];
type W = [f32; 132]; // 4 cells x 4 heads x [observation, previous hidden], then readout
type Q = [f32; 15];
fn dot<const N: usize>(a: &[f32; N], b: &[f32; N]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn uniform(seed: &mut u32) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    ((*seed >> 8) as f32) * (2. / 16777216.) - 1.
}
fn features(x: V, u: f32) -> Q {
    let mut phi = [0.; 15];
    let mut k = 0;
    for i in 0..4 {
        for j in i..4 {
            phi[k] = x[i] * x[j];
            k += 1;
        }
        phi[10 + i] = x[i] * u;
    }
    phi[14] = u * u;
    phi
}
// Ridge-regularized Gram systems. Partial pivoting; no allocator.
fn solve<const N: usize>(
    mut a: [[f32; N]; N],
    mut b: [f32; N],
    ridge: f32,
) -> Result<[f32; N], Error> {
    for i in 0..N {
        a[i][i] += ridge;
    }
    for i in 0..N {
        let mut p = i;
        for j in i + 1..N {
            if a[j][i].abs() > a[p][i].abs() {
                p = j;
            }
        }
        a.swap(i, p);
        b.swap(i, p);
        if a[i][i].abs() < 1e-10 {
            return Err(Error::Numeric);
        }
        for j in i + 1..N {
            let m = a[j][i] / a[i][i];
            for k in i..N {
                a[j][k] -= m * a[i][k];
            }
            b[j] -= m * b[i];
        }
    }
    for i in (0..N).rev() {
        for j in i + 1..N {
            b[i] -= a[i][j] * b[j];
        }
        b[i] /= a[i][i];
        if !b[i].is_finite() {
            return Err(Error::Numeric);
        }
    }
    Ok(b)
}

#[derive(Clone, Copy, Default)]
struct Frame {
    input: [f32; 8],
    a: V,
    b: V,
    g: V,
    h: V,
    mean: f32,
    action: f32,
    reward: f32,
    next: V,
}
fn policy(w: &W, x: V, prev: V) -> Frame {
    let mut f = Frame::default();
    f.input[..4].copy_from_slice(&x);
    f.input[4..].copy_from_slice(&prev);
    for i in 0..4 {
        let z = |j: usize| {
            (0..8)
                .map(|k| f.input[k] * w[32 * i + 8 * j + k])
                .sum::<f32>()
        };
        let a = libm::tanhf(z(0));
        let b = libm::tanhf(z(1));
        let g = sigmoid(DT * z(2) + z(3));
        f.a[i] = a;
        f.b[i] = b;
        f.g[i] = g;
        f.h[i] = a + (b - a) * g;
        f.mean += w[128 + i] * f.h[i];
    }
    f
}

pub struct Agent {
    pub actor: W,
    pub critic: Q,
    pub updates: u32,
    seed: u32,
    count: usize,
    history: [Frame; BATCH],
    prev: V,
    last_action: f32,
    training: bool,
    step: usize,
}
impl Agent {
    pub fn new(seed: u32) -> Self {
        let mut agent = Self {
            actor: [0.; 132],
            critic: [0.; 15],
            updates: 0,
            seed: 1,
            count: 0,
            history: [Frame::default(); BATCH],
            prev: [0.; 4],
            last_action: 0.,
            training: false,
            step: 0,
        };
        agent.reset(seed);
        agent
    }
    pub fn reset(&mut self, seed: u32) {
        self.seed = seed.max(1);
        for w in &mut self.actor[..128] {
            *w = 0.006 * uniform(&mut self.seed);
        }
        // Near-identity input features. No initial force, gain or trained checkpoint.
        for i in 0..4 {
            self.actor[32 * i + i] += 0.26;
            self.actor[32 * i + 8 + i] += 0.24;
        }
        self.actor[128..].fill(0.);
        self.critic.fill(0.);
        self.updates = 0;
        self.count = 0;
        self.begin(false);
    }
    pub fn begin(&mut self, training: bool) {
        self.training = training;
        self.prev = [0.; 4];
        self.last_action = 0.;
        self.step = 0;
        // Discard incomplete windows after interruption; never splice fragments.
        self.count -= self.count % FRAGMENT;
    }
    fn update(&mut self) -> Result<(), Error> {
        // Fit Q to r + gamma Q_old(s', mu_old(s')). Fragment ends are time cuts,
        // not absorbing failures, so bootstrap on their real final observations.
        let mut a = [[0.; 15]; 15];
        let mut b = [0.; 15];
        for f in &self.history {
            let phi = features([f.input[0], f.input[1], f.input[2], f.input[3]], f.action);
            let u = policy(&self.actor, f.next, f.h).mean.clamp(-1.875, 1.875);
            let y = f.reward + GAMMA * dot(&self.critic, &features(f.next, u));
            for i in 0..15 {
                b[i] += phi[i] * y;
                for j in 0..15 {
                    a[i][j] += phi[i] * phi[j];
                }
            }
        }
        let q = solve(a, b, 0.00001)?;
        let mut grad = [0.; 132];
        let mut gram = [[0.; 4]; 4];
        let mut dh = [0.; 4];
        for (t, f) in self.history.iter().enumerate().rev() {
            if (t + 1) % FRAGMENT == 0 {
                dh.fill(0.);
            }
            // Deterministic policy gradient at the noiseless action. Hold Q fixed.
            let mut du = 2. * q[14] * f.mean;
            for i in 0..4 {
                du += q[10 + i] * f.input[i];
            }
            if f.mean.abs() >= 1.875 {
                du = 0.;
            }
            let mut prev = [0.; 4];
            for i in 0..4 {
                for j in 0..4 {
                    gram[i][j] += f.h[i] * f.h[j];
                }
                grad[128 + i] += du * f.h[i];
                let d = dh[i] + du * self.actor[128 + i];
                let (a, b, g) = (f.a[i], f.b[i], f.g[i]);
                let dz = d * (b - a) * g * (1. - g);
                let ds = [
                    d * (1. - g) * (1. - a * a),
                    d * g * (1. - b * b),
                    dz * DT,
                    dz,
                ];
                for (j, v) in ds.iter().enumerate() {
                    let p = i * 32 + j * 8;
                    for k in 0..8 {
                        grad[p + k] += v * f.input[k];
                    }
                    for k in 0..4 {
                        prev[k] += self.actor[p + 4 + k] * v;
                    }
                }
            }
            dh = prev;
        }
        // Precondition the output gradient by its feature covariance and Q curvature.
        let d = solve(gram, [grad[128], grad[129], grad[130], grad[131]], 0.0001)?;
        let mut w = self.actor;
        for i in 0..128 {
            w[i] += 0.01 * grad[i] / BATCH as f32;
        }
        for i in 0..4 {
            w[128 + i] += 0.65 * d[i] / (-2. * q[14]).max(0.3);
        }
        if w.iter().any(|v| !v.is_finite() || v.abs() > 50.) {
            return Err(Error::Numeric);
        }
        self.actor = w;
        self.critic = q;
        self.updates += 1;
        self.count = 0;
        Ok(())
    }
    /// A new observation closes the previous transition before the next action.
    /// Return force (N), reward of preceding action, and episode-end flag.
    pub fn observe(&mut self, seq: usize, obs: V) -> Result<(f32, f32, bool), Error> {
        if seq > 200 || seq != self.step || self.count >= BATCH {
            return Err(Error::State);
        }
        if obs.iter().any(|x| !x.is_finite() || x.abs() > 20.) {
            return Err(Error::Numeric);
        }
        let x = [obs[0] * 2., obs[1], obs[2] / 0.15, obs[3]];
        let mut reward = 0.;
        if seq > 0 {
            reward = -(0.3 * x[0] * x[0]
                + 0.05 * x[1] * x[1]
                + x[2] * x[2]
                + 0.03 * x[3] * x[3]
                + 0.18 * self.last_action * self.last_action);
            if self.training {
                self.history[self.count].reward = reward;
                self.history[self.count].next = x;
                self.count += 1;
                if self.count == BATCH {
                    self.update()?;
                }
            }
        }
        let end = if self.training {
            seq >= FRAGMENT
        } else {
            seq >= 200 || obs[2].abs() >= 0.35 || obs[0].abs() >= 0.85
        };
        if end {
            self.step = usize::MAX;
            return Ok((0., reward, true));
        }
        let mut f = policy(&self.actor, x, self.prev);
        let noise = if self.training {
            0.32 * uniform(&mut self.seed)
        } else {
            0.
        };
        f.action = (f.mean + noise).clamp(-1.875, 1.875);
        if self.training {
            self.history[self.count] = f;
        }
        self.prev = f.h;
        self.step += 1;
        self.last_action = f.action;
        Ok((8. * f.action, reward, false))
    }
}
