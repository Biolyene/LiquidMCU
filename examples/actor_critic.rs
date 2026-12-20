use liquidmcu::actor_critic::{ac_train, AcConfig};
use liquidmcu::{Model, TrainConfig, Trainable};
fn main() {
    // Tiny CFC1 encoder, one normalized action and an initially zero readout.
    let mut actor = [0u8; 68];
    actor[..12].copy_from_slice(b"CFC1\x01\0\x01\0\x01\0\0\0");
    for k in [16, 28] {
        actor[k..k + 4].copy_from_slice(&1f32.to_le_bytes());
    }
    let cfg = AcConfig {
        natural: true,
        ridge: 1e-5,
        train: TrainConfig {
            trainable: Trainable::Readout,
            ..Default::default()
        },
    };
    let mut replay = [0.; 30];
    for (k, row) in replay.chunks_exact_mut(5).enumerate() {
        let s = if k < 3 { -1. } else { 1. };
        let a = (k % 3) as f32 - 1.;
        let reward = -(a - 0.5 * s).powi(2);
        row.copy_from_slice(&[s, a, reward, 0., s]);
    }
    let size = Model::from_bytes(&actor).unwrap().ac_size(6, cfg).unwrap();
    let mut q = [0.; 3];
    let mut state = [0.; 1];
    let mut scratch = [0.; 64];
    assert!(size.scratch <= scratch.len());
    let mse = ac_train(
        &mut actor,
        &replay,
        &[0.1; 6],
        cfg,
        1.,
        &mut q,
        &mut state,
        &mut scratch,
    )
    .unwrap();
    let mut work = [0.; 3];
    let u = Model::from_bytes(&actor)
        .unwrap()
        .step(&mut work, &[1.], 0.1)
        .unwrap()[0];
    println!("TD MSE {mse:.7} action {u:.7}");
    assert!((u - 0.5).abs() < 1e-4);
}
