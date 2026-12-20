use liquidmcu::actor_critic::{ac_train, explore, AcConfig};
use liquidmcu::{cfc_train_window, Error, Model, Objective, Optimizer, TrainConfig, Trainable};

fn config(natural: bool) -> AcConfig {
    AcConfig {
        natural,
        ridge: 1e-5,
        train: TrainConfig {
            trainable: if natural {
                Trainable::Readout
            } else {
                Trainable::Full
            },
            cache: true,
            ..Default::default()
        },
    }
}

fn scalar() -> Vec<u8> {
    let mut b = b"CFC1\x01\0\x01\0\x01\0\0\0".to_vec();
    for j in 0..14 {
        b.extend_from_slice(&(if j == 1 || j == 4 { 1f32 } else { 0. }).to_le_bytes());
    }
    b
}

#[test]
fn readout_finds_optimal_action_from_rewards() {
    let mut data = scalar();
    let original = data.clone();
    let mut rows = vec![];
    for s in [-1f32, 1.] {
        for a in [-1., 0., 1.] {
            rows.extend([s, a, -(a - 0.5 * s).powi(2), 0., s]);
        }
    }
    let cfg = config(true);
    let sizes = Model::from_bytes(&data).unwrap().ac_size(6, cfg).unwrap();
    assert_eq!((sizes.critic, sizes.row, sizes.persistent), (3, 5, 1));
    let mut scratch = vec![f32::NAN; sizes.scratch];
    let mut q = [0.; 3];
    let mut state = [0.];
    let td = ac_train(
        &mut data,
        &rows,
        &[0.1; 6],
        cfg,
        1.,
        &mut q,
        &mut state,
        &mut scratch,
    )
    .unwrap();
    assert!((td - 1.7291666).abs() < 1e-5);
    for (g, w) in q.iter().zip([-0.25, 1., -1.]) {
        assert!((g - w).abs() < 2e-5);
    }
    assert_eq!(&original[..60], &data[..60]);
    assert_eq!(state, [0.]);
    let m = Model::from_bytes(&data).unwrap();
    for s in [-1., 1.] {
        let mut work = [0.; 3];
        assert!((m.step(&mut work, &[s], 0.1).unwrap()[0] - 0.5 * s).abs() < 1e-4);
    }
}

#[test]
fn recurrent_two_action_update_matches_explicit_policy_gradient() {
    let mut ram = include_bytes!("../examples/cfc.lnn").to_vec();
    let mut expected = ram.clone();
    let mut cfg = config(false);
    cfg.train.optimizer = Optimizer::Adam;
    cfg.train.clip = 0.1;
    let m = Model::from_bytes(&expected).unwrap();
    let sizes = m.ac_size(64, cfg).unwrap();
    let mut state = vec![0.; sizes.persistent];
    let mut q = vec![0.; sizes.critic];
    let mut rows = vec![];
    let mut inputs = vec![];
    let mut signals = vec![];
    let mut seed = 17;
    let mut w = [0.; 30];
    // Q = -(u-x)^2 - (v+y)^2 + 0.5uv. The reward cancels a known bootstrap.
    q[0] = 0.2;
    for k in 0..64 {
        let mut row = [0.; 5];
        explore(&mut seed, &[0.; 5], 1., &mut row).unwrap();
        let [x, y, z, u, v] = row;
        let out = m.step(&mut w, &row[..3], 0.01).unwrap();
        let gamma = if k == 63 { 0. } else { 0.9 };
        let reward = -(u - x).powi(2) - (v + y).powi(2) + 0.5 * u * v - gamma * 0.2 * z * z;
        rows.extend([x, y, z, u, v, reward, gamma, z, x, y]);
        inputs.extend([x, y, z]);
        signals.extend([
            (2. * (out[0] - x) - 0.5 * out[1]) / 64.,
            (2. * (out[1] + y) - 0.5 * out[0]) / 64.,
        ]);
    }
    let mut work = vec![0.; sizes.scratch];
    ac_train(
        &mut ram,
        &rows,
        &[0.01; 64],
        cfg,
        0.005,
        &mut q,
        &mut state,
        &mut work,
    )
    .unwrap();
    assert!((q[13] - 0.5).abs() < 1e-4);
    let mut reference = vec![0.; sizes.persistent];
    cfc_train_window(
        &mut expected,
        &inputs,
        &[0.01; 64],
        &signals,
        Objective::Upstream,
        cfg.train,
        0.005,
        &mut reference,
        &mut work,
    )
    .unwrap();
    assert_ne!(ram[..120], include_bytes!("../examples/cfc.lnn")[..120]);
    for (x, y) in state.iter().zip(&reference) {
        assert!((x - y).abs() < 2e-6);
    }
    for (x, y) in ram[12..]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected[12..].as_chunks::<4>().0)
    {
        assert!((f32::from_le_bytes(*x) - f32::from_le_bytes(*y)).abs() < 1e-5);
    }
}

#[test]
fn errors_preserve_actor_critic_and_optimizer() {
    let mut data = scalar();
    let cfg = config(false);
    let m = Model::from_bytes(&data).unwrap();
    assert_eq!(m.ac_size(usize::MAX, cfg), Err(Error::Size));
    assert_eq!(
        m.ac_size(
            1,
            AcConfig {
                natural: true,
                ..cfg
            }
        ),
        Err(Error::Format)
    );
    let size = m.ac_size(2, cfg).unwrap();
    let mut scratch = vec![0.; size.scratch];
    let mut critic = [0.2; 3];
    let mut state = [0.4];
    for (d, n, e) in [
        (0., size.scratch, Error::State),
        (1.01, size.scratch, Error::Numeric),
        (0.5, size.scratch - 1, Error::Size),
    ] {
        let rows = [1., 1., 1., d, 0., 0., 0., 1., 0., 1.];
        assert_eq!(
            ac_train(
                &mut data,
                &rows,
                &[0.1; 2],
                cfg,
                0.01,
                &mut critic,
                &mut state,
                &mut scratch[..n]
            ),
            Err(e)
        );
        assert_eq!(data, scalar());
        assert_eq!(critic, [0.2; 3]);
        assert_eq!(state, [0.4]);
    }
}
