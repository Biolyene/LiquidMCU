use liquidmcu::{Error, Model, Online};

const CFC: &[u8] = include_bytes!("../examples/cfc.lnn");
const LTC: &[u8] = include_bytes!("../examples/model.lnn");
const X: [f32; 3] = [0.12, 0.35, 0.76];

#[test]
fn online_matches_frozen_then_exact_sgd_for_both_formats() {
    for blob in [CFC, LTC, include_bytes!("bare.lnn").as_slice()] {
        let model = Model::from_bytes(blob).unwrap();
        let s = model.shape();
        let mut w = vec![0.; s.workspace_len()];
        let mut a = vec![0.; s.online_len()];
        let mut train = Online::new(blob, &mut a).unwrap();
        let initial = train.readout().to_vec();
        let x = vec![0.36; s.inputs];
        let target = vec![0.25; s.outputs];
        assert_eq!(train.learn(&target, 0.1), Err(Error::State));
        for _ in 0..8 {
            assert_eq!(
                train.predict(&x, 0.02).unwrap(),
                model.step(&mut w, &x, 0.02).unwrap()
            );
        }
        let y = train.predict(&x, 0.02).unwrap().to_vec();
        let h = train.state().to_vec();
        let loss = train.learn(&target, 0.1).unwrap();
        let mut reference = 0.0;
        for (j, row) in train.readout().chunks_exact(s.hidden + 1).enumerate() {
            let e = y[j] - target[j];
            reference += 0.5 * e * e;
            for (i, v) in row.iter().enumerate() {
                let expected =
                    initial[j * (s.hidden + 1) + i] - 0.1 * e * if i == 0 { 1.0 } else { h[i - 1] };
                assert!((v - expected).abs() < 1e-6);
            }
        }
        assert_eq!(loss, reference);
        assert_eq!(train.state(), h);
        assert_eq!(train.learn(&target, 0.1), Err(Error::State));
        let learned = train.readout().to_vec();
        assert_ne!(learned, initial);
        train.reset();
        assert_eq!(train.readout(), learned);
        assert!(train.state().iter().all(|v| *v == 0.0));
        train.restart();
        assert_eq!(train.readout(), initial);
    }
}

#[test]
fn failure_is_atomic_and_cannot_reuse_stale_output() {
    let mut arena = [0.; 49];
    assert!(matches!(
        Online::new(CFC, &mut arena[..48]),
        Err(Error::Size)
    ));
    let mut net = Online::new(CFC, &mut arena).unwrap();
    let before = net.readout().to_vec();
    net.predict(&X, 0.01).unwrap();
    assert_eq!(net.learn(&[0.0], 0.1), Err(Error::Size));
    for lr in [-0.1, 0., f32::NAN, f32::INFINITY] {
        assert_eq!(net.learn(&[0., 1.], lr), Err(Error::Numeric));
    }
    for bad in [f32::NAN, f32::MAX, f32::NEG_INFINITY] {
        assert_eq!(net.learn(&[0., bad], 0.1), Err(Error::Numeric));
    }
    assert_eq!(net.learn(&[0., 5.], f32::MAX), Err(Error::Numeric));
    assert_eq!(before, net.readout());
    net.learn(&[0., 1.], 0.1).unwrap();
    net.predict(&X, 0.01).unwrap();
    let h = net.state().to_vec();
    assert_eq!(net.predict(&X, 0.), Err(Error::Numeric));
    assert_eq!(net.state(), h);
    assert_eq!(net.learn(&[0., 1.], 0.1), Err(Error::State));
}

#[test]
fn independent_heads_retain_learning_across_episodes() {
    let mut a = [0.; 49];
    let mut b = [0.; 49];
    let mut train = Online::new(CFC, &mut a).unwrap();
    let mut frozen = Online::new(CFC, &mut b).unwrap();
    let initial = frozen.predict(&X, 0.01).unwrap().to_vec();
    let mut losses = Vec::new();
    for _ in 0..50 {
        train.reset();
        train.predict(&X, 0.01).unwrap();
        losses.push(train.learn(&[0.3, -0.2], 0.08).unwrap());
    }
    assert!(losses[49] < 0.001 * losses[0]);
    frozen.reset();
    assert_eq!(initial, frozen.predict(&X, 0.01).unwrap());
    train.restart();
    assert_eq!(initial, train.predict(&X, 0.01).unwrap());
}
