use liquidmcu::{Error, Model};
const DEMO: &[u8] = include_bytes!("../examples/model.lnn");

fn cell(steps: u16, readout: f32) -> Vec<u8> {
    let mut b = b"LNN1".to_vec();
    for n in [1, 1, 1, steps] {
        b.extend(n.to_le_bytes());
    }
    for n in [1.0f32, 4.0, 0.0, 0.0, 0.0, 0.0, readout] {
        b.extend(n.to_le_bytes());
    }
    b
}

#[test]
fn analytic_and_substeps() {
    for s in [1, 2, 3, 64] {
        let b = cell(s, 1.0);
        let m = Model::from_bytes(&b).unwrap();
        let mut w = [0.; 4];
        let y = m.step(&mut w, &[0.], 1.).unwrap()[0];
        let expected = 4. / 3. * (1. - (1. + 1.5 / s as f64).powi(-(s as i32)));
        assert!((y as f64 - expected).abs() < 3e-6);
    }
}

#[test]
fn malformed() {
    for n in 0..DEMO.len() {
        assert!(Model::from_bytes(&DEMO[..n]).is_err());
    }
    for offset in [4, 6, 8, 10] {
        let mut b = DEMO.to_vec();
        b[offset..offset + 2].fill(255);
        assert!(Model::from_bytes(&b).is_err());
    }
    let mut b = cell(1, 1.);
    b[12..16].fill(0);
    assert!(Model::from_bytes(&b).is_err());
    let b = cell(1, f32::NAN);
    assert_eq!(
        Model::from_bytes(&b).unwrap().validate(),
        Err(Error::Format)
    );
}

#[test]
fn failed_steps_do_not_commit() {
    let b = cell(2, f32::MAX);
    let m = Model::from_bytes(&b).unwrap();
    let mut w = [0.; 4];
    w[0] = 0.5;
    assert_eq!(m.step(&mut w, &[1.], 10.), Err(Error::Numeric));
    assert_eq!(w[0], 0.5);
    for dt in [0., -1., f32::NAN, f32::INFINITY] {
        assert_eq!(m.step(&mut w, &[1.], dt), Err(Error::Numeric));
    }
    assert_eq!(m.step(&mut w, &[f32::NAN], 0.1), Err(Error::Numeric));
    assert_eq!(m.step(&mut w, &[], 0.1), Err(Error::Size));
    assert_eq!(m.step(&mut w[..3], &[1.], 0.1), Err(Error::Size));
    assert_eq!(w[0], 0.5);
}

#[test]
fn sequences_are_independent() {
    let m = Model::from_bytes(DEMO).unwrap();
    let mut a = [0.; 25];
    let mut b = a;
    let first = m.step(&mut a, &[0.5], 0.02).unwrap()[0];
    assert_ne!(first, m.step(&mut a, &[0.5], 0.02).unwrap()[0]);
    assert_eq!(first, m.step(&mut b, &[0.5], 0.02).unwrap()[0]);
    a.fill(0.);
    assert_eq!(first, m.step(&mut a, &[0.5], 0.02).unwrap()[0]);
}

#[test]
fn two_inputs_two_outputs() {
    let mut b = b"LNN1".to_vec();
    for n in [2u16, 1, 2, 1] {
        b.extend(n.to_le_bytes());
    }
    for n in [1.0f32, 4., 0., 2., -1., 0., 1., 2., -1., 3.] {
        b.extend(n.to_le_bytes());
    }
    let m = Model::from_bytes(&b).unwrap();
    let mut work = [0.; 5];
    let y = m.step(&mut work, &[1., 2.], 1.).unwrap();
    assert!((y[0] - 2.6).abs() < 1e-6 && (y[1] - 1.4).abs() < 1e-6);
}
