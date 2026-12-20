use liquid_core::{bptt::*, Error, Model};
const MODEL: &[u8] = include_bytes!("../examples/cfc.lnn");

fn trainer() -> Trainer {
    let mut t = Trainer {
        weights: [0.; PARAMS],
        gradient: [0.; PARAMS],
        state: [0.; H],
    };
    t.load(Model::from_bytes(MODEL).unwrap()).unwrap();
    t
}

// Independent double-precision rollout. Recompute the entire trajectory after
// each perturbation: using recorded h at every step would miss temporal errors.
fn cost(w: &[f64; PARAMS], samples: &[Sample], dt: f64) -> f64 {
    let mut h = [0.; 8];
    let mut sum = 0.;
    for s in samples {
        let mut x = [0.; 11];
        for j in 0..3 {
            x[j] = s.xh[j] as f64;
        }
        x[3..].copy_from_slice(&h);
        let row = |p: usize, v: &[f64]| {
            w[p] + v
                .iter()
                .enumerate()
                .map(|(k, u)| u * w[p + 1 + k])
                .sum::<f64>()
        };
        let f: [f64; 12] = std::array::from_fn(|i| 1.7159 * (0.666 * row(12 * i, &x)).tanh());
        for (i, v) in h.iter_mut().enumerate() {
            let p = 144 + i * 52;
            let g = 1. / (1. + (-dt * row(p + 26, &f) - row(p + 39, &f)).exp());
            *v = (1. - g) * row(p, &f).tanh() + g * row(p + 13, &f).tanh();
        }
        for j in 0..2 {
            sum += 0.5 * (row(560 + j * 9, &h) - s.target[j] as f64).powi(2);
        }
    }
    sum / samples.len() as f64
}

#[test]
fn all_parameters_match_central_differences() {
    let mut t = trainer();
    let mut samples = [Sample::default(); 8];
    let m = Model::from_bytes(MODEL).unwrap();
    let mut work = [0.; 30];
    for (i, s) in samples.iter_mut().enumerate() {
        let x = [0.2 - i as f32 * 0.08, (i as f32).cos(), 0.32];
        let y = t.step(&x, 0.01, s).unwrap();
        assert_eq!(y, m.step(&mut work, &x, 0.01).unwrap());
        s.target = [0.4 - i as f32 * 0.05, -0.3];
    }
    let loss = t.backward(&samples, 0.01).unwrap();
    let mut w = t.weights.map(f64::from);
    let reference = |p: &[f64; PARAMS]| cost(p, &samples, 0.01_f32 as f64);
    assert!((reference(&w) - loss as f64).abs() < 1e-6);
    let eps = 1e-5;
    let mut max_error = 0.0_f64;
    for i in 0..PARAMS {
        let orig = w[i];
        w[i] = orig + eps;
        let plus = reference(&w);
        w[i] = orig - eps;
        let minus = reference(&w);
        w[i] = orig;
        let num = (plus - minus) / (2. * eps);
        let diff = (num - t.gradient[i] as f64).abs();
        max_error = max_error.max(diff);
        assert!(
            diff < 2e-7 + 2e-5 * num.abs(),
            "parameter {i}: numerical {num}, analytic {}",
            t.gradient[i]
        );
    }
    println!("578 central differences; maximum absolute error {max_error:e}");
}

#[test]
fn rollback_and_masks() {
    let mut t = trainer();
    let mut s = Sample::default();
    t.step(&[0.15, 0.23, 0.1], 0.01, &mut s).unwrap();
    let w = t.weights;
    assert_eq!(t.train(&[], 0.01, 0.04, true), Err(Error::Size));
    s.target[1] = f32::NAN;
    assert_eq!(t.train(&[s], 0.01, 0.04, true), Err(Error::Numeric));
    assert_eq!(w, t.weights);
    s.target = [-0.1; 2];
    t.train(&[s], 0.01, 0.04, false).unwrap();
    assert_eq!(w[..HEAD], t.weights[..HEAD]);
    assert_ne!(w[HEAD..], t.weights[HEAD..]);
}
