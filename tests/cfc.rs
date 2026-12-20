use liquidmcu::{CfC, Error, Ltc, Model};
const BLOB: &[u8] = include_bytes!("../examples/cfc.lnn");
const REF: &[u8] = include_bytes!("backbone.f32");
const BARE: &[u8] = include_bytes!("bare.lnn");

fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|s| f32::from_le_bytes(*s))
        .collect()
}
fn parity(blob: &[u8], reference: &[u8]) {
    let shape = Model::from_bytes(blob).unwrap().shape();
    let mut arena = vec![f32::NAN; shape.workspace_len()];
    let mut net = CfC::new(blob, &mut arena).unwrap();
    let mut y = vec![0.; shape.outputs];
    let stride = 1 + shape.inputs + shape.hidden + shape.outputs;
    let expected = floats(reference);
    assert_eq!(reference.len(), 1024 * stride * 4);
    let mut worst = [0.0f32; 2];
    for (t, row) in expected.chunks_exact(stride).enumerate() {
        let x = &row[1..1 + shape.inputs];
        let (h, target) = row[1 + shape.inputs..].split_at(shape.hidden);
        net.step(x, row[0], &mut y).unwrap();
        for (k, (got, want)) in [(net.state(), h), (y.as_slice(), target)]
            .iter()
            .enumerate()
        {
            for (a, b) in got.iter().zip(want.iter()) {
                let error = (a - b).abs();
                assert!(error <= 2e-5, "frame {t} group {k}: {a} vs {b}");
                worst[k] = worst[k].max(error);
            }
        }
    }
    println!(
        "backbone={} max absolute error h/y = {:?}",
        shape.backbone, worst
    );
}
#[test]
fn pytorch_no_backbone() {
    parity(BARE, include_bytes!("bare.f32"))
}
#[test]
fn pytorch_lecun() {
    parity(BLOB, REF)
}
#[test]
fn errors_are_atomic() {
    let mut w = [0.; 30];
    let mut y = [7.; 2];
    let mut net = CfC::new(BLOB, &mut w).unwrap();
    for dt in [-1., 0., f32::NAN, f32::INFINITY] {
        assert_eq!(net.step(&[1.; 3], dt, &mut y), Err(Error::Numeric));
    }
    assert_eq!(net.step(&[1.; 2], 0.1, &mut y), Err(Error::Size));
    assert_eq!(net.step(&[1.; 3], 0.1, &mut y[..1]), Err(Error::Size));
    assert_eq!(net.step(&[f32::NAN; 3], 0.1, &mut y), Err(Error::Numeric));
    assert_eq!(net.restore(&[f32::INFINITY; 8]), Err(Error::Numeric));
    assert_eq!(net.restore(&[0.; 7]), Err(Error::Size));
    assert_eq!(net.state(), &[0.; 8]);
    assert_eq!(y, [7.; 2]);
}
#[test]
fn arena_and_format() {
    let mut w = [1.; 31];
    assert!(matches!(CfC::new(BLOB, &mut w[..29]), Err(Error::Size)));
    assert!(matches!(Ltc::new(BLOB, &mut w), Err(Error::Format)));
    assert!(matches!(
        CfC::new(include_bytes!("../examples/model.lnn"), &mut w),
        Err(Error::Format)
    ));
    for n in 0..BLOB.len() {
        assert!(Model::from_bytes(&BLOB[..n]).is_err());
    }
    let mut corrupt = BLOB.to_vec();
    corrupt[12..16].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(CfC::new(&corrupt, &mut w), Err(Error::Format)));
    corrupt[10..12].copy_from_slice(&4097u16.to_le_bytes());
    assert!(Model::from_bytes(&corrupt).is_err());
    assert_eq!(w, [1.; 31]);
    let mut net = CfC::new(BLOB, &mut w).unwrap();
    net.step(&[1.; 3], 1., &mut [0.; 2]).unwrap();
    assert_eq!(w[30], 1.);
}
#[test]
fn sequence_reset_and_resume() {
    let mut w = [0.; 30];
    let mut net = CfC::new(BLOB, &mut w).unwrap();
    let mut out = [0.; 4];
    let input = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    net.sequence(&input, &[0.2, 0.7], &mut out).unwrap();
    net.reset();
    let mut y = [0.; 2];
    net.step(&input[..3], 0.2, &mut y).unwrap();
    assert_eq!(&y, &out[..2]);
    let snapshot = net.state().to_vec();
    let mut other = [0.; 30];
    let mut resumed = CfC::new(BLOB, &mut other).unwrap();
    resumed.restore(&snapshot).unwrap();
    resumed.step(&input[3..], 0.7, &mut y).unwrap();
    assert_eq!(&y, &out[2..]);
    assert_eq!(
        net.sequence(&input, &[0.1, 0.0], &mut out),
        Err(Error::Numeric)
    );
    assert_eq!(net.state(), snapshot);
    net.reset();
    net.step(&input[..3], 0.02, &mut y).unwrap();
    assert_ne!(&y, &out[..2]);
}
