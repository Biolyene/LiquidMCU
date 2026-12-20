use liquidmcu::{cfc_train_window, Model, Objective, Optimizer, TrainConfig, Trainable};
fn main() {
    let mut ram = *include_bytes!("cfc.lnn");
    let cfg = TrainConfig {
        trainable: Trainable::Full,
        optimizer: Optimizer::Adam,
        cache: true,
        clip: 0.1,
    };
    let x = [0.2, -0.1, 0.4, 0.3, 0.1, 0.5, -0.2, 0.4, 0.2];
    let dt = [0.01, 0.03, 0.02];
    let y = [0.4, -0.2, 0.3, 0.1, 0.2, 0.1];
    let size = Model::from_bytes(&ram)
        .unwrap()
        .cfc_window_size(dt.len(), cfg)
        .unwrap();
    // Caller-owned arrays. Place these in static storage on a small MCU.
    let mut persistent = [0.; 1166];
    let mut work = [0.; 782];
    assert_eq!(
        (size.persistent, size.scratch),
        (persistent.len(), work.len())
    );
    let mut first = 0.;
    for k in 0..20 {
        let loss = cfc_train_window(
            &mut ram,
            &x,
            &dt,
            &y,
            Objective::Squared,
            cfg,
            0.002,
            &mut persistent,
            &mut work,
        )
        .unwrap();
        if k == 0 {
            first = loss;
        }
        if k == 19 {
            println!("Rust Adam {first:.8} -> {loss:.8}");
            assert!(loss < first);
        }
    }
    // A new episode keeps Adam's moments and the newly learned parameters.
    persistent[..8].fill(0.);
}
