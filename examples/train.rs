use liquidmcu::{cfc_apply, Model, Objective};
fn main() {
    let mut data = *include_bytes!("cfc.lnn");
    let x = [0.2, -0.1, 0.4, 0.3, 0.1, 0.5, -0.2, 0.4, 0.2];
    let dt = [0.01, 0.03, 0.02];
    let y = [0.4, -0.2, 0.3, 0.1, 0.2, 0.1];
    let mut work = [0.; 668];
    for step in 0..=10 {
        let m = Model::from_bytes(&data).unwrap();
        let p = m.parameter_count();
        let loss = m
            .cfc_backward(&x, &dt, &y, Objective::Squared, &mut work)
            .unwrap();
        println!("step {step}: {loss:.8}");
        if step < 10 {
            cfc_apply(&mut data, &work[..p], 0.04).unwrap();
        }
    }
}
