use liquidmcu::{Error, Online};

fn main() -> Result<(), Error> {
    let bytes = include_bytes!("cfc.lnn");
    let mut arena = [0.0; 49];
    let mut model = Online::new(bytes, &mut arena)?;
    let mut y = [0.0; 2];
    for i in 1..=50 {
        // Each episode replays the same first frame. Keep the learned readout.
        model.reset();
        model.step(&[0.12, 0.35, 0.76], 0.01, &mut y)?;
        let loss = model.learn(&[0.3, -0.2], 0.08)?;
        if matches!(i, 1 | 10 | 50) {
            println!("sample {i}: {y:?} loss={loss:.9}");
        }
    }
    model.restart();
    Ok(())
}
