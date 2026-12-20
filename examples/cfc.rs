use liquidmcu::{CfC, Error};

fn main() -> Result<(), Error> {
    let weights = include_bytes!("cfc.lnn");
    let mut arena = [0.0; 30];
    let mut model = CfC::new(weights, &mut arena)?;
    let mut output = [0.0; 2];
    model.step(&[0.12, 0.35, 0.76], 0.01, &mut output)?;
    println!("{output:?}");
    Ok(())
}
