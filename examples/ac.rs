// Host-only dynamics smoke test. The HIL bridge never launches this trainer.
use liquid_core::ac::Agent;
use std::io::{self, BufRead};
fn main() {
    let mut agent = Agent::new(1);
    for line in io::stdin().lock().lines() {
        let s = line.unwrap();
        let mut it = s.split_whitespace();
        match it.next().unwrap() {
            "R" => {
                agent.reset(it.next().unwrap().parse().unwrap());
                println!("OK");
            }
            "B" => {
                agent.begin(it.next().unwrap() == "1");
                println!("OK");
            }
            "O" => {
                let n = it.next().unwrap().parse().unwrap();
                let x = std::array::from_fn(|_| {
                    it.next().unwrap().parse::<i32>().unwrap() as f32 / 1e6
                });
                let (u, r, end) = agent.observe(n, x).unwrap();
                println!(
                    "A {} {} {} {} {} 0",
                    n,
                    (u * 1e6) as i32,
                    (r * 1e6) as i32,
                    agent.updates,
                    end as i32
                );
            }
            _ => panic!(),
        }
    }
}
