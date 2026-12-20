use liquid_core::{ac::Agent, Error};

#[test]
fn zero_policy_and_terminal_reward() {
    let mut a = Agent::new(17);
    assert_eq!(a.observe(1, [0.; 4]), Err(Error::State));
    assert_eq!(a.observe(0, [f32::NAN; 4]), Err(Error::Numeric));
    assert_eq!(a.observe(0, [0., 0., 0.12, 0.]), Ok((0., 0., false)));
    let (force, r, done) = a.observe(1, [0., 0., 0.45, 0.]).unwrap();
    assert!(done && force == 0. && (r + 9.).abs() < 1e-5);
    assert_eq!(a.observe(2, [0.; 4]), Err(Error::State));
    assert_eq!(a.updates, 0);
}

#[test]
fn replay_real_p4_observations() {
    for seed in [17, 29, 43] {
        let trace = std::fs::read_to_string(format!(
            "{}/sim/results/ac-{seed}/frames.csv",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let mut a = Agent::new(seed);
        let mut trained = 0;
        let mut frozen = None;
        for (i, line) in trace.lines().skip(1).enumerate() {
            let row: Vec<_> = line.split(',').collect();
            let train = row[0] == "train";
            let t: usize = row[2].parse().unwrap();
            if t == 0 {
                a.begin(train);
                frozen = if train {
                    None
                } else {
                    Some((a.actor, a.critic))
                };
            }
            let mut tx = row[10].split_whitespace();
            assert_eq!(tx.next(), Some("O"));
            assert_eq!(tx.next().unwrap().parse::<usize>().unwrap(), t);
            let x =
                std::array::from_fn(|_| tx.next().unwrap().parse::<i32>().unwrap() as f32 / 1e6);
            assert!(tx.next().is_none());
            let (force, r, end) = a.observe(t, x).unwrap();
            let rx: Vec<i32> = row[11]
                .split_whitespace()
                .skip(1)
                .map(|v| v.parse().unwrap())
                .collect();
            assert_eq!(
                rx[..5],
                [
                    t as i32,
                    (force * 1e6) as i32,
                    (r * 1e6) as i32,
                    a.updates as i32,
                    end as i32
                ],
                "seed {seed} row {i}"
            );
            if train && t > 0 {
                trained += 1;
            }
            if let Some((actor, critic)) = frozen {
                assert_eq!(actor, a.actor);
                assert_eq!(critic, a.critic);
            }
        }
        assert_eq!((trained, a.updates), (3840, 40));
    }
}
