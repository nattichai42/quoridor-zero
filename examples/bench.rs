//! Micro-benchmarks for the search core (single-threaded).
//!
//!     cargo run --release --no-default-features --example bench
//!
//! Positions come from games where pawns mostly follow a shortest path and
//! walls are placed at random, so there are positions from every game phase.

use _core::game::*;
use _core::selfplay::{SelfPlay, SelfPlayConfig, FEAT_LEN};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::hint::black_box;
use std::time::Instant;

fn corpus(n_games: usize, seed: u64) -> Vec<State> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut out = Vec::new();
    for _ in 0..n_games {
        let mut st = State::new();
        while st.winner().is_none() && st.ply < 200 {
            out.push(st);
            let legal = st.legal_vec();
            if legal.is_empty() {
                break;
            }
            let walls: Vec<Action> = legal.iter().copied().filter(|&a| a >= H_OFFSET).collect();
            let a = if !walls.is_empty() && rng.gen::<f32>() < 0.35 {
                walls[rng.gen_range(0..walls.len())]
            } else {
                // pawn move that reduces distance if possible
                let me = st.to_move as usize;
                let pawns: Vec<Action> = legal.iter().copied().filter(|&a| a < H_OFFSET).collect();
                let best = pawns.iter().copied().min_by_key(|&a| st.applied(a).distance(me)).unwrap();
                if rng.gen::<f32>() < 0.8 { best } else { pawns[rng.gen_range(0..pawns.len())] }
            };
            st.apply(a);
        }
    }
    out
}

fn time<F: FnMut()>(label: &str, n: usize, mut f: F) -> f64 {
    let t = Instant::now();
    f();
    let ns = t.elapsed().as_nanos() as f64 / n as f64;
    println!("{label:<34} {ns:>9.0} ns/position");
    ns
}

fn main() {
    if std::env::var("QZ_BENCH").as_deref() == Ok("selfplay") {
        return selfplay_bench(400);
    }
    let states = corpus(400, 1);
    let n = states.len();
    let walls: usize = states.iter().map(|s| (s.hwalls.count_ones() + s.vwalls.count_ones()) as usize).sum();
    println!("{n} positions, {:.1} walls on board on average\n", walls as f64 / n as f64);

    time("distance_map (one player)", n, || {
        for s in &states {
            black_box(s.distance_map(0));
        }
    });
    time("distance (pawn to goal)", n, || {
        for s in &states {
            black_box(s.distance(0));
        }
    });
    time("legal_wall_masks", n, || {
        for s in &states {
            black_box(s.legal_wall_masks());
        }
    });
    let mut buf = vec![0.0f32; FEAT_LEN];
    let mut legal = Vec::with_capacity(140);
    time("encode (planes + legal moves)", n, || {
        for s in &states {
            s.encode(&mut buf, &mut legal);
            black_box(&buf);
        }
    });

    selfplay_bench(3000);
}

/// Whole self-play loop with a uniform "network": what one CPU core can feed.
fn selfplay_bench(rounds: usize) {
    let cfg = SelfPlayConfig { full_visits: 400, fast_visits: 80, ..Default::default() };
    let mut sp = SelfPlay::new(64, cfg);
    let logits = vec![0.0f32; 64 * NUM_ACTIONS];
    let values = vec![0.0f32; 64];
    for _ in 0..200 {
        let f = sp.prepare();
        let k = f.len() / FEAT_LEN;
        sp.apply(&logits[..k * NUM_ACTIONS], &values[..k]).unwrap();
    }
    let t = Instant::now();
    let mut leaves = 0usize;
    for _ in 0..rounds {
        let f = sp.prepare();
        let k = f.len() / FEAT_LEN;
        leaves += k;
        sp.apply(&logits[..k * NUM_ACTIONS], &values[..k]).unwrap();
    }
    let us = t.elapsed().as_secs_f64() * 1e6 / leaves as f64;
    println!("\nself-play loop (prepare + apply)    {us:>9.2} us/leaf  = {:.0} leaves/s per core", 1e6 / us);
}
