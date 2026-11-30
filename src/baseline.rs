//! A classic hand-written opponent (alpha-beta on shortest-path difference).
//! Used as a fixed yardstick to measure the learned network's progress.

use crate::game::*;
use rand::Rng;

const WIN: f32 = 1000.0;

/// Static evaluation from the point of view of the side to move.
pub fn evaluate(st: &State) -> f32 {
    let me = st.to_move as usize;
    let d_me = st.distance(me) as f32;
    let d_op = st.distance(1 - me) as f32;
    // +0.5 tempo: the side to move is effectively half a step ahead.
    (d_op - d_me) + 0.5 + 0.25 * (st.walls_left[me] as f32 - st.walls_left[1 - me] as f32)
}

fn negamax(st: &State, depth: u32, mut alpha: f32, beta: f32, buf: &mut Vec<Vec<Action>>) -> f32 {
    if let Some(w) = st.winner() {
        return if w == st.to_move { WIN + depth as f32 } else { -WIN - depth as f32 };
    }
    if depth == 0 {
        return evaluate(st);
    }
    let lvl = depth as usize;
    let mut moves = std::mem::take(&mut buf[lvl]);
    st.legal_actions(&mut moves);
    if moves.is_empty() {
        buf[lvl] = moves;
        return -WIN;
    }
    let mut best = f32::NEG_INFINITY;
    for &a in &moves {
        let v = -negamax(&st.applied(a), depth - 1, -beta, -alpha, buf);
        if v > best {
            best = v;
        }
        if v > alpha {
            alpha = v;
        }
        if alpha >= beta {
            break;
        }
    }
    buf[lvl] = moves;
    best
}

/// Pick a move by alpha-beta search of the given depth. Ties are broken at
/// random (`noise` adds uniform jitter to root scores for variety).
pub fn best_move<R: Rng>(st: &State, depth: u32, noise: f32, rng: &mut R) -> Option<Action> {
    let moves = st.legal_vec();
    if moves.is_empty() {
        return None;
    }
    let depth = depth.max(1);
    let mut buf = vec![Vec::new(); depth as usize + 1];
    let mut best = None;
    let mut best_v = f32::NEG_INFINITY;
    for &a in &moves {
        let child = st.applied(a);
        let mut v = -negamax(&child, depth - 1, -f32::INFINITY, f32::INFINITY, &mut buf);
        v += rng.gen::<f32>() * noise;
        if v > best_v {
            best_v = v;
            best = Some(a);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn baseline_beats_random() {
        let mut rng = rand::rngs::SmallRng::seed_from_u64(3);
        let mut wins = 0;
        for g in 0..10 {
            let mut st = State::new();
            let base_side = (g % 2) as u8;
            while st.winner().is_none() && st.ply < 300 {
                let a = if st.to_move == base_side {
                    best_move(&st, 1, 0.01, &mut rng).unwrap()
                } else {
                    let l = st.legal_vec();
                    l[rng.gen_range(0..l.len())]
                };
                st.apply(a);
            }
            if st.winner() == Some(base_side) {
                wins += 1;
            }
        }
        assert!(wins >= 9, "baseline won only {wins}/10 against random");
    }
}
