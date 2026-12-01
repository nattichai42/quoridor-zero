//! Batched self-play: many games run side by side, each with its own search
//! tree. Every round, each game hands out one or more leaves; the caller runs
//! the network on the whole batch and passes the results back.
//!
//! Uses KataGo-style "playout cap randomisation": a fraction of moves get a
//! full search (with Dirichlet noise) and are recorded as training samples,
//! the rest get a cheap search and are only played.

use crate::game::*;
#[cfg(test)]
use crate::game;
use crate::mcts::*;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub const FEAT_LEN: usize = NUM_PLANES * NSQ;

#[derive(Clone, Debug)]
pub struct SelfPlayConfig {
    pub search: SearchConfig,
    pub full_visits: u32,
    pub fast_visits: u32,
    pub full_prob: f32,
    /// Moves are sampled from the visit distribution for the first `temp_plies`
    /// plies, then the most visited move is played.
    pub temp_plies: u16,
    pub temperature: f32,
    /// Games longer than this are stopped and scored as a draw, or given to
    /// the race leader when `adjudicate` is set.
    pub max_plies: u16,
    pub adjudicate: bool,
    pub leaves_per_game: usize,
    /// KataGo forced playouts in full (noisy) searches; 0 = off.
    pub forced_playouts_k: f32,
    /// KataGo policy target pruning: remove forced visits from the training target.
    pub prune_policy: bool,
    pub seed: u64,
}

impl Default for SelfPlayConfig {
    fn default() -> Self {
        SelfPlayConfig {
            search: SearchConfig::default(),
            full_visits: 400,
            fast_visits: 80,
            full_prob: 0.25,
            temp_plies: 8,
            temperature: 1.0,
            max_plies: 200,
            adjudicate: true,
            leaves_per_game: 1,
            forced_playouts_k: 2.0,
            prune_policy: true,
            seed: 0,
        }
    }
}

pub struct Sample {
    pub features: Vec<f32>,
    pub policy: Vec<f32>,
    /// Final game result for the side to move: +1 win, -1 loss, 0 draw.
    pub z: f32,
    /// Root search value for the side to move.
    pub q: f32,
    /// Plies played from this position until the game ended.
    pub moves_left: f32,
    /// Final margin for the side to move: the loser's remaining distance to its
    /// goal (minus the winner's, for adjudicated games); positive if the side to
    /// move won, negative if it lost, 0 for a draw.
    pub margin: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GameResult {
    pub winner: Option<u8>,
    pub plies: u16,
    pub adjudicated: bool,
}

/// How clearly `winner` won, in steps: the loser's remaining distance to its goal
/// minus the winner's (0 when the winner has arrived). Never negative.
pub fn final_margin(st: &State, winner: u8) -> f32 {
    let w = winner as usize;
    (st.distance(1 - w) as f32 - st.distance(w) as f32).max(0.0)
}

/// Who wins a pure pawn race from here (ignoring walls still in hand):
/// the side to move wins ties because it moves first.
pub fn race_leader(st: &State) -> u8 {
    let me = st.to_move as usize;
    let d_me = st.distance(me) as i32;
    let d_op = st.distance(1 - me) as i32;
    let w_me = st.walls_left[me] as i32;
    let w_op = st.walls_left[1 - me] as i32;
    // Each wall in hand is worth roughly one step of delay for the opponent.
    if d_me - w_me <= d_op - w_op {
        st.to_move
    } else {
        1 - st.to_move
    }
}

struct Record {
    features: Vec<f32>,
    policy: Vec<f32>,
    to_move: u8,
    q: f32,
    ply: u16,
}

pub(crate) struct Pending {
    pub node: u32,
    pub path: Vec<u32>,
    pub legal: Vec<Action>,
}

struct Slot {
    state: State,
    tree: Tree,
    target: u32,
    full: bool,
    records: Vec<Record>,
    pending: Vec<Pending>,
    /// Input planes of the pending leaves (first `feat_used` floats are valid;
    /// the buffer is reused between rounds without clearing).
    feat: Vec<f32>,
    feat_used: usize,
    rng: SmallRng,
    samples: Vec<Sample>,
    results: Vec<GameResult>,
}

impl Slot {
    fn new(seed: u64) -> Self {
        let state = State::new();
        Slot {
            state,
            tree: Tree::new(state),
            target: 0,
            full: false,
            records: Vec::new(),
            pending: Vec::new(),
            feat: Vec::new(),
            feat_used: 0,
            rng: SmallRng::seed_from_u64(seed),
            samples: Vec::new(),
            results: Vec::new(),
        }
    }

    fn new_search(&mut self, cfg: &SelfPlayConfig) {
        self.tree.reset(self.state);
        self.full = self.rng.gen::<f32>() < cfg.full_prob;
        self.target = if self.full { cfg.full_visits } else { cfg.fast_visits }.max(1);
    }

    fn gather(&mut self, cfg: &SelfPlayConfig, noisy: &SearchConfig, plain: &SearchConfig) {
        self.feat_used = 0;
        debug_assert!(self.pending.is_empty());
        loop {
            if self.target == 0 {
                self.new_search(cfg);
            }
            if self.tree.root_visits() >= self.target {
                self.play_move(cfg);
                continue;
            }
            let scfg = if self.full { noisy } else { plain };
            while self.pending.len() < cfg.leaves_per_game && self.tree.root_visits() < self.target {
                match self.tree.select(scfg) {
                    Selection::Eval { node, path } => {
                        let st = self.tree.nodes[node as usize].state;
                        let off = self.feat_used;
                        if self.feat.len() < off + FEAT_LEN {
                            self.feat.resize(off + FEAT_LEN, 0.0);
                        }
                        self.feat_used = off + FEAT_LEN;
                        let mut legal = Vec::with_capacity(140);
                        // encode() writes every value, so stale buffer contents are fine.
                        st.encode(&mut self.feat[off..off + FEAT_LEN], &mut legal);
                        self.pending.push(Pending { node, path, legal });
                    }
                    Selection::Terminal => {}
                    Selection::Collision => break,
                }
            }
            if !self.pending.is_empty() {
                return;
            }
        }
    }

    fn play_move(&mut self, cfg: &SelfPlayConfig) {
        let children = self.tree.children(0);
        let total: u32 = children.iter().map(|c| c.visits).sum();
        let flip = self.state.to_move == 1;
        if self.full && total > 0 {
            let k = if cfg.prune_policy { cfg.forced_playouts_k } else { 0.0 };
            let target = pruned_policy_visits(&children, cfg.search.cpuct, k);
            let sum: f32 = target.iter().sum();
            let mut policy = vec![0.0f32; NUM_ACTIONS];
            for (c, &w) in children.iter().zip(&target) {
                let a = if flip { flip_action(c.action) } else { c.action };
                policy[a as usize] = w / sum;
            }
            let mut features = vec![0.0f32; FEAT_LEN];
            let mut legal = Vec::new();
            self.state.encode(&mut features, &mut legal);
            self.records.push(Record {
                features,
                policy,
                to_move: self.state.to_move,
                q: self.tree.root().q_to_move(),
                ply: self.state.ply,
            });
        }
        let action = if self.state.ply < cfg.temp_plies && cfg.temperature > 0.0 && total > 0 {
            let inv_t = 1.0 / cfg.temperature;
            let weights: Vec<f64> = children.iter().map(|c| (c.visits as f64).powf(inv_t as f64)).collect();
            let sum: f64 = weights.iter().sum();
            let mut x = self.rng.gen::<f64>() * sum;
            let mut pick = children.len() - 1;
            for (i, w) in weights.iter().enumerate() {
                if x < *w {
                    pick = i;
                    break;
                }
                x -= w;
            }
            children[pick].action
        } else {
            children
                .iter()
                .max_by(|a, b| a.visits.cmp(&b.visits).then(a.q.partial_cmp(&b.q).unwrap()))
                .expect("root has children")
                .action
        };
        self.state.apply(action);
        let winner = self.state.winner();
        let stuck = winner.is_none() && self.state.legal_vec().is_empty();
        if winner.is_some() || stuck || self.state.ply >= cfg.max_plies {
            // A player with no legal move loses. Games that hit the ply cap are
            // adjudicated on the pawn race if enabled, otherwise drawn.
            let adjudicated = winner.is_none() && !stuck;
            let winner = if stuck {
                Some(1 - self.state.to_move)
            } else if adjudicated && cfg.adjudicate {
                Some(race_leader(&self.state))
            } else {
                winner
            };
            let margin = winner.map_or(0.0, |w| final_margin(&self.state, w));
            let end_ply = self.state.ply;
            for r in self.records.drain(..) {
                let (z, m) = match winner {
                    Some(w) if w == r.to_move => (1.0, margin),
                    Some(_) => (-1.0, -margin),
                    None => (0.0, 0.0),
                };
                let moves_left = end_ply.saturating_sub(r.ply) as f32;
                self.samples.push(Sample { features: r.features, policy: r.policy, z, q: r.q, moves_left, margin: m });
            }
            self.results.push(GameResult { winner, plies: self.state.ply, adjudicated });
            self.state = State::new();
        }
        self.new_search(cfg);
    }

    fn apply(&mut self, logits: &[f32], values: &[f32], noisy: &SearchConfig, plain: &SearchConfig) {
        let scfg = if self.full { noisy } else { plain };
        for (k, p) in self.pending.drain(..).enumerate() {
            self.tree.expand(
                p.node,
                &p.path,
                &p.legal,
                &logits[k * NUM_ACTIONS..(k + 1) * NUM_ACTIONS],
                values[k],
                scfg,
                &mut self.rng,
            );
        }
    }
}

pub struct SelfPlay {
    slots: Vec<Slot>,
    pub cfg: SelfPlayConfig,
    noisy: SearchConfig,
    plain: SearchConfig,
    counts: Vec<usize>,
}

impl SelfPlay {
    pub fn new(num_games: usize, cfg: SelfPlayConfig) -> Self {
        let mut noisy = cfg.search.clone();
        noisy.add_noise = true;
        noisy.forced_playouts_k = cfg.forced_playouts_k;
        let mut plain = cfg.search.clone();
        plain.add_noise = false;
        plain.forced_playouts_k = 0.0;
        let slots = (0..num_games)
            .map(|i| Slot::new(cfg.seed.wrapping_mul(1_000_003).wrapping_add(i as u64 * 7919 + 1)))
            .collect();
        SelfPlay { slots, cfg, noisy, plain, counts: Vec::new() }
    }

    /// Collect leaves from every game. Returns the concatenated input planes
    /// (`count * NUM_PLANES * 81` floats).
    pub fn prepare(&mut self) -> Vec<f32> {
        let (cfg, noisy, plain) = (&self.cfg, &self.noisy, &self.plain);
        #[cfg(feature = "parallel")]
        self.slots.par_iter_mut().for_each(|s| s.gather(cfg, noisy, plain));
        #[cfg(not(feature = "parallel"))]
        self.slots.iter_mut().for_each(|s| s.gather(cfg, noisy, plain));
        self.counts = self.slots.iter().map(|s| s.pending.len()).collect();
        let total: usize = self.counts.iter().sum();
        let mut out = Vec::with_capacity(total * FEAT_LEN);
        for s in &self.slots {
            out.extend_from_slice(&s.feat[..s.feat_used]);
        }
        out
    }

    /// Feed back network outputs for the batch returned by the last `prepare`.
    pub fn apply(&mut self, logits: &[f32], values: &[f32]) -> Result<(), String> {
        let total: usize = self.counts.iter().sum();
        if values.len() != total || logits.len() != total * NUM_ACTIONS {
            return Err(format!(
                "expected {total} values and {} logits, got {} and {}",
                total * NUM_ACTIONS,
                values.len(),
                logits.len()
            ));
        }
        let mut offsets = Vec::with_capacity(self.counts.len());
        let mut off = 0;
        for &c in &self.counts {
            offsets.push(off);
            off += c;
        }
        let (noisy, plain) = (&self.noisy, &self.plain);
        let work = |((s, &o), &c): ((&mut Slot, &usize), &usize)| {
            s.apply(&logits[o * NUM_ACTIONS..(o + c) * NUM_ACTIONS], &values[o..o + c], noisy, plain)
        };
        #[cfg(feature = "parallel")]
        self.slots.par_iter_mut().zip(offsets.par_iter()).zip(self.counts.par_iter()).for_each(work);
        #[cfg(not(feature = "parallel"))]
        self.slots.iter_mut().zip(offsets.iter()).zip(self.counts.iter()).for_each(work);
        self.counts.clear();
        Ok(())
    }

    pub fn take_samples(&mut self) -> Vec<Sample> {
        let mut out = Vec::new();
        for s in &mut self.slots {
            out.append(&mut s.samples);
        }
        out
    }

    pub fn take_results(&mut self) -> Vec<GameResult> {
        let mut out = Vec::new();
        for s in &mut self.slots {
            out.append(&mut s.results);
        }
        out
    }

    pub fn num_games(&self) -> usize {
        self.slots.len()
    }
}

/// A single search tree for analysis / playing, with batched leaf evaluation.
pub struct Searcher {
    pub tree: Tree,
    pub cfg: SearchConfig,
    /// Leaves handed out and not yet evaluated, oldest first.
    pending: Vec<Pending>,
    /// Sizes of the outstanding batches, oldest first: several batches may be in
    /// flight (the next one is prepared while the network evaluates the previous).
    batches: std::collections::VecDeque<usize>,
    rng: SmallRng,
    max_bytes: usize,
}

impl Searcher {
    pub fn new(cfg: SearchConfig, seed: u64) -> Self {
        Searcher {
            tree: Tree::new(State::new()),
            cfg,
            pending: Vec::new(),
            batches: std::collections::VecDeque::new(),
            rng: SmallRng::seed_from_u64(seed),
            max_bytes: 0,
        }
    }

    /// Search from `st`. If `st` is the current root or a position up to two
    /// moves below it that the tree already explored, that part of the tree is
    /// kept (tree reuse); otherwise the search starts from scratch.
    /// Returns the number of visits carried over.
    pub fn set_position(&mut self, st: State) -> u32 {
        self.set_position_reuse(st, true)
    }

    pub fn set_position_reuse(&mut self, st: State, reuse: bool) -> u32 {
        for p in std::mem::take(&mut self.pending) {
            self.tree.cancel(p.node, &p.path);
        }
        self.batches.clear();
        if reuse {
            if let Some(path) = self.tree.find_path(&st, 2) {
                if path.iter().all(|&a| self.tree.reroot(a)) {
                    self.tree.nodes[0].state = st;
                    return self.tree.root_visits();
                }
            }
        }
        self.tree.reset(st);
        0
    }

    /// Search from the position after `action`, keeping that subtree.
    pub fn advance(&mut self, action: Action) -> u32 {
        let st = self.tree.root().state.applied(action);
        self.set_position(st)
    }

    /// Bytes of tree memory after which `prepare` hands out no more leaves (0 = no limit).
    pub fn set_memory_limit(&mut self, bytes: usize) {
        self.max_bytes = bytes;
    }

    /// True when the search cannot grow any further (memory limit or allocation failure).
    pub fn is_full(&self) -> bool {
        self.tree.full || (self.max_bytes > 0 && self.tree.memory_bytes() >= self.max_bytes)
    }

    /// Collect up to `max_leaves` leaves. Returns their input planes.
    /// Hand out a new batch of up to `max_leaves` leaves (input planes, in order).
    /// Earlier batches may still be awaiting `apply`; results must be applied in
    /// the order the batches were prepared. Virtual loss keeps batches apart.
    pub fn prepare(&mut self, max_leaves: usize) -> Vec<f32> {
        let mut feat = Vec::new();
        if self.tree.root().state.winner().is_some() || self.is_full() {
            return feat;
        }
        let first = self.pending.len();
        let mut attempts = 0;
        while self.pending.len() - first < max_leaves && attempts < max_leaves * 4 + 8 {
            attempts += 1;
            match self.tree.select(&self.cfg) {
                Selection::Eval { node, path } => {
                    let st = self.tree.nodes[node as usize].state;
                    let off = feat.len();
                    feat.resize(off + FEAT_LEN, 0.0);
                    let mut legal = Vec::with_capacity(140);
                    st.encode(&mut feat[off..], &mut legal);
                    self.pending.push(Pending { node, path, legal });
                }
                Selection::Terminal => {}
                Selection::Collision => {
                    if self.tree.full {
                        break;
                    }
                    // With few visits collisions are common; stop early.
                    if (self.pending.len() - first) * 2 >= max_leaves || attempts > max_leaves {
                        break;
                    }
                }
            }
        }
        let n = self.pending.len() - first;
        if n > 0 {
            self.batches.push_back(n);
        }
        feat
    }

    /// Feed back network outputs for the oldest outstanding batch.
    pub fn apply(&mut self, logits: &[f32], values: &[f32]) -> Result<(), String> {
        let n = match self.batches.front() {
            Some(&n) => n,
            None => return Err("no batch is awaiting evaluation".into()),
        };
        if values.len() != n || logits.len() != n * NUM_ACTIONS {
            return Err(format!("expected {n} evaluations, got {}", values.len()));
        }
        self.batches.pop_front();
        for (k, p) in self.pending.drain(..n).enumerate() {
            self.tree.expand(
                p.node,
                &p.path,
                &p.legal,
                &logits[k * NUM_ACTIONS..(k + 1) * NUM_ACTIONS],
                values[k],
                &self.cfg,
                &mut self.rng,
            );
        }
        Ok(())
    }

    /// Leaves awaiting evaluation (over all outstanding batches).
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Batches awaiting evaluation.
    pub fn batches_in_flight(&self) -> usize {
        self.batches.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn search_uniform(s: &mut Searcher, visits: u32) {
        while s.tree.root_visits() < visits {
            let f = s.prepare(8);
            let n = f.len() / FEAT_LEN;
            if n == 0 {
                break;
            }
            s.apply(&vec![0.0; n * NUM_ACTIONS], &vec![0.0; n]).unwrap();
        }
    }

    #[test]
    fn searcher_reuses_tree_across_moves() {
        let mut s = Searcher::new(SearchConfig::default(), 1);
        assert_eq!(s.set_position(State::new()), 0);
        search_uniform(&mut s, 1500);
        let total = s.tree.root_visits();
        assert!(total >= 1500);
        let first = s.tree.root_children_sorted()[0].clone();
        // Same position again (e.g. a repeated "setposition"): everything is kept.
        assert_eq!(s.set_position(State::new()), total);
        // One move later: the child's subtree is kept.
        let st = State::new().applied(first.action);
        assert_eq!(s.set_position(st), first.visits);
        // A position the tree never saw: fresh start.
        let mut other = State::new();
        other.pawn[0] = game::parse_square("a3").unwrap();
        assert_eq!(s.set_position(other), 0);
        assert_eq!(s.set_position_reuse(State::new(), false), 0);
    }

    #[test]
    fn two_batches_in_flight() {
        let mut s = Searcher::new(SearchConfig::default(), 3);
        s.set_position(State::new());
        // Expand the root first.
        let f = s.prepare(1);
        s.apply(&vec![0.0; NUM_ACTIONS], &vec![0.0; f.len() / FEAT_LEN]).unwrap();
        for _ in 0..200 {
            let a = s.prepare(16);
            let b = s.prepare(16);
            let (na, nb) = (a.len() / FEAT_LEN, b.len() / FEAT_LEN);
            assert_eq!(s.batches_in_flight(), (na > 0) as usize + (nb > 0) as usize);
            if na > 0 {
                s.apply(&vec![0.0; na * NUM_ACTIONS], &vec![0.1; na]).unwrap();
            }
            if nb > 0 {
                // Wrong size for the next batch is rejected.
                if nb > 1 {
                    assert!(s.apply(&vec![0.0; NUM_ACTIONS], &[0.0]).is_err());
                }
                s.apply(&vec![0.0; nb * NUM_ACTIONS], &vec![-0.1; nb]).unwrap();
            }
            assert_eq!(s.pending(), 0);
        }
        assert!(s.apply(&[], &[]).is_err());
        assert!(s.tree.nodes.iter().all(|n| n.vl == 0));
        // A new position cancels everything outstanding.
        s.prepare(8);
        s.set_position(State::new().applied(4 + 9));
        assert_eq!((s.pending(), s.batches_in_flight()), (0, 0));
        assert!(s.tree.nodes.iter().all(|n| n.vl == 0));
    }

    #[test]
    fn memory_limit_stops_search() {
        let mut s = Searcher::new(SearchConfig::default(), 1);
        s.set_position(State::new());
        s.set_memory_limit(1 << 20); // 1 MiB: a few hundred visits
        search_uniform(&mut s, 100_000);
        assert!(s.is_full());
        assert!(s.tree.root_visits() < 100_000);
        assert!(s.prepare(8).is_empty());
    }

    #[test]
    fn selfplay_runs_with_uniform_net() {
        let cfg = SelfPlayConfig { full_visits: 16, fast_visits: 4, max_plies: 60, leaves_per_game: 2, ..Default::default() };
        let mut sp = SelfPlay::new(8, cfg);
        let mut finished = 0;
        for _ in 0..3000 {
            let feats = sp.prepare();
            let n = feats.len() / FEAT_LEN;
            assert!(n > 0);
            let logits = vec![0.0; n * NUM_ACTIONS];
            let values = vec![0.0; n];
            sp.apply(&logits, &values).unwrap();
            finished += sp.take_results().len();
            let samples = sp.take_samples();
            for s in &samples {
                let total: f32 = s.policy.iter().sum();
                assert!((total - 1.0).abs() < 1e-4);
                assert!(s.z == 1.0 || s.z == -1.0 || s.z == 0.0);
                // Margin has the sign of the result; game length is within the ply cap.
                assert!(s.margin * s.z >= 0.0 && (s.z != 0.0 || s.margin == 0.0));
                assert!(s.moves_left >= 1.0 && s.moves_left <= 60.0);
            }
            if finished >= 8 {
                break;
            }
        }
        assert!(finished >= 8, "only {finished} games finished");
    }
}

#[cfg(test)]
mod target_tests {
    use super::*;

    #[test]
    fn margin_is_losers_remaining_distance() {
        // P1 walks straight up the e-file while P2 shuffles: P1 arrives with P2 far from home.
        let mut st = State::new();
        let mut toggle = false;
        while st.winner().is_none() {
            let a = if st.to_move == 0 {
                let to = st.pawn[0] + 9;
                game::parse_action(&game::square_name(to), false).unwrap()
            } else {
                toggle = !toggle;
                let to = if toggle { st.pawn[1] - 1 } else { st.pawn[1] + 1 };
                game::parse_action(&game::square_name(to), false).unwrap()
            };
            st.apply(a);
        }
        assert_eq!(st.winner(), Some(0));
        // P2 never left rank 9 (distance 8); P1 is home (distance 0).
        assert_eq!(final_margin(&st, 0), 8.0);
        assert_eq!(final_margin(&st, 1), 0.0);
    }
}
