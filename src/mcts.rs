//! PUCT Monte Carlo tree search with virtual loss, designed for batched neural
//! network evaluation: `select` hands out leaves, the caller evaluates them in
//! a batch, and `expand` feeds the results back.
//!
//! Value convention: `Node::w` is the sum of values from the point of view of
//! the player who made the move *into* that node (the parent's side to move),
//! so a parent simply prefers children with high `w / n`.

use crate::game::*;

/// Same position (pawns, walls, walls in hand, side to move), ignoring the move counter.
pub fn same_position(a: &State, b: &State) -> bool {
    a.pawn == b.pawn && a.hwalls == b.hwalls && a.vwalls == b.vwalls && a.walls_left == b.walls_left && a.to_move == b.to_move
}
use rand::Rng;
use rand_distr::{Distribution, Gamma};

#[derive(Clone, Debug)]
pub struct SearchConfig {
    /// Exploration constant in the PUCT formula.
    pub cpuct: f32,
    /// First-play-urgency reduction for unvisited children (non-root).
    pub fpu_reduction: f32,
    /// First-play-urgency reduction at the root.
    pub fpu_reduction_root: f32,
    /// Softmax temperature applied to the policy logits.
    pub policy_temp: f32,
    /// Dirichlet noise at the root (alpha is scaled as `alpha_total / num_legal`).
    pub dirichlet_alpha_total: f32,
    pub dirichlet_frac: f32,
    pub add_noise: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig {
            cpuct: 1.8,
            fpu_reduction: 0.25,
            fpu_reduction_root: 0.0,
            policy_temp: 1.0,
            dirichlet_alpha_total: 10.0,
            dirichlet_frac: 0.25,
            add_noise: false,
        }
    }
}

const NO_CHILD: u32 = 0; // the root is node 0 and is never anyone's child

/// 8-byte edge: the prior is quantised to 16 bits to keep big trees small.
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub child: u32,
    pub action: Action,
    prior_q: u16,
}

impl Edge {
    #[inline]
    pub fn prior(&self) -> f32 {
        self.prior_q as f32 * (1.0 / 65535.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Unexpanded,
    Pending,
    Expanded,
    Terminal,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub state: State,
    pub n: u32,
    pub w: f32,
    pub vl: u32,
    pub edges_start: u32,
    pub edges_len: u16,
    pub status: Status,
    /// Network value for the side to move at this node (set on expansion).
    pub net_value: f32,
}

impl Node {
    fn new(state: State) -> Self {
        let status = if state.winner().is_some() { Status::Terminal } else { Status::Unexpanded };
        Node { state, n: 0, w: 0.0, vl: 0, edges_start: 0, edges_len: 0, status, net_value: 0.0 }
    }

    /// Mean value from the perspective of the side to move at this node.
    pub fn q_to_move(&self) -> f32 {
        if self.n == 0 {
            0.0
        } else {
            -self.w / self.n as f32
        }
    }
}

pub enum Selection {
    /// A leaf that needs a network evaluation. `path` runs root -> leaf.
    Eval { node: u32, path: Vec<u32> },
    /// The playout ended in a terminal node and was backed up immediately.
    Terminal,
    /// The playout ran into a leaf that is already waiting for evaluation.
    Collision,
}

#[derive(Clone, Debug)]
pub struct ChildInfo {
    pub action: Action,
    pub visits: u32,
    /// Value for the player choosing this move, in [-1, 1].
    pub q: f32,
    pub prior: f32,
}

pub struct Tree {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    /// Set when memory for growing the tree could not be obtained; the search
    /// should stop instead of crashing (matters in a browser tab).
    pub full: bool,
}

impl Tree {
    pub fn new(root: State) -> Self {
        let mut t = Tree { nodes: Vec::with_capacity(1024), edges: Vec::with_capacity(1024 * 64), full: false };
        t.nodes.push(Node::new(root));
        t
    }

    pub fn reset(&mut self, root: State) {
        self.nodes.clear();
        self.edges.clear();
        self.full = false;
        self.nodes.push(Node::new(root));
    }

    /// Make the child reached by `action` the new root, keeping its subtree and
    /// statistics and dropping everything else. Returns false (tree unchanged)
    /// if the root has no searched child for that action.
    pub fn reroot(&mut self, action: Action) -> bool {
        let root = &self.nodes[0];
        if root.status != Status::Expanded {
            return false;
        }
        let start = root.edges_start as usize;
        let child = match self.edges[start..start + root.edges_len as usize].iter().find(|e| e.action == action) {
            Some(e) if e.child != NO_CHILD => e.child,
            _ => return false,
        };
        // Copy the subtree breadth-first into fresh arrays, remapping indices.
        let mut nodes: Vec<Node> = Vec::new();
        let mut edges: Vec<Edge> = Vec::new();
        let mut queue = std::collections::VecDeque::new();
        let mut first = self.nodes[child as usize].clone();
        first.vl = 0;
        nodes.push(first);
        queue.push_back(child);
        let mut new_idx = 0usize;
        while let Some(old) = queue.pop_front() {
            let n = &self.nodes[old as usize];
            if n.status == Status::Expanded {
                let es = n.edges_start as usize;
                let new_start = edges.len() as u32;
                for e in &self.edges[es..es + n.edges_len as usize] {
                    let mut ne = *e;
                    if e.child != NO_CHILD {
                        let mut c = self.nodes[e.child as usize].clone();
                        c.vl = 0;
                        if c.status == Status::Pending {
                            c.status = Status::Unexpanded;
                        }
                        ne.child = nodes.len() as u32;
                        nodes.push(c);
                        queue.push_back(e.child);
                    }
                    edges.push(ne);
                }
                nodes[new_idx].edges_start = new_start;
            }
            new_idx += 1;
        }
        self.nodes = nodes;
        self.edges = edges;
        self.full = false;
        true
    }

    /// Moves leading from the root to a searched node whose position equals
    /// `target` (ignoring the move counter), looking at most `max_depth` plies deep.
    pub fn find_path(&self, target: &State, max_depth: usize) -> Option<Vec<Action>> {
        if same_position(&self.nodes[0].state, target) {
            return Some(Vec::new());
        }
        let mut frontier: Vec<(u32, Vec<Action>)> = vec![(0, Vec::new())];
        for _ in 0..max_depth {
            let mut next = Vec::new();
            for (idx, path) in frontier {
                let n = &self.nodes[idx as usize];
                if n.status != Status::Expanded {
                    continue;
                }
                let es = n.edges_start as usize;
                for e in &self.edges[es..es + n.edges_len as usize] {
                    if e.child == NO_CHILD {
                        continue;
                    }
                    let mut p = path.clone();
                    p.push(e.action);
                    if same_position(&self.nodes[e.child as usize].state, target) {
                        return Some(p);
                    }
                    next.push((e.child, p));
                }
            }
            frontier = next;
        }
        None
    }

    #[inline]
    pub fn root(&self) -> &Node {
        &self.nodes[0]
    }

    pub fn root_visits(&self) -> u32 {
        self.nodes[0].n
    }

    /// Walk down the tree with PUCT and return a leaf.
    pub fn select(&mut self, cfg: &SearchConfig) -> Selection {
        let mut path = Vec::with_capacity(32);
        let mut cur = 0u32;
        path.push(0u32);
        loop {
            let status = self.nodes[cur as usize].status;
            match status {
                Status::Unexpanded => {
                    self.nodes[cur as usize].status = Status::Pending;
                    for &i in &path {
                        self.nodes[i as usize].vl += 1;
                    }
                    return Selection::Eval { node: cur, path };
                }
                Status::Pending => return Selection::Collision,
                Status::Terminal => {
                    // The player who moved into a terminal node has won (or the
                    // side to move has no legal action, which we score as a loss).
                    self.backup(&path, 1.0, false);
                    return Selection::Terminal;
                }
                Status::Expanded => {
                    let ei = self.best_edge(cur, cfg, cur == 0);
                    let mut child = self.edges[ei].child;
                    if child == NO_CHILD {
                        if self.nodes.len() == self.nodes.capacity() && self.nodes.try_reserve(1).is_err() {
                            self.full = true;
                            return Selection::Collision;
                        }
                        let st = self.nodes[cur as usize].state.applied(self.edges[ei].action);
                        child = self.nodes.len() as u32;
                        self.nodes.push(Node::new(st));
                        self.edges[ei].child = child;
                    }
                    cur = child;
                    path.push(cur);
                }
            }
        }
    }

    /// PUCT choice at `node`. Same result as the plain two-loop version (kept in
    /// the tests as `best_edge_reference`), including tie-breaking towards the
    /// earliest edge, but child nodes are only looked up for searched moves.
    fn best_edge(&self, node: u32, cfg: &SearchConfig, is_root: bool) -> usize {
        let p = &self.nodes[node as usize];
        let start = p.edges_start as usize;
        let end = start + p.edges_len as usize;
        let parent_visits = (p.n + p.vl).max(1) as f32;
        let sqrt_n = parent_visits.sqrt();
        // Pass 1: searched children (score independent of FPU) and visited prior mass.
        let mut visited_mass = 0.0f32;
        let mut visited = [0u64; 4]; // edges (relative index) with n + vl > 0
        let mut best_v = usize::MAX;
        let mut best_v_score = f32::NEG_INFINITY;
        for (i, e) in self.edges[start..end].iter().enumerate() {
            if e.child != NO_CHILD {
                let c = &self.nodes[e.child as usize];
                let nv = c.n + c.vl;
                if nv > 0 {
                    visited_mass += e.prior();
                    visited[i >> 6] |= 1 << (i & 63);
                    let q = (c.w - c.vl as f32) / nv as f32;
                    let score = q + cfg.cpuct * e.prior() * sqrt_n / (1.0 + nv as f32);
                    if score > best_v_score {
                        best_v_score = score;
                        best_v = i;
                    }
                }
            }
        }
        // Pass 2: unsearched moves all share the FPU value.
        let red = if is_root { cfg.fpu_reduction_root } else { cfg.fpu_reduction };
        let fpu = p.q_to_move() - red * visited_mass.sqrt();
        let mut best_u = usize::MAX;
        let mut best_u_score = f32::NEG_INFINITY;
        let mut best_u_prior = 0u16;
        for (i, e) in self.edges[start..end].iter().enumerate() {
            if visited[i >> 6] >> (i & 63) & 1 != 0 {
                continue;
            }
            // Scores rise with the prior, so only a larger prior can win (ties keep the earliest).
            if best_u != usize::MAX && e.prior_q <= best_u_prior {
                continue;
            }
            let score = fpu + cfg.cpuct * e.prior() * sqrt_n / (1.0 + 0.0);
            if score > best_u_score {
                best_u_score = score;
                best_u = i;
                best_u_prior = e.prior_q;
            }
        }
        let pick = match (best_v, best_u) {
            (usize::MAX, u) => u,
            (v, usize::MAX) => v,
            (v, u) => {
                if best_u_score > best_v_score || (best_u_score == best_v_score && u < v) {
                    u
                } else {
                    v
                }
            }
        };
        start + if pick == usize::MAX { 0 } else { pick }
    }

    /// Add `value` (from the point of view of the player who moved into the
    /// leaf) along `path`, flipping sign at every level.
    fn backup(&mut self, path: &[u32], value: f32, remove_vl: bool) {
        let mut v = value;
        for &i in path.iter().rev() {
            let n = &mut self.nodes[i as usize];
            n.n += 1;
            n.w += v;
            if remove_vl {
                n.vl -= 1;
            }
            v = -v;
        }
    }

    /// Expand a pending leaf with the network output and back the value up.
    ///
    /// * `legal` are the leaf's legal actions in absolute coordinates.
    /// * `logits` is the 209-entry policy in the side-to-move frame.
    /// * `value` is the network value for the leaf's side to move.
    pub fn expand<R: Rng>(
        &mut self,
        node: u32,
        path: &[u32],
        legal: &[Action],
        logits: &[f32],
        value: f32,
        cfg: &SearchConfig,
        rng: &mut R,
    ) {
        let flip = self.nodes[node as usize].state.to_move == 1;
        if legal.is_empty() {
            // No legal move although nobody has won: score as a loss for the
            // side to move and make the node terminal.
            let n = &mut self.nodes[node as usize];
            n.status = Status::Terminal;
            self.backup(path, 1.0, true);
            return;
        }
        let inv_t = 1.0 / cfg.policy_temp.max(1e-3);
        let mut pri: Vec<f32> = legal
            .iter()
            .map(|&a| {
                let ca = if flip { flip_action(a) } else { a };
                logits[ca as usize] * inv_t
            })
            .collect();
        let m = pri.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for p in pri.iter_mut() {
            *p = (*p - m).exp();
            sum += *p;
        }
        for p in pri.iter_mut() {
            *p /= sum;
        }
        if node == 0 && cfg.add_noise && cfg.dirichlet_frac > 0.0 && legal.len() > 1 {
            let alpha = (cfg.dirichlet_alpha_total / legal.len() as f32).max(1e-3);
            let g = Gamma::new(alpha, 1.0).unwrap();
            let noise: Vec<f32> = (0..legal.len()).map(|_| g.sample(rng)).collect();
            let ns: f32 = noise.iter().sum::<f32>().max(1e-12);
            for (p, x) in pri.iter_mut().zip(noise) {
                *p = (1.0 - cfg.dirichlet_frac) * *p + cfg.dirichlet_frac * x / ns;
            }
        }
        if self.edges.try_reserve(legal.len()).is_err() {
            // Out of memory: keep the evaluation but do not grow the tree.
            self.full = true;
            self.nodes[node as usize].status = Status::Unexpanded;
            self.backup(path, -value, true);
            return;
        }
        let start = self.edges.len() as u32;
        for (&a, &p) in legal.iter().zip(pri.iter()) {
            // p is in [0, 1]: adding 0.5 and truncating rounds to nearest without a libm call.
            self.edges.push(Edge { child: NO_CHILD, action: a, prior_q: (p * 65535.0 + 0.5) as u16 });
        }
        let n = &mut self.nodes[node as usize];
        n.edges_start = start;
        n.edges_len = legal.len() as u16;
        n.status = Status::Expanded;
        n.net_value = value;
        self.backup(path, -value, true);
    }

    /// Undo the virtual loss of a selection that will not be evaluated.
    pub fn cancel(&mut self, node: u32, path: &[u32]) {
        self.nodes[node as usize].status = Status::Unexpanded;
        for &i in path {
            self.nodes[i as usize].vl -= 1;
        }
    }

    pub fn children(&self, node: u32) -> Vec<ChildInfo> {
        let p = &self.nodes[node as usize];
        let start = p.edges_start as usize;
        let end = start + p.edges_len as usize;
        self.edges[start..end]
            .iter()
            .map(|e| {
                let (visits, q) = if e.child != NO_CHILD {
                    let c = &self.nodes[e.child as usize];
                    (c.n, if c.n > 0 { c.w / c.n as f32 } else { 0.0 })
                } else {
                    (0, 0.0)
                };
                ChildInfo { action: e.action, visits, q, prior: e.prior() }
            })
            .collect()
    }

    /// Root children sorted by visits (then prior), best first.
    pub fn root_children_sorted(&self) -> Vec<ChildInfo> {
        let mut v = self.children(0);
        v.sort_by(|a, b| b.visits.cmp(&a.visits).then(b.prior.partial_cmp(&a.prior).unwrap()));
        v
    }

    /// Principal variation starting with `first` from the root.
    pub fn pv(&self, first: Action, max_len: usize) -> Vec<Action> {
        let mut out = vec![first];
        let root = &self.nodes[0];
        let start = root.edges_start as usize;
        let mut cur = match self.edges[start..start + root.edges_len as usize].iter().find(|e| e.action == first) {
            Some(e) if e.child != NO_CHILD => e.child,
            _ => return out,
        };
        while out.len() < max_len {
            let n = &self.nodes[cur as usize];
            if n.status != Status::Expanded {
                break;
            }
            let start = n.edges_start as usize;
            let best = self.edges[start..start + n.edges_len as usize]
                .iter()
                .filter(|e| e.child != NO_CHILD && self.nodes[e.child as usize].n > 0)
                .max_by_key(|e| self.nodes[e.child as usize].n);
            match best {
                Some(e) => {
                    out.push(e.action);
                    cur = e.child;
                }
                None => break,
            }
        }
        out
    }

    /// Maximum depth reached below the root (cheap approximation via PV length).
    pub fn depth(&self) -> usize {
        match self.root_children_sorted().first() {
            Some(c) if c.visits > 0 => self.pv(c.action, 200).len(),
            _ => 0,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.nodes.capacity() * std::mem::size_of::<Node>() + self.edges.capacity() * std::mem::size_of::<Edge>()
    }
}

#[cfg(test)]
impl Tree {
    /// The original PUCT loop, used to check `best_edge`.
    pub(crate) fn best_edge_reference(&self, node: u32, cfg: &SearchConfig, is_root: bool) -> usize {
        let p = &self.nodes[node as usize];
        let start = p.edges_start as usize;
        let end = start + p.edges_len as usize;
        let parent_visits = (p.n + p.vl).max(1) as f32;
        let sqrt_n = parent_visits.sqrt();
        let mut visited_mass = 0.0f32;
        for e in &self.edges[start..end] {
            if e.child != NO_CHILD {
                let c = &self.nodes[e.child as usize];
                if c.n + c.vl > 0 {
                    visited_mass += e.prior();
                }
            }
        }
        let red = if is_root { cfg.fpu_reduction_root } else { cfg.fpu_reduction };
        let fpu = p.q_to_move() - red * visited_mass.sqrt();
        let mut best = start;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in self.edges[start..end].iter().enumerate() {
            let (q, nv) = if e.child != NO_CHILD {
                let c = &self.nodes[e.child as usize];
                let nv = c.n + c.vl;
                if nv > 0 {
                    ((c.w - c.vl as f32) / nv as f32, nv)
                } else {
                    (fpu, 0)
                }
            } else {
                (fpu, 0)
            };
            let u = cfg.cpuct * e.prior() * sqrt_n / (1.0 + nv as f32);
            let score = q + u;
            if score > best_score {
                best_score = score;
                best = start + i;
            }
        }
        best
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    /// Evaluate leaves with a uniform policy and a "who is closer" value.
    fn heuristic_eval(st: &State) -> ([f32; NUM_ACTIONS], f32) {
        let me = st.to_move as usize;
        let d_me = st.distance(me) as f32;
        let d_op = st.distance(1 - me) as f32;
        let v = ((d_op - d_me + 0.5) * 0.3).tanh();
        ([0.0; NUM_ACTIONS], v)
    }

    fn run(tree: &mut Tree, cfg: &SearchConfig, visits: u32) {
        let mut rng = rand::rngs::SmallRng::seed_from_u64(1);
        while tree.root_visits() < visits {
            match tree.select(cfg) {
                Selection::Eval { node, path } => {
                    let st = tree.nodes[node as usize].state;
                    let legal = st.legal_vec();
                    let (l, v) = heuristic_eval(&st);
                    tree.expand(node, &path, &legal, &l, v, cfg, &mut rng);
                }
                Selection::Terminal => {}
                Selection::Collision => unreachable!(),
            }
        }
    }

    #[test]
    fn finds_immediate_win() {
        let mut st = State::new();
        st.pawn = [parse_square("c8").unwrap(), parse_square("g2").unwrap()];
        let mut tree = Tree::new(st);
        run(&mut tree, &SearchConfig::default(), 400);
        let best = tree.root_children_sorted()[0].action;
        assert_eq!(action_name(best, false), "c9");
    }

    #[test]
    fn blocks_opponent_win() {
        // Player 2 is one step from winning on e1 (from e2), player 1 is far away.
        // Player 1 must put a wall in front of e2.
        let mut st = State::new();
        st.pawn = [parse_square("a1").unwrap(), parse_square("e2").unwrap()];
        st.walls_left = [10, 0];
        let mut tree = Tree::new(st);
        run(&mut tree, &SearchConfig::default(), 3000);
        let best = action_name(tree.root_children_sorted()[0].action, false);
        assert!(best == "d1h" || best == "e1h", "got {best}");
    }

    #[test]
    fn best_edge_matches_reference() {
        use rand::Rng;
        let mut rng = rand::rngs::SmallRng::seed_from_u64(5);
        let mut checked = 0;
        for round in 0..40 {
            let mut cfg = SearchConfig::default();
            cfg.fpu_reduction = [0.0, 0.25, 0.5][round % 3];
            cfg.fpu_reduction_root = [0.0, 0.25][round % 2];
            let mut tree = Tree::new(State::new());
            // Random (non-uniform) priors and values; some selections left pending
            // so that virtual losses are in play.
            let mut pending = Vec::new();
            for step in 0..600 {
                match tree.select(&cfg) {
                    Selection::Eval { node, path } => {
                        if step % 7 == 3 && pending.len() < 8 {
                            pending.push((node, path));
                            continue;
                        }
                        let st = tree.nodes[node as usize].state;
                        let legal = st.legal_vec();
                        let logits: Vec<f32> = (0..NUM_ACTIONS).map(|_| rng.gen_range(-3.0..3.0)).collect();
                        let v = rng.gen_range(-1.0..1.0);
                        tree.expand(node, &path, &legal, &logits, v, &cfg, &mut rng);
                    }
                    _ => {}
                }
                for idx in 0..tree.nodes.len() as u32 {
                    if tree.nodes[idx as usize].status == Status::Expanded && rng.gen::<f32>() < 0.05 {
                        assert_eq!(
                            tree.best_edge(idx, &cfg, idx == 0),
                            tree.best_edge_reference(idx, &cfg, idx == 0)
                        );
                        checked += 1;
                    }
                }
            }
            for (node, path) in pending {
                tree.cancel(node, &path);
            }
        }
        assert!(checked > 1000, "{checked}");
    }

    #[test]
    fn reroot_keeps_subtree_statistics() {
        let cfg = SearchConfig::default();
        let mut tree = Tree::new(State::new());
        run(&mut tree, &cfg, 2000);
        let best = tree.root_children_sorted()[0].clone();
        let pv_before = tree.pv(best.action, 6);
        // Second move of the principal variation, for checking the subtree survives.
        assert!(tree.reroot(best.action));
        assert_eq!(tree.root_visits(), best.visits);
        assert_eq!(tree.root().state, State::new().applied(best.action));
        assert!(tree.nodes.iter().all(|n| n.vl == 0));
        if pv_before.len() > 1 {
            let reply = tree.root_children_sorted()[0].action;
            assert_eq!(reply, pv_before[1]);
        }
        // Keep searching from the re-rooted tree: visits keep accumulating.
        run(&mut tree, &cfg, best.visits + 500);
        assert!(tree.root_visits() >= best.visits + 500);
        // Every edge points inside the arrays and every child's state follows from its parent.
        for (i, n) in tree.nodes.iter().enumerate() {
            if n.status == Status::Expanded {
                let es = n.edges_start as usize;
                for e in &tree.edges[es..es + n.edges_len as usize] {
                    if e.child != NO_CHILD {
                        assert!((e.child as usize) < tree.nodes.len() && e.child as usize != i);
                        assert_eq!(tree.nodes[e.child as usize].state, n.state.applied(e.action));
                    }
                }
            }
        }
    }

    #[test]
    fn find_path_two_plies() {
        let cfg = SearchConfig::default();
        let mut tree = Tree::new(State::new());
        run(&mut tree, &cfg, 3000);
        let a = tree.root_children_sorted()[0].action;
        let mut tree2_target = State::new().applied(a);
        // pick the reply with the most visits
        let child_idx = {
            let r = &tree.nodes[0];
            let es = r.edges_start as usize;
            tree.edges[es..es + r.edges_len as usize].iter().find(|e| e.action == a).unwrap().child
        };
        let c = &tree.nodes[child_idx as usize];
        let es = c.edges_start as usize;
        let reply = tree.edges[es..es + c.edges_len as usize]
            .iter()
            .filter(|e| e.child != NO_CHILD)
            .max_by_key(|e| tree.nodes[e.child as usize].n)
            .unwrap()
            .action;
        tree2_target.apply(reply);
        tree2_target.ply = 999; // the move counter must not matter
        assert_eq!(tree.find_path(&tree2_target, 2), Some(vec![a, reply]));
        assert_eq!(tree.find_path(&tree2_target, 1), None);
        let mut far = State::new();
        far.pawn[0] = parse_square("a5").unwrap();
        assert_eq!(tree.find_path(&far, 2), None);
    }

    #[test]
    fn virtual_loss_spreads_batch() {
        let cfg = SearchConfig::default();
        let mut tree = Tree::new(State::new());
        let mut rng = rand::rngs::SmallRng::seed_from_u64(1);
        // expand root
        if let Selection::Eval { node, path } = tree.select(&cfg) {
            let legal = tree.nodes[0].state.legal_vec();
            tree.expand(node, &path, &legal, &[0.0; NUM_ACTIONS], 0.0, &cfg, &mut rng);
        }
        let mut leaves = Vec::new();
        for _ in 0..16 {
            match tree.select(&cfg) {
                Selection::Eval { node, path } => leaves.push((node, path)),
                _ => break,
            }
        }
        assert_eq!(leaves.len(), 16);
        let mut nodes: Vec<u32> = leaves.iter().map(|l| l.0).collect();
        nodes.sort();
        nodes.dedup();
        assert_eq!(nodes.len(), 16);
        for (node, path) in leaves {
            tree.cancel(node, &path);
        }
        assert_eq!(tree.nodes[0].vl, 0);
    }
}
