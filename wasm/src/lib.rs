//! Browser bindings: game state + batched MCTS. The network runs in JavaScript
//! (onnxruntime-web); this module hands out leaf positions and takes back
//! the network's policy logits and values, exactly like the Python engine.

use qzero_core::game::{self, State};
use qzero_core::mcts::SearchConfig;
use qzero_core::selfplay::Searcher;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Engine {
    state: State,
    searcher: Searcher,
}

fn err<E: std::fmt::Display>(e: E) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[wasm_bindgen]
impl Engine {
    #[wasm_bindgen(constructor)]
    pub fn new(seed: u32) -> Engine {
        Engine { state: State::new(), searcher: Searcher::new(SearchConfig::default(), seed as u64) }
    }

    pub fn num_planes() -> usize {
        game::NUM_PLANES
    }

    pub fn num_actions() -> usize {
        game::NUM_ACTIONS
    }

    /// Set the position from a quoridor-ai.com style string.
    pub fn set_position(&mut self, position: &str, glendenning: bool) -> Result<(), JsValue> {
        self.state = State::from_position(position, glendenning).map_err(err)?;
        Ok(())
    }

    pub fn position(&self, glendenning: bool) -> String {
        self.state.to_position(glendenning)
    }

    /// Play a move such as "e2" or "e3h"; errors if it is illegal.
    pub fn play(&mut self, mv: &str, glendenning: bool) -> Result<(), JsValue> {
        let a = game::parse_action(mv, glendenning).map_err(err)?;
        if !self.state.is_legal(a) {
            return Err(JsValue::from_str(&format!("illegal move {mv}")));
        }
        self.state.apply(a);
        Ok(())
    }

    /// Legal moves, space separated.
    pub fn legal_moves(&self, glendenning: bool) -> String {
        self.state.legal_vec().into_iter().map(|a| game::action_name(a, glendenning)).collect::<Vec<_>>().join(" ")
    }

    /// 0 or 1 if a player has won, -1 otherwise.
    pub fn winner(&self) -> i32 {
        self.state.winner().map(|w| w as i32).unwrap_or(-1)
    }

    pub fn to_move(&self) -> u8 {
        self.state.to_move
    }

    // ---------------------------------------------------------------- search

    pub fn set_search_params(&mut self, cpuct: f32, fpu_reduction: f32, policy_temp: f32) {
        self.searcher.cfg.cpuct = cpuct;
        self.searcher.cfg.fpu_reduction = fpu_reduction;
        self.searcher.cfg.policy_temp = policy_temp;
    }

    /// Start searching the current position. The part of the previous search
    /// tree that leads to it (same position, or up to two moves later) is kept.
    /// Returns the number of visits carried over.
    pub fn start_search(&mut self) -> u32 {
        self.searcher.set_position(self.state)
    }

    /// Forget the search tree.
    pub fn clear_tree(&mut self) {
        self.searcher.set_position_reuse(self.state, false);
    }

    /// Stop growing the tree beyond this many megabytes (0 = no limit).
    pub fn set_memory_limit_mb(&mut self, mb: u32) {
        self.searcher.set_memory_limit(mb as usize * 1024 * 1024);
    }

    /// True when the search cannot grow further (memory limit or allocation failure).
    pub fn is_full(&self) -> bool {
        self.searcher.is_full()
    }

    pub fn memory_mb(&self) -> f64 {
        self.searcher.tree.memory_bytes() as f64 / (1024.0 * 1024.0)
    }

    /// Collect up to `max_leaves` positions to evaluate; returns their input planes
    /// (count * NUM_PLANES * 81 floats, count = length / (NUM_PLANES * 81)).
    pub fn prepare(&mut self, max_leaves: usize) -> Vec<f32> {
        self.searcher.prepare(max_leaves.max(1))
    }

    /// Feed back policy logits (count * 209) and values (count) for the oldest
    /// outstanding batch (several batches may be prepared before applying).
    pub fn apply(&mut self, logits: &[f32], values: &[f32]) -> Result<(), JsValue> {
        self.searcher.apply(logits, values).map_err(err)
    }

    /// Leaves handed out by prepare() and not yet applied (all batches).
    pub fn pending(&self) -> usize {
        self.searcher.pending()
    }

    pub fn visits(&self) -> u32 {
        self.searcher.tree.root_visits()
    }

    pub fn depth(&self) -> usize {
        self.searcher.tree.depth()
    }

    /// Value of the most visited move for the side to move, in [-1, 1].
    pub fn best_value(&self) -> f32 {
        match self.searcher.tree.root_children_sorted().first() {
            Some(c) if c.visits > 0 => c.q,
            _ => self.searcher.tree.root().q_to_move(),
        }
    }

    /// Top moves as JSON: [{"move","visits","q","prior","pv":[...]}, ...]
    pub fn top_moves(&self, k: usize, glendenning: bool, pv_len: usize) -> String {
        let mut out = String::from("[");
        for (i, c) in self.searcher.tree.root_children_sorted().into_iter().take(k).enumerate() {
            if i > 0 {
                out.push(',');
            }
            let pv: Vec<String> = self
                .searcher
                .tree
                .pv(c.action, pv_len)
                .into_iter()
                .map(|a| format!("\"{}\"", game::action_name(a, glendenning)))
                .collect();
            out.push_str(&format!(
                "{{\"move\":\"{}\",\"visits\":{},\"q\":{:.5},\"prior\":{:.5},\"pv\":[{}]}}",
                game::action_name(c.action, glendenning),
                c.visits,
                c.q,
                c.prior,
                pv.join(",")
            ));
        }
        out.push(']');
        out
    }

    pub fn best_move(&self, glendenning: bool) -> Option<String> {
        self.searcher.tree.root_children_sorted().first().map(|c| game::action_name(c.action, glendenning))
    }
}
