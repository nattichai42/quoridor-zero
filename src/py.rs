//! Python bindings (pyo3 + numpy).

use crate::baseline;
use crate::game::{self, Action, State, NUM_ACTIONS, NUM_PLANES, NSQ};
use crate::mcts::SearchConfig;
use crate::selfplay::{SelfPlay, SelfPlayConfig, Searcher, FEAT_LEN};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::SeedableRng;

/// Version of the interface between this compiled module and the Python package.
pub const CORE_API: u32 = 5;

fn verr<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn planes<'py>(py: Python<'py>, v: Vec<f32>) -> PyResult<Bound<'py, PyAny>> {
    let n = v.len() / FEAT_LEN;
    Ok(v.into_pyarray(py).reshape([n, NUM_PLANES, 9, 9])?.into_any())
}

fn extract_action(st: &State, action: &Bound<'_, PyAny>, glendenning: bool) -> PyResult<Action> {
    if let Ok(a) = action.extract::<u16>() {
        if (a as usize) < NUM_ACTIONS {
            return Ok(a);
        }
        return Err(PyValueError::new_err(format!("action index {a} out of range")));
    }
    let s: String = action.extract()?;
    let _ = st;
    game::parse_action(&s, glendenning).map_err(verr)
}

#[pyclass(name = "State", module = "qzero._core")]
#[derive(Clone)]
pub struct PyState {
    pub inner: State,
}

#[pymethods]
impl PyState {
    #[new]
    fn new() -> Self {
        PyState { inner: State::new() }
    }

    /// Parse a quoridor-ai.com style position: "<h walls> / <v walls> / <p1> <p2> / <w1> <w2> / <1|2>".
    #[staticmethod]
    #[pyo3(signature = (position, glendenning = false))]
    fn from_position(position: &str, glendenning: bool) -> PyResult<Self> {
        Ok(PyState { inner: State::from_position(position, glendenning).map_err(verr)? })
    }

    #[pyo3(signature = (glendenning = false))]
    fn to_position(&self, glendenning: bool) -> String {
        self.inner.to_position(glendenning)
    }

    fn legal_actions(&self) -> Vec<u16> {
        self.inner.legal_vec()
    }

    #[pyo3(signature = (glendenning = false))]
    fn legal_moves(&self, glendenning: bool) -> Vec<String> {
        self.inner.legal_vec().into_iter().map(|a| game::action_name(a, glendenning)).collect()
    }

    /// Play a move given as an action index or a string like "e2" / "e3h".
    /// Raises ValueError if it is illegal.
    #[pyo3(signature = (action, glendenning = false))]
    fn play(&mut self, action: &Bound<'_, PyAny>, glendenning: bool) -> PyResult<()> {
        let a = extract_action(&self.inner, action, glendenning)?;
        if !self.inner.is_legal(a) {
            return Err(PyValueError::new_err(format!(
                "illegal move {} in position {}",
                game::action_name(a, glendenning),
                self.inner.to_position(glendenning)
            )));
        }
        self.inner.apply(a);
        Ok(())
    }

    fn is_legal(&self, action: u16) -> bool {
        self.inner.is_legal(action)
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    #[getter]
    fn winner(&self) -> Option<u8> {
        self.inner.winner()
    }

    /// 0 for player 1 (starts on e1), 1 for player 2.
    #[getter]
    fn to_move(&self) -> u8 {
        self.inner.to_move
    }

    #[getter]
    fn ply(&self) -> u16 {
        self.inner.ply
    }

    #[getter]
    fn pawns(&self) -> (String, String) {
        (game::square_name(self.inner.pawn[0]), game::square_name(self.inner.pawn[1]))
    }

    #[getter]
    fn walls_left(&self) -> (u8, u8) {
        (self.inner.walls_left[0], self.inner.walls_left[1])
    }

    /// Shortest path length to goal for player 0 or 1 (255 if blocked).
    fn distance(&self, player: usize) -> PyResult<u8> {
        if player > 1 {
            return Err(PyValueError::new_err("player must be 0 or 1"));
        }
        Ok(self.inner.distance(player))
    }

    /// Network input planes, shape (NUM_PLANES, 9, 9), from the side to move.
    fn encode<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut v = vec![0.0f32; FEAT_LEN];
        let mut legal = Vec::new();
        self.inner.encode(&mut v, &mut legal);
        Ok(v.into_pyarray(py).reshape([NUM_PLANES, 9, 9])?.into_any())
    }

    /// Static evaluation of the alpha-beta baseline for the side to move.
    fn heuristic_eval(&self) -> f32 {
        baseline::evaluate(&self.inner)
    }

    /// Move chosen by the alpha-beta baseline.
    #[pyo3(signature = (depth = 1, noise = 0.01, seed = 0))]
    fn heuristic_move(&self, depth: u32, noise: f32, seed: u64) -> Option<u16> {
        let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
        baseline::best_move(&self.inner, depth, noise, &mut rng)
    }

    fn pretty(&self) -> String {
        self.inner.pretty()
    }

    fn __repr__(&self) -> String {
        format!("State('{}')", self.inner.to_position(false))
    }

    fn __str__(&self) -> String {
        self.inner.pretty()
    }

    fn __eq__(&self, other: &PyState) -> bool {
        self.inner == other.inner
    }
}

#[pyfunction]
#[pyo3(signature = (action, glendenning = false))]
fn action_name(action: u16, glendenning: bool) -> PyResult<String> {
    if action as usize >= NUM_ACTIONS {
        return Err(PyValueError::new_err("action out of range"));
    }
    Ok(game::action_name(action, glendenning))
}

#[pyfunction]
#[pyo3(signature = (name, glendenning = false))]
fn parse_action(name: &str, glendenning: bool) -> PyResult<u16> {
    game::parse_action(name, glendenning).map_err(verr)
}

#[pyfunction]
fn flip_action(action: u16) -> u16 {
    game::flip_action(action)
}

#[pyfunction]
fn mirror_action(action: u16) -> u16 {
    game::mirror_action(action)
}

fn search_config(cpuct: f32, fpu_reduction: f32, fpu_reduction_root: f32, policy_temp: f32) -> SearchConfig {
    SearchConfig { cpuct, fpu_reduction, fpu_reduction_root, policy_temp, ..Default::default() }
}

#[pyclass(name = "SelfPlay", module = "qzero._core")]
pub struct PySelfPlay {
    inner: SelfPlay,
}

#[pymethods]
impl PySelfPlay {
    #[new]
    #[pyo3(signature = (
        num_games, full_visits = 400, fast_visits = 80, full_prob = 0.25, temp_plies = 8,
        temperature = 1.0, max_plies = 200, adjudicate = true, leaves_per_game = 1, cpuct = 1.8,
        fpu_reduction = 0.25, fpu_reduction_root = 0.0, policy_temp = 1.0,
        dirichlet_alpha_total = 10.0, dirichlet_frac = 0.25, forced_playouts_k = 2.0,
        prune_policy = true, seed = 0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_games: usize,
        full_visits: u32,
        fast_visits: u32,
        full_prob: f32,
        temp_plies: u16,
        temperature: f32,
        max_plies: u16,
        adjudicate: bool,
        leaves_per_game: usize,
        cpuct: f32,
        fpu_reduction: f32,
        fpu_reduction_root: f32,
        policy_temp: f32,
        dirichlet_alpha_total: f32,
        dirichlet_frac: f32,
        forced_playouts_k: f32,
        prune_policy: bool,
        seed: u64,
    ) -> PyResult<Self> {
        if num_games == 0 || leaves_per_game == 0 {
            return Err(PyValueError::new_err("num_games and leaves_per_game must be > 0"));
        }
        let mut search = search_config(cpuct, fpu_reduction, fpu_reduction_root, policy_temp);
        search.dirichlet_alpha_total = dirichlet_alpha_total;
        search.dirichlet_frac = dirichlet_frac;
        let cfg = SelfPlayConfig {
            search,
            full_visits,
            fast_visits,
            full_prob,
            temp_plies,
            temperature,
            max_plies,
            adjudicate,
            leaves_per_game,
            forced_playouts_k,
            prune_policy,
            seed,
        };
        Ok(PySelfPlay { inner: SelfPlay::new(num_games, cfg) })
    }

    /// Advance all games to their next leaves; returns input planes (n, C, 9, 9).
    fn prepare<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = &mut self.inner;
        let v = py.allow_threads(|| inner.prepare());
        planes(py, v)
    }

    /// Feed back policy logits (n, 209) and values (n,) for the last batch.
    fn apply(&mut self, py: Python<'_>, logits: PyReadonlyArray2<f32>, values: PyReadonlyArray1<f32>) -> PyResult<()> {
        let l = logits.as_slice().map_err(|_| PyValueError::new_err("logits must be C-contiguous float32"))?;
        let v = values.as_slice().map_err(|_| PyValueError::new_err("values must be contiguous float32"))?;
        let inner = &mut self.inner;
        py.allow_threads(|| inner.apply(l, v)).map_err(PyRuntimeError::new_err)
    }

    /// Finished training samples: (planes (n,C,9,9), policy (n,209), z (n,), q (n,),
    /// moves_left (n,), margin (n,)).
    #[allow(clippy::type_complexity)]
    fn take_samples<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let samples = self.inner.take_samples();
        let n = samples.len();
        let mut f = Vec::with_capacity(n * FEAT_LEN);
        let mut p = Vec::with_capacity(n * NUM_ACTIONS);
        let (mut z, mut q, mut ml, mut mg) =
            (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for s in samples {
            f.extend_from_slice(&s.features);
            p.extend_from_slice(&s.policy);
            z.push(s.z);
            q.push(s.q);
            ml.push(s.moves_left);
            mg.push(s.margin);
        }
        Ok(vec![
            f.into_pyarray(py).reshape([n, NUM_PLANES, 9, 9])?.into_any(),
            p.into_pyarray(py).reshape([n, NUM_ACTIONS])?.into_any(),
            PyArray1::from_vec(py, z).into_any(),
            PyArray1::from_vec(py, q).into_any(),
            PyArray1::from_vec(py, ml).into_any(),
            PyArray1::from_vec(py, mg).into_any(),
        ])
    }

    /// Finished games: list of (winner or None, plies, adjudicated).
    fn take_results(&mut self) -> Vec<(Option<u8>, u16, bool)> {
        self.inner.take_results().into_iter().map(|r| (r.winner, r.plies, r.adjudicated)).collect()
    }

    #[getter]
    fn num_games(&self) -> usize {
        self.inner.num_games()
    }
}

#[pyclass(name = "Searcher", module = "qzero._core")]
pub struct PySearcher {
    inner: Searcher,
}

#[pymethods]
impl PySearcher {
    #[new]
    #[pyo3(signature = (cpuct = 1.8, fpu_reduction = 0.25, fpu_reduction_root = 0.0, policy_temp = 1.0, seed = 0))]
    fn new(cpuct: f32, fpu_reduction: f32, fpu_reduction_root: f32, policy_temp: f32, seed: u64) -> Self {
        PySearcher { inner: Searcher::new(search_config(cpuct, fpu_reduction, fpu_reduction_root, policy_temp), seed) }
    }

    /// Search from `state`, keeping the explored part of the tree when `state` is the
    /// current root or up to two moves below it. Returns the visits carried over.
    #[pyo3(signature = (state, reuse = true))]
    fn set_position(&mut self, state: &PyState, reuse: bool) -> u32 {
        self.inner.set_position_reuse(state.inner, reuse)
    }

    /// Stop growing the tree beyond this many bytes (0 = no limit).
    fn set_memory_limit(&mut self, bytes: usize) {
        self.inner.set_memory_limit(bytes);
    }

    /// True when the tree cannot grow any more (memory limit reached).
    #[getter]
    fn full(&self) -> bool {
        self.inner.is_full()
    }

    fn position(&self) -> PyState {
        PyState { inner: self.inner.tree.root().state }
    }

    fn prepare<'py>(&mut self, py: Python<'py>, max_leaves: usize) -> PyResult<Bound<'py, PyAny>> {
        let inner = &mut self.inner;
        let v = py.allow_threads(|| inner.prepare(max_leaves.max(1)));
        planes(py, v)
    }

    fn apply(&mut self, py: Python<'_>, logits: PyReadonlyArray2<f32>, values: PyReadonlyArray1<f32>) -> PyResult<()> {
        let l = logits.as_slice().map_err(|_| PyValueError::new_err("logits must be C-contiguous float32"))?;
        let v = values.as_slice().map_err(|_| PyValueError::new_err("values must be contiguous float32"))?;
        let inner = &mut self.inner;
        py.allow_threads(|| inner.apply(l, v)).map_err(PyRuntimeError::new_err)
    }

    #[getter]
    fn visits(&self) -> u32 {
        self.inner.tree.root_visits()
    }

    /// Leaves handed out by prepare() and not yet applied.
    #[getter]
    fn pending(&self) -> usize {
        self.inner.pending()
    }

    /// Batches prepared but not yet applied (results must be applied oldest first).
    #[getter]
    fn batches_in_flight(&self) -> usize {
        self.inner.batches_in_flight()
    }

    /// Search value of the root for the side to move, in [-1, 1].
    #[getter]
    fn value(&self) -> f32 {
        self.inner.tree.root().q_to_move()
    }

    #[getter]
    fn depth(&self) -> usize {
        self.inner.tree.depth()
    }

    #[getter]
    fn memory_bytes(&self) -> usize {
        self.inner.tree.memory_bytes()
    }

    /// Best `k` root moves as dicts: move, action, visits, q (for the mover), prior, pv.
    #[pyo3(signature = (k = 5, glendenning = false, pv_len = 12))]
    fn top_moves<'py>(&self, py: Python<'py>, k: usize, glendenning: bool, pv_len: usize) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for c in self.inner.tree.root_children_sorted().into_iter().take(k) {
            let d = PyDict::new(py);
            d.set_item("move", game::action_name(c.action, glendenning))?;
            d.set_item("action", c.action)?;
            d.set_item("visits", c.visits)?;
            d.set_item("q", c.q)?;
            d.set_item("prior", c.prior)?;
            let pv: Vec<String> =
                self.inner.tree.pv(c.action, pv_len).into_iter().map(|a| game::action_name(a, glendenning)).collect();
            d.set_item("pv", pv)?;
            out.append(d)?;
        }
        Ok(out)
    }

    fn best_action(&self) -> Option<u16> {
        self.inner.tree.root_children_sorted().first().map(|c| c.action)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Bumped whenever the Python code needs something new from this module.
    m.add("CORE_API", CORE_API)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("NUM_PLANES", NUM_PLANES)?;
    m.add("NUM_SQUARES", NSQ)?;
    m.add_class::<PyState>()?;
    m.add_class::<PySelfPlay>()?;
    m.add_class::<PySearcher>()?;
    m.add_function(wrap_pyfunction!(action_name, m)?)?;
    m.add_function(wrap_pyfunction!(parse_action, m)?)?;
    m.add_function(wrap_pyfunction!(flip_action, m)?)?;
    m.add_function(wrap_pyfunction!(mirror_action, m)?)?;
    Ok(())
}
