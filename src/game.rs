//! Quoridor rules for the standard 9x9 board, 2 players, 10 walls each.
//!
//! Coordinates
//! -----------
//! * Squares are indexed `r * 9 + c` where `r` is the rank minus one (rank 1 is
//!   row 0) and `c` is the file (`a` = 0 ... `i` = 8).
//! * Player 0 ("player 1" on quoridor-ai.com) starts on e1 and must reach rank 9.
//!   Player 1 starts on e9 and must reach rank 1. Player 0 moves first.
//! * Walls live on an 8x8 grid of slots, indexed `r * 8 + c`.
//!   - Horizontal slot (r, c) lies between rows r and r+1 and spans files c and c+1.
//!   - Vertical slot (r, c) lies between files c and c+1 and spans rows r and r+1.
//!   This matches the "official" notation used by quoridor-ai.com, where a wall
//!   is named after its lower-left square, e.g. `e3h` = horizontal slot (2, 4).
//!   Glendenning notation (used by the Ishtar engine) is the same with the rank
//!   shifted up by one (`e4h`).
//!
//! Actions
//! -------
//! An action is a `u16` in `0..NUM_ACTIONS`:
//! * `0..81`    pawn moves, encoded as the destination square;
//! * `81..145`  horizontal walls (slot index + 81);
//! * `145..209` vertical walls (slot index + 145).

pub const N: usize = 9;
pub const NSQ: usize = N * N;
pub const NSLOT: usize = 64;
pub const H_OFFSET: u16 = NSQ as u16;
pub const V_OFFSET: u16 = (NSQ + NSLOT) as u16;
pub const NUM_ACTIONS: usize = NSQ + 2 * NSLOT;
pub const WALLS_PER_PLAYER: u8 = 10;

pub type Action = u16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Pawn(u8),
    HWall(u8),
    VWall(u8),
}

#[inline]
pub fn kind(a: Action) -> Kind {
    if a < H_OFFSET {
        Kind::Pawn(a as u8)
    } else if a < V_OFFSET {
        Kind::HWall((a - H_OFFSET) as u8)
    } else {
        Kind::VWall((a - V_OFFSET) as u8)
    }
}

/// Map an action to the board seen from the other side (ranks reversed).
/// Used to present every position to the network from the side to move.
#[inline]
pub fn flip_action(a: Action) -> Action {
    match kind(a) {
        Kind::Pawn(s) => {
            let (r, c) = (s / 9, s % 9);
            ((8 - r) * 9 + c) as Action
        }
        Kind::HWall(s) => H_OFFSET + ((7 - s / 8) * 8 + s % 8) as Action,
        Kind::VWall(s) => V_OFFSET + ((7 - s / 8) * 8 + s % 8) as Action,
    }
}

/// Map an action to the left-right mirrored board (files reversed).
#[inline]
pub fn mirror_action(a: Action) -> Action {
    match kind(a) {
        Kind::Pawn(s) => {
            let (r, c) = (s / 9, s % 9);
            (r * 9 + (8 - c)) as Action
        }
        Kind::HWall(s) => H_OFFSET + ((s / 8) * 8 + (7 - s % 8)) as Action,
        Kind::VWall(s) => V_OFFSET + ((s / 8) * 8 + (7 - s % 8)) as Action,
    }
}

/// Directions: up (towards rank 9), down, right (towards file i), left.
pub const UP: usize = 0;
pub const DOWN: usize = 1;
pub const RIGHT: usize = 2;
pub const LEFT: usize = 3;
const PERP: [[usize; 2]; 4] = [[LEFT, RIGHT], [LEFT, RIGHT], [UP, DOWN], [UP, DOWN]];

pub const UNREACHABLE: u8 = u8::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct State {
    pub pawn: [u8; 2],
    pub walls_left: [u8; 2],
    pub hwalls: u64,
    pub vwalls: u64,
    pub to_move: u8,
    pub ply: u16,
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

impl State {
    pub fn new() -> Self {
        State {
            pawn: [4, 8 * 9 + 4],
            walls_left: [WALLS_PER_PLAYER; 2],
            hwalls: 0,
            vwalls: 0,
            to_move: 0,
            ply: 0,
        }
    }

    #[inline]
    pub fn goal_row(player: usize) -> usize {
        if player == 0 {
            8
        } else {
            0
        }
    }

    #[inline]
    fn h(&self, r: usize, c: usize) -> bool {
        (self.hwalls >> (r * 8 + c)) & 1 != 0
    }

    #[inline]
    fn v(&self, r: usize, c: usize) -> bool {
        (self.vwalls >> (r * 8 + c)) & 1 != 0
    }

    /// Is the edge between (r, c) and (r+1, c) blocked? Requires r < 8.
    #[inline]
    fn blocked_vertical_edge(&self, r: usize, c: usize) -> bool {
        (c < 8 && self.h(r, c)) || (c > 0 && self.h(r, c - 1))
    }

    /// Is the edge between (r, c) and (r, c+1) blocked? Requires c < 8.
    #[inline]
    fn blocked_horizontal_edge(&self, r: usize, c: usize) -> bool {
        (r < 8 && self.v(r, c)) || (r > 0 && self.v(r - 1, c))
    }

    /// The square reached by one step from `sq` in direction `d`, ignoring pawns.
    #[inline]
    pub fn step(&self, sq: u8, d: usize) -> Option<u8> {
        let (r, c) = ((sq / 9) as usize, (sq % 9) as usize);
        match d {
            UP if r < 8 && !self.blocked_vertical_edge(r, c) => Some(sq + 9),
            DOWN if r > 0 && !self.blocked_vertical_edge(r - 1, c) => Some(sq - 9),
            RIGHT if c < 8 && !self.blocked_horizontal_edge(r, c) => Some(sq + 1),
            LEFT if c > 0 && !self.blocked_horizontal_edge(r, c - 1) => Some(sq - 1),
            _ => None,
        }
    }

    pub fn winner(&self) -> Option<u8> {
        if (self.pawn[0] / 9) as usize == Self::goal_row(0) {
            Some(0)
        } else if (self.pawn[1] / 9) as usize == Self::goal_row(1) {
            Some(1)
        } else {
            None
        }
    }

    /// Open edges of every square for the current walls (bitboards).
    #[inline]
    pub fn open(&self) -> Open {
        Open::from_walls(self.hwalls, self.vwalls)
    }

    /// Distance (in steps, ignoring pawns) from every square to `player`'s goal row.
    pub fn distance_map(&self, player: usize) -> [u8; NSQ] {
        self.open().distance_map(goal_mask(player))
    }

    /// Shortest distance from `player`'s pawn to their goal row (UNREACHABLE if none).
    pub fn distance(&self, player: usize) -> u8 {
        self.open().distance(1u128 << self.pawn[player], goal_mask(player))
    }

    /// Wall slots that would cut at least one edge of one shortest path of
    /// `player`. A wall outside this set can never disconnect that player.
    fn path_danger(&self, player: usize, dist: &[u8; NSQ]) -> (u64, u64) {
        let (mut hmask, mut vmask) = (0u64, 0u64);
        let mut s = self.pawn[player];
        if dist[s as usize] == UNREACHABLE {
            return (!0, !0);
        }
        while dist[s as usize] > 0 {
            let want = dist[s as usize] - 1;
            let mut next = None;
            for dir in 0..4 {
                if let Some(n) = self.step(s, dir) {
                    if dist[n as usize] == want {
                        next = Some((n, dir));
                        break;
                    }
                }
            }
            let (n, dir) = next.expect("distance map is consistent");
            let (r, c) = ((s / 9) as usize, (s % 9) as usize);
            match dir {
                UP | DOWN => {
                    let er = if dir == UP { r } else { r - 1 };
                    if c < 8 {
                        hmask |= 1 << (er * 8 + c);
                    }
                    if c > 0 {
                        hmask |= 1 << (er * 8 + c - 1);
                    }
                }
                _ => {
                    let ec = if dir == RIGHT { c } else { c - 1 };
                    if r < 8 {
                        vmask |= 1 << (r * 8 + ec);
                    }
                    if r > 0 {
                        vmask |= 1 << ((r - 1) * 8 + ec);
                    }
                }
            }
            s = n;
        }
        (hmask, vmask)
    }

    /// Does a horizontal wall at `slot` overlap or cross an existing wall?
    /// (Reference for `fitting_slots`, used by the tests.)
    #[cfg(test)]
    fn h_fits(&self, slot: usize) -> bool {
        let (r, c) = (slot / 8, slot % 8);
        !(self.h(r, c) || (c > 0 && self.h(r, c - 1)) || (c < 7 && self.h(r, c + 1)) || self.v(r, c))
    }

    #[cfg(test)]
    fn v_fits(&self, slot: usize) -> bool {
        let (r, c) = (slot / 8, slot % 8);
        !(self.v(r, c) || (r > 0 && self.v(r - 1, c)) || (r < 7 && self.v(r + 1, c)) || self.h(r, c))
    }

    /// Slots where a new wall would not overlap or cross an existing one.
    #[inline]
    fn fitting_slots(&self) -> (u64, u64) {
        let (h, v) = (self.hwalls, self.vwalls);
        const NOT_COL0: u64 = !0x0101_0101_0101_0101;
        const NOT_COL7: u64 = !0x8080_8080_8080_8080;
        // Horizontal slot (r,c) is blocked by h(r,c), h(r,c-1), h(r,c+1) and v(r,c).
        let h_bad = h | ((h << 1) & NOT_COL0) | ((h >> 1) & NOT_COL7) | v;
        // Vertical slot (r,c) is blocked by v(r,c), v(r-1,c), v(r+1,c) and h(r,c).
        let v_bad = v | (v << 8) | (v >> 8) | h;
        (!h_bad, !v_bad)
    }

    /// Bitmasks of legal horizontal and vertical wall slots for the side to move
    /// (ignores whether the player still has walls).
    pub fn legal_wall_masks(&self) -> (u64, u64) {
        let open = self.open();
        let d0 = open.distance_map(goal_mask(0));
        let d1 = open.distance_map(goal_mask(1));
        self.legal_wall_masks_with(&open, &d0, &d1)
    }

    /// `legal_wall_masks` given precomputed open edges and both players' distance maps.
    ///
    /// A wall is legal if it fits and leaves both players a path. Exact path
    /// checks are only needed for walls that (a) cut an edge of a shortest path
    /// of that player and (b) touch existing walls or the board edge in at least
    /// two points: a wall touching the existing barriers in fewer points cannot
    /// close a loop, so it cannot cut any region off.
    pub fn legal_wall_masks_with(&self, open: &Open, d0: &[u8; NSQ], d1: &[u8; NSQ]) -> (u64, u64) {
        let (hfit, vfit) = self.fitting_slots();
        let (h0, v0) = self.path_danger(0, d0);
        let (h1, v1) = self.path_danger(1, d1);
        let (hmay, vmay) = self.may_close_loop();
        let mut hm = hfit;
        let mut vm = vfit;
        let pawn0 = 1u128 << self.pawn[0];
        let pawn1 = 1u128 << self.pawn[1];
        let (g0, g1) = (goal_mask(0), goal_mask(1));
        let mut check = hfit & hmay & (h0 | h1);
        while check != 0 {
            let slot = check.trailing_zeros() as usize;
            check &= check - 1;
            let o = open.with_hwall(slot);
            let bit = 1u64 << slot;
            if (h0 & bit != 0 && !o.reaches(pawn0, g0)) || (h1 & bit != 0 && !o.reaches(pawn1, g1)) {
                hm &= !bit;
            }
        }
        let mut check = vfit & vmay & (v0 | v1);
        while check != 0 {
            let slot = check.trailing_zeros() as usize;
            check &= check - 1;
            let o = open.with_vwall(slot);
            let bit = 1u64 << slot;
            if (v0 & bit != 0 && !o.reaches(pawn0, g0)) || (v1 & bit != 0 && !o.reaches(pawn1, g1)) {
                vm &= !bit;
            }
        }
        (hm, vm)
    }

    /// Slots whose wall would touch existing walls or the board edge at two or
    /// more of its three lattice points (its ends and its middle).
    fn may_close_loop(&self) -> (u64, u64) {
        // Lattice points are corners (i, j), i, j in 0..=9; index i * 10 + j.
        let mut occ: u128 = BORDER_POINTS;
        let mut m = self.hwalls;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            occ |= 0b111u128 << ((s / 8 + 1) * 10 + s % 8);
        }
        let mut m = self.vwalls;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            let base = (s / 8) * 10 + s % 8 + 1;
            occ |= (1u128 << base) | (1u128 << (base + 10)) | (1u128 << (base + 20));
        }
        // For each slot row, the occupancy of its three lattice points as 8-bit
        // masks (one bit per column); a slot qualifies if at least two are set.
        let (mut hmay, mut vmay) = (0u64, 0u64);
        let line = |i: usize| -> u64 { ((occ >> (i * 10)) & 0x3FF) as u64 };
        for r in 0..8 {
            let row = line(r + 1);
            let (a, m, b) = (row & 0xFF, (row >> 1) & 0xFF, (row >> 2) & 0xFF);
            hmay |= ((a & m) | (a & b) | (m & b)) << (r * 8);
            let (x, y, z) = ((line(r) >> 1) & 0xFF, (line(r + 1) >> 1) & 0xFF, (line(r + 2) >> 1) & 0xFF);
            vmay |= ((x & y) | (x & z) | (y & z)) << (r * 8);
        }
        (hmay, vmay)
    }

    /// Legal pawn destinations for the side to move, including jumps.
    pub fn pawn_moves(&self, out: &mut Vec<Action>) {
        let me = self.to_move as usize;
        let s = self.pawn[me];
        let o = self.pawn[1 - me];
        for d in 0..4 {
            if let Some(n) = self.step(s, d) {
                if n != o {
                    out.push(n as Action);
                } else if let Some(j) = self.step(n, d) {
                    out.push(j as Action);
                } else {
                    for &a in &PERP[d] {
                        if let Some(j) = self.step(n, a) {
                            out.push(j as Action);
                        }
                    }
                }
            }
        }
    }

    /// All legal actions for the side to move. Empty if the game is over.
    pub fn legal_actions(&self, out: &mut Vec<Action>) {
        out.clear();
        if self.winner().is_some() {
            return;
        }
        self.pawn_moves(out);
        if self.walls_left[self.to_move as usize] > 0 {
            let (hm, vm) = self.legal_wall_masks();
            push_bits(hm, H_OFFSET, out);
            push_bits(vm, V_OFFSET, out);
        }
    }

    pub fn legal_vec(&self) -> Vec<Action> {
        let mut v = Vec::with_capacity(140);
        self.legal_actions(&mut v);
        v
    }

    pub fn is_legal(&self, a: Action) -> bool {
        (a as usize) < NUM_ACTIONS && self.legal_vec().contains(&a)
    }

    /// Apply an action without checking legality.
    pub fn apply(&mut self, a: Action) {
        let me = self.to_move as usize;
        match kind(a) {
            Kind::Pawn(s) => self.pawn[me] = s,
            Kind::HWall(s) => {
                self.hwalls |= 1 << s;
                self.walls_left[me] -= 1;
            }
            Kind::VWall(s) => {
                self.vwalls |= 1 << s;
                self.walls_left[me] -= 1;
            }
        }
        self.to_move ^= 1;
        self.ply += 1;
    }

    pub fn applied(&self, a: Action) -> State {
        let mut t = *self;
        t.apply(a);
        t
    }

    // ------------------------------------------------------------------
    // Neural network input
    // ------------------------------------------------------------------

    /// Write the network input planes for this position, seen from the side to
    /// move, into `out` (length `NUM_PLANES * 81`). Also returns the legal
    /// actions (in absolute, unflipped coordinates) since they are needed anyway.
    pub fn encode(&self, out: &mut [f32], legal: &mut Vec<Action>) {
        debug_assert_eq!(out.len(), NUM_PLANES * NSQ);
        // Planes 4-7 and 11 are written in full below; clear only the sparse ones.
        out[..4 * NSQ].fill(0.0);
        out[8 * NSQ..11 * NSQ].fill(0.0);
        legal.clear();
        let me = self.to_move as usize;
        let opp = 1 - me;
        let flip = me == 1;
        let sqr = |s: usize| -> usize {
            if flip {
                (8 - s / 9) * 9 + s % 9
            } else {
                s
            }
        };
        // Wall slot (r, c) is drawn on cell (r, c) of the 9x9 plane.
        let slot_cell = |slot: usize| -> usize {
            let (r, c) = (slot / 8, slot % 8);
            let r = if flip { 7 - r } else { r };
            r * 9 + c
        };
        let p = |plane: usize, cell: usize| plane * NSQ + cell;

        out[p(0, sqr(self.pawn[me] as usize))] = 1.0;
        out[p(1, sqr(self.pawn[opp] as usize))] = 1.0;
        for slot in 0..NSLOT {
            if self.hwalls >> slot & 1 != 0 {
                out[p(2, slot_cell(slot))] = 1.0;
            }
            if self.vwalls >> slot & 1 != 0 {
                out[p(3, slot_cell(slot))] = 1.0;
            }
        }
        let wm = self.walls_left[me] as f32 / WALLS_PER_PLAYER as f32;
        let wo = self.walls_left[opp] as f32 / WALLS_PER_PLAYER as f32;
        out[p(4, 0)..p(5, 0)].fill(wm);
        out[p(5, 0)..p(6, 0)].fill(wo);
        let open = self.open();
        let dm = open.distance_map(goal_mask(me));
        let dop = open.distance_map(goal_mask(opp));
        for s in 0..NSQ {
            let cell = sqr(s);
            out[p(6, cell)] = dist_feature(dm[s]);
            out[p(7, cell)] = dist_feature(dop[s]);
        }
        out[11 * NSQ..12 * NSQ].fill(1.0);
        if self.winner().is_some() {
            return;
        }
        self.pawn_moves(legal);
        for &a in legal.iter() {
            out[p(10, sqr(a as usize))] = 1.0;
        }
        if self.walls_left[me] > 0 {
            let (d0, d1) = if me == 0 { (&dm, &dop) } else { (&dop, &dm) };
            let (hm, vm) = self.legal_wall_masks_with(&open, d0, d1);
            for slot in 0..NSLOT {
                if hm >> slot & 1 != 0 {
                    out[p(8, slot_cell(slot))] = 1.0;
                }
                if vm >> slot & 1 != 0 {
                    out[p(9, slot_cell(slot))] = 1.0;
                }
            }
            push_bits(hm, H_OFFSET, legal);
            push_bits(vm, V_OFFSET, legal);
        }
    }

    // ------------------------------------------------------------------
    // Notation
    // ------------------------------------------------------------------

    /// Parse a quoridor-ai.com `setposition` string:
    /// `<h walls> / <v walls> / <p1 square> <p2 square> / <p1 walls> <p2 walls> / <1|2>`
    /// e.g. `e3d5 / f6 / e2 e8 / 8 9 / 1`.
    pub fn from_position(s: &str, glendenning: bool) -> Result<State, String> {
        let parts: Vec<&str> = s.split('/').map(|p| p.trim()).collect();
        if parts.len() != 5 {
            return Err(format!("expected 5 '/'-separated fields, got {}", parts.len()));
        }
        let mut st = State::new();
        st.walls_left = [0, 0];
        for (field, vertical) in [(parts[0], false), (parts[1], true)] {
            let compact: String = field.chars().filter(|c| !c.is_whitespace()).collect();
            let bytes = compact.as_bytes();
            if bytes.len() % 2 != 0 {
                return Err(format!("bad wall list '{field}'"));
            }
            for chunk in bytes.chunks(2) {
                let name = std::str::from_utf8(chunk).unwrap();
                let slot = parse_slot(name, glendenning)?;
                if vertical {
                    st.vwalls |= 1 << slot;
                } else {
                    st.hwalls |= 1 << slot;
                }
            }
        }
        let pawns: Vec<&str> = parts[2].split_whitespace().collect();
        if pawns.len() != 2 {
            return Err("expected two pawn squares".into());
        }
        for i in 0..2 {
            st.pawn[i] = parse_square(pawns[i])?;
        }
        let walls: Vec<&str> = parts[3].split_whitespace().collect();
        if walls.len() != 2 {
            return Err("expected two wall counts".into());
        }
        for i in 0..2 {
            st.walls_left[i] = walls[i].parse().map_err(|_| format!("bad wall count '{}'", walls[i]))?;
        }
        st.to_move = match parts[4] {
            "1" => 0,
            "2" => 1,
            other => return Err(format!("bad player to move '{other}'")),
        };
        let placed = (st.hwalls.count_ones() + st.vwalls.count_ones()) as u16;
        st.ply = placed; // best effort; the true move number is not part of the format
        Ok(st)
    }

    pub fn to_position(&self, glendenning: bool) -> String {
        let walls = |mask: u64| -> String {
            (0..NSLOT).filter(|s| mask >> s & 1 != 0).map(|s| slot_name(s as u8, glendenning)).collect()
        };
        format!(
            "{} / {} / {} {} / {} {} / {}",
            walls(self.hwalls),
            walls(self.vwalls),
            square_name(self.pawn[0]),
            square_name(self.pawn[1]),
            self.walls_left[0],
            self.walls_left[1],
            self.to_move + 1
        )
    }

    /// ASCII rendering, rank 9 at the top.
    pub fn pretty(&self) -> String {
        let mut s = String::new();
        for r in (0..9).rev() {
            s.push_str(&format!("{} ", r + 1));
            for c in 0..9 {
                let sq = (r * 9 + c) as u8;
                let ch = if sq == self.pawn[0] {
                    '1'
                } else if sq == self.pawn[1] {
                    '2'
                } else {
                    '.'
                };
                s.push(ch);
                if c < 8 {
                    s.push(if self.blocked_horizontal_edge(r, c) { '|' } else { ' ' });
                }
            }
            s.push('\n');
            if r > 0 {
                s.push_str("  ");
                for c in 0..9 {
                    s.push(if self.blocked_vertical_edge(r - 1, c) { '-' } else { ' ' });
                    if c < 8 {
                        s.push(' ');
                    }
                }
                s.push('\n');
            }
        }
        s.push_str("  a b c d e f g h i\n");
        s.push_str(&format!(
            "walls left: P1 {} P2 {}   to move: P{}\n",
            self.walls_left[0],
            self.walls_left[1],
            self.to_move + 1
        ));
        s
    }
}

pub const NUM_PLANES: usize = 12;

// ---------------------------------------------------------------------------
// Bitboards: one bit per square (bit r * 9 + c) in a u128.
// ---------------------------------------------------------------------------

pub const ALL_SQUARES: u128 = (1u128 << 81) - 1;
const fn row_mask(r: usize) -> u128 {
    0x1FFu128 << (r * 9)
}
const fn col_mask(c: usize) -> u128 {
    let mut m = 0u128;
    let mut r = 0;
    while r < 9 {
        m |= 1u128 << (r * 9 + c);
        r += 1;
    }
    m
}
const ROW0: u128 = row_mask(0);
const ROW8: u128 = row_mask(8);
const COL0: u128 = col_mask(0);
const COL8: u128 = col_mask(8);

/// Lattice corner points on the board edge (i or j equal to 0 or 9), index i * 10 + j.
const BORDER_POINTS: u128 = {
    let mut m = 0u128;
    let mut k = 0;
    while k < 10 {
        m |= 1u128 << k; // i = 0
        m |= 1u128 << (90 + k); // i = 9
        m |= 1u128 << (k * 10); // j = 0
        m |= 1u128 << (k * 10 + 9); // j = 9
        k += 1;
    }
    m
};

#[inline]
pub fn goal_mask(player: usize) -> u128 {
    if player == 0 {
        ROW8
    } else {
        ROW0
    }
}

/// For each direction, the squares from which a step in that direction is open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Open {
    pub up: u128,
    pub down: u128,
    pub right: u128,
    pub left: u128,
}

impl Open {
    pub fn from_walls(hwalls: u64, vwalls: u64) -> Open {
        // Squares whose upward edge is blocked, and whose rightward edge is blocked.
        let mut up_b = 0u128;
        let mut m = hwalls;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            up_b |= 0b11u128 << ((s / 8) * 9 + s % 8);
        }
        let mut right_b = 0u128;
        let mut m = vwalls;
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            let sq = (s / 8) * 9 + s % 8;
            right_b |= (1u128 << sq) | (1u128 << (sq + 9));
        }
        Open {
            up: ALL_SQUARES & !ROW8 & !up_b,
            down: ALL_SQUARES & !ROW0 & !(up_b << 9),
            right: ALL_SQUARES & !COL8 & !right_b,
            left: ALL_SQUARES & !COL0 & !(right_b << 1),
        }
    }

    /// Open edges after adding a horizontal wall at `slot`.
    #[inline]
    pub fn with_hwall(&self, slot: usize) -> Open {
        let b = 0b11u128 << ((slot / 8) * 9 + slot % 8);
        Open { up: self.up & !b, down: self.down & !(b << 9), ..*self }
    }

    /// Open edges after adding a vertical wall at `slot`.
    #[inline]
    pub fn with_vwall(&self, slot: usize) -> Open {
        let sq = (slot / 8) * 9 + slot % 8;
        let b = (1u128 << sq) | (1u128 << (sq + 9));
        Open { right: self.right & !b, left: self.left & !(b << 1), ..*self }
    }

    /// Squares one step away from `s` (in any open direction).
    #[inline]
    pub fn expand(&self, s: u128) -> u128 {
        ((s & self.up) << 9) | ((s & self.down) >> 9) | ((s & self.right) << 1) | ((s & self.left) >> 1)
    }

    /// Can any square of `from` reach `goal`?
    #[inline]
    pub fn reaches(&self, from: u128, goal: u128) -> bool {
        let mut seen = from;
        let mut frontier = from;
        loop {
            if seen & goal != 0 {
                return true;
            }
            frontier = self.expand(frontier) & !seen;
            if frontier == 0 {
                return false;
            }
            seen |= frontier;
        }
    }

    /// Steps from `from` to the nearest square of `goal` (UNREACHABLE if none).
    #[inline]
    pub fn distance(&self, from: u128, goal: u128) -> u8 {
        let mut seen = from;
        let mut frontier = from;
        let mut d = 0u8;
        loop {
            if frontier & goal != 0 {
                return d;
            }
            frontier = self.expand(frontier) & !seen;
            if frontier == 0 {
                return UNREACHABLE;
            }
            seen |= frontier;
            d += 1;
        }
    }

    /// Distance from every square to the nearest square of `goal`.
    pub fn distance_map(&self, goal: u128) -> [u8; NSQ] {
        let mut dist = [UNREACHABLE; NSQ];
        let mut seen = goal;
        let mut frontier = goal;
        let mut d = 0u8;
        while frontier != 0 {
            let mut f = frontier;
            while f != 0 {
                let b = f.trailing_zeros() as usize;
                f &= f - 1;
                dist[b] = d;
            }
            frontier = self.expand(frontier) & !seen;
            seen |= frontier;
            d += 1;
        }
        dist
    }
}

#[inline]
fn dist_feature(d: u8) -> f32 {
    if d == UNREACHABLE {
        1.0
    } else {
        (d as f32 / 32.0).min(1.0)
    }
}

#[inline]
fn push_bits(mut mask: u64, offset: Action, out: &mut Vec<Action>) {
    while mask != 0 {
        let b = mask.trailing_zeros() as Action;
        out.push(offset + b);
        mask &= mask - 1;
    }
}

pub fn square_name(sq: u8) -> String {
    format!("{}{}", (b'a' + sq % 9) as char, sq / 9 + 1)
}

pub fn slot_name(slot: u8, glendenning: bool) -> String {
    let rank = slot / 8 + if glendenning { 2 } else { 1 };
    format!("{}{}", (b'a' + slot % 8) as char, rank)
}

pub fn parse_square(s: &str) -> Result<u8, String> {
    let b = s.as_bytes();
    if b.len() != 2 || !(b'a'..=b'i').contains(&b[0]) || !(b'1'..=b'9').contains(&b[1]) {
        return Err(format!("bad square '{s}'"));
    }
    Ok((b[1] - b'1') * 9 + (b[0] - b'a'))
}

pub fn parse_slot(s: &str, glendenning: bool) -> Result<u8, String> {
    let b = s.as_bytes();
    let low = if glendenning { b'2' } else { b'1' };
    if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(low..=low + 7).contains(&b[1]) {
        return Err(format!("bad wall coordinate '{s}'"));
    }
    Ok((b[1] - low) * 8 + (b[0] - b'a'))
}

pub fn action_name(a: Action, glendenning: bool) -> String {
    match kind(a) {
        Kind::Pawn(s) => square_name(s),
        Kind::HWall(s) => format!("{}h", slot_name(s, glendenning)),
        Kind::VWall(s) => format!("{}v", slot_name(s, glendenning)),
    }
}

pub fn parse_action(s: &str, glendenning: bool) -> Result<Action, String> {
    let s = s.trim();
    match s.len() {
        2 => parse_square(s).map(|x| x as Action),
        3 => {
            let slot = parse_slot(&s[..2], glendenning)? as Action;
            match &s[2..] {
                "h" => Ok(H_OFFSET + slot),
                "v" => Ok(V_OFFSET + slot),
                _ => Err(format!("bad wall orientation in '{s}'")),
            }
        }
        _ => Err(format!("bad move '{s}'")),
    }
}

/// The original, straightforward implementations, kept to check that the
/// optimised versions return exactly the same results.
#[cfg(test)]
pub(crate) mod reference {
    use super::*;

    pub fn distance_map(st: &State, player: usize) -> [u8; NSQ] {
        let mut dist = [UNREACHABLE; NSQ];
        let mut queue = [0u8; NSQ];
        let (mut head, mut tail) = (0usize, 0usize);
        let row = State::goal_row(player);
        for c in 0..9 {
            let s = (row * 9 + c) as u8;
            dist[s as usize] = 0;
            queue[tail] = s;
            tail += 1;
        }
        while head < tail {
            let s = queue[head];
            head += 1;
            let d = dist[s as usize] + 1;
            for dir in 0..4 {
                if let Some(n) = st.step(s, dir) {
                    if dist[n as usize] == UNREACHABLE {
                        dist[n as usize] = d;
                        queue[tail] = n;
                        tail += 1;
                    }
                }
            }
        }
        dist
    }

    pub fn distance(st: &State, player: usize) -> u8 {
        distance_map(st, player)[st.pawn[player] as usize]
    }

    /// Brute force: every fitting wall, full path check for both players.
    pub fn legal_wall_masks(st: &State) -> (u64, u64) {
        let (mut hm, mut vm) = (0u64, 0u64);
        for slot in 0..NSLOT {
            let bit = 1u64 << slot;
            if st.h_fits(slot) {
                let mut t = *st;
                t.hwalls |= bit;
                if distance(&t, 0) != UNREACHABLE && distance(&t, 1) != UNREACHABLE {
                    hm |= bit;
                }
            }
            if st.v_fits(slot) {
                let mut t = *st;
                t.vwalls |= bit;
                if distance(&t, 0) != UNREACHABLE && distance(&t, 1) != UNREACHABLE {
                    vm |= bit;
                }
            }
        }
        (hm, vm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn act(s: &str) -> Action {
        parse_action(s, false).unwrap()
    }

    fn play(moves: &[&str]) -> State {
        let mut st = State::new();
        for m in moves {
            let a = act(m);
            assert!(st.is_legal(a), "illegal move {m} in\n{}", st.pretty());
            st.apply(a);
        }
        st
    }

    #[test]
    fn opening_moves() {
        let st = State::new();
        let mut v = Vec::new();
        st.pawn_moves(&mut v);
        let mut names: Vec<String> = v.iter().map(|&a| action_name(a, false)).collect();
        names.sort();
        assert_eq!(names, vec!["d1", "e2", "f1"]);
        // 64 horizontal + 64 vertical walls are all legal at the start.
        assert_eq!(st.legal_vec().len(), 3 + 128);
    }

    #[test]
    fn wall_blocks_step() {
        let st = play(&["e1h"]); // horizontal wall above e1/f1
        let mut t = st;
        t.to_move = 0;
        assert_eq!(t.step(4, UP), None);
        assert_eq!(t.step(5, UP), None);
        assert_eq!(t.step(3, UP), Some(12));
        let st = play(&["d1v"]); // vertical wall between d and e on ranks 1-2
        assert_eq!(st.step(4, LEFT), None);
        assert_eq!(st.step(13, LEFT), None);
        assert_eq!(st.step(22, LEFT), Some(21));
    }

    #[test]
    fn overlapping_and_crossing_walls_illegal() {
        let st = play(&["e3h"]);
        for bad in ["e3h", "d3h", "f3h", "e3v"] {
            assert!(!st.is_legal(act(bad)), "{bad} should be illegal");
        }
        for ok in ["c3h", "g3h", "e2v", "e4v", "d3v", "f3v"] {
            assert!(st.is_legal(act(ok)), "{ok} should be legal");
        }
    }

    #[test]
    fn straight_and_diagonal_jumps() {
        let mut st = State::new();
        st.pawn = [parse_square("e4").unwrap(), parse_square("e5").unwrap()];
        let mut v = Vec::new();
        st.pawn_moves(&mut v);
        let mut names: Vec<String> = v.iter().map(|&a| action_name(a, false)).collect();
        names.sort();
        assert_eq!(names, vec!["d4", "e3", "e6", "f4"]);
        // Wall behind the opponent -> diagonal jumps.
        st.hwalls |= 1 << parse_slot("e5", false).unwrap();
        v.clear();
        st.pawn_moves(&mut v);
        let mut names: Vec<String> = v.iter().map(|&a| action_name(a, false)).collect();
        names.sort();
        assert_eq!(names, vec!["d4", "d5", "e3", "f4", "f5"]);
    }

    #[test]
    fn jump_at_board_edge_goes_diagonal() {
        let mut st = State::new();
        st.pawn = [parse_square("e8").unwrap(), parse_square("e9").unwrap()];
        let mut v = Vec::new();
        st.pawn_moves(&mut v);
        let mut names: Vec<String> = v.iter().map(|&a| action_name(a, false)).collect();
        names.sort();
        assert_eq!(names, vec!["d8", "d9", "e7", "f8", "f9"]);
    }

    #[test]
    fn cannot_fully_block() {
        // c1v and e1v fence in d1/e1 from the sides; d1h (and d2h) would then
        // seal player 1 in, so both must be illegal.
        let mut t = State::new();
        t.vwalls |= 1 << parse_slot("c1", false).unwrap();
        t.vwalls |= 1 << parse_slot("e1", false).unwrap();
        assert!(!t.is_legal(act("d1h")), "d1h would trap player 1 on e1");
        assert!(!t.is_legal(act("d2h")), "d2h would trap player 1 in d1-e2");
        assert!(t.is_legal(act("d3h")));
        assert!(t.is_legal(act("a5h")));
    }

    #[test]
    fn legal_walls_match_bruteforce() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::SmallRng::seed_from_u64(7);
        for _game in 0..200 {
            let mut st = State::new();
            for _ in 0..120 {
                if st.winner().is_some() {
                    break;
                }
                // brute force wall legality
                let (hm, vm) = st.legal_wall_masks();
                for slot in 0..NSLOT {
                    for vert in [false, true] {
                        let fits = if vert { st.v_fits(slot) } else { st.h_fits(slot) };
                        let mut t = st;
                        if vert {
                            t.vwalls |= 1 << slot;
                        } else {
                            t.hwalls |= 1 << slot;
                        }
                        let expect = fits && t.distance(0) != UNREACHABLE && t.distance(1) != UNREACHABLE;
                        let got = if vert { vm >> slot & 1 != 0 } else { hm >> slot & 1 != 0 };
                        assert_eq!(expect, got, "slot {slot} vert {vert}\n{}", st.pretty());
                    }
                }
                let legal = st.legal_vec();
                let a = legal[rng.gen_range(0..legal.len())];
                st.apply(a);
            }
        }
    }

    /// Random positions from every phase, including wall-heavy mazes.
    fn random_positions(games: usize, wall_prob: f32, seed: u64) -> Vec<State> {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
        let mut out = Vec::new();
        for _ in 0..games {
            let mut st = State::new();
            while st.winner().is_none() && st.ply < 150 {
                out.push(st);
                let legal = reference_legal(&st);
                if legal.is_empty() {
                    break;
                }
                let walls: Vec<Action> = legal.iter().copied().filter(|&a| a >= H_OFFSET).collect();
                let pawns: Vec<Action> = legal.iter().copied().filter(|&a| a < H_OFFSET).collect();
                let a = if !walls.is_empty() && (pawns.is_empty() || rng.gen::<f32>() < wall_prob) {
                    walls[rng.gen_range(0..walls.len())]
                } else {
                    pawns[rng.gen_range(0..pawns.len())]
                };
                st.apply(a);
            }
        }
        out
    }

    fn reference_legal(st: &State) -> Vec<Action> {
        let mut v = Vec::new();
        if st.winner().is_some() {
            return v;
        }
        st.pawn_moves(&mut v);
        if st.walls_left[st.to_move as usize] > 0 {
            let (hm, vm) = reference::legal_wall_masks(st);
            push_bits(hm, H_OFFSET, &mut v);
            push_bits(vm, V_OFFSET, &mut v);
        }
        v
    }

    #[test]
    fn encode_overwrites_every_value() {
        for st in random_positions(60, 0.5, 41) {
            let mut clean = vec![0.0f32; NUM_PLANES * NSQ];
            let mut dirty = vec![f32::NAN; NUM_PLANES * NSQ];
            let mut l = Vec::new();
            st.encode(&mut clean, &mut l);
            st.encode(&mut dirty, &mut l);
            assert_eq!(clean, dirty);
        }
    }

    #[test]
    fn may_close_loop_matches_point_counting() {
        for st in random_positions(150, 0.7, 31) {
            let mut occ: u128 = BORDER_POINTS;
            for s in 0..NSLOT {
                if st.hwalls >> s & 1 != 0 {
                    occ |= 0b111u128 << ((s / 8 + 1) * 10 + s % 8);
                }
                if st.vwalls >> s & 1 != 0 {
                    let base = (s / 8) * 10 + s % 8 + 1;
                    occ |= (1u128 << base) | (1u128 << (base + 10)) | (1u128 << (base + 20));
                }
            }
            let (hmay, vmay) = st.may_close_loop();
            for slot in 0..NSLOT {
                let (r, c) = (slot / 8, slot % 8);
                let hp = (r + 1) * 10 + c;
                let hc = (occ >> hp & 1) + (occ >> (hp + 1) & 1) + (occ >> (hp + 2) & 1);
                assert_eq!(hmay >> slot & 1 != 0, hc >= 2);
                let vp = r * 10 + c + 1;
                let vc = (occ >> vp & 1) + (occ >> (vp + 10) & 1) + (occ >> (vp + 20) & 1);
                assert_eq!(vmay >> slot & 1 != 0, vc >= 2);
            }
        }
    }

    #[test]
    fn optimised_paths_and_walls_match_reference() {
        let mut positions = random_positions(400, 0.5, 21);
        positions.extend(random_positions(400, 0.9, 22)); // mazes: walls first
        positions.extend(random_positions(200, 0.2, 23));
        assert!(positions.len() > 20_000, "{}", positions.len());
        let mut checked_walls = 0usize;
        for st in &positions {
            for p in 0..2 {
                assert_eq!(st.distance_map(p), reference::distance_map(st, p), "{}", st.pretty());
                assert_eq!(st.distance(p), reference::distance(st, p), "{}", st.pretty());
            }
            let fast = st.legal_wall_masks();
            let slow = reference::legal_wall_masks(st);
            assert_eq!(fast, slow, "wall masks differ\n{}", st.pretty());
            checked_walls += (slow.0.count_ones() + slow.1.count_ones()) as usize;
            let (hf, vf) = st.fitting_slots();
            for slot in 0..NSLOT {
                assert_eq!(hf >> slot & 1 != 0, st.h_fits(slot));
                assert_eq!(vf >> slot & 1 != 0, st.v_fits(slot));
            }
            assert_eq!(st.legal_vec(), reference_legal(st));
            // encode() returns the same legal list as legal_actions().
            let mut buf = vec![0.0; NUM_PLANES * NSQ];
            let mut legal = Vec::new();
            st.encode(&mut buf, &mut legal);
            assert_eq!(legal, st.legal_vec());
        }
        assert!(checked_walls > 0);
    }

    #[test]
    fn flip_and_mirror_are_involutions() {
        for a in 0..NUM_ACTIONS as Action {
            assert_eq!(flip_action(flip_action(a)), a);
            assert_eq!(mirror_action(mirror_action(a)), a);
        }
        assert_eq!(action_name(flip_action(act("e1")), false), "e9");
        assert_eq!(action_name(flip_action(act("a1h")), false), "a8h");
        assert_eq!(action_name(mirror_action(act("a1h")), false), "h1h");
        assert_eq!(action_name(mirror_action(act("a1v")), false), "h1v");
    }

    #[test]
    fn flipped_positions_have_flipped_legal_moves() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::SmallRng::seed_from_u64(11);
        for _ in 0..100 {
            let mut st = State::new();
            let n = rng.gen_range(0..40);
            for _ in 0..n {
                let l = st.legal_vec();
                if l.is_empty() {
                    break;
                }
                st.apply(l[rng.gen_range(0..l.len())]);
            }
            // Build the position with colours swapped and the board flipped.
            let flip_mask = |m: u64| -> u64 {
                let mut out = 0;
                for s in 0..64 {
                    if m >> s & 1 != 0 {
                        out |= 1 << ((7 - s / 8) * 8 + s % 8);
                    }
                }
                out
            };
            let fs = |s: u8| (8 - s / 9) * 9 + s % 9;
            let t = State {
                pawn: [fs(st.pawn[1]), fs(st.pawn[0])],
                walls_left: [st.walls_left[1], st.walls_left[0]],
                hwalls: flip_mask(st.hwalls),
                vwalls: flip_mask(st.vwalls),
                to_move: 1 - st.to_move,
                ply: st.ply,
            };
            let mut a: Vec<Action> = st.legal_vec().into_iter().map(flip_action).collect();
            let mut b = t.legal_vec();
            a.sort();
            b.sort();
            assert_eq!(a, b);
            // Encodings from the side to move must be identical.
            let (mut ea, mut eb) = (vec![0.0; NUM_PLANES * NSQ], vec![0.0; NUM_PLANES * NSQ]);
            let mut l = Vec::new();
            st.encode(&mut ea, &mut l);
            t.encode(&mut eb, &mut l);
            assert_eq!(ea, eb);
        }
    }

    #[test]
    fn position_roundtrip() {
        let st = play(&["e2", "e8", "e3h", "d6v", "e3"]);
        for g in [false, true] {
            let s = st.to_position(g);
            let back = State::from_position(&s, g).unwrap();
            assert_eq!(back.pawn, st.pawn);
            assert_eq!(back.hwalls, st.hwalls);
            assert_eq!(back.vwalls, st.vwalls);
            assert_eq!(back.walls_left, st.walls_left);
            assert_eq!(back.to_move, st.to_move);
        }
        // The exact string the site sends for the initial position.
        let init = State::from_position("  /  / e1 e9 / 10 10 / 1", true).unwrap();
        assert_eq!(init.pawn, State::new().pawn);
        assert_eq!(st.to_position(false), "e3 / d6 / e3 e8 / 9 9 / 2");
        assert_eq!(st.to_position(true), "e4 / d7 / e3 e8 / 9 9 / 2");
    }

    #[test]
    fn winner_detection() {
        let mut st = State::new();
        st.pawn[0] = parse_square("e8").unwrap();
        st.pawn[1] = parse_square("a5").unwrap();
        st.apply(act("e9"));
        assert_eq!(st.winner(), Some(0));
        assert!(st.legal_vec().is_empty());
    }
}
