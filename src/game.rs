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

    /// Distance (in steps, ignoring pawns) from every square to `player`'s goal row.
    pub fn distance_map(&self, player: usize) -> [u8; NSQ] {
        let mut dist = [UNREACHABLE; NSQ];
        let mut queue = [0u8; NSQ];
        let (mut head, mut tail) = (0usize, 0usize);
        let row = Self::goal_row(player);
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
                if let Some(n) = self.step(s, dir) {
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

    /// Shortest distance from `player`'s pawn to their goal row (UNREACHABLE if none).
    pub fn distance(&self, player: usize) -> u8 {
        let start = self.pawn[player];
        let row = Self::goal_row(player) as u8;
        if start / 9 == row {
            return 0;
        }
        let mut seen: u128 = 1u128 << start;
        let mut queue = [0u8; NSQ];
        let mut dist = [0u8; NSQ];
        let (mut head, mut tail) = (0usize, 1usize);
        queue[0] = start;
        while head < tail {
            let s = queue[head];
            head += 1;
            for dir in 0..4 {
                if let Some(n) = self.step(s, dir) {
                    if seen >> n & 1 == 0 {
                        if n / 9 == row {
                            return dist[s as usize] + 1;
                        }
                        seen |= 1u128 << n;
                        dist[n as usize] = dist[s as usize] + 1;
                        queue[tail] = n;
                        tail += 1;
                    }
                }
            }
        }
        UNREACHABLE
    }

    #[inline]
    fn has_path(&self, player: usize) -> bool {
        self.distance(player) != UNREACHABLE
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
    #[inline]
    fn h_fits(&self, slot: usize) -> bool {
        let (r, c) = (slot / 8, slot % 8);
        !(self.h(r, c) || (c > 0 && self.h(r, c - 1)) || (c < 7 && self.h(r, c + 1)) || self.v(r, c))
    }

    #[inline]
    fn v_fits(&self, slot: usize) -> bool {
        let (r, c) = (slot / 8, slot % 8);
        !(self.v(r, c) || (r > 0 && self.v(r - 1, c)) || (r < 7 && self.v(r + 1, c)) || self.h(r, c))
    }

    /// Bitmasks of legal horizontal and vertical wall slots for the side to move
    /// (ignores whether the player still has walls).
    pub fn legal_wall_masks(&self) -> (u64, u64) {
        let d0 = self.distance_map(0);
        let d1 = self.distance_map(1);
        let (h0, v0) = self.path_danger(0, &d0);
        let (h1, v1) = self.path_danger(1, &d1);
        let (hd, vd) = (h0 | h1, v0 | v1);
        let (mut hm, mut vm) = (0u64, 0u64);
        for slot in 0..NSLOT {
            let bit = 1u64 << slot;
            if self.h_fits(slot) {
                let ok = if hd & bit == 0 {
                    true
                } else {
                    let mut t = *self;
                    t.hwalls |= bit;
                    t.has_path(0) && t.has_path(1)
                };
                if ok {
                    hm |= bit;
                }
            }
            if self.v_fits(slot) {
                let ok = if vd & bit == 0 {
                    true
                } else {
                    let mut t = *self;
                    t.vwalls |= bit;
                    t.has_path(0) && t.has_path(1)
                };
                if ok {
                    vm |= bit;
                }
            }
        }
        (hm, vm)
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
        out.fill(0.0);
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
        let dm = self.distance_map(me);
        let dop = self.distance_map(opp);
        for s in 0..NSQ {
            let cell = sqr(s);
            out[p(6, cell)] = dist_feature(dm[s]);
            out[p(7, cell)] = dist_feature(dop[s]);
        }
        if self.winner().is_some() {
            return;
        }
        self.pawn_moves(legal);
        for &a in legal.iter() {
            out[p(10, sqr(a as usize))] = 1.0;
        }
        if self.walls_left[me] > 0 {
            let (hm, vm) = self.legal_wall_masks();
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
        // Constant plane so the network can see the board edge through padding.
        out[p(11, 0)..p(12, 0)].fill(1.0);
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
