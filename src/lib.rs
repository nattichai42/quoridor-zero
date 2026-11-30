//! Quoridor AlphaZero core: rules, MCTS, batched self-play.
//! Built as the `qzero._core` Python extension when the `python` feature is on.

pub mod baseline;
pub mod game;
pub mod mcts;
pub mod selfplay;

#[cfg(feature = "python")]
mod py;
