"""AlphaZero-style Quoridor engine."""

from ._core import (  # noqa: F401
    NUM_ACTIONS,
    NUM_PLANES,
    SelfPlay,
    Searcher,
    State,
    action_name,
    flip_action,
    mirror_action,
    parse_action,
)

__version__ = "0.1.0"
