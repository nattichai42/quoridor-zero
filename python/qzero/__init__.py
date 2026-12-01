"""AlphaZero-style Quoridor engine."""

from . import _core as _core_module

# The Rust core is compiled separately from this Python code; after `git pull`
# it must be rebuilt. Fail early with instructions instead of a confusing error.
REQUIRED_CORE_API = 3
if getattr(_core_module, "CORE_API", 0) < REQUIRED_CORE_API:
    raise ImportError(
        "qzero: the compiled engine core is older than the Python code (e.g. after git pull). "
        "Rebuild it from the repository folder with:  maturin develop --release   "
        "(or: pip install -e .)"
    )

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
