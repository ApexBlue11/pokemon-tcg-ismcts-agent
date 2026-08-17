"""random_uniform — Phase 1 crash-proof pipeline agent.

Strategy: none, on purpose. Picks uniformly among legal options at every
decision point. Its job is to prove the submission pipeline end to end —
packaging, deck loading, the agent() contract, and a never-crash guarantee —
before any real strategy is layered on top.

Design rules this file must keep as later agents evolve from it:
  * agent() cannot raise. Every path ends in a legal (or least-illegal) list.
  * _legal_fallback() touches only the raw obs dict — no engine imports, no
    dataclass conversion — so nothing on the fallback path can fail.
  * SelectContext/SelectType enums may gain new values mid-competition
    (per the engine source), so nothing here dispatches exhaustively on them.
  * Returned indices are plain Python ints (the engine rejects numpy ints).
"""

import os
import random

# Fallback copy of deck.csv, embedded so a missing or unreadable file cannot
# take the agent down with it. tools/package_submission.py fails the build if
# this list and deck.csv ever disagree.
# "Fighting Big Basics": 4 Great Tusk, 4 Koraidon, 2 Ting-Lu / 4 Cheren,
# 4 Urbain, 2 Boss's Orders / 4 Poke Pad, 4 Fighting Gong, 4 Switch, 4 Potion,
# 2 Night Stretcher, 2 Energy Retrieval, 2 Energy Search / 18 Basic {F}.
_EMBEDDED_DECK: list[int] = (
    [58] * 4 + [226] * 4 + [41] * 2
    + [1224] * 4 + [1236] * 4 + [1182] * 2
    + [1152] * 4 + [1142] * 4 + [1123] * 4 + [1117] * 4
    + [1097] * 2 + [1118] * 2 + [1119] * 2
    + [6] * 18
)

_deck_cache: list[int] | None = None


def _read_deck() -> list[int]:
    """Return the 60-card deck list. Never raises.

    Tries deck.csv next to this file, then the working directory, then the
    Kaggle agent directory, then the embedded copy.
    """
    global _deck_cache
    if _deck_cache is not None:
        return _deck_cache
    candidates = []
    try:
        candidates.append(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck.csv")
        )
    except Exception:
        pass
    candidates += ["deck.csv", "/kaggle_simulations/agent/deck.csv"]
    for path in candidates:
        try:
            with open(path, "r") as f:
                ids = [int(line) for line in f.read().split("\n") if line.strip()]
            if len(ids) == 60:
                _deck_cache = ids
                return _deck_cache
        except Exception:
            continue
    _deck_cache = list(_EMBEDDED_DECK)
    return _deck_cache


def _legal_fallback(obs_dict) -> list[int]:
    """Produce a legal selection from the raw observation dict alone.

    This is the safety net: raw dict access only, guarded end to end, so it
    cannot raise no matter what shape obs_dict arrives in. If the observation
    is too broken to interpret, returns [0] — the least-wrong blind guess.
    """
    try:
        select = obs_dict.get("select") if isinstance(obs_dict, dict) else None
        if select is None:
            return _read_deck()
        options = select.get("option") or []
        n = len(options)
        min_c = select.get("minCount")
        max_c = select.get("maxCount")
        min_c = min_c if isinstance(min_c, int) else 1
        max_c = max_c if isinstance(max_c, int) else 1
        # Clamp to what is physically returnable: 0 <= count <= n, distinct
        # indices. The engine documents maxCount <= len(option); don't trust it.
        min_c = max(0, min(min_c, n))
        max_c = max(min_c, min(max_c, n))
        count = random.randint(min_c, max_c)
        if count <= 0:
            return []
        return random.sample(range(n), count)
    except Exception:
        return [0]


def _decide(obs_dict) -> list[int]:
    """Strategy seam. Later agents replace this body and keep everything else.

    Phase 1 strategy == the fallback: uniform over the legal action space
    (uniform count in [minCount, maxCount], then a uniform combination).
    """
    return _legal_fallback(obs_dict)


def _is_legal_shape(sel, obs_dict) -> bool:
    """Cheap self-check that a proposed selection fits the select contract.

    Never raises. Deliberately re-derives bounds from the raw dict so a bug in
    _decide cannot be mirrored here.
    """
    try:
        if not isinstance(sel, list) or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in sel
        ):
            return False
        select = obs_dict.get("select") if isinstance(obs_dict, dict) else None
        if select is None:
            # Deck phase: exactly 60 card IDs.
            return len(sel) == 60
        n = len(select.get("option") or [])
        if any(i < 0 or i >= n for i in sel):
            return False
        if len(set(sel)) != len(sel):
            return False
        min_c = select.get("minCount")
        max_c = select.get("maxCount")
        min_c = min_c if isinstance(min_c, int) else 1
        max_c = max_c if isinstance(max_c, int) else 1
        # Accept selections the engine would accept even when the advertised
        # bounds are unsatisfiable (e.g. minCount > len(option)).
        return min(min_c, n) <= len(sel) <= max_c
    except Exception:
        return False


def agent(obs_dict: dict) -> list[int]:
    """Entry point called by the competition runner. Cannot raise."""
    try:
        sel = _decide(obs_dict)
        sel = [int(x) for x in sel]  # normalize numpy ints etc. to plain int
        if _is_legal_shape(sel, obs_dict):
            return sel
    except Exception:
        pass
    return _legal_fallback(obs_dict)
