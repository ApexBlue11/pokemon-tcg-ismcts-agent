"""greedy_probe — minimal intent agent, built as a diagnostic opponent.

Purpose: quantify how far "any strategy at all" gets over uniform random, and
seed the Phase 2 rule-based agent. Policy, in priority order on main phase:
attach energy (active first until its best attack is paid, then bench),
play draw supporters and search items, attack for max damage, end turn.
Setup/switch decisions rank Pokémon by best attack damage then HP; searches
take energy first, then the biggest attacker.

Keeps the exact never-crash skeleton of random_uniform: any exception or
illegal shape anywhere falls back to a uniform-random legal pick.
"""

import os
import random

# Static card knowledge, loaded once. If this fails we degrade to random play
# rather than crash — hence the guard.
try:
    from cg import api as _api

    _CARDS = {c.cardId: c for c in _api.all_card_data()}
    _ATTACKS = {a.attackId: a for a in _api.all_attack()}
except Exception:
    _CARDS, _ATTACKS = {}, {}

# AreaType / OptionType / SelectContext values used below (engine constants).
_AREA_DECK, _AREA_HAND, _AREA_ACTIVE, _AREA_BENCH = 1, 2, 4, 5
_OT_YES, _OT_NO, _OT_CARD, _OT_PLAY, _OT_ATTACH, _OT_ATTACK, _OT_END = 1, 2, 3, 7, 8, 13, 14
_OT_NUMBER = 0
_CTX_MAIN, _CTX_SETUP_ACTIVE, _CTX_SETUP_BENCH, _CTX_SWITCH = 0, 1, 2, 3
_CTX_TO_ACTIVE, _CTX_TO_BENCH, _CTX_TO_HAND, _CTX_HEAL = 4, 5, 7, 17
_CTX_DRAW_COUNT, _CTX_IS_FIRST, _CTX_MULLIGAN = 38, 41, 42

# Hand cards worth playing proactively, most valuable first.
_PLAY_PRIORITY = [1224, 1236, 1152, 1142, 1119]  # Cheren, Urbain, Poke Pad, Fighting Gong, Energy Search
# What to take from searches: energy fuels attacks now; then biggest attackers.
_ACQUIRE_RANK = {6: 95, 58: 90, 226: 85, 41: 80}

_EMBEDDED_DECK: list[int] = (
    [58] * 4 + [226] * 4 + [41] * 2
    + [1224] * 4 + [1236] * 4 + [1182] * 2
    + [1152] * 4 + [1142] * 4 + [1123] * 4 + [1117] * 4
    + [1097] * 2 + [1118] * 2 + [1119] * 2
    + [6] * 18
)

_deck_cache: list[int] | None = None


def _read_deck() -> list[int]:
    """Return the 60-card deck list. Never raises."""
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
    """Uniform-random legal pick from raw dict access. Never raises."""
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
        min_c = max(0, min(min_c, n))
        max_c = max(min_c, min(max_c, n))
        count = random.randint(min_c, max_c)
        if count <= 0:
            return []
        return random.sample(range(n), count)
    except Exception:
        return [0]


# --- board helpers (raw dict access; callers guard with try/except) ---------

def _players(obs):
    return obs["current"]["players"]


def _my_index(obs):
    return obs["current"]["yourIndex"]


def _resolve_card_id(obs, select, opt):
    """Best-effort: map a CARD-style option to a card id. None if unknown."""
    area, idx = opt.get("area"), opt.get("index")
    p = opt.get("playerIndex")
    if area is None or idx is None:
        return None
    if area == _AREA_DECK:
        deck = select.get("deck")
        if deck and 0 <= idx < len(deck):
            return (deck[idx] or {}).get("id")
        return None
    if p is None:
        p = _my_index(obs)
    ps = _players(obs)[p]
    zone = {_AREA_HAND: ps.get("hand"), _AREA_ACTIVE: ps.get("active"),
            _AREA_BENCH: ps.get("bench"), 3: ps.get("discard")}.get(area)
    if zone and 0 <= idx < len(zone) and zone[idx]:
        return zone[idx].get("id")
    return None


def _resolve_pokemon(obs, opt):
    """Map an option pointing at a Pokémon in play to its board dict."""
    area, idx = opt.get("area"), opt.get("index")
    p = opt.get("playerIndex")
    if p is None:
        p = _my_index(obs)
    ps = _players(obs)[p]
    zone = {_AREA_ACTIVE: ps.get("active"), _AREA_BENCH: ps.get("bench")}.get(area)
    if zone and idx is not None and 0 <= idx < len(zone):
        return zone[idx]
    return None


def _pokemon_score(card_id) -> tuple:
    """(best attack damage, hp): who we want fighting / on the bench."""
    c = _CARDS.get(card_id)
    if c is None:
        return (0, 0)
    best = max((_ATTACKS[a].damage for a in c.attacks if a in _ATTACKS), default=0)
    return (best, c.hp)


def _best_attack_cost(card_id) -> int:
    c = _CARDS.get(card_id)
    if c is None:
        return 3
    best, cost = 0, 3
    for aid in c.attacks:
        a = _ATTACKS.get(aid)
        if a and a.damage > best:
            best, cost = a.damage, len(a.energies)
    return cost


# --- the policy --------------------------------------------------------------

def _decide(obs) -> list[int]:
    select = obs.get("select") if isinstance(obs, dict) else None
    if select is None:
        return _read_deck()
    options = select.get("option") or []
    ctx = select.get("context")
    max_c = select.get("maxCount") or 1

    if ctx == _CTX_IS_FIRST:
        for i, o in enumerate(options):
            if o.get("type") == _OT_YES:
                return [i]

    if ctx == _CTX_MULLIGAN:
        for i, o in enumerate(options):
            if o.get("type") == _OT_NO:
                return [i]

    if ctx == _CTX_DRAW_COUNT:
        nums = [(o.get("number") or 0, i) for i, o in enumerate(options)
                if o.get("type") == _OT_NUMBER]
        if nums:
            return [max(nums)[1]]

    if ctx in (_CTX_SETUP_ACTIVE, _CTX_SETUP_BENCH, _CTX_SWITCH,
               _CTX_TO_ACTIVE, _CTX_TO_BENCH):
        scored = sorted(
            ((_pokemon_score(_resolve_card_id(obs, select, o)), i)
             for i, o in enumerate(options)),
            reverse=True,
        )
        take = max_c if ctx in (_CTX_SETUP_BENCH, _CTX_TO_BENCH) else 1
        return [i for _, i in scored[:min(take, len(scored))]]

    if ctx == _CTX_TO_HAND:
        scored = sorted(
            ((_ACQUIRE_RANK.get(_resolve_card_id(obs, select, o), 1), i)
             for i, o in enumerate(options)),
            reverse=True,
        )
        return [i for _, i in scored[:min(max_c, len(scored))]]

    if ctx == _CTX_HEAL:
        damaged = []
        for i, o in enumerate(options):
            pk = _resolve_pokemon(obs, o)
            if pk:
                damaged.append(((pk.get("maxHp") or 0) - (pk.get("hp") or 0), i))
        if damaged:
            return [max(damaged)[1]]

    if ctx == _CTX_MAIN:
        return _decide_main(obs, select, options)

    # Anything we don't understand: uniform random legal.
    return _legal_fallback(obs)


def _decide_main(obs, select, options) -> list[int]:
    me = _players(obs)[_my_index(obs)]
    active = (me.get("active") or [None])[0]
    active_energy = len((active or {}).get("energies") or [])
    active_needs = _best_attack_cost((active or {}).get("id")) if active else 0

    attaches = [(i, o) for i, o in enumerate(options) if o.get("type") == _OT_ATTACH]
    if attaches:
        # Fuel the active until its best attack is paid for, then the bench.
        pool = ([(i, o) for i, o in attaches if o.get("inPlayArea") == _AREA_ACTIVE]
                if active_energy < active_needs else
                [(i, o) for i, o in attaches if o.get("inPlayArea") == _AREA_BENCH])
        target = pool or attaches
        return [target[0][0]]

    plays = {}
    for i, o in enumerate(options):
        if o.get("type") == _OT_PLAY:
            cid = _resolve_card_id(obs, select, {"area": _AREA_HAND,
                                                 "index": o.get("index")})
            plays.setdefault(cid, i)
    for cid in _PLAY_PRIORITY:
        if cid in plays:
            return [plays[cid]]

    attack_opts = [(_ATTACKS.get(o.get("attackId")), i)
                   for i, o in enumerate(options) if o.get("type") == _OT_ATTACK]
    if attack_opts:
        best = max(attack_opts, key=lambda t: (t[0].damage if t[0] else 0))
        return [best[1]]

    for i, o in enumerate(options):
        if o.get("type") == _OT_END:
            return [i]
    return _legal_fallback(obs)


def _is_legal_shape(sel, obs_dict) -> bool:
    """Cheap self-check that a proposed selection fits the select contract."""
    try:
        if not isinstance(sel, list) or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in sel
        ):
            return False
        select = obs_dict.get("select") if isinstance(obs_dict, dict) else None
        if select is None:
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
        return min(min_c, n) <= len(sel) <= max_c
    except Exception:
        return False


def agent(obs_dict: dict) -> list[int]:
    """Entry point called by the competition runner. Cannot raise."""
    try:
        sel = _decide(obs_dict)
        sel = [int(x) for x in sel]
        if _is_legal_shape(sel, obs_dict):
            return sel
    except Exception:
        pass
    return _legal_fallback(obs_dict)
