"""Shared observation/option encoder for imitation nets and search priors.

Pure numpy + stdlib. The card database is injected via init(cards, attacks)
— pass the dicts built from cg.api — so this file has no engine import and
can be copied verbatim into an agent directory at package time.

encode_decision(obs_dict) -> dict of arrays:
    dense        float32 [DENSE_DIM]        board/context scalars + one-hots
    active_ids   int64   [2]                my/opp active card ids (0 = none)
    bags         list of 5 int64 arrays     my hand / my discard / opp discard
                                            / my board / opp board card ids
    opt_dense    float32 [n_opts, OPT_DIM]  per-option scalars + one-hots
    opt_ids      int64   [n_opts]           per-option resolved card id (0 = n/a)

Only meaningful for single-pick decisions; callers filter on
minCount == maxCount == 1.
"""

import numpy as np

CARD_VOCAB = 1300
N_CONTEXT = 50   # 49 known + unk bucket
N_SELTYPE = 12   # 11 known + unk
N_OPTTYPE = 18   # 17 known + unk
DENSE_DIM = 14 + 10 + 5 + 5 + 2 + N_CONTEXT + N_SELTYPE  # = 98
OPT_DIM = N_OPTTYPE + 13                                  # = 31
BAG_NAMES = ("my_hand", "my_discard", "opp_discard", "my_board", "opp_board")
BAG_CAPS = (20, 40, 40, 16, 16)
# Oracle training only: a 6th bag carrying the opponent's TRUE hand
# (reconstructed from replays). Runtime agents never see it.
ORACLE_BAG = "opp_hand_true"
ORACLE_CAP = 20

_CARDS: dict = {}
_ATTACKS: dict = {}
# Attacks whose printed damage is 0 but scales at runtime (extend as needed).
_DYNAMIC_DAMAGE = {1072: lambda hand_n: 20 * hand_n}  # Powerful Hand


def init(cards: dict, attacks: dict) -> None:
    global _CARDS, _ATTACKS
    _CARDS, _ATTACKS = cards, attacks


def _clip01(x) -> float:
    return 0.0 if x is None else max(0.0, min(1.0, float(x)))


def _onehot(n: int, i) -> np.ndarray:
    v = np.zeros(n, dtype=np.float32)
    idx = i if isinstance(i, int) and 0 <= i < n - 1 else n - 1
    v[idx] = 1.0
    return v


def _pk_ids(ps) -> list[int]:
    out = []
    for pk in (ps.get("active") or []) + (ps.get("bench") or []):
        if pk:
            out.append(pk.get("id") or 0)
            for key in ("energyCards", "tools", "preEvolution"):
                out += [c.get("id") or 0 for c in (pk.get(key) or []) if c]
    return out


def _status_flags(ps) -> list[float]:
    return [1.0 if ps.get(k) else 0.0
            for k in ("poisoned", "burned", "asleep", "paralyzed", "confused")]


def _active_feats(ps) -> tuple[list[float], int]:
    act = (ps.get("active") or [None])
    act = act[0] if act else None
    if not act:
        return [0.0, 0.0, 0.0, 0.0, 0.0], 0
    max_hp = act.get("maxHp") or 0
    return ([1.0,
             _clip01((act.get("hp") or 0) / max_hp) if max_hp else 0.0,
             _clip01(max_hp / 300.0),
             _clip01(len(act.get("energies") or []) / 4.0),
             1.0 if act.get("appearThisTurn") else 0.0],
            act.get("id") or 0)


def _resolve_card_id(obs, select, opt):
    area, idx = opt.get("area"), opt.get("index")
    if area is None or idx is None:
        return 0
    if area == 1:  # deck listing attached to the select
        deck = select.get("deck")
        if deck and 0 <= idx < len(deck) and deck[idx]:
            return deck[idx].get("id") or 0
        return 0
    cur = obs.get("current") or {}
    p = opt.get("playerIndex")
    if p is None:
        p = cur.get("yourIndex") or 0
    try:
        ps = (cur.get("players") or [{}, {}])[p]
    except Exception:
        return 0
    zone = {2: ps.get("hand"), 3: ps.get("discard"),
            4: ps.get("active"), 5: ps.get("bench")}.get(area)
    if zone and 0 <= idx < len(zone) and zone[idx]:
        return zone[idx].get("id") or 0
    return 0


def _resolve_target(obs, opt):
    area, idx = opt.get("inPlayArea"), opt.get("inPlayIndex")
    if area is None or idx is None:
        return None
    cur = obs.get("current") or {}
    p = opt.get("playerIndex")
    if p is None:
        p = cur.get("yourIndex") or 0
    try:
        ps = (cur.get("players") or [{}, {}])[p]
    except Exception:
        return None
    zone = {4: ps.get("active"), 5: ps.get("bench")}.get(area)
    if zone and 0 <= idx < len(zone):
        return zone[idx]
    return None


def encode_decision(obs: dict, oracle_hand: list[int] | None = None) -> dict:
    cur = obs.get("current") or {}
    select = obs.get("select") or {}
    me_i = cur.get("yourIndex") or 0
    players = cur.get("players") or [{}, {}]
    me, opp = players[me_i], players[1 - me_i]

    scalars = [
        _clip01((cur.get("turn") or 0) / 50.0),
        _clip01(len(me.get("prize") or []) / 6.0),
        _clip01(len(opp.get("prize") or []) / 6.0),
        _clip01((me.get("deckCount") or 0) / 60.0),
        _clip01((opp.get("deckCount") or 0) / 60.0),
        _clip01((me.get("handCount") or 0) / 15.0),
        _clip01((opp.get("handCount") or 0) / 15.0),
        _clip01(len(me.get("bench") or []) / 5.0),
        _clip01(len(opp.get("bench") or []) / 5.0),
        1.0 if cur.get("energyAttached") else 0.0,
        1.0 if cur.get("supporterPlayed") else 0.0,
        1.0 if cur.get("stadiumPlayed") else 0.0,
        1.0 if cur.get("retreated") else 0.0,
        1.0 if cur.get("firstPlayer") == me_i else 0.0,
    ]
    my_act, my_act_id = _active_feats(me)
    opp_act, opp_act_id = _active_feats(opp)
    counts = [_clip01((select.get("minCount") or 0) / 5.0),
              _clip01((select.get("maxCount") or 0) / 5.0)]

    dense = np.concatenate([
        np.array(scalars + _status_flags(me) + _status_flags(opp)
                 + my_act + opp_act + counts, dtype=np.float32),
        _onehot(N_CONTEXT, select.get("context")),
        _onehot(N_SELTYPE, select.get("type")),
    ])

    hand_ids = [c.get("id") or 0 for c in (me.get("hand") or []) if c]
    bags = [
        np.array(hand_ids[:BAG_CAPS[0]], dtype=np.int64),
        np.array([c.get("id") or 0 for c in (me.get("discard") or [])
                  if c][:BAG_CAPS[1]], dtype=np.int64),
        np.array([c.get("id") or 0 for c in (opp.get("discard") or [])
                  if c][:BAG_CAPS[2]], dtype=np.int64),
        np.array(_pk_ids(me)[:BAG_CAPS[3]], dtype=np.int64),
        np.array(_pk_ids(opp)[:BAG_CAPS[4]], dtype=np.int64),
    ]

    options = select.get("option") or []
    hand_n = me.get("handCount") or 0
    opt_dense = np.zeros((len(options), OPT_DIM), dtype=np.float32)
    opt_ids = np.zeros(len(options), dtype=np.int64)
    for i, o in enumerate(options):
        t = o.get("type")
        row = [0.0] * 13
        cid = 0
        if t == 13:  # ATTACK
            aid = o.get("attackId")
            a = _ATTACKS.get(aid)
            dmg = float(a.damage) if a else 0.0
            if aid in _DYNAMIC_DAMAGE:
                dmg = float(_DYNAMIC_DAMAGE[aid](hand_n))
            row[0] = _clip01(dmg / 300.0)
            row[1] = _clip01((len(a.energies) if a else 0) / 4.0)
        elif t == 0:  # NUMBER
            row[2] = _clip01((o.get("number") or 0) / 10.0)
        else:
            cid = _resolve_card_id(obs, select, o)
            row[3] = 1.0 if cid else 0.0
        area = o.get("area")
        area_slot = {2: 0, 1: 1, 3: 2, 4: 3, 5: 3}.get(area, 4)
        row[4 + area_slot] = 1.0
        tgt = _resolve_target(obs, o)
        if tgt:
            row[9] = 1.0
            mx = tgt.get("maxHp") or 0
            row[10] = _clip01((tgt.get("hp") or 0) / mx) if mx else 0.0
            row[11] = _clip01(len(tgt.get("energies") or []) / 4.0)
            row[12] = 1.0 if o.get("inPlayArea") == 4 else 0.0
        opt_dense[i, :N_OPTTYPE] = _onehot(
            N_OPTTYPE, t if isinstance(t, int) else None)
        opt_dense[i, N_OPTTYPE:] = row
        opt_ids[i] = cid if 0 <= cid < CARD_VOCAB else 0

    out = {"dense": dense,
           "active_ids": np.array([my_act_id, opp_act_id], dtype=np.int64),
           "bags": bags, "opt_dense": opt_dense, "opt_ids": opt_ids}
    if oracle_hand is not None:
        out["bags"] = bags + [np.array(oracle_hand[:ORACLE_CAP],
                                       dtype=np.int64)]
    return out
