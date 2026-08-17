"""v7 encoder extensions: history tokens, draw-probability features, and an
opponent-belief vector — layered ON TOP of ptcg_features.encode_decision so
the v6 encoder and shipped agents are untouched (all additive, all optional).

Design (from the 2026-07-25/26 v7 conversation):
  - HISTORY TOKENS: the last N actions as a token sequence
    (type, card-id, side-relative-to-me, recency). This is the input that
    lets attention distinguish "hoarded energy 3 turns" from "just drew it"
    — the reason attention should beat bag-sums for OPPONENT modelling.
  - DRAW FEATURES: we KNOW our own decklist; P(draw category X next / within
    k) is exact arithmetic over (deck - revealed). Marginalize over the
    Bayesian posterior for the opponent. Proven computable (session demo).
  - BELIEF VECTOR: the family posterior (per-family mass) + top-variant, so
    the net conditions on WHO it faces instead of re-deriving it.

Pure numpy + stdlib; injects the same card DB as ptcg_features via that
module's _CARDS. Import ptcg_features first and init() it.
"""

import numpy as np

import ptcg_features as _F

HIST_CAP = 16          # last N actions kept as tokens
N_LOGTYPE = 24         # engine LogType range (0..23) + unk bucket -> 25 slots
HIST_TOKEN_DIM = (N_LOGTYPE + 1) + 2 + 1  # onehot(type) + side(2) + recency(1)

# Card-category buckets for draw features (index order is the feature order).
# Verified cardType enum (from api.all_card_data 2026-07-26):
#   0=Pokemon, 1=Item, 2=Tool, 3=Supporter, 4=Stadium, 5=Basic energy,
#   6=Special energy. There is NO isEnergy attribute — energy is ct in (5,6).
DRAW_CATS = ("basic_pokemon", "evolution", "energy", "supporter", "item",
             "other")
N_DRAWCAT = len(DRAW_CATS)
# draw feature vector = per-cat [fraction_of_deck, P(>=1 in next 1), P(next 3)]
DRAW_DIM = N_DRAWCAT * 3 + 2   # + deck_size_norm + P(any_pokemon next 3)

_LOG_ATTACK, _LOG_PLAY, _LOG_ATTACH, _LOG_EVOLVE, _LOG_DRAW = 15, 10, 11, 12, 4


def _card_category(cid) -> int:
    c = _F._CARDS.get(cid)
    if not c:
        return DRAW_CATS.index("other")
    ct = getattr(c, "cardType", None)
    if ct in (5, 6):                      # basic or special energy
        return DRAW_CATS.index("energy")
    if ct == 0:
        return DRAW_CATS.index("basic_pokemon") if getattr(c, "basic", False) \
            else DRAW_CATS.index("evolution")
    if ct == 3:                           # supporter
        return DRAW_CATS.index("supporter")
    if ct == 1:                           # item
        return DRAW_CATS.index("item")
    return DRAW_CATS.index("other")       # 2=tool, 4=stadium


def build_history_tokens(events, me_i, cap=HIST_CAP):
    """events: chronological list of engine log dicts accumulated over the
    game (each has type, playerIndex, cardId). Returns (ids[cap], dense[cap,
    HIST_TOKEN_DIM], mask[cap]) — most-recent LAST, zero-padded at the front.

    Only move-bearing log types are kept (attack/play/attach/evolve/draw);
    bookkeeping logs (shuffle/turn markers) are skipped."""
    keep = (_LOG_ATTACK, _LOG_PLAY, _LOG_ATTACH, _LOG_EVOLVE, _LOG_DRAW)
    acts = [e for e in events if e.get("type") in keep]
    acts = acts[-cap:]
    ids = np.zeros(cap, dtype=np.int64)
    dense = np.zeros((cap, HIST_TOKEN_DIM), dtype=np.float32)
    mask = np.zeros(cap, dtype=bool)
    n = len(acts)
    for j, e in enumerate(acts):
        slot = cap - n + j                       # right-align: recent last
        t = e.get("type")
        cid = e.get("cardId") or 0
        ids[slot] = cid if 0 <= cid < _F.CARD_VOCAB else 0
        ti = t if isinstance(t, int) and 0 <= t < N_LOGTYPE else N_LOGTYPE
        dense[slot, ti] = 1.0
        side = 0 if e.get("playerIndex") == me_i else 1
        dense[slot, (N_LOGTYPE + 1) + side] = 1.0
        dense[slot, -1] = (j + 1) / n            # recency in (0,1], newest ~1
        mask[slot] = True
    return ids, dense, mask


def draw_features(my_deck, me):
    """Exact draw odds over our KNOWN deck. my_deck = full 60 card ids;
    me = our player observation. Returns a DRAW_DIM float vector.

    P(next draw in category C) = remaining(C)/unseen; P(>=1 in k draws)
    = 1-(1-p)^k approx (sampling w/o replacement, close enough as a feature).
    """
    from collections import Counter
    seen = []
    for z in ("hand", "discard"):
        seen += [c.get("id") for c in (me.get(z) or []) if c]
    for pk in (me.get("active") or []) + (me.get("bench") or []):
        if pk:
            seen.append(pk.get("id"))
            for k in ("energyCards", "tools", "preEvolution"):
                seen += [c.get("id") for c in (pk.get(k) or []) if c]
    remaining = Counter(my_deck)
    remaining.subtract(Counter(seen))
    # unseen space = deck cards not visible; prizes are unknown-but-in-space
    deck_ct = me.get("deckCount") or 0
    n_prize = len(me.get("prize") or [])
    unseen = max(1, deck_ct + n_prize)
    cat_rem = np.zeros(N_DRAWCAT, dtype=np.float32)
    for cid, cnt in remaining.items():
        if cnt > 0:
            cat_rem[_card_category(cid)] += cnt
    feats = []
    p_any_pkmn = 0.0
    for ci in range(N_DRAWCAT):
        frac = cat_rem[ci] / unseen
        p1 = min(1.0, cat_rem[ci] / unseen)
        p3 = 1.0 - (1.0 - min(1.0, p1)) ** 3
        feats += [min(1.0, frac), p1, p3]
        if DRAW_CATS[ci] in ("basic_pokemon", "evolution"):
            p_any_pkmn = max(p_any_pkmn, p3)
    feats.append(min(1.0, deck_ct / 60.0))
    feats.append(p_any_pkmn)
    return np.array(feats, dtype=np.float32)


def encode_decision_v7(obs, my_deck=None, history_events=None,
                       opp_belief=None, oracle_hand=None):
    """v6 encode_decision + optional v7 tokens/features. Backward compatible:
    with no v7 args it returns the v6 dict plus zero-filled v7 slots so one
    net architecture can consume both."""
    # oracle_hand only exists on the newer encoder; call defensively so this
    # wrapper works in agent dirs carrying an older ptcg_features copy
    if oracle_hand is not None:
        enc = _F.encode_decision(obs, oracle_hand=oracle_hand)
    else:
        enc = _F.encode_decision(obs)
    cur = obs.get("current") or {}
    me_i = cur.get("yourIndex") or 0
    me = (cur.get("players") or [{}, {}])[me_i]

    if history_events is not None:
        h_ids, h_dense, h_mask = build_history_tokens(history_events, me_i)
    else:
        h_ids = np.zeros(HIST_CAP, dtype=np.int64)
        h_dense = np.zeros((HIST_CAP, HIST_TOKEN_DIM), dtype=np.float32)
        h_mask = np.zeros(HIST_CAP, dtype=bool)
    enc["hist_ids"], enc["hist_dense"], enc["hist_mask"] = h_ids, h_dense, h_mask

    enc["draw_feats"] = (draw_features(my_deck, me) if my_deck is not None
                         else np.zeros(DRAW_DIM, dtype=np.float32))
    enc["belief"] = (np.asarray(opp_belief, dtype=np.float32)
                     if opp_belief is not None
                     else np.zeros(_BELIEF_DIM, dtype=np.float32))
    return enc


# family posterior (9 families incl. 'other') + top-variant top-3 hint (1)
_BELIEF_DIM = 10
