"""ismcts_pilot — determinized UCT search over the engine's forward model.

Per real decision: sample D determinizations of hidden zones (opponent deck
inferred by matching revealed cards against bundled meta lists, else mirror),
run UCT on each via search_begin/search_step, aggregate root visit counts,
play the most-visited action. Rollouts and the opponent's in-tree moves use
the v2 rule policy ("swallowed"), or uniform random when rollout.cfg says
`rollout=random` — that's the A/B lever.

Fast paths keep the clock safe: deck phase, single-option, and multi-pick
decisions never search; total think time is tracked and the budget collapses
if the game runs long. Every failure anywhere falls back to the rule policy,
which itself cannot raise.
"""

import json
import math
import os
import random
import sys
import time
from collections import Counter

try:  # kaggle-environments exec()s this file: __file__ does not exist there
    _DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _DIR = "/kaggle_simulations/agent"
    if not os.path.isdir(_DIR):
        _DIR = os.getcwd()
if _DIR not in sys.path:  # sibling imports must work wherever we're loaded from
    sys.path.insert(0, _DIR)

import policy  # noqa: E402

try:
    from cg import api as _api
    import ctypes as _ct
except Exception:
    _api = None

# --- config -------------------------------------------------------------------
_CFG = {"rollout": "v2", "budget": "0.5", "determinizations": "2",
        "rollout_depth": "10", "ucb_c": "1.1", "prior_weight": "0.55",
        "min_visits": "8", "prior": "policy", "eval": "heuristic",
        "race_depth": "0", "opp_conf": "0.8", "opp_min_reveal": "6"}
try:
    with open(os.path.join(_DIR, "rollout.cfg")) as f:
        for line in f:
            if "=" in line:
                k, v = line.split("=", 1)
                _CFG[k.strip()] = v.strip()
except Exception:
    pass
_ROLLOUT_RANDOM = _CFG["rollout"].lower() == "random"
_BUDGET = float(_CFG["budget"])
_N_DET = int(_CFG["determinizations"])
_SIMS = int(_CFG.get("sims", "0") or "0")  # >0 = fixed sim count per det
_ROLLOUT_DEPTH = int(_CFG["rollout_depth"])
_UCB_C = float(_CFG["ucb_c"])
_PRIOR_W = float(_CFG["prior_weight"])
_MIN_VISITS = int(_CFG["min_visits"])
if _CFG.get("draw_term") == "on":       # v7 outs term in the heuristic eval
    policy._DRAW_TERM_W = float(_CFG.get("draw_term_w", "0.05"))
# v7 adaptive time: scale the per-decision budget by decision importance
_ADAPTIVE = _CFG.get("adaptive") == "on"
_ADAPT_MIN = float(_CFG.get("adapt_min", "0.3"))
_ADAPT_MAX = float(_CFG.get("adapt_max", "3.0"))
# Exact lethal probe (flag: lethal=on; default OFF). SMOKE-TEST LOCALLY AND
# GATE ON A FIELD GAUNTLET BEFORE SHIPPING ON — see _find_lethal.
_LETHAL = _CFG.get("lethal") == "on"

# Opponent-deck library for determinization: every unique deck harvested from
# ladder replays, with sighting counts as a sampling prior. Falls back to the
# small scouted set, then to a mirror assumption, if files are missing.
# Family keywords for the archetype-confidence gate; slugs must match the
# per-family opponent nets' filenames (opp_fam_<slug>.npz).
_FAMILY_KEYS = (("archaludon", "Archaludon"), ("crustle", "Crustle"),
                ("lucario", "Lucario"), ("rocket", "Team Rocket"),
                ("grimmsnarl", "Grimmsnarl"), ("dragapult", "Dragapult"),
                ("alakazam", "Alakazam"), ("bellibolt", "Bellibolt"))


def _family_of(ids) -> str:
    try:
        pk = Counter()
        for cid in ids:
            c = policy._CARDS.get(cid)
            if c and c.cardType == 0:
                pk[c.name] += 1
        sig = "/".join(n for n, cnt in pk.most_common(3) if cnt >= 3)
        for slug, key in _FAMILY_KEYS:
            if key in sig:
                return slug
    except Exception:
        pass
    return "other"


_LIBRARY: list[dict] = []
try:
    with open(os.path.join(_DIR, "deck_library.json")) as f:
        for d in json.load(f)["decks"]:
            _LIBRARY.append({"counter": Counter(d["ids"]), "list": d["ids"],
                             "count": max(1, d.get("count") or 1),
                             "fam": _family_of(d["ids"])})
except Exception:
    try:
        with open(os.path.join(_DIR, "meta_decks.json")) as f:
            for ids in json.load(f).values():
                _LIBRARY.append({"counter": Counter(ids), "list": ids,
                                 "count": 1, "fam": _family_of(ids)})
    except Exception:
        pass

# Optional learned prior/evaluator (AlphaZero shape). Degrades to the rule
# policy prior + heuristic eval if anything is missing. A second net — a
# behavior model of the ladder population (winners AND losers) — can play the
# opponent's tree nodes: best-responding to how opponents actually play,
# rather than assuming they play like us (opp_prior=net2 in rollout.cfg).
_NET = None
_ONET = None
_FAMNETS: dict = {}  # slug -> NetInfer, from opp_fam_<slug>.npz beside us
if _CFG.get("prior") == "net" or _CFG.get("eval") == "net" \
        or _CFG.get("opp_prior") in ("net2", "auto"):
    try:
        import ptcg_features as _F
        from net_infer import NetInfer as _NetInfer

        _F.init(policy._CARDS, policy._ATTACKS)
        _NET = _NetInfer(os.path.join(_DIR, "weights.npz"))
        if _CFG.get("opp_prior") in ("net2", "auto"):
            _ONET = _NetInfer(os.path.join(_DIR, "opponent_weights.npz"))
        if _CFG.get("opp_prior") == "auto":
            for fn in os.listdir(_DIR):
                if fn.startswith("opp_fam_") and fn.endswith(".npz"):
                    try:
                        _FAMNETS[fn[8:-4]] = _NetInfer(
                            os.path.join(_DIR, fn))
                    except Exception:
                        pass
    except Exception:
        if _NET is None:
            _NET = None
        _ONET = None
        _FAMNETS = {}

# Optional dedicated evaluator net (e.g. a self-play-trained value head)
# separate from the prior net: eval_weights.npz beside the agent.
_VNET = None
if _CFG.get("eval") in ("net", "blend"):
    try:
        _VNET = _NetInfer(os.path.join(_DIR, "eval_weights.npz"))
    except Exception:
        _VNET = _NET  # fall back to the prior net's value head

# Optional attention net (58.0% val top-1 vs the bag-MLP's 55.1% on identical
# shards). It costs 1.68ms/decision vs the MLP's 0.30ms, so `attn=root` uses
# it only where one call decides the move — the confidence-gate fallback and
# the root prior — leaving the cheap MLP for in-tree expansion where call
# volume, not per-call quality, sets the simulation count.
_ANET = None
if _CFG.get("attn") in ("root", "all") \
        or _CFG.get("eval") in ("attn", "attn_blend") \
        or _CFG.get("fallback") == "attn":
    try:
        from attn_infer import AttnInfer as _AttnInfer

        _ANET = _AttnInfer(os.path.join(_DIR, "attn_weights.npz"))
    except Exception:
        _ANET = None


def _net_forward(obs, net=None):
    """(probs, value) from a net, or None on any failure."""
    net = net if net is not None else _NET
    if net is None:
        return None
    try:
        return net.forward(_F.encode_decision(obs))
    except Exception:
        return None

_think_total = 0.0  # cumulative seconds spent searching this process


def _move(obs) -> list[int]:
    """One policy move (rollout flavor per config)."""
    return policy._legal_fallback(obs) if _ROLLOUT_RANDOM else policy.agent(obs)


def _fallback_move(obs) -> list[int]:
    """Move played when search gathered no real evidence (thin trees).

    fallback=net plays the imitation MLP's argmax; fallback=attn plays the
    ATTENTION net's argmax. Field test (2026-07-25): attention as a DIRECT
    policy beats the MLP +4.5pp (62.2 vs 57.7) — and the gate-defer path is
    direct policy play, exactly where that edge lands (it washed out when
    attention was used as a search PRIOR). Rollouts keep the fast rule
    policy; only this gate-defer move changes."""
    fb = _CFG.get("fallback")
    net = _ANET if (fb == "attn" and _ANET is not None) else \
        (_NET if fb in ("net", "attn") else None)
    if net is not None:
        try:
            out = _net_forward(obs, net)
            if out is not None:
                probs = out[0]
                n = len((obs.get("select") or {}).get("option") or [])
                if n and len(probs) >= 1:
                    best = max(range(min(n, len(probs))),
                               key=lambda i: probs[i])
                    return [best]
        except Exception:
            pass
    return _move(obs)


# --- fast search_step: raw dicts, no dataclass conversion ---------------------

def _fast_step(search_id: int, sel: list[int]) -> dict:
    bs = _api.lib.SearchStep(_api.agent_ptr, search_id,
                             (_ct.c_int * len(sel))(*sel), len(sel))
    d = json.loads(bs.decode())
    if d.get("error"):
        raise ValueError(f"search_step error {d['error']}")
    return d["state"]  # {"observation": {...}, "searchId": int}


# --- determinization -----------------------------------------------------------

def _visible_ids(ps) -> list[int]:
    out = []
    for pk in (ps.get("active") or []) + (ps.get("bench") or []):
        if pk:
            out.append(pk["id"])
            for key in ("energyCards", "tools", "preEvolution"):
                out += [c["id"] for c in (pk.get(key) or []) if c]
    out += [c["id"] for c in (ps.get("discard") or []) if c]
    out += [c["id"] for c in (ps.get("prize") or []) if c]
    if ps.get("hand") is not None:
        out += [c["id"] for c in ps["hand"] if c]
    return out


def _unseen(full: list[int], seen: list[int]) -> list[int]:
    pool = Counter(full)
    pool.subtract(Counter(seen))
    out = []
    for cid, n in pool.items():
        out += [cid] * max(0, n)
    random.shuffle(out)
    return out


def _guess_opp_deck(revealed: list[int]) -> list[int]:
    """Sample a plausible opponent deck from the harvested library.

    Decks that could legally contain everything revealed are sampled by
    ladder frequency (so successive determinizations explore different
    plausible decks). If nothing is fully consistent, take the CLOSEST deck
    by overlap — never a blind mirror. With no reveals yet, the frequency
    prior itself is the best guess. Mirror only if the library is missing.
    """
    if not _LIBRARY:
        return list(policy._read_deck())
    rev = Counter(revealed)
    consistent, weights = [], []
    closest, closest_score = None, -1
    for d in _LIBRARY:
        dc = d["counter"]
        if all(dc.get(c, 0) >= n for c, n in rev.items()):
            consistent.append(d)
            weights.append(d["count"])
        else:
            score = sum(min(n, dc.get(c, 0)) for c, n in rev.items())
            if score > closest_score:
                closest_score, closest = score, d
    if consistent:
        return list(random.choices(consistent, weights=weights, k=1)[0]["list"])
    return list(closest["list"])


# --- Shadow v2: online opponent-behavior tracking --------------------------
# The mirror A/B measured the cost of getting this wrong: best-responding to a
# population model against an opponent who is NOT population-like cost ~8.6pp.
# So the model's influence is scaled by evidence that it actually fits THIS
# opponent, not merely by how confident the deck posterior is.
_PROFILES = {}
try:
    with open(os.path.join(_DIR, "behavior_profiles.json")) as f:
        _PROFILES = json.load(f)
except Exception:
    _PROFILES = {}

# observed opponent action counts this game (log-derived, deduped)
_OBS = {"seen": set(), "turns": 0, "attack": 0, "play": 0, "attach": 0,
        "evolve": 0, "last_turn": -1}
_LOG_ATTACK, _LOG_PLAY, _LOG_ATTACH, _LOG_EVOLVE = 15, 10, 11, 12


def _reset_observer():
    _OBS.update({"seen": set(), "turns": 0, "attack": 0, "play": 0,
                 "attach": 0, "evolve": 0, "last_turn": -1})


def _observe_opponent(obs):
    """Accumulate the opponent's visible actions from the log stream.

    Logs repeat across observations, so every entry is deduped by
    (turn, type, serial, cardId) before counting."""
    try:
        cur = obs["current"]
        turn = cur.get("turn") or 0
        opp_i = 1 - (cur.get("yourIndex") or 0)
        if turn < _OBS["last_turn"]:  # new game in the same process
            _reset_observer()
        _OBS["last_turn"] = turn
        for lg in obs.get("logs") or []:
            if lg.get("playerIndex") != opp_i:
                continue
            t = lg.get("type")
            if t not in (_LOG_ATTACK, _LOG_PLAY, _LOG_ATTACH, _LOG_EVOLVE):
                continue
            key = (turn, t, lg.get("serial"), lg.get("cardId"))
            if key in _OBS["seen"]:
                continue
            _OBS["seen"].add(key)
            _OBS[{_LOG_ATTACK: "attack", _LOG_PLAY: "play",
                  _LOG_ATTACH: "attach", _LOG_EVOLVE: "evolve"}[t]] += 1
            if t == _LOG_ATTACK:
                _OBS["turns"] = max(_OBS["turns"], 1)
    except Exception:
        pass


def _play_strength() -> float:
    """Online opponent PLAY-QUALITY estimate in [0,1] (0.5 = unknown).

    The fix for Shadow's failure: trait-fit measures how TYPICAL an opponent
    is; this measures how STRONG they are — the axis that told sbc clones
    (strong) apart from the average population the model predicts. Signals
    (public info only): (1) missed KOs — a lethal was available on their
    active but our active survived, unambiguous mistake; (2) attack
    efficiency — energised attacker but the turn passed without an attack.
    High = strong (efficient) → trust the population model LESS.
    Proxy from existing tracking: attack efficiency = fraction of the
    opponent's turns that produced an attack. Weak players waste turns
    (energised attacker, no swing); strong/efficient players don't. Conflates
    deck-aggression with skill, so it is normalised against the family's
    profiled aggression (a Rocket that attacks every turn is normal, not
    strong). Experimental — validated ONLY by the two-ended field gauntlet
    (strong sbc field: should read high → play straight; weak rule-pilot
    field: should read low → trap)."""
    opp_turns = _OBS["last_turn"] // 2
    if opp_turns < 3:
        return 0.5
    eff = min(1.0, _OBS["attack"] / opp_turns)
    fam_aggr = 0.27                              # population mean aggression
    if _PROFILES and _cur_fam[0]:
        prof = (_PROFILES.get("by_family") or {}).get(_cur_fam[0])
        if prof and "aggression" in prof:
            fam_aggr = max(0.05, prof["aggression"]["mean"])
    # efficiency relative to what THIS deck normally does; >1 => above par
    rel = eff / fam_aggr
    return max(0.0, min(1.0, 0.5 * rel))          # 0.5 at par, ->1 above par


_cur_fam = [None]   # family of the current opponent (set in _search)


def _trait_fit(fam) -> float:
    """How population-like is THIS opponent so far, in [0,1]?

    Compares online per-turn rates against the family's profiled means.
    Returns 0.5 (uninformative) until enough of their turns are observed —
    early-game evidence cannot certify a behavioral match.
    """
    if not _PROFILES or not fam:
        return 0.5
    prof = (_PROFILES.get("by_family") or {}).get(fam)
    if not prof:
        return 0.5
    turns = max(1, (_OBS["last_turn"] + 1) // 2)
    if turns < 3:
        return 0.5
    obs_rates = {"aggression": _OBS["attack"] / turns,
                 "tempo": _OBS["attach"] / turns}
    dist, n = 0.0, 0
    for k, v in obs_rates.items():
        if k in prof:
            spread = max(0.05, prof[k].get("std") or 0.1)
            dist += min(2.0, abs(v - prof[k]["mean"]) / spread)
            n += 1
    if not n:
        return 0.5
    return max(0.0, 1.0 - (dist / n) / 2.0)


# Which net plays the opponent's tree nodes THIS decision (set per _search).
_CUR_ONET = None
_CUR_BLEND = 0.0  # level-k weight on the opponent model (0 = play like us)


def _pick_opp_net(revealed: list[int]):
    """Archetype-confidence gate (opp_prior=auto): posterior over deck
    FAMILIES from revealed-card-consistent library decks, frequency-weighted.
    The posterior sharpens as more cards are revealed; a minimum-reveal floor
    stops the frequency prior from faking confidence on turn 1. Confident +
    family net bundled -> best-respond to how THAT archetype's pilots
    actually play (trap-laying); otherwise the generic population net.

    Returns (net, family, confidence) — net may be None (use our own).
    """
    if _CFG.get("opp_prior") != "auto":
        return _ONET, None, 0.0
    try:
        if not _LIBRARY:
            return _ONET, None, 0.0
        rev = Counter(revealed)
        if sum(rev.values()) < int(_CFG["opp_min_reveal"]):
            return _ONET, None, 0.0
        # Bayesian posterior: frequency prior x multivariate-hypergeometric
        # likelihood (a deck running 4 copies of a revealed card is likelier
        # to have shown it than a 2-copy deck). Measured on 600 replayed
        # games: +2-3pp exact-variant top-1 over hard containment, better
        # calibrated confidence.
        logws = []
        for d in _LIBRARY:
            dc = d["counter"]
            if not all(dc.get(c, 0) >= n for c, n in rev.items()):
                continue
            lw = math.log(d["count"])
            for c, k in rev.items():
                lw += math.log(math.comb(dc[c], k))
            logws.append((lw, d["fam"]))
        if not logws:
            return _ONET, None, 0.0
        mx = max(lw for lw, _ in logws)
        fam_mass = Counter()
        total = 0.0
        for lw, fam_d in logws:
            w = math.exp(lw - mx)
            fam_mass[fam_d] += w
            total += w
        if total <= 0:
            return _ONET, None, 0.0
        fam, mass = fam_mass.most_common(1)[0]
        conf = mass / total
        if conf >= float(_CFG["opp_conf"]) and fam in _FAMNETS:
            return _FAMNETS[fam], fam, conf
        return _ONET, fam, conf
    except Exception:
        return _ONET, None, 0.0


def _shadow_weight(fam, deck_conf, probs) -> float:
    """Level-k blend weight on the opponent model (0 = assume they play like
    us; 1 = assume they play like the modelled population).

    Multiplies the independent evidence the design review called for:
    deck certainty x behavioral fit x prediction sharpness. Any one of them
    being weak pulls the search back toward the safe rational assumption —
    which is what the mirror A/B showed we need."""
    if _CFG.get("shadow") != "on":
        return 1.0 if _CUR_ONET is not None else 0.0
    factors = [min(1.0, max(0.0, deck_conf)), _trait_fit(fam)]
    if probs is not None and len(probs) > 1:
        # sharp predictions are actionable; near-uniform ones are not
        p = [max(1e-9, float(x)) for x in probs]
        s = sum(p)
        p = [x / s for x in p]
        ent = -sum(x * math.log(x) for x in p) / math.log(len(p))
        factors.append(max(0.0, 1.0 - ent))
    if _CFG.get("strength") == "on":
        # STRONG opponents deviate from the population average toward optimal
        # play, so the population model predicts them worst — trust it LESS as
        # measured strength rises. This is the axis trait-fit was blind to.
        factors.append(max(0.0, 1.0 - _play_strength()))
    # Geometric mean, not a product: each signal can still VETO (a zero
    # zeroes the weight) but independent moderate evidence does not multiply
    # down to an unusable trust of ~0 on realistic option counts.
    if any(f <= 0.0 for f in factors):
        return 0.0
    prod = 1.0
    for f in factors:
        prod *= f
    return max(0.0, min(1.0, prod ** (1.0 / len(factors))))


def _determinize(obs):
    cur = obs["current"]
    me_i = cur["yourIndex"]
    me, opp = cur["players"][me_i], cur["players"][1 - me_i]

    my_unseen = _unseen(policy._read_deck(), _visible_ids(me))
    n_prize = len(me.get("prize") or [])
    my_prize, my_deck = my_unseen[:n_prize], my_unseen[n_prize:]

    opp_seen = _visible_ids(opp)
    opp_unseen = _unseen(_guess_opp_deck(opp_seen), opp_seen)
    need = (opp.get("handCount") or 0) + len(opp.get("prize") or []) \
        + (opp.get("deckCount") or 0)
    while len(opp_unseen) < need:  # bad guess: pad with copies of itself
        opp_unseen += opp_unseen or [policy._read_deck()[0]]
    n_h = opp.get("handCount") or 0
    n_p = len(opp.get("prize") or [])
    opp_hand = opp_unseen[:n_h]
    opp_prize = opp_unseen[n_h:n_h + n_p]
    opp_deck = opp_unseen[n_h + n_p:]

    opp_active = []
    act = opp.get("active") or []
    if act and act[0] is None:  # face-down active must be predicted
        basics = [cid for cid in opp_hand + opp_deck
                  if policy._CARDS.get(cid) and policy._CARDS[cid].basic]
        opp_active = [basics[0] if basics else policy._read_deck()[0]]
    return my_deck, my_prize, opp_deck, opp_prize, opp_hand, opp_active


# --- UCT -----------------------------------------------------------------------

class _Node:
    __slots__ = ("sid", "obs", "mover", "acts", "untried", "children",
                 "N", "W", "terminal", "prior")

    def __init__(self, state, my_index, root=False):
        self.sid = state["searchId"]
        self.obs = state["observation"]
        cur = self.obs["current"]
        res = cur["result"]
        self.terminal = None if res == -1 else (1.0 if res == my_index else -1.0)
        self.mover = cur["yourIndex"]
        sel = self.obs.get("select") or {}
        n = len(sel.get("option") or [])
        single = sel.get("minCount") == 1 and sel.get("maxCount") == 1
        self.acts = list(range(n)) if (single and not self.terminal) else []
        random.shuffle(self.acts)
        # PUCT-style prior: the rule policy's move carries most of the mass so
        # thin trees start from the rules instead of uniform noise. The policy
        # move is also expanded first.
        self.prior = {}
        if self.acts:
            net_out = None
            if _CFG.get("prior") == "net":
                # Opponent nodes get the behavior model when available: best
                # response to how they actually play. _CUR_ONET is the
                # per-decision pick (generic population net, or the inferred
                # archetype's family net under opp_prior=auto).
                opp_node = (_CUR_ONET is not None
                            and self.mover != my_index)
                own_net = _NET
                if _ANET is not None and not opp_node \
                        and (root or _CFG.get("attn") == "all"):
                    own_net = _ANET  # attention where it is affordable
                net_out = _net_forward(self.obs,
                                       _CUR_ONET if opp_node else own_net)
                if opp_node and _CUR_BLEND < 0.999 and net_out is not None:
                    # Level-k: interpolate between "they play like the
                    # population" (L0) and "they play like us" (L1).
                    own = _net_forward(self.obs, _NET)
                    if own is not None:
                        w = _CUR_BLEND
                        net_out = ([w * a + (1 - w) * b
                                    for a, b in zip(net_out[0], own[0])],
                                   net_out[1])
            if net_out is not None:
                probs = net_out[0]
                self.prior = {a: float(probs[a]) for a in self.acts
                              if a < len(probs)}
                # expansion pops from the end: order ascending by prior
                self.acts.sort(key=lambda a: self.prior.get(a, 0.0))
            elif _ROLLOUT_RANDOM:  # clean ablation: uniform, no v2 leak
                self.prior = {a: 1.0 / len(self.acts) for a in self.acts}
            else:
                rest = (1.0 - _PRIOR_W) / len(self.acts)
                self.prior = {a: rest for a in self.acts}
                try:
                    pmove = policy.agent(self.obs)
                    if pmove and pmove[0] in self.prior:
                        self.prior[pmove[0]] += _PRIOR_W
                        self.acts.remove(pmove[0])
                        self.acts.append(pmove[0])  # popped first by expansion
                except Exception:
                    pass
        self.untried = list(self.acts)
        self.children = {}
        self.N = 0
        self.W = 0.0


def _advance_forced(state, my_index):
    """Step through non-branching decisions (multi-pick, single-option) with
    the rollout policy so the tree only holds real single-pick choices."""
    for _ in range(50):
        obs = state["observation"]
        if obs["current"]["result"] != -1:
            return state
        sel = obs.get("select") or {}
        opts = sel.get("option") or []
        single = sel.get("minCount") == 1 and sel.get("maxCount") == 1
        if single and len(opts) > 1:
            return state
        mv = [0] if (single and len(opts) == 1) else _move(obs)
        state = _fast_step(state["searchId"], mv)
    return state


def _rollout(state, my_index) -> float:
    depth = _ROLLOUT_DEPTH
    if _CFG.get("race_depth") == "1":
        # Deck-out races need horizon: when either deck runs low, shallow
        # rollouts can't see who decks out first — extend to look ahead.
        try:
            players = state["observation"]["current"]["players"]
            if min((p.get("deckCount") or 60) for p in players) <= 16:
                depth *= 3
        except Exception:
            pass
    for _ in range(depth):
        obs = state["observation"]
        if obs["current"]["result"] != -1:
            return 1.0 if obs["current"]["result"] == my_index else -1.0
        state = _fast_step(state["searchId"], _move(obs))
    obs = state["observation"]
    mode = _CFG.get("eval")
    if mode in ("net", "blend", "attn", "attn_blend"):
        # eval=attn / attn_blend use the attention value head (val-sign 70.0%
        # vs the MLP's ~67%); the MLP value head (eval=net) lost to heuristic
        # at 44%, but that was one-shot outcome-imitation on a weaker net —
        # the attention head is a genuinely untested evaluator.
        evalnet = _ANET if mode in ("attn", "attn_blend") else _VNET
        out = _net_forward(obs, evalnet)
        if out is not None:
            # net value is from the mover's perspective; flip to mine
            v = out[1]
            v = v if obs["current"]["yourIndex"] == my_index else -v
            if mode in ("net", "attn"):
                return v
            lam = float(_CFG.get("blend_lambda", "0.5"))
            return lam * v + (1 - lam) * policy.evaluate(obs, my_index)
    return policy.evaluate(obs, my_index)


def _simulate(root: _Node, my_index):
    path = [root]
    node = root
    # selection (PUCT: prior-weighted exploration)
    while not node.terminal and not node.untried and node.children:
        best, best_u = None, -1e18
        sqrt_n = math.sqrt(node.N + 1)
        for a, child in node.children.items():
            q = (child.W / child.N) if child.N else 0.0
            if node.mover != my_index:
                q = -q
            p = node.prior.get(a, 0.1)
            u = q + _UCB_C * p * sqrt_n / (1 + child.N)
            if u > best_u:
                best_u, best = u, child
        node = best
        path.append(node)
    # expansion + evaluation
    if node.terminal is not None:
        value = node.terminal
    elif node.untried:
        a = node.untried.pop()
        state = _fast_step(node.sid, [a])
        state = _advance_forced(state, my_index)
        child = _Node(state, my_index)
        node.children[a] = child
        path.append(child)
        value = child.terminal if child.terminal is not None \
            else _rollout(state, my_index)
    else:  # leaf with no legal branching (shouldn't happen often)
        value = policy.evaluate(node.obs, my_index)
    for n in path:
        n.N += 1
        n.W += value


def _importance(obs_dict, n_opts) -> float:
    """Cheap pre-search importance in [_ADAPT_MIN, _ADAPT_MAX]: think longer on
    pivotal turns, near-zero on obvious ones. Signals: option count (more =
    harder), low prizes (endgame decides games), near-lethal either way (a KO
    swing is available), deck-clock criticality."""
    try:
        cur = obs_dict["current"]
        me_i = cur["yourIndex"]
        me, opp = cur["players"][me_i], cur["players"][1 - me_i]
        s = 0.0
        s += min(1.0, (n_opts - 2) / 10.0)                      # branchiness
        pz = min(len(me.get("prize") or []), len(opp.get("prize") or []))
        s += (1.0 if pz <= 2 else 0.4 if pz <= 3 else 0.0)      # endgame
        oa = (opp.get("active") or [None])[0]
        ma = (me.get("active") or [None])[0]
        if oa and (oa.get("hp") or 999) <= 60:                  # KO available
            s += 0.6
        if ma and (ma.get("hp") or 999) <= 60:                  # under threat
            s += 0.4
        if (me.get("deckCount") or 60) <= 12:                   # deck-clock
            s += 0.5
        frac = min(1.0, s / 2.5)
        return _ADAPT_MIN + (_ADAPT_MAX - _ADAPT_MIN) * frac
    except Exception:
        return 1.0


def _line_wins(state, my_index, max_steps=40) -> bool:
    """Play OUR rule policy forward from `state` while it stays our turn; True
    iff the game resolves in our favor before control passes to the opponent.
    Stops (False) the moment a decision belongs to the opponent — we only claim
    lethals we can force on our own turn."""
    for _ in range(max_steps):
        obs = state["observation"]
        res = obs["current"]["result"]
        if res != -1:
            return res == my_index
        if obs["current"]["yourIndex"] != my_index:
            return False  # opponent's decision — not a same-turn lethal
        state = _fast_step(state["searchId"], _move(obs))
    return False


def _find_lethal(obs_dict, my_index):
    """Exact "can I win THIS turn?" probe. Returns a winning option index or
    None. flag: lethal=on, default OFF — SMOKE-TEST LOCALLY FIRST.

    For each legal option, apply it to one determinization via the engine
    forward model, then let our policy finish the turn (_line_wins). A KO on a
    face-up Pokemon is applied by the engine regardless of the hidden,
    determinized zones, so a True verdict is reliable for the lethal-this-turn
    question; it finds two-step lethals (e.g. Boss's Orders then attack)
    because the policy plays the follow-up. Cannot produce a false positive
    (the engine confirmed the win) — only false negatives, which are harmless.

    Bounded so it is cheap: runs only in the endgame (either side <= 2 prizes)
    and caps the candidate options it probes. Any failure returns None and the
    normal search runs."""
    try:
        cur = obs_dict["current"]
        me = cur["players"][my_index]
        opp = cur["players"][1 - my_index]
        if min(len(me.get("prize") or []), len(opp.get("prize") or [])) > 2:
            return None
        sel = obs_dict.get("select") or {}
        opts = sel.get("option") or []
        if not (sel.get("minCount") == 1 and sel.get("maxCount") == 1):
            return None
        if len(opts) < 2:
            return None
        det = _determinize(obs_dict)
        obs_cls = _api.to_observation_class(obs_dict)
        # Probe attacks and card plays (Boss etc.) first; they carry the KO.
        order = sorted(range(len(opts)),
                       key=lambda i: 0 if opts[i].get("type") in (
                           policy._OT_ATTACK, policy._OT_PLAY,
                           policy._OT_ABILITY) else 1)
        for i in order[:16]:
            try:
                root_state = _api.search_begin(obs_cls, *det)
            except Exception:
                return None
            try:
                state = _fast_step(root_state.searchId, [i])
                won = _line_wins(state, my_index)
            finally:
                try:
                    _api.search_end()
                except Exception:
                    pass
            if won:
                return i
    except Exception:
        return None
    return None


def _search(obs_dict) -> list[int]:
    global _think_total, _CUR_ONET, _CUR_BLEND
    if _LETHAL:  # take a forced win this turn over any search result
        win = _find_lethal(obs_dict, obs_dict["current"]["yourIndex"])
        if win is not None:
            return [win]
    budget = _BUDGET if _think_total < 420 else 0.05
    my_index = obs_dict["current"]["yourIndex"]
    n_opts = len(obs_dict["select"]["option"])
    if _ADAPTIVE:
        budget *= _importance(obs_dict, n_opts)
    opp_ps = obs_dict["current"]["players"][1 - my_index]
    _CUR_ONET, opp_fam, opp_conf = _pick_opp_net(_visible_ids(opp_ps))
    _cur_fam[0] = opp_fam
    _CUR_BLEND = _shadow_weight(
        opp_fam, opp_conf,
        (_net_forward(obs_dict, _CUR_ONET) or (None, 0))[0]
        if _CUR_ONET is not None else None)
    votes = Counter()
    t_all = time.perf_counter()
    obs_cls = _api.to_observation_class(obs_dict)
    per_det = budget / _N_DET
    for _ in range(_N_DET):
        det = _determinize(obs_dict)
        try:
            root_state = _api.search_begin(obs_cls, *det)
        except Exception:
            continue
        root = _Node({"searchId": root_state.searchId,
                      "observation": obs_dict}, my_index, root=True)
        t0 = time.perf_counter()
        try:
            if _SIMS:  # fixed simulation COUNT: compute-normalized so a slow
                # evaluator is judged on the same search depth as a fast one
                # (wall-clock budgets double-penalize an expensive evaluator).
                for _ in range(_SIMS):
                    _simulate(root, my_index)
            else:
                while time.perf_counter() - t0 < per_det:
                    _simulate(root, my_index)
        except Exception:
            pass
        for a, child in root.children.items():
            votes[a] += child.N
        try:
            _api.search_end()
        except Exception:
            pass
    _think_total += time.perf_counter() - t_all
    # Search stats for external consumers (self-play target generation,
    # trap-gate diagnostics).
    globals()["LAST_SEARCH"] = {"votes": dict(votes), "n_opts": n_opts,
                                "opp_fam": opp_fam,
                                "opp_conf": round(opp_conf, 3),
                                "shadow_w": round(_CUR_BLEND, 3),
                                "trait_fit": round(_trait_fit(opp_fam), 3)}
    # Confidence gate: search only overrides the base move when it gathered
    # real evidence. Thin trees defer to it — search ≥ base by construction.
    if not votes:
        return _fallback_move(obs_dict)
    best, best_n = votes.most_common(1)[0]
    if best_n < _MIN_VISITS or not (0 <= best < n_opts):
        return _fallback_move(obs_dict)
    return [best]


def agent(obs_dict: dict) -> list[int]:
    """Entry point. Cannot raise; falls back to the rule policy."""
    try:
        select = obs_dict.get("select") if isinstance(obs_dict, dict) else None
        if select is None:
            # deck phase = a new game starts. Reset the per-MATCH think clock:
            # _think_total is a process global and the runner can reuse a
            # process across games, so without this the 420s collapse-to-no-
            # search guard would latch and every game after the first would
            # play with zero search. The 10-min clock is per match, so the
            # budget accounting must be per match too.
            global _think_total
            _think_total = 0.0
            _reset_observer()
            return policy.agent(obs_dict)  # deck phase: always the real deck
        if _CFG.get("shadow") == "on":
            _observe_opponent(obs_dict)
        opts = select.get("option") or []
        if len(opts) <= 1:
            return _move(obs_dict)
        if not (select.get("minCount") == 1 and select.get("maxCount") == 1):
            return _move(obs_dict)
        if _CFG.get("search") == "off":
            # Pure-policy ablation: play the net's move directly, no tree.
            # Tests whether search earns its keep vs the raw policy net.
            return _fallback_move(obs_dict)
        if _api is None or not obs_dict.get("search_begin_input"):
            return _fallback_move(obs_dict)
        sel = _search(obs_dict)
        sel = [int(x) for x in sel]
        if policy._is_legal_shape(sel, obs_dict):
            return sel
    except Exception:
        pass
    return _move(obs_dict)
