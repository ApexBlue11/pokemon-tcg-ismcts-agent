"""rule_pilot v1 — deck-agnostic rule-based pilot.

Adds what greedy_probe lacked: evolution (incl. Rare Candy flows), ability
usage, benching from hand, energy discipline for multi-stage decks, dynamic
attack damage (hand-size attacks), and a minimal retreat rule. All deck
knowledge is derived at load time from deck.csv + the static card DB, so the
same main.py pilots any deck it's bundled with.

Keeps the never-crash skeleton: every handler is best-effort inside try/except;
anything unrecognized falls back to a uniform-random legal pick.
"""

import os
import random

try:
    from cg import api as _api

    _CARDS = {c.cardId: c for c in _api.all_card_data()}
    _ATTACKS = {a.attackId: a for a in _api.all_attack()}
except Exception:
    _CARDS, _ATTACKS = {}, {}

# --- engine constants --------------------------------------------------------
_AREA_DECK, _AREA_HAND, _AREA_DISCARD, _AREA_ACTIVE, _AREA_BENCH = 1, 2, 3, 4, 5
_OT_NUMBER, _OT_YES, _OT_NO, _OT_CARD = 0, 1, 2, 3
_OT_PLAY, _OT_ATTACH, _OT_EVOLVE, _OT_ABILITY = 7, 8, 9, 10
_OT_RETREAT, _OT_ATTACK, _OT_END = 12, 13, 14
_CTX_MAIN, _CTX_SETUP_ACTIVE, _CTX_SETUP_BENCH, _CTX_SWITCH = 0, 1, 2, 3
_CTX_TO_ACTIVE, _CTX_TO_BENCH, _CTX_TO_HAND, _CTX_DISCARD = 4, 5, 7, 8
_CTX_HEAL, _CTX_EVOLVES_FROM, _CTX_EVOLVES_TO = 17, 18, 19
_CTX_DRAW_COUNT, _CTX_IS_FIRST, _CTX_MULLIGAN, _CTX_ACTIVATE = 38, 41, 42, 43
_CTX_COIN_HEAD = 46

# Known cards with decision-relevant special handling (extend as decks demand).
_DYNAMIC_DAMAGE = {
    1072: lambda my, opp: 20 * (my.get("handCount") or 0),  # Powerful Hand
}
# Abilities worth activating, gated by a predicate on (my_state).
_ABILITY_USE = {
    66: lambda my: (my.get("handCount") or 0) < 8
    and (my.get("deckCount") or 0) > 14,  # Dudunsparce Run Away Draw
}
_RARE_CANDY = 1079
_BOSS = 1182
_HEAL_ITEMS = {1117: 30, 1112: 60, 1147: 80, 1096: 150, 1153: 20}


# Per-turn draw budget (probe finding: single turns spent 7-9 deck cards,
# sailing straight through the reactive thresholds below). Tracks how many
# optional deck->hand effects we've played this turn; when the deck is
# thinning, cap them BEFORE the binge instead of reacting after.
_turn_spend = {"key": None, "draws": 0}


def _draw_budget_ok(me, cur) -> bool:
    key = (cur.get("turn"), me.get("deckCount"))  # deckCount ties key to us
    if _turn_spend["key"] != cur.get("turn"):
        _turn_spend["key"] = cur.get("turn")
        _turn_spend["draws"] = 0
    n = me.get("deckCount")
    n = n if isinstance(n, int) else 60
    cap = 99  # budget disabled in this variant
    return _turn_spend["draws"] < cap


def _note_draw_play():
    _turn_spend["draws"] += 1


def _deck_clock(me) -> str:
    """Deck-out proximity: 'critical' (<=6 cards), 'low' (<=14), or 'ok'.

    Losing by deck-out means every optional deck->hand effect has a real cost
    late; v1 ignored this and lost 61% of Alakazam mirrors to it.
    """
    n = me.get("deckCount")
    n = n if isinstance(n, int) else 60
    if n <= 6:
        return "critical"
    if n <= 14:
        return "low"
    return "ok"


def _card_text(cid) -> str:
    c = _CARDS.get(cid)
    if not c:
        return ""
    return " ".join(s.text or "" for s in c.skills).lower()

_EMBEDDED_DECK: list[int] = (
    [58] * 4 + [226] * 4 + [41] * 2
    + [1224] * 4 + [1236] * 4 + [1182] * 2
    + [1152] * 4 + [1142] * 4 + [1123] * 4 + [1117] * 4
    + [1097] * 2 + [1118] * 2 + [1119] * 2
    + [6] * 18
)

_deck_cache: list[int] | None = None
_deck_info_cache: dict | None = None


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


def _deck_info() -> dict:
    """Deck-derived knowledge, computed once: evolution chains, card roles."""
    global _deck_info_cache
    if _deck_info_cache is not None:
        return _deck_info_cache
    info = {"evolves_onto": {}, "pokemon": set(), "supporters": [], "items": []}
    try:
        deck = _read_deck()
        names_in_deck = {}
        for cid in set(deck):
            c = _CARDS.get(cid)
            if c:
                names_in_deck[c.name] = cid
        for cid in set(deck):
            c = _CARDS.get(cid)
            if not c:
                continue
            if c.cardType == 0:
                info["pokemon"].add(cid)
                # If this evolution's pre-evolution is also in the deck, record
                # that the pre-evo name has a next stage available.
                if c.evolvesFrom and c.evolvesFrom in names_in_deck:
                    info["evolves_onto"].setdefault(c.evolvesFrom, []).append(cid)
            elif c.cardType == 3:
                info["supporters"].append(cid)
            elif c.cardType == 1:
                info["items"].append(cid)
    except Exception:
        pass
    _deck_info_cache = info
    return info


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


# --- board helpers ------------------------------------------------------------

def _cur(obs):
    return obs.get("current") or {}


def _me(obs):
    cur = _cur(obs)
    return (cur.get("players") or [{}, {}])[cur.get("yourIndex") or 0]


def _opp(obs):
    cur = _cur(obs)
    return (cur.get("players") or [{}, {}])[1 - (cur.get("yourIndex") or 0)]


def _resolve_card_id(obs, select, opt):
    area, idx = opt.get("area"), opt.get("index")
    p = opt.get("playerIndex")
    if area is None or idx is None:
        return None
    if area == _AREA_DECK:
        deck = select.get("deck")
        if deck and 0 <= idx < len(deck):
            return (deck[idx] or {}).get("id")
        return None
    cur = _cur(obs)
    if p is None:
        p = cur.get("yourIndex") or 0
    ps = (cur.get("players") or [{}, {}])[p]
    zone = {_AREA_HAND: ps.get("hand"), _AREA_ACTIVE: ps.get("active"),
            _AREA_BENCH: ps.get("bench"), _AREA_DISCARD: ps.get("discard")}.get(area)
    if zone and 0 <= idx < len(zone) and zone[idx]:
        return zone[idx].get("id")
    return None


def _resolve_pokemon(obs, opt):
    area, idx = opt.get("area"), opt.get("index")
    p = opt.get("playerIndex")
    cur = _cur(obs)
    if p is None:
        p = cur.get("yourIndex") or 0
    ps = (cur.get("players") or [{}, {}])[p]
    zone = {_AREA_ACTIVE: ps.get("active"), _AREA_BENCH: ps.get("bench")}.get(area)
    if zone and idx is not None and 0 <= idx < len(zone):
        return zone[idx]
    return None


def _best_damage(card_id) -> int:
    c = _CARDS.get(card_id)
    if not c:
        return 0
    return max((_ATTACKS[a].damage for a in c.attacks if a in _ATTACKS), default=0)


def _pokemon_score(card_id) -> tuple:
    """(evolvable-with-deck, final-stage damage, best damage, hp)."""
    c = _CARDS.get(card_id)
    if not c:
        return (0, 0, 0, 0)
    info = _deck_info()
    evolvable = 1 if (c.name in info["evolves_onto"]) else 0
    line_best = _best_damage(card_id)
    for evo in info["evolves_onto"].get(c.name, []):
        line_best = max(line_best, _best_damage(evo))
        ec = _CARDS.get(evo)
        if ec:
            for evo2 in info["evolves_onto"].get(ec.name, []):
                line_best = max(line_best, _best_damage(evo2))
    return (evolvable, line_best, _best_damage(card_id), c.hp)


def _attack_value(obs, attack_id) -> int:
    a = _ATTACKS.get(attack_id)
    if attack_id in _DYNAMIC_DAMAGE:
        try:
            return _DYNAMIC_DAMAGE[attack_id](_me(obs), _opp(obs))
        except Exception:
            return a.damage if a else 0
    return a.damage if a else 0


def _cheapest_attack_cost(card_id) -> int:
    c = _CARDS.get(card_id)
    if not c or not c.attacks:
        return 99
    return min((len(_ATTACKS[a].energies) for a in c.attacks if a in _ATTACKS),
               default=99)


# --- context handlers ---------------------------------------------------------

def _my_best_attack_value(obs) -> int:
    me = _me(obs)
    active = (me.get("active") or [None])[0]
    if not active:
        return 0
    c = _CARDS.get(active.get("id"))
    return max((_attack_value(obs, aid) for aid in (c.attacks if c else [])),
               default=0)


def _pick_pokemon_options(obs, select, options, count):
    """Ours: promote the strongest line. Opponent's (Boss's Orders etc.):
    drag up the most killable body."""
    my_idx = _cur(obs).get("yourIndex")
    theirs = [o for o in options
              if o.get("playerIndex") is not None
              and o.get("playerIndex") != my_idx]
    if theirs and len(theirs) == len(options):
        punch = _my_best_attack_value(obs)
        scored = []
        for i, o in enumerate(options):
            pk = _resolve_pokemon(obs, o) or {}
            hp = pk.get("hp") or 999
            scored.append(((1 if hp <= punch else 0, -hp), i))
        scored.sort(reverse=True)
        return [i for _, i in scored[:count]]
    scored = sorted(
        ((_pokemon_score(_resolve_card_id(obs, select, o)), i)
         for i, o in enumerate(options)),
        reverse=True,
    )
    return [i for _, i in scored[:count]]


def _acquire_rank(obs, cid) -> tuple:
    """What do we want from a search? Evolutions of pokemon we control, then
    energy while attackers are hungry, then draw power, then bodies."""
    c = _CARDS.get(cid)
    if not c:
        return (0,)
    info = _deck_info()
    me = _me(obs)
    in_play = [p for p in ((me.get("active") or []) + (me.get("bench") or [])) if p]
    in_play_names = {(_CARDS.get(p.get("id")).name if _CARDS.get(p.get("id")) else "")
                     for p in in_play}
    if c.cardType == 0 and c.evolvesFrom and c.evolvesFrom in in_play_names:
        return (9, c.hp)  # evolution for something already on our board
    if c.cardType in (5, 6):  # energy
        active = (me.get("active") or [None])[0]
        hungry = True
        if active:
            need = _cheapest_attack_cost(active.get("id"))
            hungry = len(active.get("energies") or []) < max(
                need, 3 if _best_damage(active.get("id")) else need)
        return (8 if hungry else 5, 0)
    if c.cardType == 3:
        return (6, 0)  # supporters ~ draw power
    if c.cardType == 0:
        return (4,) + _pokemon_score(cid)
    return (3, 0)


def _decide_main(obs, select, options) -> list[int]:
    me = _me(obs)
    active = (me.get("active") or [None])[0]
    hand = me.get("hand") or []
    clock = _deck_clock(me)
    by_type = {}
    for i, o in enumerate(options):
        by_type.setdefault(o.get("type"), []).append((i, o))

    # 0. Kill confirm: if an attack takes the opponent's active down right
    #    now, take it before anything that could shrink a hand-scaled attack
    #    (benching/evolving both cost hand cards for Powerful Hand decks).
    if _OT_ATTACK in by_type:
        opp_active = (_opp(obs).get("active") or [None])[0]
        opp_hp = (opp_active or {}).get("hp")
        if opp_hp:
            best = max(by_type[_OT_ATTACK],
                       key=lambda io: _attack_value(obs, io[1].get("attackId")))
            if _attack_value(obs, best[1].get("attackId")) >= opp_hp:
                return [best[0]]

    # 1. Evolve: always develop; prefer the evolution with the best outcome,
    #    active target first on ties.
    if _OT_EVOLVE in by_type:
        best = max(
            by_type[_OT_EVOLVE],
            key=lambda io: (_pokemon_score(_resolve_card_id(obs, select, io[1])),
                            1 if io[1].get("inPlayArea") == _AREA_ACTIVE else 0),
        )
        return [best[0]]

    # 2. Allowlisted abilities.
    for i, o in by_type.get(_OT_ABILITY, []):
        cid = _resolve_card_id(obs, select, o)
        pred = _ABILITY_USE.get(cid)
        try:
            if pred and pred(me):
                return [i]
        except Exception:
            pass

    # 3. Attach energy: active until its best attack is paid, then the bench
    #    attacker with the strongest line.
    if _OT_ATTACH in by_type:
        attaches = by_type[_OT_ATTACH]
        target_active = []
        target_bench = []
        for i, o in attaches:
            (target_active if o.get("inPlayArea") == _AREA_ACTIVE
             else target_bench).append((i, o))
        need = 0
        if active:
            c = _CARDS.get(active.get("id"))
            best_aid = None
            best_dmg = -1
            for aid in (c.attacks if c else []):
                d = _attack_value(obs, aid)
                if d > best_dmg:
                    best_dmg, best_aid = d, aid
            if best_aid is not None and best_aid in _ATTACKS:
                need = len(_ATTACKS[best_aid].energies)
            # Lock escape (probe finding): when the active can't act at all,
            # fuel its CHEAPEST attack first — self-switch attacks and retreat
            # both come online sooner than the best attack would.
            if _OT_ATTACK not in by_type:
                need = min(need or 99, _cheapest_attack_cost(active.get("id")),
                           (_CARDS.get(active.get("id")).retreatCost
                            if _CARDS.get(active.get("id")) else 99))
        if active and len(active.get("energies") or []) < need and target_active:
            return [target_active[0][0]]
        if target_bench:
            scored = sorted(
                ((_pokemon_score((_resolve_pokemon(obs, {"area": _AREA_BENCH,
                                                         "index": o.get("inPlayIndex")})
                                  or {}).get("id")), i)
                 for i, o in target_bench),
                reverse=True,
            )
            return [scored[0][1]]
        return [attaches[0][0]]

    # 4. Play cards from hand by role: evolution enablers, draw supporters,
    #    searches/other items, situational heals.
    if _OT_PLAY in by_type:
        plays = {}
        for i, o in by_type[_OT_PLAY]:
            idx = o.get("index")
            cid = (hand[idx] or {}).get("id") if (
                idx is not None and 0 <= idx < len(hand)) else None
            if cid is not None:
                plays.setdefault(cid, i)
        info = _deck_info()
        # Bench discipline: always keep one backup body; beyond that, decks
        # built on evolution lines bench only evolvable basics (extra bodies
        # are Boss fodder and shrink hand-scaled attacks), while pure-basics
        # decks want bodies and bench freely.
        has_evos = bool(info["evolves_onto"])
        bench_n = len(me.get("bench") or [])
        for cid, i in plays.items():
            c = _CARDS.get(cid)
            if not (c and c.cardType == 0):
                continue
            if bench_n < 1:
                return [i]
            if has_evos:
                if c.name in info["evolves_onto"] and bench_n < 4:
                    return [i]
            elif bench_n < 4:
                return [i]
        if _RARE_CANDY in plays:
            return [plays[_RARE_CANDY]]
        # Boss's Orders as a snipe: drag up a benched body we can KO now.
        if _BOSS in plays:
            punch = _my_best_attack_value(obs)
            opp_bench = [p for p in (_opp(obs).get("bench") or []) if p]
            if punch and any((p.get("hp") or 999) <= punch for p in opp_bench):
                return [plays[_BOSS]]
        for cid, i in plays.items():
            c = _CARDS.get(cid)
            if not (c and c.cardType == 3) or cid == _BOSS:
                continue
            text = _card_text(cid)
            draws = "draw" in text
            searches = "search your deck" in text
            # Deck clock: late in the deck, optional deck->hand effects are
            # how you lose to yourself. Draws stop early; searches later.
            if clock == "critical" and (draws or searches):
                continue
            if clock == "low" and draws and (me.get("handCount") or 0) >= 5:
                continue
            if (draws or searches) and not _draw_budget_ok(me, _cur(obs)):
                continue
            if draws or searches:
                _note_draw_play()
            return [i]
        for cid, i in plays.items():
            c = _CARDS.get(cid)
            if not c:
                continue
            if cid in _HEAL_ITEMS:
                if active and active.get("maxHp") and \
                        active["hp"] / active["maxHp"] < 0.6:
                    return [i]
                continue
            if c.cardType == 1:
                text = _card_text(cid)
                if clock == "critical" and "search your deck" in text:
                    continue
                if "search your deck" in text \
                        and not _draw_budget_ok(me, _cur(obs)):
                    continue
                if "search your deck" in text:
                    _note_draw_play()
                return [i]

    # 5. Attack for maximum (dynamic) damage.
    if _OT_ATTACK in by_type:
        best = max(by_type[_OT_ATTACK],
                   key=lambda io: _attack_value(obs, io[1].get("attackId")))
        return [best[0]]

    # 6. Retreat only if the active can do nothing and a bench mate can fight.
    if _OT_RETREAT in by_type and _OT_ATTACK not in by_type:
        for pk in (me.get("bench") or []):
            if pk and len(pk.get("energies") or []) >= _cheapest_attack_cost(
                    pk.get("id")):
                return [by_type[_OT_RETREAT][0][0]]

    if _OT_END in by_type:
        return [by_type[_OT_END][0][0]]
    return _legal_fallback(obs)


def _decide(obs) -> list[int]:
    select = obs.get("select") if isinstance(obs, dict) else None
    if select is None:
        return _read_deck()
    options = select.get("option") or []
    if not options:
        return []
    ctx = select.get("context")
    max_c = select.get("maxCount") or 1

    if ctx == _CTX_MAIN:
        return _decide_main(obs, select, options)

    if ctx == _CTX_IS_FIRST:
        for i, o in enumerate(options):
            if o.get("type") == _OT_YES:
                return [i]
    if ctx == _CTX_MULLIGAN:
        for i, o in enumerate(options):
            if o.get("type") == _OT_NO:
                return [i]
    if ctx in (_CTX_ACTIVATE, _CTX_COIN_HEAD):
        # Activation effects in the pool are overwhelmingly draws — decline
        # them once deck-out looms and the hand is already stocked.
        me_state = _me(obs)
        clock = _deck_clock(me_state)
        decline = ctx == _CTX_ACTIVATE and (
            clock == "critical"
            or (clock == "low" and (me_state.get("handCount") or 0) >= 6)
        )
        want = _OT_NO if decline else _OT_YES
        for i, o in enumerate(options):
            if o.get("type") == want:
                return [i]
        for i, o in enumerate(options):
            if o.get("type") in (_OT_YES, _OT_NO):
                return [i]
    if ctx == _CTX_DRAW_COUNT:
        nums = [(o.get("number") or 0, i) for i, o in enumerate(options)
                if o.get("type") == _OT_NUMBER]
        if nums:
            return [max(nums)[1]]

    if ctx in (_CTX_SETUP_ACTIVE, _CTX_TO_ACTIVE, _CTX_SWITCH):
        return _pick_pokemon_options(obs, select, options, 1)
    if ctx in (_CTX_SETUP_BENCH, _CTX_TO_BENCH):
        return _pick_pokemon_options(obs, select, options,
                                     min(max_c, len(options)))

    if ctx == _CTX_TO_HAND:
        scored = sorted(
            ((_acquire_rank(obs, _resolve_card_id(obs, select, o)), i)
             for i, o in enumerate(options)),
            reverse=True,
        )
        return [i for _, i in scored[:min(max_c, len(scored))]]

    if ctx == _CTX_HEAL:
        damaged = []
        for i, o in enumerate(options):
            pk = _resolve_pokemon(obs, o)
            if pk and pk.get("maxHp"):
                damaged.append((pk["maxHp"] - (pk.get("hp") or 0), i))
        if damaged:
            return [max(damaged)[1]]

    if ctx in (_CTX_EVOLVES_FROM, _CTX_EVOLVES_TO):
        return _pick_pokemon_options(obs, select, options, 1)

    if ctx == _CTX_DISCARD:
        # Discard least valuable first: energy < items < supporters < pokemon.
        scored = sorted(
            ((_acquire_rank(obs, _resolve_card_id(obs, select, o)), i)
             for i, o in enumerate(options))
        )
        min_c = select.get("minCount") or 0
        take = max(min_c, min(max_c, len(scored)))
        return [i for _, i in scored[:take]]

    return _legal_fallback(obs)


def _is_legal_shape(sel, obs_dict) -> bool:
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


# --- heuristic state evaluation (used by the search at rollout cutoff) -------

_DRAW_TERM_W = 0.0  # set by main.py when rollout.cfg has draw_term=on


_DECK_ENERGY = None      # {card id: copies in our 60} restricted to energy


def _deck_energy():
    """Energy cards in our decklist, counted once. The deck never changes."""
    global _DECK_ENERGY
    if _DECK_ENERGY is None:
        from collections import Counter
        _DECK_ENERGY = {}
        for cid, n in Counter(_read_deck()).items():
            c = _CARDS.get(cid)
            if c is not None and getattr(c, "cardType", 0) in (5, 6):
                _DECK_ENERGY[cid] = n
    return _DECK_ENERGY


def _energy_remaining(me) -> tuple:
    """(#energy cards still unseen in our deck-space, unseen deck size).
    We KNOW our decklist, so this is exact. cardType 5/6 = energy.

    Runs once per SIMULATION inside evaluate(), so cost here is simulation
    count. The original rebuilt Counter(_read_deck()) and walked all 60 card
    ids through _CARDS on every call — 6.3x the whole evaluator's cost, which
    under a wall-clock budget showed up as a big field-gauntlet REGRESSION
    that was really just fewer sims. Same arithmetic, but the deck side is
    cached and only the (few) energy ids are touched. Per-card clamping is
    preserved exactly: a card seen more often than the deck holds contributes
    0, not a negative."""
    de = _deck_energy()
    if not de:
        return 0, max(1, (me.get("deckCount") or 0) + len(me.get("prize") or []))
    seen = {}
    for z in ("hand", "discard"):
        for c in (me.get(z) or []):
            if c:
                cid = c.get("id")
                if cid in de:
                    seen[cid] = seen.get(cid, 0) + 1
    for pk in (me.get("active") or []) + (me.get("bench") or []):
        if pk:
            cid = pk.get("id")
            if cid in de:
                seen[cid] = seen.get(cid, 0) + 1
            for k in ("energyCards", "tools", "preEvolution"):
                for c in (pk.get(k) or []):
                    if c:
                        cid = c.get("id")
                        if cid in de:
                            seen[cid] = seen.get(cid, 0) + 1
    e = 0
    for cid, n in de.items():
        d = n - seen.get(cid, 0)
        if d > 0:
            e += d
    unseen = max(1, (me.get("deckCount") or 0) + len(me.get("prize") or []))
    return e, unseen


def _draw_bonus(me) -> float:
    """Outs valuation: if an attacker is exactly one energy short of its
    cheapest attack, reward P(draw an energy within ~2 draws). Rewards
    positions that are LIKELY to come online, which flat board-HP misses."""
    try:
        starved = False
        for pk in (me.get("active") or [None])[:1] + (me.get("bench") or []):
            if not pk:
                continue
            need = _cheapest_attack_cost(pk.get("id"))
            have = len(pk.get("energies") or [])
            if have == need - 1:            # one energy from attacking
                starved = True
                break
        if not starved:
            return 0.0
        e, unseen = _energy_remaining(me)
        p = e / unseen
        return 1.0 - (1.0 - min(1.0, p)) ** 2   # P(>=1 energy in 2 draws)
    except Exception:
        return 0.0


def evaluate(obs_dict, my_index: int) -> float:
    """Score a board from player `my_index`'s perspective, in [-0.95, 0.95].

    Prizes dominate; board HP/energy tempo and hand size break ties; running
    your own deck low is penalized (deck-out is a real loss condition).
    """
    try:
        cur = obs_dict.get("current") or {}
        players = cur.get("players") or [{}, {}]
        me, opp = players[my_index], players[1 - my_index]

        def prizes_left(p):
            return len(p.get("prize") or [])

        def board(p):
            hp = en = 0
            for pk in (p.get("active") or []) + (p.get("bench") or []):
                if pk:
                    hp += pk.get("hp") or 0
                    en += len(pk.get("energies") or [])
            return hp, en

        my_hp, my_en = board(me)
        op_hp, op_en = board(opp)
        score = 0.14 * (prizes_left(opp) - prizes_left(me))
        score += 0.10 * max(-1.0, min(1.0, (my_hp - op_hp) / 300.0))
        score += 0.06 * max(-1.0, min(1.0, (my_en - op_en) / 6.0))
        score += 0.04 * max(-1.0, min(1.0,
                            ((me.get("handCount") or 0)
                             - (opp.get("handCount") or 0)) / 8.0))
        my_deck_n = me.get("deckCount") or 0
        if my_deck_n <= 6:
            score -= 0.25
        elif my_deck_n <= 12:
            score -= 0.08
        if not (me.get("active") or [None])[0] and not (me.get("bench") or []):
            score -= 0.9
        # Lock penalty (probe finding): an active that can neither pay any
        # attack nor its retreat cost donates whole turns to gust-lock lines.
        act = (me.get("active") or [None])[0]
        if act:
            c = _CARDS.get(act.get("id"))
            if c is not None:
                en = len(act.get("energies") or [])
                if en < _cheapest_attack_cost(act.get("id")) \
                        and en < c.retreatCost:
                    score -= 0.08
        if _DRAW_TERM_W:
            score += _DRAW_TERM_W * _draw_bonus(me)
        return max(-0.95, min(0.95, score))
    except Exception:
        return 0.0

# --- embedded-deck override (autogenerated: keep in sync with deck.csv) ---
_EMBEDDED_DECK = [1, 11, 11, 11, 11, 14, 14, 14, 14, 18, 18, 18, 18, 344, 344, 344, 345, 345, 345, 756, 756, 756, 756, 1086, 1086, 1086, 1086, 1120, 1120, 1120, 1120, 1122, 1122, 1122, 1122, 1123, 1123, 1123, 1123, 1147, 1147, 1147, 1147, 1159, 1182, 1182, 1197, 1197, 1197, 1197, 1225, 1225, 1225, 1225, 1227, 1227, 1227, 1227, 1264, 1264]
