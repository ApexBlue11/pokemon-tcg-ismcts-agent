"""Probe the engine search API: branching semantics, perspective, timing.

Questions answered empirically:
1. Can we search_step the SAME parent twice (tree branching)?
2. Does SearchState.observation.current.yourIndex flip when it's the
   opponent's decision inside the simulation?
3. Does the simulation reach result != -1 (terminal detection)?
4. Cost per search_step (the MCTS throughput ceiling).
5. Does search_release invalidate a node, and search_end invalidate all?
"""

import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ROOT / "agents" / "rule_pilot"))

from cg import api, game  # noqa: E402
import main as pilot  # noqa: E402  (rule_pilot policy for realistic play)

random.seed(7)
deck = [int(x) for x in
        (ROOT / "agents" / "rule_pilot" / "deck.csv").read_text().split()]


def visible_ids(ps) -> list[int]:
    out = []
    for pk in (ps.get("active") or []) + (ps.get("bench") or []):
        if pk:
            out.append(pk["id"])
            out += [c["id"] for c in (pk.get("energyCards") or [])]
            out += [c["id"] for c in (pk.get("tools") or [])]
            out += [c["id"] for c in (pk.get("preEvolution") or [])]
    out += [c["id"] for c in (ps.get("discard") or [])]
    out += [c["id"] for c in (ps.get("prize") or []) if c]
    if ps.get("hand") is not None:
        out += [c["id"] for c in ps["hand"]]
    return out


def determinize(obs_dict):
    cur = obs_dict["current"]
    me_i = cur["yourIndex"]
    me, opp = cur["players"][me_i], cur["players"][1 - me_i]

    def unseen(full, seen):
        pool = Counter(full)
        pool.subtract(Counter(seen))
        out = []
        for cid, n in pool.items():
            out += [cid] * max(0, n)
        random.shuffle(out)
        return out

    my_unseen = unseen(deck, visible_ids(me))
    my_prize = my_unseen[:len(me.get("prize") or [])]
    my_deck = my_unseen[len(my_prize):]
    opp_unseen = unseen(deck, visible_ids(opp))  # mirror assumption
    opp_hand = opp_unseen[:opp.get("handCount") or 0]
    rest = opp_unseen[len(opp_hand):]
    opp_prize = rest[:len(opp.get("prize") or [])]
    opp_deck = rest[len(opp_prize):]
    return my_deck, my_prize, opp_deck, opp_prize, opp_hand


# --- play a real game up to a mid-game MAIN decision -------------------------
obs, sd = game.battle_start(deck, deck)
for _ in range(30):
    sel = pilot.agent(obs)
    obs = game.battle_select(sel)
print("real game at turn", obs["current"]["turn"],
      "ctx", obs["select"]["context"], "opts", len(obs["select"]["option"]))

o = api.to_observation_class(obs)
my_deck, my_prize, opp_deck, opp_prize, opp_hand = determinize(obs)
t0 = time.perf_counter()
root = api.search_begin(o, my_deck, my_prize, opp_deck, opp_prize, opp_hand, [])
print(f"search_begin: {(time.perf_counter()-t0)*1000:.1f}ms, root id {root.searchId}")
r_obs = root.observation
print("root perspective yourIndex:", r_obs.current.yourIndex,
      "| real me:", obs["current"]["yourIndex"],
      "| options:", len(r_obs.select.option))

# --- Q1: branch the same parent twice ----------------------------------------
n_opts = len(r_obs.select.option)
c1 = api.search_step(root.searchId, [0])
c2 = api.search_step(root.searchId, [min(1, n_opts - 1)])
print(f"branching OK: children {c1.searchId}, {c2.searchId} from root {root.searchId}")

# --- Q2/Q3: roll forward with the pilot until terminal ------------------------
sids_seen = []
state = c1
flips = 0
last_idx = None
t0 = time.perf_counter()
steps = 0
while state.observation.current.result == -1 and steps < 400:
    ob = state.observation
    idx = ob.current.yourIndex
    if last_idx is not None and idx != last_idx:
        flips += 1
    last_idx = idx
    # pilot policy works on raw dicts; rebuild a minimal dict via __dict__ is
    # costly — use random legal here for the probe.
    n = len(ob.select.option)
    k = random.randint(max(0, min(ob.select.minCount, n)),
                       max(0, min(ob.select.maxCount, n)))
    sel = random.sample(range(n), k) if k else []
    state = api.search_step(state.searchId, sel)
    sids_seen.append(state.searchId)
    steps += 1
dt = time.perf_counter() - t0
print(f"rollout: {steps} steps in {dt*1000:.0f}ms "
      f"({dt/max(1,steps)*1000:.2f}ms/step), perspective flips: {flips}, "
      f"terminal result: {state.observation.current.result}")

# --- Q5: release semantics ----------------------------------------------------
api.search_release(c2.searchId)
try:
    api.search_step(c2.searchId, [0])
    print("release: step after release SUCCEEDED (unexpected)")
except ValueError as e:
    print("release: step after release correctly fails:", e)
try:
    c3 = api.search_step(root.searchId, [0])
    print("root still steppable after child release: id", c3.searchId)
except ValueError as e:
    print("root broken after child release:", e)
api.search_end()
try:
    api.search_step(root.searchId, [0])
    print("search_end: root still steppable (unexpected)")
except ValueError as e:
    print("search_end invalidates all: OK")

game.battle_finish()
print("PROBE DONE")
