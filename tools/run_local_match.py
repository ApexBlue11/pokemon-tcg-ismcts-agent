"""Local match runner: self-play or A-vs-B, with behavior stats and narration.

Usage:
    python tools/run_local_match.py DIR_A [--opponent DIR_B] [--games N]
           [--seed S] [--narrate FILE] [--narrate-games K]

DIR_A / DIR_B are agent directories containing main.py (+ deck.csv). DIR_A
must also contain the cg/ engine runtime (use an extracted submission).
With --opponent, seats alternate every game so first-player advantage cancels
out of the per-agent win totals.

Fails loudly (exit 1) if an agent raises, the engine rejects a selection, or
a game exceeds the step safety cap.
"""

import argparse
import importlib.util
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

MAX_STEPS_PER_GAME = 20_000

# OptionType values used in behavior accounting.
OT_PLAY, OT_ATTACH, OT_ABILITY, OT_RETREAT, OT_ATTACK, OT_END = 7, 8, 10, 12, 13, 14
BEHAVIOR_TYPES = {OT_ATTACH: "attach", OT_PLAY: "play-card", OT_ATTACK: "attack",
                  OT_RETREAT: "retreat", OT_END: "end-turn"}
AREA_NAMES = {1: "deck", 2: "hand", 3: "discard", 4: "active", 5: "bench",
              6: "prize", 7: "stadium", 8: "energy", 9: "tool"}


# Modules that belong to an agent's private bundle: each agent must import its
# OWN copies, not whichever agent loaded first (sys.modules is process-global,
# so a bare `import policy` in the second agent's main.py would silently bind
# to the first agent's policy module — different code, deck, and card tables).
AGENT_PRIVATE_MODULES = ("policy", "ptcg_features", "net_infer")


def load_agent(sub_dir: Path, name: str):
    """Exec an agent's main.py with private copies of its bundled modules.

    The engine (cg) stays shared — one live battle per process — but the
    agent-private modules are evicted from sys.modules before and after the
    load so sibling imports inside main.py bind to THIS agent's files. The
    returned module keeps references to its own copies.
    """
    saved_path = list(sys.path)
    for m in AGENT_PRIVATE_MODULES:
        sys.modules.pop(m, None)
    sys.path.insert(0, str(sub_dir))
    try:
        spec = importlib.util.spec_from_file_location(name, sub_dir / "main.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved_path
        for m in AGENT_PRIVATE_MODULES:
            sys.modules.pop(m, None)
    return mod


def reset_game_state(mods):
    """Kaggle runs each episode in a fresh process, so per-process agent state
    (the cumulative think-clock that collapses search budgets near the 600s
    episode limit) starts at zero every game. Local harnesses replay many
    games per process — reset between games or later games are silently
    played by a budget-starved agent."""
    for mod in mods:
        if hasattr(mod, "_think_total"):
            mod._think_total = 0.0


class Narrator:
    def __init__(self, fh, cards, attacks):
        self.fh = fh
        self.cards = cards
        self.attacks = attacks

    def name(self, cid):
        c = self.cards.get(cid)
        return c.name if c else f"card{cid}"

    def describe_option(self, obs, select, opt):
        t = opt.get("type")
        if t == OT_END:
            return "END TURN"
        if t == OT_RETREAT:
            return "RETREAT"
        if t == OT_ATTACK:
            a = self.attacks.get(opt.get("attackId"))
            return f"ATTACK {a.name} ({a.damage} dmg)" if a else "ATTACK ?"
        if t == 1:
            return "YES"
        if t == 2:
            return "NO"
        if t == 0:
            return f"NUMBER {opt.get('number')}"
        cid = self._resolve(obs, select, opt)
        where = AREA_NAMES.get(opt.get("area"), "?")
        label = {OT_PLAY: "PLAY", OT_ATTACH: "ATTACH", OT_ABILITY: "ABILITY",
                 3: "PICK", 9: "EVOLVE", 11: "DISCARD"}.get(t, f"OT{t}")
        tgt = ""
        if t == OT_ATTACH:
            tgt = f" -> {AREA_NAMES.get(opt.get('inPlayArea'), '?')}{opt.get('inPlayIndex')}"
        return f"{label} {self.name(cid) if cid else where + str(opt.get('index'))}{tgt}"

    def _resolve(self, obs, select, opt):
        area, idx = opt.get("area"), opt.get("index")
        p = opt.get("playerIndex")
        cur = obs.get("current") or {}
        if area == 1:
            deck = select.get("deck")
            if deck and idx is not None and 0 <= idx < len(deck):
                return (deck[idx] or {}).get("id")
            return None
        if p is None:
            p = cur.get("yourIndex")
        try:
            ps = cur["players"][p]
            zone = {2: ps.get("hand"), 3: ps.get("discard"),
                    4: ps.get("active"), 5: ps.get("bench")}.get(area)
            if zone and idx is not None and 0 <= idx < len(zone) and zone[idx]:
                return zone[idx].get("id")
        except Exception:
            pass
        return None

    def board(self, obs):
        cur = obs["current"]
        out = []
        for pi, ps in enumerate(cur["players"]):
            act = (ps.get("active") or [None])
            act = act[0] if act else None
            if act:
                a = f"{self.name(act['id'])} {act['hp']}/{act['maxHp']}hp {len(act.get('energies') or [])}E"
            else:
                a = "none"
            prizes = sum(1 for _ in (ps.get("prize") or []))
            out.append(f"P{pi}[{a} bench={len(ps.get('bench') or [])} "
                       f"hand={ps.get('handCount')} deck={ps.get('deckCount')} prize={prizes}]")
        return " ".join(out)

    def decision(self, g, obs, seat, label, ctx_name, select, sel):
        opts = select.get("option") or []
        chosen = "; ".join(self.describe_option(obs, select, opts[i])
                           for i in sel if 0 <= i < len(opts)) or "(nothing)"
        self.fh.write(f"g{g} t{obs['current']['turn']:>2} P{seat}({label}) "
                      f"{ctx_name:<20} {chosen:<44} | {self.board(obs)}\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir_a", type=Path)
    ap.add_argument("--opponent", type=Path, default=None)
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--narrate", type=Path, default=None)
    ap.add_argument("--narrate-games", type=int, default=1)
    args = ap.parse_args()

    if args.seed is not None:
        import random
        random.seed(args.seed)

    dir_a = args.dir_a.resolve()
    sys.path.insert(0, str(dir_a))
    mirror = args.opponent is None
    dir_b = dir_a if mirror else args.opponent.resolve()
    if not mirror:
        sys.path.insert(1, str(dir_b))
    # Agent dirs without a bundled cg/ runtime fall back to the repo's copy,
    # or to $PTCG_ENGINE — on Kaggle this points at the OFFICIAL competition
    # engine mounted read-only under /kaggle/input (the licensed way to run
    # matches on Kaggle CPU without redistributing the engine).
    engine = Path(os.environ.get("PTCG_ENGINE") or (
        Path(__file__).resolve().parent.parent / "pokemon-tcg-ai-battle"
        / "sample_submission" / "sample_submission"))
    sys.path.append(str(engine))

    from cg import api, game  # noqa: E402

    result_log_type = int(api.LogType.RESULT)
    ctx_names = {int(c): c.name for c in api.SelectContext}
    label_a = "A:" + dir_a.name
    label_b = ("B:" + dir_b.name) if not mirror else label_a
    mod_a = load_agent(dir_a, "agent_a")
    mod_b = load_agent(dir_b, "agent_b")  # separate instance even in mirror
    agent_a, agent_b = mod_a.agent, mod_b.agent

    deck_obs = {"select": None, "logs": [], "current": None}
    deck_a, deck_b = agent_a(deck_obs), agent_b(deck_obs)
    for lbl, d in ((label_a, deck_a), (label_b, deck_b)):
        if len(d) != 60:
            print(f"FATAL: {lbl} deck phase returned {len(d)} cards")
            return 1

    narrator = None
    narrate_fh = None
    if args.narrate:
        cards = {c.cardId: c for c in api.all_card_data()}
        attacks = {a.attackId: a for a in api.all_attack()}
        narrate_fh = open(args.narrate, "w", encoding="utf-8")
        narrator = Narrator(narrate_fh, cards, attacks)

    wins_by_agent = Counter()
    wins_by_seat = Counter()
    reasons = Counter()
    turns_hist, steps_hist, decision_times = [], [], []
    contexts_seen = Counter()
    multi_picks = 0
    # behavior[label][("avail"|"chosen", option-type-name)] on MAIN decisions
    behavior = {label_a: Counter(), label_b: Counter()}

    t_all = time.perf_counter()
    for g in range(args.games):
        reset_game_state((mod_a, mod_b))
        swap = (not mirror) and (g % 2 == 1)
        seat_agents = [agent_b, agent_a] if swap else [agent_a, agent_b]
        seat_labels = [label_b, label_a] if swap else [label_a, label_b]
        seat_decks = [deck_b, deck_a] if swap else [deck_a, deck_b]

        obs, sd = game.battle_start(seat_decks[0], seat_decks[1])
        if obs is None:
            print(f"FATAL game {g}: battle_start rejected decks "
                  f"(errorPlayer={sd.errorPlayer}, errorType={sd.errorType})")
            return 1
        steps = 0
        game_reason = None
        while obs["current"]["result"] == -1:
            if steps >= MAX_STEPS_PER_GAME:
                print(f"FATAL game {g}: exceeded {MAX_STEPS_PER_GAME} steps")
                return 1
            seat = obs["current"]["yourIndex"]
            label = seat_labels[seat]
            select = obs["select"]
            contexts_seen[select["context"]] += 1
            if select["maxCount"] > 1:
                multi_picks += 1

            t0 = time.perf_counter()
            try:
                sel = seat_agents[seat](obs)
            except Exception as e:
                print(f"FATAL game {g} step {steps}: {label} raised "
                      f"{type(e).__name__}: {e}")
                return 1
            decision_times.append(time.perf_counter() - t0)

            if select["context"] == 0 and sel:  # MAIN: behavior accounting
                opts = select.get("option") or []
                present = {o.get("type") for o in opts}
                for ot, nm in BEHAVIOR_TYPES.items():
                    if ot in present:
                        behavior[label][("avail", nm)] += 1
                chosen_t = opts[sel[0]].get("type") if sel[0] < len(opts) else None
                nm = BEHAVIOR_TYPES.get(chosen_t)
                if nm:
                    behavior[label][("chosen", nm)] += 1

            if narrator and g < args.narrate_games:
                narrator.decision(g, obs, seat, label,
                                  ctx_names.get(select["context"], "?"), select, sel)

            try:
                obs = game.battle_select(sel)
            except Exception as e:
                print(f"FATAL game {g} step {steps}: engine rejected {sel!r} "
                      f"from {label} ({type(e).__name__}) — "
                      f"context={ctx_names.get(select.get('context'), '?')} "
                      f"min={select.get('minCount')} max={select.get('maxCount')} "
                      f"n={len(select.get('option') or [])}")
                return 1
            for log in obs.get("logs") or []:
                if log.get("type") == result_log_type:
                    game_reason = log.get("reason")
            steps += 1

        winner_seat = obs["current"]["result"]
        wins_by_seat[winner_seat] += 1
        if winner_seat in (0, 1):
            wins_by_agent[seat_labels[winner_seat]] += 1
        reasons[game_reason] += 1
        turns_hist.append(obs["current"]["turn"])
        steps_hist.append(steps)
        game.battle_finish()
        if args.games <= 40 or g % 50 == 0:
            print(f"game {g:>4}: winner={seat_labels[winner_seat] if winner_seat in (0, 1) else winner_seat} "
                  f"(seat P{winner_seat}) turns={obs['current']['turn']:>3} "
                  f"decisions={steps:>4} reason={game_reason}")

    if narrate_fh:
        narrate_fh.close()

    dt = time.perf_counter() - t_all
    print("\n=== SUMMARY ===")
    print(f"games: {args.games} in {dt:.1f}s ({dt / args.games:.2f}s/game)")
    if mirror:
        print(f"mirror self-play of {label_a}")
        print(f"wins by seat: P0={wins_by_seat.get(0, 0)} P1={wins_by_seat.get(1, 0)}")
    else:
        n = args.games
        for lbl in (label_a, label_b):
            w = wins_by_agent.get(lbl, 0)
            p = w / n
            ci = 1.96 * (p * (1 - p) / n) ** 0.5
            print(f"wins {lbl}: {w}/{n} = {p:.1%} ± {ci:.1%} (95% CI)")
        print(f"wins by seat (first-player check): P0={wins_by_seat.get(0, 0)} "
              f"P1={wins_by_seat.get(1, 0)}")
    print(f"result reasons (1=prizes 2=deck-out 3=no-active 4=effect): {dict(reasons)}")
    print(f"turns: min={min(turns_hist)} median={statistics.median(turns_hist):.0f} "
          f"max={max(turns_hist)}")
    print(f"decisions/game: median={statistics.median(steps_hist):.0f} "
          f"max={max(steps_hist)}")
    print(f"decision time: mean={statistics.mean(decision_times) * 1e6:.0f}us "
          f"max={max(decision_times) * 1e3:.2f}ms")
    print(f"multi-pick decisions: {multi_picks}")
    print(f"decision contexts covered: {len(contexts_seen)}/{len(ctx_names)}")
    for ctx, cnt in contexts_seen.most_common(12):
        print(f"    {ctx_names.get(ctx, f'?{ctx}'):<28} {cnt}")

    print("\nMAIN-phase behavior (chosen-when-available):")
    for lbl in dict.fromkeys([label_a, label_b]):
        b = behavior[lbl]
        parts = []
        for nm in BEHAVIOR_TYPES.values():
            avail = b[("avail", nm)]
            if avail:
                parts.append(f"{nm} {b[('chosen', nm)] / avail:.0%} of {avail}")
        print(f"  {lbl}: " + "; ".join(parts))
    print("\nVALIDATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
