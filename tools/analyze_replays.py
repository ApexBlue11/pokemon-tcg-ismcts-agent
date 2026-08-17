"""Behavioral analysis of cached replays: what do agents actually do, and when.

Usage: python tools/analyze_replays.py

Reads every replay in scout_cache/, attributes each decision to the acting
team (kaggle-env semantics: the agent ACTIVE at step k-1 owns the action
recorded at step k, responding to its step k-1 observation), and aggregates
decision fingerprints per cohort (top = rank<=20, mid = rank 100-600) and per
(cohort, archetype) so identical decks piloted at different ratings can be
compared directly.
"""

import csv
import io
import json
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
CACHE = ROOT / "scout_cache"

sys.path.insert(0, str(ENGINE))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from cg import api  # noqa: E402

CARDS = {c.cardId: c for c in api.all_card_data()}
ATTACKS = {a.attackId: a for a in api.all_attack()}

OT_PLAY, OT_ATTACH, OT_EVOLVE, OT_RETREAT, OT_ATTACK, OT_END = 7, 8, 9, 12, 13, 14
CTX_MAIN = 0
HEAL_IDS = {1117, 1112, 1147, 1096, 1153}  # Potion variants / Poké Vital A
BOSS_ID, RARE_CANDY_ID = 1182, 1079
HEAL_SUPPORTERS = {1212, 1222, 1190, 1241}  # Cook, Fennel, Bianca's, Jacinthe


def leaderboard_ranks() -> dict[str, int]:
    zpath = CACHE / "pokemon-tcg-ai-battle.zip"
    with zipfile.ZipFile(zpath) as z:
        member = next(m for m in z.namelist() if m.endswith(".csv"))
        text = z.read(member).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    rows.sort(key=lambda r: -float(r["Score"]))
    return {r["TeamName"]: i + 1 for i, r in enumerate(rows)}


def cohort_of(rank: int | None) -> str | None:
    if rank is None:
        return None
    if rank <= 20:
        return "top"
    if 100 <= rank <= 600:
        return "mid"
    return None


def archetype_of(deck: list[int]) -> str:
    pk = Counter()
    for cid in deck:
        c = CARDS.get(cid)
        if c and c.cardType == 0:
            pk[c.name] += 1
    main = [n for n, cnt in pk.most_common(3) if cnt >= 3]
    return "/".join(main) if main else "?"


class Fingerprint:
    def __init__(self):
        self.games = 0
        self.wins = 0
        self.turns = []
        self.first_attack_turns = []
        self.main_avail = Counter()
        self.main_chosen = Counter()
        self.attack_maxdmg = [0, 0]          # [chose max, total attacks]
        self.hand_at_attack = []
        self.evolve_turns = []
        self.candy_turns = []
        self.heal_hp_frac = []
        self.heal_turns = []
        self.boss_turns = []
        self.supporter_plays = 0
        self.item_plays = 0

    def merge_game(self, won: bool, turns: int):
        self.games += 1
        self.wins += won
        self.turns.append(turns)


def analyze_replay(path: Path, ranks: dict, agg: dict):
    r = json.loads(path.read_text(encoding="utf-8"))
    steps = r.get("steps") or []
    names = r.get("info", {}).get("TeamNames") or ["?", "?"]
    rewards = r.get("rewards") or [None, None]
    if len(steps) < 3:
        return
    # decks & archetypes from the 60-card actions at step 1
    decks = [None, None]
    for ai in (0, 1):
        act = steps[1][ai].get("action")
        if isinstance(act, list) and len(act) == 60:
            decks[ai] = act
    arche = [archetype_of(d) if d else "?" for d in decks]
    final_turn = 0

    per_agent_first_attack = [None, None]
    keys = []
    for ai in (0, 1):
        rank = ranks.get(names[ai])
        coh = cohort_of(rank)
        keys.append((coh, arche[ai]) if coh else None)
        if keys[ai] and keys[ai] not in agg:
            agg[keys[ai]] = Fingerprint()

    for k in range(2, len(steps)):
        prev = steps[k - 1]
        actors = [i for i in (0, 1) if prev[i].get("status") == "ACTIVE"]
        for ai in actors:
            key = keys[ai]
            obs = prev[ai].get("observation") or {}
            sel = obs.get("select")
            action = steps[k][ai].get("action")
            cur = obs.get("current") or {}
            if not sel or not isinstance(action, list):
                continue
            turn = cur.get("turn") or 0
            final_turn = max(final_turn, turn)
            if key is None:
                continue
            fp = agg[key]
            opts = sel.get("option") or []
            ctx = sel.get("context")
            me = cur.get("yourIndex")
            my = (cur.get("players") or [{}, {}])[me] if me is not None else {}

            if ctx != CTX_MAIN or not action:
                continue
            present = {o.get("type") for o in opts}
            for t, nm in ((OT_ATTACH, "attach"), (OT_PLAY, "play"),
                          (OT_ATTACK, "attack"), (OT_RETREAT, "retreat"),
                          (OT_END, "end"), (OT_EVOLVE, "evolve")):
                if t in present:
                    fp.main_avail[nm] += 1
            chosen = opts[action[0]] if action[0] < len(opts) else {}
            ct = chosen.get("type")

            if ct == OT_ATTACK:
                fp.main_chosen["attack"] += 1
                if per_agent_first_attack[ai] is None:
                    per_agent_first_attack[ai] = turn
                a = ATTACKS.get(chosen.get("attackId"))
                offered = [ATTACKS.get(o.get("attackId")) for o in opts
                           if o.get("type") == OT_ATTACK]
                maxdmg = max((x.damage for x in offered if x), default=0)
                fp.attack_maxdmg[1] += 1
                if a and a.damage >= maxdmg:
                    fp.attack_maxdmg[0] += 1
                fp.hand_at_attack.append(my.get("handCount") or 0)
            elif ct == OT_EVOLVE:
                fp.main_chosen["evolve"] += 1
                fp.evolve_turns.append(turn)
            elif ct == OT_ATTACH:
                fp.main_chosen["attach"] += 1
            elif ct == OT_RETREAT:
                fp.main_chosen["retreat"] += 1
            elif ct == OT_END:
                fp.main_chosen["end"] += 1
            elif ct == OT_PLAY:
                fp.main_chosen["play"] += 1
                hand = my.get("hand") or []
                idx = chosen.get("index")
                cid = (hand[idx] or {}).get("id") if (
                    idx is not None and 0 <= idx < len(hand)) else None
                c = CARDS.get(cid)
                if c:
                    if c.cardType == 3:
                        fp.supporter_plays += 1
                    elif c.cardType == 1:
                        fp.item_plays += 1
                if cid == RARE_CANDY_ID:
                    fp.candy_turns.append(turn)
                elif cid == BOSS_ID:
                    fp.boss_turns.append(turn)
                elif cid in HEAL_IDS or cid in HEAL_SUPPORTERS:
                    act_pk = (my.get("active") or [None])[0]
                    if act_pk and act_pk.get("maxHp"):
                        fp.heal_hp_frac.append(act_pk["hp"] / act_pk["maxHp"])
                    fp.heal_turns.append(turn)

    for ai in (0, 1):
        if keys[ai]:
            fp = agg[keys[ai]]
            fp.merge_game(rewards[ai] == 1, final_turn)
            if per_agent_first_attack[ai]:
                fp.first_attack_turns.append(per_agent_first_attack[ai])


def med(xs, fmt="{:.0f}"):
    return fmt.format(statistics.median(xs)) if xs else "-"


def main():
    ranks = leaderboard_ranks()
    agg: dict[tuple, Fingerprint] = {}
    n = 0
    for path in sorted(CACHE.glob("episode-*-replay.json")):
        try:
            analyze_replay(path, ranks, agg)
            n += 1
        except Exception as e:
            print(f"skip {path.name}: {type(e).__name__}: {e}")
    print(f"analyzed {n} replays\n")

    rows = sorted(agg.items(), key=lambda kv: (kv[0][0], -kv[1].games))
    hdr = (f"{'cohort':<5} {'archetype':<34} {'games':>5} {'win%':>5} "
           f"{'turns':>5} {'atk@1st':>7} {'atk%':>5} {'maxdmg%':>7} "
           f"{'hand@atk':>8} {'evolves':>7} {'candy':>5} {'heal@hp%':>8} "
           f"{'boss/g':>6} {'end%':>5}")
    print(hdr)
    print("-" * len(hdr))
    for (coh, arch), fp in rows:
        if fp.games < 2:
            continue
        atk_av = fp.main_avail["attack"]
        end_av = fp.main_avail["end"]
        print(f"{coh:<5} {arch[:34]:<34} {fp.games:>5} "
              f"{100 * fp.wins / fp.games:>4.0f}% "
              f"{med(fp.turns):>5} {med(fp.first_attack_turns):>7} "
              f"{100 * fp.main_chosen['attack'] / atk_av if atk_av else 0:>4.0f}% "
              f"{100 * fp.attack_maxdmg[0] / fp.attack_maxdmg[1] if fp.attack_maxdmg[1] else 0:>6.0f}% "
              f"{med(fp.hand_at_attack):>8} "
              f"{fp.main_chosen['evolve'] / fp.games:>7.1f} "
              f"{len(fp.candy_turns) / fp.games:>5.1f} "
              f"{med([100 * x for x in fp.heal_hp_frac]):>8} "
              f"{len(fp.boss_turns) / fp.games:>6.1f} "
              f"{100 * fp.main_chosen['end'] / end_av if end_av else 0:>4.0f}%")

    print("\nlegend: atk@1st = median turn of first attack; atk% = attacked when "
          "attack available; maxdmg% = chose the max-damage attack offered; "
          "hand@atk = median hand size when attacking; heal@hp% = median active "
          "HP fraction when healing; end% = ended turn while other options existed")


if __name__ == "__main__":
    main()
