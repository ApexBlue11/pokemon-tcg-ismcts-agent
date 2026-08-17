"""Population behavior-trait profiles from harvested decisions.

Replaces rank-as-proxy with causal, observable traits (user directive):
  aggression   = attack chosen when attack available (MAIN)
  greed        = optional deck->hand effects played per MAIN decision
  disruption   = hammer/boss/xerosic-class plays per MAIN decision
  tempo        = energy attached when attach available (MAIN)
  patience     = end-turn chosen while attack was available (inverse risk)
  bench_dev    = bench plays when available (MAIN)

Output: models/behavior_profiles.json with per-family and per-rank-band
trait distributions (mean/std/percentiles) — the priors that online per-game
trait estimation shrinks toward, and the conditioning data for level-k /
trap-gate confidence.

Usage: python tools/profile_behavior.py [--out models/behavior_profiles.json]
"""

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "pokemon-tcg-ai-battle" / "sample_submission"
                    / "sample_submission"))
from cg import api  # noqa: E402

CARDS = {c.cardId: c for c in api.all_card_data()}
OT_PLAY, OT_ATTACH, OT_ATTACK, OT_END, OT_RETREAT = 7, 8, 13, 14, 12
CTX_MAIN = 0

# Disruption cards by name fragments (pool-verified ids resolved at load).
DISRUPT_FRAGS = ("hammer", "boss", "xerosic", "iono", "judge", "team rocket")
DISRUPT_IDS = {cid for cid, c in CARDS.items()
               if c.cardType in (1, 3)
               and any(f in (c.name or "").lower() for f in DISRUPT_FRAGS)}
DRAWISH = {cid for cid, c in CARDS.items() if c.cardType in (1, 3)}


def card_text(cid):
    c = CARDS.get(cid)
    return " ".join(s.text or "" for s in (c.skills if c else [])).lower()


DRAW_IDS = {cid for cid in DRAWISH
            if "draw" in card_text(cid) or "search your deck" in card_text(cid)}

FAMILIES = ["Archaludon", "Lucario", "Crustle", "Alakazam", "Team Rocket",
            "Bellibolt", "Dragapult", "Grimmsnarl", "Starmie", "Froslass",
            "Kangaskhan", "Dudunsparce", "Cynthia"]


def family(deck):
    pk = Counter()
    for cid in deck or []:
        c = CARDS.get(cid)
        if c and c.cardType == 0:
            pk[c.name] += 1
    sig = "/".join(n for n, cnt in pk.most_common(3) if cnt >= 3)
    for f in FAMILIES:
        if f in sig:
            return f.lower().replace(" ", "_").replace("team_rocket", "rocket")
    return "other"


def hand_ids(obs):
    cur = obs.get("current") or {}
    me = (cur.get("players") or [{}, {}])[cur.get("yourIndex") or 0]
    return [c.get("id") for c in (me.get("hand") or []) if c]


TRAITS = ("aggression", "greed", "disruption", "tempo", "patience",
          "bench_dev")


def side_traits(rows, ai):
    """Trait rates for one side of one episode from its MAIN decisions."""
    num = Counter()
    den = Counter()
    for row in rows:
        if row.get("kind") != "decision" or row.get("ai") != ai:
            continue
        obs = row.get("obs") or {}
        sel = obs.get("select") or {}
        if sel.get("context") != CTX_MAIN:
            continue
        opts = sel.get("option") or []
        act = row.get("act") or []
        if not opts or len(act) != 1 or not (0 <= act[0] < len(opts)):
            continue
        chosen = opts[act[0]]
        types = {o.get("type") for o in opts}
        hand = hand_ids(obs)

        if OT_ATTACK in types:
            den["aggression"] += 1
            den["patience"] += 1
            if chosen.get("type") == OT_ATTACK:
                num["aggression"] += 1
            if chosen.get("type") == OT_END:
                num["patience"] += 1
        if OT_ATTACH in types:
            den["tempo"] += 1
            if chosen.get("type") == OT_ATTACH:
                num["tempo"] += 1
        den["greed"] += 1
        den["disruption"] += 1
        if chosen.get("type") == OT_PLAY:
            idx = chosen.get("index")
            cid = hand[idx] if (idx is not None and 0 <= idx < len(hand)) \
                else None
            if cid in DRAW_IDS:
                num["greed"] += 1
            if cid in DISRUPT_IDS:
                num["disruption"] += 1
        if any(o.get("type") == OT_PLAY for o in opts):
            pass
        # bench development: playing a Pokémon to bench (PLAY of a Pokémon)
        if chosen.get("type") == OT_PLAY:
            idx = chosen.get("index")
            cid = hand[idx] if (idx is not None and 0 <= idx < len(hand)) \
                else None
            c = CARDS.get(cid)
            den["bench_dev"] += 1
            if c and c.cardType == 0:
                num["bench_dev"] += 1
        else:
            den["bench_dev"] += 1
    if den["aggression"] < 3:  # too little signal
        return None
    return {t: num[t] / den[t] if den[t] else 0.0 for t in TRAITS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=ROOT / "models" / "behavior_profiles.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    by_family = defaultdict(lambda: defaultdict(list))
    by_band = defaultdict(lambda: defaultdict(list))
    n_sides = 0
    files = sorted((ROOT / "data" / "harvest").glob("*.jsonl.gz"))
    if args.limit:
        files = files[:args.limit]
    for i, f in enumerate(files):
        try:
            rows = [json.loads(l) for l in
                    gzip.open(f, "rt", encoding="utf-8")]
        except Exception:
            continue
        if not rows or rows[0].get("kind") != "meta":
            continue
        meta = rows[0]
        decks = meta.get("decks") or [None, None]
        ranks = meta.get("ranks") or [None, None]
        for ai in (0, 1):
            tr = side_traits(rows, ai)
            if tr is None:
                continue
            n_sides += 1
            fam = family(decks[ai])
            rk = ranks[ai]
            band = ("top" if rk and rk <= 100 else
                    "mid" if rk and rk <= 600 else
                    "low" if rk else "unknown")
            for t, v in tr.items():
                by_family[fam][t].append(v)
                by_band[band][t].append(v)
        if (i + 1) % 2000 == 0:
            print(f"...{i + 1}/{len(files)}", flush=True)

    def summarize(groups):
        out = {}
        for g, traits in groups.items():
            out[g] = {}
            for t, vals in traits.items():
                vals.sort()
                n = len(vals)
                mean = sum(vals) / n
                var = sum((v - mean) ** 2 for v in vals) / max(1, n - 1)
                out[g][t] = {"n": n, "mean": round(mean, 4),
                             "std": round(var ** 0.5, 4),
                             "p25": round(vals[n // 4], 4),
                             "p50": round(vals[n // 2], 4),
                             "p75": round(vals[3 * n // 4], 4)}
        return out

    result = {"by_family": summarize(by_family), "by_band": summarize(by_band),
              "traits": list(TRAITS), "sides": n_sides}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\n{n_sides} sides profiled -> {args.out}")
    print(f"{'group':<12}" + "".join(f"{t:>12}" for t in TRAITS))
    for g in ("top", "mid", "low"):
        if g in result["by_band"]:
            row = result["by_band"][g]
            print(f"{g:<12}" + "".join(
                f"{row[t]['mean']:>12.3f}" for t in TRAITS))
    for g, row in sorted(result["by_family"].items()):
        print(f"{g:<12}" + "".join(
            f"{row[t]['mean']:>12.3f}" for t in TRAITS))


if __name__ == "__main__":
    main()
