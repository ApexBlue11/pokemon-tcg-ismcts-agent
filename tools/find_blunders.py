"""Decision-level forensics on lost ladder games: where did our agent's
choices diverge from stronger references, and in what kinds of decisions?

Usage: python tools/find_blunders.py [--max-losses 12] [--budget 2.0]

For every decision our agent made in a lost episode (raw replays carry the
exact observations, search_begin_input included):
  ref1 = our own champion searching at a much larger budget
  ref2 = the top-player imitation net's argmax
A decision where BOTH references disagree with the played move is flagged as
a likely blunder; one-reference disagreements are 'questionable'. Aggregated
by select context and turn phase, with per-game detail for reading.
"""

import argparse
import json
import socket
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
AGENT = ROOT / "agents" / "ismcts_v2_alakazam"
sys.path.insert(0, str(AGENT))
sys.path.append(str(ENGINE))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
socket.setdefaulttimeout(90)

from cg import api  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("champ", AGENT / "main.py")
champ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(champ)

DIAG = ROOT / "data" / "ladder_diag"
RAW = DIAG / "raw"
CTX_NAMES = {int(c): c.name for c in api.SelectContext}


def fetch_loss_replays(max_losses, arch_filter=None):
    from kagglesdk import KaggleClient
    import kagglesdk.competitions.types.competition_api_service as T
    RAW.mkdir(parents=True, exist_ok=True)
    losses = []
    for p in DIAG.glob("ep-*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        if "Apex Blue" in r["teams"]:
            i = r["teams"].index("Apex Blue")
            opp_arch = (r["arch"] or ["?", "?"])[1 - i] or "?"
            if arch_filter and arch_filter.lower() not in opp_arch.lower():
                continue
            if r["rewards"][i] != 1:
                losses.append((r["ep"], i, opp_arch))
    # analyze already-downloaded replays first: no rate-gated fetches wasted
    losses.sort(key=lambda t: not (RAW / f"ep-{t[0]}.json").exists())
    losses = losses[:max_losses]
    out = []
    with KaggleClient() as c:
        api_c = c.competitions.competition_api_client
        for ep, i, arch in losses:
            cache = RAW / f"ep-{ep}.json"
            if not cache.exists():
                time.sleep(12)  # polite
                rr = T.ApiGetEpisodeReplayRequest()
                rr.episode_id = ep
                for attempt in range(5):
                    try:
                        replay = api_c.get_episode_replay(rr).content
                        cache.write_bytes(replay)
                        break
                    except Exception as e:
                        if "429" in str(e):
                            print(f"  429; waiting 120s", flush=True)
                            time.sleep(120)
                        else:
                            raise
            out.append((ep, i, arch, cache))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-losses", type=int, default=12)
    ap.add_argument("--budget", type=float, default=2.0)
    ap.add_argument("--arch", type=str, default=None,
                    help="only losses to opponents whose archetype contains "
                         "this substring (e.g. Alakazam = mirror losses)")
    ap.add_argument("--out", type=Path, default=None,
                    help="write EVERY flagged decision as jsonl for mining")
    args = ap.parse_args()

    # crank the champion's offline search up as reference-1
    champ._BUDGET = args.budget
    champ._N_DET = 3
    champ._MIN_VISITS = 12
    champ._think_total = 0.0

    losses = fetch_loss_replays(args.max_losses, args.arch)
    print(f"analyzing {len(losses)} lost games"
          + (f" (opp arch ~ {args.arch})" if args.arch else "") + "\n")

    blunders = Counter()
    questionable = Counter()
    checked = 0
    flagged_detail = []
    out_fh = open(args.out, "w", encoding="utf-8") if args.out else None
    for ep, our_i, arch, cache in losses:
        champ._think_total = 0.0  # reset panic clock per game
        replay = json.loads(cache.read_text(encoding="utf-8"))
        steps = replay.get("steps") or []
        for k in range(2, len(steps)):
            prev = steps[k - 1]
            if prev[our_i].get("status") != "ACTIVE":
                continue
            obs = prev[our_i].get("observation") or {}
            sel = obs.get("select")
            played = steps[k][our_i].get("action")
            if not sel or not isinstance(played, list) or len(played) != 1:
                continue
            opts = sel.get("option") or []
            if not (sel.get("minCount") == 1 == sel.get("maxCount")) \
                    or len(opts) < 2:
                continue
            checked += 1
            ctx = CTX_NAMES.get(sel.get("context"), "?")
            turn = (obs.get("current") or {}).get("turn") or 0
            try:
                ref1 = champ.agent(obs)
            except Exception:
                continue
            ref2 = None
            out = champ._net_forward(obs)
            if out is not None:
                import numpy as np
                ref2 = [int(np.argmax(out[0]))]
            d1 = ref1 != played
            d2 = ref2 is not None and ref2 != played
            key = f"{ctx}|{'early' if turn <= 6 else 'mid' if turn <= 14 else 'late'}"
            if d1 and d2:
                blunders[key] += 1
                if len(flagged_detail) < 15:
                    flagged_detail.append(
                        f"ep{ep} t{turn} {ctx}: played {played} "
                        f"search:{ref1} net:{ref2} (vs {arch[:30]})")
            elif d1 or d2:
                questionable[key] += 1
            if out_fh and (d1 or d2):
                out_fh.write(json.dumps(
                    {"ep": ep, "turn": turn, "ctx": ctx, "step": k,
                     "played": played, "search": ref1, "net": ref2,
                     "both": bool(d1 and d2), "opp": arch}) + "\n")

    if out_fh:
        out_fh.close()
    print(f"decisions checked: {checked}")
    print(f"blunders (both refs disagree): {sum(blunders.values())} "
          f"({sum(blunders.values()) / max(1, checked):.0%})")
    print(f"questionable (one ref disagrees): {sum(questionable.values())} "
          f"({sum(questionable.values()) / max(1, checked):.0%})")
    print("\nblunder hotspots (context|phase):")
    for key, n in blunders.most_common(12):
        print(f"  {n:>3}  {key}")
    print("\nsample flagged decisions:")
    for line in flagged_detail:
        print(" ", line)


if __name__ == "__main__":
    main()
