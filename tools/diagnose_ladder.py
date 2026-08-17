"""Diagnose our own ladder performance: fetch our submissions' episodes,
analyze wins/losses by opponent archetype, reason, and game shape.

Usage: python tools/diagnose_ladder.py 54791825 54791827 [--max-eps 60]
"""

import argparse
import gzip
import json
import socket
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ROOT / "tools"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
socket.setdefaulttimeout(90)

from cg import api  # noqa: E402
from kagglesdk import KaggleClient  # noqa: E402
import kagglesdk.competitions.types.competition_api_service as T  # noqa: E402

CARDS = {c.cardId: c for c in api.all_card_data()}
MOVE_CARD = int(api.LogType.MOVE_CARD)
OUT = ROOT / "data" / "ladder_diag"
RAW = OUT / "raw"
ROW_V = 2  # cache version: v2 = inferred reasons + statuses
_MIN_INTERVAL = 12.0  # ~300/hr
_next = [0.0]


def rate_gate():
    now = time.time()
    slot = max(now, _next[0])
    _next[0] = slot + _MIN_INTERVAL
    wait = slot - now
    if wait > 0:
        time.sleep(wait)


def call(api_c, fn, req, retries=6):
    delay = 60.0
    for _ in range(retries):
        try:
            return getattr(api_c, fn)(req)
        except Exception as e:
            if "429" in str(e):
                print(f"  429; sleeping {delay:.0f}s", flush=True)
                time.sleep(delay)
                delay = min(delay * 2, 900)
                continue
            raise
    raise RuntimeError("gave up")


def archetype_of(deck):
    pk = Counter()
    for cid in deck or []:
        c = CARDS.get(cid)
        if c and c.cardType == 0:
            pk[c.name] += 1
    main = [n for n, cnt in pk.most_common(3) if cnt >= 3]
    return "/".join(main) if main else "?"


def infer_reason(replay):
    """End-condition from the last recorded state.

    The engine's RESULT log (type 23, the one carrying `reason`) never
    appears in Kaggle replays: each agent's stored observation is what it saw
    when acting, and the terminal transition after the final action is not
    recorded. Verified across raw replays — log types present top out at 16.
    So infer: loser at 0 deck cards = deck-out; loser's last active KO'd with
    an empty bench = benched out (unless the winner was on their final prize,
    which wins first); otherwise prizes.
    """
    steps = replay.get("steps") or []
    rewards = replay.get("rewards") or [None, None]
    if not steps or None in rewards or rewards[0] == rewards[1]:
        return "?", None
    winner = 0 if rewards[0] > rewards[1] else 1
    loser = 1 - winner
    st = [str(s).upper() for s in (replay.get("statuses") or [])]
    if len(st) == 2 and st[loser] != "DONE":
        return f"opp-{st[loser].lower()}", winner

    final = None
    for step in reversed(steps):
        for ag in (step[winner], step[loser]):
            cur = (ag.get("observation") or {}).get("current") or {}
            if cur.get("players"):
                final = cur
                break
        if final:
            break
    if final is None:
        return "?", winner
    pl, pw = final["players"][loser], final["players"][winner]
    if (pl.get("deckCount") or 0) == 0:
        return "deck-out", winner
    bench = [b for b in (pl.get("bench") or []) if b]
    active = [a for a in (pl.get("active") or []) if a]
    active_serials = {a.get("serial") for a in active}
    ko_seen = False
    for ag in steps[-1]:
        for lg in (ag.get("observation") or {}).get("logs") or []:
            if (lg.get("type") == MOVE_CARD and lg.get("playerIndex") == loser
                    and lg.get("fromArea") == 4 and lg.get("toArea") == 3
                    and lg.get("serial") in active_serials):
                ko_seen = True
    if not bench and ko_seen:
        prizes_left = len(pw.get("prize") or [])
        return ("prizes" if prizes_left <= 1 else "no-active"), winner
    return "prizes", winner


def fetch_submission(api_c, sub_id, max_eps):
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    req = T.ApiListSubmissionEpisodesRequest()
    req.submission_id = sub_id
    eps = call(api_c, "list_submission_episodes", req).episodes
    done = [e for e in eps if "COMPLETE" in str(e.state).upper()]
    print(f"submission {sub_id}: {len(eps)} episodes, {len(done)} completed")
    games = []
    for e in done[:max_eps]:
        cache = OUT / f"ep-{e.id}.json"
        if cache.exists():
            row = json.loads(cache.read_text(encoding="utf-8"))
            if row.get("v") == ROW_V:
                games.append(row)
                continue
        raw = RAW / f"ep-{e.id}.json"
        if raw.exists():
            replay = json.loads(raw.read_text(encoding="utf-8"))
        else:
            rate_gate()
            rr = T.ApiGetEpisodeReplayRequest()
            rr.episode_id = e.id
            replay = json.loads(call(api_c, "get_episode_replay", rr)
                                .content.decode("utf-8"))
            raw.write_text(json.dumps(replay), encoding="utf-8")
        steps = replay.get("steps") or []
        names = replay.get("info", {}).get("TeamNames") or ["?", "?"]
        rewards = replay.get("rewards") or [None, None]
        decks = [None, None]
        for ai in (0, 1):
            if len(steps) > 1:
                act = steps[1][ai].get("action")
                if isinstance(act, list) and len(act) == 60:
                    decks[ai] = act
        turns = 0
        for step in steps:
            for ag in step:
                cur = (ag.get("observation") or {}).get("current") or {}
                turns = max(turns, cur.get("turn") or 0)
        reason, _ = infer_reason(replay)
        row = {"v": ROW_V, "ep": e.id, "teams": names, "rewards": rewards,
               "arch": [archetype_of(d) for d in decks],
               "reason": reason, "turns": turns,
               "statuses": [str(s) for s in (replay.get("statuses") or [])],
               "when": str(e.create_time)}
        cache.write_text(json.dumps(row), encoding="utf-8")
        games.append(row)
    return games


def analyze(label, games):
    # our team = the name present in every episode
    name_sets = [set(g["teams"]) for g in games if g["teams"]]
    ours = set.intersection(*name_sets) if name_sets else set()
    our_name = next(iter(ours), "?")
    w = l = 0
    loss_arch = Counter()
    win_arch = Counter()
    loss_reason = Counter()
    per_arch = defaultdict(lambda: [0, 0])
    turns_w, turns_l = [], []
    for g in games:
        if our_name not in g["teams"]:
            continue
        i = g["teams"].index(our_name)
        won = g["rewards"][i] == 1
        opp_arch = g["arch"][1 - i]
        per_arch[opp_arch][0 if won else 1] += 1
        if won:
            w += 1
            win_arch[opp_arch] += 1
            turns_w.append(g["turns"])
        else:
            l += 1
            loss_arch[opp_arch] += 1
            loss_reason[g["reason"]] += 1
            turns_l.append(g["turns"])
    print(f"\n=== {label} (as '{our_name}') ===")
    print(f"record: {w}-{l} ({w / max(1, w + l):.0%})  "
          f"med turns W={sorted(turns_w)[len(turns_w) // 2] if turns_w else '-'} "
          f"L={sorted(turns_l)[len(turns_l) // 2] if turns_l else '-'}")
    print(f"loss reasons: {dict(loss_reason)}")
    print("per-archetype record (opponent):")
    for arch, (aw, al) in sorted(per_arch.items(), key=lambda kv: -kv[1][1]):
        print(f"  {aw:>2}-{al:<2} vs {arch[:60]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subs", nargs="+", type=int)
    ap.add_argument("--max-eps", type=int, default=60)
    args = ap.parse_args()
    with KaggleClient() as c:
        api_c = c.competitions.competition_api_client
        for sid in args.subs:
            games = fetch_submission(api_c, sid, args.max_eps)
            analyze(f"submission {sid}", games)


if __name__ == "__main__":
    main()
