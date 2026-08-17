"""Human-in-the-loop game vs an agent, driven through files.

Usage:
    python tools/manual_play.py --agent agents/ismcts_v2_alakazam
        --me-deck agents/ismcts_v2_alakazam/deck.csv
        --session <dir> [--seed 1]

The manual player sits in seat 0. At every non-forced decision of seat 0 the
driver writes a readable board + numbered options to <session>/state.txt and
waits for <session>/move.txt containing either option indices ("2" or "0,3")
or "auto" (delegate this one decision to the rule policy). Seat 1 is the
agent. Forced single-option decisions auto-play. A full transcript goes to
<session>/log.txt. If no move arrives within --timeout seconds the rule
policy moves and the wait is noted — the game never hangs.
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"


def load_agent(sub_dir: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, sub_dir / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", type=Path, required=True)
    ap.add_argument("--me-deck", type=Path, required=True)
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=600)
    args = ap.parse_args()

    sys.path.insert(0, str(args.agent.resolve()))
    sys.path.append(str(ENGINE))
    sys.path.append(str(ROOT / "tools"))
    from cg import api, game  # noqa: E402
    from run_local_match import Narrator  # noqa: E402
    import random
    random.seed(args.seed)

    champ = load_agent(args.agent.resolve(), "champ_agent")
    pilot = load_agent(ROOT / "agents" / "rule_pilot", "advisor")  # my advisor

    args.session.mkdir(parents=True, exist_ok=True)
    state_f = args.session / "state.txt"
    move_f = args.session / "move.txt"
    log_f = (args.session / "log.txt").open("w", encoding="utf-8")

    cards = {c.cardId: c for c in api.all_card_data()}
    attacks = {a.attackId: a for a in api.all_attack()}

    class _Buf:
        def __init__(self):
            self.lines = []
        def write(self, s):
            self.lines.append(s)

    def describe(obs):
        buf = _Buf()
        nar = Narrator(buf, cards, attacks)
        sel = obs["select"]
        cur = obs["current"]
        me = cur["players"][cur["yourIndex"]]
        lines = [f"=== TURN {cur['turn']} | you are seat {cur['yourIndex']} | "
                 f"context {sel['context']} min {sel['minCount']} "
                 f"max {sel['maxCount']} ===",
                 "BOARD: " + nar.board(obs)]
        if me.get("hand") is not None:
            hand = ", ".join(nar.name(c["id"]) for c in me["hand"] if c)
            lines.append(f"MY HAND: {hand}")
        lines.append("OPTIONS:")
        for i, o in enumerate(sel["option"] or []):
            lines.append(f"  [{i}] {nar.describe_option(obs, sel, o)}")
        adv = pilot.agent(obs)
        lines.append(f"(rule-policy would pick: {adv})")
        return "\n".join(lines), adv

    my_deck = [int(x) for x in args.me_deck.read_text().split()]
    champ_deck = champ.agent({"select": None, "logs": [], "current": None})
    obs, sd = game.battle_start(my_deck, champ_deck)
    if obs is None:
        print("battle_start failed", sd.errorPlayer, sd.errorType)
        return 1

    steps = 0
    while obs["current"]["result"] == -1 and steps < 20000:
        seat = obs["current"]["yourIndex"]
        sel = obs["select"]
        opts = sel.get("option") or []
        if seat == 1:
            mv = champ.agent(obs)
        elif len(opts) <= 1:
            mv = [0] if opts else []
            log_f.write(f"[auto-forced] {mv}\n")
        else:
            text, adv = describe(obs)
            state_f.write_text(text + "\nwrite move.txt: indices "
                               "(e.g. '2' or '0,3') or 'auto'\n",
                               encoding="utf-8")
            move_f.unlink(missing_ok=True)
            t0 = time.time()
            while not move_f.exists() and time.time() - t0 < args.timeout:
                time.sleep(1.0)
            if move_f.exists():
                raw = move_f.read_text().strip()
                mv = adv if raw.lower() == "auto" else \
                    [int(x) for x in raw.replace(" ", "").split(",") if x != ""]
            else:
                mv = adv
                log_f.write("[timeout -> rule policy]\n")
            log_f.write(f"[me] {text}\n[me chose] {mv}\n")
            log_f.flush()
        try:
            obs = game.battle_select(mv)
        except Exception as e:
            log_f.write(f"[illegal {mv}: {e}; retry with rule policy]\n")
            obs = game.battle_select(pilot.agent(obs) if seat == 0
                                     else champ._move(obs))
        steps += 1

    result = obs["current"]["result"]
    outcome = "YOU WIN" if result == 0 else ("CHAMPION WINS" if result == 1
                                             else f"result={result}")
    state_f.write_text(f"GAME OVER after {steps} decisions: {outcome}\n",
                       encoding="utf-8")
    log_f.write(f"GAME OVER: {outcome}\n")
    log_f.close()
    game.battle_finish()
    print(outcome)
    return 0


if __name__ == "__main__":
    sys.exit(main())
