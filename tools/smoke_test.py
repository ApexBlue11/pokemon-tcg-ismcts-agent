"""Engine smoke test: verify the extracted cabt engine imports and responds.

Checks, in order:
1. `cg.api` / `cg.game` import (loads cg.dll via ctypes).
2. `all_card_data()` returns the card DB and known IDs resolve to expected names.
3. `all_attack()` returns the attack table.
4. `battle_start()` with the sample deck yields a live observation, then clean finish.

Exit code 0 = engine setup checks out.
"""

import sys
from pathlib import Path

ENGINE_DIR = (
    Path(__file__).resolve().parent.parent
    / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
)
sys.path.insert(0, str(ENGINE_DIR))

failures = []


def check(label: str, cond: bool, detail: str = ""):
    status = "OK " if cond else "FAIL"
    print(f"[{status}] {label}" + (f" — {detail}" if detail else ""))
    if not cond:
        failures.append(label)


# 1. Imports (this alone exercises the DLL load + GameInitialize()).
from cg import api, game  # noqa: E402

check("import cg.api / cg.game", True)

# 2. Card database.
cards = api.all_card_data()
by_id = {c.cardId: c for c in cards}
check("all_card_data() non-empty", len(cards) > 0, f"{len(cards)} cards")

expected = {
    3: "Basic {W} Energy",
    721: "Kyogre",
    723: "Mega Abomasnow ex",
    1205: "Cyrano",
}
for cid, name in expected.items():
    got = by_id.get(cid)
    check(
        f"card {cid} == {name!r}",
        got is not None and got.name == name,
        f"got {got.name!r}" if got else "missing",
    )

# 3. Attack table.
attacks = api.all_attack()
check("all_attack() non-empty", len(attacks) > 0, f"{len(attacks)} attacks")

# 4. Battle round-trip with the bundled sample deck.
deck = [int(line) for line in (ENGINE_DIR / "deck.csv").read_text().split("\n") if line.strip()]
check("sample deck.csv has 60 cards", len(deck) == 60, f"{len(deck)} cards")

obs_dict, start_data = game.battle_start(deck, deck)
check(
    "battle_start() returns live observation",
    obs_dict is not None,
    f"errorPlayer={start_data.errorPlayer} errorType={start_data.errorType}",
)
if obs_dict is not None:
    obs = api.to_observation_class(obs_dict)
    # Note: to_dataclass leaves enum-typed fields as plain ints, so render
    # the context via the enum constructor rather than attribute access.
    check(
        "first observation has select data",
        obs.select is not None and len(obs.select.option) > 0,
        f"context={api.SelectContext(obs.select.context).name}, "
        f"{len(obs.select.option)} options"
        if obs.select else "select is None",
    )
    game.battle_finish()
    check("battle_finish() clean", True)

print()
if failures:
    print(f"SMOKE TEST FAILED: {len(failures)} check(s): {failures}")
    sys.exit(1)
print("SMOKE TEST PASSED — engine setup checks out.")
