"""Print full detail (all attacks incl. effect text, flags) for given card IDs."""

import sys
from pathlib import Path

ENGINE_DIR = (
    Path(__file__).resolve().parent.parent
    / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
)
sys.path.insert(0, str(ENGINE_DIR))

from cg import api  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# EnergyType: 0 IS colorless (10 is RAINBOW) — verified against api.py.
E = {0: "C", 1: "G", 2: "R", 3: "W", 4: "L", 5: "P", 6: "F", 7: "D", 8: "M",
     9: "N(dragon)", 10: "RAINBOW", 11: "TR"}

cards = {c.cardId: c for c in api.all_card_data()}
attacks = {a.attackId: a for a in api.all_attack()}

for cid in [int(x) for x in sys.argv[1:]]:
    c = cards[cid]
    flags = ",".join(
        f for f, v in [("basic", c.basic), ("stage1", c.stage1),
                       ("stage2", c.stage2), ("ex", c.ex), ("megaEx", c.megaEx),
                       ("tera", c.tera), ("aceSpec", c.aceSpec)] if v
    )
    print(f"--- {c.cardId} {c.name} | type={E.get(c.energyType)} hp={c.hp} "
          f"weak={E.get(c.weakness, '-')} resist={E.get(c.resistance, '-')} "
          f"retreat={c.retreatCost} flags=[{flags}]")
    for s in c.skills:
        print(f"    skill: {s.name}: {s.text[:160]}")
    for aid in c.attacks:
        a = attacks[aid]
        cost = "".join(E.get(e, "?") for e in a.energies)
        txt = (a.text or "").replace("\n", " ")
        print(f"    attack {aid}: {a.name} [{cost}] dmg={a.damage} {txt[:160]}")
