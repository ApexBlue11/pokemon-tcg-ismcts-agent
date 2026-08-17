"""Scan the card DB for simple single-attacker deck ingredients.

Looks for:
1. Attackers: Basic, non-ex/megaEx/tera, decent HP, with a no-effect-text
   attack that does real damage (flat number, nothing to misplay).
2. Simple trainer staples by name, for the support shell.
"""

import sys
from pathlib import Path

ENGINE_DIR = (
    Path(__file__).resolve().parent.parent
    / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
)
sys.path.insert(0, str(ENGINE_DIR))

from cg import api  # noqa: E402

ENERGY_NAMES = {
    0: "NONE", 1: "GRASS", 2: "FIRE", 3: "WATER", 4: "LIGHTNING",
    5: "PSYCHIC", 6: "FIGHTING", 7: "DARKNESS", 8: "METAL",
    9: "DRAGON", 10: "COLORLESS",
}

cards = api.all_card_data()
attacks = {a.attackId: a for a in api.all_attack()}

print("=== SIMPLE BASIC ATTACKERS (basic, not ex/mega/tera, HP>=110, "
      "has a clean attack: no effect text, damage>0) ===")
rows = []
for c in cards:
    if c.cardType != 0:  # POKEMON
        continue
    if not c.basic or c.ex or c.megaEx or c.tera:
        continue
    if c.hp < 110:
        continue
    for aid in c.attacks:
        a = attacks.get(aid)
        if a is None or a.damage <= 0:
            continue
        if (a.text or "").strip():
            continue  # effect text => not "clean"
        cost = "".join(ENERGY_NAMES[e][0] for e in a.energies)
        rows.append((
            a.damage / max(1, len(a.energies)), c.hp, c.cardId, c.name,
            a.name, a.damage, cost or "-",
            ENERGY_NAMES.get(c.energyType, "?"),
            ENERGY_NAMES.get(c.weakness, "-") if c.weakness else "-",
            c.retreatCost,
        ))

rows.sort(key=lambda r: (-r[0], -r[1]))
print(f"{'id':>5} {'name':<22} {'type':<10} {'hp':>4} {'attack':<22} "
      f"{'dmg':>4} {'cost':<6} {'weak':<9} {'ret':>3} {'dmg/E':>6}")
for dpe, hp, cid, name, aname, dmg, cost, etype, weak, ret in rows:
    print(f"{cid:>5} {name:<22} {etype:<10} {hp:>4} {aname:<22} "
          f"{dmg:>4} {cost:<6} {weak:<9} {ret:>3} {dpe:>6.1f}")

print(f"\n{len(rows)} attacker/attack rows")

print("\n=== TRAINER STAPLES PRESENT IN POOL (by name match) ===")
staples = [
    "Professor's Research", "Hop", "Nemona", "Arven", "Iono", "Judge",
    "Boss's Orders", "Poke Ball", "Poké Ball", "Nest Ball", "Ultra Ball",
    "Great Ball", "Switch", "Potion", "Super Potion", "Energy Search",
    "Energy Retrieval", "Exp. Share", "Rescue Board", "Vitality Band",
    "Defiance Band", "Big Charm", "Buddy-Buddy Poffin", "Artazon",
    "Mesagoza", "Postwick", "Sandwich", "Crispin", "Kabu",
]
for c in cards:
    if c.cardType == 0:
        continue
    for s in staples:
        if s.lower() in c.name.lower():
            skill_txt = (c.skills[0].text if c.skills else "")[:90]
            tname = {1: "ITEM", 2: "SUPPORTER", 3: "STADIUM", 4: "TOOL",
                     5: "ENERGY", 6: "SP-ENERGY"}.get(c.cardType, str(c.cardType))
            print(f"{c.cardId:>5} {tname:<10} {c.name:<28} {skill_txt}")
            break

print("\n=== BASIC ENERGY IDS ===")
for c in cards:
    if c.cardType == 5 and "basic" in c.name.lower():
        print(f"{c.cardId:>5} {c.name}")
