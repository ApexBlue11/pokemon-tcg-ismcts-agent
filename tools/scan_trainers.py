"""List every Item and Supporter in the pool with its effect text (short),
apostrophe-normalized, so the simplest support shell can be picked by eye."""

import sys
from pathlib import Path

ENGINE_DIR = (
    Path(__file__).resolve().parent.parent
    / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission"
)
sys.path.insert(0, str(ENGINE_DIR))

from cg import api  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TYPE_NAMES = {1: "ITEM", 2: "TOOL", 3: "SUPPORTER", 4: "STADIUM"}

cards = api.all_card_data()
seen_names = set()
for want in (3, 1):  # supporters first, then items
    print(f"\n===== {TYPE_NAMES[want]}S =====")
    for c in sorted(cards, key=lambda c: c.name):
        if c.cardType != want or c.name in seen_names:
            continue
        seen_names.add(c.name)
        txt = " / ".join(s.text for s in c.skills).replace("\n", " ")
        print(f"{c.cardId:>5} {c.name:<32} {txt[:150]}")
