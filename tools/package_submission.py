"""Build submission.tar.gz from an agent directory.

Usage: python tools/package_submission.py [agent_dir] [out_tar]
Defaults: agents/random_uniform -> dist/submission.tar.gz

Layout produced (files at archive root, per the sample submission):
    main.py
    deck.csv
    cg/            <- official engine runtime copied from sample_submission

Refuses to build unless:
  * deck.csv is exactly 60 integer card IDs;
  * main.py's _EMBEDDED_DECK matches deck.csv exactly (multiset + order);
  * the agent survives a battery of malformed/edge observations and always
    returns a legal-shaped selection (the never-crash contract).
"""

import importlib.util
import os
import random
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE_CG = (
    ROOT / "pokemon-tcg-ai-battle" / "sample_submission" / "sample_submission" / "cg"
)


def load_agent_module(agent_dir: Path):
    """Load main.py the way kaggle-environments does: exec() of raw source,
    NO __file__ defined. importlib sets __file__ and masked a real crash."""
    src = (agent_dir / "main.py").read_text(encoding="utf-8")
    env: dict = {"__name__": "submission_main"}
    old_cwd = os.getcwd()
    os.chdir(agent_dir)
    try:
        exec(compile(src, "<agent>", "exec"), env)
    finally:
        os.chdir(old_cwd)

    class _Mod:
        pass

    mod = _Mod()
    mod.__dict__.update(env)
    return mod


def check_agent_contract(mod, deck: list[int]) -> list[str]:
    """Exercise agent() against edge observations. Returns list of failures."""
    failures = []

    def expect(label, obs, want=None, count_range=None, n_options=0):
        try:
            for _ in range(50):
                sel = mod.agent(obs)
                if not isinstance(sel, list) or not all(
                    isinstance(i, int) for i in sel
                ):
                    failures.append(f"{label}: non-list[int] result {sel!r}")
                    return
                if want is not None and sel != want:
                    failures.append(f"{label}: expected {want!r}, got {sel!r}")
                    return
                if count_range is not None:
                    lo, hi = count_range
                    if not (lo <= len(sel) <= hi):
                        failures.append(f"{label}: len {len(sel)} not in [{lo},{hi}]")
                        return
                    if len(set(sel)) != len(sel):
                        failures.append(f"{label}: duplicate indices {sel!r}")
                        return
                    if any(i < 0 or i >= n_options for i in sel):
                        failures.append(f"{label}: index out of range {sel!r}")
                        return
        except Exception as e:  # the whole point: agent() may never raise
            failures.append(f"{label}: agent() raised {type(e).__name__}: {e}")

    def sel_obs(min_c, max_c, n, **extra):
        return {
            "logs": [],
            "current": {"yourIndex": 0},
            "select": {
                "type": 0, "context": 0,
                "minCount": min_c, "maxCount": max_c,
                "option": [{"type": 14} for _ in range(n)],
                **extra,
            },
        }

    # Deck phase: select missing or None -> the 60-card deck.
    expect("deck phase (select=None)", {"select": None, "logs": [], "current": None},
           want=deck)
    expect("deck phase (empty dict)", {}, want=deck)

    # Ordinary single pick.
    expect("1-of-1", sel_obs(1, 1, 1), want=[0])
    expect("1-of-5", sel_obs(1, 1, 5), count_range=(1, 1), n_options=5)
    # Multi-pick.
    expect("2..3-of-5", sel_obs(2, 3, 5), count_range=(2, 3), n_options=5)
    # Optional pick.
    expect("0..2-of-2", sel_obs(0, 2, 2), count_range=(0, 2), n_options=2)
    # Engine-contract violations the agent must survive by clamping.
    expect("maxCount>n", sel_obs(2, 9, 3), count_range=(2, 3), n_options=3)
    expect("minCount>n", sel_obs(5, 9, 2), count_range=(0, 2), n_options=2)
    expect("no options, min 0", sel_obs(0, 0, 0), want=[])
    # Malformed observations.
    expect("obs=None", None, want=deck)  # unreadable => treated as deck phase
    expect("select not dict-shaped",
           {"select": {"minCount": "x", "maxCount": None, "option": None}},
           want=[])
    expect("option entries garbage", sel_obs(1, 1, 3), count_range=(1, 1),
           n_options=3)
    return failures


def main() -> int:
    agent_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "agents" / "random_uniform"
    out_tar = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "dist" / "submission.tar.gz"

    main_py = agent_dir / "main.py"
    deck_csv = agent_dir / "deck.csv"
    for p in (main_py, deck_csv, ENGINE_CG):
        if not p.exists():
            print(f"ERROR: missing {p}")
            return 1

    deck = [int(x) for x in deck_csv.read_text().split("\n") if x.strip()]
    if len(deck) != 60:
        print(f"ERROR: deck.csv has {len(deck)} cards, want 60")
        return 1

    random.seed(20260715)
    sys.path.insert(0, str(agent_dir))  # sibling modules (policy.py etc.)
    mod = load_agent_module(agent_dir)

    for m, label in ((mod, "main.py"),
                     (sys.modules.get("policy"), "policy.py")):
        embedded = getattr(m, "_EMBEDDED_DECK", None) if m else None
        if embedded is not None and list(embedded) != deck:
            print(f"ERROR: _EMBEDDED_DECK in {label} does not match deck.csv")
            return 1

    failures = check_agent_contract(mod, deck)
    if failures:
        print("ERROR: agent contract checks failed:")
        for f in failures:
            print("  -", f)
        return 1
    print("agent contract checks: all passed")

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    if out_tar.exists():
        out_tar.unlink()
    def clean(ti: tarfile.TarInfo):
        name = Path(ti.name).name
        if name == "__pycache__" or name.endswith((".pyc", ".pyo")):
            return None
        return ti

    with tarfile.open(out_tar, "w:gz") as tar:
        tar.add(main_py, arcname="main.py")
        tar.add(deck_csv, arcname="deck.csv")
        # Everything else the agent dir carries (sibling modules, weights,
        # config, bundled deck lists) ships at archive root too.
        for extra in sorted(agent_dir.iterdir()):
            if extra.name in ("main.py", "deck.csv") or extra.is_dir():
                continue
            if extra.suffix in (".py", ".json", ".npz", ".cfg", ".txt"):
                tar.add(extra, arcname=extra.name)
        tar.add(ENGINE_CG, arcname="cg", filter=clean)

    with tarfile.open(out_tar, "r:gz") as tar:
        names = tar.getnames()
    size_mb = out_tar.stat().st_size / 1e6
    print(f"built {out_tar} ({size_mb:.1f} MB, {len(names)} entries)")
    for n in sorted(names):
        print("  ", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
