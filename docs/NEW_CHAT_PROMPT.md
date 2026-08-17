# New-chat kickoff prompt — Pokémon TCG AI Battle (v7 build handoff)

Paste this into a fresh Claude Code chat in `C:\Projects\Pokemon-TCG-AI-Battle`.

---

Continue the Pokémon TCG AI Battle project. Read these first, in order:
1. `CLAUDE.md` (competition facts + hard boundaries — esp. NEVER submit without my explicit go).
2. Memory index `MEMORY.md`, then the memory files it points to — especially **`v7-build-state.md`** (the live handoff), `gate-methodology.md`, `shared-benchmark-deck.md`, `imitation-pipeline.md`, `ismcts-v1-findings.md`, `archetype-bc-pivot.md`, `engine-api-gotchas.md`.
3. `docs/v7_design.md` and `docs/v7_plan.md` (the original v7 target), `docs/v6_plan.md` (shipping v6).

Where things stand: **v6 is component-complete and shipping-ready** — Crustle deck (list cruC) + Crustle-specialist prior + fallback=net + budget=2.0 + heuristic eval; base agent dir `agents/ismcts_v6_crustle`, field-avg 78% / worst 48% (Rocket). Twins NOT yet packaged/submitted (my call, on my explicit go only; a teammate holds the other submission slot). **v7 is half-built** — see v7-build-state.md for the exact module list, the adversarial self-eval of compromises, and the T4x2 solution.

Do this, in order:
1. **Check the 4 running jobs** (v7-build-state.md lists them): `ptcg-v7-train` (Kaggle, v7 nets training on CPU), `ptcg-arena-eval` (Kaggle, the pending v6 evaluator-generalizability verdict), `enc_v7_opp` local encode (verify alive), `fbattn` gauntlet. Collect any that finished; report numbers with interpretation.
2. **Build `lib/attn_infer_v7.py`** — the #1 blocker: v7 trained weights can't run in the agent without it. Numpy forward mirroring `tools/train_attention_v7.py::AttnNetV7`. Parity-test to 1e-4 AND argmax agreement (the exact-vs-tanh-GELU bug bit us once — see imitation-pipeline.md).
3. **Reconsider my compromises** flagged in v7-build-state.md — especially: belief(10d)+draw(20d) folded into ONE dense state token instead of being their own attendable tokens (conflicts with the v7 vision); the strength estimator is a weak attack-efficiency proxy not the designed move-quality-vs-reference. Decide whether to fix before or after a first gate.
4. **Gate every v7 module on FIELD GAUNTLETS** (not head-to-head), parallelized across local CPU + Kaggle CPU (competition-attached engine arena, `apexblue/ptcg-agents` dataset + `run.py` pattern) + the one GPU slot. Ablate suspects (shadow/strength, attn-as-prior), sweep the promising (budget × determinizations × depth) with the 600s time headroom.

Compute rules (from gate-methodology.md): field gauntlets over head-to-head; compute-normalize evaluator tests with `sims=N`; only 1 Kaggle GPU slot is mine (the other is reserved for my LINCS project — never take it); Kaggle match-sims use the OFFICIAL competition engine via `competition_sources` attach, NEVER upload the engine (license forbids redistribution). **GPU T4x2 workflow:** I will keep ONE persistent notebook set to GPU T4x2 in the Kaggle UI — iterate by updating that ONE kernel's code/data, don't mint new GPU kernels (the API can't set T4x2; it normalizes to a broken P100).

Ask me before: any Kaggle submission, anything in CLAUDE.md's hard boundaries.
