# v6 — consolidated architecture plan (rev 2, 2026-07-24)

v5 (current champion, packaged): ISMCTS + imitation prior + net fallback +
heuristic eval + race depth + 781-deck library + lock-escape.
v6 = the Shadow update. Every component carries its own gate; anything that
fails slides to v7. House rule unchanged: **measured wins only**.

## Verdicts so far (rev 2)

| # | component | verdict |
|---|---|---|
| 1 | Family clones v2 (6 nets) | **PASS (component)** — clone > opponent_v2 > imitation_v3 on every family (archaludon MAIN 41.4/38.4/34.5). Specialist modelling is real. |
| 2 | Trap gate (opp_prior=auto) | **NO WIN yet** — 87.3 vs 91.2 control vs bc_archaludon. Cause = saturated arena, not gate logic. Retest vs sbc_* (running). |
| 2b | Generic opponent net, unconditional | **HARMFUL** — 45.7% (n=300) in the mirror: best-responding to a population model against a non-population opponent costs ~8.6pp. This is the Dudunsparce-bleed mechanism, reproduced locally. |
| 3 | Behavior traits | **BUILT** — 19,768 sides profiled; families separate sharply, rank bands do not (rank is a proxy, traits are causal — user was right). |
| 4-6 | Shadow v2 (fit tracker, confidence v2, level-k) | **BUILT + unit-verified**, flag `shadow=on`. Geometric-mean trust; vetoes on atypical behavior or flat predictions. Needs arena gate. |
| 7 | Coverage floor | design only — pending, low priority (budget curve flat ⇒ visits are not the binding constraint) |
| 8 | Attention multi-task net | training on Kaggle CPU (GPU image had a CUDA/torch mismatch); component gate = val top-1 vs bag-MLP on identical shards |
| 9 | Bayesian determinizer | **BUILT** (posterior live in the gate; +2.7pp exact-variant accuracy measured offline) |
| 10 | Learn-from-failures loop | pending — now finally has real opponents to fail against |
| 11 | Search budget | **DECIDED: budget=2.0** (2s 52.9%, 4s 52.5%, pooled 52.7% n=408; curve flattens after 2s) |
| 12 | **Deck choice** | **OPEN — potentially the biggest lever.** sbc_crustle beats our Alakazam champion 55.9%. Isolation test (same skeleton+prior, Crustle deck) running; full field gauntlet next. |

## The clone-strength discovery (rev 2's main lesson)

A bare behavior clone plays the population's AVERAGE move with no lookahead
(41-54% move accuracy ⇒ it deviates from the pilot it clones most turns and
errors compound). Measured: bc_<fam> loses ~91% to our champion — no
stronger than the rule pilot it replaced. **Fix: `agents/sbc_<fam>` =
full ISMCTS skeleton + family clone as prior + that family's deck.** Result:
sbc_archaludon 21.6%, **sbc_crustle 55.9%** (beats us). The league finally
has real opposition, and every Shadow gate is now testable in a
non-saturated arena.

Corollary: clones model the AVERAGE pilot, but the ladder opponents still
beating us are ABOVE average — which is exactly why Shadow v2's trust gating
(not raw trap-laying) is the right shape. Top-rank-only clone cuts are the
natural v7 refinement where data allows (crustle has 3,235 r<=100 sides;
archaludon only 89).

## Assembly order

1. Deck verdict (isolation test + field gauntlet) — decides what v6 pilots.
2. Shadow v2 arena gate vs sbc_* (with the chosen deck).
3. Attention component gate; promote to prior only on a win.
4. League tranche vs sbc_* → failure forensics → matchup-weighted fine-tune.
5. Assemble: flip surviving flags, set budget=2.0, package v6 + v6_opp,
   contract battery + extracted-tarball mirror validation.

Submission timing stays the user's call (teammate slot coordination; freeze
2026-08-16).
