# v7 design — the rich-input unified net (2026-07-25)

v6 = deck + specialist prior + fallback=net + budget2.0 + heuristic eval
(shipping). v7 is the research build the 07-25 design conversation defined:
one attention trunk fed EVERY signal we can compute, with multiple heads.
Each element below is gated (field gauntlet, house rules) before it ships.

## BUILD STATUS

- **Encoder foundation DONE + math-verified (2026-07-26): `lib/ptcg_features_v7.py`** — additive/backward-compatible wrapper over ptcg_features.encode_decision (v6 agents untouched). Emits: history tokens (16 × [type-onehot|side|recency], verified well-formed), draw features (20-dim exact odds, energy detection fixed to cardType∈{5,6}, category-fraction invariant sums→1.0 with the correct deck), belief slot (10-dim, to be filled from the posterior). encode_decision_v7(obs, my_deck, history_events, opp_belief, oracle_hand) — all v7 args optional.
- NEXT: unified attention net consuming these (extend train_attention token builder with hist/draw/belief tokens) → re-encode corpus with history (encode_dataset accumulates the log stream per episode) → oracle value head → online strength estimator (task #20) → draw-odds heuristic term (#19).

## Unified input set (all heads share it)

| input | status | notes |
|---|---|---|
| dense state + card bags | built (encoder v1) | current attention net uses this |
| **history tokens** (last N actions: side, type, card, turn-delta) | v7 build | the real reason attention beats bags for OPPONENT modelling — "hoarded energy 3 turns" vs "just drew it". Needs encoder to emit action-sequence tokens + re-encode corpus. |
| **Bayesian deck-belief token** | posterior BUILT (92-93% family acc) | feed the family posterior + top-variant embedding as tokens so the net conditions on WHO it's facing instead of re-deriving it |
| **trait / strength tokens** | traits BUILT (profiles), strength = NEW | opponent's online-measured behavior + play-strength estimate (see below) |
| **draw-probability features** | PROVEN computable (this session) | see next section — new strategic capability |

## Draw prediction — PROVEN (2026-07-25 prototype)

We KNOW our own 60-card decklist; the observation exposes every revealed
zone + deckCount. So P(next draw = X) = remaining_copies(X)/unseen_space is
EXACT for our deck (demoed on a real ladder state: e.g. 4 copies left of a
key card → 14.3% next / ~37% within 3 draws). For the OPPONENT, marginalize
the same computation over the Bayesian deck posterior → decent probabilities.
Uses: outs math (P(I draw the card I need this turn), P(lethal next turn)),
deck-thinning valuation, anticipating opponent's likely enablers. The
determinizer already SAMPLES this implicitly; explicit features/heuristic
terms sharpen decisions the sampling averages out (draw-supporter timing,
"do I have an out" gates). Cheap to add as encoder features AND as a heuristic
eval term. First integration: a `draw_odds` heuristic term + net feature.

## Strength detection — the fix for Shadow's failure (reframes the shelved rank predictor)

Shadow v2 FAILED because trait-fit measures TYPICALITY, not STRENGTH — a
search-boosted clone is trait-typical yet plays above the population average
the model predicts, so trap-laying backfired (−14pp vs sbc_rocket). The fix
is NOT rank prediction (proxy, data-gated) but ONLINE PLAY-QUALITY: each
opponent decision, compare their observed move to a STRONG reference (our own
search at that node, or the top-player net argmax) and track running
agreement. High agreement = strong opponent → play straight; low = weak →
trust the population model and lay traps. This is the rank predictor's
COMEBACK, reframed as causal quality (reuses the blunder-forensics machinery,
which already judges move-quality vs references). Feeds Shadow's trust weight
as the missing dimension alongside deck-certainty/trait-fit/entropy.

## Oracle comeback — privileged value training

Oracle was NULL for the imitation POLICY (blind experts' moves are functions
of public info) and reserved for value/advantage. It comes back HERE: if the
attention VALUE head wins the evaluator quality gate, train it with oracle
features (opponent's true hand + true deck order, known offline from replays)
so value TARGETS are sharper where hidden cards genuinely decide outcomes,
then distill to a blind student for runtime (Suphx pattern). The 6th-bag
oracle encode + distill pipeline is already built. Draw-prediction ties in:
the oracle knows true deck order, so it can teach the blind net calibrated
draw/outcome distributions.

## Heads (multi-task, shared trunk)

policy · opponent-move (Shadow) · value (oracle-trained→distilled) ·
aux: deck-family · aux: opponent-traits · aux: draw-distribution.

## Compute

Bigger net + more inputs + more data (corpus now 16.8k eps) = the workload
that finally justifies GPU/TPU. TPU for the large batched trunk training if
it grows enough to benefit (torch-xla); GPU T4x2 otherwise; CPU for match
gates via the competition-attached arena. All pools in parallel per
[[gate-methodology]].
