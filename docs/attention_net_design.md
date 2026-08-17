# Unified attention net — design (v1, 2026-07-23)

One trunk, many explicit heads: resolves the "expensive second brain" concern
(Q1) by sharing representation across every prediction task while keeping the
QUERYABLE outputs that planning and gating require. Nothing from the design
review is excluded; each element earns its slot or dies by measurement.

## Why explicit heads at all (Q1)

Consumers that an implicit end-to-end policy cannot serve:
- ISMCTS opponent nodes need a callable opponent POLICY distribution.
- The trap gate needs calibrated confidence + family posterior.
- Determinization needs a deck belief to sample hidden zones from.
- Component metrics (per-family accuracy slices) need separable outputs.
Shared trunk = one brain; heads = explicit read-outs of it.

## Input tokens (set attention, no fixed order)

| token group | content | count |
|---|---|---|
| my hand | card emb + zone tag | ≤10 |
| my board | card emb + hp/maxHp/energy/status/tool scalars | ≤4 |
| opp board | same + prize-count context | ≤4 |
| discards | per-pile: top-8 recent cards + count summary token | ≤18 |
| history | last 12 actions: (side, action-type, card emb, turn-delta) | 12 |
| belief | Bayesian family posterior (9-dim) + top-variant emb | 2 |
| traits | opponent's 6 online-measured behavior traits + fit score | 1 |
| global | turn, prizes both, deck counts, hand counts, energy counts | 1 |
| options | per legal option: type + resolved card emb + target scalars | ≤32 |

History tokens close the "no game memory" gap (hoarding vs just-drew is now
representable). Belief + trait tokens feed Shadow's symbolic estimates INTO
the net rather than asking it to re-derive them from scratch — the Bayesian
deck posterior stays exact/symbolic outside the net (hard evidence like an
impossible card zeroes a hypothesis instantly — Q3 — which gradient-trained
implicit beliefs cannot guarantee).

## Trunk

2-4 pre-LN self-attention layers, d=96, 4 heads (~300-700k params).
Numpy-forward implementable (matmul+softmax) for the torch-free runtime;
estimated 1-3 ms/decision at d=96 — inside budget (we spend 0.5 s searching).

## Heads (multi-task — Q2: "all jointly", tasks reinforce each other)

1. policy: option tokens × trunk context → per-option logits (our move).
2. opp-move: same scorer trained on opponent-side rows (the clone task) —
   THE queryable L0 for opponent tree nodes; per-family slices measurable.
3. value: global token → tanh(outcome).
4. deck-family: auxiliary softmax over families (true labels from harvest) —
   regularizes trunk toward deck-identity features; NOT the production deck
   belief (the Bayesian posterior stays authoritative — it is exact).
5. style: auxiliary regression of the opponent's 6 traits (labels = measured
   per-side stats from profile_behavior.py).
6. trajectory (phase 2): K-turn-ahead prize/deck deltas.

Loss = CE(policy, winner-weighted) + CE(opp-move) + MSE(value)
     + 0.3·CE(family) + 0.3·MSE(style) [+ trajectory later].

## What was already proven bad (excluded WITH evidence, per instruction)

- Outcome-label value as the search evaluator at 0.5s/depth-10: two clean
  gates lost to the heuristic (44.0/44.7). The value HEAD stays (aux task +
  future RL), but does not replace the heuristic evaluator until it wins a
  gate.
- Oracle hand as a POLICY input: principled null (blind experts' moves are
  functions of public info). Reserved for value/advantage estimation.
- Rank as an input: measured proxy — trait means barely differ across bands
  (0.285/0.270/0.297 aggression) while families differ hugely. Traits in,
  rank out (kept only as a validation label).

## Evaluation ladder (house rules)

1. Component: val top-1 vs the 55.4% MLP baseline, sliced per family; opp-move
   head accuracy per family vs opponent_v2's 38-52% MAIN range; style-head
   MAE; family-head vs 92% Bayesian baseline.
2. If policy head wins component: numpy forward port, parity test, then
   prior=net A/B at n=300 (house gate), then fallback-move A/B.
3. Kaggle GPU notebook for training (this net is big enough to want it).

## Level-k / planning-under-uncertainty tie-ins (Shadow v2, task #14)

- Opponent-node prior = blend(L0 = opp-move head | family clone,
  L1 = our policy head) with blend weight from: trait distance from
  population mean, online predictive fit, move entropy, ensemble agreement.
- Coverage floor at opponent nodes: any predicted line ≥15% mass gets
  expanded at least once per determinization (planning over A/B/C futures
  even at thin budgets).
- Confidence v2 = f(Bayesian deck certainty, move entropy, family/population
  ensemble agreement, evidence floor, online predictive-fit tracker).
