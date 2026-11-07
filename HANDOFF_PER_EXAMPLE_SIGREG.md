# Per-example slot regularization handoff — 2026-11-06

Workspace: `/home/jents/staircase_transformer`. All requested implementation and
experiments are complete. No experiment is running or queued. The user most
recently requested this handoff; no further training has been authorized as a
specific next experiment.

## User intent and clarification

The user wanted the **added slot vectors within each individual example** to
have a Gaussian distribution. They did not mean Gaussian matching across batch
examples. Initial explanations conflated these interpretations; this was
corrected explicitly. The user then requested a separate class, the latest
experiment settings as defaults, tests, a wider experiment, and comparison with
normal transformers. They regard the width-32 improvement as encouraging.

## Implementation

`src/training/sigreg.py` now contains two distinct public classes:

- `JointSIGReg`: existing behavior, unchanged numerically. Flatten
  `[batch, slots, width]` to `[batch, slots * width]`; batch examples are samples.
  Random projections encourage the joint batch distribution toward N(0, I).
- `PerExampleSIGReg`: new behavior. Keep `[batch, slots, width]`, project along
  random directions in `width` dimensions, and estimate characteristic functions
  **over the slot axis independently for each example**. Compare to the standard
  Gaussian characteristic function, integrate the Epps–Pulley discrepancy, scale
  by slot count, and average over examples and projections. Directions are shared
  across examples; their statistics are not pooled. Inputs are raw activations
  before the classifier's LayerNorm. This is a soft penalty, not Gaussian sampling
  or a guarantee of useful/independent slot information.

Shared validation/quadrature buffers live in private `_SIGReg`. Both losses use
FP32 under autocast and accept the trainer's isolated, checkpointed generator.
`make_regularizer` accepts `joint_sigreg` and `per_example_sigreg`; zero weight
retains the exact disabled path. No inference parameters or operations are added.

The trainer validates each regularizer's `min_batch_size`/`min_slots`:
Joint requires batch >=2 and slots >=1; per-example requires batch >=1 and
slots >=2. Existing projection FLOP accounting applies to both.

Six width-32 or width-16 vectors cannot have full-rank identity empirical
covariance (centered rank <=5), so interpret Gaussian matching as approximate.
The losses have different sample-count scaling (six slots versus batch 32);
equal weights do not mean equal effective regularization strengths.

## Defaults

`python3 train.py` now defaults to:

- Config: `configs/graph_exact_distance_per_example_sigreg.yaml`.
- Output: `results/graph_exact_distance_per_example_sigreg`.
- Shifted/staircase architecture, concat readout, width 32, FF width 64, four
  heads, 12 layers, RoPE, dropout 0, copy initialization, last-slot head init.
- `shift_start_layer: 5`, `shift_size: 1`: six added slots, shifts after layers
  6–11. `scratchpad_tokens: 4` does **not** mean four readout slots here.
- AdamW, LR 0.001, batch 32, 10,000 steps, warmup 30, weight decay 0.01,
  gradient clipping 1.0, seed 0, CUDA BF16, `compile_mode: reduce-overhead`.
- `regularizer: {type: per_example_sigreg, weight: 0.03,
  num_projections: 1024, knots: 17}`.

This takes the latest width-32 reference settings, not a newly selected learning
rate. Historical configs/results retain their original JointSIGReg settings.
Quick smoke config remains `configs/smoke.yaml` and must now be passed explicitly.
Use a fresh output directory for new runs; training refuses accidental overwrite.

## Dataset: one hop, not multi-hop

Synthetic random simple directed graphs: 12 nodes, 24 edges, 26 input positions
(24 edge tokens plus query positions), random edge order. Task: shortest directed
distance from source to target is exactly **one**; equivalently, identify a
direct source-to-target edge.

- 4,096 training, 512 validation, 512 test examples; exactly balanced labels.
- Each graph supplies a YES/NO pair with identical source and edge set. The YES
  target is one edge away; the NO target is reachable at distance >=2. Target
  in/out degrees are matched across labels.
- Graph identities are split before query generation; exact labeled graphs
  do not overlap across splits. Isomorphism classes may overlap.
- Training augmentation resamples queries and edge order, preserving labels,
  matching, and split membership. Validation/test are fixed. Data seed 1729;
  seeds 0/1/2 vary model/training randomness on the same dataset split.
- Unrestricted reachability is a chance-level shortcut; direct-edge matching
  solves this one-hop task exactly. Do not call these multi-hop reasoning results.

Protocol: `results/graph_exact_distance_harder_20261101/PROTOCOL.md`.
Two-hop configs exist, but PerExampleSIGReg has **not** been tested on two-hop
data in this work. No two-hop run is queued.

## Verification

`python3 -m unittest discover -s tests` ran 107 tests: 105 passed, two CUDA skips
in the sandbox. Focused SIGReg/width/LR/compilation tests also passed. New tests
cover independent numerical integration, per-example isolation, slot permutation
invariance, within-example collapse, BF16 gradients, RNG isolation, configuration,
exact training resume, and zero-weight equivalence. Complete experiments then
ran on GPU with BF16 and compiled transformer blocks. `git diff --check` passed.

GPU access is blocked inside the sandbox; GPU commands required approved
escalated execution. GPU: NVIDIA GeForce RTX 4070 Ti SUPER, 16 GB.

## Completed results

Best validation accuracy per run, mean ± sample SD over training seeds 0/1/2:

| Model | Width 16 | Width 32 |
| --- | ---: | ---: |
| Normal causal transformer | 53.45% ± 0.96% | 76.95% ± 14.29% |
| Normal causal transformer + batch SIGReg | 59.96% ± 5.09% | **98.96% ± 1.47%** |
| Staircase + JointSIGReg | 53.52% ± 1.37% | 57.55% ± 3.69% |
| Staircase + PerExampleSIGReg | 55.34% ± 1.63% | **89.32% ± 4.20%** |

Per-example seed scores: width 32 = 85.74%, 88.28%, 93.95%; width 16 =
53.52%, 56.64%, 55.86%. It beats the matched joint reference in all six pairs.
Mean gains over JointSIGReg: +31.77 points at width 32, +1.82 at width 16.
At width 32 it beats the unregularized normal transformer by 12.37 points but
trails normal + batch SIGReg by 9.64 points. The prior success criterion of
>=95% validation in every seed is not met by either per-example width.

All models have matching dataset fingerprints, training budgets and common
optimizer/model settings. Normal versus staircase differs in architecture and
readout; parameter counts are close (width 32: 103,522 vs 103,842; width 16:
27,186 vs 27,346). Compute is not matched. Normal batch SIGReg regularizes its
single final vector across examples; the within-example penalty needs multiple
slots and does not directly apply to that single-vector readout.

The new runs are **validation only**: no new held-out test evaluation. Existing
normal/joint studies have historical test scores, but those were not mixed into
the new comparison. Findings are exploratory, on one task/data split, with three
training seeds and one fixed LR/weight. Do not claim general staircase superiority.

## Artifacts and reuse

Pilot: `results/graph_exact_distance_per_example_sigreg_20261106/`.
Wider study: `results/graph_exact_distance_per_example_sigreg_wider_20261106/`.
The wider study reuses the unchanged pilot and trains five fresh runs. Its files:

- `REPORT.md`, `CONCLUSION.md`, `results.json`: six matched pairs and summaries.
- `NORMAL_TRANSFORMER_COMPARISON.md`, `normal_transformer_comparison.json`:
  verified comparison with existing normal-transformer runs; no retraining needed.
- `COMPLETED.json`, `status.json`: complete, active null; 12 budgets verified,
  1,200 finite history rows, 14 reference/pilot checkpoint hashes verified,
  48 source files and their snapshots verified.
- `plan.json`, `base_config.yaml`, `source_snapshot/`, `source_manifest.json`,
  `immutable_references.json`, `launch.log`, per-run configs/checkpoints/histories.
- `run_sweep.py`: study runner, supports checkpoint resume; do not rerun completed
  experiments unnecessarily.

Sweep config: `configs/graph_exact_distance_per_example_sigreg_width_sweep.yaml`.
Historical normal/joint references:
`results/graph_exact_distance_harder_one_hop_10000_20261101/`.
Earlier failed **joint** LR sweep:
`results/graph_exact_distance_staircase_lr_sweep_20261105/`.
That older negative result does not describe the new per-example regularizer.
`EXPERIMENT_LOG.md` records both studies.

The workspace contains substantial pre-existing uncommitted changes. No commits
were made; preserve all unrelated changes. `/results/` is gitignored but its
artifacts exist locally. No external messages, deployment, or publishing occurred.

## Possible next work, not yet requested

Multi-hop evaluation would address a new reasoning question. Weight/LR tuning,
unregularized staircase controls, additional dataset seeds, and diagnostics of
what the slots encode could clarify the gain. These are suggestions only; the
user has not selected or requested another experiment after the wider comparison.
