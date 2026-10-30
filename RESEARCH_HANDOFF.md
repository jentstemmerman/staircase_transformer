# SCT research handoff

Last updated: 2026-10-30. Workspace: `/home/jents/staircase_transformer`.

## Preliminary findings on 2026-10-30

The long study is still running: all 12 calibration trials and **32/120 main
runs** are complete at this snapshot. All five variants have completed hops 1
and 2 for seeds 0/1/2. Hop 3 is in progress; hops 4–8 remain pending. The user
discussed whether higher hops are worth continuing but has **not instructed a
pause or cancellation**. Preserve the running worker and its frozen protocol.

Calibration selected **gain 0.03** under the predeclared accuracy-first rule:
mean fixed-12k validation accuracy was 73.975%, versus 73.389% for 0.003 and
72.900% for 0.01. This is a narrow selection, not a demonstrated optimum;
0.003 had slightly lower mean cross entropy. The gain is now fixed for both
regularized variants and every main hop/seed.

The following are **validation-selected test** mean ± sample run-seed SD,
three seeds each, after the full 32,000-step budget:

| Variant | One hop | Two hops |
|---|---:|---:|
| Causal | 99.48% ± 0.41% | 50.78% ± 2.30% |
| Causal + SIGReg | 99.61% ± 0.52% | 52.34% ± 2.71% |
| Shifted last | 99.09% ± 0.81% | 52.21% ± 1.77% |
| Concat | 99.22% ± 0.20% | 50.72% ± 3.28% |
| Concat + joint SIGReg | 98.83% ± 1.70% | 50.72% ± 1.66% |

All variants eventually approach 99% on one hop. Within the **new 32k cosine
schedule**, mean validation at step 8k was 85.68% for causal versus 99.93% for
causal+SIGReg, and 76.11% for concat versus 93.62% for concat+SIGReg. Thus
SIGReg can accelerate learning of the simple task and the benefit is not
specific to three-slot concatenation; it does not establish a higher final
one-hop accuracy ceiling. These milestone results are not schedule-matched
to the earlier standalone 8k runs.

Two-hop generalization remains near chance despite much better training fit.
Final online augmented-batch training accuracy averages 91.40% for causal,
97.14% for causal+SIGReg, 89.56% for shifted-last, 79.25% for concat, and
94.99% for concat+SIGReg; final validation stays near 50%. The train/validation
gap is evidence of overfitting under this setup. It is not proof that these
architectures cannot reason over multiple hops generally. Three-hop seed-0
test scores so far are 52.34% causal and 47.46% causal+SIGReg; other variants
and seeds are incomplete and no higher-hop conclusion is justified yet.

SIGReg is applied **once to final selected raw readout vectors before final
LayerNorm**, not separately at intermediate layers. In the current four-layer,
26-position concat model all three added slots survive to the final layer and
are regularized jointly in 192 dimensions. Causal uses its final readout vector
in 64 dimensions. Regularizer gradients backpropagate through earlier blocks.

Selected-checkpoint probes show less slot similarity for learned one-hop
SIGReg models (minimum pairwise cosine about 0.721–0.913 versus 0.979–0.998
plain), while selected two-hop checkpoints remain highly similar, about
0.989–0.994, and near chance. They are validation-only frozen-head probes and
do not establish unique intermediate reasoning roles.

The run seed controls initialization, training-sample order, and augmentation
nonces. The report's inherited phrase "initialization-seed SD" should be read
as run-seed SD; it does not measure different graph-dataset seeds.

## Current request: longer multi-hop study with calibrated SIGReg

The user explicitly requested a **new agent**, longer multi-hop experiments,
thorough execution while they sleep, and a good SIGReg gain. A dedicated agent
`/root/multihop_study` is preparing the runner and will own execution/audits.
**State at this update: RUNNING on GPU, in the main study; gain is frozen at
0.03.** Independent
worker PID **1121703** was launched with `start_new_session=True`; the launcher
exited successfully. CUDA BF16 progress was independently verified through
step 500 of the first gain-.003/hop-1/seed-0 calibration trial and subsequently
through completion of calibration and the first 32 main runs. The host PID is
not visible to `ps` inside the sandbox; advancing logs/checkpoints/status are
the reliable health signal. The full experiment is not complete.

Output root: `results/graph_random_multihop_long_32000_20261029/`.
Live log: `results/graph_random_multihop_long_32000_20261029.launch.log`.
`status.json` records active phase/run, counts, PID and the resume command.
`plan.json` predeclares all trials and tasks. `source_snapshot/` and
`source_hashes.json` preserve the executed source; changing tracked study
source during the experiment will trigger its integrity guard.

Launched command:

```bash
python3 -u -m src.training.multihop_study \
  --config configs/graph_random_multihop_long_32000.yaml \
  --output results/graph_random_multihop_long_32000_20261029 --detach
```

Resume only if the original worker is no longer active; an exclusive lock
prevents duplicate workers:

```bash
python3 -u -m src.training.multihop_study \
  --config results/graph_random_multihop_long_32000_20261029/base_config.yaml \
  --output results/graph_random_multihop_long_32000_20261029 --resume --detach
```

Runner: `src/training/multihop_study.py`; incremental reports:
`src/analysis/multihop_study.py`. Latest prelaunch full suite: **78 tests,
76 passed, two CUDA skips**, archived in the study root's
`verification_tests.log`. Includes CPU all-five-variant/two-hop end-to-end
preflight, validation-only gain selection/ties, exact calibration-history reuse,
idempotent resume, cache invalidation, source snapshots and overwrite refusal.
The dedicated agent continues monitoring; the runner also self-drives every
phase without requiring chat-turn activity.

The agreed scientific plan is:

- Calibrate concat's joint SIGReg gain over **0.003 / 0.01 / 0.03**, hops **1/2**,
  seeds **0/1**: 12 trials, each with a planned **32,000-step cosine schedule**,
  stopped at **12,000** for validation-only selection. Choose highest mean
  fixed-step validation accuracy, then lower mean cross entropy, then smaller
  gain. No test inference during calibration.
- Freeze one selected gain for all regularized main runs, including the causal
  control; do not tune separately by hop or seed.
- Main study: hops **1–8**, seeds **0/1/2**, **32,000 steps** each, five variants:
  causal, causal+SIGReg, shifted-last, concat, concat+jointSIGReg. **120 runs**.
  These are separate single-hop tasks, not a curriculum or mixed-hop training.
- Use the existing random-graph ladder data and optimizer settings: 16 vertices,
  24 edges, 4,096 training/512 validation/512 test examples, edge tokens,
  augmented queries and edge ordering, data seed 1729, four layers, width 64,
  four heads, RoPE, batch 32, LR .001, warmup 30, weight decay .01, clip 1.0,
  50-million generation-attempt cap, GPU BF16.
- Start main execution with hop 2 seed 0 across all variants so multi-hop
  evidence arrives early. Retain equal budgets even for near-chance runs.
- Winning calibration checkpoints may continue exactly to 32k in separate main
  directories, preserving optimizer/RNG/sampler/schedule/history and earliest
  best checkpoint selection; report all calibration costs separately.
- Evaluate test once per fully trained run's validation-selected checkpoint;
  never use test for gain selection, stopping, or retuning. Save incremental
  reports, source archives, data audits, checkpoint audits and resume metadata.

The user was told the full main design takes approximately **25–35 GPU hours**;
calibration adds preparation/training cost. They did not impose a shorter cap.
Preserve all existing checkpoints and source edits. CUDA is hidden in sandbox;
new GPU commands require the normal `require_escalated` tool approval unless
matching an existing approved command prefix.

## Recent completed refactor and one-hop experiments

The three primary source packages are `src/models/causal/`, `shifted_last/`, and
`shifted_concat/`. Each concrete class implements its own forward loop, mask
policy, transitions and readout. `common/base.py` is an abstract base with only
configuration, embeddings, input validation and shared transformer blocks.
`common/shifted.py` contains plain shared functions, not a shifted superclass.
Historical scratchpad/bidirectional implementations are in `models/baselines/`.

`TransformerClassifier` in `models/common/classifier.py` **contains** and calls
a transformer; it is not a transformer base class. The primary API is
`TransformerClassifier(transformer, num_classes)`; configuration callers use
`TransformerClassifier.from_config(...)`. New checkpoints prefix backbone
weights with `transformer.`; loading migrates historical flat names. Raw
backbones return `[batch, selected_slots, d_model]` before final LayerNorm.

Joint SIGReg is isolated in `src/training/sigreg.py`, adapted with attribution
from the official LeWorldModel implementation. Configure it under
`training.regularizer`, with `type: joint_sigreg`, a `weight`,
`num_projections: 1024`, and `knots: 17`. It concatenates raw slots before
random projection and matches the batch distribution to N(0,I), in FP32.
A separate checkpointed generator (`regularizer_rng`) preserves the model's
RNG stream. `train_loss` is cross entropy; `regularizer_loss` is unweighted
SIGReg; `total_train_loss` is the optimized sum. Weight zero follows the
original path exactly. The classifier's generic `classify(features)` applies
its head without repeating the backbone computation.

Latest full suite: **75 tests, 73 passed and two CUDA skips**. CPU tests cover
an independent statistic calculation, copied-Gaussian detection, all-slot
gradients, autocast/FP32 behavior, regularized exact resume and zero-weight
equivalence. Actual GPU BF16 training and frozen-slot probes also completed.

Completed one-hop seed-0 final **validation**, same data and 8,000 steps:

| Variant | Final validation |
|---|---:|
| Causal | 75.59% |
| Shifted last | 94.14% |
| Concat, unregularized | 63.28% |
| Concat + joint SIGReg 0.01 | 90.82% |
| Concat + joint SIGReg 0.1 | 57.81% |

Sources: `results/model_refactor_gpu_one_hop_20261029/` and
`results/joint_sigreg_one_hop_20261029/comparison.md`. No test was evaluated in
these newer one-hop checks. The coefficient 0.01 was helpful in this single
seed; this does not establish a repeatable architecture advantage. A regularized
causal control has not yet been run and is part of the new study.

Unregularized concat was also continued from 8k to **24k**, retaining AdamW and
RNG state at terminal LR .0001. It reached 94.34% final validation and 94.92%
best at step 23,600. Artifacts: the original root's `concat_continuation/`.
`train(..., extend_to=N)` explicitly extends completed runs while preserving
the original `schedule_steps`; the new main study instead uses fresh 32k
cosine schedules and is not directly equivalent to that continuation.

Slot probes: at unregularized 24k, head-input cosine was 0.9977–0.9996 and
each slot alone retained roughly 94% accuracy. With SIGReg .01 at 8k, cosine
fell to 0.9104–0.9655 and replacing all features by slot 3 reduced accuracy
from 90.82% to 84.18%. Slot 1 alone still gave 90.82%, so three complementary
reasoning roles are not established. These are frozen-head input ablations,
not removal of earlier computational contributions. See both output roots'
slot-analysis directories. All checkpoint hashes remained unchanged.

## Completed request: causal and bidirectional Transformer baselines

The user explicitly requested **both** standard causal and bidirectional
Transformer baselines and said there was time to run them while they were out.
**All 48 new CUDA BF16 runs completed and passed the audits. No experiment
training process remains running.** Together with the preserved SCT controls,
there are 96 matched runs: four variants, hops 1–8, seeds 0/1/2 and 8,000 steps.
Each depth is separate fresh training, not a curriculum or extrapolation.

| Hops | Causal | Encoder | SCT last | SCT concat |
|---:|---:|---:|---:|---:|
| 1 | 76.11% ± 23.54% | 50.72% ± 0.92% | 80.73% ± 11.38% | 76.04% ± 15.35% |
| 2 | 52.41% ± 2.71% | 50.07% ± 0.92% | 53.52% ± 2.93% | 52.60% ± 4.61% |
| 3 | 52.02% ± 0.88% | 49.28% ± 1.08% | 51.76% ± 0.70% | 50.72% ± 2.51% |
| 4 | 50.46% ± 1.44% | 49.87% ± 0.41% | 50.52% ± 2.90% | 47.72% ± 1.99% |
| 5 | 49.80% ± 2.17% | 52.54% ± 2.30% | 49.22% ± 3.12% | 52.21% ± 3.54% |
| 6 | 50.33% ± 3.03% | 50.72% ± 0.79% | 49.09% ± 2.47% | 49.67% ± 0.79% |
| 7 | 49.48% ± 0.49% | 49.28% ± 1.37% | 50.39% ± 0.20% | 49.61% ± 2.54% |
| 8 | 52.86% ± 2.76% | 53.32% ± 1.22% | 52.60% ± 1.93% | 51.37% ± 1.41% |

Scores are validation-selected test mean ± sample model-seed SD. Causal
learns one-hop queries with large seed variation, comparable to SCT at this
budget. The encoder underfits one-hop with its learned classification-token
readout. Multi-hop results remain near chance under these fixed settings;
do not infer general Transformer incapacity, or a reliable SCT workspace
advantage from these floor-level comparisons.

Causal retains all 26 input positions and reads the final original query
state after four layers: 136,386 parameters, equal to SCT last-slot.
Bidirectional uses full attention and an appended learned classification
token: 27 positions and 136,450 parameters (64 extra). This changes both
the mask and readout construction, so it is not a mask-only ablation.
SCT uses three copy-inserted replacement slots across four layers, with
26 total positions. Classifier modes are `last` for both normal baselines.

Output: `results/graph_random_transformer_baselines_8000/`.
`summary.md` gives final interpretation, setup, test table and training fits.
`architecture_comparison.md`, `.json`, `.png` compare all four variants.
`analysis.md` and `ladder_summary.json` preserve per-run baseline scores.
`hops_1` through `hops_8` contain full run configs/history/checkpoints/predictions
and full dataset audits. `checkpoint_audit.json` verifies all 48 baseline
best/last checkpoint pairs, full budgets, precision, parameter counts,
sequence lengths, and exact data/sampler-stream matching to SCT. All 96
original SCT checkpoint hashes were rechecked unchanged. Training/data
settings stayed fixed, including clip 1.0, augmentation, schedule and the
previously declared 50-million-attempt cap. No data constraints were relaxed.
`monitoring.jsonl`, `training.log`, and `verification_tests.log` preserve
progress and verification evidence. No further experiment started after hop 8.

Executed command (use a fresh output directory for reproduction):

```bash
python3 -u -m src.training.hop_ladder \
  --config configs/graph_random_hop_ladder_8000.yaml \
  --output results/graph_random_transformer_baselines_8000 \
  --max-hops 8 --steps 8000 --seeds 0 1 2 \
  --architectures causal bidirectional --readouts last \
  --reference results/graph_random_hop_ladder_8000
```

The runner/report modules now support architecture/readout lists while
preserving the default SCT comparison. Combined reporting refuses unmatched
settings or dataset audits and only writes to the new baseline output root.
The full suite passed 58 tests with two CUDA skips (60 total), including
both baselines in the two-hop CPU smoke test, combined reporting, parameter
counts, rejection of a mismatched fingerprint and invalid causal+concat.

## Completed request: 8,000-step hop ladder

The user requested a for-loop over hops 1 through 8, both SCT readouts, seeds
0/1/2, and corrected the budget to **8,000 steps**. They then went to bed and
explicitly asked for continued monitoring. **All 48 fresh CUDA BF16 SCT runs
completed and were verified.** The later normal Transformer baselines above
reuse these controls. No experiment training process is currently running.

Each hop was trained separately (`[1]`, `[2]`, ..., `[8]`) with fresh model and
optimizer state. This was not a curriculum, mixed-hop run, or path-length
extrapolation test. Checkpoints use earliest maximum validation accuracy.

| Positive hops | Last-slot test | Concat test |
|---:|---:|---:|
| 1 | 80.73% ± 11.38% | 76.04% ± 15.35% |
| 2 | 53.52% ± 2.93% | 52.60% ± 4.61% |
| 3 | 51.76% ± 0.70% | 50.72% ± 2.51% |
| 4 | 50.52% ± 2.90% | 47.72% ± 1.99% |
| 5 | 49.22% ± 3.12% | 52.21% ± 3.54% |
| 6 | 49.09% ± 2.47% | 49.67% ± 0.79% |
| 7 | 50.39% ± 0.20% | 49.61% ± 2.54% |
| 8 | 52.60% ± 1.93% | 51.37% ± 1.41% |

Values are mean ± sample model-seed SD on fixed held-out data. Both readouts
learn one-hop queries, with substantial variation. Multi-hop scores remain
near chance despite strong training-stream fitting. Do not infer a readout
advantage or a representational impossibility from this generalization floor.

Output: `results/graph_random_hop_ladder_8000/`. Read `summary.md` for the
final interpretation/setup, `analysis.md` for individual selected steps/scores,
`ladder_summary.json` for raw aggregates, and `test_by_hops.png` for the curve.
`hops_1/` through `hops_8/` preserve every run and dataset audit.
`checkpoint_audit.json` verifies all 48 best/last checkpoint pairs, configs,
CUDA BF16 precision, full budgets, fingerprints and matching final sampler RNG
states between readouts; it also records checkpoint hashes. All eight full
dataset audits passed, with 128 augmented examples checked per stage.
`monitoring.jsonl`, `training.log`, and `verification_tests.log` preserve
overnight monitoring, execution and test evidence.

The base config is `configs/graph_random_hop_ladder_8000.yaml`.
`src/training/hop_ladder.py` runs the loop and `src/analysis/hop_ladder.py`
reports results. Only hops and the requested budget changed scientifically.
To obtain rare eight-hop graphs, the explicitly documented rejection cap was
raised to 50 million attempts per split; acceptance rules, deterministic
prefixes, data sizes, graph density and degree matching stayed unchanged.
Model, clipping (1.0), augmentation, optimization and selection stayed fixed.
The GPU was shared with the user’s game during part of the sweep; the user
asked to ignore contention. Do not infer readout speed differences from timing.

Executed command (use a new output root for reproduction):

```bash
python3 -u -m src.training.hop_ladder \
  --config configs/graph_random_hop_ladder_8000.yaml \
  --output results/graph_random_hop_ladder_8000 \
  --max-hops 8 --steps 8000 --seeds 0 1 2
```

Historical sections below describe earlier experiments. The completed ladder
supersedes earlier suggestions to stop or gate progression after one-hop.

## Previous one-hop request (completed)

The user requested the first gradual-difficulty comparison: **one-hop-only
random graphs**, last-slot versus concatenation, seeds 0/1/2 at 5,000 steps.
All six runs completed under `results/graph_random_one_hop_readouts_5000`.
The new `configs/graph_random_one_hop_readouts.yaml` changes only `data.hops`
from the harder configuration. This diagnostic preceded the completed ladder.
Last-slot test is **69.08% ± 11.73%**, concatenation
**50.78% ± 0.52%** (sample seed SD). Last-slot learns late with substantial
variation; concatenation remains near chance. No training process is running.
Dataset and saved-artifact verification passed; see the output's `analysis.md`,
`dataset_audit.json`, `artifact_audit.json`, and reusable
`src/analysis/graph_data_audit.py`. Curves are in
`results/graph_random_one_hop_readouts_5000_plots/`.
The later 8,000-step ladder now covers hops 1 through 8; this 5,000-step
snapshot is historical. The GPU was shared with the user's game;
do not use these runs as a wall-time speed comparison.

Keep code clean and use separate modules for substantial analysis. The user
sometimes runs experiments themselves, but has also explicitly authorized GPU
experiments in this session. Use new output directories. Do not silently change
clipping, architecture, checkpoint selection, or other settings while changing
data difficulty. Clearly distinguish a mixed-hop training run from separate
per-hop training runs and from a curriculum.

## Current architecture

- `src/models/__init__.py`: four architectures (`causal`, `scratchpad`, `shifted`,
  `bidirectional`) sharing pre-norm transformer blocks. RoPE acts on freshly
  computed Q/K at current sequence indices. There is **no KV cache**.
- Shifted SCT shifts **after each non-final block**, including its residual
  additions. With `shift_size: 1`, `[A,B,C,D]` becomes `[B,C,D,D]` under the current
  default `shift_init: copy`. Copies preserve gradients; there is no final shift.
  For larger shifts, every appended slot copies the previous rightmost state.
- Historical SCT used fresh learned insertion parameters. That remains available
  as `shift_init: learned`; old checkpoints without this field load as learned.
- `src/models/readouts.py`: `readout: last` (default) uses the final rightmost
  state; `readout: concat` normalizes each added slot separately using shared
  LayerNorm, concatenates them in insertion order, and applies one linear head.
  It excludes original input slots. If a deep model discards added slots, their
  last processed states are saved before eviction with gradients preserved.
  Concat requires shifted architecture with at least two layers.
- `readout_init: random` is the historical default. `readout_init: last_slot`
  initializes a concat head as `[0,...,0,W_last]`, with the same bias, scale, and
  CPU RNG consumption as the ordinary last-slot head. Earlier weights are
  trainable, not frozen. Old checkpoints without this field load as random.
- Changing readout/initialization explicitly on resume is rejected; omitted
  settings inherit the checkpoint. Existing checkpoint parameter keys are kept.

## Important audit finding

Matched initialization gives matching logits and **raw** backbone gradients,
but does not give matching gradients after the trainer's **global norm clipping**.
The extra classifier weights have nonzero gradients even when initialized to
zero, increasing the global norm and changing the clipping multiplier.
On seed 0's first easy-task BF16 batch: norms were 1.3253 versus 2.1057 and clip
factors 0.7546 versus 0.4749. This is a measured additional training difference,
not a demonstrated cause of the full accuracy gap. AdamW's normalization means
these factors are not proportional update magnitudes.

`src/analysis/readout_audit.py` checks logits, gradients before/after clipping,
and AdamW updates over the initial five warmup steps. Holding earlier head
weights at zero by masking their gradients reproduces last-slot logits at every
tested step. CPU backbone weights are identical; GPU BF16 differs by at most
5.96e-8. Prior and repeated last-slot controls have bitwise-identical saved
model/optimizer/scheduler/RNG states across all three seeds. The GPU audit rerun
exactly matched its previous JSON.

Evidence: `results/edge_tokens_readouts_matched_init/path_audit_cuda.json`,
`path_audit_cuda_repeat.json`, `path_audit_cpu.json`, and `controls_audit.json`.

## Completed experiments

All scores below are validation-selected **test** accuracy, mean ± sample SD
across model seeds 0,1,2. Selection maximizes validation accuracy with earliest
ties. Final checkpoints may score differently; do not substitute final scores
after inspecting test results. Historical CPU and GPU results should not be
treated as precision-matched experiments.

### Easy edge-token task

Eight vertices, eight edges, two disconnected relabeled four-node cycles;
positive queries are one-hop edges, negatives unreachable. Edge tokens use
shared source/destination factor embeddings. Query/edge-order training
augmentation is enabled. This is a learnability diagnostic, not a substantial
multi-hop reasoning benchmark. Width 64, four layers, FF 128, four heads, RoPE.

| Budget and initialization | Last-slot SCT | Concat SCT |
|---|---:|---:|
| 1,500 steps, random concat head | 82.0% ± 0.8% | 54.9% ± 7.9% |
| 1,500 steps, matched head | 82.0% ± 0.8% | 62.2% ± 8.0% |
| 5,000 steps, matched head | 98.7% ± 1.6% | 99.2% ± 0.0% |

The 5,000-step runs are fresh runs with the cosine schedule spanning 5,000 steps,
not checkpoint continuations. Concat caught up; the tiny nominal advantage on a
nearly saturated test set does not establish superiority. Zero seed SD means
equal observed accuracies, not zero uncertainty. Each easy test has 128 examples
on 64 graphs. Concat adds 256 head parameters in this four-layer, width-64,
two-class setup.

Configs and reports:

- `configs/phase1_edge_tokens.yaml`
- `configs/phase1_edge_tokens_matched_readout.yaml`
- `configs/phase1_edge_tokens_matched_readout_5000.yaml`
- `results/edge_tokens_readouts_matched_init/analysis.md`
- `results/edge_tokens_readouts_matched_init_5000/analysis.md`
- Relevant output roots: `results/edge_tokens_readouts`,
  `results/edge_tokens_readouts_matched_init`,
  `results/edge_tokens_readouts_matched_init_5000`.

### Harder random-graph task (most recent)

Config: `configs/graph_harder_readouts.yaml`.
Six 5,000-step CUDA BF16 runs, same backbone depth/width, copy insertion,
matched initialization, global clip 1.0, lr .001, warmup 30, batch 32.

- Random directed graphs: 16 vertices, 24 edges, 26 edge-token/query slots.
- Positive shortest paths: mixed `[1,2,4,6]` during training; negatives unreachable,
  target in/out degrees matched within each graph/query pair.
- 4,096 base training examples / 2,048 graphs, augmented queries and edge order.
- Validation and test: each 512 examples / 256 graphs; each hop group contains
  128 examples, balanced 64/64 by label. Splits have disjoint graph IDs.
- Graph labels, degree matching, 128 augmented samples and saved fingerprints
  were verified. See `results/graph_harder_readouts_5000/dataset_audit.json`.

| Readout | Test mean ± SD | Final online training accuracy | Final validation accuracy |
|---|---:|---:|---:|
| Last slot | 49.93% ± 0.60% | 67.50% | 49.74% |
| Concat | 50.07% ± 0.81% | 61.30% | 48.89% |

| Positive path depth (paired negatives unreachable) | Last-slot test | Concat test |
|---|---:|---:|
| 1 | 51.56% | 51.82% |
| 2 | 53.91% | 51.04% |
| 4 | 45.05% | 49.48% |
| 6 | 49.22% | 47.92% |

Neither model generalizes. Do not call the tiny difference a readout advantage.
Some runs partially fit/memorize training while held-out loss worsens; concat
seed 2 also underfits the stream. This creates a floor effect, so it does not
settle whether more workspace improves reasoning. Graph size, graph family,
density, path depths, vocabulary and dataset size all changed from the easy
task; it is not an isolated hop-count ablation. Input embedding tables grow with
the vocabulary even though backbone depth/width stay fixed.

An auxiliary attempt to generate 512 eight-hop evaluation examples hit the
existing rejection limit. No eight-hop extrapolation score exists. Do not reuse
invalid/incomplete samples or imply extrapolation was measured.

Report: `results/graph_harder_readouts_5000/analysis.md`.
Curves: `results/graph_harder_readouts_5000_plots/`.
Per-run checkpoints/config/history/test files are in
`results/graph_harder_readouts_5000/shifted_{last,concat}_seed{0,1,2}/`.

## Slot-information diagnostics

`src/analysis/slot_information.py` hooks the actual classifier inputs. It checks
feature cosine/RMS differences, dataset-centered feature similarity, per-slot
linear contributions and binary decision-margin correlations. Frozen-head
ablations drop/retain individual slots, replace them with the last vector, and
shuffle slot vectors across examples (ten deterministic permutations). Original
BF16 batching is preserved for scores; FP32 is used for contribution analysis.
Captured inputs replay exact original logits. Checkpoint hashes are unchanged.

On the easy task, the three slots have cosine >0.9994. All have nonzero decision
weights, but replacing earlier vectors with copies of the last changes zero
predictions in all best checkpoints. At final step 5,000, each individual slot
with its existing classifier slice scores 100% on 128 test examples. This is a
separate diagnostic evaluation, not a changed benchmark selection policy.

Harder-task final states also remain very similar (minimum cosine roughly
0.9993–0.99994 across seeds), but chance-level performance prevents claims about
useful information. A CPU FP32 **untrained** check found minimum cosine about
0.9998 on harder data and 0.9992 on easy data. Thus redundancy is already present
before learning; attributing it solely to easy data is incomplete. Copy insertion
is a structural source of similarity. High cosine does not prove identical or
non-useful information, and head ablations do not remove earlier computational
contributions propagated into other slots.

Evidence:

- `results/edge_tokens_readouts_matched_init_5000/slot_information/analysis.md`
- `results/edge_tokens_readouts_matched_init_5000/slot_information/slot_information.png`
- `results/graph_harder_readouts_5000/slot_information/*/summary.json`
- `results/graph_harder_readouts_5000/untrained_slot_baseline.json`

## Other existing tools and history

- `benchmark.py compare --readouts last concat --architectures shifted` creates
  separate run directories and `comparison.json` summaries. With no `--readouts`,
  historical run naming is preserved. `src/training/comparison.py` implements it.
- `src/training/metrics.py` counts parameters and estimates dense matmul FLOPs
  including the actual classifier width. FLOPs are analytical estimates, not
  measured executed hardware FLOPs. Plotter labels readouts separately.
- `benchmark.py diagnose` / `src/analysis/generalization.py` freezes a graph
  checkpoint and compares seen training inputs, genuinely new semantic queries
  on familiar graphs, and unseen graphs, with matching label/hop/degree strata.
  It replays the actual sampler up to checkpoint step and verifies fingerprints
  and sampler RNG. Exhausted unseen-query pools are reported unavailable.
- Older flat-token original Phase 1 models memorize fixed examples while
  remaining near chance on held-out examples. Both models train; do not say SCT
  has no gradients or cannot train. Original user checkpoints were causal step
  12,000 and shifted step 4,600, so they were not matched-budget comparisons.
  The three-way diagnosis found failure even for new queries on familiar graphs.
  See `results/my_phase1_diagnostics/`.
- Historical fresh-learned-slot SCT failed augmented edge-token learning near
  chance; earlier CPU precision differs from later GPU runs. Several failed
  encoding controls are documented in `LEARNING_DIAGNOSTICS.md`; do not repeat
  them without a new hypothesis. Original reports are historical snapshots,
  not summaries of the newer copy/concat architecture.

## Verification and execution

- Last full suite: 60 tests, 58 passed and two CUDA skips.
  Archived log: `results/graph_random_transformer_baselines_8000/verification_tests.log`.
  Includes both normal baselines plus SCT in the two-hop smoke test, combined
  reporting, preservation of matched inputs, parameter counts, invalid readout
  rejection and refusal to overwrite. All 48 new baseline runs and all 48 SCT
  controls have passed their checkpoint/config/fingerprint/RNG audits.
- GPU: RTX 4070 Ti SUPER, 16 GB. Sandbox hides CUDA, so GPU commands used approved
  execution outside it. CUDA BF16 training, short path audits, and frozen-head
  diagnostics actually ran. CPU-only tests are not GPU precision proofs.
- Run shell commands with `python3`. Writable repo and `/tmp`; preserve existing
  checkpoints and user edits. Do not rely on working Git operations in this
  environment; `.git` has not functioned as a normal writable repository.

## Completed one-hop command

Created a new config copied from `configs/graph_harder_readouts.yaml` with only
`data.hops: [1]` changed. Graph size/family, augmentation, optimization and both
readouts stayed fixed. Exact labels/degrees/split isolation were verified.
The following command completed all six runs in a fresh output root:

```bash
python3 benchmark.py compare \
  --config configs/graph_random_one_hop_readouts.yaml \
  --output results/graph_random_one_hop_readouts_5000 \
  --architectures shifted --readouts last concat --seeds 0 1 2 \
  --evaluate-test
```

Use a fresh output directory for any reproduction; preserve these artifacts.
The subsequent 8,000-step ladder is complete; see its results above.
