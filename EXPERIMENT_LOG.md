# Experiment log

Last updated: 2026-11-06. Completed studies below preserve their original metrics, checkpoint-selection rules and budgets.

## Harder one-hop comparison (2026-11-01)

Random directed 12-node/24-edge graphs; reachable, degree-matched wrong-distance negatives; balanced 4096/512/512 splits. Twelve layers, four heads, widths 16/32, three seeds, 10,000 steps each, batch 32, RoPE, AdamW LR 0.001, compiled CUDA BF16. Staircase shifts after layers 6–11; all six added vectors are jointly SIGReg-regularized at weight 0.03. Standard+SIGReg regularizes its last vector with the same gain.

18 completed runs. Mean ± sample SD across the three model/training seeds (one fixed dataset seed):

| Width | Model | Validation accuracy | Held-out test accuracy |
|---:|---|---:|---:|
| 16 | standard | 53.45% ± 0.96% | 50.00% ± 0.70% |
| 16 | standard_sigreg | 59.96% ± 5.09% | 60.42% ± 6.48% |
| 16 | staircase | 53.52% ± 1.37% | 49.48% ± 2.35% |
| 32 | standard | 76.95% ± 14.29% | 74.61% ± 11.45% |
| 32 | standard_sigreg | 98.96% ± 1.47% | 98.70% ± 1.44% |
| 32 | staircase | 57.55% ± 3.69% | 55.92% ± 4.51% |

**Outcome:** standard+SIGReg at width 32 learned reliably; staircase+SIGReg did not. This study does not support staircase superiority under this protocol. The staircase comparison includes its concat readout; it does not isolate shifting alone. Equal steps do not imply equal compute.

Artifacts: [report](results/graph_exact_distance_harder_one_hop_10000_20261101/REPORT.md), [raw results](results/graph_exact_distance_harder_one_hop_10000_20261101/results.json), [dataset protocol and audits](results/graph_exact_distance_harder_20261101/PROTOCOL.md).

## Staircase + SIGReg learning-rate search (2026-11-05)

**Outcome: unsuccessful at recovering reliable learning.** The search varied only LR over 0.0001/0.0003/0.001/0.003/0.01, with widths 16/32 and seeds 0/1/2. All 30 cells completed at 10,000 steps: 24 fresh runs, six original 0.001 runs reused as immutable references. Architecture, regularizer, optimizer, schedule, data, batch size and compilation were retained.

The following are **validation accuracies**, not test accuracies:

| LR | Width 16 mean ± SD | Width 32 mean ± SD |
|---:|---:|---:|
| 0.0001 | 52.99% ± 0.45% | 54.10% ± 1.74% |
| 0.0003 | 54.10% ± 0.34% | 54.23% ± 1.59% |
| 0.001 | 53.52% ± 1.37% | 57.55% ± 3.69% |
| 0.003 | 54.30% ± 0.90% | 53.58% ± 0.30% |
| 0.01 | 52.99% ± 0.74% | 54.04% ± 0.92% |

Validation-selected rates: width 16 → **0.003**, width 32 → **0.001**. No rate approached the criterion of ≥95% validation in every seed. Width 16 improved only 0.78 percentage points over its original rate; width 32 retained its original rate. This search does not explain or fix the staircase difficulty.

Selection: mean best validation accuracy over all three seeds, then lower validation CE at selected checkpoints, then lower LR. **No test scores were read or new test inference performed in tuning.** Tuning followed an observed comparison and is exploratory; there is no new test accuracy for tuned settings.

Verified completion, all step budgets and 12 unchanged baseline checkpoint hashes. Source/config archives, histories and checkpoints are preserved. No experiment remains running or queued.

Artifacts: [final conclusion](results/graph_exact_distance_staircase_lr_sweep_20261105/CONCLUSION.md), [complete LR table](results/graph_exact_distance_staircase_lr_sweep_20261105/REPORT.md), [raw results](results/graph_exact_distance_staircase_lr_sweep_20261105/results.json), [completion audit](results/graph_exact_distance_staircase_lr_sweep_20261105/COMPLETED.json), [configuration](configs/graph_exact_distance_staircase_lr_sweep.yaml).

Earlier paired-cycle and width/head-count experiments are documented in [RESEARCH_HANDOFF.md](RESEARCH_HANDOFF.md). The original paired-cycle data permits a component-membership shortcut and should not be combined with these results as the same task.


## Within-example slot Gaussian regularization (2026-11-06)

Compared `PerExampleSIGReg` against `JointSIGReg` at widths 16/32 and training seeds 0/1/2. Same harder one-hop dataset, six added slots, 12 layers, 10,000 steps, LR 0.001, weight 0.03, 1024 projections and 17 knots. Only the regularizer type differs within each matched pair. Five fresh runs and the immutable pilot were compared with six immutable joint references.

| Width | Joint best validation mean ± SD | Per-example best validation mean ± SD | Paired mean gain |
|---:|---:|---:|---:|
| 16 | 53.52% ± 1.37% | 55.34% ± 1.63% | +1.82 percentage points |
| 32 | 57.55% ± 3.69% | 89.32% ± 4.20% | +31.77 percentage points |

The width-32 improvement repeated in all three seeds (85.74%, 88.28%, 93.95%). Width 16 remained weak. Neither width reached ≥95% in every seed. This supports the within-example penalty at width 32 under these settings; it does not establish general superiority. Numerical loss normalization differs across regularizers. Validation only on one fixed data split; no new test inference was performed.

All budgets, matching dataset fingerprints, finite recorded losses, 14 immutable checkpoint hashes and source snapshots verified. All runs complete; no worker remains active.

Artifacts: [conclusion](results/graph_exact_distance_per_example_sigreg_wider_20261106/CONCLUSION.md), [report](results/graph_exact_distance_per_example_sigreg_wider_20261106/REPORT.md), [raw results](results/graph_exact_distance_per_example_sigreg_wider_20261106/results.json), [completion audit](results/graph_exact_distance_per_example_sigreg_wider_20261106/COMPLETED.json), [configuration](configs/graph_exact_distance_per_example_sigreg_width_sweep.yaml).

## 2026-11-06: two-hop width comparison launched

User authorized retry; detached CUDA worker PID39820 launched successfully.
36 runs: widths32/64/128/256, seeds0/1/2, standard / standard+batch SIGReg /
staircase+per-example SIGReg. 10,000 steps each, validation only.
Output: `results/graph_exact_distance_two_hop_width_comparison_20261106`.
Frozen protocol/config/source snapshot and full dataset audit preserved there.
Do not duplicate the worker. Earlier permission-layer rejections are superseded.

## 2026-11-06: tiny fixed-data two-hop diagnostic completed

All three width128/seed0 variants fit all32 fixed training examples at100%
accuracy after400 steps. No augmentation. Validation stays near chance.
No test inference. This confirms tiny-data memorization, not reasoning.
Artifacts: `results/graph_exact_distance_two_hop_tiny_overfit_20261106`;
REPORT.md and COMPLETED.json include final scores and artifact verification.

## 2026-11-06: fixed training-set size sweep launched

User approved scaling fixed examples before augmentation. PID79178; nine runs
with128/512/2048 examples, width128, seed0, three variants, max10,000 steps
with sustained100% online train early stop and exact final training evaluation.
Same64-example unseen validation throughout; no test inference. Nested-prefix
and validation-identity preflight passed, as did two-size CPU smoke.
Output: `results/graph_exact_distance_two_hop_fixed_size_sweep_20261106`.

## 2026-11-06: fixed training-set size sweep completed

All9 models achieve100% exact training accuracy on128/512/2048 fixed examples.
Width128/seed0, no augmentation; same64 validation examples. Final validation
45.31–59.38%, no consistent size-related improvement. No test inference.
All9 final checkpoints, fingerprints and identical source snapshots verified.
Output: `results/graph_exact_distance_two_hop_fixed_size_sweep_20261106`;
REPORT.md, CONCLUSION.md and COMPLETED.json preserve results and verification.
No worker remains; no new experiment queued.

## 2026-11-06: augmentation check and tenfold fallback launched

User authorized augmented2048 examples, then20480 if no variant reaches95%
best validation. PID108274; all three variants,width128,seed0,10000steps each.
Both stages prepared/audited; nested prefixes and shared64 validation verified.
First stage differs from fixed2048 effective configs only in augmentation.
Conditional two-stage CPU smoke passed. No test inference.
Output: `results/graph_exact_distance_two_hop_augmentation_followup_20261106`.
Do not duplicate or request new authorization for conditional tenfold stage.

## 2026-11-06: augmentation and tenfold fallback completed

All6 runs finished10000steps, both data sizes failed validation95% gate.
2048 final validation45.31–48.44%,20480 final validation48.44–51.56%.
Tenfold augmented data did not help under fixed update budget; larger-stage
online training also near50%. No test inference. Full6 checkpoint budgets
and source snapshots verified in COMPLETED.json. Nothing running or queued.
Output: `results/graph_exact_distance_two_hop_augmentation_followup_20261106`.

## 2026-11-06: augmentation results and unresolved mechanism

User requested recording the result and discussing query resampling versus
edge-order shuffling. All six augmented runs finished 10,000 steps. Width 128,
seed 0; same 64 validation examples. No test inference.

| Base examples | Model | Final online augmented training | Final validation |
| ---: | --- | ---: | ---: |
| 2,048 | Normal | 57.53% | 48.44% |
| 2,048 | Normal + batch SIGReg | 65.47% | 46.88% |
| 2,048 | Staircase + per-example SIGReg | 55.72% | 45.31% |
| 20,480 | Normal | 49.50% | 51.56% |
| 20,480 | Normal + batch SIGReg | 50.31% | 48.44% |
| 20,480 | Staircase + per-example SIGReg | 48.91% | 50.00% |

The 2,048-example stage failed the predeclared 95% validation gate, correctly
triggering the authorized tenfold-data stage. More data did not help under the
fixed update budget. Final full fixed training-set replay is also preserved in
results/graph_exact_distance_two_hop_augmentation_followup_20261106/REPORT.md.

Implementation inspection confirms GraphDataset.sample_training currently
couples two changes: it resamples valid source/target queries on an existing
training graph, then shuffles its edge tokens. Graph connectivity is unchanged;
vertex relabeling is not applied. Query resampling changes the supervised
question; edge shuffling changes serialization while preserving that question
and its answer. We have no separate measured effects for either component.

Hypotheses, not findings: fixed-input memorization may rely on edge positions;
query changes may prevent graph/query lookup or expose difficulty composing
relations. A four-arm intervention at 2,048 examples would isolate these:
neither, order only, query only, both. Use independently controlled random
streams, identical base graphs/labels/sampler streams, and full matched budgets
(or compare matched steps); archived fixed controls stopped early after perfect
fit, so their endpoints do not have equal training compute. Report training
fit, fixed-input replay, and unseen validation separately. Existing code needs
independent augmentation controls before these arms can run. No new experiment
was launched or queued by this discussion.

## 2026-11-06: independent augmentation factorial launched

User authorized four matched conditions, with optional extra examples if useful.
PID 119686; output `results/graph_exact_distance_two_hop_augmentation_factorial_20261106`.
12 fresh runs: neither, shuffle only, query only, both; three model variants;
2,048 examples, width 128, seed 0, full 10,000 steps each, no early stopping.
Same 64 validation examples; no test inference. Fixed controls rerun to match
budgets. New independent GraphConfig controls preserve omitted-field legacy
streams; combined explicit edge RNG is separate from query RNG.

Verification: 113 tests ran, 111 passed and two CUDA skips. Four-arm/three-model
CPU smoke passed; 96 archived-implementation samples matched legacy output
exactly. All four data audits passed; cross-arm stream audit verified 256 inputs,
with unchanged query under shuffle-only and unchanged serialization under
query-only. Config/source snapshots and full plans frozen before launch.

Prior tenfold joint-data failure makes another broad data sweep premature;
no extra-data run is queued. User authorization allows optional data scaling
later if separated effects justify it. Do not duplicate active worker.

## 2026-11-06: independent augmentation factorial completed

All12 full10000-step runs completed.2048 base examples,width128,seed0,
same64 validation inputs, no test inference. End-of-training online accuracy:

| Intervention | Normal | Normal + batch SIGReg | Staircase + per-example SIGReg |
| --- | ---: | ---: | ---: |
| Neither | 100.00% | 100.00% | 100.00% |
| Shuffle only | 99.88% | 100.00% | 100.00% |
| Query only | 63.88% | 99.28% | 94.94% |
| Both | 53.66% | 60.44% | 69.66% |

Shuffling alone does not prevent fitting the fixed graph/query training set.
Query resampling alone reduces fitting most strongly for the plain normal
transformer; both regularized models fit substantially better. Combining both
changes sharply reduces fitting for all three. This supports an interaction
under this seed/budget, not a universal inability to handle either variation.
Online scores describe the final100-step sampled stream, not exhaustive
accuracy on every possible augmented query/order. Full fixed training replay
scores are in REPORT.md and generally corroborate the fitting pattern.

No arm learns reliable unseen-graph generalization. Final validation35.94–50.00%
across all12 runs, with64 examples and one seed. Best-of100 validation scores
53.12–60.94% do not establish reliable learning or architecture rankings.
Query-only improves fitting for regularized models without solving validation.
Independent component RNG streams and equal training budgets isolate the
interventions; explicit both uses a different shuffle stream from prior legacy
joint-augmentation experiments, so do not conflate those runs.

All12 budgets/checkpoint configs/selection and source/snapshot hashes verified
in COMPLETED.json. Nothing running or queued. Prior tenfold joint-data increase
failed; no automatic further data increase was chosen for this study. User
permits more examples if useful, but current results do not demonstrate that
another fixed-budget increase would solve generalization.

Artifacts: `results/graph_exact_distance_two_hop_augmentation_factorial_20261106`.

## 2026-11-06: larger width and training-data sweep launched

User requested larger embedding dimension combined with larger datasets, with
validation as the focus. PID 140966; 12 runs: widths 512/1,024 x base training
sizes 20,480/81,920 x three models, seed 0, full 10,000 steps per cell.
Both augmentations enabled, same 12-layer/four-head/latest penalty and optimizer
settings. Validation expanded to 2,048 examples, shared across all new cells.
Primary metric is final validation; best validation is secondary. No test inference.

Full data audits, nested-prefix/shared-validation checks, and two-width/two-size
CPU smoke passed. Width-1,024 actual CUDA BF16/compiled three-step smoke passed
for all three models, about 100.8M parameters, peak allocated VRAM 2.0–2.8 GB.
Smoke is saved separately and excluded from the scientific grid. Fixed update
budget gives larger datasets fewer repeat exposures; one seed, exploratory.

Output: `results/graph_exact_distance_two_hop_large_width_data_sweep_20261106`.
Protocol, frozen configs/plans, audits, source snapshots and live status retained.
No additional sweep queued. Do not duplicate worker.

## 2026-11-06: width/data sweep stopped by user

User requested stopping the current sweep. Sent SIGINT toPID140966;
interruption confirmed and checkpoints preserved. One cell completed; second
cell partial. Root status interrupted, not scientific failure. Do not resume
automatically.327680-example/fourfold-step extension was being CPU-prepared;
no GPU extension was launched or queued.

## 2026-11-06: 327,680-example replacement sweep launched

After stopping the prior sweep, user explicitly requested starting the prepared
larger-data replacement. Detached CUDA PID 144335. Six fresh runs: 327,680
examples, widths 512/1,024, three models, seed 0, 40,000 steps per run. Both
augmentations enabled, same 2,048 validation examples, final validation primary,
best validation secondary, no test inference. Data and compute are fourfold
versus the previous planned 81,920/10,000 cells, preserving repeat exposure.
Full audit, config/plan and source hashes verified before launch. Older worker
140966 remains stopped and must not resume. No additional worker queued.
Output: `results/graph_exact_distance_two_hop_more_data_327680_20261106`.

## 2026-11-07: 327,680-example replacement completed, no validation gain

All six runs completed 40,000 steps on 327,680 base examples. Final validation
on 2,048 unseen examples: width512 plain50.00%, batch-SIGReg50.00%, staircase
49.56%; width1024 plain50.00%, batch-SIGReg50.00%, staircase49.90%.
Best validation across20 evaluations ranges50.20–51.71%. No reliable two-hop
validation learning. No test inference; one seed and fixed learning rate.

This larger-width/data/compute setup did not solve the task. The result does
not establish representational impossibility or isolate the cause of failure.
Further blind scaling is not supported by this experiment; investigate learning
setup and representation before committing to additional broad scaling runs.
Nothing running or queued. Earlier smaller width/data sweep remains user-stopped.

Artifacts: `results/graph_exact_distance_two_hop_more_data_327680_20261106`.

## 2026-11-07: independent raw-token data audit passed

User questioned data correctness. Independent decoder + set-intersection oracle
and frontier search checked 327,680 fixed train + 2,048 validation + 20,000
actual-stream augmented inputs: 349,728 checks, 100% label agreement. No
conflicting semantic labels, query/distance metadata errors, or invalid/direct
negatives. Paired label/degree matching and train/validation graph disjointness
passed. Regenerated split fingerprints and generator/factory/trainer source
hashes match archived experiment artifacts. No generator label/distance/decoder
helpers used by the oracle. No test inference or neural training. Three focused
tests passed. Artifacts: `results/graph_exact_distance_independent_data_audit_20261107`.

This reduces concern about bad labels or missing query/graph information. It
does not prove the neural representation/training setup is learnable or rule
out every sampling-distribution issue. No data fix or further training launched.

## 2026-11-07: RoPE implementation/indexing checks passed

Independent float64 complex-number rotation agrees with production rotary code
for sequence length26 and per-head widths8/32/128/256, covering width32 through
1024 at four heads. FP32 relative L2 errors below1e-6; CPU BF16 relative L2
errors about0.23–0.25%, consistent with reduced-precision rotation. Position0
is identity; relative-phase dot-product identity holds; uniform left shifts of
surviving tokens preserve their relative-position scores within numerical error.

Causal mask equals the expected lower triangle. Final query sees all24 input
edges plus separator. Perturbing future slots leaves earlier block outputs
exactly unchanged in CPU FP32. Six configured staircase shifts move slots
correctly; RoPE is rebuilt/applied to freshly computed Q/K at current slot
indices each block. No stored rotated K/V cache exists. Reference computation
does not call production table construction and uses float64 powers/complex math.

No implementation/indexing error found in these checks. This is a CPU audit,
not a fresh CUDA/Inductor proof. Existing compilation/cache tests supplement it.
It does not prove the positional inductive bias helps learning: shuffled graph
edge positions have no graph-semantic meaning, while RoPE encodes their relative
serialization positions. A matched position:none ablation could measure that
effect. Causal ordering remains even without RoPE; that ablation would not
remove all order dependence. No ablation training was launched.

Artifacts: `results/rope_audit_20261107`.

## 2026-11-07: linear versus MLP concat readout comparison launched

User requested testing a nonlinear head. Added optional classifier_head: mlp
with Linear -> GELU -> Linear, hidden width configurable (default d_model).
Linear remains default and legacy checkpoint layouts are preserved. Dense
FLOP accounting includes both MLP matrices. Nineteen focused tests passed;
separate CUDA BF16/compiled three-step smoke completed for both heads.

Detached GPU worker PID 51714; six fresh runs, linear/MLP x seeds 0/1/2.
Staircase width128,12 blocks,four heads,six added slots;20,480 base train and
2,048 validation examples,both augmentations,10,000 steps per run,per-example
SIGReg0.03. Both heads random initialized; backbone initialization verified
identical per pair. MLP768->128->GELU->2 adds97,152 parameters. Final validation
primary,best validation secondary,no test inference. Full protocol and audits
retained. No other sweep launched or resumed.

Artifacts: `results/graph_two_hop_classifier_heads_20261107`.

## 2026-11-07: linear versus MLP comparison completed, no gain

All six fresh runs completed10,000steps. Final validation mean across seeds0/1/2:
linear50.05%(SD0.08percentage points),MLP50.00%(SD0). Linear finals50.00%,
50.15%,50.00%;MLP50.00%each. Best intermediate validation:linear50.54–51.66%,
MLP50.00%. Final training accuracy also near chance for both heads. The tested
768->128->GELU->2 head did not solve the two-hop learning failure with this
width128/six-slot/per-example-SIGReg recipe. This does not prove linear-head
sufficiency or rule out other nonlinear/optimization choices. All six checkpoint
budgets,metrics,and unchanged source manifest verified on completion. Default
remains linear;no additional runs launched,no test inference.

Artifacts: `results/graph_two_hop_classifier_heads_20261107`.

## 2026-11-07: readout comparison prediction-count audit

Replayed all six final and six best checkpoints on the same 2,048 validation
examples,original CUDA BF16/compiled settings. Five of six final models give a
constant class prediction on validation:linear seeds0/2 and MLPseeds0/1 always
yes;MLPseed2 always no. Linear seed1 predicts no1,081times and yes967times,
accuracy50.15%. All three best MLP checkpoints are also constant;best linear
checkpoints vary their answers but remain near chance. Constant refers to the
argmax answer on this validation set,not proven identical logits or behavior on
all possible inputs. No training or test inference.

Artifacts: `results/graph_two_hop_classifier_heads_20261107/prediction_audit`.

## 2026-11-07: regular-transformer prediction-count audit

Replayed eight latest large-data two-hop regular-transformer checkpoints on the
unchanged2,048validation examples with original CUDA BF16/compiled settings.
All four final checkpoints(width512/1024 x plain/joint-SIGReg,seed0,40,000steps,
327,680base training examples)predict yes for every validation example.
Best checkpoints do vary answers but score only50.20–51.71%. Earlier fixed-size
regular-transformer runs(train128/512/2048,no augmentation)have both prediction
classes on validation and100%training accuracy:those demonstrate overfitting,
not constant-answer behavior. Thus this behavior is shared by the latest large
regular transformers but is not universal across earlier experiments.
No new training or test inference. Artifacts:
`results/regular_transformer_prediction_audit_20261107`.

## 2026-11-07: associative-recall comparison launched on CPU

User agreed to try associative recall after pausing graph tests. Six planned
runs:regular causal last-slot versus copied-slot staircase concat,seeds0/1/2.
Width64,four heads,FFN256,four blocks,RoPE,no dropout,no SIGReg,linear heads,
last_slot matched initialization. Data16,384train/2,048validation,16pairs from
32keys,16balanced answers,random pair/query position.5,000steps,batch64,
LR0.0003;final validation primary. Raw-token label/balance/split audit and
initial backbone/head equality audit passed.23focused tests and CPU smoke
passed. Validation histories now retain answer histograms and collapse metrics.

GPU launch was declined. CPU FP32/eager experiment is active in managed
execution session30242;initial sandbox-detached attempt ended before training.
No GPU run,no duplicate worker,no graph run resumed,no test inference.
Artifacts:`results/recall_comparison_20261107`.

## 2026-11-07: recall comparison extended to three variants

User approved regular causal transformer,unregularized staircase,and staircase
with per-example SIGReg. Original six runs remain unchanged and active in
session30242. Three regularized runs(seeds0/1/2,5,000steps)are prepared and
waiting in managed session60658,then run sequentially after the reference
completes. Weight0.03,1,024projections,17knots;all model,data,optimization and
sampling settings copied from original staircase. Data audits match and original
source manifest remains unchanged. Two extension tests and actual regularized
CPU three-step smoke passed. Combined report references original checkpoints.
No GPU job,no test inference,no duplicate reference worker.

Artifacts:`results/recall_three_variant_20261107`.

Recall extension queue correction: initial session60658 failed before training
because JSON audit histogram keys were strings while fresh audit keys were
integers. Normalized the audit comparison and added full non-smoke preparation
integration coverage;all three extension tests passed. Failed preparation
artifacts preserved with suffix_preparation_attempt. Active extension session
70524 is confirmed waiting_for_reference with three additional/nine total runs.
Original six-run worker/session30242 remains running and its source manifest
is unchanged. No regularized scientific run has started yet.

## 2026-11-07: recall comparison moved to GPU

User requested correcting CPU execution. GPU approval granted. Actual CUDA
BF16/compiled three-step smoke passed for all three variants. Stopped only
CPU recall workers85071and89229 withSIGINT;both report interrupted,checkpoints
preserved. CPU regular seed0 completed,staircase seed0 partial;these are pilot
results excluded from fresh GPU comparison. Exact cross-precision resume is
unsupported,so all nine scientific runs start fresh onGPU. Settings unchanged.

GPU reference PID95380 runs six unregularized runs;extension PID95821 waits
then runs three staircase+per-example-SIGReg runs. Current reference metadata
confirms devicecuda/precisionbfloat16. No CPU reference or extension remains
active. No test inference. Migration audit:
`results/recall_gpu_migration_20261107/status.json`.
Reference:`results/recall_comparison_gpu_20261107`.
Combined:`results/recall_three_variant_gpu_20261107`.

## 2026-11-07: three-variant GPU recall comparison completed

All nine runs completed5,000updates. Final validation means over three seeds:
regular17.56%(SD1.10points),staircase17.90%(SD0.35),staircase+SIGReg16.55%
(SD0.18);chance6.25%. Small mean staircase advantage0.34points is inconclusive.
SIGReg0.03 reduces final validation versus unregularized staircase in all seeds
while increasing online training accuracy. Every final model predicts all16
classes;largest answer share7.13–8.15%,so no constant-answer collapse.
Accuracy is still low;non-query shortcut baselines have not been measured.
All nine full budgets/configs/metrics verified. No test inference or new job.
Artifacts:`results/recall_three_variant_gpu_20261107`.

## 2026-11-07: Tiny Shakespeare language modeling pilot

User requested a more conventional test, suggesting Tiny Shakespeare. Added a
separate next-character runner preserving existing sequence readouts: one target
after each 128-character context, rather than dense GPT all-position training.
Regular causal, copied staircase concat, and staircase concat + per-example
SIGReg (weight 0.03, 1,024 projections). Width 64, four layers/heads, FFN 256,
RoPE, dropout 0.1, matched last-slot initialization, AdamW LR 0.001 with warmup
and cosine decay, batch 128, 5,000 updates each, seed 0. This is an exploratory
single-seed pilot, not an established architecture advantage.

Karpathy char-rnn Tiny Shakespeare: 65 actual characters, reserved PAD input
ID 0 excluded from output classes. Raw contiguous 90/5/5 splits before making
windows; 1,003,854 training characters. Same training starts and 4,096 fixed
validation windows across variants. No test inference. Validation baseline BPC:
uniform 6.0224, training-unigram 4.8263. Saves hashes, source snapshot, split
offsets, validation starts, per-run parameters/timing, histories, resumable
checkpoints, and samples at temperature 0.8 from best validation checkpoints.

Five new tests passed, including exact interrupted/resumed CPU training with
dropout and per-example SIGReg; combined model/SIGReg/LM checks: 44 tests,
two skipped.
Actual three-step CPU and compiled CUDA BF16 smoke tests passed for all variants.
Full GPU pilot launched detached, PID 113422. Active training log:
`results/tiny_shakespeare_pilot_20261107/train.log`; separate launch log:
`results/tiny_shakespeare_pilot_20261107.launch.log`. No completed pilot results
claimed at launch. Config: `configs/tiny_shakespeare.yaml`.

Tiny Shakespeare pilot training completed all 15,000 planned updates. Final
validation BPC: regular 2.83556, staircase 2.81718, staircase + SIGReg 2.74823.
All best validation checkpoints were at step 5,000. Every model beat the
training-unigram baseline (4.82627 BPC); SIGReg led in this one-seed pilot.
This is not evidence of a robust architecture advantage. Regular backbone/head
has 208,513 parameters; concat models have 216,833. Training seconds, including
compilation but excluding validation/sampling: 58.23, 57.02, 74.81 respectively.
`integrity_audit.json` verifies step counts, identical final sampler states
across all variants, and unchanged recorded source/snapshot hashes. No test
inference. `validation_bpc.png` / `.svg` and exact `plot_data.json` were produced
with `src.analysis.tiny_shakespeare`. All three runs, final sample generation,
and the combined report completed successfully. Samples show dialogue-like
formatting and partial word patterns, but remain largely incoherent.

## 2026-11-07: dense two-head staircase language modeling

User proposed separate earlier-token and final staircase prediction heads,
then explicitly authorized a Tiny Shakespeare GPU comparison with the normal
transformer. Implemented `DenseLanguageModel` and `training.objective: dense`.
Normal uses its shared head at all 128 positions. Staircase reads surviving
original states with a separate LayerNorm/linear head, plus its existing concat
head for the final target: 124 earlier + one final prediction with three shifts.
State j after S discarded slots predicts original token j+S+1; the final target
is not duplicated. Mean prediction CE over available targets + weighted
per-example SIGReg on raw added slots. Both heads train the backbone.
No extra transformer blocks. Existing final-only mode remains the default.

Seven new tests cover target counts/alignment, no future-token dependency under
perturbations or embedding gradients (including delayed/multi-slot/learned
shifts), head/backbone gradients, initialization/RNG matching, final-context
validation, invalid contexts, and exact interrupted/resumed CPU training with
dropout and SIGReg. Focused regression suite: 61 tests, two skipped. All three
variants passed actual CPU and compiled CUDA BF16 three-step smoke tests.

Fresh full GPU pilot: `configs/tiny_shakespeare_dense.yaml`, seed 0, 5,000 updates
per variant. Other model/data/optimizer settings match the previous pilot.
Primary validation and checkpoint selection use the same final-context target;
dense validation losses are separate diagnostics over different position sets.
Report records parameters, targets/window and training time. Plots include both
updates and synchronized training seconds (compilation included, evaluation and
sampling excluded). Matched-step pilot, not an equal-compute experiment.
Active training log: `results/tiny_shakespeare_dense_pilot_20261107/train.log`.
Separate launch log: `results/tiny_shakespeare_dense_pilot_20261107.launch.log`.

All three dense runs completed 5,000 updates on RTX 4070 Ti SUPER / BF16.
Final-context validation BPC: normal 2.117224, two-head staircase 2.539567,
two-head staircase + SIGReg 2.648837. Training seconds including compilation,
excluding evaluation/sampling: 61.725, 66.326, 84.398 respectively. Normal has
208,513 parameters; staircase variants have 221,186. Total supervised targets:
81.92 million for normal, 80 million for each staircase variant. The normal
transformer leads on the common final-context metric and training time in this
single-seed matched-step pilot. SIGReg 0.03 worsens the final-context staircase
score here, reversing the ordering from the final-only pilot. No tuning or test
inference performed. Earlier/dense losses are diagnostic over different
position distributions; they must not replace the common final-context score.

Audit confirms final steps, identical final sampler states, matching source
snapshot/live recorded files, and exactly the same dataset hashes and validation
window indices as the final-only pilot. Curves against updates and training time
are saved as `validation_bpc.png`/`.svg`, with exact data in `plot_data.json`.
The implementation, regression checks, all three GPU runs, final 400-character
samples, and combined report completed successfully. No training worker remains
active for this comparison.

## 2026-11-07: repeated function application benchmark

User requested a lookup-table task computing f^k(start), with example
0->3->4->1 for three applications. Implemented `function_application` in the
shared classification pipeline, an exact solver, decoder, and matched normal
causal versus staircase concat pilot runner. The user's exact example passes
solver and token round-trip tests. No intermediate-target supervision.

Default tables: random single cycles on 12 symbols, avoiding fixed points/short
cycles; explicit application-count token, counts 1/2/3; 9,216 training and 1,152
validation examples, exactly balanced across (count, answer). Full lookup tables
are hash-partitioned independently of start/count/order; one query per distinct
table. Training augmentation only reshuffles rows. Arbitrary total functions,
unrestricted permutations, zero applications, and repeated orderings are also
supported explicitly. Separate input ranges for symbols and application counts.

Six new tests passed; benchmark/training regression suite: 27 tests passed.
Checks cover exact raw labels, all three splits, balanced strata, deterministic
ordering/augmentation, other families, invalid inputs, initialization matching,
end-to-end training and resumed comparisons. Actual compiled CUDA BF16 six-step
smoke passed for normal and staircase. Corrected the generic trainer's printed
augmentation name to table_row_order for this task.

Launched fresh GPU pilot, PID 145392, seed 0, width 64, four blocks/heads,
FFN 256, RoPE, no dropout/SIGReg, matched last-slot initialization, 3,000 updates
per model, batch 128, AdamW LR 0.001, warmup/cosine. Same data and sampler;
normal last-slot versus staircase concat. Final validation and count strata are
primary; best validation secondary. No test inference. Config:
`configs/function_application.yaml`. Artifacts:
`results/function_application_pilot_20261107`; active training log:
`results/function_application_pilot_20261107.log`. Audits include raw decoded
example tables and computation chains. Single-seed exploratory comparison.

Repeated-function pilot completed both full 3,000-update budgets. Final held-out
validation: normal 28.39% overall; staircase 11.37%. Accuracy by applications:
normal k=1 65.10%, k=2 11.72%, k=3 8.33%; staircase k=1 13.80%, k=2 11.46%,
k=3 8.85%. Each stratum contains 384 examples; uniform chance is 8.33%.
The normal one-application control learns, but neither model demonstrates
reliable three-application reasoning at this short budget. No architecture
advantage is established by a single seed. No tuning or test inference.

Parameters: normal 202,508, staircase 204,044. Training seconds including
compilation, excluding evaluation/checkpoint I/O: 48.90 and 45.81; cached
compilation affects this ordering, so it is not a steady-state speed benchmark.
Final integrity audit verifies step counts, data fingerprints, identical final
sampler states and unchanged source/snapshot hashes. Both last/best validation
evaluations and the combined report completed; status is complete. Artifacts
include `comparison.png`/`.svg` and a reproducible `plot_results.py` script.

## 2026-11-07: regularized function application with tenfold budget

User clarified that staircase requires the regularizer and authorized ten times
the training budget. Added a fresh matched 30,000-update comparison: normal,
unregularized staircase control, and staircase + per-example SIGReg weight 0.03,
1,024 projections, 17 knots. Fresh runs preserve a matched 30,000-step cosine
schedule; the 3,000-step pilot remains unchanged. Other model/data/optimizer
settings are unchanged; evaluation/checkpoints every 1,000 updates. One seed.

Seven function-task tests pass, including regularizer assignment, matched
initialization across all three variants, and actual regularized CPU training.
All three also passed six-step compiled CUDA BF16 smoke tests, with a nonzero
regularizer loss confirmed. Dataset audits match the previous pilot exactly;
all three backbone and last-head-slice initialization hashes match each other.

Fresh GPU worker PID 161073 runs the three variants sequentially. Config:
`configs/function_application_regularized_30000.yaml`. Active training log:
`results/function_application_regularized_30000_20261107.log`; artifacts:
`results/function_application_regularized_30000_20261107`.
Final validation and per-application strata are primary; no test inference.

The 30,000-update three-variant function-application comparison completed all
90,000 planned updates. Final validation overall: normal 40.10%, staircase
38.19%, staircase + per-example SIGReg 43.14%. All three score 100% on one
application. Two applications: 11.98%, 7.55%, 19.53%, respectively. Three
applications: 8.33%, 7.03%, 9.90%, respectively, versus uniform chance 8.33%.
Best validation overall: 40.97%, 41.23%, 44.36%. SIGReg helps the staircase in
this seed, especially at two applications, but three applications remain near
chance. Regularized training accuracy approaches 100% while held-out accuracy
is 43.14% and validation CE grows to 7.70: substantial overfitting persists.
No multi-seed advantage established and no test inference or new run launched.
Final integrity audit verifies full budgets, identical sampled-index RNG states
and dataset fingerprints, unchanged recorded source/snapshot hashes, and the
actual per-example SIGReg configuration. Status is complete; report and audit
are in `results/function_application_regularized_30000_20261107`.

## 2026-11-07: overnight reduced-width function-application sweep

User approved the proposed width sweep, stated ample training budget, and
requested unattended execution while asleep. Launched 18 fresh GPU runs:
width/FFN 16/64, 32/128, 64/256; seeds 0/1/2; normal causal last-slot versus
staircase concat + per-example SIGReg. 30,000 updates each, 540,000 total.
Depth four, heads four, batch 128, LR 0.001, warmup/cosine, no dropout, same
12-symbol single-cycle tables and counts 1/2/3, row-order augmentation, SIGReg
weight 0.03 / 1,024 projections / 17 knots. Only embedding/FFN dimensions vary
across width groups. Every architecture pair shares initialization and sampling
within its width/seed. Width-64 reference runs are fresh, not reused pilots.

Nine focused tests passed, including plan dimensions/counts, all nine paired
initialization audits, an eight-run CPU sweep, per-width mean/sample-SD
aggregation, and resumed comparisons. Actual six-step compiled CUDA BF16 smoke
passed normal and regularized staircase at all three requested widths; automatic
reports/PNG/SVG plots and final sampler/source audits completed for the smoke.
Full sweep preparation verifies 18 planned trials, exact dataset-audit equality
with the earlier 30,000-step pilot, and all nine matched initialization pairs.

Detached GPU worker PID 176238 is running sequentially. Config:
`configs/function_application_width_sweep.yaml`. Active training log:
`results/function_application_width_sweep_20261107.log`. Artifacts/status:
`results/function_application_width_sweep_20261107`.
Worker automatically updates REPORT.md, comparison.json and width_sweep.png/svg
after every completed trial; saves checkpoints every 1,000 updates; and writes a
final integrity audit for complete budgets, paired sampler states and source
hashes. Primary metric is final held-out validation with per-count strata;
no test inference. Source hashes are checked between runs and at completion:
keep source files unchanged while this worker is active. If interrupted, resume
with the same config/output and --resume --detach. No other GPU study launched.

## 2026-11-08: overnight width sweep completed

All 18 runs completed 30,000 updates (540,000 total). Final validation mean ±
sample SD across three seeds: width16 normal 11.52% ±1.62 points, staircase+
SIGReg 11.49% ±1.37; width32 normal 39.96% ±0.84, staircase+SIGReg 19.97% ±5.97;
width64 normal 51.36% ±17.35, staircase+SIGReg 45.86% ±4.56. Smaller widths did
not improve this recipe; width16 struggles even with a single application.
Width32 normal solves one application, while regularized staircase remains weak.

At width64, two-application means are 42.19% normal and 27.52% regularized
staircase. Normal seed1 solves two applications (100%), while seeds0/2 score
10.16%/16.41%: the mean advantage is strongly seed-sensitive. Regularized
staircase beats normal overall in two of three width64 pairs, but loses the
remaining pair by much more. Three-application means remain weak: 11.89% normal,
10.07% regularized staircase at width64, versus uniform chance8.33%.
This does not establish a consistent staircase advantage or robust three-step
reasoning. No new training or test inference was launched for the update.

Final automatic integrity audit passes: 18 full budgets, matching paired sampler
states, dataset fingerprints and unchanged recorded sources. Status complete;
REPORT.md, comparison.json and width_sweep.png/svg available in
`results/function_application_width_sweep_20261107`. Active/completed training
log: `results/function_application_width_sweep_20261107.log`.

## 2026-11-08: append-only staircase implementation

User explicitly requested another agent to implement a staircase that keeps
all original token slots through the final layer while adding states at the end.
Delegated implementation to append_only_staircase and independently reviewed it.
New `model.retain_input_slots: true` preserves original and previously added
slots, positions and validity masks; every state continues updating each block.
Copied/learned insertion and delayed shifts remain supported. There is no
eviction and no append after the final block. With 30 inputs/four blocks, lengths
are 30/31/32/33, while concat/SIGReg still read exactly the three added vectors.

Default false preserves historical sliding configs/checkpoints. Resume inherits
an explicit checkpoint policy and rejects switching it. Added per-block length
metadata, summed actual-layer FLOPs, per-block compilation cache priming, and
dense LM alignment (all original targets survive). New prepared config:
`configs/function_application_append_width_sweep.yaml`. Original experiment
configs/results remain unchanged. No full scientific training sweep launched.

Agent validation: 65 focused tests, two skipped, all others passed. Nine new
append tests cover preserved prefix states, original-stream equivalence to
normal causal at every layer, padding, copied gradients, learned insertion,
no eviction with deep/multi-slot growth, readout history, dense causality,
compute accounting, compilation and checkpoint policy. Parent independently
verified compiled CPU training with dropout + SIGReg and exact checkpoint
resume (including omitted-policy inheritance). An actual historical staircase
checkpoint produces bit-identical CPU logits with current and archived source.
Logs: `results/append_only_integration_20261108.log` and
`results/append_only_integration_20261108/regression.log`.

First multi-width CUDA smoke exposed a Dynamo recompile-limit failure after
width16; failed artifacts preserved at
`results/function_application_append_gpu_smoke_20261108`. Agent fixed this with
model-boundary compiler resets and finite shape-derived per-model budgets,
using public per-call recompile_limit where available and scoped/restored
legacy/accumulated limits. Fullgraph/static compilation remains enabled; no
eager or CPU fallback. Three added cache regressions cover deep delayed growth,
train/eval/partial batches, sequential widths, very low globals, restoration,
legacy fallback and bounded overrides. Compiler metadata records cache policy.

Fresh v2 compiled CUDA BF16 smoke completed all six normal/append-staircase+
SIGReg width16/32/64 trials (six updates each), including validation, checkpoints
and plots. Parent audited every staircase's [30,31,32,33] lengths, true
retention policy, CUDA BF16, fullgraph compilation, and unchanged sources.
Active/completed smoke log:
`results/function_application_append_gpu_smoke_v2_20261108.log`.

## 2026-11-08: one-hop pretraining followed by two-hop graph transfer

User requested normal and staircase graph models trained first on one hop,
then using those weights to train on two hops. Added `hop_transfer` runner and
`configs/graph_one_to_two_hop.yaml`: width64, 12 blocks, three seeds0/1/2,
10,000 updates per stage (120,000 total). Normal uses causal last-slot;
staircase uses retained-input append-only concat and per-example SIGReg0.03.
Staircase appends after blocks6..11; block lengths26x6,27,28,29,30,31,32.
Graph data:12 vertices,24 edges,4096/512/512 examples, random edge order and
query/edge augmentation, exact shortest-distance labels with degree-matched
reachable wrong-distance negatives. Both models receive matched datasets.

Each seed's best one-hop validation checkpoint initializes all weights in
its own two-hop model. AdamW, warmup/cosine schedule, counters and RNG streams
restart for stage two. Source checkpoints remain untouched. Trainer records
source path, SHA256, step and data configuration in stage-two checkpoints and
run metadata, and rejects model/encoding changes or mixing initialization
with exact resume. Reports include one-hop test accuracy, two-hop test before
and after fine-tuning, and one-hop retention after fine-tuning. Checkpoint
selection uses validation only; graph-hash splits prevent cross-stage leakage.

Validation: nine transfer/trainer tests passed; modified encoding-rejection
test rechecked (two transfer tests passed). Full 12-layer compiled CUDA BF16
smoke completed both stages of both variants, two updates each, at
`results/graph_one_to_two_hop_gpu_smoke_20261108`. Full experiment launched
in persistent GPU session67037 at `results/graph_one_to_two_hop_20261108`; log:
`results/graph_one_to_two_hop_20261108.log`. `status.json` records progress;
`REPORT.md` and `summary.json` update after each completed model/seed pair.
No full-run scientific results available at launch.

Full run completed successfully. Held-out test results (one-hop / two-hop
before transfer training / two-hop after / one-hop retention after) were:
normal seed0 97.46/50.20/48.44/47.85%, seed1
96.29/49.41/72.66/48.05%, seed2 70.12/48.44/47.07/53.12%; staircase+SIGReg
seed0 100.00/50.00/50.98/48.63%, seed1 100.00/50.00/48.44/51.76%, seed2
100.00/50.20/49.41/49.80%. Mean two-hop test was normal 56.05% ±14.39
points versus staircase+SIGReg 49.61% ±1.28 (sample SD, n=3). Only normal
seed1 learned two-hop reliably (72.27% best validation, 72.66% test); all
other selected checkpoints tested between47.07% and50.98%. Staircase seed2's
late validation rise to56.25% did not transfer to its test split (49.41%),
consistent with validation selection noise rather than robust learning.

One-hop pretraining was highly reliable for staircase+SIGReg (100% test in
all seeds), while normal was seed-sensitive (mean87.96%, seed2 70.12%). Before
two-hop fine-tuning every run was at chance. After two-hop fine-tuning, one-hop
accuracy also returned to chance for both variants, showing catastrophic
forgetting. Thus one-hop pretraining did not yield a consistent two-hop
solution, and this experiment provides no staircase transfer advantage.
