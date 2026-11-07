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
