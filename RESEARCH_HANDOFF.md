# SCT research handoff

Last updated: 2026-11-06. Workspace: `/home/jents/staircase_transformer`.

## Completed: RoPE numerical/indexing audit (2026-11-07)

User asked whether positional encoding is faulty. Independent CPU float64 complex
rotation reference checked length26,head widths8/32/128/256,FP32/BF16. All pass;
FP32 relative L2<1e-6,BF16~0.23–0.25%. Relative phase identity,position0 identity,
uniform staircase shift score invariance,correct lower-triangular mask,final
query visibility of all inputs and future-token isolation pass. Six shift index
transitions correct. RoPE applies to freshQ/K at current slots every block;
no KV cache or repeated rotation of cached keys. No implementation bug found.

Artifacts: `results/rope_audit_20261107`, audit.py/audit.json/REPORT.md. CPU
checks do not establish fresh CUDA/Inductor correctness or best learning bias.
RoPE imposes relative serialization-position signals on arbitrarily ordered
edges; possible learning disadvantage remains a hypothesis. A position:none
ablation with the same causal mask could test it but would not eliminate all
order effects. No new training launched or queued. The prior raw-token data
audit did not cover positional encoding; findings must be kept separate.

## Completed: independent raw-token data audit (2026-11-07)

User questioned whether the data is faulty after repeated two-hop failures.
Ran a new independent oracle directly on model token IDs, without generator
encode/decode/distances/label helpers: set-intersection two-hop prediction plus
separate frontier-distance cross-check. Checked all327680 fixed training inputs,
all2048 validation inputs and20000 augmented presentations selected every64th
step from actual40000-step sampler/nonce replay. Total349728 checks,100%
label agreement,zero conflicting semantic labels,zero query/distance metadata
errors,zero unreachable or direct-edge negatives. Inputs include full graph/query.
Graph train/validation disjointness and paired degree/label matching passed;
full split fingerprints match archived experiment audit. Generator/factory/trainer
source hashes match the actual experiment snapshot. No test inference or neural
training. Three focused tests passed (known raw-input graphs,malformed inputs,
tiny end-to-end audit).

Artifacts: `results/graph_exact_distance_independent_data_audit_20261107`,
REPORT.md/audit.json; reusable code `src/analysis/independent_two_hop_audit.py`,
tests `tests/test_independent_two_hop_audit.py`. No dataset/model bug demonstrated.
This verifies deterministic solvability and label/serialization consistency,
not absence of every possible sampling-distribution issue or suitability of
embedding/attention/optimizer for learning. Earlier audits reused generator
helpers; new check addresses that shared-implementation blind spot. Model uses
separate source/destination embedding tables, which may make cross-role vertex
identity alignment a learning burden; this is a hypothesis, not a diagnosed cause
or missing-information bug. No new training experiment launched or queued.

## Completed: 327680-example replacement sweep (2026-11-07)

All6 runs completed40000steps on327680base examples; widths512/1024,three
models,seed0. Final2048-example validation plain/batch-SIGReg/staircase:
width512=50.00/50.00/49.56%;width1024=50.00/50.00/49.90%. Best selected
validation50.20–51.71%; no reliable two-hop learning. No test inference.
Nothing running/queued. Earlier smaller sweep remains user-stopped.

Output: `results/graph_exact_distance_two_hop_more_data_327680_20261106`.
REPORT.md/results.json preserve all6 full-budget outcomes; CONCLUSION.md
records failed scaling result. User reacted "nothing again"; no new experiment
authorized by that message. Do not start another scaling sweep automatically.
Failure under fixed LR/architecture/one seed does not prove impossibility or
diagnose a cause. Prior running notes below are historical.

## Running: replacement327680-example sweep (2026-11-06)

After explicitly stopping the prior12-cell sweep, user requested starting the
larger-data replacement. Detached CUDA worker **PID144335** successfully launched
via `src.training.width_data_sweep`, frozen config
`results/graph_exact_distance_two_hop_more_data_327680_20261106/base_config.yaml`,
output `results/graph_exact_distance_two_hop_more_data_327680_20261106`.
Log output path plus `.launch.log`. **Do not duplicate this worker.**
Status running,active train_327680,first cell width_512/standard_seed0.

Six fresh runs:327680 base examples, widths512/1024,three variants (normal,
normal+batch JointSIGReg,staircase+PerExampleSIGReg),seed0,40000steps each,
batch32. Both augmentation components enabled. Same2048 fixed unseen validation
examples as stopped sweep,final validation primary,best validation secondary;
eval/checkpoint every2000,no early stopping,no test inference. Other settings
unchanged (12layers,4heads,FF2*width,LR .001,weight decay .01,clip1,warmup30,
BF16/compiled). Fourfold data and steps relative81920/10000 gives same3.9
presentations/base example; this changes both data and compute, not data alone.

Before launch verified prepared full audit (327680train,2048validation,disjoint
splits),six-cell plan,frozen config and all source/snapshot hashes. Protocol
saved in output. Width1024GPU memory check from previous prep remains valid.
Per-size childstatus tracks6cells; root tracksone data stage; log per2000steps.
Source guards and checkpoint resume active. Preserve all prior results. Prior
PID140966 sweep remains user-stopped; **do not restart it**. No worker queued.

## Stopped: larger-width/data sweep by user request (2026-11-06)

User said "no stop the current one" while a327680-example extension was being
prepared. Sent SIGINT to current CUDA workerPID140966; received KeyboardInterrupt,
child state interrupted, root normalized to interrupted with explicit user stop
reason. **Do not resume automatically.** One cell completed:train20480,width512,
plain normal,10000steps,final validation49.8%; second cell normal+SIGReg saved
partial history/checkpoints; others untrained. All artifacts preserved at
`results/graph_exact_distance_two_hop_large_width_data_sweep_20261106`.
STOPPED.md documents interruption. Do not treat as completed12-run sweep.

Before this steering, larger data preparation had begun: config
`configs/graph_exact_distance_two_hop_more_data_327680.yaml`, output
`results/graph_exact_distance_two_hop_more_data_327680_20261106`, widths512/1024,
327680examples,40000steps (fourfold data and steps vs81920/10000),three variants,
2048validation,seed0. **No larger-data GPU worker launched or queued.**
Preparation is CPU-only. No change to active source files was made, preserving
the stopped worker's source snapshots. Previous running notes are historical.

## Running: larger embedding width plus dataset-size sweep (2026-11-06)

User requested a new test combining even larger embedding dimensions with larger
datasets, emphasizing validation. Detached CUDA worker **PID140966**, module
`src.training.width_data_sweep`, output
`results/graph_exact_distance_two_hop_large_width_data_sweep_20261106`.
Log output path plus `.launch.log`, frozen config output/base_config.yaml;
source config `configs/graph_exact_distance_two_hop_large_width_data_sweep.yaml`.
**Do not duplicate worker.** Status running, active train_20480, first cell
width_512/standard_seed0. Grid widths512/1024 x train sizes20480/81920 x3 models
(plain normal, normal+batch JointSIGReg, staircase+PerExampleSIGReg),seed0,
12 fresh full10000-step runs. No further grid queued.

Validation is primary: expanded to2048 fixed unseen examples, shared across
all new cells. Root report shows FINAL validation first, best validation second;
training metrics retained as diagnostics. eval/checkpoint_every500 (20evals),
no early stopping, no test inference. Expanded validation differs from historical
64-example summaries; do not compare them as identical sets.12layers,4heads,
FF2*d_model,same regularizers/optimizer/LR .001/batch32/warmup30/clip1,
BF16 and compiled blocks. Both independent augmentation controls enabled,
same explicit component RNG as factorial study. Larger datasets receive fewer
repeat presentations (320000 total/run:15.6 vs3.9 visits per base example).
One seed,exploratory; no LR retuning or fixed-epoch scaling in this grid.

Full preflight audits at both sizes verify labels,matching degrees,split isolation,
128augmented samples,nested train graphs and identical validation. Source
snapshots/config/plans frozen before launch. CPU2width x2size end-to-end smoke
passed. Actual CUDA/BF16/compiled3-step width1024 checks passed for all3variants,
about100.8M parameters each,peak allocated VRAM2.0/2.4/2.8GB. Smoke outputs in
output/gpu_smoke and gpu_smoke_results.json, excluded from12 scientific runs.
Do not infer scientific accuracy from3-step smoke. Disk has ample capacity.

Root status tracks dataset sizes; per-size status tracks6 cells. Root report
updates per completed size; child report updates per cell, live log per500steps.
Resume from frozen config with --resume if genuinely interrupted; trial-boundary
source guards enforced. Preserve all past results. Gaming contention is accepted.

## Completed: independent augmentation factorial (2026-11-06)

All12 runs finished10000steps:2048 examples,width128,seed0,four augmentation
arms,three models. Final online training accuracy plain/batch-SIGReg/staircase:
neither100/100/100%; shuffle-only99.88/100/100%; query-only63.88/99.28/94.94%;
both53.66/60.44/69.66%. Shuffling alone permits fitting fixed queries; query
resampling alone is harder for plain normal, while regularized models fit much
better. Combining both sharply reduces fitting for all3 under this seed/budget.
This is an interaction finding, not universal architecture incapacity.

Final validation35.94–50.00% on64 unseen examples; no arm generalizes reliably.
One seed, no test inference. Report online versus full fixed-training replay
separately; online is last100 steps, not exhaustive augmented-query coverage.
Output: `results/graph_exact_distance_two_hop_augmentation_factorial_20261106`.
REPORT.md/results.json contain all12 results; CONCLUSION.md interprets effects;
COMPLETED.json verifies12 full budgets, configs/selection, source snapshots.
Nothing running/queued. Optional more data remains user-authorized if useful,
but no new increase chosen: prior tenfold joint-data increase failed and these
results do not identify data volume as the remedy. Prior running notes below
are historical; do not duplicate completed workers.

## Running: independent augmentation factorial (2026-11-06)

User authorized the four-arm comparison, and optional more examples if useful.
Detached CUDA worker **PID119686**, module `src.training.augmentation_factorial`,
output `results/graph_exact_distance_two_hop_augmentation_factorial_20261106`.
Log is output path plus `.launch.log`; frozen config output/base_config.yaml,
source config `configs/graph_exact_distance_two_hop_augmentation_factorial.yaml`.
Status running, active neither. **Do not duplicate worker.** Twelve fresh runs:
2048 base examples,width128,seed0, three model variants, four arms neither /
shuffle_only / query_only / both. Full10000step budgets, no early stopping,
same64-example validation, no test inference. Fixed controls rerun fresh to
match update budgets; previous early-stopped results are preserved.

GraphConfig now accepts query_resampling and edge_order_shuffling, both bool
or both omitted. Omitted fields preserve original joint stream exactly. Explicit
controls require training_augmentation=True and order=random. Neither returns
original samples; shuffle-only changes only original edge serialization;
query-only retains original edge ordering. Both uses identical component draws
to single arms at matched index/nonce. Query sampler retains historical draws;
separate edge RNG nonce XOR0x5EED0D3. Explicit combined permutation stream differs
from old legacy joint runs by design; do not reuse those as factorial controls.
No vertex relabeling. Training log prints actual active augmentation components.

All113 tests completed:111 passed, two CUDA skips; full log copied to output.
New tests cover component independence, nontrivial changes, labels/graph identities,
full data audits, invalid controls and exact query-only resume. Separate archived
implementation replay matched96 legacy augmented samples exactly; CPU full
four-arm/three-model smoke passed. Prepared all4 full audits, configs, source
snapshots and plans before launch.256 cross-arm samples verify matched streams;
base split fingerprints identical. Per-arm source guards check trial boundaries.

Root status tracks arms; child status tracks3 runs. Root report includes best/
final validation, final online training and fixed-set replay; updated per arm.
No larger-data run queued: previous tenfold joint augmentation failed, so isolate
components first. User permits extra examples if results justify them; this is
optional authorization, not a required queued stage. One seed/small validation
limits inference. Gaming contention does not justify stopping/restarting/retuning.

## Completed: augmentation check and tenfold fallback (2026-11-06)

All6 runs completed10000steps. Augmented2048 stage failed95% validation gate,
automatically triggering all3 augmented20480 runs; larger stage also failed.
Nothing running or queued. Width128,seed0, same64 validation examples throughout.
2048 final validation plain/batch-SIGReg/staircase:48.44/46.88/45.31%; final
online augmented training57.53/65.47/55.72%; fixed training replay61.08/63.23/55.66%.
20480 final validation51.56/48.44/50.00%; online training49.50/50.31/48.91%;
fixed replay50.12/50.07/49.91%. Best validation57–64% across runs does not
establish reliable learning (100 evaluation selections on64 examples).

Matched fixed2048 controls reached100% training; enabling query+order augmentation
prevents that fit under this budget. This does not isolate query resampling versus
edge-order changes. Tenfold examples did not help under fixed10000updates, which
also reduces exposures per base example. One seed; no test inference. No proof
of model incapacity or universal data-scaling failure.

Output: `results/graph_exact_distance_two_hop_augmentation_followup_20261106`.
REPORT.md/results.json preserve all6 results; COMPLETED.json verifies full budgets,
checkpoint/config/selection and source/snapshot hashes. Prior running notes are
historical. No further experiment requested or launched.

## Running: augmented2048 with authorized tenfold fallback (2026-11-06)

User explicitly authorized enabling augmentation at2048 examples, then increasing
examples tenfold if unsuccessful. Detached CUDA worker **PID108274**, module
`src.training.augmentation_followup`, output
`results/graph_exact_distance_two_hop_augmentation_followup_20261106`.
Log: output path plus `.launch.log`. Frozen config in output/base_config.yaml;
source config `configs/graph_exact_distance_two_hop_augmentation_followup.yaml`.
Status running, active train_2048. **Do not duplicate worker or request another
approval for the already-authorized conditional20480 stage.**

Three variants per stage: plain normal, normal+batch JointSIGReg, staircase+
PerExampleSIGReg. Width128, seed0, same latest task/model/optimizer/regularizer
settings. Each run receives full10000-step budget, augmentation enabled. First
stage differs from archived fixed2048 effective configs ONLY in augmentation.
If no first-stage variant reaches95% best validation across its declared seeds
(seed0 here), automatically run all three fresh variants at20480 examples.
If any variant passes, skip larger stage. Never start fallback on failure or
incomplete data. Resume is checkpoint-aware; source guards enforced per trial.

Both stages prepared and audited before launch: nested training prefixes,
fixed64-example validation, matching degrees/labels, disjoint graph splits and
128 augmented examples checked per stage. No test inference. Sources/config/
plan/audit in each stage directory. Conditional tenfold CPU smoke passed.
Root status tracks stages, per-stage status tracks3 runs. Root report updates
after a stage, per-stage report updates per run; live log has step metrics.

Operational success gate is exploratory, not reliable generalization proof:
one seed,64 validation examples. Report best/final validation, final online
augmented training and full fixed training-set replay separately. Larger data
uses same10000 updates, so per-example repeats decrease tenfold. Archived
fixed controls stopped upon perfect fit; new augmented runs do not early-stop.
Gaming contention is accepted and not grounds for retuning/restarting.

## Completed: fixed training-set size diagnostic (2026-11-06)

All9 runs completed: train sizes128/512/2048, width128, seed0, three variants.
**Every model fits every fixed training example at100% accuracy at every size.**
Steps for plain/batch-SIGReg/staircase-per-example:128=500/500/500;
512=1700/1400/1000;2048=5300/8100/5300. No augmentation, same64 validation
examples throughout; final validation45.31–59.38%, no consistent scaling gain.
No test inference. Tiny32 and augmented width-sweep results remain preserved.

Output: `results/graph_exact_distance_two_hop_fixed_size_sweep_20261106`.
REPORT.md/results.json hold all9 scores; CONCLUSION.md interprets limitations;
COMPLETED.json verifies9 checkpoints, train counts/scores, dataset fingerprints,
shared validation, identical sources/snapshots across sizes. Status complete,
active null; no worker needs resuming. Do not duplicate completed work.
This shows memorization capacity up to2048 fixed examples, not reliable two-hop
reasoning. Prior augmented runs used4096 examples, so size and augmentation
are not isolated across studies. A matched2048 augmentation-on control could
isolate augmentation next; no follow-up has been requested or launched.

## Running: fixed training-set size diagnostic (2026-11-06)

User approved increasing fixed dataset size before adding augmentation. Detached
CUDA worker **PID 79178**, module `src.training.fixed_size_sweep`, config
`configs/graph_exact_distance_two_hop_fixed_size_sweep.yaml`, output
`results/graph_exact_distance_two_hop_fixed_size_sweep_20261106`, log output path
plus `.launch.log`. Nine fresh runs: train sizes128/512/2048, width128, seed0,
plain normal / normal+batch JointSIGReg / staircase+PerExampleSIGReg. All other
settings and stopping rule match tiny32 diagnostic: max10,000 steps, stop after
three consecutive100-step intervals with100% online accuracy; evaluate last.pt
on every fixed training example and the same64-example unseen validation set.
No test inference; validation is descriptive, not checkpoint selection.

Full-grid preflight verified nested training prefixes and fixed validation
fingerprint; two-size CPU end-to-end smoke passed. Per-size full label/split/
augmentation audits and source snapshots saved by worker; source guards apply
within each size. Root status tracks completed sizes; per-size status tracks
model runs; live log has step metrics. Existing tiny32 results remain intact.
Single-seed diagnostic, fixed step budget means examples receive different
numbers of updates;64-example validation is noisy. Do not claim memorization
proves multi-hop reasoning. **Do not duplicate the worker.**

## Completed: tiny fixed-data two-hop diagnostic (2026-11-06)

All three models memorized all32 fixed training examples: exact final training
accuracy100% for plain normal, normal+batch JointSIGReg, staircase+PerExampleSIGReg.
All stopped at400 steps after three consecutive100-step intervals with100%
online training accuracy. Width128, seed0; query/order augmentation disabled.
Validation remains near chance (see report), so this demonstrates memorization
capacity and functioning optimization on tiny fixed data, not learned two-hop
reasoning or generalization. No test inference. Dataset fingerprints, checkpoints,
source/snapshot hashes verified in COMPLETED.json. No diagnostic worker remains.
Output: `results/graph_exact_distance_two_hop_tiny_overfit_20261106`.
This supersedes running notes below. Next work has not been selected or launched.

## Running: tiny fixed-data two-hop diagnostic (2026-11-06)

User approved checking whether models can overfit a tiny fixed two-hop dataset.
Detached CUDA worker **PID 76696**, module `src.training.tiny_overfit`, config
`configs/graph_exact_distance_two_hop_tiny_overfit.yaml`, output
`results/graph_exact_distance_two_hop_tiny_overfit_20261106`; log is output path
plus `.launch.log`. Three variants: plain normal, normal+batch JointSIGReg,
staircase+PerExampleSIGReg; width128, seed0, 32 fixed training examples /16 graph
pairs, no training augmentation. Same task/optimizer/regularizer settings as
completed width sweep; up to10,000 steps, early stopping after three consecutive
100-step intervals at 100% online train accuracy. Final last.pt is evaluated on
all32 fixed training examples and64 validation examples. Validation does not
select the diagnostic checkpoint. No test inference. Single seed; memorization
is not evidence of multi-hop generalization. Do not duplicate the worker.
Three-variant CPU smoke verified full training evaluation, no test inference,
and stopping rule. Sources/config/audit/plan saved by worker.

## Completed: two-hop width comparison (2026-11-06)

All36 runs completed10,000 steps. No variant/width passes. Best validation group
means53.45–55.60%; final validation means across widths/seeds: plain51.01%,
normal+batch SIGReg50.86%, staircase+per-example50.70%. Final online training
means54.00%,54.62%,52.32%, respectively. Width32–256 did not yield reliable
learning under fixed LR/settings; do not claim representational impossibility.
No test inference. Results/report/status in
`results/graph_exact_distance_two_hop_width_comparison_20261106`.
Earlier running/prepared notes below are historical; no width worker needs resuming.

## Running: two-hop normal-transformer width comparison (2026-11-06)

User explicitly requested retrying the launch. Detached CUDA worker **PID 39820**
started successfully using `src.training.validation_width_sweep`, frozen config
`results/graph_exact_distance_two_hop_width_comparison_20261106/base_config.yaml`,
with `--resume --detach`. Status reports running, first active cell
`width_32/standard_seed0`, total 36. **Do not duplicate the worker.** This
supersedes rejected-launch notes below. Log:
`results/graph_exact_distance_two_hop_width_comparison_20261106.launch.log`.

Grid: two-hop exact-distance data, widths32/64/128/256, seeds0/1/2, 10,000 steps
per run, plain normal / normal+batch JointSIGReg / staircase+PerExampleSIGReg.
Validation only, no test inference. Frozen protocol, config, source snapshots,
plan and audit are in the output. Resume only if genuinely interrupted; accept
gaming-related slowdowns without restarting or retuning.

## Prepared: two-hop normal-transformer width comparison (2026-11-06)

User requested adding normal-transformer comparison to the prepared multi-hop
width sweep. New plan supersedes the staircase-only preparation: widths
32/64/128/256, seeds 0/1/2, 10,000 steps each, three variants (36 runs): plain
normal causal transformer, normal + batch JointSIGReg, staircase concat +
PerExampleSIGReg. Both regularizers weight .03, projections1024, knots17.
Normal batch regularization acts on its last vector across examples; staircase
regularization acts across six slots within each example. Common data/model/
optimizer settings match. No test inference. Nine focused tests passed,
including tiny full three-variant training and exact data fingerprint matching.

Config: `configs/graph_exact_distance_two_hop_width_comparison.yaml`.
Output: `results/graph_exact_distance_two_hop_width_comparison_20261106`.
Full audit, protocol, 36-cell plan, frozen config and finalized source snapshot
are saved. **Updated GPU launch was rejected at the permission layer. No worker
started.** Status prepared, zero completed, active null. Original staircase-only
preparation is superseded and its source guard no longer matches live sources;
use only this newer comparison plan if launch is later authorized.

Planner now explicitly removes inherited regularization from plain normal runs
and supports independent `study.standard_regularizer`. Trial reader accepts
unregularized histories without requiring a regularizer loss column. Historical
regularized plans retain their defaults. No previous checkpoints were modified.

## Prepared: two-hop per-example SIGReg width sweep (2026-11-06)

User requested multi-hop and an embedding-depth sweep beyond 32. Interpreted
embedding depth as d_model (vector width), holding 12 layers fixed. Prepared
widths **32/64/128/256**, seeds 0/1/2, 10,000 steps each: 12 staircase concat
runs with latest PerExampleSIGReg settings. No normal baselines or higher-hop
runs included. Validation only; no test inference. All seed groups must complete
before declaring >=95% validation success at a width.

**GPU launch was rejected at the permission layer. No worker started.**
Output is prepared, active null, zero completed. Do not claim it is running.
Config: `configs/graph_exact_distance_two_hop_per_example_width_sweep.yaml`.
Output: `results/graph_exact_distance_two_hop_per_example_width_sweep_20261106`.
Runner: `src/training/validation_width_sweep.py` supports source guards, snapshots,
checkpoint resume, detached execution and validation-only reports. Full data
audit passed (both shortcut baselines 50%); 10 focused tests passed, including
new runner end-to-end and completed-run resume. `PROTOCOL.md`, frozen config,
12-cell plan, source snapshots and audit are in the output. Existing results
remain preserved. To launch after authorization, use the frozen config with
`--resume --detach`; the output is already prepared and must not be overwritten.

## Latest: per-example slot Gaussian regularization (2026-11-06)

Read **[HANDOFF_PER_EXAMPLE_SIGREG.md](HANDOFF_PER_EXAMPLE_SIGREG.md)** first for
the latest user intent, implementation, defaults, verified results, and artifact
paths. `PerExampleSIGReg` regularizes slot vectors within each example; it is
distinct from `JointSIGReg`, which concatenates slots and regularizes across the
batch. `train.py` now defaults to width-32 staircase + per-example SIGReg.

Completed two widths and three seeds at 10,000 steps: width 32 improves from
57.55% ± 3.69% joint validation to **89.32% ± 4.20%** per-example; width 16
improves only from 53.52% to 55.34%. Normal-transformer references already exist:
width 32 plain **76.95% ± 14.29%**, normal + batch SIGReg **98.96% ± 1.47%**.
These are one-hop direct-edge prediction results, not multi-hop results. The new
runs have no held-out test evaluation. All experiments and audits are complete;
no worker or experiment is active or queued. The user most recently requested a
handoff, not another training run. Older negative joint-LR conclusions below
remain valid for those historical runs and should not override these new results.

## Completed: staircase + SIGReg learning-rate tuning (2026-11-05)

**Final outcome: unsuccessful at recovering reliable learning.** All 30 cells
finished their full 10,000-step budgets (24 fresh, six original references).
Status is complete, active null, all 12 reference checkpoint SHA hashes verified
unchanged, and no new test inference was performed. No worker needs resuming.
Validation-selected LR: width16 **0.003**, mean validation **54.30% ± 0.90%**;
width32 **0.001**, **57.55% ± 3.69%**. No LR passes 95% across all seeds.
Width16 improves only 0.78 percentage points over its original LR; width32
retains the original rate. Do not claim this fixes the optimization difficulty,
explains its cause, or establishes universal staircase inferiority.

Durable consolidated record: **EXPERIMENT_LOG.md**. Final sweep interpretation
and completion verification are `CONCLUSION.md` and `COMPLETED.json` inside
`results/graph_exact_distance_staircase_lr_sweep_20261105`; raw results, histories,
configs, sources and checkpoints remain preserved. No experiment is queued.

User requested tuning on Nov 1 and resumed on Nov 5. Preparation existed but
no earlier LR worker was launched. Three focused tests now pass, including a
tiny complete reference/fresh-trial run, reference preservation, validation-only
selection and exact ties. Six real reference runs passed strict effective config,
budget and selected-checkpoint checks before launch.

Detached CUDA worker **PID 6277** launched via
`python3 -u -m src.training.learning_rate_sweep`, config
`configs/graph_exact_distance_staircase_lr_sweep.yaml`, output
`results/graph_exact_distance_staircase_lr_sweep_20261105`.
Log is the root path plus `.launch.log`; state is root `status.json`.
**Do not duplicate the worker.** First fresh trial is width32/LR0.0003/seed0.

Grid: widths **32 then 16**, learning rates **0.0001/0.0003/0.001/0.003/0.01**,
seeds 0/1/2, 10,000 steps each. Thirty cells total, of which the six completed
0.001 staircase cells from the harder comparison are immutable references;
24 cells train fresh. Only LR changes in effective model/data/training configs.
Keep four heads, 12 layers, shifts after layers 6–11, all six concat vectors
jointly SIGReg-regularized at **0.03**, batch32, RoPE, CUDA BF16 and compilation.
This is still the harder **one-hop** random-graph exact-distance task.

Selection is **validation only**, separately per width: highest mean best
validation accuracy over all three seeds; ties use lower mean validation CE at
those selected checkpoints, then lower LR. A width gets a recommendation only
after every candidate and seed completes. No test metrics are read and no test
inference is performed. Tuning is exploratory following the original comparison.
Baseline checkpoint SHA bindings, configs, source snapshots and hash guards are
saved in the output. Changing live src during the run causes a source-guard
failure at the next trial boundary. Preserve original results/checkpoints.
Gaming-related slowdowns are accepted and do not justify stopping or retuning.

## Completed: compiled harder one-hop comparison (2026-11-01)

Verified complete: all 18 runs finished, status `complete`, active null.
Three-seed mean test accuracies (width16 / width32): standard **50.00% /
74.61%**; standard+SIGReg **60.42% / 98.70%**; staircase+joint SIGReg
**49.48% / 55.92%**. Validation means respectively 53.45/76.95%,
59.96/98.96%, 53.52/57.55%. Standard+SIGReg at width32 is the only group
meeting >=95% validation in all three seeds. This experiment does NOT support
staircase superiority: the regularized standard baseline clearly outperforms it
under the tested protocol. Do not infer universal architecture limitations or
a diagnosed cause. Full per-seed results and SD are in results.json/REPORT.md.
No worker needs resuming and no two-hop run is queued.

The user subsequently authorized starting the prepared sweep. Detached CUDA
worker **PID 3660831** launched with config
`configs/graph_exact_distance_harder_one_hop.yaml`, output
`results/graph_exact_distance_harder_one_hop_10000_20261101`.
Progress log is the root path plus `.launch.log`; normal `status.json` is
written after the startup data audit. This supersedes the earlier rejected-launch
notes below. **Do not duplicate the worker.** The one-hop grid is 18 fresh runs:
widths 16/32, four heads, 12 layers, seeds 0/1/2, 10,000 steps, batch 32;
standard, standard+SIGReg and staircase concat+SIGReg. Compilation is enabled
for all variants. Staircase shifts after layers 6–11 and regularizes all six
added vectors jointly at weight 0.03. No two-hop sweep is queued. Gaming-related
slowdown is accepted; do not retune/restart/stop merely for slower throughput.

## Harder dataset preparation and compiler verification history

**Compiler optimization is complete and verified.** The trainer now supports
`training.compile_mode: reduce-overhead`, using in-place `Module.compile` on
individual Transformer blocks (Inductor, fullgraph=True, dynamic=False).
Validation and checkpoint evaluation honor the same option; explicit CUDA-graph
step boundaries are marked. Input checks, staircase transitions, SIGReg RNG,
optimizer and normal checkpoint names remain outside the compiled region.
The harder one/two-hop configs enable this option for every variant. Historical
configs retain eager execution. No new sweep has started.

CUDA BF16 microbenchmark, width16/4heads/12layers/batch32/length26, versus the
already-cached eager code: standard **82.31→18.39 ms/step (4.48x)**;
staircase+SIGReg **94.99→26.04 ms/step (3.65x)**. First cold forward/backward
compile was 16.48s; the staircase reused kernels. Timings exclude data, validation
and checkpoints, so full-sweep gains may be smaller. Compiled BF16 logits differ
by at most 0.0078125 and gradient relative L2 error was 0.42–0.46%; do not claim
bitwise equality versus eager execution.

Real-data CUDA three-step uninterrupted/resumed checks passed for all three
variants: exactly matching weights in these checks, identical sampler and SIGReg
RNG states, unchanged checkpoint keys, and working compiled validation and
checkpoint evaluation. Final regression suite: **61 tests, 59 passed, two CUDA
unit skips**; actual CUDA/Inductor validation was separate. Evidence:
`results/training_speed_20261101/COMPILE_REPORT.md`, `compile_results.json`,
`compiled_trainer_validation.json`. The prepared 18-run compiled plan and source
snapshot are archived separately as `prepared_plan_compiled.json` and
`source_snapshot_compiled/` in the harder-data preparation root; initial eager
snapshot/plan are preserved. No benchmark remains running.

The user requested a harder dataset to assess staircase performance, then asked
to speed up training. `GraphConfig.negative_mode: reachable_wrong_hop` now
supports shortest-distance classification on random directed graphs. Both labels
are reachable, share graph/source, and match target in/out degrees; NO has a
different positive shortest distance. Multi-hop tasks exclude direct edges for
both labels. This mode requires `family: random` and one fixed hop count per
dataset, since no hop instruction is encoded. Historical default `unreachable`
is preserved and regression-tested. It is shortest distance, not arbitrary
length-k walks or unrestricted reachability.

Prepared configs: `configs/graph_exact_distance_harder_one_hop.yaml` and its
`two_hop` counterpart. Both use 12 vertices/24 edges/26 positions, splits
4096/512/512, random order and training augmentation. Full audits at
`results/graph_exact_distance_harder_20261101/` verify balanced paired labels,
degree matching, disjoint labeled graph IDs, and wrong-distance labels. The
reachability/component rule scores 50% on both tasks; direct-edge baseline is
100% for one hop (legitimate task solution), 50% for two hops. PROTOCOL.md in
that directory documents limitations, source snapshot and the prepared plan.

The proposed first sweep is ONE HOP ONLY: widths 16/32, four heads, 12 layers,
three seeds, 10,000 steps, three variants (18 runs): standard, standard+SIGReg,
staircase concat+joint SIGReg. Staircase keeps shifts after layers 6–11 and
regularizes all six added vectors at weight 0.03. Standard+SIGReg controls for
regularization; the comparison does not isolate shifting from concat readout.
The tiny three-variant end-to-end test and data/regression checks passed.
Testing also fixed shift-start default normalization in historical resume and
selected-checkpoint compute accounting. Source guards remain intact.

**No harder-data sweep was started**: its CUDA launch was rejected by the user
at the permission layer. Intended output was
`results/graph_exact_distance_harder_one_hop_10000_20261101`. No PID returned.
Do not claim it is running or launch it as part of speed benchmarking.

## Training speed optimization (2026-11-01)

`TransformerBlock` now caches constant RoPE tables and triangular causal masks
per shape/device/dtype. Caches are bounded to one entry per block, cleared on
device/dtype moves, absent from checkpoints, and consume no RNG. Positions,
attention, initialization, SIGReg, optimizer, batch size and schedules are
unchanged. Tests verify exact outputs/gradients, changing lengths, reuse,
checkpoint compatibility and casting. CPU run: 41 tests, 39 passed and two CUDA
unit tests skipped. Actual CUDA BF16 before/after correctness and timing is
measured separately in `results/training_speed_20261101/benchmark_cache.py`;
the archived original block is `transformer_block_before.py`. Results are in
`benchmark_results.json`. This benchmark is not a new sweep and excludes data
augmentation, validation and checkpoint I/O from its timings.

Benchmark completed all six cases: **1.10–1.28× throughput**, or about 9–22%
less model-training time per step, with exactly identical logits and parameter
gradients in every case. Width-16 staircase: 110.06→91.20 ms/step; width-32
staircase: 89.38→71.79 ms/step. Full measurements and limits: sibling REPORT.md.
No benchmark remains running and no harder-data sweep was launched.

## Completed follow-up: width 8 with ONE head, one hop only (2026-11-01)

All six runs completed 10,000 steps; status is complete, active null. Standard:
validation **74.74% ± 6.51%**, test **66.93% ± 12.70%**. Staircase+SIGReg:
validation **73.70% ± 13.22%**, test **67.19% ± 19.72%** (three-seed means ±
sample SD). Neither meets the 95% validation criterion. One-head standard test
mean improves over two-head 59.90%; staircase is similar to two-head 67.97%.
Variation is large; no strong head-count or staircase-advantage conclusion.
Best staircase seed validation 88.28%, final training 88.72%; this does not
establish reliable learning. No worker needs resuming.

User authorized the next head-count comparison. Detached worker **3422600**,
config `configs/one_hop_width8_1head_10000.yaml`, output
`results/one_hop_width8_1head_12layer_shift6_sigreg_10000_20261101`.
Six fresh runs: standard/staircase concat, seeds 0/1/2, 10,000 steps each,
width 8 and **one head**. Only n_heads changes from the completed two-head
config; planner validated all six runs and exact config equality apart from
head count. RoPE retained, 12 layers, staircase shifts after 6–11, batch 32,
joint staircase SIGReg 0.03 over all six vectors (1024 projections, 17 knots).
Same one-hop paired-cycle data; no two-hop runs. Log is root path plus
`.launch.log`. Do not duplicate or retune for gaming-related slowdown.

## Completed follow-up: width 8 with TWO heads, one hop only (2026-11-01)

Verified complete: all six runs finished 10,000 steps, status `complete`, active
cell null. Three-seed means ± sample SD: standard validation **64.84% ± 2.82%**,
test **59.90% ± 11.83%**; staircase+SIGReg validation **69.27% ± 7.09%**,
test **67.97% ± 13.82%**. Neither meets the >=95% validation criterion.
Report: `results/one_hop_width8_2heads_12layer_shift6_sigreg_10000_20261101/REPORT.md`.
No sweep remains to resume. Two heads do not restore reliable learning at width
8 under this setup; do not claim width 8 is fundamentally incapable or infer a
positional-encoding cause. Four-head comparison has only two completed seeds.

User explicitly stopped the four-head width-8 follow-up and requested two heads.
Old worker **3268322 stopped with SIGINT**; status is interrupted. Four runs
completed (standard/staircase seeds 0/1), standard seed 2 has saved step 3,800,
staircase seed 2 never started. Durable result record:
`results/one_hop_width8_12layer_shift6_sigreg_10000_20261101/STOPPED_REPORT.md`
and `STOPPED_RESULTS.json`. Completed-seed mean test: standard **48.83%**,
staircase+SIGReg **57.03%**; no completed seed passed 95% validation. Do not
restart the stopped worker or treat this as a complete three-seed comparison.

New detached worker **PID 3321783**, config
`configs/one_hop_width8_2heads_10000.yaml`, output
`results/one_hop_width8_2heads_12layer_shift6_sigreg_10000_20261101`.
Six fresh one-hop runs, standard/staircase seeds 0/1/2, 10,000 steps each.
**Only model.n_heads changes from four to two** versus the stopped config;
all six planned configs were validated. Width 8, 12 layers, shifts after 6–11,
batch 32, joint staircase SIGReg 0.03 (all six vectors), RoPE and all data,
optimizer and schedule settings retained. No two-hop runs. Log is root path
plus `.launch.log`; use status/histories for progress. User accepts slower
throughput from gaming and infrequent monitoring. Do not duplicate the worker.

## Stopped follow-up: width 8 with four heads (2026-11-01)

User authorized **only one-hop** width-8 follow-up; no further two-hop runs.
Detached worker PID **3268322**, config `configs/one_hop_width8_10000.yaml`,
output `results/one_hop_width8_12layer_shift6_sigreg_10000_20261101`, log at
the root path plus `.launch.log`. Six fresh runs: standard/staircase concat,
seeds 0/1/2, 10,000 steps each, four heads, 12 layers, batch size 32.
Staircase shifts follow layers 6–11 and joint SIGReg weight 0.03 regularizes
all six added raw vectors (1024 projections, 17 knots). Same one-hop paired-cycle
data and optimizer/schedule as the completed larger-width sweeps. Planner
validated all six run configs before launch. Earlier results remain intact.
Expected duration roughly 1h45–2h without major contention; user accepts gaming
slowdowns and infrequent monitoring. Do not duplicate, retune, or restart merely
for slow throughput. Check `status.json` and saved histories for progress.

## Completed: overnight 10,000-step sweeps at widths 16/32/64/128

Verified 2026-11-01: **both sweeps completed all 24 runs**, each with 10,000
steps (48 runs total). Queue state is complete; no sweep needs resuming.
One-hop minimum width passing >=95% validation in all three seeds: standard 32,
staircase+SIGReg 16. Standard width-16 validation seeds: 97.66/94.53/100.00%;
its failure of the criterion is narrow. One-hop test means standard/staircase:
width16 97.14/98.70%, width32 99.48/98.44%, width64 99.22/99.74%,
width128 98.70/99.74%. Two-hop test means standard/staircase:
width16 47.14/48.96%, width32 47.66/49.48%, width64 48.96/51.56%,
width128 47.92/50.00%. No two-hop width passes; held-out test remains near
chance. Both REPORT.md files and results.json preserve full seed statistics.
The two-hop report's inherited one-hop heading was corrected. This comparison
changes architecture, readout, and SIGReg jointly, so do not attribute any effect
to architecture alone. Restricted paired-cycle data permits the known component
shortcut; results are not evidence of general-purpose graph reasoning.

**Two-hop sweep is queued with advance GPU permission.** Queue worker PID
**2899308** uses `src.training.queued_width_sweep`, waiting for the one-hop root
below to report all 24 runs complete. It checks once per 60 seconds, uses no
training GPU work while waiting, and refuses to start if the predecessor is
interrupted/failed or exits without success. Output root:
`results/two_hop_width_sweep_12layer_shift6_sigreg_10000_from16_20261031`.
Queue state, PID, frozen config, and log are sibling files with suffixes
`.queue.json`, `.pid`, `.queued_config.yaml`, `.launch.log`. Once training starts,
normal `status.json` and reports live inside the output directory. This is the
same 24-run protocol as one-hop with only `data.hops: [2]`; same known restricted
topology and component-membership shortcut. `configs/two_hop_width_sweep.yaml`
is the source config; the worker uses the frozen copy. Six queue/width tests
and the full two-hop data audit passed before launch. Do not duplicate either
worker or request a new launch approval for the already authorized queued run.

The user replaced the proposed width-12 grid with **16/32/64/128**. All use
four heads, 12 layers, 10,000 steps per run, batch size 32, seeds 0/1/2, and both
standard and staircase concat (24 fresh runs). Staircase shifts follow layers
6–11 and joint SIGReg weight 0.03 covers all six raw added vectors before
LayerNorm (1024 projections, 17 knots). Standard runs have no SIGReg.

Detached CUDA worker **PID 2880120** launched under
`results/one_hop_width_sweep_12layer_shift6_sigreg_10000_from16_20261031`;
log is the root path plus `.launch.log`. Five focused tests passed including
tiny width-16 training and positive staircase regularizer loss. Do not duplicate
the worker. The user is going to bed and requested infrequent monitoring.
Gaming-related slowdown is accepted; do not stop, restart, or retune for it.
All earlier runs remain preserved. The dataset is still the one-hop paired-cycle
benchmark with the documented component-membership shortcut, not MIT data.

## Superseded proposal: overnight sweep starting at 12 (never launched)

Prepared `configs/one_hop_width_sweep.yaml` for fresh widths **12/16/32/64**,
seeds 0/1/2, both variants, **10,000 steps each**, 12 layers, batch size 32.
Staircase shifts after layers 6–11 and uses joint SIGReg weight 0.03 on all six
added raw vectors. Width 12 uses two heads in both variants because RoPE requires
an even per-head dimension; other widths retain four heads. Planner supports
explicit `study.heads_by_width`. Eleven focused tests passed, including a tiny
width-12 end-to-end study with positive staircase SIGReg loss.

**NOT LAUNCHED:** the outside-sandbox CUDA launch was rejected by the user/tool
approval layer. No worker PID was returned. Intended fresh output:
`results/one_hop_width_sweep_12layer_shift6_sigreg_10000_from12_20261031`.
Do not claim this sweep is running. Previous two sweeps remain interrupted.
User requested infrequent monitoring and accepts gaming-related slowdown.
Data remains the existing one-hop paired-four-cycle task, not MIT data or a
general graph-reasoning benchmark; component membership is a label shortcut.

## Latest request: twelve-layer comparison with delayed staircase shifts

**Latest correction:** the first shift now follows layer **6**, one layer earlier
than the stopped run. The current width-sweep config sets `shift_start_layer: 5`;
shifts follow layers 6–11, producing six added vectors. Staircase runs now
explicitly require joint SIGReg (weight **0.03**, 1024 projections, 17 knots)
over all six raw vectors before LayerNorm. The sweep planner rejects missing or
zero staircase regularization; standard runs retain their configured objective.
**Subsequently stopped on explicit user request with SIGINT. Do not restart.**
Seven runs completed (all six width-8 runs and width-16 standard seed 0);
width-16 staircase seed 0 was interrupted. Saved results and checkpoints remain.
The user authorized restarting with this corrected protocol. Detached worker
PID **2798861** launched at
`results/one_hop_width_sweep_12layer_shift6_sigreg_20261031`, with log at the root
path plus `.launch.log`. This is a fresh 24-run sweep (widths 8/16/32/64,
seeds 0/1/2, standard and staircase, 5,000 steps per run, batch size 32).
The standard objective is unregularized classification; staircase uses joint
SIGReg as specified above. The focused 11-test suite and updated two-test shift
trace checks passed before launch. Check `status.json` and advancing histories;
do not duplicate the worker. Gaming-related slowdowns remain expected and are
not grounds to stop, retune, or restart. The stopped run below used the previous
shift timing and omitted SIGReg; do not present it as the corrected protocol.

The user explicitly set depth to **12 layers for both standard and staircase**,
superseding the earlier suggestion to use half the context size. The one-hop
width comparison in `configs/one_hop_width_sweep.yaml` now uses `n_layers: 12`
and `shift_start_layer: 6` (zero-based). Layers 1–6 do not shift; shifts follow
layers 7–11, and the final layer never shifts. Context size remains 10.
Both shifted readouts support the delay. Concat reads five inserted slots at
unit shift size, so its classifier input width is `5 * d_model`.

`shift_start_layer` defaults to zero for historical configs and checkpoints.
Learned insertion allocates one vector group per actual shift. The width sweep
reports classifier dimensions using the actual shift count. Existing results
are preserved.

The user subsequently authorized rerunning the width sweep, then explicitly
requested stopping it. **Stopped by SIGINT on user request; do not restart.**
The standard width-8 seed-0 run completed; the staircase width-8 seed-0 run
was interrupted. Saved checkpoints and results are preserved.
Detached CUDA worker
PID **2778977** was launched under
`results/one_hop_width_sweep_12layer_delayed_20261031`; log is the root path plus
`.launch.log`. Grid: widths 8/16/32/64, standard and staircase concat, seeds
0/1/2, 5,000 steps each (24 runs). Four focused tests passed before launch.
The user may game on the shared GPU: **slower training is expected; do not pause,
restart, retune, or stop based on throughput alone**. Check `status.json` and
advancing histories for progress. Do not duplicate this worker. The prior
`results/one_hop_width_sweep_20261031` is complete and remains unchanged.

## Completed: dropout sweep and two-hop investigation (2026-10-31)

**All requested work is complete. No experiment worker needs resuming and no further sweep is queued.** The records below preserve the launch protocols and historical commands; they are not instructions to restart completed or superseded studies.

Final report with figures: `results/graph_random_dropout_adaptive_20261030/two_hop_investigation/REPORT.md`. Completion marker: its sibling `COMPLETED.json`. The dropout study has all 135 cells; the investigation completed 30 original frozen probes, 15 independent seen/unseen/invariance probes, six slot probes, 15 classification-gradient audits, 12 matched 16k controls and three final vertex-renaming controls.

The dropout sweep did not solve two-hop transfer: fixed 8k validation means range from 48.31% to 51.24% across the 15 dropout/variant groups. One-hop is learnable. Exact input-only two-edge joins recover every audited train/validation label; endpoint-degree matching and graph isolation pass. Frozen node-ID renaming removes the learned seen-graph advantage, while edge reordering usually preserves it. This supports identity-specific memorization rather than a learned general composition rule.

Matched control final validation means (three seeds each): dense one-hop **98.37%**, dense two-hop **51.56%**, sparse two-hop **52.34%**, explicit query-tag two-hop **48.89%**. Training-time vertex renaming lowers dense two-hop training accuracy from **70.31% to 50.23%**, with validation **49.28%**. It blocks the shortcut but does not teach composition within the 16k budget. **A two-hop generalization fix was not found**; do not claim generic transformer incapacity or a unique architectural cause.

SIGReg increases numerical feature diversity without producing transfer; concat slots remain highly similar and dropout noise contributes to the regularizer statistic. All four blocks receive classification gradients in the frozen audit, so there is no simple detached-gradient explanation. Final test comparisons retain unequal budgets and are labelled accordingly; fixed 8k validation is the matched observation. Follow-up controls use validation only, with no model test inference.

Verification: 89 tests ran, 87 passed and two CUDA unit tests skipped; four focused renaming tests passed after the final logging-only change. Actual CUDA BF16 experiments completed. `final_audit.json` verifies **304 unique checkpoint files**, **245 archived source entries**, terminal experiment states, and the latest live source against its frozen snapshot. Earlier source versions remain archived; original checkpoints are unchanged. Superseded roots contain `SUPERSEDED_BY.json`. Hops 4–8 remain cancelled.

## Investigation history and reproduction

**Final worker (now complete): vertex-renaming intervention, PID2186728**, root `results/graph_random_vertex_relabel_16000_20261031`. All three seeds finished at 16,000 steps on CUDA BF16. All 12 earlier isolated controls are complete too (PID2119487 exited). Simpler 4-edge inputs and query-role tagging alone did not solve transfer under the matched 16k budgets.

The final bounded intervention is three fresh16k dense2hop causal/dropout0.1 seeds with label-preserving vertex renaming during training. `src/benchmarks/vertex_relabel.py` wraps only augmented training data; the factory flag `vertex_relabel_augmentation` defaults off. The permutation is stateless and label independent; every renamed graph must remain in the existing **train graph-hash partition**, so it cannot become a held-out labeled graph. Validation inputs are unchanged. `configs/graph_random_vertex_relabel_16000.yaml` declares the3runs and immutable baseline root. The runner verifies every baseline checkpoint SHA and exact config equality apart from this augmentation flag. No architecture, gain, schedule, optimizer or budget change; no test inference. This directly tests the identity-memorization explanation, after the simpler controls failed. It is the final planned intervention, not an open-ended search.

```bash
python3 -u -m src.training.dropout_study --two-hop-controls \
  --config configs/graph_random_vertex_relabel_16000.yaml \
  --output results/graph_random_vertex_relabel_16000_20261031 --detach
```

Do not duplicate it. Its `status.json` stores the resume command; log is the root path plus `.launch.log`. The read-only watcher `/tmp/monitor_vertex_relabel_20261031.py` writes `monitoring.jsonl`. Frozen sources/configs are archived and guarded.89tests passed87 with two CUDA skips; four renaming-focused tests also passed after the final logging change. Tests verify100label-paired nonces, partition/degrees/labels, unchanged validation/base fingerprints, strict immutable baseline matching, and exact interrupted/resumed model weights and sampler state. No approval is pending.

The independent 15 frozen probes, six slot probes and 15 classification-gradient audits completed without checkpoint modification. The integrated report was rebuilt after all controls and the final three-seed intervention. Its sibling `build_report.py` reproduces the report and figures from saved results. The substantive investigation is complete.

The **135-cell dropout sweep and all30 automatic frozen probes are complete** under `results/graph_random_dropout_adaptive_20261030` (workerPID1838373 exited normally). No benchmark worker remains to resume. Main report: `summary.md`; unequal budgets and fixed8k validation are explicit. Across all15 dropout×variant groups, two-hop fixed8k validation means remain48.31–51.24%; none shows convincing generalization. Three-hop remains near chance too. One-hop is learnable, while high dropout can slow some unregularized seeds. Do not rank finaltest scores as matched-budget comparisons.

Automatic frozen exposure probes (`two_hop_investigation/summary.md`) confirm zero-dropout last-checkpoint seen-input accuracy66.8–98.4% versus49.2–53.9% on unseen validation graphs. Novel semantic queries are often exhausted; when present, strict three-way matching can leave as few as2examples. Those tiny subsets do not support strong claims.

The substantive follow-up is active. `src/analysis/two_hop_frozen.py` runs independent degree-matched256seen/256unseen CPUFP32 probes on the same15 validation-selected representative last checkpoints, avoiding novel-query conditioning. It audits exact encoded two-edge reachability, labels/degree matching/split isolation; tests label-preserving node-ID relabeling and edge reordering; measures raw slots and within-input dropout noise. No weight updates or test inference.

Predeclared isolated controls: `configs/graph_random_two_hop_controls_16000.yaml`, `src/training/two_hop_controls.py`. Twelve fresh causal/dropout0.1/noSIGReg runs: dense1hop, dense2hop, sparse4-edge2hop, dense2hop with explicit query-role tag, each seeds0/1/2, full16k cosine schedule and equal16k budgets. Validation only; no model test inference or gain/benchmark tuning. Sparse changes topology/density/length jointly; query tagging adds role-embedding parameters. These controls follow the completed evidence and are mechanistic, not an untouched confirmatory benchmark. **Completed on CUDA BF16, PID2119487**, root `results/graph_random_two_hop_controls_16000_20261031`; independently verified through1900steps of dense1hop/seed0. The85-test suite passed83 tests with two CUDA skips before launch. No approval is pending.

```bash
python3 -u -m src.training.dropout_study --two-hop-controls \
  --config configs/graph_random_two_hop_controls_16000.yaml \
  --output results/graph_random_two_hop_controls_16000_20261031 --detach
```

Do not duplicate the worker. Resume after a real interruption with the command in its `status.json` (adds `--resume`, uses archived base config). Durable log is the root path plus `.launch.log`; source/config snapshots and hashguards freeze the computation. Read-only watcher `/tmp/monitor_two_hop_controls_20261031.py` writes root `monitoring.jsonl`. Independent CPU frozen probes completed under the completed sweep root at `two_hop_investigation/independent_frozen`; these checkpoint hashes remain unchanged.

First verified frozen findings: exact two-edge join recovers100% of all4096train/512validation labels from encoded inputs; direct-edge and paired-degree baselines are50%; train/validation graphs are disjoint. Causal zero-dropout last checkpoint: seen92.2%, node-ID relabel52.3%, edge reorder89.8%, unseen50.4%. Causal+SIGReg: seen97.7%, relabel48.8%, reorder98.0%, unseen49.2%. These are selected representative seeds under CPUFP32, not population estimates or new benchmark test scores. They support identity-specific memorization; complete the remaining frozen cases and controlled experiments before final conclusions.

## Latest override: shortened dropout sweep (2026-10-30 evening)

The user approved shortening the remaining sweep to move sooner to the two-hop investigation. The full-budget dropout worker PID1482744 is now **interrupted**. While SIGINT approval was pending it reached **64 completed32k cells** and an **18,100-step** partial `dropout_0.1/hops_1/shifted_concat_sigreg_seed1`. Preserve all artifacts under `results/graph_random_dropout_32000_20261030`; do not restart that worker or the older1–8 worker.

The replacement protocol retains the full135-cell grid and gain0.03. Completed32k cells remain immutable references. The over-cap18,100-step partial receives no more training and is labelled explicitly. Remaining70 fresh cells retain the original32k cosine schedule but stop at8k–16k using validation only: after8k, compare best-so-far accuracy and CE to their best values at t−4k; stop only if accuracy gained less than0.005 **and** CE fell less than0.01. One-hop may stop when the last five evaluations all reach99%;16k is the hard cap. Validation still occurs every100steps. Earliest maximum-validation checkpoint is evaluated once on test after stopping.

New runner/report: `src/training/adaptive_dropout.py`, `src/analysis/adaptive_dropout.py`; the existing approved CLI gains `--adaptive-from`. New root is `results/graph_random_dropout_adaptive_20261030`. Detached worker **PID1838373 completed**, independently verified at step100 on fresh dropout0.1/hop1/causal_seed2 using CUDA BF16 on RTX4070TiSUPER. At startup65/135 cells were complete:64full references plus the unchanged18,100-step reference. **The remaining70 fresh cells**, rather than all135 cells, use8k–16k stopping. The full suite passed81/83tests with two CUDA skips; the two focused end-to-end adaptive tests passed again after adding the reproduction config copy.

Launch command (already started; do not duplicate):

```bash
python3 -u -m src.training.dropout_study \
  --adaptive-from results/graph_random_dropout_32000_20261030 \
  --output results/graph_random_dropout_adaptive_20261030 --detach
```

This replacement finished; do not resume it for the completed request. Historical resume syntax adds `--resume`. Its `status.json` stores the complete command and active cell. Durable log: `results/graph_random_dropout_adaptive_20261030.launch.log`; independent read-only watcher `/tmp/monitor_adaptive_dropout_20261030.py` appends `monitoring.jsonl` every45seconds. Sandbox `ps` cannot see the host worker PID; use advancing history/logs/checkpoints. No GPU approval is pending. The new source snapshot freezes the optional validation-stopping callback and CLI dispatch; changing frozen source while active will fail the guard. Older snapshots remain preserved, but older workers must not be resumed.

Every row reports actual steps, stopping reason, selection step and budget group. Final test comparisons have unequal budgets; the report leads with fixed8k validation observations from the same32k schedule. The revised protocol was chosen after observing interim results and is not an untouched confirmatory experiment.

The automatic frozen two-hop probes and substantive investigation remain required **after** the shortened sweep. The new root inherits the durable `POST_SWEEP_TASK.md`; frozen evidence collection alone does not complete the investigation.

The user is gaming on the shared GPU and explicitly says slower throughput is normal. Keep the worker running; do not pause, restart, retune, or use wall-clock stopping because of contention. Hardware-time comparisons between variants are unreliable during sharing. No-progress alerts alone require interpretation in this context; actual training, integrity or nonfinite errors still require intervention. A read-only outside-sandbox GPU-inspection request was rejected and must not be retried without a new reason/authorization.

## Historical full-budget dropout protocol (superseded above)

The user explicitly restricted the next study to **hops 1, 2, and 3**, requested a dropout sweep, and asked for a two-hop investigation afterward. This supersedes the older instructions below to keep the 1–8 worker running.

The old GPU worker PID 1121703 was safely stopped with SIGINT. Its status is `interrupted`; all 32 completed runs and the active `hops_3/shifted_last_seed0/last.pt` checkpoint at **21,400 steps** are preserved. No hop 4 was launched. **Do not restart the old 1–8 worker.**

New protocol: dropout `[0.0, 0.1, 0.2]`, hops `[1, 2, 3]`, seeds `[0, 1, 2]`, and five variants (`causal`, `causal_sigreg`, `shifted_last`, `shifted_concat`, `shifted_concat_sigreg`), 32,000 steps each: 135 cells. Freeze the prior validation-selected SIGReg gain at **0.03**, with no recalibration. Import 32 completed zero-dropout cells by immutable references; resume the 21,400-step cell first in the new root, then prioritize hop-2 seed-0 dropout 0.1 and 0.2 blocks. Positive dropout starts fresh.

Files: `src/training/dropout_study.py`, `src/analysis/dropout_study.py`, `src/analysis/dropout_two_hop.py`, `configs/graph_random_dropout_32000.yaml`. Historical root: `results/graph_random_dropout_32000_20261030/`. Tiny end-to-end tests passed import, partial resume, every dropout setting, fixed gain, source preservation, and idempotent restart. That version passed79 of81 tests with two CUDA skips; actual GPU BF16 continuation was independently verified. Worker PID **1482744** is now **interrupted**. Its scoped GPU command prefix remains approved for the replacement runner.

Launch command:

```bash
python3 -u -m src.training.dropout_study \
  --config configs/graph_random_dropout_32000.yaml \
  --output results/graph_random_dropout_32000_20261030 --detach
```

Durable log: `results/graph_random_dropout_32000_20261030.launch.log`.
State/complete-cell counts/resume command: `results/graph_random_dropout_32000_20261030/status.json`.
The full immutable cell plan is in `plan.json`; sources are archived and hash-checked. Check status/log progress rather than sandbox `ps`, which cannot see the host worker PID.

After the full sweep, the detached worker automatically collects frozen two-hop exposure/generalization probes on validation-selected representatives, for both selected and last checkpoints. It reconstructs actual training exposure, audits sampler replay, and compares seen inputs, new queries on familiar graphs, and unseen validation graphs. No test scores select these diagnostics. `POST_SWEEP_TASK.md` durably queues interpretation, input/label/split audits, representation/slot analysis, and isolated predeclared controls if warranted. The dedicated agent owns both tasks through completion. Do not confuse completion of frozen evidence collection with completion of substantive investigation.

## Preliminary findings on 2026-10-30

The superseded long study completed all 12 calibration trials and **32/120 main
runs** before the user restricted the scope to hops 1–3 and requested dropout.
All five zero-dropout variants completed hops 1 and 2 for seeds 0/1/2. Its
partial hop-3 run was resumed in the new study and has now finished. Hops 4–8
are cancelled. Preserve the old artifacts; monitor only the new dropout worker.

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

## Historical protocol: longer multi-hop study with calibrated SIGReg

The user explicitly requested a **new agent**, longer multi-hop experiments,
thorough execution while they sleep, and a good SIGReg gain. A dedicated agent
`/root/multihop_study` prepared the runner and owns execution/audits.
**Current state: INTERRUPTED and superseded by the dropout study above; gain
remains frozen at 0.03.** Historical independent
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

## First-hop neighborhood supervision (2026-10-31)

Completed focused follow-up: `results/graph_random_two_hop_neighborhood_8000_20261031/`.
Two fresh seed-0, 8,000-step runs of the standard causal transformer (8 layers,
width 256, 8 heads, FFN 1024), LR 0.0003, dropout 0.1. Layer-4 query features
predict the entire 16-bit first-hop neighborhood. The control trains the same
head on detached features; only the supervised arm sends auxiliary gradients
into the backbone. Gold neighborhoods and auxiliary predictions are never
fed into the transformer as inputs. Final checkpoints are primary.

Final validation: supervised exact-neighborhood accuracy 99.22%, micro F1 99.78%,
neural two-hop 48.63%. The detached-probe control scores 0% exact neighborhoods,
21.86% F1 and 51.17% neural two-hop. An **external deterministic join** on the
supervised model's predicted neighborhoods scores 99.80%; this is a diagnostic
algorithm, not a transformer score or a learned second join. Neighborhood
retrieval generalizes under node renaming, while the supervised neural head's
seen-training advantage drops from 70.90% to 50.78% after renaming.

Frozen ridge probes recover query source/target IDs and edge endpoint IDs at
100% through layer 4 in the supervised model. A frozen linear answer readout
at layer 8 remains near chance (50.98%). Thus first-hop supervision alone did
not teach the remaining neural computation. This does not isolate backward
target-neighborhood retrieval versus identity alignment/intersection, or prove
architectural incapacity. One paired seed and one data seed; no test inference.

Runner: `src/training/neighborhood_supervision.py`; configuration:
`configs/graph_random_two_hop_neighborhood_8000.yaml`. Seven focused unit tests
and an end-to-end CPU smoke test passed. The completed GPU pair verifies equal
initialization, full input/label streams, sampler states and final CPU/CUDA RNG
states. Source guards accept documented comment-only AST-equivalent changes.
See `PROTOCOL.md`, `REPORT.md`, `verification_final.json`, per-arm checkpoints,
histories, completed metrics and frozen readout artifacts in the result root.
No additional training was queued.
