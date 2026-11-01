# SCT research handoff

Last updated: 2026-10-31. Workspace: `/home/jents/staircase_transformer`.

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
