# SCT research handoff

Last updated: 2026-10-29. Workspace: `/home/jents/staircase_transformer`.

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
