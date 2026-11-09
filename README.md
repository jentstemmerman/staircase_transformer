# Shifted Causal Transformer

A PyTorch research implementation of four transformer classifiers with a shared
pre-norm SDPA block: `causal`, `scratchpad`, `shifted`, and `bidirectional`.
The initial experiment is graph reachability, with classification generators for
binary constraints, arithmetic carries, and associative recall.

The three main model variants have separate source packages:

| Source directory | Class | Configuration |
|---|---|---|
| `src/models/causal/` | `CausalTransformer` | `architecture: causal`, `readout: last` |
| `src/models/shifted_last/` | `ShiftedLastTransformer` | `architecture: shifted`, `readout: last` |
| `src/models/shifted_concat/` | `ShiftedConcatTransformer` | `architecture: shifted`, `readout: concat` |

Each package exports its class from `model.py` and explicitly implements its
forward pass, attention-mask policy, layer transitions, and readout selection.
The abstract base in `src/models/common/base.py` only provides configuration,
embeddings, input validation, and transformer blocks. Shared shift functions in
`src/models/common/shifted.py` are called explicitly by the two shifted models;
there is no shifted superclass or automatic readout dispatch in a base class.
Concatenation and added-slot history live in
`src/models/shifted_concat/readout.py`. The historical scratchpad and
bidirectional implementations live in `src/models/baselines/`.
These classes are transformer backbones:
they return hidden vectors and have no classification head. A separate
`TransformerClassifier` contains a backbone as `self.transformer`, calls it, and
applies LayerNorm, concatenation, and a classification head (linear by default).

Construct a backbone and pass it to the classifier:

```python
from src.models import ModelConfig, TransformerClassifier
from src.models.shifted_concat import ShiftedConcatTransformer

config = ModelConfig(architecture='shifted', readout='concat')
transformer = ShiftedConcatTransformer(config, vocab_size=32)
classifier = TransformerClassifier(transformer, num_classes=2)

# transformer(tokens): [batch, selected_slots, d_model] hidden vectors
# classifier(tokens):  [batch, num_classes] prediction scores
```

For configuration-driven callers, `build_transformer(config, vocab_size, ...)`
selects the backbone, and `TransformerClassifier.from_config(config, vocab_size,
num_classes, ...)` builds and wraps it. Scratchpad and bidirectional baselines
remain available through this factory. Training commands are unchanged. New
classifier checkpoints prefix backbone weights with `transformer.`; loading
historical checkpoints migrates their flat parameter names automatically.

**Status:** architecture correctness and CPU training are validated. The initial
three-seed graph experiments do **not** establish a generalization advantage for
SCT. See [RESEARCH_REPORT.md](RESEARCH_REPORT.md) and [results/](results/).
The sandbox hides CUDA. An approved run outside it validated all four models
across three seeds in BF16 on a 16 GB RTX 4070 Ti SUPER. Small-model GPU time
and VRAM are recorded; full-size GPU validation and FP16 fallback remain untested.

## Setup and correctness

Python 3.10+ and PyTorch 2.4+ are required. Install a CUDA-enabled PyTorch build
appropriate for your system when running on a GPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

Tests cover shapes, causal masking and future-token Jacobians, copied and learned
slots, retained-state gradients, last-slot and concatenated readouts (including
evicted added slots), padding, RoPE, deterministic
evaluation, information flow, exact dataset labels, balanced degree-matched query
pairs, split isolation, FLOP budgets, and exact CPU checkpoint resumption with
dropout. No large experiment is needed for correctness checks.

## Experiment reporting

Always include a clickable link to the actual local log file when launching an
experiment or reporting its progress or results. Include the file path explicitly;
do not substitute a localhost URL or a link to the output directory. For queued
or multi-stage runs, label the active training log and any separate queue log.
If a run moves to a new output location, provide the new log file link.

## Reproduce the initial experiments

If training loss approaches zero while validation accuracy remains near 0.5,
the run is memorizing examples without learning held-out reachability. Extending
the step budget alone did not fix the original Phase 1 configuration. Follow-up
learnability diagnostics are recorded in [LEARNING_DIAGNOSTICS.md](LEARNING_DIAGNOSTICS.md).

Run from the repository root. Output directories must be new; training refuses
to overwrite a completed run without an explicit resume checkpoint.

```bash
# Four architectures, three initialization seeds, 40 steps each.
python3 benchmark.py compare --config configs/smoke.yaml \
  --output results/reproduced_smoke \
  --architectures causal scratchpad shifted bidirectional --seeds 0 1 2 \
  --evaluate-test

# Phase 1: causal versus SCT, one-hop graphs, 1,200 steps per seed.
python3 benchmark.py compare --config configs/phase1.yaml \
  --output results/reproduced_phase1 --architectures causal shifted \
  --seeds 0 1 2 --evaluate-test

# Same estimated training-compute cap; appended positions cost extra.
python3 benchmark.py compare --config configs/smoke_compute.yaml \
  --output results/reproduced_compute \
  --architectures causal scratchpad shifted bidirectional --seeds 0 1 2 \
  --evaluate-test

# Recall pipeline smoke test (four classes, four pairs).
python3 benchmark.py compare --config configs/recall_smoke.yaml \
  --output results/reproduced_recall \
  --architectures causal scratchpad shifted bidirectional --seeds 0 1 2 \
  --evaluate-test

python3 -m src.analysis.plotting --results results/reproduced_smoke \
  --output results/reproduced_smoke_plots
python3 -m src.analysis.plotting --results results --output results/plots
python3 -m src.analysis.report --results results --output RESEARCH_REPORT.md
```

The same smoke comparison was run with GPU access, saving `results/gpu_smoke`.
To reproduce it, run the smoke command in a GPU-accessible environment and choose
a new output directory. `configs/gpu_validation.yaml` provides a two-step,
full-size validation configuration; it was prepared but not executed.

The fixed dataset seed controls the examples independently of the model seed.
The included original Phase 1 artifacts used 1,200 steps. If you have edited
`configs/phase1.yaml`, use `results/phase1/causal_seed0/config.yaml` as the
`--config` argument to reproduce that exact historical configuration.
Every architecture receives the same training examples and sampled index order.
Training samples with replacement from a finite deterministic training set.
Checkpoint selection uses validation accuracy, keeping the earliest checkpoint
on ties. `compare` evaluates validation by default; `--evaluate-test` explicitly
opts into evaluation of the selected checkpoint on the fixed held-out test set.
Do not tune configurations using test accuracy.

## Train, resume, and evaluate

```bash
python3 train.py --config configs/smoke.yaml --architecture shifted \
  --seed 0 --output results/my_run
python3 train.py --config configs/smoke.yaml --architecture shifted \
  --seed 0 --output results/my_run --resume results/my_run/last.pt
python3 benchmark.py evaluate --checkpoint results/my_run/best.pt --split test

# Repeated random serializations of each held-out graph.
python3 benchmark.py evaluate --checkpoint results/my_run/best.pt \
  --data-overrides configs/eval_orderings.yaml \
  --output results/my_run/test_orderings.json
```

`last.pt` contains model, AdamW, cosine schedule, precision scaler, sampler,
Python/NumPy/PyTorch/CUDA RNG states, accumulated costs, and metric history.
Resume requires identical configuration, dataset fingerprints, and precision.
Only load trusted local checkpoints: optimizer/RNG serialization uses Python
pickle. Exact CPU resume is tested; GPU bitwise reproducibility is not promised.
Checkpoints are saved atomically at evaluation/checkpoint intervals; sudden
termination loses work since the most recent saved step.

Set `training.device` to `auto`, `cpu`, or `cuda`. Auto selects CUDA when available.
CUDA uses BF16 when supported, otherwise FP16 with dynamic scaling. CPU uses
FP32. Reduce the configured batch size if the target GPU runs out of memory.
FP16 overflow steps consume compute but can skip optimizer updates. Nonfinite
losses and nonfinite FP32/BF16 gradients fail visibly.

`training.max_train_flops` optionally stops at the largest number of whole steps
under an **estimated dense matmul** budget, also bounded by `training.steps`.
Warmup and cosine decay are defined for the resulting step budget. This enables
algorithmic compute comparisons; it does not equate actual CUDA execution cost.

## Architecture and position semantics

SCT supports delayed shifting through `model.shift_start_layer` (zero-based,
default 0). With 12 layers and `shift_start_layer: 6`, layers 1–6 keep the full
input states in place, and shifts follow layers 7–11. The one-hop width sweep
starts one layer earlier (`shift_start_layer: 5`): shifts follow layers 6–11.
It uses 12 layers for both models and joint SIGReg with weight 0.03 over all six
added staircase vectors before LayerNorm.

After each eligible non-final SCT block, retain `Z[:, shift_size:]` and append copies of
the previous rightmost output `Z[:, -1:]` (one copy per added slot). For example,
`[A, B, C, D]` becomes `[B, C, D, D]` with `shift_size: 1`. Copies preserve
gradients; the new readout inherits the accumulated hidden state directly.
Retained validity masks shift with their states and appended slots are valid.
There is no shift after the final block. The default `model.readout: last`
applies LayerNorm and classification to the rightmost final output.
With the historical sliding policy, the input length is constant throughout SCT. New runs default to
`model.shift_init: copy`, with no learned insertion parameters. To reproduce the
original architecture, set `model.shift_init: learned`: its scratchpads are
independent per transition and initialized with standard deviation 0.02 (or use
`shared_scratchpad` / `scratchpad_init`). These options also continue to configure
the scratchpad baseline and dedicated bidirectional readout where applicable.
Old checkpoints without `shift_init` retain their original learned-slot behavior
when evaluated, diagnosed, or resumed. Resume cannot switch insertion modes;
use a new output directory to train the copy variant. Historical results in this
repository used learned insertion and do not measure the copy variant.

### Append-only staircase

Set `model.retain_input_slots: true` to retain every original input slot and all
previously added workspace slots through the final layer. Original slots keep
their positions and continue to be updated by every causal Transformer block;
they are not frozen embeddings. Eligible non-final layers still append
`shift_size` states using the configured `shift_init: copy` or `learned` policy.
For example `[A, B, C, D]` becomes `[A, B, C, D, D]` with one copied slot.
No states are evicted, and no slot is appended after the final layer.

With 30 original slots, four blocks and unit shifts starting after the first
block, block lengths are `[30, 31, 32, 33]`. The concat readout still contains
exactly three added vectors, all read after the final block; original input
slots remain excluded. SIGReg continues to regularize those three raw vectors.
Original PAD positions stay masked, while added slots are valid. RoPE uses the
growing computational positions, leaving original positions unchanged. Causal
masking means original slots cannot attend to newly appended slots on their
right; appended slots can attend to all earlier valid slots.

`retain_input_slots` defaults to false. Existing configs and checkpoints without
the field preserve the historical sliding policy. Resume inherits a checkpoint's
explicit policy when the caller omits it and rejects a policy change. New runs
should use an explicit setting. The new
`configs/function_application_append_width_sweep.yaml` selects append-only for
the same 16/32/64-width, three-seed normal versus staircase + SIGReg comparison;
no existing experiment config is changed. The normal causal baseline ignores
this staircase-specific option. This preset is prepared, not automatically run.

Compilation primes each block at its actual length, and FLOP estimates sum the
individual block costs instead of treating all blocks as the maximum length.
Run metadata records `block_sequence_positions` and `retain_input_slots`.
Compiled blocks also report a bounded `compilation.cache_policy`. Each model
setup resets Dynamo's cache so completed models do not consume later sweep
models' variant budgets. The default per-code recompile allowance is
`max(32, 8 * distinct_block_lengths + 8)`, with twice that allowance (at least
64) for the accumulated code cache. This covers static train/evaluation,
partial-batch, and cache-priming variants of growing sequences. For example,
four append-only lengths receive limits 40/80; twelve layers with ten distinct
delayed-growth lengths receive 88/176. Compilation remains fullgraph/static;
the model does not fall back to eager execution when a limit is exceeded.

Optional `training.compile_recompile_limit` and
`training.compile_accumulated_recompile_limit` can increase these finite budgets,
up to 4,096 and 8,192 respectively; values below the shape-derived defaults are
rejected. Where supported, the per-code budget uses the public
`torch.compile(recompile_limit=...)` API. Accumulated limits (and the per-code
limit on older PyTorch versions) use a scoped Dynamo config patch around each
compiled block call and restore the process settings afterward. This assumes
the repository's sequential model execution; model setup/reset should not run
while another thread is executing a compiled model. Budgets are recorded in
checkpoints' associated run/evaluation metadata, not model parameter keys.
Append-only therefore uses more attention compute and activation memory than
the sliding version. Dense language modeling supports it too: original states
retain their usual next-token targets, so no earlier prediction positions are
lost; the final target is supplied once by the concat head.

### Compare SCT readouts

`model.readout: concat` collects every added slot's final available hidden state,
applies the same LayerNorm separately to each, concatenates them in insertion
order, and passes them to the classification head. It excludes original input
slots. Surviving added slots are read after the final block. If a deep model
discards an added slot, its last processed state is saved immediately before
removal, with gradients preserved. Histories are local to each forward pass.

This readout requires the shifted architecture with at least two layers. Its
classifier input width is `(n_layers - 1 - shift_start_layer) * shift_size * d_model`; changing depth
or shift size changes the head dimensions. The default linear head adds no extra attention blocks
or intermediate dense layers. With four layers, shift size one, width 64 and
two classes, concatenation adds 256 classifier parameters over `last`.

Set `model.classifier_head: mlp` and `model.readout_init: random` to use
`Linear -> GELU -> Linear` after concatenation. `model.classifier_hidden_dim`
sets its hidden width; zero (the default) selects `d_model`. Existing configs
and checkpoints retain the linear head. The MLP mixes features across all
selected slots and adds parameters and compute. A matched fresh-head two-hop
comparison, with shared initial backbone weights and three seeds, runs with:

```bash
python3 -u -m src.training.classifier_head_study \
  --config configs/graph_two_hop_classifier_heads.yaml \
  --output results/graph_two_hop_classifier_heads --detach
```

The study saves audited data fingerprints, source snapshots, checkpoints,
paired final validation results, and a report. It performs no test inference.

Compare both readouts on the augmented edge-token benchmark:

```bash
python3 benchmark.py compare \
  --config configs/phase1_edge_tokens.yaml \
  --output results/edge_tokens_readouts \
  --architectures shifted \
  --readouts last concat \
  --seeds 0 1 2 \
  --evaluate-test

python3 -m src.analysis.plotting --results results/edge_tokens_readouts \
  --output results/edge_tokens_readouts_plots
```

Runs are saved as `shifted_last_seed0`, `shifted_concat_seed0`, etc. Training
examples, sampled index order, backbone initialization and step schedules match
for each seed; the classification head differs. This is a matched-step comparison,
not exact parameter or compute matching. Reported parameter counts and estimated
dense FLOPs include the wider head. Checkpoint selection still uses validation
accuracy, keeping the earliest tie. `comparison.json` records completed runs and
mean accuracies with sample standard deviations across seeds; without
`--evaluate-test`, it reports validation only. Plots label the readout explicitly.

Omitting `--readouts` uses `model.readout` (default `last`) and preserves the old
run directory names. Old checkpoints without a readout field load as `last`.
Resume preserves the checkpoint's readout if the config omits it and rejects an
explicit change of readout. Use a fresh run to compare heads.

Optional joint SIGReg is implemented separately in `src/training/sigreg.py`.
It regularizes the concatenated raw slot vectors across the minibatch, before
the classifier's LayerNorm, using random projections and the Epps–Pulley
statistic from [LeWorldModel](https://github.com/lucas-maes/le-wm/blob/main/module.py).
It adds no model parameters or inference operations. For example:

```yaml
training:
  regularizer:
    type: joint_sigreg
    weight: 0.01
    num_projections: 1024
    knots: 17
```

`configs/graph_random_one_hop_sigreg.yaml` provides a complete GPU example.
Omitting this mapping or setting its weight to zero preserves the original
training path. The regularizer uses FP32 and a separate checkpointed RNG stream.
`train_loss` remains classification cross entropy; `regularizer_loss` records the
unweighted statistic and `total_train_loss` records the optimized sum. Dense
FLOP estimates include the random projection, but exclude its trigonometric
operations and reductions. Gaussian matching encourages statistical diversity;
use validation and slot ablations to check whether that diversity helps.

`PerExampleSIGReg` in the same module instead treats the added slot vectors
**within each example** as samples from N(0, I). It projects width-dimensional
vectors, computes the characteristic-function discrepancy over slots, scales
by the slot count, and averages over examples and projections. It never pools
examples or concatenates slots. Use `type: per_example_sigreg` with the same
`weight`, `num_projections`, and `knots` options. At least two readout slots are
required; a batch size of one is supported. With six slots, Gaussian matching
is a soft penalty and does not guarantee useful or independent information.

`python3 train.py` now defaults to
`configs/graph_exact_distance_per_example_sigreg.yaml`, with output in
`results/graph_exact_distance_per_example_sigreg`. This uses the latest
experiment's width-32 reference settings: 12 layers, six added slots starting
after layer 6, one-hop exact-distance data, learning rate 0.001, seed 0,
10,000 steps, and regularizer weight 0.03. Only the regularizer changes from
joint to per-example matching. Existing sweep configs retain joint SIGReg.
For a quick CPU check, pass `--config configs/smoke.yaml --output results/smoke`.

To start both heads from the same last-slot function, set
`model.readout_init: last_slot` (default: `random`). This initializes concatenation
as `[0, ..., 0, W_last]` with the last-slot head's bias and initialization scale.
It preserves the random-number state consumed by the standard head, including
the starting point for dropout. Initial logits and raw backbone gradients agree
up to floating-point rounding. The trainer then clips the global gradient norm:
extra head gradients can change the clipping factor, so gradients passed to the
optimizer need not match even on the first step. Earlier-slot weights receive
gradients and can learn immediately, so subsequent trajectories can diverge.

```bash
python3 benchmark.py compare \
  --config configs/phase1_edge_tokens_matched_readout.yaml \
  --output results/edge_tokens_readouts_matched_init \
  --architectures shifted --readouts last concat --seeds 0 1 2 \
  --evaluate-test
```

This config keeps the edge-token benchmark and 1,500-step training schedule.
Existing checkpoints without `readout_init` retain `random` initialization
metadata. Resume inherits the saved initialization setting when it is omitted.

Audit the first five warmup steps, including global clipping and AdamW:

```bash
python3 -m src.analysis.readout_audit --device cuda \
  --output results/readout_path_audit.json
```

This compares trainable concatenation with a diagnostic control holding earlier
head slices at zero. It reports differences before and after clipping and after
optimizer updates. It does not modify the training policy or saved checkpoints.

Readouts are the final input token for causal, final appended scratchpad for
scratchpad, final rightmost state for SCT, and an appended dedicated readout token
for bidirectional. Bidirectional uses unrestricted attention among valid slots.
Input PAD tokens have ID 0 and appear only on the left. PAD keys are masked;
padding states are zeroed after each block. Appended workspace/readout positions
are valid. Scratchpad baseline length is `N + scratchpad_tokens`; bidirectional
length is `N + 1`.

`model.position` supports `none` and `rope`. RoPE rotates Q/K using **current
computational slots** at every block. A state originating at token index j moves
left as it survives shifts; its original index is not its RoPE slot. Original
identities are explicit vertex/variable/key IDs. Arithmetic serialization keeps
digit order, and a query token explicitly names an original digit column counted
from the least significant digit. No absolute position embeddings are repeatedly
added to transformed states.

The perturbation diagnostic records axes `[block, original_token, current_slot]`:

```bash
python3 -m src.analysis.information_flow --architecture causal \
  --output results/information_flow_causal.json
python3 -m src.analysis.information_flow --architecture shifted \
  --output results/information_flow_shifted.json
```

It also writes PNG dependency plots. At initialization, a perturbation of original
slot j can first affect slot `max(0, j - block_index)` after that SCT block (zero
based, unit shifts). With copy insertion, the appended state already inherits
the preceding rightmost output; learned insertion starts from an input-free parameter.
This diagnostic demonstrates a computational path, not retained information or
successful reasoning. Representation probes are a future experiment.

### Graph input and training diagnostics

Optional PyTorch compilation can be enabled with
`training.compile_mode: reduce-overhead`. The trainer compiles each Transformer
block in place with `torch.compile`/`Module.compile`, retaining eager input
validation, staircase transitions, SIGReg's checkpointed RNG, and normal
checkpoint keys. Checkpoint evaluation uses the same setting. Compilation has
an initial startup cost and can change floating-point rounding; use the same
setting for all variants in a fresh comparison. Omitting the option retains
eager execution. The harder-dataset configs enable compilation; historical
experiment configs are unchanged. CUDA benchmarks and checkpoint/resume checks:
`results/training_speed_20261101/COMPILE_REPORT.md`.

For a harder exact-distance task, use
`configs/graph_exact_distance_harder_one_hop.yaml`. It uses random 12-node,
24-edge directed graphs with `negative_mode: reachable_wrong_hop`: YES targets
have shortest distance k, while NO targets are reachable at another positive
distance and have matched incoming/outgoing degrees. Both labels share a graph
and source. For k > 1, direct edges are excluded from both labels. The requested
distance is fixed per dataset; this mode rejects mixed-hop configs because the
input does not encode a hop instruction. It measures shortest distance, not
unrestricted reachability or existence of an arbitrary length-k walk.
The two-hop counterpart is configured separately. Historical configs default to
`negative_mode: unreachable` and retain their original data.

The harder comparison includes standard, standard + SIGReg, and staircase
concat + joint SIGReg at widths 16/32 and three seeds. All staircase added
vectors are regularized. Dataset audits and the full protocol are recorded in
`results/graph_exact_distance_harder_20261101/PROTOCOL.md`. This removes the
identified component shortcut; it does not establish absence of every shortcut
or assume a staircase advantage.

The original configs keep the original flat vertex-token encoding and fixed
training examples. New graph options are explicit and default to false, so
existing checkpoints and configurations retain their behavior:

- `training_augmentation`: resample valid positive/negative queries and shuffle
  edges each time a training graph is sampled. Graph identities and per-index
  label/hop strata remain fixed. Endpoint degrees match conditionally across
  labels. No vertex relabeling is performed, since that could map training
  graphs into held-out graph IDs. Validation/test examples stay fixed. Sampling
  is deterministic across architectures and exact checkpoint resumption.
- `edge_tokens`: encode each edge `(u,v)` as a token ID `2 + u*n_vertices + v`.
  The query is `QUERY` followed by a token representing its endpoint pair.
  The model sums independent source-vertex and destination-vertex embeddings;
  there is no independently learned lookup vector for each pair. With N edges,
  this encoding requires `N+2` sequence positions. All architectures use the
  same factorized input embedding within this experiment.
- `query_tag`: with edge tokens, give graph edges and the query different token
  type embeddings while sharing their endpoint factors. The tag identifies the
  question for all architectures; it does not depend on the answer. It does not
  add input information to fresh SCT scratchpads. The original `QUERY` marker
  is also retained.
- `edge_markers`: an alternative vertex-token encoding `EDGE source destination`.
  This requires `3*N+3` positions and cannot be combined with `edge_tokens`.
- `typed_vertices`: another vertex-token variant with shared vertex embeddings
  plus source/destination role embeddings. It cannot be combined with edge tokens.

The latter two variants and reduced two-edge controls are exploratory diagnostics,
not established fixes. See the diagnostic note for observed outcomes. Tuple
encoding changes sequence length and input representation; do not mix its results
with the original flat encoding when claiming equal-compute improvements.

Training now prints `train_loss`, `train_acc`, `val_loss`, `val_acc`, and
`best_val`. Training accuracy is accumulated over the actual training batches
in the logging interval. Test evaluation prints overall accuracy and hop strata.
Evaluation JSON also includes per-label accuracies, prediction counts, and a
confusion matrix (rows = true labels, columns = predicted labels), which expose
constant predictions at the chance rate. Plotting additionally writes `loss.png`
and `training_accuracy.png` when the corresponding data is available.

### Larger copy-based comparison

```bash
python3 benchmark.py compare \
  --config configs/phase1_edge_tokens_large.yaml \
  --output results/edge_tokens_copy_large \
  --architectures causal shifted --seeds 0 1 2 --evaluate-test
```

This CUDA configuration uses 8,192 base training examples on 4,096 graphs,
1,024 validation examples, 2,048 test examples, and 6,000 training steps per
architecture/seed. It retains width 64, four blocks, batch size 32, augmented
queries/edge ordering, factorized edge tokens, and one-hop queries. SCT explicitly
uses `shift_init: copy`. Best checkpoints are selected by validation accuracy.
The graph size increases from 8 to 12 vertices/edges (14 input slots), since the
original two-four-cycle family has too few distinct graphs for the larger splits.
This changes graph size as well as data and training budgets; compare architectures
within this setting rather than attributing differences from the smaller run
solely to additional training or data. This remains a restricted one-hop task.

## Benchmark families

### Tiny Shakespeare language modeling pilot

`src.training.tiny_shakespeare` compares the regular causal transformer,
staircase concat, and staircase concat with per-example SIGReg on real text.
It preserves the existing sequence readouts: each 128-character context predicts
one following character. This is **not** dense all-position GPT training, and its
throughput should not be compared directly with that protocol. All variants see
the same sampled windows and use matched backbone initialization and last-slot
head initialization. Concat heads have more parameters, recorded per run.

Download the dataset once, then run:

```bash
mkdir -p results/data/tiny_shakespeare
curl -fL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt \
  -o results/data/tiny_shakespeare/input.txt
python3 -u -m src.training.tiny_shakespeare \
  --output results/tiny_shakespeare_pilot --detach
# Small pipeline check without GPU:
python3 -m src.training.tiny_shakespeare \
  --output results/tiny_shakespeare_smoke --device cpu --smoke
```

The default is a single-seed GPU BF16 pilot, width 64, four layers, dropout 0.1,
batch 128, 5,000 updates per variant. Raw text is split contiguously 90/5/5
before windowing. A vocabulary built from training text reserves ID 0 for
padding; the prediction head contains only actual characters. Validation NLL,
bits per character, perplexity and accuracy use the same 4,096 sampled windows
at every evaluation. The test section is not evaluated. Uniform and training
unigram baselines are saved separately. Single-seed results are exploratory.

Outputs include `train.log`, `REPORT.md`, `comparison.json`, per-run histories,
best-validation and resumable final checkpoints, and `sample.txt` generated
from a training prompt at temperature 0.8 using the best validation checkpoint.
Source snapshots, dataset hashes, split offsets and validation window indices
are retained. Resume an interrupted experiment with the same command plus
`--resume`; config and dataset must match. Detached launch output goes to the
separate `<output>.launch.log`; the active training log is `<output>/train.log`.
Plot completed validation histories with `python3 -m src.analysis.tiny_shakespeare
--results results/tiny_shakespeare_pilot` (PNG, SVG and exact plot data).

For dense supervision, use `--config configs/tiny_shakespeare_dense.yaml` with a
fresh output directory. `DenseLanguageModel` preserves the final-context API
used for generation and adds `dense_forward(tokens)` for training. The regular
transformer predicts at all 128 input positions using its shared output head.
Staircase has a separate LayerNorm/linear head for surviving earlier original
states, plus its existing concat head for the final target. With three shifts,
it produces 124 earlier predictions and one final prediction per window.
After S discarded slots, final state j predicts original token j+S+1; this
alignment excludes future-token leakage. The last surviving original state is
excluded from the earlier head so the final target is supervised exactly once.
Dense contexts must be unpadded and longer than the number of discarded slots.

The prediction loss is the mean over available targets, plus weighted SIGReg
on raw added slots when enabled. Both heads train the shared backbone. Head
initialization matches the regular head while preserving its RNG stream.
`train_nll` is the dense mean; `train_final_nll` isolates the final target.
Validation checkpoint selection and primary BPC always use the same final-context
target, while dense/earlier validation losses are separate diagnostics. Dense
averages cover different positions across models and are not the primary comparison.
Reports include parameter counts, targets/window and synchronized training time;
plots show BPC against updates and training seconds, including compilation but
excluding validation and sampling. This remains a matched-step pilot, not an
equal-compute experiment. The default dense config uses one seed and 5,000 updates.

### Synthetic classification tasks

- **Repeated function application:** `data.task: function_application` presents
  every row of a finite lookup table, an explicit start symbol, and an application
  count. The target is the final symbol f^k(start), not a binary reachability label.
  `configs/function_application.yaml` uses 12 symbols and counts 1/2/3, with
  9,216 training / 1,152 validation examples, balanced separately over every
  (count, answer) combination. Complete lookup tables are hash-partitioned across
  splits, independently of query and serialization. Default `single_cycle`
  tables prevent fixed points/short cycles; `permutation` and `random_function`
  families are also available. Single-cycle counts must be smaller than the
  symbol count. `training_augmentation` reshuffles rows only; no answers or
  intermediate chains are provided as input or auxiliary supervision. The token
  grammar is `TABLE (source destination)* START symbol APPLY count ANSWER`.
  Input symbol IDs and count IDs use separate ranges; output classes are symbols.
  `max_applications` fixes the count vocabulary across configurations. Each base
  example uses a distinct table; small symbol universes limit feasible split sizes.

  Run the initial normal causal / staircase concat comparison with:

  ```bash
  python3 -u -m src.training.function_application_study \
    --config configs/function_application.yaml \
    --output results/function_application_pilot --detach
  # Small CPU pipeline check:
  python3 -m src.training.function_application_study \
    --output results/function_application_smoke --device cpu --smoke
  ```

  The pilot uses width 64, four blocks, matched backbone/last-head initialization,
  no SIGReg, seed 0 and 3,000 updates per model. Final validation accuracy is
  primary, including separate accuracy for each application count; best-checkpoint
  validation is secondary. No test inference. It saves raw-token label and split
  audits, illustrative computation chains, source snapshots, checkpoints and a
  report. Its active training log is `<output>.log`, covering both models.
  Use `--resume` with the same configuration after interruption. The generic
  classifier trainer/evaluator also supports this task directly.

  `configs/function_application_regularized_30000.yaml` provides the longer
  three-variant comparison: normal, staircase, and staircase + per-example
  SIGReg (weight 0.03, 1,024 projections), 30,000 fresh updates each. Use it with
  the same study command and a new output directory. Only the regularized
  staircase receives the penalty; all three share data, initialization and the
  longer cosine schedule. The regularizer acts on raw added slot vectors.

  `configs/function_application_width_sweep.yaml` runs 18 fresh GPU trials:
  embedding widths 16/32/64, FFN widths 64/128/256, seeds 0/1/2, normal versus
  staircase + per-example SIGReg, 30,000 updates each. Use the same study command
  with this config and a new output directory. Data/depth/heads/optimizer and
  regularizer settings remain fixed. The report updates after each completed
  trial with mean/sample-SD scores by width and application count; automatic
  `width_sweep.png`/`.svg` figures and `comparison.json` summarize completed seeds.
  A final audit checks full budgets, paired sampler states and recorded sources.
  Checkpoints are saved every 1,000 steps; `--resume` continues an interrupted
  sweep with its original config and source. The worker runs all trials
  sequentially and records progress in `status.json` and `<output>.log`.
- **Graph:** fixed edge count, positive/negative query pairs on each identical
  graph. Sources are identical and target in/out degrees match exactly. Positive
  shortest paths have the requested hop count; negative queries are unreachable
  and are grouped by their paired positive hop count. Default
  `family: paired_components` creates randomly relabeled isomorphic directed
  cycles, with optional identical chords in the two components. Counts must be
  even; each component must contain more vertices than the maximum hop count.
  This is a restricted topology, and long directed paths can have alternative
  structural shortcuts. `family: random` samples general simple directed graphs
  and rejects samples without both a requested-hop positive and a degree-matched
  negative. See `configs/graph_random.yaml`. Dense graphs or impossible hops can
  exhaust the rejection budget and raise an error. `2*n_edges+3` tokens must fit.
- **Constraints:** binary equality/inequality (XOR) chains, consistent disconnected
  distractor constraints, and a proposed endpoint parity. An exact graph solver
  labels whether the relationship follows. Configure chain length, variable
  count, distractors, order, and repeated serializations.
- **Arithmetic:** carry OUT of a queried original digit column for two fixed-width
  decimal operands, including leading zeros. Labels are rejection-balanced;
  carry counts and maximum consecutive carry lengths are recorded. `n_digits`
  and digit order are configurable. Keep `max_digits` fixed (default 32) to
  reserve query IDs for longer-digit evaluation with the same vocabulary.
  Complete answer generation and controlled carry-count strata are deferred.
- **Recall:** distinct keys, independently drawn values, and an explicitly queried
  key. Configure pair count, distractors, value classes, and `query_position`
  (`-1` random; otherwise zero-based position). Keys and values use separate ID
  ranges. Classes are balanced, and permutations preserve the underlying problem.
- **Order sensitivity:** set `data.orderings > 1` for multiple serializations;
  evaluation reports prediction disagreement across equivalent problems. Graph
  order supports `random`, `path_first`, `path_last`, and `reverse_path`.
  Constraint/recall order supports `random`, `forward`, and `reverse`.

Canonical problem hashes assign disjoint train/validation/test partitions.
Graph identity excludes edge order and queries. Constraint identity excludes
the proposed answer/query; arithmetic identity uses the unordered operands;
recall identity uses the unordered key/value mapping. Split sizes refer to base
examples, and `orderings` multiplies that size. Graph sizes must be even; other
tasks require multiples of their class count. Tiny universes can exhaust the
number of unique problems; reduce split sizes or increase the universe.

All task configs use the same trainer. For example:

```bash
python3 train.py --config configs/constraints.yaml --output results/constraints
python3 train.py --config configs/arithmetic.yaml --output results/arithmetic
python3 train.py --config configs/recall.yaml --output results/recall
```

`benchmark.py evaluate --data-overrides path.yaml` changes dataset options without
editing source. Keep vocabulary/class dimensions fixed when reusing weights.
The default plotting tool reads `test.json` from each run; named interventions
such as `test_orderings.json` are separate raw analyses. Input length includes
padding: changing only padding is not evidence of longer-content reasoning.

## Measurements and reporting

Each run writes resolved YAML, hardware/parameter/dataset metadata in `run.json`,
`history.csv`, selected `best.pt`, resumable `last.pt`, and evaluation JSON plus
per-example predictions. Costs attached to a selected checkpoint distinguish its
selection step from **all compute consumed by the completed run**. Checkpoints
are ignored by git; structured results and plots remain available.

The four architectures have identical block dimensions and block parameters.
Total parameters differ slightly due to learnable workspace/readout vectors;
they are reported explicitly. This is a matched-core-parameter comparison, not
an exact-total-parameter match. Workspace activations also differ.

The FLOP model counts dense projection/MLP/attention multiply-adds (2 FLOPs each),
with backward approximated as twice forward. It excludes softmax, normalization,
GELU, embedding lookup, and optimizer work. Causal CUDA kernels may skip masked
attention work. Consequently **these are estimates**, not actual hardware FLOPs.
An optional PyTorch profiler records recognized operator FLOPs and the uncounted
operators so coverage can be inspected:

```bash
python3 -m src.analysis.profile_compute --config configs/smoke.yaml \
  --output results/compute_profile.json
```

Fused attention and backward operators may have zero reported FLOPs; the sum is
a partial operator count. Actual total hardware FLOPs remain unmeasured. GPU
training uses synchronized wall timing, CUDA event elapsed time, and peak
allocated CUDA bytes. Throughput excludes validation/checkpoint writing but
includes batch sampling, transfer, forward/backward, optimizer, and schedule.
It is cumulative training throughput. CPU GPU-time/VRAM fields are null (older
CPU history files contain zero); CPU memory is not profiled. GPU allocator peak
can include validation allocations between steps; it excludes reserved memory.

Plots show means and sample standard deviations across seeds, with source counts
in `plot_data.json`. Single points are preserved when a sweep has not been run.
The included results do not contain a transformer-depth or meaningful content-
length scaling experiment. Six plotting axes are supported; absent query-position
data produces no query-position figure. Recall runs supply that data here.

## Later experiments

Train one hop first, then initialize two-hop graph training from each model's
best one-hop validation checkpoint:

```bash
python3 -u -m src.training.hop_transfer --config configs/graph_one_to_two_hop.yaml \
  --output results/graph_one_to_two_hop
```

This compares normal causal last-slot and append-only staircase concat with
per-example SIGReg, using three matched seeds and 10,000 updates per stage.
Both use width 64 and 12 layers; staircase appends after blocks 6 through 11.
Stage two transfers all model weights, restarts AdamW and warmup/cosine, and
preserves source checkpoints. Reachable wrong-distance negatives make this an
exact shortest-distance task. The report includes held-out one-hop accuracy,
two-hop accuracy before/after fine-tuning, and one-hop retention afterward.
Graph-hash split partitioning also separates train/test across hop stages.
`status.json` tracks progress; `REPORT.md` and `summary.json` update after each
completed pair. `--steps` and `--seeds` override the default budgets.

`configs/baseline.yaml` specifies 8 blocks, width 256, 8 heads, MLP width 1024,
input length 128, AdamW, warmup/cosine, and batch size 32. It has not been trained
here. `configs/scaling.yaml` describes an opt-in depth/length/width grid:

```bash
python3 sweep.py --config configs/scaling.yaml --dry-run
# Only after a repeatable validation advantage and target-GPU profiling:
python3 sweep.py --config configs/scaling.yaml --output results/scaling
```

For length 64, fewer than 31 edges are required; the baseline graph needs 67
tokens. Configure a compatible graph (for example 24 vertices/edges) before
running that length. Scaling changes must preserve this serialization constraint.
Shared scratchpads, zero initialization, and shifts larger than one are available
through model options and tested. Append-only retained-input access is supported
through `retain_input_slots`; gated compression,
full arithmetic generation, learned probes, general random-graph training,
exact-total-parameter matching, and GPU scaling studies remain future work.
