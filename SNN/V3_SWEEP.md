# V3 — controlled SNN ablation sweep

Add these files to the repository's existing `SNN/` directory. **Do not replace or delete `joint_search.py`, `models.py`, `encoding.py`, `dataset.py`, or your V1/V2 result folders.** Inspected repository revision: `f611af678dbdb863bd348a93a94d09eefb2a0e35`. Local V2 settings need not match the committed YAML: the new sweep reads the saved candidate configurations from your local results folder.

## Run

From the repository root, using the existing GPU environment:

```bash
.build/snn-gpu-venv/bin/python SNN/v3_smoke_test.py
```

Once V2 has completed (its `selection.json` and stage-three decision must exist), inspect the deterministic plan:

```bash
.build/snn-gpu-venv/bin/python SNN/v3_sweep.py \
  --dataset trainingData_mixed/dataset.npz \
  --baseline-results SNN/results/joint-mixed-v2 \
  --device cuda --plan-only
```

Start the sweep with the same command minus `--plan-only`:

```bash
.build/snn-gpu-venv/bin/python SNN/v3_sweep.py \
  --dataset trainingData_mixed/dataset.npz \
  --baseline-results SNN/results/joint-mixed-v2 \
  --device cuda
```

The default output is `SNN/results/joint-mixed-v3`. Use a new `--results` directory for any changed experiment. The default uses the three best completed V2 finalists. Alternatively supply `--baseline-ids joint-XXXX joint-YYYY` to choose architectures deliberately, including a compact candidate. Only integrator-based joint configurations are accepted. Each baseline is **retrained from scratch**, not fine-tuned. No architecture is randomly generated. Seeds can be expanded from `[42]` to `[42, 43, 44]` for replication; do not treat same-seed comparisons as confidence intervals.

Ctrl+C stops the sweep; append `--resume` to the exact command to resume. The latest committed epoch includes model, optimizer and scheduler state. The saved plan is authoritative on resume. The config, dataset and code fingerprints must match. Do not edit them mid-run.

## What is compared?

For each selected parent, the YAML enumerates baseline and 14 named variants. All unrelated settings are inherited from its saved configuration (architecture, initial threshold, training parameters, etc.). Duplicate variants and over-40k variants are skipped; baseline over the cap is an error. Each candidate is separately trained and evaluated with the same recording split, and validation is always FIR/IIR/unfiltered individually. No test split is accessed by the sweep. If the dataset export includes an existing O/A/S mixture, the repository's source-balanced sampler and epoch budget are retained; this package does not generate augmentation or synthetic data. By default the parent export fingerprints must match. `--allow-dataset-change` explicitly authorizes a new export, with all baselines retrained; do not compare such scores directly with the old parent scores.

| Variant | Modification |
|---|---|
| baseline | Existing accumulator input, integrator and original LIF parameters |
| direct_2 | Signed Q12/4096, six channels, repeated over two steps per sample |
| direct_1 | Signed Q12/4096, six channels, one step per sample |
| surrogate_2 / 5 / 25 | Fast-sigmoid surrogate slope 2 / 5 / 25 vs. 10 |
| decay_per_layer / per_neuron | Learnable beta scalar or independent beta per LIF neuron |
| threshold_per_neuron | Independent learnable threshold per LIF neuron |
| both_per_neuron | Independent learnable beta and threshold |
| leaky_readout | Per-class learned exponential temporal weighting, normalized by weight sum |
| recurrent_readout_8 / 16 / 32 | Extra recurrent LIF layer, followed by linear + mean drive |
| batch_norm | Conventional channel-wise BN before each physical hidden LIF |

Direct input uses normalized **signed** values, not the Q12 integer magnitude, and leaves subsequent communication binary. The rate scale is irrelevant in direct mode. Direct_1 recalculates physical LIF decay for the changed step duration, but also changes temporal convolution receptive field in milliseconds and the number of integration opportunities. Direct_2 is a closer comparison, not a pure parameter-matched encoder ablation: input channel count and first-layer weight count change. Compare operations and learned constants in addition to F1. The recurrent LIF readout learns order-dependent state, not literal temporal partitions; its final classifier averages recurrent spikes via linear drive. The leaky integrator is intentionally simpler and gives more/less weight to recent evidence depending on its learned coefficient. Per-neuron beta is constrained by sigmoid to (0,1); the threshold is constrained to (0.05,4). Initial values inherit the parent unless changed. BN uses training batch/time statistics but fixed running statistics at inference; inference is causal. BN folding is supported in float; quantized FPGA equivalence needs separate verification.

## Screening and interpretation

Default: seven epochs for all; **top 20 with best stage-one mean F1 > 0.80** proceed to 15 cumulative epochs; top 12 proceed to 25 cumulative epochs. Each stage's score uses its best epoch within that stage. Later stages continue from the last checkpoint, not from the best. This is a staged search, not a full equal-budget ablation after stage one. Compare all variants fairly using `stage1_leaderboard.csv`. To evaluate all variants for an equal longer budget without pruning, set `stages.epochs: [15]` (or `[25]`) before starting a new output directory. Confirm promising variants using multiple seeds; combine winners in a later controlled experiment. 45 candidates maximum by default (3 x 15), fewer if duplicate or capped. Residuals and new augmentation are intentionally excluded.

## Outputs

- `experiment.json`: frozen plan, config, dataset audit and code fingerprints
- `stage1_leaderboard.csv`, etc.: F1 by pipeline, parameter counts, spike counts and theoretical costs
- `stageN_failures.json`: explicit failed candidate records
- `decisions.json`, `selection.json`, `leaderboard.csv`: promotions and finalists
- `trials/v3-XXXX/config.json`, `history.json`, `stageN.json`, `latest.pt`, `stageN_best.pt`, `best.pt`

The V3 runner prints progress and produces CSV/JSON; it deliberately does not use the V2 dashboard or checkpoint format (old `evaluate.py` is not compatible). Cost estimates separate dense multi-bit MACs from binary-gated weight slots, include fused separable pointwise costs, and are not measured FPGA performance. Binary slots are worst-case opportunities, not actual event counts. Direct input is not reported as spikes. Hidden spike activity and dead neurons are available per validation mode in histories. Per-neuron constants are saved in checkpoints. BN costs assume folding at deployment; its trainable parameters count toward the cap. No FPGA exporter or quantized streaming implementation is included.

To inspect a trained V3 checkpoint:

```bash
.build/snn-gpu-venv/bin/python SNN/v3_evaluate.py \
  --checkpoint SNN/results/joint-mixed-v3/trials/v3-0000/best.pt \
  --dataset trainingData_mixed/dataset.npz --device cuda
```

For a BN model add `--fold-bn-output /path/to/new-folded.pt` to save a fused float checkpoint and report its validation F1. Never overwrite the training checkpoint. The evaluator validates the same export fingerprints; a separately collected independent test export needs its own preprocessing compatibility audit before use.

## Verification

Local CPU smoke tests passed for model variants, finite gradients, causal inference prefixes, BN folding, accumulator/direct training, checkpoint resume equivalence and stage continuation on synthetic data. The local harness used the exact inspected accumulator encoding function; the real repository and CUDA/data export were not mounted. The included test also checks initialization and inference parity with the repository's legacy `models.py` when available. Run it on your machine before the sweep; real CUDA throughput and accuracy are not verified here.
