# Joint staged SNN search

Based on repository commit `a0679b884bad551527479b3094c9038da71c8f91` (Sweep start).

## Install

From the repository root, copy/merge the supplied `SNN/` directory. Replace `models.py` and `metrics.py`. Add `joint_search.py`, `staged_train.py`, `joint_dashboard.py`, `test_joint.py`, `configs/joint_search.yaml`, and this guide. Do not remove the other existing files. The original `search.py`, `train.py`, `dataset.py`, `encoding.py`, `evaluate.py`, `results.py`, and `requirements.txt` remain unchanged. No new Python dependencies are required beyond the current environment.

## Run

Use your existing CUDA-enabled Python environment from the repository root. First run the synthetic CPU smoke test:

```bash
.build/snn-gpu-venv/bin/python SNN/test_joint.py
```

Then run a small real-data integration pilot (separate output directory):

```bash
.build/snn-gpu-venv/bin/python SNN/joint_search.py \
  --dataset trainingData_mixed/dataset.npz \
  --splits SNN/configs/recordings_70_30.json \
  --device cuda --trials 6 --results SNN/results/joint-pilot
```

Use the exact same split manifest as the earlier runs for comparable results. If the previous run did not use an override, omit `--splits`. Do not regenerate the split to resume a run. The Dataset class validates the manifest against the export.

Full run (500 candidates by default):

```bash
.build/snn-gpu-venv/bin/python SNN/joint_search.py \
  --dataset trainingData_mixed/dataset.npz \
  --splits SNN/configs/recordings_70_30.json \
  --device cuda
```

Stop with Ctrl+C and append `--resume` to the **same command**, including `--trials` and `--results` if overridden. Each completed epoch is committed in `latest.pt`; an interrupted epoch is rerun. Do not change the YAML or dataset/splits when resuming. Use a new `--results` directory for a changed search definition. Keep the results directory on a filesystem that supports atomic rename. The dashboard starts a local HTTP server on 127.0.0.1:8765 and attempts to open your browser. Use `--port 8766` if needed or `--no-ui` for headless training. To reopen a saved dashboard after training:

```bash
.build/snn-gpu-venv/bin/python SNN/joint_dashboard.py --results SNN/results/joint-mixed
```

## Algorithm

The complete unique candidate plan is generated deterministically before training. It is a stratified random joint search, not an exhaustive Cartesian grid or an adaptive Optuna/TPE search. A few known or promising configurations are included first; the rest vary architecture, encoder, neuron parameters and training parameters together. Candidates outside 500–50,000 actual trainable parameters are rejected before training. The YAML contains all sampled ranges. FC and pointwise are identical per-timestep Linear+LIF in this implementation, so the default grid samples this transform only once under the `pointwise` name. The model also accepts `fc` explicitly.

- Stage 1: five epochs for each candidate; promote best within-stage validation mean macro F1 >= 0.75.
- Stage 2: ten further epochs for each survivor; rank best validation macro F1 within epochs 6–15, then worst-mode F1, then fewer parameters, then trial ID; retain at most 20.
- Stage 3: fifteen further epochs, rank best within epochs 16–30. If fewer than 20 survive, use all survivors. If none pass, produce valid empty final outputs.

All promotions occur at a cohort barrier. Survivors resume the last epoch, not the best epoch; weights, Adam/AdamW state and scheduler state are preserved. Each epoch uses a deterministic seed and shuffle. The current stage's best checkpoint is exported separately. The five-epoch gate deliberately favors rapid learners; potentially useful late learners can be missed. The known S1-A result was measured after eight epochs, so it is not guaranteed to pass the five-epoch gate.

Joint layer block types: `conv` (causal dense temporal convolution), `pointwise` / `fc` (linear per time step), `depthwise` (groups=incoming; output width=incoming*multiplier), `separable` (depthwise -> pointwise -> LIF), `separable_spike` (depthwise -> LIF -> pointwise -> LIF), `recurrent` (linear -> recurrent LIF). One to three blocks may include more than three physical LIF stages if separable_spike is selected. Each temporal block can specify independent kernel/dilation/stride, and each block can specify optional threshold and time constant overrides. For a separable_spike block the override applies to both LIF stages. Output readout preserves existing semantics including integrator (mean output drive, no output LIF).

## Output

- `experiment.json`: frozen candidate plan and data fingerprints.
- `decisions.json`: promoted IDs by stage.
- `dashboard.json`: latest progress state, including validation curves and top 5.
- `trials.csv`: latest results per candidate, updated at stage boundaries and normal interruption; each stage's leaderboard CSV updates per trial.
- `stage1_leaderboard.csv`, `stage2_leaderboard.csv`, `stage3_leaderboard.csv`: ranked results for each stage.
- `leaderboard.csv`: stage-three finalists only.
- `pareto_front.csv`: nondominated finalists on mean/worst F1, parameter count, estimated clock-driven operations and estimated state/weight memory.
- `selection.json`: finalist and Pareto IDs.
- `trials/joint-XXXX/`: config, full history, stage results, latest training checkpoint and stage-specific best checkpoints; `best.pt` is the latest completed stage's best checkpoint, loadable using the existing `evaluate.py`.

Only train and validation splits are accessed. Independent holdout evaluation remains separate using the existing evaluate.py command. Validation is repeatedly used to select models, so do not treat it as an unbiased final test. Old search and old checkpoint layouts are preserved; the new `family: joint` config is meant for `joint_search.py`, not the original Optuna targeted/robustness search or visualization script. Use new dashboard/CSV outputs for these results.

The cost model includes actual grouped and separable weights. Fused separable pointwise processing operates on nonbinary intermediate activations and is counted separately as dense MACs; the binary event accumulation count does not include that portion. All operation/memory figures are theoretical estimates, not actual FPGA utilization, latency or power.

## Verification and limitations

Python syntax checks, synthetic CPU block/gradient/parameter/event tests, checkpoint resume equivalence (weights, optimizer and scheduler), cohort promotion, all-rejected handling, and local HTTP endpoints passed in a local test harness using implementations of the inspected repository helper interfaces. JavaScript syntax checked. The container could not retrieve the complete repository into its filesystem or access the actual CUDA hardware/data export; run the included smoke test with the real repository before starting the full sweep. Browser live rendering over localhost was blocked by the test environment's browser policy. The 500-candidate sweep can take hours; five epochs is a budget per configuration, not a time guarantee. Validation activity and atomic checkpointing add overhead. Current progress is refreshed after each epoch, and the total epoch budget is an upper bound until promotion counts are known.
