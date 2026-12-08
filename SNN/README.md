# IMU gesture SNN architecture search

The framework searches fully connected, causal temporal-convolutional and recurrent LIF networks. Each candidate learns one set of weights from a balanced mix of compensated unfiltered, FIR and IIR input. The same checkpoint is evaluated separately on each preprocessing stream.

## Dataset and experiment boundaries

The mixed export contains a `147 × 6` signed Q12 window per mode for each original recording. `mixed_q12` has axes recording, preprocessing mode, time and IMU channel. The mode axis follows the archive's `modes` array. The exporter also retains `unfiltered_q12`, `FIR_q12` and `IIR_q12` for separate evaluation. The training median after 16× decimation is **48.741 Hz**. Channels are ordered AX, AY, AZ, GX, GY, GZ.

| Class | ID | Train | Validation |
|---|---:|---:|---:|
| Idle | 0 | 140 | 60 |
| Square | 1 | 139 | 60 |
| Triangle | 2 | 139 | 60 |
| Circle | 3 | 139 | 60 |
| Stroke | 4 | 138 | 59 |
| **Total** | | **695** | **299** |

The exporter groups by original recording identity and accepts an existing assignment manifest with `--assignments-from`. The current mixed export preserves the saved operational 70/30 assignments. The loader checks the manifest, selects training recordings using the stored split, then expands the three modes and repeats each label. Each shuffled training epoch sees 695 examples per mode, or 2,085 examples total. Each mode's validation uses the same 299 recording IDs. Train and validation share acquisition sessions, so the scores measure performance on held-out recordings within those sessions.

All three modes use the current Vivado offsets and gains. Those constants were previously fitted to the available recordings and are fixed for the search. Final testing is reserved for an independent future collection.

## Run

Use Python 3.11 or newer. Install a PyTorch build for the accelerator you intend to use, then install the remaining requirements in that environment. The project-local CPU environment used for verification is available at `.build/snn-venv` on this machine.

```bash
python -m pip install -r SNN/requirements.txt
python3 PCFiles/dataset/exportTrainingData.py
python SNN/search.py --config SNN/configs/smoke_test.yaml --device auto
python SNN/search.py --config SNN/configs/broad_search.yaml --device auto --trials 250
python SNN/search.py --config SNN/configs/broad_search.yaml --device auto --trials 250 --resume
python SNN/search.py --config SNN/configs/targeted_search.yaml --device auto
python SNN/search.py --config SNN/configs/robustness.yaml --device auto
python SNN/search.py --config SNN/configs/preprocessing.yaml --device auto
python SNN/visualize_results.py --results SNN/results/
```

Use `--device cuda` to require an accelerator. PyTorch exposes both CUDA and ROCm through this device interface. `--device auto` selects the available accelerator or CPU. The mixed experiment directories use a `-mixed` suffix.

`--trials` is the total trial budget across families. `--time-limit` sets the wall-clock budget for the current invocation in seconds. Use `--results` for a new experiment directory and `--source` to choose another completed results directory for a shortlist. Set epoch budgets, data-loader workers, CPU threads, scheduler, class weighting and gradient clipping in the YAML. `--epochs` can override the YAML budget for a new experiment. Use the same settings on resume.

The default dataset is `trainingData_mixed/dataset.npz` and the sweep uses its embedded assignments. For an export of the same recordings with an existing split, pass the saved recording assignment JSON to the exporter with `--assignments-from path/to/split.json`. A fresh export without an assignment file uses a class-stratified 70/30 recording-group split with seed 42. For an older archive, pass its dataset with `--dataset` and its matching experiment assignment file with `--splits`.

SQLite stores the Optuna trials. Each result includes its configuration, checkpoint and epoch history. Resume reruns an interrupted configuration from epoch one using its saved seed. Completed trials remain in the database, and a result saved just before an interruption can be finalized on restart. The four input files and the experiment settings are fingerprinted. A different export or search configuration needs a separate results directory. A failing trial records its exception, and a GPU out-of-memory failure releases cached allocator blocks before the next trial.

After collecting an independent test export and selecting the final checkpoint using validation, evaluate it explicitly.

```bash
python SNN/evaluate.py --checkpoint SNN/results/targeted-mixed/trials/conv-0000/best.pt --split test --holdout testData/dataset.npz --device auto
```

Use the checkpoint ID from the selected experiment. The future export must mark test recordings in its metadata and match the training channel order, calibration, filters, windowing and normalization. Evaluation rejects recording IDs already used for the experiment. `--split validation` can verify checkpoint reproduction during development. `--export-weights model.npz` also writes floating-point weights and biases, realized beta and threshold values, update times and JSON metadata for later hardware work.


## O/A/S training mixture

Prepare the datasets using [the training workflow](../PCFiles/TRAINING.md).
Then run from the repository root:

```bash
python SNN/search.py --config SNN/configs/mixture_search.yaml --device cuda
```

The loader validates source lineage and uses explicit O/A/S sampling quotas
(6/96/26 out of 128, 48 updates per epoch), independently of pool size.
Validation is original-only. Other search configurations are unchanged;
use `--dataset .build/trainingData_OAS/dataset.npz` to opt in. Do not override
the mixture split. The mixture was selected using a CNN benchmark; it is
not an independently established SNN optimum.

## Encoding and neurons

For each normalized value, use two accumulators with rates `clamp(x/c, 0, 1)` and `clamp(-x/c, 0, 1)`. The model's 12 binary inputs are ordered AX+, AX−, AY+, AY− and so on. Preprocessing mode is used only to group examples and report validation metrics. Each accumulator starts at zero at the beginning of a window. An IMU sample is held across its associated simulation steps. The encoder divides integer Q12 prefix sums by `4096 × c` and takes consecutive differences. This exactly reproduces the threshold-and-subtract accumulator for the tested integer scales without accumulating floating-point drift. A bounded cache stores encoded train and validation tensors for identical settings. The saturation metric counts source values whose absolute normalized amplitude exceeds the selected scale.

For the membrane, `u[t] = beta * v[t-1] + current[t]` and `spike[t] = (u[t] >= threshold)`. Subtractive reset sets `v[t] = u[t] - threshold * spike[t]` and zero reset sets `v[t] = u[t] * (1 - spike[t])`. Both start with zero membrane and spikes. Recurrent layers add the current from the preceding spike vector. The backward pass uses the fast-sigmoid surrogate derivative `1/(1+10*abs(u-threshold))²` and detaches the spike decision in the reset. Dropout applies only during training on the outgoing hidden spikes.

The initial beta is `exp(-dt/tau)` with `dt = 1/(NN sample rate × steps per sample)`. Learned parameters use bounded transforms with beta in (0, 1) and threshold in (0.05, 4). Causal convolutions left-pad with zero and emit at step 0, then at their configured stride. Each strided layer multiplies its LIF update interval by the accumulated stride. The reported convolutional receptive field describes the finite kernel stack. LIF and recurrent states can retain earlier input history.

The readout options use output spike count, sum/mean/final/maximum pre-reset output membrane, or a non-spiking current integrator scaled by the number of output updates. Cross-entropy uses the five resulting scores. The hidden layers remain spiking in every configuration. Optional activity regularization adds the mean hidden firing rate to the training loss. Training uses full precision, batches recordings, and keeps time loops only where state propagation requires them.

## Search and reporting

### S1 layer structure

S1 compares six predefined structures with the same mixed train and validation recordings. Each hidden layer has 32 channels and a LIF stage. Conv layers use seven temporal taps. Pointwise layers mix channels at the current time step. All six train for eight epochs with seed 42 and use two simulation steps per IMU sample, for 294 steps per window.

The saved `conv-0003` run supplies the neuron and training settings. It is also the high-capacity reference at 126,344 trainable parameters, 1,176 steps per window, 93.47% mean macro F1 and 93.03% worst-mode macro F1. S1 enforces a 50,000-parameter cap and has its own output directory.

```bash
python SNN/search.py --config SNN/configs/s1_layer_structure.yaml --device cuda
python SNN/visualize_results.py --results SNN/results/s1-layer-structure
```

The leaderboard includes the variant ID, per-pipeline scores, parameter and operation counts, spike activity and trial duration. The controlled learning-curves figure shows the mean and worst-pipeline macro F1 at each epoch for all six variants. To confirm selected structures later, copy the YAML, choose a new results directory, keep two or three variants, set `steps_per_sample: 8`, set `training.epochs` to 25–50 and `training.min_epochs` to 25, and list three training seeds. The sweep expands each selected variant across those seeds.

An interactive terminal shows sweep and epoch progress and the top five completed trials by mean validation macro F1. Redirected output contains one start and outcome line per trial.

### Broad and targeted searches

The broad configuration schedules seven small or moderate baselines, then balances Optuna trials across the three families. It defaults to 250 trials of up to 25 epochs. Fully connected widths range from 8 to 256 with constant or decreasing widths. Convolutional widths range from 8 to 128 with constant or increasing widths, kernels from 3 to 15 taps, dilation 1/2/4, stride 1/2 and an optional spiking classifier layer. Recurrent models use one or two layers from 8 to 128 neurons. The configuration includes all six rate scales, four time-step choices, seven time constants, four thresholds, both reset modes, both learnability flags, six readouts and the requested optimizer and regularization choices.

The targeted configuration starts from 20 validation-selected and Pareto-aware anchors. It tries nearby discrete values from the YAML and uses up to 75 epochs. The robustness configuration repeats eight candidates with three seeds and reports seed means, sample standard deviations and rank correlations. The optional preprocessing configuration repeats five candidates with three seeds. Each architecture and seed uses one mixed-training run and one checkpoint across FIR, IIR and compensated unfiltered validation. The compensated unfiltered export can alias during decimation.

Optuna, early stopping and the learning-rate schedule maximize the arithmetic mean of the three validation macro F1 scores. Each epoch ranks checkpoints by mean macro F1, then worst-mode macro F1, then mean loss. The leaderboard breaks ties by worst-mode macro F1 and parameter count. Selection identifies the best worst-case model and the smallest model within 0.03 of the leader on both F1 measures. Pareto comparisons consider mean and worst-case macro F1, parameter count, clock-driven operations, state memory, weight storage and spike activity.

Trial JSON records accuracy and macro F1 by mode plus their mean, minimum and population standard deviation across modes. Each mode includes loss, per-class precision/recall/F1, confusion counts, firing rates, dead neurons and idle, active and per-class spike activity. The three mode reports share the model's structural cost estimates and have separate estimates of event-driven synaptic work from measured spikes. Leaderboard CSV and figures show mode-specific results and the performance spread of selected checkpoints.

Cost figures count dense synaptic fan-in and recurrent work, estimate per-step encoder and membrane operations, and report a potential event-driven accumulation count from observed spikes. These are software estimates. State storage assumes 16-bit membranes, packed one-bit recurrent and convolution histories, and a 32-bit readout accumulator. Weight storage includes weights and biases at 8 or 16 bits. End-to-end FPGA timing, power, resource use and fixed-point accuracy require separate hardware measurements.

## Files and outputs

- `dataset.py`, `encoding.py` and `models.py` load the export, produce spikes and implement the networks.
- `train.py`, `metrics.py`, `search.py` and `results.py` train, resume and summarize experiments.
- `evaluate.py` performs explicit checkpoint evaluation and optional floating-point weight export.
- `visualize_results.py` writes PNG and SVG charts. `configs/` defines the five executable search and comparison stages.
- `results/smoke-mixed/` contains the mixed integration run.
