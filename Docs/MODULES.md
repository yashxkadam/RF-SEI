# SEI Project and Module Guide

This is the shared, continuously maintained guide to the SEI project. It is written for developers and AI agents who have no prior project context.

Keep this as one growing file. When a module is added or its public behavior changes, update its section in the same change. Describe behavior and important design decisions; do not copy implementation line by line.

## Project in one sentence

SEI turns recorded radio I/Q samples into safe, repeatable inputs for identifying the physical transmitter that produced them.

## Basic terms

| Term | Meaning |
| --- | --- |
| I/Q sample | Two numbers describing one instant of a radio signal. `I` is the in-phase value and `Q` is the quadrature value. |
| Capture | One labeled, continuous range of I/Q samples. A capture may occupy a whole file or part of a shared file. |
| Emitter | The physical transmitter to identify. Its ID is the training label. |
| Window | A fixed-length slice taken from a capture. Models consume its `[2, L]` I/Q tensor. |
| Split | The training, validation, or test portion of the data. |
| Split group | Captures that must always stay together, such as every transmission from one physical burst or recording session. |
| Corpus | The validated collection of capture descriptions before it is split into windows. |
| Power normalization | Rescaling a window so signal amplitude differences do not dominate learning. |
| Embedding | A unit-length 38-value vector produced from one I/Q window. It summarizes the learned RF fingerprint. |
| Prototype | A unit-length representative embedding for one known physical emitter. |
| Base emitter | An emitter used to train the encoder and the temporary cosine classifier. |
| Enrolled emitter | An emitter added later from one or more labeled support windows without retraining the encoder. |
| Open-set identification | Choosing a known emitter when its prototype is close enough, otherwise rejecting the signal as unknown. |

## Module map

| Module | Purpose | Status |
| --- | --- | --- |
| `sei.signals` | Index, validate, split, lazily decode, window, normalize, and inspect labeled I/Q recordings. | Implemented |
| `sei.model` | Train RF-fingerprint embeddings, maintain emitter prototypes, enroll new emitters, and perform open-set identification. | Implemented |
| `sei.store` | Persist versioned model state, physical emitters, enrollment history, and known or unknown observations in SQLite. | Implemented |
| `sei.experiments` | Plan and run reproducible base, incremental, and open-set evaluations, then emit lightweight research artifacts. | Implemented |

Add future modules to this table and give each one a full section below. Do not document unfinished modules as if they exist.

---

## `sei.signals`

### Purpose

The signals module is the boundary between stored radio recordings and later machine-learning code. A caller provides descriptions of labeled captures. The module validates them, separates complete leakage groups into train/validation/test splits, and returns fixed-size PyTorch I/Q tensors only when requested.

It deliberately separates two concerns:

- A dataset loader understands one dataset's folders, filenames, and metadata format.
- The generic signals pipeline understands capture records, binary I/Q encodings, safe splits, windows, and normalization.

This means a new SigMF or raw-IQ dataset needs a small loader that produces `CaptureRecord` values. The splitting and decoding pipeline does not need dataset-specific filename rules or JSON keys.

### Inputs

The generic input is one or more `CaptureRecord` objects. Each record contains:

| Field | Meaning |
| --- | --- |
| `capture_id` | Stable unique name for the logical capture. It should not depend on where the dataset is installed. |
| `capture_path` | Path to the binary payload containing the I/Q values. |
| `emitter_id` | Physical-transmitter label. |
| `split_group_id` | Non-empty tuple identifying the indivisible recording group. Every record with this ID stays in one split. |
| `sample_count` | Number of complex I/Q samples in the capture. |
| `sample_rate` | Samples per second, in Hz. |
| `center_frequency` | Tuned radio frequency in Hz, or `None` when unknown. |
| `encoding` | Binary component type, I/Q order, optional zero point, and scale. |
| `source_sample_start` | First complex sample of this capture inside the payload. This allows several captures to share one file. |
| `metadata` | Dataset-specific facts that must be preserved but are not needed by the generic pipeline. |

`IQEncoding` describes ordinary interleaved scalar I/Q files:

- `component_dtype`: NumPy dtype including byte order, such as `<f2`, `<f4`, or `<i2`.
- `component_order`: `IQ` when I comes first, or `QI` when Q comes first.
- `zero_point`: value subtracted before scaling; defaults to `0.0` and supports formats such as unsigned 8-bit I/Q.
- `scale`: multiplier applied after zero-point removal; defaults to `1.0`.

The current GENESYS dataset is loaded with:

```python
from sei.signals import load_genesys_hovering

corpus = load_genesys_hovering("data/hovering/UAV-Sigmf-float16")
```

A different raw-IQ or SigMF loader can construct records directly:

```python
from sei.signals import CaptureRecord, IQEncoding, SignalCorpus

record = CaptureRecord(
    capture_id="device-a/session-1/capture-1",
    capture_path="data/device-a.raw",
    emitter_id="device-a",
    split_group_id=("device-a", "session-1"),
    sample_count=100_000,
    sample_rate=10_000_000,
    center_frequency=None,
    encoding=IQEncoding(component_dtype="<f4", component_order="IQ"),
    metadata={"format": "raw-iq"},
)
corpus = SignalCorpus([record])
```

Raw IQ is not self-describing. Its loader or manifest must supply dtype, byte order, I/Q order, sample rate, label, and split group. These values must not be guessed from arbitrary filenames.

### Outputs

Call `SignalCorpus.split(...)` to receive `SignalSplits` with three `WindowDataset` objects:

```python
splits = corpus.split(
    window_length=4096,
    stride=2048,
    ratios=(0.70, 0.15, 0.15),
    seed=2026,
    normalization="unit_power",
)

window = splits.train[0]
```

Each `SignalWindow` contains:

| Value | Meaning |
| --- | --- |
| `iq` | Contiguous `torch.float32` tensor shaped `[2, L]`. Channel 0 is I; channel 1 is Q. |
| `label` / `emitter_id` | Physical-emitter label from the capture record. |
| `capture` | Complete original `CaptureRecord`. |
| `metadata` | Preserved dataset-specific metadata. |
| `window_range` | Half-open `[start, stop)` range relative to the logical capture. |
| `source_range` | `(path, start, stop)` range relative to the underlying payload. |

`WindowDataset` also exposes `capture_ids`, `capture_paths`, and `split_group_ids` so split membership can be audited without decoding signal data.

For normal PyTorch batching, pass `collate_signal_windows` to `DataLoader`. It returns a `SignalBatch` with a stacked `[B, 2, L]` tensor plus each row's capture and window range:

```python
from torch.utils.data import DataLoader
from sei.signals import collate_signal_windows

loader = DataLoader(
    splits.train,
    batch_size=64,
    num_workers=2,
    collate_fn=collate_signal_windows,
)
batch = next(iter(loader))
```

### Processing flow

1. A dataset loader reads metadata and creates normalized `CaptureRecord` values.
2. `SignalCorpus` validates record identities, payload bounds, labels, groups, and source ranges.
3. `split()` assigns complete split groups to train, validation, or test before any windows are created.
4. Each split builds a compact cumulative window index. It stores one count per capture, not one object per possible window.
5. `dataset[index]` finds the capture and sample range with binary search.
6. Only that requested range is memory-mapped from disk.
7. Components are reordered if needed, zero-point corrected, scaled, and copied into an owned float32 `[2, L]` tensor.
8. The memory map is closed immediately.
9. Optional power normalization is applied and the tensor plus provenance is returned.

The full multi-gigabyte dataset is never loaded into memory.

### Window rules

- `window_length` and `stride` are positive complex-sample counts.
- Only complete windows are returned.
- A final partial window is dropped; it is never padded silently.
- A capture shorter than `window_length` contributes zero windows.
- Splitting fails if a requested split would have no usable window for any emitter.
- Negative dataset indices work like normal Python indexing.
- Windows are created only after groups are assigned. `window_length` may affect assignment when needed to reserve one usable group per emitter in every requested split; stride and normalization never affect capture membership.

### Power normalization

Two modes are supported:

- `none`: preserve decoded amplitudes, apart from encoding zero-point correction and scale.
- `unit_power`: divide each window by the square root of `mean(I² + Q²)` so its average complex-sample power is one.

An all-zero window remains zero. Normalization is peak-scaled internally so very large or very small finite float32 signals remain stable. Non-finite values such as NaN or infinity raise `SignalValidationError` when their window is accessed.

### Leakage-safe splitting

Leakage happens when closely related signal data appears in both training and evaluation. Scores then look better than real performance.

The module prevents this as follows:

- Captures are grouped by the explicit `split_group_id` before windowing.
- A group must contain only one emitter label.
- A group is assigned whole; none of its captures or windows can enter another split.
- Overlapping ranges in a shared payload must use the same split group. Conflicting overlaps are rejected even when different paths are hard links to the same file.
- Groups are balanced separately for each emitter so every requested non-empty split contains a usable window for that emitter.
- Balance targets use the number of source samples, which handles groups with very different durations better than counting groups alone.
- Small per-emitter group sets receive bounded deterministic refinement when an exact weighted target is reachable; otherwise ratios remain best-effort targets because groups cannot be divided.
- Assignment is deterministic. Large groups are considered first, and SHA-256-based ordering resolves seeded ties without relying on Python's changing hash order.

If an emitter has too few total groups or too few groups long enough for the requested window in order to cover every non-empty split, splitting fails clearly instead of weakening the leakage rule.

### Generic validation

`SignalCorpus` rejects:

- Empty corpora or non-`CaptureRecord` inputs.
- Duplicate `capture_id` values.
- Missing or inaccessible payload files.
- Invalid sample counts, rates, frequencies, encodings, offsets, labels, or group IDs.
- Capture ranges extending past the payload size.
- One split group containing multiple emitter labels.
- Overlapping source ranges assigned to different split groups.
- Invalid ratios, seeds, window sizes, strides, or normalization modes.

Failures use `SignalValidationError` and include the affected path or value whenever possible.

### Current GENESYS loader

`load_genesys_hovering(root)` is the concrete loader for `data/hovering/UAV-Sigmf-float16`.

The local dataset contains paired files named like:

```text
uav3_12ft_burst2_14.bin
uav3_12ft_burst2_14.json
```

The four filename fields are UAV, distance, burst, and transmission number. The loader:

- Requires every `.json` to have one `.bin`, and every `.bin` to have one `.json`.
- Parses and validates every metadata document in deterministic filename order.
- Accepts the dataset's custom object-shaped SigMF-like JSON, not generic canonical SigMF metadata.
- Requires `core:datatype == "cf16_le"`.
- Requires metadata UAV, distance, and transmission to match the filename.
- Requires both metadata sample-start fields to agree and equal zero.
- Uses `core:device_id_genesys_lab` as `emitter_id` and therefore as the training label.
- Uses `(uav, distance, burst)` as `split_group_id`.
- Verifies the UAV-to-emitter mapping is one-to-one.
- Verifies exact size: `file_size == sample_count * 4`, because every complex sample contains two two-byte float16 components.
- Preserves UAV, distance, burst, transmission number, protocol, receiver, GENESYS device ID, and metadata path inside `CaptureRecord.metadata`.

Observed local data facts:

- 13,893 valid JSON/binary pairs and seven physical DJI M100 emitters.
- 10,000,000 samples per second.
- 1,286,440,438 total complex samples in 5,145,761,752 binary bytes.
- Sample counts range from 20,001 to 214,992 per transmission.
- 105 present `(UAV, distance, burst)` groups. Seven nominal groups are absent, and a few present groups are unusually small.
- Physical labels are `m1001`, `m1005`, `m1007`, `m1008`, `m1009`, `m10010`, and `m10011`.

The collection is described at <https://genesys-lab.org/hovering-uavs>.

### Inspection command

The installed command prints metadata and creates three plots: I/Q waveform, magnitude, and FFT spectrum.

```bash
uv run sei-signals inspect \
  data/hovering/UAV-Sigmf-float16/uav1_12ft_burst1_1.bin \
  --start 0 \
  --length 4096 \
  --normalization unit_power \
  --output inspection.png
```

The capture argument may be a `.bin` path, matching `.json` path, or extensionless stem. Inspection length is capped at 1,000,000 complex samples to prevent accidental FFT memory exhaustion. Invalid ranges are rejected before dataset indexing. Without `--output`, Matplotlib opens the figure interactively. With `--output`, a headless backend is used and the image is saved.

The current command resolves captures through the GENESYS loader. Plotting operates on the generic `SignalWindow`; a future dataset command only needs to supply a record through its own loader.

### Signals-related files

| File | Responsibility |
| --- | --- |
| `sei/__init__.py` | Marks `sei` as the root Python package. |
| `sei/signals/__init__.py` | Generic public API and deep implementation for records, encodings, validation, splitting, lazy window indexing, decoding, and normalization. |
| `sei/signals/_genesys.py` | GENESYS-only folder indexing, filename parsing, JSON validation, physical-label extraction, and exact binary-size checks. |
| `sei/signals/__main__.py` | `sei-signals inspect` argument parsing, metadata output, and I/Q, magnitude, and spectrum plots. |
| `tests/test_signals.py` | Public-behavior tests using small temporary captures; no test mutates the real dataset. |
| `pyproject.toml` | Python version, runtime/test dependencies, package build settings, pytest settings, and console command registration. |
| `uv.lock` | Exact resolved dependency versions for repeatable environments. |

### Test coverage

The signals tests cover:

- GENESYS metadata parsing and preservation.
- Exact little-endian float16 I/Q order.
- Generic float32 raw-IQ decoding with a nonzero source offset.
- QI-ordered integer components and encoding scale.
- Missing pairs, invalid JSON fields, wrong datatype, identity mismatches, and wrong binary sizes.
- Window shapes, strides, half-open ranges, short captures, and capture boundaries.
- Unit-power normalization for zero, very large, and very small signals.
- Deterministic grouped splits and uneven group balancing.
- No shared capture IDs, split groups, or source ranges across splits.
- Rejection of conflicting overlapping ranges, including hard-linked path aliases.
- Direct dataset configuration validation and empty-emitter-window rejection.
- PyTorch collation with single-process and worker-process loading.
- Invalid UTF-8 and oversized JSON numeric values.
- Installed CLI metadata and plot generation.

Run them with:

```bash
uv run pytest -q
```

### Adding another dataset format

Do not add its filename or metadata rules to the generic core.

1. Read the new dataset's files or manifest in a focused loader.
2. Validate facts only that the loader truly knows.
3. Map its binary representation to `IQEncoding`.
4. Create one `CaptureRecord` per logical capture.
5. Choose a stable `capture_id` and a conservative `split_group_id` that prevents related recordings from crossing splits.
6. Put format-specific fields in `metadata`.
7. Return `SignalCorpus(records)`.
8. Add tests for parsing, one exact decode, bad-size or bad-range handling, and group leakage.

Canonical SigMF and raw-IQ metadata should become separate loader files. Do not introduce automatic format guessing, a plugin registry, or dataset conditionals inside `SignalCorpus`.

### Current boundaries

- The built-in decoder handles ordinary interleaved scalar I/Q payloads. A compressed, encrypted, or planar container would need a deliberate source-decoding extension.
- Canonical SigMF indexing is not implemented yet; the current GENESYS metadata is only SigMF-like.
- Arbitrary raw IQ needs an explicit manifest because payload bytes alone do not contain labels, rates, or leakage groups.
- Payload values are checked for NaN and infinity lazily per requested window, not by reading every byte during indexing.
- Modeling, persistence, and experiment orchestration remain outside `sei.signals`; model state and observation history are persisted separately by `sei.store`.

### Maintenance checklist

When changing `sei.signals`, update this section if any answer changes:

- What input records and encodings are accepted?
- What is returned for one dataset index?
- What metadata and source ranges are preserved?
- What defines a split group for each loader?
- Can any related captures or ranges cross splits?
- Did window, normalization, or tail behavior change?
- Did a public class, function, command, file, or error contract change?
- Was a new dataset loader added, and are its assumptions isolated from the core?

---

## `sei.model`

### Purpose

The model module provides one cohesive `EmitterModel` interface for the full RF-fingerprint lifecycle:

1. Train a lightweight one-dimensional CNN on labeled base emitters.
2. Convert I/Q windows into normalized 38-dimensional embeddings.
3. Freeze the encoder after base training.
4. Represent each known emitter with a normalized prototype.
5. Enroll another emitter from a few labeled support windows without retraining.
6. Find the nearest known prototype using cosine distance.
7. Reject a signal as unknown when that distance exceeds a threshold fitted from known calibration data.

CNN layers, training losses, prototype calculations, calibration, and threshold math are private. Callers should depend on the public values exported by `sei.model`, not on `sei.model._emitter`.

### Public API

```python
from sei.model import (
    EmitterModel,
    EmitterModelState,
    Identification,
    ThresholdStatistics,
    TrainingReport,
)
```

| Public value | Responsibility |
| --- | --- |
| `EmitterModel` | Small interface for embedding, base training, enrollment, threshold fitting, identification, and state reconstruction. |
| `TrainingReport` | Immutable per-epoch losses, component losses, gradient norms, validation losses, best epoch, and early-stopping outcome. |
| `ThresholdStatistics` | Immutable record of the known-data distance distribution and resulting rejection threshold. |
| `Identification` | Immutable known/unknown decision with predicted emitter, nearest emitter, distance, and threshold. |
| `EmitterModelState` | Frozen, versioned in-memory container with defensive CPU tensor copies, prototypes, threshold state, configuration, and reproducibility metadata. Its tensor contents remain ordinary mutable PyTorch tensors. |

The main methods and properties are:

| Member | Behavior |
| --- | --- |
| `embed(signals)` | Returns one normalized embedding for `[2, L]`, or a normalized batch for `[B, 2, L]`. |
| `fit_base(signals, labels, ...)` | Trains the base encoder once, restores the best checkpoint, freezes it, builds balanced base prototypes, and returns `TrainingReport`. |
| `enroll(emitter_id, support_signals, calibrate=False)` | Adds one new prototype from any positive number of support signals without updating encoder weights. |
| `fit_threshold(known_signals, known_labels, ...)` | Fits the rejection threshold using labeled known-emitter calibration samples only. |
| `identify(signals)` | Returns one `Identification` for a single signal or a tuple in batch order. |
| `state` | Returns a defensive, backend-portable `EmitterModelState`. |
| `from_state(state, device="auto")` | Reconstructs an equivalent model on an available supported backend. |
| `known_emitters` / `prototypes` | Returns emitter IDs in stable order and defensive CPU copies of their prototypes. |
| `encoder_version` / `encoder_parameter_count` | Describes the implemented encoder layout and learned parameter count. |
| `encoder_frozen` / `threshold_statistics` / `device` | Exposes the current lifecycle and resolved execution state. |

### Signal and label contract

Every model entry point validates its input before computation:

- One signal is an exact `torch.float32` tensor shaped `[2, L]`.
- A batch is shaped `[B, 2, L]`.
- Channel 0 is I and channel 1 is Q, matching `SignalWindow.iq`.
- `B` and `L` must be positive. The encoder accepts every non-empty signal length, including `L = 1`.
- Values must be finite. NaN and infinity are rejected.
- Physical-emitter IDs must be stable, non-boolean, hashable scalar values. Scalar PyTorch and NumPy labels are converted to their Python values.
- Base training requires at least two distinct emitters and a matching label for every signal.

`WindowDataset` returns `SignalWindow` records rather than `(tensor, label)` tuples. A small model batch can therefore be assembled explicitly:

```python
windows = [splits.train[index] for index in range(8)]
signals = torch.stack([window.iq for window in windows])
labels = [window.label for window in windows]
```

This keeps provenance in the signals layer and gives the model only its documented tensor and physical-label inputs.

### Typical lifecycle

```python
from sei.model import EmitterModel

model = EmitterModel(device="auto", seed=2026)

report = model.fit_base(
    base_signals,
    base_emitter_ids,
    validation_signals=validation_signals,
    validation_labels=validation_emitter_ids,
)

# Five support windows are the normal protocol; one or more are accepted.
model.enroll("new-device", support_signals, calibrate=True)

# Fit this only after the final prototype set for the deployment is known.
statistics = model.fit_threshold(
    known_calibration_signals,
    known_calibration_labels,
    confidence=0.95,
    scale=1.0,
)

decision = model.identify(query_signal)
if decision.known:
    emitter_id = decision.predicted_emitter
else:
    emitter_id = None
```

The lifecycle rules are deliberate:

- Base training can run only once for a model instance.
- Successful base training freezes every encoder parameter.
- Enrollment changes prototypes only; it never changes encoder tensors.
- Duplicate emitter IDs are rejected. Prototype correction is requested during initial enrollment rather than silently replacing an existing emitter.
- Adding an emitter changes the minimum-distance distribution, so enrollment clears any previously fitted threshold.
- Identification requires both known prototypes and a threshold fitted for the current prototype set.
- A rejected sample still reports its nearest known emitter for auditing, while `predicted_emitter` is `None`.

### Encoder and base training

The feature encoder starts from the lightweight CNN described in the OFSCIL paper:

| Stage | Shape behavior |
| --- | --- |
| I/Q stem | `Conv1d(2 -> 38, kernel=2)`, batch normalization, pooling, and ReLU. |
| Detail extractor | Four `Conv1d(38 -> 38, kernel=3)` blocks with batch normalization, ReLU, and pooling. |
| Tail | One final 38-channel convolution followed by batch normalization, ReLU, and adaptive average pooling. |
| Output | Flattened 38-value vector with explicit unit normalization. |

The encoder contains **22,268 learned scalar parameters**. The temporary bias-free cosine classifier adds `38 × number_of_base_emitters` parameters during training and is discarded afterward. For the paper's 60-base-emitter setting, the train-time total is 24,548 parameters, approximately 0.024 million.

The three independently configurable training objectives are:

- Angular objective: a normalized cosine classifier with an adaptive angular margin encourages separation between base emitters.
- Prototype objective: a hardest-negative cosine margin pulls embeddings toward their class prototype and away from other prototypes.
- Augmentation objective: embedding consistency under power-scaled Gaussian I/Q noise encourages robustness.

Their constructor weights are `angular_weight=1.0`, `prototype_weight=0.25`, and `augmentation_weight=0.1`. A zero weight disables that objective, but at least one objective must remain enabled. Angular adaptivity is restricted to `[0, 1]`, angular margin to `[0, pi]` radians, and their product to at most `1`; these bounds keep the adaptive target angle monotone. If augmentation is the only enabled objective, its noise standard deviation must be positive so the consistency target is not an identity operation. Margins, cosine scale, augmentation noise, representative count, and prototype-calibration strength and temperature are configurable directly on `EmitterModel`; there is no factory or configuration registry.

`fit_base` uses Adam with configurable epoch count, batch size, learning rate, weight decay, gradient clipping, patience, and minimum improvement. Validation data controls early stopping when supplied; otherwise training loss does. The returned `TrainingReport` records the resulting epoch metrics and early-stopping outcome. The best finite encoder checkpoint is restored before freezing. A failed training attempt is transactional: encoder tensors, batch-normalization buffers, mode, gradient flags, prototypes, and threshold state are restored before the error is propagated.

### Prototype lifecycle

After base training, each class first gets a center from all of its normalized embeddings. Its samples are ranked by cosine distance to that center. The nearest representative samples are averaged and normalized to form the stored prototype.

The representative count is balanced across all base emitters. It is the smaller of `representative_shots` (five by default) and the smallest available base-class count. A class with many training windows therefore does not get a more statistically advantaged prototype than a smaller class.

`enroll` embeds all supplied support signals with the frozen encoder, averages the embeddings, normalizes the result, and appends it under the new physical-emitter ID. The usual protocol is five-shot; one-shot and every other positive support count follow the same API.

With `calibrate=True`, a new prototype is softly corrected toward similar base prototypes using temperature-scaled cosine weights and the configured calibration strength. The result is normalized again. This is optional and changes neither existing prototypes nor the encoder.

### Open-set recognition

Identification computes:

```text
distance = min over known emitters of (1 - cosine(query_embedding, prototype))
```

Cosine distance is clamped to its valid `[0, 2]` range. `fit_threshold` calculates minimum distances for labeled known calibration samples, fits their mean and population standard deviation, applies the requested normal-distribution confidence quantile and scale, and clamps the resulting threshold to `[0, 2]`.

Calibration labels are required and every label must already be represented by a prototype. This prevents accidentally fitting the boundary with labeled unknown emitters. The decision is known when the nearest distance is at or below the threshold, and unknown otherwise.

Unknown clustering is intentionally not part of `EmitterModel`. A caller may collect rejected embeddings and cluster them independently without mutating identification behavior or model state.

### Numerical behavior

- Embeddings and prototypes are explicitly normalized before cosine operations.
- Similarities and distances are clamped before angle or boundary calculations.
- Normalization rescales values before computing norms to avoid float32 overflow.
- Zero or degenerate feature vectors and degenerate class means use a deterministic unit-vector fallback, so they never create NaN or zero-norm model state. A silent raw I/Q input need not reach this fallback after batch normalization has learned running statistics and affine offsets.
- Training rejects non-finite losses, gradients, and encoder state and restores the pre-training model.
- Gradient clipping is enabled by default.
- A one-sample or zero-variance threshold calibration remains finite because population standard deviation is used.

These protections preserve the tensor contract; they do not imply that a silent or otherwise information-free signal contains a useful RF fingerprint.

### State and reconstruction

`model.state` exposes everything required to reconstruct the model's behavior:

- State schema and encoder-layout versions.
- Encoder parameters and batch-normalization buffers.
- Whether the encoder is frozen.
- Ordered base-emitter IDs and every known normalized prototype.
- Current threshold statistics, when fitted.
- Every objective, margin, augmentation, representative, and calibration setting.
- Seed, deterministic setting, requested device, and resolved device.

All returned tensors are defensive CPU copies, although callers can still mutate the tensors inside their snapshot without affecting the live model. `EmitterModel.from_state(...)` applies strict staged validation of field names, versions, tensor shapes, dtypes, finite values, prototype norms, emitter ordering, and lifecycle consistency while reconstructing the model. A device argument selects where the reconstructed encoder will run; the device recorded in the state is reproducibility metadata, not a requirement that restoration use the same hardware.

Fit-time controls such as epoch count, batch size, optimizer settings, patience, and minimum improvement govern a training run but are not stored in deployable model state. The state reconstructs deployed embedding, prototype, threshold, and identification behavior; it is not a recipe for replaying the original training procedure.

This is an in-memory state contract, not filesystem persistence. The model module does not read or write checkpoints, stores, experiment results, or dataset files.

### Device and reproducibility behavior

Supported backends are CPU, CUDA, and Apple MPS:

- `device="auto"` selects CUDA when available, then MPS, then CPU.
- Explicit values such as `"cpu"`, `"cuda"`, `"cuda:1"`, and `"mps"` are accepted when available.
- Requesting an unavailable or unsupported backend fails clearly.
- No model path, tensor state, or device decision is hard-coded for macOS. CPU state copies allow a model to move between a Mac development machine and a Windows/NVIDIA deployment through `from_state`.
- Random permutations and augmentation noise use model-owned generators rather than resetting the application's global random streams.
- CUDA determinism flags are scoped to CUDA training and restored afterward.

The same seed and configuration reproduce CPU training in the test suite. Exact floating-point equality across different device families is not promised because PyTorch kernels and numerical behavior differ by backend. The current development machine can execute CPU and inspect the CUDA/MPS paths, but an NVIDIA-backed test runner is still required to exercise CUDA kernels before deployment.

### Differences from the paper

The paper is architectural guidance, not an exact software specification. The implementation deliberately differs or fills gaps in these places:

- Convolutions preserve length and pooling uses ceiling behavior because the paper does not specify padding and the public contract accepts every non-empty length.
- Every embedding, mean, calibrated prototype, and fallback is explicitly normalized.
- The adaptive angular target caps its modified angle at `pi` and never lets the margin increase the original target cosine. This extends the paper's raw angular formula so extremely hard samples cannot be rewarded after cosine reverses direction beyond `pi`.
- The prototype training objective uses detached global class means refreshed once per epoch. This keeps the objective active even when a small minibatch contains one class and resolves the paper's iteration-versus-epoch ambiguity.
- The augmentation objective uses deterministic Gaussian-noise embedding consistency. The paper's mixed auxiliary-class labels and sampling details are underspecified.
- Enrollment calibration implements the paper's first base-to-new correction stage. Its simultaneous new-to-new stage does not match the one-emitter-at-a-time interface and is omitted.
- One-shot enrollment treats the one support embedding as its prototype.
- Threshold fitting defines population-standard-deviation, degenerate-data, clamping, and invalidation behavior that the paper leaves unspecified.
- Unknown clustering is kept separate rather than coupling it to basic identification.

### Model-related files

| File | Responsibility |
| --- | --- |
| `sei/model/__init__.py` | The complete public model API. |
| `sei/model/_emitter.py` | Private CNN, losses, prototype math, thresholding, state validation, and the `EmitterModel` implementation. |
| `tests/test_model.py` | Fast public-behavior and signals-integration tests using small synthetic batches and temporary capture files. |

No dataset file is read or modified by the model implementation. The integration test reaches the model through the public `sei.signals` records, split, windows, and normalization behavior.

### Test coverage

The model tests cover:

- Single and batched encoder shapes and normalized embeddings.
- Silent, shortest-length, and very large finite input stability.
- Finite objective losses, gradients, and validation-driven early stopping.
- Independently configured angular, prototype, and augmentation objectives.
- Balanced representative base prototypes.
- Five-shot and one-shot enrollment with an unchanged frozen encoder.
- Optional prototype calibration.
- Threshold invalidation after enrollment and known-only threshold fitting.
- Known and unknown identification decisions.
- Complete portable model-state reconstruction and invalid-state rejection.
- Seed reproducibility, application RNG isolation, and failed-training rollback.
- Integration with a small batch of `SignalWindow.iq` tensors.

Run the focused and complete suites with:

```bash
uv run pytest tests/test_model.py -q
uv run pytest -q
```

The tests deliberately use small CPU batches and do not train on the complete GENESYS dataset. Accelerator-specific execution should be added to CI on the corresponding hardware rather than making the fast unit suite depend on the developer's available backend.

### Current boundaries

- The model operates on already prepared I/Q tensors. It does not decode files, choose leakage-safe splits, or normalize source windows; those responsibilities belong to `sei.signals`.
- Base training is intentionally one-time. Adding new emitters updates prototypes, not the encoder or cosine training classifier.
- Calibration is available while enrolling a new emitter; there is no general API for silently replacing or recalculating an existing prototype.
- Threshold fitting is supervised known-data calibration, not unknown-data tuning.
- Unknown discovery or clustering, experiment tracking, complete-dataset training, and distributed training are not implemented by the model. Filesystem persistence and observation history belong to `sei.store`.

### Maintenance checklist

When changing `sei.model`, update this section if any answer changes:

- What tensor shapes, dtypes, lengths, and label types are accepted?
- Does base training still freeze the best encoder checkpoint and build balanced prototypes?
- Which training objectives exist, and what happens when each weight is zero?
- Can enrollment or calibration change encoder weights or existing prototypes?
- Which operations invalidate the rejection threshold?
- What exactly distinguishes `predicted_emitter` from `nearest_emitter` for unknown samples?
- Does state reconstruction validate and preserve every behavior-affecting value?
- Can CPU-produced state reconstruct on CUDA or MPS without device-specific tensors?
- Did a public class, method, property, result field, version, or default change?
- Did any new behavior cross into signals, persistence, clustering, stores, or experiments?

---

## `sei.store`

### Purpose and ownership

The store is a small SQLite persistence boundary around the public `sei.model` state contract. It validates, saves, restores, and queries state and history. It does not train encoders, calculate prototypes, fit thresholds, classify signals, or read private model fields.

`EmitterModel.state` is the authoritative value to save, and `EmitterModel.from_state(...)` remains the authoritative semantic validator during both writes and restores. Identifications never change model snapshots or prototypes.

### Public interface

Open a database with `SQLiteStore.open(path)` and release its connection with `close()`.

| Method | Behavior |
| --- | --- |
| `upsert_emitter(emitter_id, metadata=...)` | Creates a physical emitter or replaces supplied JSON metadata. Omitting metadata preserves an existing value. |
| `get_emitter(emitter_id)` / `list_emitters()` | Returns emitter metadata and UTC first/last-seen bounds. |
| `save_model_state(model_version, state)` | Atomically inserts one immutable caller-versioned `EmitterModelState`. Existing versions conflict rather than being replaced. |
| `load_model_state(model_version)` / `list_model_states()` | Restores one exact public state or lists stored version names. |
| `record_enrollment(...)` | Verifies the supplied encoder and prototype against a saved model snapshot, then appends the next per-emitter prototype version and provenance. |
| `record_identification(...)` | Verifies a public `Identification` against the saved model and records a known or unknown observation. |
| `get_emitter_history(emitter_id)` | Returns the emitter, immutable enrollment versions, and known identification records. |
| `list_unknown_observations()` | Returns rejected observations chronologically without marking their nearest emitter as seen. |

The public immutable result values are `Emitter`, `Enrollment`, `IdentificationRecord`, and `EmitterHistory`. Store failures derive from `StoreError`; conflict, compatibility, validation, corruption, missing-record, and unsupported-schema cases have focused subclasses.

Safe persisted emitter IDs are strings, integers, finite floats, bytes, and recursive tuples of those values. Tagged JSON preserves their Python types. Numeric lookup keys use exact integer ratios so Python-equal IDs such as `1` and `1.0` denote one physical emitter. Arbitrary custom hashable objects are rejected rather than serialized with pickle.

### SQLite schema

Schema version 1 is recorded in `PRAGMA user_version`. A version-zero file must be empty before initialization; an unknown version or a current version missing required tables is rejected. Initial schema creation and version assignment are one transaction.

| Table | Responsibility |
| --- | --- |
| `emitters` | Canonical physical ID, typed ID JSON, metadata JSON, and first/last-seen UTC microseconds. |
| `model_states` | Immutable model version, model-state schema, encoder version, frozen flag, expected prototype count, ordered base IDs, configuration, reproducibility data, and optional threshold state. |
| `encoder_tensors` | Ordered named encoder parameters and buffers for each model version. |
| `model_prototypes` | Ordered prototype snapshot for every emitter in a model, constrained to that model's encoder version. |
| `prototype_versions` | Immutable per-emitter prototype versions tied to their source model and encoder. |
| `enrollments` | Enrollment timestamp and provenance for each prototype version. |
| `identifications` | Known/unknown decision, model and encoder version, distance, threshold, emitter references, timestamp, and provenance. |

Foreign keys are enabled on every connection. Opening a versioned store verifies the table kinds, exact column layout, required primary/unique/foreign-key declarations, and existing foreign-key relationships. Model saves, enrollment/version writes, identification/seen-bound writes, and initial schema creation are atomic. Seen bounds use the minimum and maximum stored UTC timestamps, so late-arriving observations do not reverse them. Invalid or half-populated seen bounds are rejected. Unknown observations do not update the merely nearest known emitter, and an emitter's aggregate history is read from one SQLite snapshot.

### Serialization and integrity

Metadata and model scalar fields use finite JSON. Observation provenance is deliberately narrower: nested mappings with string keys and scalar JSON leaves only. Arrays, tensors, byte payloads, and arbitrary objects are rejected; callers persist capture identifiers and source ranges rather than I/Q samples, and the history schema has no raw-signal column.

Tensors use a non-executable numerical format:

- Explicit whitelisted dtype and shape.
- Contiguous, little-endian raw bytes.
- SHA-256 bound to the tensor bytes and semantic identity, including model/encoder version plus tensor name or emitter/version position.
- Exact byte-length, dtype, shape, checksum, and public model-state validation on restore.

The store never uses `pickle`, `torch.save`, `torch.load`, or arbitrary-object NumPy arrays. Corrupt JSON, identity mappings, encoder/prototype bindings, missing or extra prototype rows, tensor metadata, checksums, malformed schemas, and unsupported model state are rejected explicitly.

### Prototype and encounter lifecycle

A saved model version is append-only. Enrollment is also append-only: each successful call allocates the next prototype version, even for the same physical emitter, and historical tensors remain queryable. A genuinely changed re-enrollment is represented by saving the model-owned replacement prototype under a new model version and recording enrollment against that snapshot. The current model API does not silently replace an already-known prototype, and the store does not add such behavior.

Known enrollments and known identifications update emitter seen bounds. Known identification history is attached to the predicted emitter. Unknown identification history is queried separately and retains the nearest known emitter only as audit context.

### Store-related files and tests

| File | Responsibility |
| --- | --- |
| `sei/store/__init__.py` | Small public export surface. |
| `sei/store/_sqlite.py` | SQLite schema, transactions, validation, safe codecs, restoration, and queries. |
| `tests/test_store.py` | Public behavioral tests using real temporary SQLite databases and reopen cycles. |

The tests cover emitter reopen, exact tensor/state restoration, immutable model versions, changed re-enrollment versions, known and unknown history, out-of-order timestamps, encoder/prototype/threshold compatibility, no prototype mutation by identification, raw-I/Q rejection, safe-ID rejection, schema versions, corruption checks, identity-bound checksums, and late-write transaction rollback.

---

## `sei.experiments`

### Purpose and ownership

The experiments module is the small orchestration layer around the public `sei.signals` and `sei.model` interfaces. It assigns disjoint emitter roles, trains and calibrates one `EmitterModel`, runs the initial open-set evaluation, enrolls incremental emitters one session at a time, and evaluates after every session.

It owns experiment protocol and reporting. It does not split, window, normalize, or decode signals; implement embeddings, prototypes, enrollment, or thresholds; or persist operational state through `sei.store`.

### Public interface

| Name | Responsibility |
| --- | --- |
| `ExperimentConfig` | Effective emitter counts, seed, device and determinism settings, base-training controls, threshold controls, and enrollment-calibration choice. |
| `ExperimentPlan` | Disjoint base, incremental, and unknown emitter assignments. Incremental tuple order is session order. `from_emitters(...)` produces the seeded plan, and `support_samples(...)` selects a session's five shots. |
| `ExperimentMetrics` | Metrics and the labeled confusion matrix for one evaluation stage. `from_predictions(...)` is also usable independently. |
| `EvaluationResult` | One pre-enrollment or post-session evaluation, including known/old/new emitter sets, sample provenance, threshold statistics, and metrics. |
| `RunResult` | Complete in-memory run, effective configuration and plan, public model metadata, training report, evaluations, JSON serialization, and concise final summary. |
| `ExperimentError` | Clear protocol, plan, sample-availability, overlap, prediction, and artifact errors. |
| `run_experiment(...)` | Executes the complete lifecycle and optionally publishes JSON research artifacts. |

A minimal generated-plan run is:

```python
from sei.experiments import ExperimentConfig, run_experiment

result = run_experiment(
    splits,
    ExperimentConfig(
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        seed=7,
    ),
    artifact_dir="artifacts/run-007",
)
```

Pass an `ExperimentPlan` through `plan=` when emitter roles must be explicit. Its seed and role counts must match the configuration, and its roles must cover exactly the emitters represented by the supplied splits.

### Lifecycle

For one call to `run_experiment(...)`:

1. Materialize the public train, validation, and test windows and reject physical source-range overlap from train or validation into test.
2. Generate a seeded plan or validate the caller's explicit plan. Base, incremental, and unknown roles must be disjoint, and the literal emitter ID `UNKNOWN` is reserved for open-set output.
3. Train the base model from base-emitter training windows, using base-emitter validation windows for the model's public validation contract.
4. Fit the initial open-set threshold from base-emitter validation windows.
5. Evaluate all test windows before enrollment.
6. For each incremental emitter in plan order, deterministically choose exactly five non-test-overlapping support windows from the training split and enroll them into the same model instance.
7. Refit the threshold from validation windows for every currently known emitter, then evaluate all test windows again.
8. Return the complete in-memory result and, when requested, publish its research artifacts.

Test emitter IDs are used only for exhaustive role planning or validation and for evaluation scoring. Test windows and labels are never supplied to base training, enrollment, or threshold calibration. Unknown-role emitters are never trained, enrolled, or included in calibration. Reusing one model preserves every previously known emitter while sessions append new prototypes.

Every incremental emitter needs at least five eligible training windows and a validation window for post-enrollment recalibration. The runner rejects any train/test source overlap before planning. The standalone `ExperimentPlan.support_samples(...)` method also filters overlapping candidates before it checks shot availability.

### Determinism and reproducibility

`ExperimentConfig.seed` controls both role assignment and support-shot sampling. With the same emitter set, split contents, configuration, and execution environment, the generated plan and selected support references repeat. An explicit plan must use the same integer seed as its configuration.

The result records the effective configuration, requested and resolved model device, determinism setting, model seed, public model configuration, and encoder version. This captures the public inputs needed to audit a run without reading private model state.

### Metrics

Each evaluation reports:

- Known-emitter identification accuracy: exact emitter matches among samples whose true emitter is currently known.
- Unknown detection accuracy, precision, recall, and F1: binary detection scores with unknown as the positive class.
- Overall accuracy: exact known-emitter matches plus correct unknown rejections over all samples.
- Old-emitter accuracy and newly enrolled-emitter accuracy for the current session.
- Harmonic accuracy: `2 * old_accuracy * new_accuracy / (old_accuracy + new_accuracy)`.
- A confusion matrix whose ordered rows are actual labels and columns are predicted labels. Currently known emitter labels are followed by `UNKNOWN`.

An accuracy for an empty sample group is `None`. Precision or recall with a zero denominator is `None`, and F1 is `None` when either input is undefined. Harmonic accuracy is `None` when either old or new group is empty, and `0.0` when both populated component accuracies are zero. An empty evaluation has `None` overall and unknown-detection accuracy rather than inventing a score.

### Research artifacts

Passing `artifact_dir=` publishes one new directory containing:

| File | Contents |
| --- | --- |
| `result.json` | `RunResult.to_dict()`: effective configuration and seed, emitter roles and sessions, model reproducibility metadata, training report, per-stage sample provenance, threshold statistics, metrics, and confusion matrices. |
| `summary.json` | `RunResult.summary`: seed, completed-session count, final known emitters, and final metrics. |

Both files are fully written and synchronized in a sibling temporary directory before that directory is renamed into place. A reader therefore sees either no run or the complete run, not half of one. An existing target directory is never overwritten. Artifacts contain references to source windows, not raw I/Q tensors.

Results currently remain in memory and research artifacts are written directly. Integration with `sei.store` is intentionally deferred; when needed, it must use only that module's public interface rather than adding SQL or persistence behavior here.

### Experiment-related files and tests

| File | Responsibility |
| --- | --- |
| `sei/experiments/__init__.py` | Public values, deterministic planning, lifecycle runner, metrics, serialization, and artifact publication. |
| `tests/test_experiments.py` | Public behavioral tests with real synthetic `SignalSplits` and a tiny real `EmitterModel`. |

The normal tests cover seeded and explicit plans, disjoint roles, five-shot selection, insufficient and overlapping support, partition leakage, metrics and confusion matrices, empty metric groups, sequential enrollment, threshold recalibration, public result metadata, and artifact reproducibility and non-overwrite behavior.

The same test file contains an opt-in real GENESYS UAV smoke path. Set `SEI_UAV_SMOKE_ROOT` to the hovering-dataset directory and select `test_capped_real_uav_experiment_smoke` explicitly. It symlinks a tiny capped subset into a temporary corpus, uses two base emitters, one five-shot incremental emitter, one unknown emitter, and minimal training; it has no accuracy assertion and is skipped during normal test runs.

### Current boundaries

- The runner accepts already-created `SignalSplits`; all dataset-specific loading and signal preparation stay in `sei.signals`.
- Role counts intentionally cover the complete emitter set represented by the splits. Selecting a smaller emitter subset is a caller-side dataset-capping operation.
- Training, embedding, enrollment, prototype, identification, and threshold math stay in `EmitterModel`.
- Each incremental emitter is enrolled once per plan, sequentially, with exactly five support windows.
- The runner emits research JSON but does not save model state or encounter history.

### Maintenance checklist

When changing experiments, ask:

- Can any training, support, enrollment, validation, or calibration path receive test labels, test signals, or source-overlapping samples?
- Are role assignment, session order, and support selection deterministic for a fixed seed?
- Are roles still disjoint and exhaustive, with `UNKNOWN` reserved?
- Does every session preserve old emitters, recalibrate from non-test data, and evaluate afterward?
- Do metric edge cases return the documented `None` or zero values?
- Do `result.json` and `summary.json` still reproduce their in-memory values and publish as one atomic, non-overwriting run directory?
- Has any responsibility drifted into signals, model internals, SQL, or store implementation details?
