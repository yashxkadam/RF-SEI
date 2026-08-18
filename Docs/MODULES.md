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
| Window | A fixed-length slice taken from a capture. Models will consume windows later. |
| Split | The training, validation, or test portion of the data. |
| Split group | Captures that must always stay together, such as every transmission from one physical burst or recording session. |
| Corpus | The validated collection of capture descriptions before it is split into windows. |
| Power normalization | Rescaling a window so signal amplitude differences do not dominate learning. |

## Module map

| Module | Purpose | Status |
| --- | --- | --- |
| `sei.signals` | Index, validate, split, lazily decode, window, normalize, and inspect labeled I/Q recordings. | Implemented |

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
| `encoding` | Binary component type, I/Q order, and optional scale. |
| `source_sample_start` | First complex sample of this capture inside the payload. This allows several captures to share one file. |
| `metadata` | Dataset-specific facts that must be preserved but are not needed by the generic pipeline. |

`IQEncoding` describes ordinary interleaved scalar I/Q files:

- `component_dtype`: NumPy dtype including byte order, such as `<f2`, `<f4`, or `<i2`.
- `component_order`: `IQ` when I comes first, or `QI` when Q comes first.
- `scale`: multiplier applied after conversion to float32; defaults to `1.0`.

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

### Processing flow

1. A dataset loader reads metadata and creates normalized `CaptureRecord` values.
2. `SignalCorpus` validates record identities, payload bounds, labels, groups, and source ranges.
3. `split()` assigns complete split groups to train, validation, or test before any windows are created.
4. Each split builds a compact cumulative window index. It stores one count per capture, not one object per possible window.
5. `dataset[index]` finds the capture and sample range with binary search.
6. Only that requested range is memory-mapped from disk.
7. Components are reordered if needed, scaled, and copied into an owned float32 `[2, L]` tensor.
8. The memory map is closed immediately.
9. Optional power normalization is applied and the tensor plus provenance is returned.

The full multi-gigabyte dataset is never loaded into memory.

### Window rules

- `window_length` and `stride` are positive complex-sample counts.
- Only complete windows are returned.
- A final partial window is dropped; it is never padded silently.
- A capture shorter than `window_length` contributes zero windows.
- Negative dataset indices work like normal Python indexing.
- Window membership does not affect split membership. Changing length, stride, or normalization with the same records and seed keeps the same captures in each split.

### Power normalization

Two modes are supported:

- `none`: preserve decoded amplitudes, apart from encoding scale.
- `unit_power`: divide each window by the square root of `mean(I² + Q²)` so its average complex-sample power is one.

An all-zero window remains zero. Non-finite values such as NaN or infinity raise `SignalValidationError` when their window is accessed.

### Leakage-safe splitting

Leakage happens when closely related signal data appears in both training and evaluation. Scores then look better than real performance.

The module prevents this as follows:

- Captures are grouped by the explicit `split_group_id` before windowing.
- A group must contain only one emitter label.
- A group is assigned whole; none of its captures or windows can enter another split.
- Overlapping ranges in a shared payload must use the same split group. Conflicting overlaps are rejected.
- Groups are balanced separately for each emitter so every requested non-empty split contains that emitter.
- Balance targets use the number of source samples, which handles groups with very different durations better than counting groups alone.
- Assignment is deterministic. Large groups are considered first, and SHA-256-based ordering resolves seeded ties without relying on Python's changing hash order.

If an emitter has fewer split groups than the number of requested non-empty splits, splitting fails clearly instead of weakening the leakage rule.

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

The capture argument may be a `.bin` path, matching `.json` path, or extensionless stem. Without `--output`, Matplotlib opens the figure interactively. With `--output`, a headless backend is used and the image is saved.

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
- Unit-power normalization and all-zero signals.
- Deterministic grouped splits and uneven group balancing.
- No shared capture IDs, split groups, or source ranges across splits.
- Rejection of conflicting overlapping ranges.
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
- Model, store, and experiment modules are intentionally outside the current signals module.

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
