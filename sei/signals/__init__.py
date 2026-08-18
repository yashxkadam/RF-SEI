"""Format-neutral, leakage-safe I/Q capture and window pipelines."""

from __future__ import annotations

import hashlib
import heapq
import math
import operator
import os
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch


class SignalValidationError(ValueError):
    """Raised when capture metadata, payloads, or pipeline configuration is invalid."""


@dataclass(frozen=True, slots=True)
class IQEncoding:
    """Binary representation of interleaved scalar I/Q components.

    NumPy dtype strings carry component width, signedness, and byte order, so the
    same decoder handles common SigMF and raw-IQ encodings such as ``<f4`` and
    ``<i2`` as well as this corpus's ``<f2``.
    """

    component_dtype: str
    component_order: str = "IQ"
    scale: float = 1.0
    zero_point: float = 0.0

    def __post_init__(self) -> None:
        try:
            dtype = np.dtype(self.component_dtype)
        except TypeError as error:
            raise SignalValidationError(
                f"invalid NumPy component dtype {self.component_dtype!r}"
            ) from error
        if dtype.fields is not None or dtype.subdtype is not None or dtype.kind not in "fiu":
            raise SignalValidationError(
                f"component dtype must be a scalar float or integer, got {self.component_dtype!r}"
            )
        order = self.component_order.upper()
        if order not in {"IQ", "QI"}:
            raise SignalValidationError(
                f"component_order must be 'IQ' or 'QI', got {self.component_order!r}"
            )
        if (
            not isinstance(self.scale, (int, float))
            or isinstance(self.scale, bool)
            or not math.isfinite(float(self.scale))
            or self.scale == 0
        ):
            raise SignalValidationError(
                f"encoding scale must be finite and non-zero, got {self.scale!r}"
            )
        if (
            not isinstance(self.zero_point, (int, float))
            or isinstance(self.zero_point, bool)
            or not math.isfinite(float(self.zero_point))
        ):
            raise SignalValidationError(
                f"encoding zero_point must be finite, got {self.zero_point!r}"
            )
        object.__setattr__(self, "component_dtype", dtype.str)
        object.__setattr__(self, "component_order", order)
        object.__setattr__(self, "scale", float(self.scale))
        object.__setattr__(self, "zero_point", float(self.zero_point))

    @property
    def bytes_per_sample(self) -> int:
        """Bytes occupied by one complex sample."""

        return np.dtype(self.component_dtype).itemsize * 2


@dataclass(frozen=True, slots=True)
class CaptureRecord:
    """Dataset-neutral description of one labeled signal capture.

    ``split_group_id`` is the indivisible leakage unit (for example a recording
    session or RF burst). Dataset-specific provenance belongs in ``metadata``.
    ``source_sample_start`` permits several logical captures to share one payload.
    """

    capture_id: str
    capture_path: Path
    emitter_id: str
    split_group_id: tuple[str, ...]
    sample_count: int
    sample_rate: float
    center_frequency: float | None
    encoding: IQEncoding
    source_sample_start: int = 0
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        path = Path(self.capture_path).expanduser().resolve()
        if not isinstance(self.capture_id, str) or not self.capture_id.strip():
            raise SignalValidationError("capture_id must be a non-empty string")
        if not isinstance(self.emitter_id, str) or not self.emitter_id.strip():
            raise SignalValidationError(
                f"{path}: emitter_id must be a non-empty string, got {self.emitter_id!r}"
            )
        if (
            not isinstance(self.split_group_id, tuple)
            or not self.split_group_id
            or any(not isinstance(part, str) or not part for part in self.split_group_id)
        ):
            raise SignalValidationError(
                f"{path}: split_group_id must be a non-empty tuple of strings"
            )
        _positive_integer(self.sample_count, path, "sample_count")
        if (
            not isinstance(self.sample_rate, (int, float))
            or isinstance(self.sample_rate, bool)
            or not math.isfinite(float(self.sample_rate))
            or self.sample_rate <= 0
        ):
            raise SignalValidationError(
                f"{path}: sample_rate must be finite and positive, got {self.sample_rate!r}"
            )
        if self.center_frequency is not None and (
            not isinstance(self.center_frequency, (int, float))
            or isinstance(self.center_frequency, bool)
            or not math.isfinite(float(self.center_frequency))
            or self.center_frequency <= 0
        ):
            raise SignalValidationError(
                f"{path}: center_frequency must be finite and positive or None, "
                f"got {self.center_frequency!r}"
            )
        _nonnegative_integer(self.source_sample_start, path, "source_sample_start")
        if not isinstance(self.encoding, IQEncoding):
            raise SignalValidationError(f"{path}: encoding must be an IQEncoding")
        try:
            metadata = dict(self.metadata)
        except (TypeError, ValueError) as error:
            raise SignalValidationError(f"{path}: metadata must be a mapping") from error
        object.__setattr__(self, "capture_path", path)
        object.__setattr__(self, "metadata", metadata)

    @property
    def source_range(self) -> tuple[Path, int, int]:
        """Half-open range in complex samples within the source file."""

        return (
            self.capture_path,
            self.source_sample_start,
            self.source_sample_start + self.sample_count,
        )


@dataclass(frozen=True, slots=True)
class SignalWindow:
    """One decoded I/Q window and its complete source provenance."""

    iq: torch.Tensor
    capture: CaptureRecord
    window_start: int
    window_stop: int

    @property
    def label(self) -> str:
        """Physical-emitter training label supplied by the dataset indexer."""

        return self.capture.emitter_id

    @property
    def emitter_id(self) -> str:
        return self.capture.emitter_id

    @property
    def capture_id(self) -> str:
        return self.capture.capture_id

    @property
    def capture_path(self) -> Path:
        return self.capture.capture_path

    @property
    def split_group_id(self) -> tuple[str, ...]:
        return self.capture.split_group_id

    @property
    def sample_rate(self) -> float:
        return self.capture.sample_rate

    @property
    def center_frequency(self) -> float | None:
        return self.capture.center_frequency

    @property
    def metadata(self) -> Mapping[str, object]:
        return self.capture.metadata

    @property
    def window_range(self) -> tuple[int, int]:
        """Half-open sample range relative to the source capture."""

        return self.window_start, self.window_stop

    @property
    def source_range(self) -> tuple[Path, int, int]:
        """Half-open window range in complex samples within the source file."""

        return (
            self.capture_path,
            self.capture.source_sample_start + self.window_start,
            self.capture.source_sample_start + self.window_stop,
        )


@dataclass(frozen=True, slots=True)
class SignalBatch:
    """A tensor batch plus the capture and range provenance for every row."""

    iq: torch.Tensor
    captures: tuple[CaptureRecord, ...]
    window_ranges: tuple[tuple[int, int], ...]

    @property
    def emitter_ids(self) -> tuple[str, ...]:
        return tuple(capture.emitter_id for capture in self.captures)

    @property
    def capture_ids(self) -> tuple[str, ...]:
        return tuple(capture.capture_id for capture in self.captures)

    @property
    def source_ranges(self) -> tuple[tuple[Path, int, int], ...]:
        return tuple(
            (
                capture.capture_path,
                capture.source_sample_start + window_start,
                capture.source_sample_start + window_stop,
            )
            for capture, (window_start, window_stop) in zip(
                self.captures, self.window_ranges, strict=True
            )
        )

    def pin_memory(self) -> SignalBatch:
        """Support PyTorch ``DataLoader(pin_memory=True)`` for this custom batch."""

        return SignalBatch(
            iq=self.iq.pin_memory(),
            captures=self.captures,
            window_ranges=self.window_ranges,
        )


def collate_signal_windows(windows: Iterable[SignalWindow]) -> SignalBatch:
    """Stack signal windows as ``[batch, 2, length]`` without losing provenance."""

    batch = tuple(windows)
    if not batch:
        raise SignalValidationError("cannot collate an empty signal-window batch")
    if not all(isinstance(window, SignalWindow) for window in batch):
        raise SignalValidationError("signal batches require only SignalWindow values")
    try:
        iq = torch.stack(tuple(window.iq for window in batch))
    except RuntimeError as error:
        raise SignalValidationError(
            f"cannot collate signal windows with incompatible tensor shapes: {error}"
        ) from error
    return SignalBatch(
        iq=iq,
        captures=tuple(window.capture for window in batch),
        window_ranges=tuple(window.window_range for window in batch),
    )


class WindowDataset(torch.utils.data.Dataset[SignalWindow]):
    """A lazily decoded set of fixed-length windows."""

    __slots__ = (
        "_captures",
        "_window_length",
        "_stride",
        "_normalization",
        "_cumulative_windows",
        "_window_count",
        "_usable_emitter_ids",
    )

    def __init__(
        self,
        captures: Iterable[CaptureRecord],
        *,
        window_length: int,
        stride: int,
        normalization: str,
    ) -> None:
        if (
            not isinstance(window_length, int)
            or isinstance(window_length, bool)
            or window_length <= 0
        ):
            raise SignalValidationError(
                f"window_length must be a positive integer, got {window_length!r}"
            )
        if not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0:
            raise SignalValidationError(
                f"stride must be a positive integer, got {stride!r}"
            )
        if normalization not in {"none", "unit_power"}:
            raise SignalValidationError(
                f"normalization must be 'none' or 'unit_power', got {normalization!r}"
            )
        try:
            capture_records = tuple(captures)
        except TypeError as error:
            raise SignalValidationError(
                "WindowDataset requires an iterable of CaptureRecord values"
            ) from error
        if not all(isinstance(capture, CaptureRecord) for capture in capture_records):
            raise SignalValidationError(
                "WindowDataset requires only CaptureRecord values"
            )
        self._captures = capture_records
        self._window_length = window_length
        self._stride = stride
        self._normalization = normalization
        cumulative_windows: list[int] = []
        total_windows = 0
        usable_emitter_ids: set[str] = set()
        for capture in capture_records:
            if capture.sample_count >= window_length:
                total_windows += 1 + (capture.sample_count - window_length) // stride
                usable_emitter_ids.add(capture.emitter_id)
            cumulative_windows.append(total_windows)
        self._cumulative_windows = tuple(cumulative_windows)
        self._window_count = total_windows
        self._usable_emitter_ids = frozenset(usable_emitter_ids)

    @property
    def captures(self) -> tuple[CaptureRecord, ...]:
        return self._captures

    @property
    def window_length(self) -> int:
        return self._window_length

    @property
    def stride(self) -> int:
        return self._stride

    @property
    def normalization(self) -> str:
        return self._normalization

    def __len__(self) -> int:
        return self._window_count

    @property
    def capture_paths(self) -> tuple[Path, ...]:
        """Capture membership for split audits, without decoding windows."""

        return tuple(capture.capture_path for capture in self.captures)

    @property
    def capture_ids(self) -> tuple[str, ...]:
        """Logical capture membership, including captures sharing one payload."""

        return tuple(capture.capture_id for capture in self.captures)

    @property
    def split_group_ids(self) -> frozenset[tuple[str, ...]]:
        """Leakage-group membership for split audits, without decoding windows."""

        return frozenset(capture.split_group_id for capture in self.captures)

    def __getitem__(self, index: int) -> SignalWindow:
        if isinstance(index, bool):
            raise TypeError("window index must be an integer, got bool")
        try:
            index = operator.index(index)
        except TypeError as error:
            raise TypeError(
                f"window index must be an integer, got {type(index).__name__}"
            ) from error
        if index < 0:
            index += self._window_count
        if index < 0 or index >= self._window_count:
            raise IndexError("window index out of range")
        capture_index = bisect_right(self._cumulative_windows, index)
        previous_total = (
            self._cumulative_windows[capture_index - 1] if capture_index > 0 else 0
        )
        start = (index - previous_total) * self.stride
        capture = self.captures[capture_index]
        return _decode_window(
            capture,
            start=start,
            stop=start + self.window_length,
            normalization=self.normalization,
        )


@dataclass(frozen=True, slots=True)
class SignalSplits:
    """Train, validation, and test datasets built from disjoint captures."""

    train: WindowDataset
    validation: WindowDataset
    test: WindowDataset


class SignalCorpus:
    """Validated capture records with leakage-safe splitting and lazy windows."""

    def __init__(self, captures: Iterable[CaptureRecord]) -> None:
        try:
            records = tuple(captures)
        except TypeError as error:
            raise SignalValidationError(
                "SignalCorpus requires an iterable of CaptureRecord values"
            ) from error
        if not records:
            raise SignalValidationError("SignalCorpus requires at least one capture")
        if not all(isinstance(record, CaptureRecord) for record in records):
            raise SignalValidationError("SignalCorpus requires only CaptureRecord values")
        self.captures = tuple(sorted(records, key=lambda record: record.capture_id))
        self._validate_capture_records()

    def __len__(self) -> int:
        return len(self.captures)

    def _validate_capture_records(self) -> None:
        by_capture_id: dict[str, CaptureRecord] = {}
        by_group: dict[tuple[str, ...], CaptureRecord] = {}
        file_stats: dict[Path, os.stat_result] = {}
        intervals: dict[
            tuple[int, int], list[tuple[int, int, CaptureRecord]]
        ] = defaultdict(list)
        for capture in self.captures:
            if previous := by_capture_id.get(capture.capture_id):
                raise SignalValidationError(
                    f"duplicate capture_id {capture.capture_id!r}: "
                    f"{previous.capture_path} and {capture.capture_path}"
                )
            by_capture_id[capture.capture_id] = capture

            if previous := by_group.get(capture.split_group_id):
                if previous.emitter_id != capture.emitter_id:
                    raise SignalValidationError(
                        f"split group {capture.split_group_id!r} contains emitter labels "
                        f"{previous.emitter_id!r} and {capture.emitter_id!r}"
                    )
            else:
                by_group[capture.split_group_id] = capture

            if capture.capture_path not in file_stats:
                try:
                    file_stats[capture.capture_path] = capture.capture_path.stat()
                except OSError as error:
                    raise SignalValidationError(
                        f"{capture.capture_path}: cannot access capture payload: "
                        f"{error.strerror}"
                    ) from error
            source_stat = file_stats[capture.capture_path]
            file_size = source_stat.st_size
            source_identity = (source_stat.st_dev, source_stat.st_ino)
            bytes_per_sample = capture.encoding.bytes_per_sample
            byte_start = capture.source_sample_start * bytes_per_sample
            byte_stop = byte_start + capture.sample_count * bytes_per_sample
            if byte_stop > file_size:
                raise SignalValidationError(
                    f"{capture.capture_path}: capture {capture.capture_id!r} needs bytes "
                    f"[{byte_start}, {byte_stop}), but file size is {file_size} bytes"
                )
            intervals[source_identity].append((byte_start, byte_stop, capture))

        for source_intervals in intervals.values():
            active_heap: list[tuple[int, int, tuple[str, ...]]] = []
            active_groups: dict[
                tuple[str, ...], dict[int, CaptureRecord]
            ] = defaultdict(dict)
            for serial, (start, stop, capture) in enumerate(sorted(
                source_intervals, key=lambda item: (item[0], item[1], item[2].capture_id)
            )):
                while active_heap and active_heap[0][0] <= start:
                    _, expired_serial, expired_group = heapq.heappop(active_heap)
                    del active_groups[expired_group][expired_serial]
                    if not active_groups[expired_group]:
                        del active_groups[expired_group]
                if active_groups and capture.split_group_id not in active_groups:
                    other = next(iter(next(iter(active_groups.values())).values()))
                    raise SignalValidationError(
                        f"{other.capture_path} and {capture.capture_path}: captures "
                        f"{other.capture_id!r} and {capture.capture_id!r} overlap but "
                        "use different split groups"
                    )
                active_groups[capture.split_group_id][serial] = capture
                heapq.heappush(
                    active_heap, (stop, serial, capture.split_group_id)
                )

    def split(
        self,
        *,
        window_length: int,
        stride: int | None = None,
        ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
        seed: int = 0,
        normalization: str = "unit_power",
    ) -> SignalSplits:
        """Split whole leakage groups, then build lazy full-window datasets.

        ``ratios`` are train/validation/test targets weighted by pre-window complex
        sample counts. Assignment is deterministic for ``seed``, stratified by
        emitter, reserves a usable group per emitter in each requested split, and
        never divides a ``split_group_id``. Tails shorter than ``window_length``
        are dropped. ``normalization`` is ``"unit_power"`` or ``"none"``.
        """

        if (
            not isinstance(window_length, int)
            or isinstance(window_length, bool)
            or window_length <= 0
        ):
            raise SignalValidationError(
                f"window_length must be a positive integer, got {window_length!r}"
            )
        if stride is None:
            stride = window_length
        if not isinstance(stride, int) or isinstance(stride, bool) or stride <= 0:
            raise SignalValidationError(
                f"stride must be a positive integer, got {stride!r}"
            )
        split_ratios = _validated_ratios(ratios)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise SignalValidationError(f"seed must be an integer, got {seed!r}")

        train_captures, validation_captures, test_captures = self._split_captures(
            split_ratios, seed, window_length
        )
        splits = SignalSplits(
            train=WindowDataset(
                train_captures,
                window_length=window_length,
                stride=stride,
                normalization=normalization,
            ),
            validation=WindowDataset(
                validation_captures,
                window_length=window_length,
                stride=stride,
                normalization=normalization,
            ),
            test=WindowDataset(
                test_captures,
                window_length=window_length,
                stride=stride,
                normalization=normalization,
            ),
        )
        all_emitters = frozenset(capture.emitter_id for capture in self.captures)
        for split_name, ratio, dataset in zip(
            ("train", "validation", "test"),
            split_ratios,
            (splits.train, splits.validation, splits.test),
            strict=True,
        ):
            if ratio <= 0:
                continue
            if missing_emitters := sorted(
                all_emitters - dataset._usable_emitter_ids
            ):
                raise SignalValidationError(
                    f"{split_name} split has no usable window for emitter "
                    f"{missing_emitters[0]!r} at window_length {window_length}"
                )
        return splits

    def _split_captures(
        self,
        ratios: tuple[float, float, float],
        seed: int,
        window_length: int,
    ) -> tuple[
        tuple[CaptureRecord, ...],
        tuple[CaptureRecord, ...],
        tuple[CaptureRecord, ...],
    ]:
        groups_by_emitter: dict[
            str, dict[tuple[str, ...], list[CaptureRecord]]
        ] = defaultdict(lambda: defaultdict(list))
        for capture in self.captures:
            groups_by_emitter[capture.emitter_id][capture.split_group_id].append(capture)

        assigned: list[list[CaptureRecord]] = [[], [], []]
        positive_indices = tuple(index for index, ratio in enumerate(ratios) if ratio > 0)
        for emitter_id in sorted(groups_by_emitter):
            groups = groups_by_emitter[emitter_id]
            if len(groups) < len(positive_indices):
                raise SignalValidationError(
                    f"emitter {emitter_id!r} has {len(groups)} split group(s), but "
                    f"{len(positive_indices)} non-empty splits were requested"
                )
            weights = {
                key: sum(capture.sample_count for capture in captures)
                for key, captures in groups.items()
            }
            usable_groups = {
                key
                for key, captures in groups.items()
                if any(capture.sample_count >= window_length for capture in captures)
            }
            if len(usable_groups) < len(positive_indices):
                raise SignalValidationError(
                    f"emitter {emitter_id!r} has {len(usable_groups)} split group(s) "
                    f"with usable windows of length {window_length}, but "
                    f"{len(positive_indices)} non-empty splits were requested"
                )
            ordered_keys = sorted(
                groups,
                key=lambda key: (-weights[key], _seeded_group_digest(seed, key), key),
            )
            total_weight = sum(weights.values())
            targets = tuple(total_weight * ratio for ratio in ratios)
            loads = [0, 0, 0]
            usable_group_counts = [0, 0, 0]
            usable_groups_remaining = len(usable_groups)
            group_assignments: dict[tuple[str, ...], int] = {}
            for group_id in ordered_keys:
                uncovered_splits = [
                    index
                    for index in positive_indices
                    if usable_group_counts[index] == 0
                ]
                group_is_usable = group_id in usable_groups
                candidates = (
                    uncovered_splits
                    if group_is_usable
                    and usable_groups_remaining == len(uncovered_splits)
                    else positive_indices
                )
                split_index = min(
                    candidates,
                    key=lambda index: _assignment_score(
                        loads,
                        targets,
                        weights[group_id],
                        index,
                        positive_indices,
                        seed,
                        emitter_id,
                        group_id,
                    ),
                )
                group_assignments[group_id] = split_index
                loads[split_index] += weights[group_id]
                if group_is_usable:
                    usable_group_counts[split_index] += 1
                    usable_groups_remaining -= 1
            group_assignments = _refine_group_balance(
                group_assignments,
                weights,
                usable_groups,
                targets,
                positive_indices,
                seed,
                emitter_id,
            )
            for group_id, split_index in group_assignments.items():
                assigned[split_index].extend(groups[group_id])

        return (
            tuple(sorted(assigned[0], key=lambda capture: capture.capture_id)),
            tuple(sorted(assigned[1], key=lambda capture: capture.capture_id)),
            tuple(sorted(assigned[2], key=lambda capture: capture.capture_id)),
        )


def _validated_ratios(ratios: tuple[float, float, float]) -> tuple[float, float, float]:
    if not isinstance(ratios, (tuple, list)) or len(ratios) != 3:
        raise SignalValidationError(
            f"ratios must contain train, validation, and test values, got {ratios!r}"
        )
    try:
        values = tuple(float(ratio) for ratio in ratios)
    except (TypeError, ValueError) as error:
        raise SignalValidationError(f"ratios must be numeric, got {ratios!r}") from error
    if any(not math.isfinite(ratio) or ratio < 0 for ratio in values):
        raise SignalValidationError(
            f"ratios must be finite and non-negative, got {ratios!r}"
        )
    if not math.isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise SignalValidationError(f"ratios must sum to 1.0, got {sum(values):.12g}")
    return values[0], values[1], values[2]


def _positive_integer(value: object, path: Path, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise SignalValidationError(
            f"{path}: {field} must be a positive integer, got {value!r}"
        )
    return value


def _nonnegative_integer(value: object, path: Path, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SignalValidationError(
            f"{path}: {field} must be a non-negative integer, got {value!r}"
        )
    return value


def _seeded_group_digest(seed: int, key: tuple[str, ...]) -> bytes:
    identity = "\0".join((str(seed), *key))
    return hashlib.sha256(identity.encode("utf-8")).digest()


def _assignment_score(
    loads: list[int],
    targets: tuple[float, float, float],
    group_weight: int,
    candidate: int,
    positive_indices: tuple[int, ...],
    seed: int,
    emitter_id: str,
    group_id: tuple[str, ...],
) -> tuple[float, bytes]:
    trial_loads = loads.copy()
    trial_loads[candidate] += group_weight
    error = sum(
        ((trial_loads[index] - targets[index]) / targets[index]) ** 2
        for index in positive_indices
    )
    split_name = ("train", "validation", "test")[candidate]
    identity = "\0".join((str(seed), emitter_id, *group_id, split_name))
    return error, hashlib.sha256(identity.encode("utf-8")).digest()


def _refine_group_balance(
    assignments: dict[tuple[str, ...], int],
    weights: dict[tuple[str, ...], int],
    usable_groups: set[tuple[str, ...]],
    targets: tuple[float, float, float],
    positive_indices: tuple[int, ...],
    seed: int,
    emitter_id: str,
) -> dict[tuple[str, ...], int]:
    """Improve small greedy partitions with bounded one/two-group exchanges."""

    if len(assignments) > 20:
        return assignments
    refined = assignments.copy()

    for _ in range(len(refined)):
        members = {
            index: tuple(sorted(key for key, value in refined.items() if value == index))
            for index in positive_indices
        }
        loads = [0, 0, 0]
        for group_id, split_index in refined.items():
            loads[split_index] += weights[group_id]
        current_error = sum(
            ((loads[index] - targets[index]) / targets[index]) ** 2
            for index in positive_indices
        )
        if current_error <= 1e-15:
            break
        best: tuple[
            float,
            bytes,
            int,
            int,
            tuple[tuple[str, ...], ...],
            tuple[tuple[str, ...], ...],
        ] | None = None

        for left_position, left_split in enumerate(positive_indices):
            for right_split in positive_indices[left_position + 1 :]:
                left_choices = _small_group_choices(members[left_split])
                right_choices = _small_group_choices(members[right_split])
                for moving_left in left_choices:
                    for moving_right in right_choices:
                        if not moving_left and not moving_right:
                            continue
                        next_left = (
                            set(members[left_split]) - set(moving_left)
                        ) | set(moving_right)
                        next_right = (
                            set(members[right_split]) - set(moving_right)
                        ) | set(moving_left)
                        if (
                            not next_left
                            or not next_right
                            or not usable_groups.intersection(next_left)
                            or not usable_groups.intersection(next_right)
                        ):
                            continue
                        trial_loads = loads.copy()
                        delta = sum(weights[key] for key in moving_right) - sum(
                            weights[key] for key in moving_left
                        )
                        trial_loads[left_split] += delta
                        trial_loads[right_split] -= delta
                        error = sum(
                            ((trial_loads[index] - targets[index]) / targets[index]) ** 2
                            for index in positive_indices
                        )
                        if error >= current_error - 1e-15:
                            continue
                        identity = repr(
                            (
                                seed,
                                emitter_id,
                                left_split,
                                right_split,
                                moving_left,
                                moving_right,
                            )
                        )
                        candidate = (
                            error,
                            hashlib.sha256(identity.encode("utf-8")).digest(),
                            left_split,
                            right_split,
                            moving_left,
                            moving_right,
                        )
                        if best is None or candidate[:2] < best[:2]:
                            best = candidate

        if best is None:
            break
        _, _, left_split, right_split, moving_left, moving_right = best
        for group_id in moving_left:
            refined[group_id] = right_split
        for group_id in moving_right:
            refined[group_id] = left_split

    final_loads = [0, 0, 0]
    for group_id, split_index in refined.items():
        final_loads[split_index] += weights[group_id]
    final_error = sum(
        ((final_loads[index] - targets[index]) / targets[index]) ** 2
        for index in positive_indices
    )
    return refined if final_error <= 1e-15 else assignments


def _small_group_choices(
    groups: tuple[tuple[str, ...], ...],
) -> tuple[tuple[tuple[str, ...], ...], ...]:
    return ((), *((group,) for group in groups), *combinations(groups, 2))


def _decode_window(
    capture: CaptureRecord,
    *,
    start: int,
    stop: int,
    normalization: str,
) -> SignalWindow:
    if normalization not in {"none", "unit_power"}:
        raise SignalValidationError(
            f"normalization must be 'none' or 'unit_power', got {normalization!r}"
        )
    if start < 0 or stop <= start or stop > capture.sample_count:
        raise SignalValidationError(
            f"{capture.capture_path}: window [{start}, {stop}) is outside capture range "
            f"[0, {capture.sample_count})"
        )

    try:
        mapped = np.memmap(
            capture.capture_path,
            dtype=np.dtype(capture.encoding.component_dtype),
            mode="r",
            offset=(capture.source_sample_start + start)
            * capture.encoding.bytes_per_sample,
            shape=(stop - start, 2),
        )
        try:
            iq_values = np.empty((2, stop - start), dtype=np.float32)
            i_column, q_column = (
                (0, 1) if capture.encoding.component_order == "IQ" else (1, 0)
            )
            for target, source in ((0, i_column), (1, q_column)):
                if (
                    capture.encoding.zero_point == 0.0
                    and capture.encoding.scale == 1.0
                ):
                    np.copyto(iq_values[target], mapped[:, source], casting="unsafe")
                else:
                    converted = mapped[:, source].astype(np.float64, copy=True)
                    converted -= capture.encoding.zero_point
                    converted *= capture.encoding.scale
                    np.copyto(iq_values[target], converted, casting="unsafe")
            iq = torch.from_numpy(iq_values)
        finally:
            mapped._mmap.close()
    except (OSError, ValueError) as error:
        raise SignalValidationError(
            f"{capture.capture_path}: cannot decode window [{start}, {stop}): {error}"
        ) from error

    if not torch.isfinite(iq).all():
        raise SignalValidationError(
            f"{capture.capture_path}: window [{start}, {stop}) contains non-finite I/Q values"
        )
    if normalization == "unit_power":
        peak = iq.abs().max()
        if peak > 0:
            iq.div_(peak)
            power = iq.square().sum(dim=0).mean()
            iq.mul_(power.rsqrt())

    return SignalWindow(
        iq=iq,
        capture=capture,
        window_start=start,
        window_stop=stop,
    )


from ._genesys import load_genesys_hovering  # noqa: E402


__all__ = [
    "CaptureRecord",
    "IQEncoding",
    "SignalBatch",
    "SignalCorpus",
    "SignalSplits",
    "SignalValidationError",
    "SignalWindow",
    "WindowDataset",
    "collate_signal_windows",
    "load_genesys_hovering",
]
