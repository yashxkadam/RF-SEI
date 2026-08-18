"""Format-neutral, leakage-safe I/Q capture and window pipelines."""

from __future__ import annotations

import hashlib
import math
import operator
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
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
        object.__setattr__(self, "component_dtype", dtype.str)
        object.__setattr__(self, "component_order", order)
        object.__setattr__(self, "scale", float(self.scale))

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


class WindowDataset(torch.utils.data.Dataset[SignalWindow]):
    """A lazily decoded set of fixed-length windows."""

    def __init__(
        self,
        captures: tuple[CaptureRecord, ...],
        *,
        window_length: int,
        stride: int,
        normalization: str,
    ) -> None:
        if normalization not in {"none", "unit_power"}:
            raise SignalValidationError(
                f"normalization must be 'none' or 'unit_power', got {normalization!r}"
            )
        self.captures = captures
        self.window_length = window_length
        self.stride = stride
        self.normalization = normalization
        cumulative_windows: list[int] = []
        total_windows = 0
        for capture in captures:
            if capture.sample_count >= window_length:
                total_windows += 1 + (capture.sample_count - window_length) // stride
            cumulative_windows.append(total_windows)
        self._cumulative_windows = tuple(cumulative_windows)
        self._window_count = total_windows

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
        file_sizes: dict[Path, int] = {}
        intervals: dict[Path, list[tuple[int, int, CaptureRecord]]] = defaultdict(list)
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

            if capture.capture_path not in file_sizes:
                try:
                    file_sizes[capture.capture_path] = capture.capture_path.stat().st_size
                except OSError as error:
                    raise SignalValidationError(
                        f"{capture.capture_path}: cannot access capture payload: "
                        f"{error.strerror}"
                    ) from error
            file_size = file_sizes[capture.capture_path]
            bytes_per_sample = capture.encoding.bytes_per_sample
            byte_start = capture.source_sample_start * bytes_per_sample
            byte_stop = byte_start + capture.sample_count * bytes_per_sample
            if byte_stop > file_size:
                raise SignalValidationError(
                    f"{capture.capture_path}: capture {capture.capture_id!r} needs bytes "
                    f"[{byte_start}, {byte_stop}), but file size is {file_size} bytes"
                )
            intervals[capture.capture_path].append((byte_start, byte_stop, capture))

        for path, source_intervals in intervals.items():
            active: list[tuple[int, CaptureRecord]] = []
            for start, stop, capture in sorted(
                source_intervals, key=lambda item: (item[0], item[1], item[2].capture_id)
            ):
                active = [(end, other) for end, other in active if end > start]
                for _, other in active:
                    if other.split_group_id != capture.split_group_id:
                        raise SignalValidationError(
                            f"{path}: captures {other.capture_id!r} and "
                            f"{capture.capture_id!r} overlap but use different split groups"
                        )
                active.append((stop, capture))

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
        emitter, and never divides a ``split_group_id``. Tails shorter than
        ``window_length`` are dropped. ``normalization`` is ``"unit_power"`` or
        ``"none"``.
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
            split_ratios, seed
        )
        return SignalSplits(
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

    def _split_captures(
        self,
        ratios: tuple[float, float, float],
        seed: int,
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
            ordered_keys = sorted(
                groups,
                key=lambda key: (-weights[key], _seeded_group_digest(seed, key), key),
            )
            total_weight = sum(weights.values())
            targets = tuple(total_weight * ratio for ratio in ratios)
            loads = [0, 0, 0]
            group_counts = [0, 0, 0]
            for position, group_id in enumerate(ordered_keys):
                empty_splits = [
                    index for index in positive_indices if group_counts[index] == 0
                ]
                groups_remaining = len(ordered_keys) - position
                candidates = (
                    empty_splits
                    if groups_remaining == len(empty_splits)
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
                assigned[split_index].extend(groups[group_id])
                loads[split_index] += weights[group_id]
                group_counts[split_index] += 1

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
            np.copyto(iq_values[0], mapped[:, i_column], casting="unsafe")
            np.copyto(iq_values[1], mapped[:, q_column], casting="unsafe")
            iq = torch.from_numpy(iq_values)
        finally:
            mapped._mmap.close()
    except (OSError, ValueError) as error:
        raise SignalValidationError(
            f"{capture.capture_path}: cannot decode window [{start}, {stop}): {error}"
        ) from error

    if capture.encoding.scale != 1.0:
        iq.mul_(capture.encoding.scale)

    if not torch.isfinite(iq).all():
        raise SignalValidationError(
            f"{capture.capture_path}: window [{start}, {stop}) contains non-finite I/Q values"
        )
    if normalization == "unit_power":
        power = iq.square().sum(dim=0).mean()
        if power > 0:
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
    "SignalCorpus",
    "SignalSplits",
    "SignalValidationError",
    "SignalWindow",
    "WindowDataset",
    "load_genesys_hovering",
]
