"""Concrete ingestion for the GENESYS hovering-UAV capture layout."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping

from . import (
    CaptureRecord,
    IQEncoding,
    SignalCorpus,
    SignalValidationError,
    _nonnegative_integer,
    _positive_integer,
)

_CAPTURE_NAME = re.compile(
    r"^(?P<uav>uav[1-7])_(?P<distance>6ft|9ft|12ft|15ft)_"
    r"burst(?P<burst>[1-4])_(?P<transmission>[1-9][0-9]*)$"
)
_ENCODING = IQEncoding(component_dtype="<f2", component_order="IQ")


def load_genesys_hovering(root: str | Path) -> SignalCorpus:
    """Validate and index the GENESYS hovering-UAV JSON/binary pairs."""

    dataset_root = Path(root).expanduser().resolve()
    if not dataset_root.exists():
        raise SignalValidationError(f"{dataset_root}: dataset directory does not exist")
    if not dataset_root.is_dir():
        raise SignalValidationError(f"{dataset_root}: dataset root is not a directory")

    json_files = {path.stem: path for path in dataset_root.glob("*.json")}
    binary_files = {path.stem: path for path in dataset_root.glob("*.bin")}
    if orphan_binary_stems := sorted(binary_files.keys() - json_files.keys()):
        orphan = binary_files[orphan_binary_stems[0]].resolve()
        raise SignalValidationError(f"{orphan}: missing matching .json metadata file")
    if orphan_metadata_stems := sorted(json_files.keys() - binary_files.keys()):
        orphan = json_files[orphan_metadata_stems[0]].resolve()
        raise SignalValidationError(f"{orphan}: missing matching .bin capture file")
    if not json_files:
        raise SignalValidationError(
            f"{dataset_root}: no paired .json/.bin captures found"
        )

    records = tuple(_read_record(json_files[stem]) for stem in sorted(json_files))
    _validate_physical_identities(records)
    return SignalCorpus(records)


def _read_record(metadata_path: Path) -> CaptureRecord:
    try:
        return _parse_record(metadata_path)
    except SignalValidationError:
        raise
    except json.JSONDecodeError as error:
        raise SignalValidationError(
            f"{metadata_path}: invalid JSON at line {error.lineno}, column {error.colno}: "
            f"{error.msg}"
        ) from error
    except UnicodeDecodeError as error:
        raise SignalValidationError(
            f"{metadata_path}: capture metadata is not valid UTF-8: {error}"
        ) from error
    except RecursionError as error:
        raise SignalValidationError(
            f"{metadata_path}: capture metadata is nested too deeply: {error}"
        ) from error
    except ValueError as error:
        raise SignalValidationError(
            f"{metadata_path}: capture metadata contains an invalid JSON value: {error}"
        ) from error
    except KeyError as error:
        raise SignalValidationError(
            f"{metadata_path}: missing required metadata field {error.args[0]!r}"
        ) from error
    except (TypeError, AttributeError) as error:
        raise SignalValidationError(
            f"{metadata_path}: metadata has an invalid object or value type: {error}"
        ) from error
    except OSError as error:
        raise SignalValidationError(
            f"{metadata_path}: cannot read capture metadata: {error.strerror}"
        ) from error


def _parse_record(metadata_path: Path) -> CaptureRecord:
    match = _CAPTURE_NAME.fullmatch(metadata_path.stem)
    if match is None:
        raise SignalValidationError(
            f"{metadata_path}: filename must match "
            "uavN_DISTANCEft_burstN_TRANSMISSION"
        )

    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    capture = _mapping(document, "captures", metadata_path)
    global_metadata = _mapping(document, "global", metadata_path)
    annotations = _mapping(document, "annotations", metadata_path)
    transmitter = _mapping(annotations, "transmitter", metadata_path)
    receiver = _mapping(annotations, "receiver", metadata_path)

    datatype = global_metadata["core:datatype"]
    if datatype != "cf16_le":
        raise SignalValidationError(
            f"{metadata_path}: global.core:datatype must be 'cf16_le', got {datatype!r}"
        )

    filename_uav = match.group("uav")
    metadata_uav = _nonempty_string(
        transmitter["core:UAV"], metadata_path, "annotations.transmitter.core:UAV"
    )
    if metadata_uav != filename_uav:
        raise SignalValidationError(
            f"{metadata_path}: filename UAV {filename_uav!r} does not match "
            f"metadata UAV {metadata_uav!r}"
        )
    filename_distance = match.group("distance")
    metadata_distance = _nonempty_string(
        annotations["core:distance"], metadata_path, "annotations.core:distance"
    )
    if metadata_distance != filename_distance:
        raise SignalValidationError(
            f"{metadata_path}: filename distance {filename_distance!r} does not match "
            f"metadata distance {metadata_distance!r}"
        )

    filename_transmission = int(match.group("transmission"))
    metadata_transmission = _positive_integer(
        capture["core:transmission_number"],
        metadata_path,
        "captures.core:transmission_number",
    )
    if metadata_transmission != filename_transmission:
        raise SignalValidationError(
            f"{metadata_path}: filename transmission {filename_transmission} does not "
            f"match metadata transmission {metadata_transmission!r}"
        )

    sample_count = _positive_integer(
        annotations["core:sample_count"],
        metadata_path,
        "annotations.core:sample_count",
    )
    sample_rate = _positive_integer(
        global_metadata["core:sample_rate"],
        metadata_path,
        "global.core:sample_rate",
    )
    center_frequency = _positive_integer(
        capture["core:center_frequency"],
        metadata_path,
        "captures.core:center_frequency",
    )
    capture_start = _nonnegative_integer(
        capture["core:sample_start"], metadata_path, "captures.core:sample_start"
    )
    annotation_start = _nonnegative_integer(
        annotations["core:sample_start"],
        metadata_path,
        "annotations.core:sample_start",
    )
    if capture_start != annotation_start:
        raise SignalValidationError(
            f"{metadata_path}: capture sample start {capture_start} does not match "
            f"annotation sample start {annotation_start}"
        )
    if capture_start != 0:
        raise SignalValidationError(
            f"{metadata_path}: per-file GENESYS capture sample start must be 0, "
            f"got {capture_start}"
        )

    emitter_id = _nonempty_string(
        transmitter["core:device_id_genesys_lab"],
        metadata_path,
        "annotations.transmitter.core:device_id_genesys_lab",
    )
    protocol = _nonempty_string(
        annotations["core:protocol"], metadata_path, "annotations.core:protocol"
    )
    receiver_values = {
        "radio": _nonempty_string(
            receiver["core:radio"], metadata_path, "annotations.receiver.core:radio"
        ),
        "antenna_model": _nonempty_string(
            receiver["core:antenna_model"],
            metadata_path,
            "annotations.receiver.core:antenna_model",
        ),
        "antenna_make": _nonempty_string(
            receiver["core:antenna_make"],
            metadata_path,
            "annotations.receiver.core:antenna_make",
        ),
        "daughter_board": _nonempty_string(
            receiver["core:daughter_board"],
            metadata_path,
            "annotations.receiver.core:daughter_board",
        ),
    }

    capture_path = metadata_path.with_suffix(".bin").resolve()
    expected_size = sample_count * _ENCODING.bytes_per_sample
    try:
        actual_size = capture_path.stat().st_size
    except OSError as error:
        raise SignalValidationError(
            f"{capture_path}: cannot access capture payload: {error.strerror}"
        ) from error
    if actual_size != expected_size:
        raise SignalValidationError(
            f"{capture_path}: binary size mismatch; expected {expected_size} bytes "
            f"for {sample_count} complex samples, got {actual_size} bytes"
        )

    burst = int(match.group("burst"))
    return CaptureRecord(
        capture_id=metadata_path.stem,
        capture_path=capture_path,
        emitter_id=emitter_id,
        split_group_id=(metadata_uav, metadata_distance, f"burst{burst}"),
        sample_count=sample_count,
        sample_rate=sample_rate,
        center_frequency=center_frequency,
        encoding=_ENCODING,
        metadata={
            "dataset": "genesys-hovering-uavs",
            "metadata_path": str(metadata_path.resolve()),
            "device_id_genesys_lab": emitter_id,
            "uav": metadata_uav,
            "distance": metadata_distance,
            "burst": burst,
            "transmission_number": metadata_transmission,
            "protocol": protocol,
            "receiver": receiver_values,
        },
    )


def _mapping(parent: object, key: str, path: Path) -> Mapping[str, object]:
    if not isinstance(parent, Mapping):
        raise SignalValidationError(f"{path}: metadata root must be a JSON object")
    value = parent[key]
    if not isinstance(value, Mapping):
        raise SignalValidationError(f"{path}: metadata field {key!r} must be an object")
    return value


def _nonempty_string(value: object, path: Path, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SignalValidationError(
            f"{path}: {field} must be a non-empty string, got {value!r}"
        )
    return value


def _validate_physical_identities(records: tuple[CaptureRecord, ...]) -> None:
    by_uav: dict[str, CaptureRecord] = {}
    by_emitter: dict[str, CaptureRecord] = {}
    for record in records:
        uav = str(record.metadata["uav"])
        if previous := by_uav.get(uav):
            if previous.emitter_id != record.emitter_id:
                raise SignalValidationError(
                    f"{record.capture_path}: UAV {uav!r} maps to emitter "
                    f"{record.emitter_id!r}, but {previous.capture_path} maps it to "
                    f"emitter {previous.emitter_id!r}"
                )
        else:
            by_uav[uav] = record

        if previous := by_emitter.get(record.emitter_id):
            previous_uav = str(previous.metadata["uav"])
            if previous_uav != uav:
                raise SignalValidationError(
                    f"{record.capture_path}: emitter {record.emitter_id!r} maps to UAV "
                    f"{uav!r}, but {previous.capture_path} maps it to UAV "
                    f"{previous_uav!r}"
                )
        else:
            by_emitter[record.emitter_id] = record
