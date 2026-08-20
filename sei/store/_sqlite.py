"""Small SQLite-backed persistence boundary for :mod:`sei.model`."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import sqlite3
from collections.abc import Hashable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Self

import numpy as np
import torch
from torch import Tensor

from sei.model import (
    EmitterModel,
    EmitterModelState,
    Identification,
    ThresholdStatistics,
)
from sei.model._emitter import _migrate_model_state

_STORE_SCHEMA_VERSION = 2
_LEGACY_STORE_SCHEMA_VERSION = 1
_META_CALIBRATOR_TENSOR_PREFIX = "__meta_calibrator__."
_META_CALIBRATOR_TRAINED_KEY = "__meta_calibrator_trained__"
_STORE_TABLES = frozenset(
    {
        "emitters",
        "model_states",
        "encoder_tensors",
        "model_prototypes",
        "prototype_versions",
        "enrollments",
        "identifications",
    }
)
_STORE_COLUMNS = {
    "emitters": (
        "emitter_key",
        "emitter_id_json",
        "metadata_json",
        "first_seen_at",
        "last_seen_at",
    ),
    "model_states": (
        "model_version",
        "model_schema_version",
        "encoder_version",
        "encoder_frozen",
        "prototype_count",
        "base_emitters_json",
        "threshold_json",
        "configuration_json",
        "reproducibility_json",
    ),
    "encoder_tensors": (
        "model_version",
        "ordinal",
        "name",
        "dtype",
        "shape_json",
        "tensor_data",
        "checksum",
    ),
    "model_prototypes": (
        "model_version",
        "ordinal",
        "emitter_key",
        "emitter_id_json",
        "encoder_version",
        "dtype",
        "shape_json",
        "tensor_data",
        "checksum",
    ),
    "prototype_versions": (
        "emitter_key",
        "prototype_version",
        "model_version",
        "encoder_version",
        "dtype",
        "shape_json",
        "tensor_data",
        "checksum",
    ),
    "enrollments": (
        "emitter_key",
        "prototype_version",
        "observed_at",
        "provenance_json",
    ),
    "identifications": (
        "observation_id",
        "model_version",
        "encoder_version",
        "observed_at",
        "known",
        "predicted_emitter_key",
        "predicted_emitter_json",
        "nearest_emitter_key",
        "nearest_emitter_json",
        "distance",
        "threshold",
        "provenance_json",
    ),
}
_STORE_PRIMARY_KEYS = {
    "emitters": ("emitter_key",),
    "model_states": ("model_version",),
    "encoder_tensors": ("model_version", "name"),
    "model_prototypes": ("model_version", "emitter_key"),
    "prototype_versions": ("emitter_key", "prototype_version"),
    "enrollments": ("emitter_key", "prototype_version"),
    "identifications": ("observation_id",),
}
_STORE_UNIQUE_KEYS = {
    "emitters": frozenset({("emitter_id_json",)}),
    "model_states": frozenset({("model_version", "encoder_version")}),
    "encoder_tensors": frozenset({("model_version", "ordinal")}),
    "model_prototypes": frozenset(
        {
            ("model_version", "ordinal"),
            ("model_version", "emitter_key", "encoder_version"),
        }
    ),
    "prototype_versions": frozenset(),
    "enrollments": frozenset(),
    "identifications": frozenset(),
}
_STORE_FOREIGN_KEYS = {
    "emitters": frozenset(),
    "model_states": frozenset(),
    "encoder_tensors": frozenset(
        {("model_states", ("model_version",), ("model_version",), "RESTRICT")}
    ),
    "model_prototypes": frozenset(
        {
            ("model_states", ("model_version",), ("model_version",), "RESTRICT"),
            ("emitters", ("emitter_key",), ("emitter_key",), "RESTRICT"),
            (
                "model_states",
                ("model_version", "encoder_version"),
                ("model_version", "encoder_version"),
                "RESTRICT",
            ),
        }
    ),
    "prototype_versions": frozenset(
        {
            ("emitters", ("emitter_key",), ("emitter_key",), "RESTRICT"),
            (
                "model_prototypes",
                ("model_version", "emitter_key", "encoder_version"),
                ("model_version", "emitter_key", "encoder_version"),
                "RESTRICT",
            ),
        }
    ),
    "enrollments": frozenset(
        {
            (
                "prototype_versions",
                ("emitter_key", "prototype_version"),
                ("emitter_key", "prototype_version"),
                "RESTRICT",
            )
        }
    ),
    "identifications": frozenset(
        {
            (
                "model_prototypes",
                ("model_version", "nearest_emitter_key", "encoder_version"),
                ("model_version", "emitter_key", "encoder_version"),
                "RESTRICT",
            ),
            (
                "model_prototypes",
                ("model_version", "predicted_emitter_key", "encoder_version"),
                ("model_version", "emitter_key", "encoder_version"),
                "RESTRICT",
            ),
        }
    ),
}
_TENSOR_DTYPES: dict[str, tuple[torch.dtype, np.dtype[Any]]] = {
    "bool": (torch.bool, np.dtype("|b1")),
    "uint8": (torch.uint8, np.dtype("|u1")),
    "int8": (torch.int8, np.dtype("|i1")),
    "int16": (torch.int16, np.dtype("<i2")),
    "int32": (torch.int32, np.dtype("<i4")),
    "int64": (torch.int64, np.dtype("<i8")),
    "float16": (torch.float16, np.dtype("<f2")),
    "float32": (torch.float32, np.dtype("<f4")),
    "float64": (torch.float64, np.dtype("<f8")),
}
_TORCH_DTYPE_NAMES = {
    torch_dtype: name for name, (torch_dtype, _) in _TENSOR_DTYPES.items()
}


class StoreError(Exception):
    """Base class for store-specific failures."""


class StoreConflictError(StoreError):
    """Raised when an immutable stored identity already exists."""


class StoreValidationError(StoreError, ValueError):
    """Raised when caller-supplied state or history is invalid."""


class StoreCompatibilityError(StoreValidationError):
    """Raised when a prototype and encoder do not belong together."""


class StoreNotFoundError(StoreError):
    """Raised when a requested immutable record does not exist."""


class StoreCorruptionError(StoreError):
    """Raised when persisted data cannot be safely reconstructed."""


class UnsupportedStoreVersionError(StoreError):
    """Raised when a database uses a newer or unknown store schema."""


@dataclass(frozen=True, slots=True)
class Emitter:
    """A physical emitter and user-supplied JSON metadata."""

    emitter_id: Hashable
    metadata: Mapping[str, Any]
    first_seen_at: datetime | None
    last_seen_at: datetime | None


@dataclass(frozen=True, slots=True)
class Enrollment:
    """One immutable enrollment and its versioned model-owned prototype."""

    emitter_id: Hashable
    prototype_version: int
    model_version: str
    encoder_version: str
    prototype: Tensor
    observed_at: datetime
    provenance: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class IdentificationRecord:
    """One persisted known or unknown open-set decision."""

    observation_id: int
    model_version: str
    encoder_version: str
    observed_at: datetime
    known: bool
    predicted_emitter: Hashable | None
    nearest_emitter: Hashable
    distance: float
    threshold: float
    provenance: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class EmitterHistory:
    """Enrollment and known-identification history for one physical emitter."""

    emitter: Emitter
    enrollments: tuple[Enrollment, ...]
    identifications: tuple[IdentificationRecord, ...]


@dataclass(frozen=True, slots=True)
class _EncodedTensor:
    dtype: str
    shape_json: str
    data: bytes
    checksum: str


class SQLiteStore:
    """Persist model state and observation history in one SQLite database."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    @classmethod
    def open(cls, path: str | Path) -> Self:
        """Open or create a store at *path*."""

        try:
            connection = sqlite3.connect(path)
        except sqlite3.DatabaseError as error:
            raise StoreError(f"could not open SQLite store: {error}") from error
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (
                0,
                _LEGACY_STORE_SCHEMA_VERSION,
                _STORE_SCHEMA_VERSION,
            ):
                raise UnsupportedStoreVersionError(
                    f"unsupported store schema {version}; expected "
                    f"{_STORE_SCHEMA_VERSION}"
                )
            if version == 0:
                existing = _schema_objects(connection)
                if existing:
                    raise StoreCorruptionError(
                        "database has schema version 0 but is not empty"
                    )
                _create_schema(connection)
            elif version == _LEGACY_STORE_SCHEMA_VERSION:
                _verify_schema(connection)
                _migrate_store_schema_v1_to_v2(connection)
            _verify_schema(connection)
        except StoreError:
            if connection.in_transaction:
                connection.rollback()
            connection.close()
            raise
        except sqlite3.DatabaseError as error:
            if connection.in_transaction:
                connection.rollback()
            connection.close()
            raise StoreCorruptionError(
                f"could not open SQLite store schema: {error}"
            ) from error
        return cls(connection)

    def close(self) -> None:
        """Close the underlying database connection."""

        self._connection.close()

    def upsert_emitter(
        self,
        emitter_id: Hashable,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Emitter:
        """Create an emitter or replace its metadata."""

        emitter_key, emitter_json = _encode_emitter_id(emitter_id)
        if metadata is None:
            with self._connection:
                self._connection.execute(
                    """
                    INSERT OR IGNORE INTO emitters (
                        emitter_key, emitter_id_json, metadata_json
                    ) VALUES (?, ?, '{}')
                    """,
                    (emitter_key, emitter_json),
                )
        else:
            encoded_metadata = _dump_json_mapping(metadata, "metadata")
            with self._connection:
                self._connection.execute(
                    """
                    INSERT INTO emitters (
                        emitter_key, emitter_id_json, metadata_json
                    ) VALUES (?, ?, ?)
                    ON CONFLICT (emitter_key) DO UPDATE
                    SET emitter_id_json = excluded.emitter_id_json,
                        metadata_json = excluded.metadata_json
                    """,
                    (emitter_key, emitter_json, encoded_metadata),
                )
        emitter = self.get_emitter(emitter_id)
        assert emitter is not None
        return emitter

    def get_emitter(self, emitter_id: Hashable) -> Emitter | None:
        """Return one physical emitter, if present."""

        emitter_key, _ = _encode_emitter_id(emitter_id)
        row = self._connection.execute(
            """
            SELECT emitter_key, emitter_id_json, metadata_json,
                   first_seen_at, last_seen_at
            FROM emitters
            WHERE emitter_key = ?
            """,
            (emitter_key,),
        ).fetchone()
        if row is None:
            return None
        try:
            return _emitter_from_row(row)
        except (KeyError, OverflowError, TypeError, ValueError) as error:
            raise StoreCorruptionError(
                f"stored emitter {emitter_id!r} is corrupt: {error}"
            ) from error

    def list_emitters(self) -> tuple[Emitter, ...]:
        """List physical emitters in stable encoded-ID order."""

        try:
            return tuple(
                _emitter_from_row(row)
                for row in self._connection.execute(
                    """
                    SELECT emitter_key, emitter_id_json, metadata_json,
                           first_seen_at, last_seen_at
                    FROM emitters
                    ORDER BY emitter_key
                    """
                )
            )
        except (KeyError, OverflowError, TypeError, ValueError) as error:
            raise StoreCorruptionError(
                f"stored emitter collection is corrupt: {error}"
            ) from error

    def save_model_state(
        self, model_version: str, state: EmitterModelState
    ) -> None:
        """Atomically save one immutable, caller-versioned model snapshot."""

        model_version = _validated_nonempty_string(
            model_version, "model_version"
        )
        if not isinstance(state, EmitterModelState):
            raise TypeError("state must be an EmitterModelState")
        state = _migrate_model_state(state)
        EmitterModel.from_state(state, device="cpu")

        base_emitters_json = _encode_emitter_ids(state.base_emitters)
        threshold_json = _encode_threshold(state.threshold_statistics)
        stored_configuration = dict(state.configuration)
        stored_configuration[_META_CALIBRATOR_TRAINED_KEY] = (
            state.meta_calibrator_trained
        )
        configuration_json = _dump_json_mapping(
            stored_configuration, "model configuration"
        )
        reproducibility_json = _dump_json_mapping(
            state.reproducibility, "model reproducibility metadata"
        )
        encoder_tensors = [
            (
                position,
                name,
                _encode_tensor(
                    tensor,
                    identity=_tensor_identity(
                        "encoder",
                        model_version,
                        state.encoder_version,
                        position,
                        name,
                    ),
                ),
            )
            for position, (name, tensor) in enumerate(
                state.encoder_parameters.items()
            )
        ]
        if state.meta_calibrator_parameters is not None:
            offset = len(encoder_tensors)
            encoder_tensors.extend(
                (
                    offset + position,
                    f"{_META_CALIBRATOR_TENSOR_PREFIX}{name}",
                    _encode_tensor(
                        tensor,
                        identity=_tensor_identity(
                            "encoder",
                            model_version,
                            state.encoder_version,
                            offset + position,
                            f"{_META_CALIBRATOR_TENSOR_PREFIX}{name}",
                        ),
                    ),
                )
                for position, (name, tensor) in enumerate(
                    state.meta_calibrator_parameters.items()
                )
            )
        prototypes = []
        for position, (emitter_id, tensor) in enumerate(state.prototypes.items()):
            emitter_key, emitter_json = _encode_emitter_id(emitter_id)
            prototypes.append(
                (
                    position,
                    emitter_key,
                    emitter_json,
                    _encode_tensor(
                        tensor,
                        identity=_tensor_identity(
                            "model-prototype",
                            model_version,
                            state.encoder_version,
                            position,
                            emitter_key,
                            emitter_json,
                        ),
                    ),
                )
            )

        with _write_transaction(
            self._connection, f"save model version {model_version!r}"
        ):
            if self._connection.execute(
                "SELECT 1 FROM model_states WHERE model_version = ?",
                (model_version,),
            ).fetchone() is not None:
                raise StoreConflictError(
                    f"model version {model_version!r} already exists"
                )
            self._connection.execute(
                """
                INSERT INTO model_states (
                    model_version,
                    model_schema_version,
                    encoder_version,
                    encoder_frozen,
                    prototype_count,
                    base_emitters_json,
                    threshold_json,
                    configuration_json,
                    reproducibility_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_version,
                    state.schema_version,
                    state.encoder_version,
                    int(state.encoder_frozen),
                    len(prototypes),
                    base_emitters_json,
                    threshold_json,
                    configuration_json,
                    reproducibility_json,
                ),
            )
            self._connection.executemany(
                """
                INSERT INTO encoder_tensors (
                    model_version, ordinal, name, dtype, shape_json,
                    tensor_data, checksum
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        model_version,
                        position,
                        name,
                        encoded.dtype,
                        encoded.shape_json,
                        sqlite3.Binary(encoded.data),
                        encoded.checksum,
                    )
                    for position, name, encoded in encoder_tensors
                ),
            )
            for position, emitter_key, emitter_json, encoded in prototypes:
                self._connection.execute(
                    """
                    INSERT OR IGNORE INTO emitters (
                        emitter_key, emitter_id_json, metadata_json
                    ) VALUES (?, ?, '{}')
                    """,
                    (emitter_key, emitter_json),
                )
                self._connection.execute(
                    """
                    INSERT INTO model_prototypes (
                        model_version, ordinal, emitter_key, emitter_id_json,
                        encoder_version, dtype, shape_json, tensor_data, checksum
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_version,
                        position,
                        emitter_key,
                        emitter_json,
                        state.encoder_version,
                        encoded.dtype,
                        encoded.shape_json,
                        sqlite3.Binary(encoded.data),
                        encoded.checksum,
                    ),
                )

    def load_model_state(self, model_version: str) -> EmitterModelState:
        """Load one snapshot, preserving tensor values and model metadata."""

        model_version = _validated_nonempty_string(
            model_version, "model_version"
        )
        try:
            return self._load_model_state(model_version)
        except StoreError:
            raise
        except (
            KeyError,
            OverflowError,
            RuntimeError,
            TypeError,
            ValueError,
            sqlite3.DatabaseError,
        ) as error:
            raise StoreCorruptionError(
                f"stored model version {model_version!r} is corrupt or "
                f"unsupported: {error}"
            ) from error

    def _load_model_state(self, model_version: str) -> EmitterModelState:
        row = self._connection.execute(
            """
            SELECT model_schema_version, encoder_version, encoder_frozen,
                   prototype_count, base_emitters_json, threshold_json,
                   configuration_json, reproducibility_json
            FROM model_states
            WHERE model_version = ?
            """,
            (model_version,),
        ).fetchone()
        if row is None:
            raise StoreNotFoundError(
                f"model version {model_version!r} is not stored"
            )
        expected_prototype_count = row["prototype_count"]
        if (
            type(expected_prototype_count) is not int
            or expected_prototype_count < 0
        ):
            raise ValueError("stored prototype count is invalid")

        encoder_parameters: dict[str, Tensor] = {}
        meta_calibrator_parameters: dict[str, Tensor] = {}
        for tensor_row in self._connection.execute(
            """
            SELECT ordinal, name, dtype, shape_json, tensor_data, checksum
            FROM encoder_tensors
            WHERE model_version = ?
            ORDER BY ordinal
            """,
            (model_version,),
        ):
            ordinal = tensor_row["ordinal"]
            name = tensor_row["name"]
            if type(ordinal) is not int or not isinstance(name, str):
                raise ValueError("stored encoder tensor identity is invalid")
            destination = encoder_parameters
            stored_name = name
            if name.startswith(_META_CALIBRATOR_TENSOR_PREFIX):
                name = name.removeprefix(_META_CALIBRATOR_TENSOR_PREFIX)
                if not name:
                    raise ValueError("stored meta-calibrator tensor name is empty")
                destination = meta_calibrator_parameters
            if name in destination:
                raise ValueError("stored model contains duplicate tensor names")
            destination[name] = _decode_tensor(
                tensor_row,
                identity=_tensor_identity(
                    "encoder",
                    model_version,
                    row["encoder_version"],
                    ordinal,
                    stored_name,
                ),
            )
        prototypes: dict[Hashable, Tensor] = {}
        for prototype_row in self._connection.execute(
            """
            SELECT ordinal, emitter_key, emitter_id_json, encoder_version,
                   dtype, shape_json, tensor_data, checksum
            FROM model_prototypes
            WHERE model_version = ?
            ORDER BY ordinal
            """,
            (model_version,),
        ):
            if prototype_row["encoder_version"] != row["encoder_version"]:
                raise ValueError(
                    "stored prototype encoder does not match its model encoder"
                )
            emitter_id = _decode_emitter_id(prototype_row["emitter_id_json"])
            emitter_key, emitter_json = _encode_emitter_id(emitter_id)
            if (
                prototype_row["emitter_key"] != emitter_key
                or prototype_row["emitter_id_json"] != emitter_json
            ):
                raise ValueError(
                    "stored prototype emitter ID does not match its emitter key"
                )
            if emitter_id in prototypes:
                raise ValueError("stored model contains duplicate emitter IDs")
            ordinal = prototype_row["ordinal"]
            if type(ordinal) is not int or ordinal != len(prototypes):
                raise ValueError("stored prototype ordinals are invalid")
            prototypes[emitter_id] = _decode_tensor(
                prototype_row,
                identity=_tensor_identity(
                    "model-prototype",
                    model_version,
                    row["encoder_version"],
                    ordinal,
                    emitter_key,
                    emitter_json,
                ),
            )
        if len(prototypes) != expected_prototype_count:
            raise ValueError("stored prototype count does not match its rows")
        if row["encoder_frozen"] not in (0, 1):
            raise ValueError("stored encoder_frozen flag is invalid")
        configuration = _load_json_mapping(row["configuration_json"])
        if row["model_schema_version"] == 1:
            if _META_CALIBRATOR_TRAINED_KEY in configuration:
                raise ValueError(
                    "schema 1 model cannot contain meta-calibrator training state"
                )
            meta_calibrator_trained = False
        else:
            if _META_CALIBRATOR_TRAINED_KEY not in configuration:
                raise ValueError("stored meta-calibrator training state is missing")
            meta_calibrator_trained = configuration.pop(
                _META_CALIBRATOR_TRAINED_KEY
            )
        state = EmitterModelState(
            schema_version=row["model_schema_version"],
            encoder_version=row["encoder_version"],
            encoder_frozen=bool(row["encoder_frozen"]),
            encoder_parameters=MappingProxyType(encoder_parameters),
            meta_calibrator_parameters=(
                MappingProxyType(meta_calibrator_parameters)
                if meta_calibrator_parameters
                else None
            ),
            meta_calibrator_trained=meta_calibrator_trained,
            base_emitters=_decode_emitter_ids(row["base_emitters_json"]),
            prototypes=MappingProxyType(prototypes),
            threshold_statistics=_decode_threshold(row["threshold_json"]),
            configuration=MappingProxyType(configuration),
            reproducibility=MappingProxyType(
                _load_json_mapping(row["reproducibility_json"])
            ),
        )
        state = _migrate_model_state(state)
        EmitterModel.from_state(state, device="cpu")
        return state

    def list_model_states(self) -> tuple[str, ...]:
        """List stored model versions in lexical order."""

        return tuple(
            row["model_version"]
            for row in self._connection.execute(
                "SELECT model_version FROM model_states ORDER BY model_version"
            )
        )

    def record_enrollment(
        self,
        model_version: str,
        emitter_id: Hashable,
        prototype: Tensor,
        *,
        encoder_version: str,
        observed_at: datetime,
        provenance: Mapping[str, Any],
    ) -> Enrollment:
        """Append an enrollment after matching it to a saved model prototype."""

        model_version = _validated_nonempty_string(
            model_version, "model_version"
        )
        encoder_version = _validated_nonempty_string(
            encoder_version, "encoder_version"
        )
        emitter_key, _ = _encode_emitter_id(emitter_id)
        observed_microseconds = _encode_timestamp(observed_at)
        provenance_json = _dump_provenance(provenance)
        if not isinstance(prototype, Tensor):
            raise StoreValidationError("prototype must be a torch.Tensor")
        state = self.load_model_state(model_version)
        if state.encoder_version != encoder_version:
            raise StoreCompatibilityError(
                f"incompatible encoder {encoder_version!r} for model "
                f"version {model_version!r}"
            )
        try:
            stored = state.prototypes[emitter_id]
        except KeyError as error:
            raise StoreCompatibilityError(
                f"emitter {emitter_id!r} has no prototype in model "
                f"{model_version!r}"
            ) from error
        if (
            stored.dtype is not prototype.dtype
            or stored.shape != prototype.shape
            or not torch.equal(stored, prototype.detach().cpu())
        ):
            raise StoreCompatibilityError(
                f"incompatible prototype for emitter {emitter_id!r} in "
                f"model {model_version!r}"
            )

        with _write_transaction(
            self._connection,
            f"record enrollment for model version {model_version!r}",
        ):
            next_version = self._connection.execute(
                """
                SELECT COALESCE(MAX(prototype_version), 0) + 1
                FROM prototype_versions
                WHERE emitter_key = ?
                """,
                (emitter_key,),
            ).fetchone()[0]
            supplied = _encode_tensor(
                prototype,
                identity=_tensor_identity(
                    "prototype-version",
                    emitter_key,
                    next_version,
                    model_version,
                    encoder_version,
                ),
            )
            self._connection.execute(
                """
                INSERT INTO prototype_versions (
                    emitter_key, prototype_version, model_version,
                    encoder_version, dtype, shape_json, tensor_data, checksum
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    emitter_key,
                    next_version,
                    model_version,
                    encoder_version,
                    supplied.dtype,
                    supplied.shape_json,
                    sqlite3.Binary(supplied.data),
                    supplied.checksum,
                ),
            )
            self._connection.execute(
                """
                INSERT INTO enrollments (
                    emitter_key, prototype_version, observed_at, provenance_json
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    emitter_key,
                    next_version,
                    observed_microseconds,
                    provenance_json,
                ),
            )
            _update_seen_bounds(
                self._connection, emitter_key, observed_microseconds
            )

        return Enrollment(
            emitter_id=emitter_id,
            prototype_version=next_version,
            model_version=model_version,
            encoder_version=encoder_version,
            prototype=prototype.detach().cpu().clone(),
            observed_at=_decode_timestamp(observed_microseconds),
            provenance=MappingProxyType(_load_provenance(provenance_json)),
        )

    def get_emitter_history(self, emitter_id: Hashable) -> EmitterHistory | None:
        """Return an emitter with enrollment and known encounter history."""

        try:
            return self._get_emitter_history(emitter_id)
        except StoreError:
            raise
        except (KeyError, OverflowError, TypeError, ValueError) as error:
            raise StoreCorruptionError(
                f"stored emitter history is corrupt: {error}"
            ) from error

    def _get_emitter_history(
        self, emitter_id: Hashable
    ) -> EmitterHistory | None:
        with _read_transaction(self._connection):
            return self._read_emitter_history(emitter_id)

    def _read_emitter_history(
        self, emitter_id: Hashable
    ) -> EmitterHistory | None:
        emitter = self.get_emitter(emitter_id)
        if emitter is None:
            return None
        emitter_key, _ = _encode_emitter_id(emitter_id)
        enrollments = tuple(
            Enrollment(
                emitter_id=emitter.emitter_id,
                prototype_version=row["prototype_version"],
                model_version=row["model_version"],
                encoder_version=row["encoder_version"],
                prototype=_decode_tensor(
                    row,
                    identity=_tensor_identity(
                        "prototype-version",
                        row["emitter_key"],
                        row["prototype_version"],
                        row["model_version"],
                        row["encoder_version"],
                    ),
                ),
                observed_at=_decode_timestamp(row["observed_at"]),
                provenance=MappingProxyType(
                    _load_provenance(row["provenance_json"])
                ),
            )
            for row in self._connection.execute(
                """
                SELECT pv.emitter_key, pv.prototype_version, pv.model_version,
                       pv.encoder_version, pv.dtype, pv.shape_json,
                       pv.tensor_data, pv.checksum,
                       e.observed_at, e.provenance_json
                FROM prototype_versions AS pv
                JOIN enrollments AS e
                  ON e.emitter_key = pv.emitter_key
                 AND e.prototype_version = pv.prototype_version
                WHERE pv.emitter_key = ?
                ORDER BY pv.prototype_version
                """,
                (emitter_key,),
            )
        )
        identifications = tuple(
            _identification_from_row(row)
            for row in self._connection.execute(
                """
                SELECT observation_id, model_version, encoder_version,
                       observed_at, known, predicted_emitter_key,
                       predicted_emitter_json, nearest_emitter_key,
                       nearest_emitter_json, distance, threshold, provenance_json
                FROM identifications
                WHERE known = 1 AND predicted_emitter_key = ?
                ORDER BY observed_at, observation_id
                """,
                (emitter_key,),
            )
        )
        return EmitterHistory(
            emitter=emitter,
            enrollments=enrollments,
            identifications=identifications,
        )

    def record_identification(
        self,
        model_version: str,
        identification: Identification,
        *,
        observed_at: datetime,
        provenance: Mapping[str, Any],
    ) -> IdentificationRecord:
        """Atomically append one validated model decision and encounter update."""

        model_version = _validated_nonempty_string(
            model_version, "model_version"
        )
        if not isinstance(identification, Identification):
            raise TypeError("identification must be a sei.model.Identification")
        if type(identification.known) is not bool:
            raise TypeError("identification known flag must be boolean")
        distance = _cosine_distance(identification.distance, "distance")
        threshold = _cosine_distance(identification.threshold, "threshold")
        if identification.known:
            if identification.predicted_emitter is None:
                raise ValueError("a known identification requires a predicted emitter")
            if identification.predicted_emitter != identification.nearest_emitter:
                raise ValueError(
                    "a known identification must predict its nearest emitter"
                )
        elif identification.predicted_emitter is not None:
            raise ValueError("an unknown identification cannot predict an emitter")
        if identification.known != (distance < threshold):
            raise ValueError(
                "identification known flag is inconsistent with its distance"
            )

        nearest_key, nearest_json = _encode_emitter_id(
            identification.nearest_emitter
        )
        if identification.predicted_emitter is None:
            predicted_key = predicted_json = None
        else:
            predicted_key, predicted_json = _encode_emitter_id(
                identification.predicted_emitter
            )
        observed_microseconds = _encode_timestamp(observed_at)
        provenance_json = _dump_provenance(provenance)
        state = self.load_model_state(model_version)
        statistics = state.threshold_statistics
        if statistics is None:
            raise StoreCompatibilityError(
                f"model version {model_version!r} has no open-set threshold"
            )
        if threshold != statistics.threshold:
            raise StoreCompatibilityError(
                "identification threshold does not match the saved model"
            )
        if identification.known != (distance < statistics.threshold):
            raise StoreCompatibilityError(
                "identification decision does not match the saved model threshold"
            )
        if identification.nearest_emitter not in state.prototypes:
            raise StoreCompatibilityError(
                f"nearest emitter {identification.nearest_emitter!r} has no "
                f"prototype in model {model_version!r}"
            )

        with _write_transaction(
            self._connection,
            f"record identification for model version {model_version!r}",
        ):
            cursor = self._connection.execute(
                """
                INSERT INTO identifications (
                    model_version, encoder_version, observed_at, known,
                    predicted_emitter_key, predicted_emitter_json,
                    nearest_emitter_key, nearest_emitter_json,
                    distance, threshold, provenance_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_version,
                    state.encoder_version,
                    observed_microseconds,
                    int(identification.known),
                    predicted_key,
                    predicted_json,
                    nearest_key,
                    nearest_json,
                    distance,
                    threshold,
                    provenance_json,
                ),
            )
            observation_id = cursor.lastrowid
            assert observation_id is not None
            if predicted_key is not None:
                _update_seen_bounds(
                    self._connection, predicted_key, observed_microseconds
                )

        return IdentificationRecord(
            observation_id=observation_id,
            model_version=model_version,
            encoder_version=state.encoder_version,
            observed_at=_decode_timestamp(observed_microseconds),
            known=identification.known,
            predicted_emitter=identification.predicted_emitter,
            nearest_emitter=identification.nearest_emitter,
            distance=distance,
            threshold=threshold,
            provenance=MappingProxyType(_load_provenance(provenance_json)),
        )

    def list_unknown_observations(self) -> tuple[IdentificationRecord, ...]:
        """List rejected observations chronologically."""

        try:
            return tuple(
                _identification_from_row(row)
                for row in self._connection.execute(
                    """
                    SELECT observation_id, model_version, encoder_version,
                           observed_at, known, predicted_emitter_key,
                           predicted_emitter_json, nearest_emitter_key,
                           nearest_emitter_json, distance, threshold,
                           provenance_json
                    FROM identifications
                    WHERE known = 0
                    ORDER BY observed_at, observation_id
                    """
                )
            )
        except StoreError:
            raise
        except (KeyError, OverflowError, TypeError, ValueError) as error:
            raise StoreCorruptionError(
                f"stored unknown-observation provenance is corrupt: {error}"
            ) from error


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        f"""
        BEGIN IMMEDIATE;

        CREATE TABLE emitters (
            emitter_key TEXT PRIMARY KEY,
            emitter_id_json TEXT NOT NULL UNIQUE,
            metadata_json TEXT NOT NULL,
            first_seen_at INTEGER,
            last_seen_at INTEGER,
            CHECK (
                (first_seen_at IS NULL AND last_seen_at IS NULL)
                OR
                (first_seen_at IS NOT NULL AND last_seen_at IS NOT NULL
                                           AND first_seen_at <= last_seen_at)
            )
        );

        CREATE TABLE model_states (
            model_version TEXT PRIMARY KEY,
            model_schema_version INTEGER NOT NULL,
            encoder_version TEXT NOT NULL,
            encoder_frozen INTEGER NOT NULL CHECK (encoder_frozen IN (0, 1)),
            prototype_count INTEGER NOT NULL CHECK (prototype_count >= 0),
            base_emitters_json TEXT NOT NULL,
            threshold_json TEXT,
            configuration_json TEXT NOT NULL,
            reproducibility_json TEXT NOT NULL,
            UNIQUE (model_version, encoder_version)
        );

        CREATE TABLE encoder_tensors (
            model_version TEXT NOT NULL REFERENCES model_states(model_version)
                ON DELETE RESTRICT,
            ordinal INTEGER NOT NULL,
            name TEXT NOT NULL,
            dtype TEXT NOT NULL,
            shape_json TEXT NOT NULL,
            tensor_data BLOB NOT NULL,
            checksum TEXT NOT NULL,
            PRIMARY KEY (model_version, name),
            UNIQUE (model_version, ordinal)
        );

        CREATE TABLE model_prototypes (
            model_version TEXT NOT NULL REFERENCES model_states(model_version)
                ON DELETE RESTRICT,
            ordinal INTEGER NOT NULL,
            emitter_key TEXT NOT NULL REFERENCES emitters(emitter_key)
                ON DELETE RESTRICT,
            emitter_id_json TEXT NOT NULL,
            encoder_version TEXT NOT NULL,
            dtype TEXT NOT NULL,
            shape_json TEXT NOT NULL,
            tensor_data BLOB NOT NULL,
            checksum TEXT NOT NULL,
            PRIMARY KEY (model_version, emitter_key),
            UNIQUE (model_version, ordinal),
            UNIQUE (model_version, emitter_key, encoder_version),
            FOREIGN KEY (model_version, encoder_version)
                REFERENCES model_states(model_version, encoder_version)
                ON DELETE RESTRICT
        );

        CREATE TABLE prototype_versions (
            emitter_key TEXT NOT NULL REFERENCES emitters(emitter_key)
                ON DELETE RESTRICT,
            prototype_version INTEGER NOT NULL CHECK (prototype_version > 0),
            model_version TEXT NOT NULL,
            encoder_version TEXT NOT NULL,
            dtype TEXT NOT NULL,
            shape_json TEXT NOT NULL,
            tensor_data BLOB NOT NULL,
            checksum TEXT NOT NULL,
            PRIMARY KEY (emitter_key, prototype_version),
            FOREIGN KEY (model_version, emitter_key, encoder_version)
                REFERENCES model_prototypes(
                    model_version, emitter_key, encoder_version
                ) ON DELETE RESTRICT
        );

        CREATE TABLE enrollments (
            emitter_key TEXT NOT NULL,
            prototype_version INTEGER NOT NULL,
            observed_at INTEGER NOT NULL,
            provenance_json TEXT NOT NULL,
            PRIMARY KEY (emitter_key, prototype_version),
            FOREIGN KEY (emitter_key, prototype_version)
                REFERENCES prototype_versions(emitter_key, prototype_version)
                ON DELETE RESTRICT
        );

        CREATE TABLE identifications (
            observation_id INTEGER PRIMARY KEY,
            model_version TEXT NOT NULL,
            encoder_version TEXT NOT NULL,
            observed_at INTEGER NOT NULL,
            known INTEGER NOT NULL CHECK (known IN (0, 1)),
            predicted_emitter_key TEXT,
            predicted_emitter_json TEXT,
            nearest_emitter_key TEXT NOT NULL,
            nearest_emitter_json TEXT NOT NULL,
            distance REAL NOT NULL CHECK (distance >= 0.0 AND distance <= 2.0),
            threshold REAL NOT NULL CHECK (threshold >= 0.0 AND threshold <= 2.0),
            provenance_json TEXT NOT NULL,
            CHECK (
                (known = 1 AND predicted_emitter_key IS NOT NULL
                           AND predicted_emitter_json IS NOT NULL
                           AND predicted_emitter_key = nearest_emitter_key)
                OR
                (known = 0 AND predicted_emitter_key IS NULL
                           AND predicted_emitter_json IS NULL)
            ),
            FOREIGN KEY (model_version, nearest_emitter_key, encoder_version)
                REFERENCES model_prototypes(
                    model_version, emitter_key, encoder_version
                ) ON DELETE RESTRICT,
            FOREIGN KEY (model_version, predicted_emitter_key, encoder_version)
                REFERENCES model_prototypes(
                    model_version, emitter_key, encoder_version
                ) ON DELETE RESTRICT
        );

        PRAGMA user_version = {_STORE_SCHEMA_VERSION};
        COMMIT;
        """
    )


def _migrate_store_schema_v1_to_v2(connection: sqlite3.Connection) -> None:
    """Atomically apply the strict open-set boundary to schema-1 history."""

    with connection:
        connection.execute("BEGIN IMMEDIATE")
        affected_emitter_keys = tuple(
            row["predicted_emitter_key"]
            for row in connection.execute(
                """
                SELECT DISTINCT predicted_emitter_key
                FROM identifications
                WHERE known = 1 AND distance = threshold
                ORDER BY predicted_emitter_key
                """
            )
        )
        connection.execute(
            """
            UPDATE identifications
            SET known = 0,
                predicted_emitter_key = NULL,
                predicted_emitter_json = NULL
            WHERE known = 1 AND distance = threshold
            """
        )
        for emitter_key in affected_emitter_keys:
            bounds = connection.execute(
                """
                SELECT MIN(observed_at), MAX(observed_at)
                FROM (
                    SELECT observed_at
                    FROM enrollments
                    WHERE emitter_key = ?
                    UNION ALL
                    SELECT observed_at
                    FROM identifications
                    WHERE known = 1 AND predicted_emitter_key = ?
                )
                """,
                (emitter_key, emitter_key),
            ).fetchone()
            connection.execute(
                """
                UPDATE emitters
                SET first_seen_at = ?, last_seen_at = ?
                WHERE emitter_key = ?
                """,
                (bounds[0], bounds[1], emitter_key),
            )
        connection.execute(f"PRAGMA user_version = {_STORE_SCHEMA_VERSION}")


@contextmanager
def _write_transaction(
    connection: sqlite3.Connection, operation: str
) -> Iterator[None]:
    try:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            yield
    except StoreError:
        raise
    except sqlite3.DatabaseError as error:
        raise StoreError(f"could not {operation}: {error}") from error


@contextmanager
def _read_transaction(connection: sqlite3.Connection) -> Iterator[None]:
    started_here = not connection.in_transaction
    if started_here:
        connection.execute("BEGIN")
    try:
        yield
    except BaseException:
        if started_here and connection.in_transaction:
            connection.rollback()
        raise
    else:
        if started_here and connection.in_transaction:
            connection.commit()


def _schema_objects(connection: sqlite3.Connection) -> frozenset[str]:
    return frozenset(
        row["name"]
        for row in connection.execute(
            """
            SELECT name
            FROM sqlite_schema
            WHERE type IN ('table', 'view', 'trigger')
              AND name NOT LIKE 'sqlite_%'
            """
        )
    )


def _verify_schema(connection: sqlite3.Connection) -> None:
    tables = frozenset(
        row["name"]
        for row in connection.execute(
            """
            SELECT name
            FROM sqlite_schema
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
            """
        )
    )
    missing = _STORE_TABLES - tables
    if missing:
        raise StoreCorruptionError(
            f"store schema {_STORE_SCHEMA_VERSION} is missing tables "
            f"{sorted(missing)!r}"
        )
    for table, expected_columns in _STORE_COLUMNS.items():
        table_info = tuple(
            connection.execute(f'PRAGMA table_info("{table}")')
        )
        columns = tuple(row["name"] for row in table_info)
        if columns != expected_columns:
            raise StoreCorruptionError(
                f"store schema {_STORE_SCHEMA_VERSION} table {table!r} "
                "has unsupported columns"
            )
        primary_key = tuple(
            row["name"]
            for row in sorted(
                (row for row in table_info if row["pk"]),
                key=lambda row: row["pk"],
            )
        )
        if primary_key != _STORE_PRIMARY_KEYS[table]:
            raise StoreCorruptionError(
                f"store schema {_STORE_SCHEMA_VERSION} table {table!r} "
                "has an unsupported primary key"
            )
        if not _STORE_UNIQUE_KEYS[table].issubset(
            _declared_unique_keys(connection, table)
        ):
            raise StoreCorruptionError(
                f"store schema {_STORE_SCHEMA_VERSION} table {table!r} "
                "is missing required unique keys"
            )
        if _declared_foreign_keys(connection, table) != _STORE_FOREIGN_KEYS[table]:
            raise StoreCorruptionError(
                f"store schema {_STORE_SCHEMA_VERSION} table {table!r} "
                "has unsupported foreign keys"
            )
    violation = connection.execute("PRAGMA foreign_key_check").fetchone()
    if violation is not None:
        raise StoreCorruptionError(
            f"store schema {_STORE_SCHEMA_VERSION} has broken foreign keys"
        )


def _declared_unique_keys(
    connection: sqlite3.Connection, table: str
) -> frozenset[tuple[str, ...]]:
    keys: set[tuple[str, ...]] = set()
    for index in connection.execute(f'PRAGMA index_list("{table}")'):
        if not index["unique"] or index["origin"] == "pk" or index["partial"]:
            continue
        keys.add(
            tuple(
                row["name"]
                for row in connection.execute(
                    f'PRAGMA index_info("{index["name"]}")'
                )
            )
        )
    return frozenset(keys)


def _declared_foreign_keys(
    connection: sqlite3.Connection, table: str
) -> frozenset[tuple[str, tuple[str, ...], tuple[str, ...], str]]:
    grouped: dict[int, list[sqlite3.Row]] = {}
    for row in connection.execute(f'PRAGMA foreign_key_list("{table}")'):
        grouped.setdefault(row["id"], []).append(row)
    keys = set()
    for rows in grouped.values():
        ordered = sorted(rows, key=lambda row: row["seq"])
        keys.add(
            (
                ordered[0]["table"],
                tuple(row["from"] for row in ordered),
                tuple(row["to"] for row in ordered),
                ordered[0]["on_delete"],
            )
        )
    return frozenset(keys)


def _emitter_from_row(row: sqlite3.Row) -> Emitter:
    emitter_id = _decode_emitter_id(row["emitter_id_json"])
    emitter_key, emitter_json = _encode_emitter_id(emitter_id)
    if (
        row["emitter_key"] != emitter_key
        or row["emitter_id_json"] != emitter_json
    ):
        raise ValueError("stored emitter ID does not match its key")
    first_seen_at = (
        None
        if row["first_seen_at"] is None
        else _decode_timestamp(row["first_seen_at"])
    )
    last_seen_at = (
        None
        if row["last_seen_at"] is None
        else _decode_timestamp(row["last_seen_at"])
    )
    if (first_seen_at is None) != (last_seen_at is None) or (
        first_seen_at is not None
        and last_seen_at is not None
        and first_seen_at > last_seen_at
    ):
        raise ValueError("stored emitter seen bounds are invalid")
    return Emitter(
        emitter_id=emitter_id,
        metadata=_load_json_mapping(row["metadata_json"]),
        first_seen_at=first_seen_at,
        last_seen_at=last_seen_at,
    )


def _identification_from_row(row: sqlite3.Row) -> IdentificationRecord:
    observation_id = row["observation_id"]
    if type(observation_id) is not int or observation_id <= 0:
        raise ValueError("stored observation ID is invalid")
    model_version = _nonempty_string(row["model_version"], "stored model_version")
    encoder_version = _nonempty_string(
        row["encoder_version"], "stored encoder_version"
    )
    known = row["known"]
    if known not in (0, 1):
        raise ValueError("stored identification known flag is invalid")
    nearest_emitter = _decode_emitter_id(row["nearest_emitter_json"])
    nearest_key, nearest_json = _encode_emitter_id(nearest_emitter)
    if (
        row["nearest_emitter_key"] != nearest_key
        or row["nearest_emitter_json"] != nearest_json
    ):
        raise ValueError("stored nearest-emitter identity is inconsistent")
    if row["predicted_emitter_json"] is None:
        predicted_emitter = None
        if row["predicted_emitter_key"] is not None:
            raise ValueError("stored predicted-emitter identity is inconsistent")
    else:
        predicted_emitter = _decode_emitter_id(row["predicted_emitter_json"])
        predicted_key, predicted_json = _encode_emitter_id(predicted_emitter)
        if (
            row["predicted_emitter_key"] != predicted_key
            or row["predicted_emitter_json"] != predicted_json
        ):
            raise ValueError("stored predicted-emitter identity is inconsistent")
    distance = _cosine_distance(row["distance"], "stored distance")
    threshold = _cosine_distance(row["threshold"], "stored threshold")
    if bool(known) != (distance < threshold):
        raise ValueError("stored identification decision is inconsistent")
    if known:
        if predicted_emitter != nearest_emitter:
            raise ValueError("stored known identification is inconsistent")
    elif predicted_emitter is not None:
        raise ValueError("stored unknown identification is inconsistent")
    return IdentificationRecord(
        observation_id=observation_id,
        model_version=model_version,
        encoder_version=encoder_version,
        observed_at=_decode_timestamp(row["observed_at"]),
        known=bool(known),
        predicted_emitter=predicted_emitter,
        nearest_emitter=nearest_emitter,
        distance=distance,
        threshold=threshold,
        provenance=MappingProxyType(_load_provenance(row["provenance_json"])),
    )


def _encode_emitter_id(emitter_id: Hashable) -> tuple[str, str]:
    document = _emitter_id_document(emitter_id)
    key_document = _emitter_id_key_document(emitter_id)
    return (
        json.dumps(key_document, ensure_ascii=False, separators=(",", ":")),
        json.dumps(document, ensure_ascii=False, separators=(",", ":")),
    )


def _emitter_id_key_document(emitter_id: object) -> list[Any]:
    if type(emitter_id) in (int, float):
        if type(emitter_id) is float and not math.isfinite(emitter_id):
            raise StoreValidationError("numeric emitter IDs must be finite")
        numerator, denominator = emitter_id.as_integer_ratio()
        return ["number", str(numerator), str(denominator)]
    if isinstance(emitter_id, tuple):
        return [
            "tuple",
            [_emitter_id_key_document(item) for item in emitter_id],
        ]
    return _emitter_id_document(emitter_id)


def _emitter_id_document(emitter_id: object) -> list[Any]:
    if isinstance(emitter_id, str):
        if not emitter_id.strip():
            raise StoreValidationError("emitter IDs cannot be empty strings")
        return ["str", emitter_id]
    if type(emitter_id) is int:
        return ["int", str(emitter_id)]
    if type(emitter_id) is float:
        if not math.isfinite(emitter_id):
            raise StoreValidationError("numeric emitter IDs must be finite")
        return ["float", emitter_id.hex()]
    if isinstance(emitter_id, bytes):
        return ["bytes", base64.b64encode(emitter_id).decode("ascii")]
    if isinstance(emitter_id, tuple):
        return ["tuple", [_emitter_id_document(item) for item in emitter_id]]
    raise StoreValidationError(
        "emitter IDs must use safe str, int, finite float, bytes, or tuple values"
    )


def _decode_emitter_id(encoded: str) -> Hashable:
    document = _load_json(encoded)
    return _emitter_id_from_document(document)


def _emitter_id_from_document(document: object) -> Hashable:
    if not isinstance(document, list) or len(document) != 2:
        raise ValueError("invalid stored emitter ID")
    tag, value = document
    if tag == "str" and isinstance(value, str) and value.strip():
        return value
    if tag == "int" and isinstance(value, str):
        parsed = int(value)
        if str(parsed) == value:
            return parsed
    if tag == "float" and isinstance(value, str):
        parsed = float.fromhex(value)
        if math.isfinite(parsed) and parsed.hex() == value:
            return parsed
    if tag == "bytes" and isinstance(value, str):
        return base64.b64decode(value, validate=True)
    if tag == "tuple" and isinstance(value, list):
        return tuple(_emitter_id_from_document(item) for item in value)
    raise ValueError("invalid stored emitter ID")


def _encode_emitter_ids(emitter_ids: Sequence[Hashable]) -> str:
    return json.dumps(
        [_emitter_id_document(emitter_id) for emitter_id in emitter_ids],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _decode_emitter_ids(encoded: str) -> tuple[Hashable, ...]:
    document = _load_json(encoded)
    if not isinstance(document, list):
        raise ValueError("invalid stored emitter ID sequence")
    return tuple(_emitter_id_from_document(item) for item in document)


def _encode_threshold(statistics: ThresholdStatistics | None) -> str | None:
    if statistics is None:
        return None
    return json.dumps(
        {
            "sample_count": statistics.sample_count,
            "mean": statistics.mean,
            "std": statistics.std,
            "confidence": statistics.confidence,
            "scale": statistics.scale,
            "threshold": statistics.threshold,
            "calibrated_emitters": [
                _emitter_id_document(emitter_id)
                for emitter_id in statistics.calibrated_emitters
            ],
        },
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _decode_threshold(encoded: str | None) -> ThresholdStatistics | None:
    if encoded is None:
        return None
    document = _load_json(encoded)
    expected_fields = {
        "sample_count",
        "mean",
        "std",
        "confidence",
        "scale",
        "threshold",
        "calibrated_emitters",
    }
    if not isinstance(document, dict) or document.keys() != expected_fields:
        raise ValueError("invalid stored threshold state")
    return ThresholdStatistics(
        sample_count=document["sample_count"],
        mean=document["mean"],
        std=document["std"],
        confidence=document["confidence"],
        scale=document["scale"],
        threshold=document["threshold"],
        calibrated_emitters=tuple(
            _emitter_id_from_document(item)
            for item in document["calibrated_emitters"]
        ),
    )


def _encode_tensor(tensor: Tensor, *, identity: str) -> _EncodedTensor:
    if not isinstance(tensor, Tensor):
        raise TypeError("model state tensor values must be torch.Tensor instances")
    dtype = _TORCH_DTYPE_NAMES.get(tensor.dtype)
    if dtype is None:
        raise ValueError(f"unsupported tensor dtype {tensor.dtype}")
    shape_json = json.dumps(list(tensor.shape), separators=(",", ":"))
    numpy_dtype = _TENSOR_DTYPES[dtype][1]
    array = tensor.detach().cpu().contiguous().numpy().astype(numpy_dtype, copy=False)
    data = array.tobytes(order="C")
    checksum = _tensor_checksum(identity, dtype, shape_json, data)
    return _EncodedTensor(dtype, shape_json, data, checksum)


def _decode_tensor(row: sqlite3.Row, *, identity: str) -> Tensor:
    dtype = row["dtype"]
    shape_json = row["shape_json"]
    checksum = row["checksum"]
    data = row["tensor_data"]
    if not isinstance(dtype, str) or dtype not in _TENSOR_DTYPES:
        raise ValueError(f"unsupported stored tensor dtype {dtype!r}")
    if not isinstance(shape_json, str):
        raise ValueError("stored tensor shape must be JSON text")
    if not isinstance(checksum, str):
        raise ValueError("stored tensor checksum must be text")
    if type(data) is not bytes:
        raise ValueError("stored tensor data must be a BLOB")
    shape = _load_json(shape_json)
    if not isinstance(shape, list) or any(
        type(dimension) is not int or dimension < 0 for dimension in shape
    ):
        raise ValueError("invalid stored tensor shape")
    if len(shape) > 16:
        raise ValueError("stored tensor rank is unsupported")
    expected_checksum = _tensor_checksum(identity, dtype, shape_json, data)
    if not hmac.compare_digest(checksum, expected_checksum):
        raise ValueError("stored tensor checksum does not match its data")
    torch_dtype, numpy_dtype = _TENSOR_DTYPES[dtype]
    element_count = math.prod(shape)
    if len(data) != element_count * numpy_dtype.itemsize:
        raise ValueError("stored tensor byte length does not match its shape")
    array = np.frombuffer(data, dtype=numpy_dtype).copy().reshape(shape)
    if array.dtype.byteorder not in ("=", "|"):
        array = array.astype(array.dtype.newbyteorder("="))
    tensor = torch.from_numpy(array)
    if tensor.dtype is not torch_dtype:
        raise ValueError("stored tensor dtype cannot be reconstructed")
    return tensor.clone()


def _tensor_identity(kind: str, *parts: str | int) -> str:
    return json.dumps([kind, *parts], ensure_ascii=False, separators=(",", ":"))


def _tensor_checksum(
    identity: str, dtype: str, shape_json: str, data: bytes
) -> str:
    digest = hashlib.sha256()
    digest.update(identity.encode("utf-8"))
    digest.update(b"\0")
    digest.update(dtype.encode("ascii"))
    digest.update(b"\0")
    digest.update(shape_json.encode("ascii"))
    digest.update(b"\0")
    digest.update(data)
    return digest.hexdigest()


def _dump_json_mapping(mapping: Mapping[str, Any], name: str) -> str:
    if not isinstance(mapping, Mapping):
        raise StoreValidationError(
            f"{name} must be a mapping with string keys"
        )
    validated = _validated_json_value(mapping, name)
    assert isinstance(validated, dict)
    return json.dumps(
        validated,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _validated_json_value(value: object, path: str) -> object:
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise StoreValidationError(
                f"{path} must be a mapping with string keys"
            )
        return {
            key: _validated_json_value(item, f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _validated_json_value(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    if value is None or isinstance(value, (str, bool)) or type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is float:
        raise StoreValidationError(
            f"{path} must contain only finite JSON values"
        )
    raise StoreValidationError(f"{path} must contain only JSON values")


def _load_json_mapping(encoded: str) -> dict[str, Any]:
    document = _load_json(encoded)
    if not isinstance(document, dict) or any(
        not isinstance(key, str) for key in document
    ):
        raise ValueError("stored JSON metadata is not an object")
    return document


def _load_json(encoded: str) -> Any:
    if not isinstance(encoded, str):
        raise ValueError("stored JSON value must be text")

    def object_without_duplicates(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        document: dict[str, Any] = {}
        for key, value in pairs:
            if key in document:
                raise ValueError(f"stored JSON contains duplicate key {key!r}")
            document[key] = value
        return document

    def reject_nonfinite_constant(value: str) -> None:
        raise ValueError(f"stored JSON contains non-finite value {value}")

    document = json.loads(
        encoded,
        object_pairs_hook=object_without_duplicates,
        parse_constant=reject_nonfinite_constant,
    )

    def require_finite(value: object) -> None:
        if type(value) is float and not math.isfinite(value):
            raise ValueError("stored JSON contains a non-finite number")
        if isinstance(value, list):
            for item in value:
                require_finite(item)
        elif isinstance(value, dict):
            for item in value.values():
                require_finite(item)

    require_finite(document)
    return document


def _dump_provenance(provenance: Mapping[str, Any]) -> str:
    if not isinstance(provenance, Mapping):
        raise StoreValidationError("provenance must be a mapping")
    return json.dumps(
        _validated_provenance(provenance, "provenance"),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _load_provenance(encoded: str) -> dict[str, Any]:
    document = _load_json_mapping(encoded)
    try:
        validated = _validated_provenance(document, "stored provenance")
    except StoreValidationError as error:
        raise ValueError(f"invalid stored provenance: {error}") from error
    assert isinstance(validated, dict)
    return validated


def _validated_provenance(value: object, path: str) -> object:
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise StoreValidationError("provenance keys must be strings")
        return {
            key: _validated_provenance(item, f"{path}.{key}")
            for key, item in value.items()
        }
    if value is None or isinstance(value, (str, bool)) or type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise StoreValidationError(
        f"{path} must be scalar provenance, not raw signal data"
    )


def _encode_timestamp(value: datetime) -> int:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("observed_at must be a timezone-aware datetime")
    utc = value.astimezone(timezone.utc)
    offset = utc - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (
        offset.days * 86_400_000_000
        + offset.seconds * 1_000_000
        + offset.microseconds
    )


def _decode_timestamp(microseconds: int) -> datetime:
    if type(microseconds) is not int:
        raise ValueError("invalid stored observation timestamp")
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(
        microseconds=microseconds
    )


def _update_seen_bounds(
    connection: sqlite3.Connection, emitter_key: str, observed_at: int
) -> None:
    connection.execute(
        """
        UPDATE emitters
        SET first_seen_at = CASE
                WHEN first_seen_at IS NULL OR first_seen_at > ? THEN ?
                ELSE first_seen_at
            END,
            last_seen_at = CASE
                WHEN last_seen_at IS NULL OR last_seen_at < ? THEN ?
                ELSE last_seen_at
            END
        WHERE emitter_key = ?
        """,
        (observed_at, observed_at, observed_at, observed_at, emitter_key),
    )


def _nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validated_nonempty_string(value: object, name: str) -> str:
    try:
        return _nonempty_string(value, name)
    except ValueError as error:
        raise StoreValidationError(str(error)) from error


def _cosine_distance(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"identification {name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0 or result > 2.0:
        raise ValueError(f"identification {name} must be between 0 and 2")
    return result
