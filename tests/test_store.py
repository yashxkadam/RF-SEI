from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch

from sei.model import EmitterModel, Identification, ThresholdStatistics
from sei.store import (
    SQLiteStore,
    StoreCompatibilityError,
    StoreConflictError,
    StoreCorruptionError,
    StoreError,
    StoreValidationError,
    UnsupportedStoreVersionError,
)


def test_emitter_survives_close_and_reopen(tmp_path: Path) -> None:
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)

    saved = store.upsert_emitter(
        "m1007",
        metadata={"make_and_model": "DJI M100", "receiver": {"radio": "X310"}},
    )
    store.close()

    reopened = SQLiteStore.open(database)
    try:
        loaded = reopened.get_emitter("m1007")
    finally:
        reopened.close()

    assert loaded == saved
    assert loaded is not None
    assert loaded.emitter_id == "m1007"
    assert loaded.metadata == {
        "make_and_model": "DJI M100",
        "receiver": {"radio": "X310"},
    }
    assert loaded.first_seen_at is None
    assert loaded.last_seen_at is None


def test_model_state_survives_close_and_reopen_without_losing_tensor_data(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(device="cpu", seed=31).state
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        202: torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    threshold = ThresholdStatistics(
        sample_count=4,
        mean=0.25,
        std=0.0,
        confidence=0.95,
        scale=1.0,
        threshold=0.25,
        calibrated_emitters=("radio-a", 202),
    )
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", 202),
        prototypes=prototypes,
        threshold_statistics=threshold,
    )
    EmitterModel.from_state(state, device="cpu")
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)

    store.save_model_state("field-model-v1", state)
    store.close()

    reopened = SQLiteStore.open(database)
    try:
        assert reopened.list_model_states() == ("field-model-v1",)
        loaded = reopened.load_model_state("field-model-v1")
    finally:
        reopened.close()

    assert loaded.schema_version == state.schema_version
    assert loaded.encoder_version == state.encoder_version
    assert loaded.encoder_frozen is state.encoder_frozen
    assert loaded.base_emitters == state.base_emitters
    assert tuple(loaded.prototypes) == tuple(state.prototypes)
    assert loaded.threshold_statistics == state.threshold_statistics
    assert loaded.configuration == state.configuration
    assert loaded.reproducibility == state.reproducibility
    assert tuple(loaded.encoder_parameters) == tuple(state.encoder_parameters)
    for name, expected in state.encoder_parameters.items():
        actual = loaded.encoder_parameters[name]
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)
    for emitter_id, expected in state.prototypes.items():
        actual = loaded.prototypes[emitter_id]
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)
    restored = EmitterModel.from_state(loaded, device="cpu")
    assert restored.known_emitters == ("radio-a", 202)


def test_learned_meta_calibrator_state_survives_store_round_trip(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(
        device="cpu", seed=32, learned_meta_calibrator=True
    ).state
    assert initial.meta_calibrator_parameters is not None
    parameters = {
        name: tensor + (0.125 if position == 0 else 0.0)
        for position, (name, tensor) in enumerate(
            initial.meta_calibrator_parameters.items()
        )
    }
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    state = replace(
        initial,
        encoder_frozen=True,
        meta_calibrator_parameters=parameters,
        meta_calibrator_trained=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes=prototypes,
    )
    EmitterModel.from_state(state, device="cpu")
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    store.save_model_state("meta-calibrated-v1", state)
    store.close()

    reopened = SQLiteStore.open(database)
    try:
        loaded = reopened.load_model_state("meta-calibrated-v1")
    finally:
        reopened.close()

    assert loaded.meta_calibrator_trained
    assert loaded.meta_calibrator_parameters is not None
    assert tuple(loaded.meta_calibrator_parameters) == tuple(parameters)
    for name, expected in parameters.items():
        torch.testing.assert_close(loaded.meta_calibrator_parameters[name], expected)
    restored = EmitterModel.from_state(loaded, device="cpu")
    assert restored.meta_calibrator_frozen


def test_schema_one_store_row_loads_as_a_migrated_schema_two_state(
    tmp_path: Path,
) -> None:
    model = EmitterModel(
        device="cpu",
        seed=35,
        augmentation_noise_std=0.09,
        calibration_strength=0.3,
    )
    state = model.state
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    store.save_model_state("legacy-model-v1", state)
    store.close()
    with sqlite3.connect(database) as connection:
        encoded = connection.execute(
            """
            SELECT configuration_json
            FROM model_states
            WHERE model_version = 'legacy-model-v1'
            """
        ).fetchone()[0]
        legacy_configuration = json.loads(encoded)
        for field in (
            "augmentation_mode",
            "augmentation_alpha",
            "augmentation_noise_variance",
            "augmentation_probability",
            "augmentation_label_strategy",
            "learned_meta_calibrator",
            "__meta_calibrator_trained__",
        ):
            legacy_configuration.pop(field)
        connection.execute(
            """
            UPDATE model_states
            SET model_schema_version = 1,
                configuration_json = ?
            WHERE model_version = 'legacy-model-v1'
            """,
            (json.dumps(legacy_configuration, allow_nan=False),),
        )

    reopened = SQLiteStore.open(database)
    try:
        loaded = reopened.load_model_state("legacy-model-v1")
    finally:
        reopened.close()

    assert loaded.schema_version == 2
    assert loaded.meta_calibrator_parameters is None
    assert not loaded.meta_calibrator_trained
    assert loaded.configuration["augmentation_mode"] == "noise_consistency"
    assert loaded.configuration["augmentation_alpha"] == 0.5
    assert loaded.configuration["augmentation_noise_variance"] == 4e-4
    assert loaded.configuration["augmentation_probability"] == 1.0
    assert loaded.configuration["augmentation_label_strategy"] == "source_a"
    assert loaded.configuration["learned_meta_calibrator"] is False
    assert loaded.configuration["augmentation_noise_std"] == 0.09
    assert loaded.configuration["calibration_strength"] == 0.3
    restored = EmitterModel.from_state(loaded, device="cpu")
    query = torch.randn(
        2,
        64,
        generator=torch.Generator().manual_seed(35),
        dtype=torch.float32,
    )
    torch.testing.assert_close(restored.embed(query), model.embed(query))


def test_loading_still_rejects_an_unknown_model_state_schema(
    tmp_path: Path,
) -> None:
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    store.save_model_state(
        "future-model-v99", EmitterModel(device="cpu", seed=36).state
    )
    store.close()
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            UPDATE model_states
            SET model_schema_version = 99
            WHERE model_version = 'future-model-v99'
            """
        )

    reopened = SQLiteStore.open(database)
    try:
        with pytest.raises(
            StoreCorruptionError, match="unsupported model-state schema 99"
        ):
            reopened.load_model_state("future-model-v99")
    finally:
        reopened.close()


def test_reenrollment_appends_immutable_prototype_versions(tmp_path: Path) -> None:
    initial = EmitterModel(device="cpu", seed=37).state
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes=prototypes,
    )
    updated_prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(2), 38).float(),
        "radio-b": prototypes["radio-b"],
    }
    updated_state = replace(state, prototypes=updated_prototypes)
    database = tmp_path / "sei.sqlite3"
    first_seen = datetime(2026, 8, 19, 8, 30, tzinfo=timezone.utc)
    second_seen = datetime(2026, 8, 20, 9, 45, tzinfo=timezone.utc)
    store = SQLiteStore.open(database)
    store.save_model_state("field-model-v1", state)
    store.save_model_state("field-model-v2", updated_state)

    first = store.record_enrollment(
        "field-model-v1",
        "radio-a",
        prototypes["radio-a"],
        encoder_version=state.encoder_version,
        observed_at=first_seen,
        provenance={"capture_id": "capture-7", "sample_start": 0, "sample_stop": 64},
    )
    second = store.record_enrollment(
        "field-model-v2",
        "radio-a",
        updated_prototypes["radio-a"],
        encoder_version=updated_state.encoder_version,
        observed_at=second_seen,
        provenance={
            "capture_id": "capture-8",
            "sample_start": 128,
            "sample_stop": 192,
        },
    )
    store.close()

    reopened = SQLiteStore.open(database)
    try:
        history = reopened.get_emitter_history("radio-a")
    finally:
        reopened.close()

    assert first.prototype_version == 1
    assert second.prototype_version == 2
    assert history is not None
    assert history.emitter.first_seen_at == first_seen
    assert history.emitter.last_seen_at == second_seen
    assert [record.prototype_version for record in history.enrollments] == [1, 2]
    assert [record.observed_at for record in history.enrollments] == [
        first_seen,
        second_seen,
    ]
    assert history.enrollments[0].provenance["capture_id"] == "capture-7"
    assert history.enrollments[1].provenance["capture_id"] == "capture-8"
    assert torch.equal(history.enrollments[0].prototype, prototypes["radio-a"])
    assert torch.equal(
        history.enrollments[1].prototype, updated_prototypes["radio-a"]
    )


def test_known_and_unknown_encounters_have_separate_history_and_seen_bounds(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(device="cpu", seed=41).state
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    threshold = ThresholdStatistics(
        sample_count=4,
        mean=0.25,
        std=0.0,
        confidence=0.95,
        scale=1.0,
        threshold=0.25,
        calibrated_emitters=("radio-a", "radio-b"),
    )
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes=prototypes,
        threshold_statistics=threshold,
    )
    database = tmp_path / "sei.sqlite3"
    early = datetime(2026, 8, 18, 7, 0, tzinfo=timezone.utc)
    late = datetime(2026, 8, 20, 11, 0, tzinfo=timezone.utc)
    unknown_time = datetime(2026, 8, 17, 6, 0, tzinfo=timezone.utc)
    store = SQLiteStore.open(database)
    store.save_model_state("field-model-v1", state)

    store.record_identification(
        "field-model-v1",
        Identification(True, "radio-a", "radio-a", 0.10, 0.25),
        observed_at=late,
        provenance={"capture_id": "known-late", "sample_start": 64},
    )
    store.record_identification(
        "field-model-v1",
        Identification(False, None, "radio-b", 0.70, 0.25),
        observed_at=unknown_time,
        provenance={"capture_id": "unknown-1", "sample_start": 128},
    )
    store.record_identification(
        "field-model-v1",
        Identification(True, "radio-a", "radio-a", 0.05, 0.25),
        observed_at=early,
        provenance={"capture_id": "known-early", "sample_start": 0},
    )
    store.close()

    reopened = SQLiteStore.open(database)
    try:
        history = reopened.get_emitter_history("radio-a")
        nearest_only = reopened.get_emitter("radio-b")
        unknowns = reopened.list_unknown_observations()
        emitter_ids = tuple(
            emitter.emitter_id for emitter in reopened.list_emitters()
        )
    finally:
        reopened.close()

    assert history is not None
    assert history.emitter.first_seen_at == early
    assert history.emitter.last_seen_at == late
    assert [record.observed_at for record in history.identifications] == [early, late]
    assert [
        record.provenance["capture_id"] for record in history.identifications
    ] == ["known-early", "known-late"]
    assert nearest_only is not None
    assert nearest_only.first_seen_at is None
    assert nearest_only.last_seen_at is None
    assert len(unknowns) == 1
    assert unknowns[0].observed_at == unknown_time
    assert unknowns[0].predicted_emitter is None
    assert unknowns[0].nearest_emitter == "radio-b"
    assert unknowns[0].provenance["capture_id"] == "unknown-1"
    assert emitter_ids == ("radio-a", "radio-b")


def test_loading_rejects_inverted_emitter_seen_bounds(tmp_path: Path) -> None:
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    store.upsert_emitter("radio-a")
    store.close()
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA ignore_check_constraints = ON")
        connection.execute(
            """
            UPDATE emitters
            SET first_seen_at = 2, last_seen_at = 1
            WHERE emitter_id_json = '["str","radio-a"]'
            """
        )

    reopened = SQLiteStore.open(database)
    try:
        with pytest.raises(StoreCorruptionError, match="seen bounds"):
            reopened.get_emitter("radio-a")
    finally:
        reopened.close()


def test_saving_an_existing_model_version_never_replaces_it(tmp_path: Path) -> None:
    database = tmp_path / "sei.sqlite3"
    original = EmitterModel(device="cpu", seed=43).state
    replacement = EmitterModel(device="cpu", seed=47).state
    store = SQLiteStore.open(database)
    store.save_model_state("field-model-v1", original)

    with pytest.raises(StoreConflictError, match="field-model-v1.*already exists"):
        store.save_model_state("field-model-v1", replacement)
    store.close()

    reopened = SQLiteStore.open(database)
    try:
        loaded = reopened.load_model_state("field-model-v1")
        versions = reopened.list_model_states()
    finally:
        reopened.close()

    assert loaded.reproducibility["seed"] == 43
    assert versions == ("field-model-v1",)


def test_public_model_version_validation_uses_the_store_error_hierarchy(
    tmp_path: Path,
) -> None:
    store = SQLiteStore.open(tmp_path / "sei.sqlite3")

    with pytest.raises(StoreValidationError, match="model_version"):
        store.save_model_state("", EmitterModel(device="cpu", seed=49).state)

    assert store.list_model_states() == ()
    store.close()


def test_enrollment_rejects_an_incompatible_encoder_without_partial_history(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(device="cpu", seed=53).state
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes=prototypes,
    )
    store = SQLiteStore.open(tmp_path / "sei.sqlite3")
    store.save_model_state("field-model-v1", state)

    with pytest.raises(StoreCompatibilityError, match="incompatible encoder"):
        store.record_enrollment(
            "field-model-v1",
            "radio-a",
            prototypes["radio-a"],
            encoder_version="different-encoder-v9",
            observed_at=datetime(2026, 8, 19, 12, 0, tzinfo=timezone.utc),
            provenance={"capture_id": "capture-invalid"},
        )

    history = store.get_emitter_history("radio-a")
    store.close()
    assert history is not None
    assert history.enrollments == ()
    assert history.emitter.first_seen_at is None
    assert history.emitter.last_seen_at is None


def test_enrollment_rejects_an_incompatible_prototype_without_mutation(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(device="cpu", seed=59).state
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes=prototypes,
    )
    store = SQLiteStore.open(tmp_path / "sei.sqlite3")
    store.save_model_state("field-model-v1", state)
    incompatible = torch.nn.functional.one_hot(torch.tensor(2), 38).float()

    with pytest.raises(StoreCompatibilityError, match="incompatible prototype"):
        store.record_enrollment(
            "field-model-v1",
            "radio-a",
            incompatible,
            encoder_version=state.encoder_version,
            observed_at=datetime(2026, 8, 19, 13, 0, tzinfo=timezone.utc),
            provenance={"capture_id": "capture-invalid"},
        )

    valid = store.record_enrollment(
        "field-model-v1",
        "radio-a",
        prototypes["radio-a"],
        encoder_version=state.encoder_version,
        observed_at=datetime(2026, 8, 19, 14, 0, tzinfo=timezone.utc),
        provenance={"capture_id": "capture-valid"},
    )
    loaded = store.load_model_state("field-model-v1")
    store.close()
    assert valid.prototype_version == 1
    assert torch.equal(loaded.prototypes["radio-a"], prototypes["radio-a"])


def test_identification_validates_model_threshold_and_never_versions_prototypes(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(device="cpu", seed=61).state
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    threshold = ThresholdStatistics(
        sample_count=4,
        mean=0.25,
        std=0.0,
        confidence=0.95,
        scale=1.0,
        threshold=0.25,
        calibrated_emitters=("radio-a", "radio-b"),
    )
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes=prototypes,
        threshold_statistics=threshold,
    )
    store = SQLiteStore.open(tmp_path / "sei.sqlite3")
    store.save_model_state("field-model-v1", state)
    observed_at = datetime(2026, 8, 19, 15, 0, tzinfo=timezone.utc)

    with pytest.raises(StoreCompatibilityError, match="threshold"):
        store.record_identification(
            "field-model-v1",
            Identification(True, "radio-a", "radio-a", 0.10, 0.20),
            observed_at=observed_at,
            provenance={"capture_id": "wrong-model"},
        )
    store.record_identification(
        "field-model-v1",
        Identification(True, "radio-a", "radio-a", 0.10, 0.25),
        observed_at=observed_at,
        provenance={"capture_id": "matching-model"},
    )
    enrollment = store.record_enrollment(
        "field-model-v1",
        "radio-a",
        prototypes["radio-a"],
        encoder_version=state.encoder_version,
        observed_at=observed_at,
        provenance={"capture_id": "enrollment"},
    )
    loaded = store.load_model_state("field-model-v1")
    history = store.get_emitter_history("radio-a")
    store.close()

    assert enrollment.prototype_version == 1
    assert history is not None
    assert len(history.enrollments) == 1
    assert len(history.identifications) == 1
    assert torch.equal(loaded.prototypes["radio-a"], prototypes["radio-a"])


def test_identification_uses_the_saved_threshold_at_the_exact_boundary(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(device="cpu", seed=63).state
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    threshold = ThresholdStatistics(
        sample_count=4,
        mean=0.25,
        std=0.0,
        confidence=0.95,
        scale=1.0,
        threshold=0.25,
        calibrated_emitters=("radio-a", "radio-b"),
    )
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes=prototypes,
        threshold_statistics=threshold,
    )
    store = SQLiteStore.open(tmp_path / "sei.sqlite3")
    store.save_model_state("field-model-v1", state)

    with pytest.raises(StoreCompatibilityError, match="threshold"):
        store.record_identification(
            "field-model-v1",
            Identification(
                True,
                "radio-a",
                "radio-a",
                0.25000000000005,
                0.2500000000001,
            ),
            observed_at=datetime(2026, 8, 19, 15, 30, tzinfo=timezone.utc),
            provenance={"capture_id": "threshold-boundary"},
        )

    history = store.get_emitter_history("radio-a")
    store.close()
    assert history is not None
    assert history.identifications == ()


def test_exact_threshold_boundary_persists_and_loads_as_unknown(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(device="cpu", seed=65).state
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    threshold = ThresholdStatistics(
        sample_count=4,
        mean=0.25,
        std=0.0,
        confidence=0.95,
        scale=1.0,
        threshold=0.25,
        calibrated_emitters=("radio-a", "radio-b"),
    )
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes=prototypes,
        threshold_statistics=threshold,
    )
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    store.save_model_state("field-model-v1", state)

    persisted = store.record_identification(
        "field-model-v1",
        Identification(False, None, "radio-a", 0.25, 0.25),
        observed_at=datetime(2026, 8, 19, 15, 45, tzinfo=timezone.utc),
        provenance={"capture_id": "exact-threshold"},
    )
    store.close()

    reopened = SQLiteStore.open(database)
    try:
        loaded = reopened.list_unknown_observations()
    finally:
        reopened.close()

    assert not persisted.known
    assert persisted.predicted_emitter is None
    assert loaded == (persisted,)


def test_open_migrates_legacy_boundary_known_rows_to_strict_unknown(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(device="cpu", seed=66).state
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    threshold = ThresholdStatistics(
        sample_count=4,
        mean=0.25,
        std=0.0,
        confidence=0.95,
        scale=1.0,
        threshold=0.25,
        calibrated_emitters=("radio-a", "radio-b"),
    )
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes=prototypes,
        threshold_statistics=threshold,
    )
    database = tmp_path / "legacy.sqlite3"
    store = SQLiteStore.open(database)
    store.save_model_state("field-model-v1", state)
    store.upsert_emitter("radio-b", metadata={"preserve": "metadata"})
    known_time = datetime(2026, 8, 19, 10, 0, tzinfo=timezone.utc)
    unknown_time = datetime(2026, 8, 19, 11, 0, tzinfo=timezone.utc)
    boundary_time = datetime(2026, 8, 19, 12, 0, tzinfo=timezone.utc)
    known = store.record_identification(
        "field-model-v1",
        Identification(True, "radio-a", "radio-a", 0.1, 0.25),
        observed_at=known_time,
        provenance={"capture_id": "preserve-known"},
    )
    unknown = store.record_identification(
        "field-model-v1",
        Identification(False, None, "radio-b", 0.7, 0.25),
        observed_at=unknown_time,
        provenance={"capture_id": "preserve-unknown"},
    )
    legacy_boundary = store.record_identification(
        "field-model-v1",
        Identification(True, "radio-a", "radio-a", 0.2, 0.25),
        observed_at=boundary_time,
        provenance={"capture_id": "migrate-boundary"},
    )
    store.close()

    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            UPDATE identifications
            SET distance = threshold
            WHERE observation_id = ?
            """,
            (legacy_boundary.observation_id,),
        )
        connection.execute("PRAGMA user_version = 1")
        unrelated_before = connection.execute(
            """
            SELECT *
            FROM identifications
            WHERE observation_id IN (?, ?)
            ORDER BY observation_id
            """,
            (known.observation_id, unknown.observation_id),
        ).fetchall()

    reopened = SQLiteStore.open(database)
    try:
        history = reopened.get_emitter_history("radio-a")
        migrated_unknowns = reopened.list_unknown_observations()
        unrelated_emitter = reopened.get_emitter("radio-b")
    finally:
        reopened.close()

    assert history is not None
    assert history.identifications == (known,)
    assert history.emitter.first_seen_at == known_time
    assert history.emitter.last_seen_at == known_time
    assert [record.observation_id for record in migrated_unknowns] == [
        unknown.observation_id,
        legacy_boundary.observation_id,
    ]
    migrated_boundary = migrated_unknowns[1]
    assert not migrated_boundary.known
    assert migrated_boundary.predicted_emitter is None
    assert migrated_boundary.nearest_emitter == "radio-a"
    assert migrated_boundary.distance == migrated_boundary.threshold == 0.25
    assert migrated_boundary.provenance == {"capture_id": "migrate-boundary"}
    assert unrelated_emitter is not None
    assert unrelated_emitter.metadata == {"preserve": "metadata"}

    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2
        unrelated_after = connection.execute(
            """
            SELECT *
            FROM identifications
            WHERE observation_id IN (?, ?)
            ORDER BY observation_id
            """,
            (known.observation_id, unknown.observation_id),
        ).fetchall()
        boundary_row = connection.execute(
            """
            SELECT known, predicted_emitter_key, predicted_emitter_json
            FROM identifications
            WHERE observation_id = ?
            """,
            (legacy_boundary.observation_id,),
        ).fetchone()
    assert unrelated_after == unrelated_before
    assert boundary_row == (0, None, None)


def test_loading_detects_corrupted_tensor_bytes(tmp_path: Path) -> None:
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    store.save_model_state(
        "field-model-v1", EmitterModel(device="cpu", seed=67).state
    )
    store.close()
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            UPDATE encoder_tensors
            SET tensor_data = zeroblob(length(tensor_data))
            WHERE model_version = 'field-model-v1'
              AND ordinal = 0
            """
        )

    reopened = SQLiteStore.open(database)
    try:
        with pytest.raises(StoreCorruptionError, match="checksum"):
            reopened.load_model_state("field-model-v1")
    finally:
        reopened.close()


def test_loading_detects_a_deleted_non_base_prototype(tmp_path: Path) -> None:
    initial = EmitterModel(device="cpu", seed=68).state
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes={
            "radio-a": torch.nn.functional.one_hot(
                torch.tensor(0), 38
            ).float(),
            "radio-b": torch.nn.functional.one_hot(
                torch.tensor(1), 38
            ).float(),
            "radio-c": torch.nn.functional.one_hot(
                torch.tensor(2), 38
            ).float(),
        },
    )
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    store.save_model_state("field-model-v1", state)
    store.close()
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            DELETE FROM model_prototypes
            WHERE model_version = 'field-model-v1'
              AND emitter_id_json = '["str","radio-c"]'
            """
        )

    reopened = SQLiteStore.open(database)
    try:
        with pytest.raises(StoreCorruptionError, match="prototype count"):
            reopened.load_model_state("field-model-v1")
    finally:
        reopened.close()


def test_open_rejects_an_unsupported_store_schema_version(tmp_path: Path) -> None:
    database = tmp_path / "future.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA user_version = 99")

    with pytest.raises(UnsupportedStoreVersionError, match="schema 99"):
        SQLiteStore.open(database)


def test_open_wraps_connection_failures_as_store_errors(tmp_path: Path) -> None:
    directory = tmp_path / "not-a-database"
    directory.mkdir()

    with pytest.raises(StoreError, match="open SQLite store"):
        SQLiteStore.open(directory)


def test_open_rejects_views_masquerading_as_the_current_schema(
    tmp_path: Path,
) -> None:
    database = tmp_path / "impostor.sqlite3"
    with sqlite3.connect(database) as connection:
        for name in (
            "emitters",
            "model_states",
            "encoder_tensors",
            "model_prototypes",
            "prototype_versions",
            "enrollments",
            "identifications",
        ):
            connection.execute(f'CREATE VIEW "{name}" AS SELECT 1 AS bogus')
        connection.execute("PRAGMA user_version = 1")

    with pytest.raises(StoreCorruptionError, match="missing tables"):
        SQLiteStore.open(database)


def test_open_rejects_current_schema_tables_with_wrong_columns(
    tmp_path: Path,
) -> None:
    database = tmp_path / "wrong-columns.sqlite3"
    with sqlite3.connect(database) as connection:
        for name in (
            "emitters",
            "model_states",
            "encoder_tensors",
            "model_prototypes",
            "prototype_versions",
            "enrollments",
            "identifications",
        ):
            connection.execute(f'CREATE TABLE "{name}" (bogus INTEGER)')
        connection.execute("PRAGMA user_version = 1")

    with pytest.raises(StoreCorruptionError, match="columns"):
        SQLiteStore.open(database)


def test_open_rejects_current_schema_without_required_constraints(
    tmp_path: Path,
) -> None:
    database = tmp_path / "missing-constraints.sqlite3"
    columns_by_table = {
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
    with sqlite3.connect(database) as connection:
        for table, columns in columns_by_table.items():
            definitions = ", ".join(f'"{column}"' for column in columns)
            connection.execute(f'CREATE TABLE "{table}" ({definitions})')
        connection.execute("PRAGMA user_version = 1")

    with pytest.raises(StoreCorruptionError, match="primary key"):
        SQLiteStore.open(database)


def test_observation_provenance_rejects_raw_iq_tensors(tmp_path: Path) -> None:
    initial = EmitterModel(device="cpu", seed=71).state
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    threshold = ThresholdStatistics(
        sample_count=4,
        mean=0.25,
        std=0.0,
        confidence=0.95,
        scale=1.0,
        threshold=0.25,
        calibrated_emitters=("radio-a", "radio-b"),
    )
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes=prototypes,
        threshold_statistics=threshold,
    )
    store = SQLiteStore.open(tmp_path / "sei.sqlite3")
    store.save_model_state("field-model-v1", state)

    with pytest.raises(StoreValidationError, match="raw signal data"):
        store.record_identification(
            "field-model-v1",
            Identification(False, None, "radio-b", 0.70, 0.25),
            observed_at=datetime(2026, 8, 19, 16, 0, tzinfo=timezone.utc),
            provenance={"capture_id": "capture-raw", "iq": torch.zeros(2, 64)},
        )

    assert store.list_unknown_observations() == ()
    store.close()


def test_unsafe_emitter_ids_are_rejected_without_a_partial_model_save(
    tmp_path: Path,
) -> None:
    class UnsafeEmitterId:
        pass

    first_id = UnsafeEmitterId()
    second_id = UnsafeEmitterId()
    initial = EmitterModel(device="cpu", seed=73).state
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=(first_id, second_id),
        prototypes={
            first_id: torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
            second_id: torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
        },
    )
    EmitterModel.from_state(state, device="cpu")
    store = SQLiteStore.open(tmp_path / "sei.sqlite3")

    with pytest.raises(StoreValidationError, match="safe"):
        store.save_model_state("unsafe-model-v1", state)

    assert store.list_model_states() == ()
    assert store.list_emitters() == ()
    store.close()


def test_loading_rejects_a_prototype_relabelled_to_another_encoder(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(device="cpu", seed=79).state
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes={
            "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
            "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
        },
    )
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    store.save_model_state("field-model-v1", state)
    store.close()
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            UPDATE model_prototypes
            SET encoder_version = 'different-encoder-v9'
            WHERE model_version = 'field-model-v1'
              AND emitter_key = '["str","radio-a"]'
            """
        )

    with pytest.raises(StoreCorruptionError, match="broken foreign keys"):
        SQLiteStore.open(database)


def test_loading_detects_a_prototype_relabelled_to_an_equal_numeric_id(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(device="cpu", seed=81).state
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=(1, 2),
        prototypes={
            1: torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
            2: torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
        },
    )
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    store.save_model_state("field-model-v1", state)
    store.close()
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            UPDATE model_prototypes
            SET emitter_id_json = '["float","0x1.0000000000000p+0"]'
            WHERE model_version = 'field-model-v1'
              AND emitter_id_json = '["int","1"]'
            """
        )

    reopened = SQLiteStore.open(database)
    try:
        with pytest.raises(StoreCorruptionError, match="checksum"):
            reopened.load_model_state("field-model-v1")
    finally:
        reopened.close()


def test_open_does_not_claim_an_unversioned_nonempty_database(
    tmp_path: Path,
) -> None:
    database = tmp_path / "unrelated.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE unrelated (value TEXT)")

    with pytest.raises(StoreCorruptionError, match="schema version 0.*not empty"):
        SQLiteStore.open(database)

    with sqlite3.connect(database) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_schema WHERE type = 'table'"
            )
        }
    assert tables == {"unrelated"}


def test_model_save_rolls_back_when_a_late_related_write_fails(
    tmp_path: Path,
) -> None:
    initial = EmitterModel(device="cpu", seed=83).state
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes={
            "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
            "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
        },
    )
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TRIGGER fail_second_prototype
            BEFORE INSERT ON model_prototypes
            WHEN NEW.ordinal = 1
            BEGIN
                SELECT RAISE(ABORT, 'simulated late failure');
            END
            """
        )

    with pytest.raises(StoreError, match="could not save.*field-model-v1"):
        store.save_model_state("field-model-v1", state)

    assert store.list_model_states() == ()
    assert store.list_emitters() == ()
    store.close()


def test_emitter_upsert_preserves_omitted_metadata_and_rejects_non_mappings(
    tmp_path: Path,
) -> None:
    store = SQLiteStore.open(tmp_path / "sei.sqlite3")
    store.upsert_emitter("radio-a", metadata={"make": "DJI"})

    unchanged = store.upsert_emitter("radio-a")
    with pytest.raises(StoreValidationError, match="metadata.*mapping"):
        store.upsert_emitter("radio-a", metadata=[])  # type: ignore[arg-type]

    assert unchanged.metadata == {"make": "DJI"}
    assert store.get_emitter("radio-a") == unchanged
    store.close()


def test_loading_detects_same_shaped_encoder_tensors_swapped_between_names(
    tmp_path: Path,
) -> None:
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    store.save_model_state(
        "field-model-v1", EmitterModel(device="cpu", seed=89).state
    )
    store.close()
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            UPDATE encoder_tensors
            SET tensor_data = CASE name
                    WHEN 'stem_norm.weight' THEN (
                        SELECT tensor_data FROM encoder_tensors
                        WHERE model_version = 'field-model-v1'
                          AND name = 'stem_norm.bias'
                    )
                    ELSE (
                        SELECT tensor_data FROM encoder_tensors
                        WHERE model_version = 'field-model-v1'
                          AND name = 'stem_norm.weight'
                    )
                END,
                checksum = CASE name
                    WHEN 'stem_norm.weight' THEN (
                        SELECT checksum FROM encoder_tensors
                        WHERE model_version = 'field-model-v1'
                          AND name = 'stem_norm.bias'
                    )
                    ELSE (
                        SELECT checksum FROM encoder_tensors
                        WHERE model_version = 'field-model-v1'
                          AND name = 'stem_norm.weight'
                    )
                END
            WHERE model_version = 'field-model-v1'
              AND name IN ('stem_norm.weight', 'stem_norm.bias')
            """
        )

    reopened = SQLiteStore.open(database)
    try:
        with pytest.raises(StoreCorruptionError, match="checksum"):
            reopened.load_model_state("field-model-v1")
    finally:
        reopened.close()


def test_python_equal_numeric_ids_refer_to_one_physical_emitter(
    tmp_path: Path,
) -> None:
    store = SQLiteStore.open(tmp_path / "sei.sqlite3")
    store.upsert_emitter(1, metadata={"label": "integer"})

    updated = store.upsert_emitter(1.0, metadata={"label": "float"})

    assert len(store.list_emitters()) == 1
    assert store.get_emitter(1) == updated
    assert store.get_emitter(1.0) == updated
    assert updated.emitter_id == 1.0
    assert updated.metadata == {"label": "float"}
    store.close()


def test_unknown_history_rejects_corrupted_array_provenance(tmp_path: Path) -> None:
    initial = EmitterModel(device="cpu", seed=97).state
    prototypes = {
        "radio-a": torch.nn.functional.one_hot(torch.tensor(0), 38).float(),
        "radio-b": torch.nn.functional.one_hot(torch.tensor(1), 38).float(),
    }
    threshold = ThresholdStatistics(
        sample_count=4,
        mean=0.25,
        std=0.0,
        confidence=0.95,
        scale=1.0,
        threshold=0.25,
        calibrated_emitters=("radio-a", "radio-b"),
    )
    state = replace(
        initial,
        encoder_frozen=True,
        base_emitters=("radio-a", "radio-b"),
        prototypes=prototypes,
        threshold_statistics=threshold,
    )
    database = tmp_path / "sei.sqlite3"
    store = SQLiteStore.open(database)
    store.save_model_state("field-model-v1", state)
    store.record_identification(
        "field-model-v1",
        Identification(False, None, "radio-b", 0.70, 0.25),
        observed_at=datetime(2026, 8, 19, 17, 0, tzinfo=timezone.utc),
        provenance={"capture_id": "unknown-corrupt"},
    )
    store.close()
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            UPDATE identifications
            SET provenance_json = '{"iq":[[1.0,-1.0]]}'
            """
        )

    reopened = SQLiteStore.open(database)
    try:
        with pytest.raises(StoreCorruptionError, match="provenance"):
            reopened.list_unknown_observations()
    finally:
        reopened.close()
