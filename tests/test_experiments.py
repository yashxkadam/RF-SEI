from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import replace
from pathlib import Path

import pytest

from sei.experiments import (
    ABLATION_PRESET_NAMES,
    DatasetIdentity,
    EndToEndResult,
    ExperimentConfig,
    ExperimentError,
    ExperimentMetrics,
    ExperimentPlan,
    MetaEpisodeConfig,
    aggregate_fold_metrics,
    ablation_availability,
    ablation_presets,
    run_end_to_end,
    run_experiment,
    sample_meta_episodes,
    write_end_to_end_report,
)
from sei.signals import (
    CaptureRecord,
    IQEncoding,
    SignalCorpus,
    SignalSplits,
    WindowDataset,
)


_UAV_SMOKE_ROOT = os.environ.get("SEI_UAV_SMOKE_ROOT")
_SYNTHETIC_E2E_DATASET = DatasetIdentity(
    name="temporary synthetic I/Q",
    version="1",
    loader="test fixture",
    source="temporary files",
)


class _StreamingOnlyWindowDataset(WindowDataset):
    def __iter__(self):  # type: ignore[no-untyped-def]
        raise AssertionError("lazy experiment data must be consumed by index")


def test_every_ablation_preset_is_explicit_and_preserves_comparison_protocol() -> None:
    base = ExperimentConfig(
        seed=103,
        base_emitter_count=3,
        incremental_emitter_count=2,
        unknown_emitter_count=1,
        epochs=2,
        batch_size=7,
        threshold_confidence=0.91,
        threshold_scale=1.2,
    )

    presets = ablation_presets(base)

    assert tuple(presets) == ABLATION_PRESET_NAMES == (
        "baseline",
        "ofscil_complete",
        "ofscil_complete_meta",
        "ofscil_complete_meta_orthogonal",
        "ofscil_complete_meta_calibrator",
        "full_current_phase",
    )
    protocol_fields = (
        "base_emitter_count",
        "incremental_emitter_count",
        "unknown_emitter_count",
        "seed",
        "device",
        "deterministic",
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "patience",
        "min_delta",
        "max_gradient_norm",
        "threshold_confidence",
        "threshold_scale",
        "enrollment_session_size",
    )
    for configuration in presets.values():
        for field_name in protocol_fields:
            expected = (
                base.incremental_emitter_count
                if field_name == "enrollment_session_size"
                else getattr(base, field_name)
            )
            assert getattr(configuration, field_name) == expected
        assert not hasattr(configuration, "multi_feature_input")
        assert not hasattr(configuration, "reciprocal_points")

    baseline = presets["baseline"]
    assert baseline.augmentation_mode == "noise_consistency"
    assert not baseline.calibrate_enrollment
    assert baseline.meta_episode_count == 0
    assert baseline.prototype_separation_weight == 0.0
    assert not baseline.learned_meta_calibrator
    assert not baseline.cluster_unknowns

    complete = presets["ofscil_complete"]
    assert complete.augmentation_mode == "ofscil_class"
    assert complete.calibrate_enrollment
    assert complete.meta_episode_count == 0

    assert presets["ofscil_complete_meta"].meta_episode_count > 1
    assert (
        presets["ofscil_complete_meta_orthogonal"].prototype_separation_weight
        > 0.0
    )
    assert presets["ofscil_complete_meta_calibrator"].learned_meta_calibrator
    full = presets["full_current_phase"]
    assert full.augmentation_mode == "ofscil_class"
    assert full.calibrate_enrollment
    assert full.meta_episode_count > 1
    assert full.meta_unknown_margin_weight > 0.0
    assert full.prototype_separation_weight > 0.0
    assert full.learned_meta_calibrator
    assert full.cluster_unknowns


def test_deferred_ablations_are_reported_but_not_numerically_available() -> None:
    availability = ablation_availability()

    assert tuple(availability["available"]) == ABLATION_PRESET_NAMES
    assert set(availability["deferred"]) == {
        "multi_feature",
        "reciprocal_osr",
        "full_combined",
    }
    assert set(availability["deferred"]).isdisjoint(
        availability["available"]
    )
    assert availability["strongest_current"] == "full_current_phase"


def test_meta_episode_sampling_is_seeded_disjoint_and_exact_k_shot() -> None:
    labels = tuple(
        emitter_id
        for emitter_id in (
            "radio-a",
            "radio-b",
            "radio-c",
            "radio-d",
            "radio-e",
            "radio-f",
        )
        for _ in range(6)
    )
    configuration = MetaEpisodeConfig(
        episode_count=3,
        pseudo_old_emitter_count=2,
        pseudo_new_emitter_count=2,
        pseudo_unknown_emitter_count=2,
        support_shots=2,
        query_shots=2,
        seed=101,
    )

    episodes = sample_meta_episodes(labels, configuration)
    repeated = sample_meta_episodes(labels, configuration)

    assert episodes == repeated
    assert len(episodes) == 3
    for episode in episodes:
        old = set(episode.pseudo_old_emitters)
        new = set(episode.pseudo_new_emitters)
        unknown = set(episode.pseudo_unknown_emitters)
        assert not old & new
        assert not old & unknown
        assert not new & unknown
        for emitter_id in new:
            assert sum(
                label == emitter_id for _, label in episode.support_samples
            ) == 2
            assert sum(
                label == emitter_id for _, label in episode.new_query_samples
            ) == 2
        assert {label for _, label in episode.old_query_samples} == old
        assert {label for _, label in episode.new_query_samples} == new
        assert {label for _, label in episode.unknown_query_samples} == unknown
        sample_indices = [
            index
            for collection in (
                episode.support_samples,
                episode.old_query_samples,
                episode.new_query_samples,
                episode.unknown_query_samples,
            )
            for index, _ in collection
        ]
        assert len(sample_indices) == len(set(sample_indices))


def _synthetic_splits(
    tmp_path: Path,
    *,
    windows_per_group: int = 6,
    captures_per_group: int = 1,
    emitters: tuple[str, ...] = (
        "radio-a",
        "radio-b",
        "radio-c",
        "radio-d",
    ),
) -> SignalSplits:
    records: list[CaptureRecord] = []
    window_length = 64
    for emitter_index, emitter_id in enumerate(emitters):
        for group_index in range(3):
            for capture_index in range(captures_per_group):
                pairs = [
                    (
                        math.cos(
                            (emitter_index + 1) * sample / 9.0
                            + group_index / 10.0
                            + capture_index / 100.0
                        ),
                        math.sin(
                            (emitter_index + 1) * sample / 9.0
                            + group_index / 10.0
                            + capture_index / 100.0
                        ),
                    )
                    for sample in range(window_length * windows_per_group)
                ]
                capture_id = (
                    f"{emitter_id}-group-{group_index}-capture-{capture_index}"
                )
                capture_path = tmp_path / f"{capture_id}.bin"
                capture_path.write_bytes(
                    struct.pack(
                        f"<{len(pairs) * 2}f",
                        *(component for pair in pairs for component in pair),
                    )
                )
                records.append(
                    CaptureRecord(
                        capture_id=capture_id,
                        capture_path=capture_path,
                        emitter_id=emitter_id,
                        split_group_id=(emitter_id, str(group_index)),
                        sample_count=len(pairs),
                        sample_rate=10_000_000,
                        center_frequency=(
                            2_406_500_000
                            + 10_000_000 * (emitter_index % 3)
                        ),
                        encoding=IQEncoding("<f4"),
                        metadata={
                            "distance": f"{6 + 3 * group_index}ft",
                            "burst": f"burst-{group_index + 1}",
                        },
                    )
                )

    return SignalCorpus(records).split(
        window_length=window_length,
        stride=window_length,
        ratios=(1 / 3, 1 / 3, 1 / 3),
        seed=11,
        normalization="unit_power",
    )


def _synthetic_e2e_configuration() -> ExperimentConfig:
    return ExperimentConfig(
        seed=29,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )


def _synthetic_e2e_plan() -> ExperimentPlan:
    return ExperimentPlan(
        seed=29,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )


def _run_synthetic_e2e(
    tmp_path: Path,
    *,
    run_id: str,
    limitations: tuple[str, ...] = (),
) -> tuple[SignalSplits, EndToEndResult]:
    splits = _synthetic_splits(tmp_path)
    return splits, run_end_to_end(
        splits,
        _synthetic_e2e_configuration(),
        plan=_synthetic_e2e_plan(),
        dataset=_SYNTHETIC_E2E_DATASET,
        run_id=run_id,
        limitations=limitations,
    )


def test_same_seed_produces_the_same_disjoint_emitter_plan() -> None:
    emitters = ("radio-f", "radio-c", "radio-a", "radio-e", "radio-b", "radio-d")
    configuration = ExperimentConfig(
        seed=2026,
        base_emitter_count=2,
        incremental_emitter_count=2,
        unknown_emitter_count=2,
    )

    first = ExperimentPlan.from_emitters(emitters, configuration)
    second = ExperimentPlan.from_emitters(reversed(emitters), configuration)

    assert first == second
    assert len(first.base_emitters) == 2
    assert len(first.incremental_emitters) == 2
    assert len(first.unknown_emitters) == 2
    assert set(first.base_emitters).isdisjoint(first.incremental_emitters)
    assert set(first.base_emitters).isdisjoint(first.unknown_emitters)
    assert set(first.incremental_emitters).isdisjoint(first.unknown_emitters)
    assert set(first.all_emitters) == set(emitters)


def test_different_seeds_change_generated_role_or_session_assignments() -> None:
    emitters = ("radio-f", "radio-c", "radio-a", "radio-e", "radio-b", "radio-d")
    first = ExperimentPlan.from_emitters(
        emitters,
        ExperimentConfig(
            seed=0,
            base_emitter_count=2,
            incremental_emitter_count=2,
            unknown_emitter_count=2,
        ),
    )
    second = ExperimentPlan.from_emitters(
        emitters,
        ExperimentConfig(
            seed=1,
            base_emitter_count=2,
            incremental_emitter_count=2,
            unknown_emitter_count=2,
        ),
    )

    assert (
        first.base_emitters,
        first.incremental_emitters,
        first.unknown_emitters,
    ) != (
        second.base_emitters,
        second.incremental_emitters,
        second.unknown_emitters,
    )


@pytest.mark.parametrize("seed", (-1, 2**64))
def test_experiment_configuration_rejects_seeds_outside_the_model_range(
    seed: int,
) -> None:
    with pytest.raises(ValueError, match=r"seed must be between 0 and 2\*\*64 - 1"):
        ExperimentConfig(
            seed=seed,
            base_emitter_count=2,
            incremental_emitter_count=1,
            unknown_emitter_count=1,
        )


def test_automatic_unknown_clustering_rejects_search_above_model_cap() -> None:
    with pytest.raises(ValueError, match="max_unknown_clusters must be at most 32"):
        ExperimentConfig(
            base_emitter_count=2,
            incremental_emitter_count=1,
            unknown_emitter_count=1,
            cluster_unknowns=True,
            unknown_cluster_count=None,
            max_unknown_clusters=33,
        )


def test_balanced_role_rotations_are_deterministic_and_fair() -> None:
    configuration = ExperimentConfig(
        seed=211,
        base_emitter_count=4,
        incremental_emitter_count=2,
        unknown_emitter_count=1,
    )
    emitters = tuple(f"m100{index}" for index in range(1, 8))

    rotations = ExperimentPlan.balanced_rotations(emitters, configuration)

    assert rotations == ExperimentPlan.balanced_rotations(emitters, configuration)
    assert len(rotations) == 7
    for plan in rotations:
        assert len(plan.base_emitters) == 4
        assert len(plan.incremental_emitters) == 2
        assert len(plan.unknown_emitters) == 1
        assert set(plan.all_emitters) == set(emitters)
    for emitter_id in emitters:
        assert sum(emitter_id in plan.base_emitters for plan in rotations) == 4
        assert sum(emitter_id in plan.incremental_emitters for plan in rotations) == 2
        assert sum(emitter_id in plan.unknown_emitters for plan in rotations) == 1


def test_explicit_plan_rejects_an_emitter_in_multiple_roles() -> None:
    with pytest.raises(ExperimentError, match="multiple experiment roles"):
        ExperimentPlan(
            seed=2026,
            base_emitters=("radio-a", "radio-b"),
            incremental_emitters=("radio-b",),
            unknown_emitters=("radio-c",),
        )


@pytest.mark.parametrize("seed", [True, 1.0])
def test_explicit_plan_requires_an_integer_seed(seed: object) -> None:
    with pytest.raises(TypeError, match="seed must be an integer"):
        ExperimentPlan(
            seed=seed,  # type: ignore[arg-type]
            base_emitters=("radio-a", "radio-b"),
            incremental_emitters=("radio-c",),
            unknown_emitters=("radio-d",),
        )


@pytest.mark.parametrize("seed", (-1, 2**64))
def test_explicit_plan_rejects_seeds_outside_the_model_range(seed: int) -> None:
    with pytest.raises(ValueError, match=r"seed must be between 0 and 2\*\*64 - 1"):
        ExperimentPlan(
            seed=seed,
            base_emitters=("radio-a", "radio-b"),
            incremental_emitters=("radio-c",),
            unknown_emitters=("radio-d",),
        )


def test_session_selects_exactly_five_non_test_support_samples(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    plan = ExperimentPlan(
        seed=17,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    support = plan.support_samples(splits, "radio-c")

    assert len(support) == 5
    repeated_support = plan.support_samples(splits, "radio-c")
    assert tuple(
        (sample.capture_id, sample.window_range) for sample in support
    ) == tuple((sample.capture_id, sample.window_range) for sample in repeated_support)
    assert all(sample.emitter_id == "radio-c" for sample in support)
    assert {sample.capture_id for sample in support} <= set(splits.train.capture_ids)
    assert {sample.capture_id for sample in support}.isdisjoint(splits.test.capture_ids)


def test_session_can_require_five_distinct_enrollment_captures(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(
        tmp_path,
        windows_per_group=1,
        captures_per_group=6,
    )
    plan = ExperimentPlan(
        seed=17,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    support = plan.support_samples(
        splits,
        "radio-c",
        require_distinct_captures=True,
    )

    assert len(support) == 5
    assert len({sample.capture_id for sample in support}) == 5
    repeated = plan.support_samples(
        splits,
        "radio-c",
        require_distinct_captures=True,
    )
    assert tuple(
        (sample.capture_id, sample.window_range) for sample in support
    ) == tuple((sample.capture_id, sample.window_range) for sample in repeated)


def test_distinct_enrollment_ignores_captures_too_short_for_a_window(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(
        tmp_path,
        windows_per_group=1,
        captures_per_group=6,
    )
    incremental = [
        capture
        for capture in splits.train.captures
        if capture.emitter_id == "radio-c"
    ]
    shortened_ids = {capture.capture_id for capture in incremental[:2]}
    train = WindowDataset(
        tuple(
            replace(capture, sample_count=32)
            if capture.capture_id in shortened_ids
            else capture
            for capture in splits.train.captures
        ),
        window_length=splits.train.window_length,
        stride=splits.train.stride,
        normalization=splits.train.normalization,
    )
    plan = ExperimentPlan(
        seed=17,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    with pytest.raises(ExperimentError, match=r"distinct.*found 4"):
        plan.support_samples(
            replace(splits, train=train),
            "radio-c",
            require_distinct_captures=True,
        )


def test_run_enrolls_two_emitters_from_five_distinct_captures_each(
    tmp_path: Path,
) -> None:
    emitters = tuple(f"radio-{letter}" for letter in "abcdefg")
    splits = _synthetic_splits(
        tmp_path,
        windows_per_group=1,
        captures_per_group=6,
        emitters=emitters,
    )
    configuration = ExperimentConfig(
        seed=73,
        base_emitter_count=4,
        incremental_emitter_count=2,
        unknown_emitter_count=1,
        epochs=1,
        batch_size=12,
        enrollment_session_size=2,
        require_distinct_enrollment_captures=True,
    )
    plan = ExperimentPlan(
        seed=73,
        base_emitters=emitters[:4],
        incremental_emitters=emitters[4:6],
        unknown_emitters=emitters[6:],
    )

    result = run_experiment(splits, configuration, plan=plan)

    assert len(result.evaluations) == 2
    support = result.evaluations[-1].support_samples
    assert len(support) == 10
    for emitter_id in plan.incremental_emitters:
        capture_ids = {
            capture_id
            for _, capture_id, _, _ in support
            if capture_id.startswith(f"{emitter_id}-")
        }
        assert len(capture_ids) == 5


def test_end_to_end_accepts_lazy_indexable_splits_without_eager_iteration(
    tmp_path: Path,
) -> None:
    emitters = tuple(f"radio-{letter}" for letter in "abcdefg")
    prepared = _synthetic_splits(
        tmp_path,
        windows_per_group=1,
        captures_per_group=6,
        emitters=emitters,
    )

    def streaming(dataset: WindowDataset) -> WindowDataset:
        return _StreamingOnlyWindowDataset(
            dataset.captures,
            window_length=dataset.window_length,
            stride=dataset.stride,
            normalization=dataset.normalization,
        )

    splits = SignalSplits(
        train=streaming(prepared.train),
        validation=streaming(prepared.validation),
        test=streaming(prepared.test),
    )
    configuration = ExperimentConfig(
        seed=79,
        base_emitter_count=4,
        incremental_emitter_count=2,
        unknown_emitter_count=1,
        epochs=1,
        batch_size=12,
        enrollment_session_size=2,
        require_distinct_enrollment_captures=True,
    )
    plan = ExperimentPlan(
        seed=79,
        base_emitters=emitters[:4],
        incremental_emitters=emitters[4:6],
        unknown_emitters=emitters[6:],
    )

    result = run_end_to_end(
        splits,
        configuration,
        plan=plan,
        dataset=_SYNTHETIC_E2E_DATASET,
        run_id="streaming-e2e",
    )

    assert result.status == "PASS"
    assert result.experiment.training_report.epochs_run == 1
    assert result.experiment.evaluations[-1].metrics.sample_count == len(splits.test)
    assert result.predictions_before_restore == result.predictions_after_restore


def test_session_reports_when_five_training_shots_are_unavailable(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path, windows_per_group=4)
    plan = ExperimentPlan(
        seed=19,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    with pytest.raises(
        ExperimentError,
        match=r"radio-c.*exactly five.*found 4",
    ):
        plan.support_samples(splits, "radio-c")


def test_session_rejects_support_that_overlaps_test_evaluation(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    unsafe_splits = SignalSplits(
        train=splits.train,
        validation=splits.validation,
        test=splits.train,
    )
    plan = ExperimentPlan(
        seed=23,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    with pytest.raises(ExperimentError, match=r"support.*overlaps.*test"):
        plan.support_samples(unsafe_splits, "radio-c")


def test_session_ignores_overlapping_candidates_when_five_clean_shots_exist(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    contaminated_capture = next(
        capture
        for capture in splits.test.captures
        if capture.emitter_id == "radio-c"
    )
    mixed_train = WindowDataset(
        splits.train.captures + (contaminated_capture,),
        window_length=64,
        stride=64,
        normalization="unit_power",
    )
    mixed_splits = SignalSplits(
        train=mixed_train,
        validation=splits.validation,
        test=splits.test,
    )
    plan = ExperimentPlan(
        seed=23,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    support = plan.support_samples(mixed_splits, "radio-c")

    assert len(support) == 5
    assert {sample.capture_id for sample in support}.isdisjoint(
        splits.test.capture_ids
    )


def test_run_rejects_validation_samples_that_overlap_test(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    unsafe_splits = SignalSplits(
        train=splits.train,
        validation=splits.test,
        test=splits.test,
    )
    configuration = ExperimentConfig(
        seed=24,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )
    plan = ExperimentPlan(
        seed=24,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    with pytest.raises(ExperimentError, match=r"validation.*overlaps.*test"):
        run_experiment(unsafe_splits, configuration, plan=plan)


def test_run_rejects_training_samples_that_overlap_test(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    unsafe_splits = SignalSplits(
        train=splits.test,
        validation=splits.validation,
        test=splits.test,
    )
    configuration = ExperimentConfig(
        seed=25,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )
    plan = ExperimentPlan(
        seed=25,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    with pytest.raises(ExperimentError, match=r"train.*overlaps.*test"):
        run_experiment(unsafe_splits, configuration, plan=plan)


def test_metrics_and_confusion_matrix_are_correct() -> None:
    metrics = ExperimentMetrics.from_predictions(
        true_emitters=(
            "radio-a",
            "radio-a",
            "radio-b",
            "radio-b",
            "intruder",
            "intruder",
        ),
        predicted_emitters=(
            "radio-a",
            None,
            "radio-b",
            "radio-a",
            None,
            "radio-b",
        ),
        known_emitters=("radio-a", "radio-b"),
        old_emitters=("radio-a",),
        new_emitters=("radio-b",),
    )

    assert metrics.known_identification_accuracy == pytest.approx(0.5)
    assert metrics.unknown_detection_accuracy == pytest.approx(2 / 3)
    assert metrics.unknown_detection_precision == pytest.approx(0.5)
    assert metrics.unknown_detection_recall == pytest.approx(0.5)
    assert metrics.unknown_detection_f1 == pytest.approx(0.5)
    assert metrics.overall_accuracy == pytest.approx(0.5)
    assert metrics.old_emitter_accuracy == pytest.approx(0.5)
    assert metrics.new_emitter_accuracy == pytest.approx(0.5)
    assert metrics.per_emitter_accuracy == {
        "intruder": pytest.approx(0.5),
        "radio-a": pytest.approx(0.5),
        "radio-b": pytest.approx(0.5),
    }
    assert metrics.harmonic_accuracy == pytest.approx(0.5)
    assert metrics.confusion_labels == ("radio-a", "radio-b", "UNKNOWN")
    assert metrics.confusion_matrix == (
        (1, 0, 1),
        (1, 1, 0),
        (0, 1, 1),
    )


def test_metrics_reserve_unknown_as_the_confusion_label() -> None:
    with pytest.raises(ExperimentError, match=r"UNKNOWN.*reserved"):
        ExperimentMetrics.from_predictions(
            true_emitters=("UNKNOWN",),
            predicted_emitters=("UNKNOWN",),
            known_emitters=("UNKNOWN",),
            old_emitters=("UNKNOWN",),
        )


def test_metrics_explicitly_represent_empty_groups_and_zero_denominators() -> None:
    empty = ExperimentMetrics.from_predictions(
        true_emitters=(),
        predicted_emitters=(),
        known_emitters=("radio-a",),
        old_emitters=("radio-a",),
    )
    missed_unknown = ExperimentMetrics.from_predictions(
        true_emitters=("radio-a", "intruder"),
        predicted_emitters=("radio-a", "radio-a"),
        known_emitters=("radio-a",),
        old_emitters=("radio-a",),
    )
    all_wrong = ExperimentMetrics.from_predictions(
        true_emitters=("radio-a", "radio-b"),
        predicted_emitters=(None, None),
        known_emitters=("radio-a", "radio-b"),
        old_emitters=("radio-a",),
        new_emitters=("radio-b",),
    )

    assert empty.known_identification_accuracy is None
    assert empty.unknown_detection_accuracy is None
    assert empty.unknown_detection_precision is None
    assert empty.unknown_detection_recall is None
    assert empty.unknown_detection_f1 is None
    assert empty.overall_accuracy is None
    assert empty.old_emitter_accuracy is None
    assert empty.new_emitter_accuracy is None
    assert empty.harmonic_accuracy is None
    assert empty.confusion_matrix == ((0, 0), (0, 0))
    assert missed_unknown.unknown_detection_precision is None
    assert missed_unknown.unknown_detection_recall == 0.0
    assert missed_unknown.unknown_detection_f1 is None
    assert all_wrong.old_emitter_accuracy == 0.0
    assert all_wrong.new_emitter_accuracy == 0.0
    assert all_wrong.harmonic_accuracy == 0.0


def test_fold_metrics_aggregate_mean_deviation_and_paired_baseline_change() -> None:
    truth = ("radio-a", "radio-a", "radio-b", "intruder")

    def metrics(predictions: tuple[str | None, ...]) -> ExperimentMetrics:
        return ExperimentMetrics.from_predictions(
            true_emitters=truth,
            predicted_emitters=predictions,
            known_emitters=("radio-a", "radio-b"),
            old_emitters=("radio-a",),
            new_emitters=("radio-b",),
        )

    aggregated = aggregate_fold_metrics(
        {
            "baseline": (
                metrics(("radio-a", None, "radio-b", "radio-b")),
                metrics(("radio-a", "radio-a", "radio-b", "radio-b")),
            ),
            "best": (
                metrics(("radio-a", None, "radio-b", None)),
                metrics(("radio-a", "radio-a", "radio-b", None)),
            ),
        }
    )

    assert aggregated["baseline"]["overall_accuracy"] == {
        "mean": pytest.approx(0.625),
        "standard_deviation": pytest.approx(0.125),
        "fold_count": 2,
        "paired_change_from_baseline": {
            "mean": pytest.approx(0.0),
            "standard_deviation": pytest.approx(0.0),
            "fold_count": 2,
        },
    }
    assert aggregated["best"]["overall_accuracy"][
        "paired_change_from_baseline"
    ] == {
        "mean": pytest.approx(0.25),
        "standard_deviation": pytest.approx(0.0),
        "fold_count": 2,
    }
    assert aggregated["baseline"]["per_emitter_accuracy"]["radio-a"] == {
        "mean": pytest.approx(0.75),
        "standard_deviation": pytest.approx(0.25),
        "fold_count": 2,
        "paired_change_from_baseline": {
            "mean": pytest.approx(0.0),
            "standard_deviation": pytest.approx(0.0),
            "fold_count": 2,
        },
    }
    assert aggregated["best"]["per_emitter_accuracy"]["intruder"][
        "paired_change_from_baseline"
    ]["mean"] == pytest.approx(1.0)


def test_tiny_synthetic_run_trains_evaluates_enrolls_and_reevaluates(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    configuration = ExperimentConfig(
        seed=29,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )
    plan = ExperimentPlan(
        seed=29,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    result = run_experiment(splits, configuration, plan=plan)
    assert result.configuration == configuration
    assert result.plan == plan
    assert result.training_report.epochs_run == 1
    assert result.training_runtime_seconds >= 0.0
    assert result.inference_runtime_seconds >= 0.0
    assert len(result.evaluations) == 2
    before, after = result.evaluations
    assert before.stage == "before_enrollment"
    assert before.enrolled_emitter is None
    assert before.known_emitters == ("radio-a", "radio-b")
    assert before.new_emitters == ()
    assert set(before.threshold_statistics.calibrated_emitters) == {
        "radio-a",
        "radio-b",
    }
    assert before.metrics.sample_count == len(splits.test)
    assert before.inference_runtime_seconds >= 0.0
    assert all(sample[0] == "validation" for sample in before.calibration_samples)
    assert after.stage == "after_session_1"
    assert after.enrolled_emitter == "radio-c"
    assert after.old_emitters == ("radio-a", "radio-b")
    assert after.new_emitters == ("radio-c",)
    assert after.known_emitters == ("radio-a", "radio-b", "radio-c")
    assert len(after.support_samples) == 5
    assert all(sample[0] == "train" for sample in after.support_samples)
    assert all(sample[0] == "validation" for sample in after.calibration_samples)
    assert set(after.threshold_statistics.calibrated_emitters) == {
        "radio-a",
        "radio-b",
        "radio-c",
    }
    assert after.metrics.sample_count == len(splits.test)
    assert result.final_known_emitters == ("radio-a", "radio-b", "radio-c")


def test_full_current_phase_runs_end_to_end_on_synthetic_iq(tmp_path: Path) -> None:
    emitters = (
        "radio-a",
        "radio-b",
        "radio-c",
        "radio-d",
        "radio-e",
        "radio-f",
    )
    splits = _synthetic_splits(tmp_path, emitters=emitters)
    base = ExperimentConfig(
        seed=109,
        base_emitter_count=3,
        incremental_emitter_count=2,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=9,
        threshold_scale=1e-6,
    )
    configuration = replace(
        ablation_presets(base)["full_current_phase"],
        meta_episode_count=2,
        unknown_cluster_count=1,
        max_unknown_clusters=1,
    )
    plan = ExperimentPlan(
        seed=109,
        base_emitters=("radio-a", "radio-b", "radio-c"),
        incremental_emitters=("radio-d", "radio-e"),
        unknown_emitters=("radio-f",),
    )

    end_to_end = run_end_to_end(
        splits,
        configuration,
        plan=plan,
        dataset=_SYNTHETIC_E2E_DATASET,
        run_id="full-current-phase",
    )
    result = end_to_end.experiment

    assert end_to_end.status == "PASS"
    assert result.meta_training_report is not None
    assert result.meta_training_report.episodes_run == 2
    assert result.final_model_state.meta_calibrator_trained
    assert result.encoder_frozen_after_base
    assert len(result.evaluations) == 2
    final = result.evaluations[-1]
    assert final.enrolled_emitters == ("radio-d", "radio-e")
    assert final.enrolled_emitter is None
    assert final.new_emitters == final.enrolled_emitters
    assert len(final.support_samples) == 10
    assert result.final_known_emitters == emitters[:-1]
    assert all(
        identification.threshold == final.threshold_statistics.threshold
        for identification in final.identifications
    )
    assert result.unknown_clustering is not None
    assert result.unknown_clustering.unknown_cluster_count == 1
    assert len(result.unknown_clustering.assignments) == sum(
        not identification.known for identification in final.identifications
    )
    document = end_to_end.to_dict()
    assert document["session_plan"] == [
        {
            "session_index": 1,
            "emitter_ids": ["radio-d", "radio-e"],
            "enrollment_shots": 10,
        }
    ]
    assert document["experiment"]["meta_training_report"]["episodes_run"] == 2
    assert document["experiment"]["unknown_clustering"][
        "unknown_cluster_count"
    ] == 1


def test_explicit_unknown_cluster_count_ignores_automatic_search_bounds(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    configuration = ExperimentConfig(
        seed=109,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
        threshold_scale=1e-6,
        cluster_unknowns=True,
        unknown_cluster_count=1,
        min_unknown_clusters=33,
        max_unknown_clusters=33,
    )

    result = run_experiment(
        splits,
        configuration,
        plan=ExperimentPlan(
            seed=109,
            base_emitters=("radio-a", "radio-b"),
            incremental_emitters=("radio-c",),
            unknown_emitters=("radio-d",),
        ),
    )

    assert result.unknown_clustering is not None
    assert result.unknown_clustering.unknown_cluster_count == 1


def test_synthetic_seven_fold_evaluation_completes_in_the_existing_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    emitters = tuple(f"radio-{letter}" for letter in "abcdefg")
    splits = _synthetic_splits(
        tmp_path,
        windows_per_group=1,
        captures_per_group=6,
        emitters=emitters,
    )
    configuration = ExperimentConfig(
        seed=83,
        base_emitter_count=4,
        incremental_emitter_count=2,
        unknown_emitter_count=1,
        epochs=1,
        batch_size=12,
        require_distinct_enrollment_captures=True,
    )
    schedule = ExperimentPlan.balanced_rotations(emitters, configuration)
    artifact_root = tmp_path / "artifacts" / "evaluation"
    resume_path = artifact_root / ".synthetic-seven-fold.checkpoint.json"

    result = run_end_to_end(
        splits,
        configuration,
        plans=schedule,
        modes=("baseline",),
        dataset=_SYNTHETIC_E2E_DATASET,
        run_id="synthetic-seven-fold",
        resume_path=resume_path,
    )

    assert result.status == "PASS"
    assert result.role_schedule == schedule
    assert len(result.fold_results) == 7
    assert {fold["mode"] for fold in result.fold_results} == {"baseline"}
    for fold in result.fold_results:
        assert fold["status"] == "PASS"
        assert all(
            len(capture_ids) == 5
            for capture_ids in fold["enrollment_capture_ids"].values()
        )
    assert result.aggregate_metrics["baseline"]["overall_accuracy"][
        "fold_count"
    ] == 7
    baseline_matrix = result.aggregate_confusion_matrices["baseline"]
    assert sum(map(sum, baseline_matrix["values"])) == 7 * len(splits.test)
    assert set(
        result.diagnostics["center_frequency_distribution_by_emitter"]
    ) == set(emitters)
    assert set(result.diagnostics["accuracy_by_distance"]) == {"baseline"}
    assert set(result.diagnostics["accuracy_by_center_frequency"]) == {
        "baseline"
    }
    assert result.diagnostics["frequency_identity_shortcut"][
        "potential_identity_shortcut"
    ]
    assert "hardware fingerprinting" in result.diagnostics[
        "frequency_identity_shortcut"
    ]["warning"]
    assert not (artifact_root / "synthetic-seven-fold").exists()
    checkpoint = json.loads(resume_path.read_text())
    assert len(checkpoint["fold_results"]) == 6
    assert checkpoint["grid_execution"]["requested_cell_count"] == 7
    with pytest.raises(ExperimentError, match="fingerprint mismatch"):
        run_end_to_end(
            splits,
            replace(configuration, epochs=2),
            plans=schedule,
            modes=("baseline",),
            dataset=_SYNTHETIC_E2E_DATASET,
            run_id="synthetic-seven-fold",
            resume_path=resume_path,
        )

    resumed = run_end_to_end(
        splits,
        configuration,
        plans=schedule,
        modes=("baseline",),
        dataset=_SYNTHETIC_E2E_DATASET,
        run_id="synthetic-seven-fold",
        resume_path=resume_path,
    )
    assert resumed.status == "PASS"
    assert resumed.grid_execution["resumed_cell_count"] == 6
    assert resumed.grid_execution["executed_cell_count"] == 1
    assert len(resumed.fold_results) == 7

    run_directory = write_end_to_end_report(
        resumed,
        artifact_root,
        resume_path=resume_path,
    )
    assert {path.name for path in run_directory.iterdir()} == {
        "result.json",
        "report.html",
    }
    assert [path.name for path in run_directory.parent.iterdir()] == [
        "synthetic-seven-fold"
    ]
    assert not resume_path.exists()
    document = json.loads((run_directory / "result.json").read_text())
    assert len(document["role_schedule"]) == 7
    assert len(document["fold_results"]) == 7
    assert "baseline" in document["aggregate_confusion_matrices"]
    report = (run_directory / "report.html").read_text()
    for section in (
        "protocol-summary",
        "role-schedule",
        "ablation-comparison",
        "paired-change",
        "aggregate-confusion-matrices",
        "dataset-diagnostics",
        "runtime-failures",
    ):
        assert f'id="{section}"' in report


def test_selected_balanced_fold_keeps_its_global_fold_index(tmp_path: Path) -> None:
    emitters = tuple(f"radio-{letter}" for letter in "abcdefg")
    splits = _synthetic_splits(
        tmp_path,
        windows_per_group=1,
        captures_per_group=6,
        emitters=emitters,
    )
    configuration = ExperimentConfig(
        seed=89,
        base_emitter_count=4,
        incremental_emitter_count=2,
        unknown_emitter_count=1,
        epochs=1,
        batch_size=12,
        require_distinct_enrollment_captures=True,
    )
    schedule = ExperimentPlan.balanced_rotations(emitters, configuration)

    result = run_end_to_end(
        splits,
        configuration,
        plans=(schedule[1],),
        fold_indices=(2,),
        modes=("baseline",),
        dataset=_SYNTHETIC_E2E_DATASET,
        run_id="selected-fold-two",
    )

    assert result.fold_indices == (2,)
    assert result.fold_results[0]["fold_index"] == 2
    assert result.to_dict()["role_schedule"][0]["fold_index"] == 2


@pytest.mark.parametrize("fold_index", (True, 1.5, []))
def test_paired_evaluation_rejects_non_integer_fold_indices_before_checkpointing(
    tmp_path: Path,
    fold_index: object,
) -> None:
    splits = _synthetic_splits(
        tmp_path,
        emitters=("radio-a", "radio-b", "radio-c", "radio-d", "radio-e"),
    )
    configuration = ExperimentConfig(
        seed=29,
        base_emitter_count=3,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        epochs=1,
        batch_size=18,
    )
    plan = ExperimentPlan(
        seed=29,
        base_emitters=("radio-a", "radio-b", "radio-c"),
        incremental_emitters=("radio-d",),
        unknown_emitters=("radio-e",),
    )
    resume_path = tmp_path / "invalid-fold.checkpoint.json"

    with pytest.raises(ExperimentError, match="positive non-boolean integers"):
        run_end_to_end(
            splits,
            configuration,
            plans=(plan,),
            fold_indices=(fold_index,),  # type: ignore[arg-type]
            modes=("baseline",),
            dataset=_SYNTHETIC_E2E_DATASET,
            run_id="invalid-fold-index",
            resume_path=resume_path,
        )

    assert not resume_path.exists()


def test_paired_evaluation_rejects_an_explicitly_empty_modes_iterable(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(
        tmp_path,
        emitters=("radio-a", "radio-b", "radio-c", "radio-d", "radio-e"),
    )
    configuration = ExperimentConfig(
        seed=97,
        base_emitter_count=3,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        epochs=1,
        batch_size=18,
    )

    with pytest.raises(ExperimentError, match="modes must be non-empty"):
        run_end_to_end(
            splits,
            configuration,
            plans=(
                ExperimentPlan(
                    seed=97,
                    base_emitters=("radio-a", "radio-b", "radio-c"),
                    incremental_emitters=("radio-d",),
                    unknown_emitters=("radio-e",),
                ),
            ),
            modes=(),
            dataset=_SYNTHETIC_E2E_DATASET,
            run_id="empty-modes",
        )


def test_baseline_only_paired_evaluation_supports_two_base_emitters(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    configuration = _synthetic_e2e_configuration()
    plan = _synthetic_e2e_plan()

    result = run_end_to_end(
        splits,
        configuration,
        plans=(plan,),
        modes=("baseline",),
        dataset=_SYNTHETIC_E2E_DATASET,
        run_id="two-base-baseline",
    )

    assert result.status == "PASS"
    assert tuple(record["mode"] for record in result.fold_results) == ("baseline",)


def test_paired_meta_mode_clearly_rejects_two_base_emitters(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    configuration = _synthetic_e2e_configuration()
    plan = _synthetic_e2e_plan()

    with pytest.raises(
        ExperimentError,
        match="ofscil_complete_meta.*requires at least three base emitters",
    ):
        run_end_to_end(
            splits,
            configuration,
            plans=(plan,),
            modes=("ofscil_complete_meta",),
            dataset=_SYNTHETIC_E2E_DATASET,
            run_id="two-base-meta",
        )


def test_paired_resume_keeps_the_same_baseline_representative_when_mode_order_changes(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(
        tmp_path,
        emitters=("radio-a", "radio-b", "radio-c", "radio-d", "radio-e"),
    )
    configuration = ExperimentConfig(
        seed=29,
        base_emitter_count=3,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        epochs=1,
        batch_size=18,
    )
    plan = ExperimentPlan(
        seed=29,
        base_emitters=("radio-a", "radio-b", "radio-c"),
        incremental_emitters=("radio-d",),
        unknown_emitters=("radio-e",),
    )
    resume_path = tmp_path / "representative.checkpoint.json"
    options = {
        "plans": (plan,),
        "modes": ("ofscil_complete", "baseline"),
        "dataset": _SYNTHETIC_E2E_DATASET,
        "run_id": "stable-representative",
        "resume_path": resume_path,
    }

    fresh = run_end_to_end(splits, configuration, **options)
    resumed = run_end_to_end(splits, configuration, **options)

    expected = ablation_presets(configuration)["baseline"]
    assert fresh.experiment.configuration == expected
    assert resumed.experiment.configuration == expected
    assert fresh.experiment.plan == resumed.experiment.plan == plan


def test_paired_evaluation_accepts_a_maximum_length_public_run_id(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(
        tmp_path,
        emitters=("radio-a", "radio-b", "radio-c", "radio-d", "radio-e"),
    )
    configuration = ExperimentConfig(
        seed=29,
        base_emitter_count=3,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        epochs=1,
        batch_size=18,
    )
    plan = ExperimentPlan(
        seed=29,
        base_emitters=("radio-a", "radio-b", "radio-c"),
        incremental_emitters=("radio-d",),
        unknown_emitters=("radio-e",),
    )
    run_id = "r" * 96

    result = run_end_to_end(
        splits,
        configuration,
        plans=(plan,),
        modes=("baseline",),
        dataset=_SYNTHETIC_E2E_DATASET,
        run_id=run_id,
    )

    assert result.status == "PASS"
    assert result.run_id == run_id


def test_paired_cells_serialize_each_modes_configuration_and_feature_reports(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(
        tmp_path,
        emitters=("radio-a", "radio-b", "radio-c", "radio-d", "radio-e"),
    )
    configuration = ExperimentConfig(
        seed=97,
        base_emitter_count=3,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        epochs=1,
        batch_size=18,
        threshold_scale=1e-6,
    )

    result = run_end_to_end(
        splits,
        configuration,
        plans=(
            ExperimentPlan(
                seed=97,
                base_emitters=("radio-a", "radio-b", "radio-c"),
                incremental_emitters=("radio-d",),
                unknown_emitters=("radio-e",),
            ),
        ),
        modes=("baseline", "full_current_phase"),
        dataset=_SYNTHETIC_E2E_DATASET,
        run_id="auditable-paired-cells",
    )

    document = result.to_dict()
    json.dumps(document, allow_nan=False)
    cells = {cell["mode"]: cell for cell in document["fold_results"]}
    baseline = cells["baseline"]
    full = cells["full_current_phase"]
    assert baseline["effective_configuration"]["augmentation_mode"] == (
        "noise_consistency"
    )
    assert full["effective_configuration"]["augmentation_mode"] == (
        "ofscil_class"
    )
    assert baseline["effective_configuration"]["signal_preparation"] == {}
    assert full["effective_configuration"]["signal_preparation"] == {}
    assert baseline["model_configuration"]["augmentation_mode"] == (
        "noise_consistency"
    )
    assert full["model_configuration"]["augmentation_mode"] == "ofscil_class"
    assert baseline["feature_reports"]["meta_training"] is None
    assert full["feature_reports"]["meta_training"]["episodes_run"] == 8
    assert not baseline["feature_reports"]["meta_calibrator_trained"]
    assert full["feature_reports"]["meta_calibrator_trained"]
    assert baseline["feature_reports"]["unknown_clustering"] is None
    clustering = full["feature_reports"]["unknown_clustering"]
    assert clustering["unknown_cluster_count"] >= 1
    assert len(clustering["centers"]) > clustering["unknown_cluster_count"]


def test_paired_runtime_totals_cover_the_same_completed_grid_cells(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(
        tmp_path,
        emitters=("radio-a", "radio-b", "radio-c", "radio-d", "radio-e"),
    )
    configuration = ExperimentConfig(
        seed=97,
        base_emitter_count=3,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        epochs=1,
        batch_size=18,
    )
    result = run_end_to_end(
        splits,
        configuration,
        plans=(
            ExperimentPlan(
                seed=97,
                base_emitters=("radio-a", "radio-b", "radio-c"),
                incremental_emitters=("radio-d",),
                unknown_emitters=("radio-e",),
            ),
        ),
        modes=("baseline", "ofscil_complete"),
        dataset=_SYNTHETIC_E2E_DATASET,
        run_id="paired-runtime-scope",
    )

    document = result.to_dict()
    cell_runtimes = [cell["runtime"] for cell in document["fold_results"]]
    runtime = document["runtime"]
    assert runtime["scope"] == "all_completed_grid_cells"
    assert runtime["seconds"] == pytest.approx(
        round(sum(cell["total_seconds"] for cell in cell_runtimes), 6),
        abs=1e-6,
    )
    assert runtime["training_seconds"] == pytest.approx(
        round(sum(cell["training_seconds"] for cell in cell_runtimes), 6),
        abs=1e-6,
    )
    assert runtime["inference_seconds"] == pytest.approx(
        round(sum(cell["inference_seconds"] for cell in cell_runtimes), 6),
        abs=1e-6,
    )


def test_synthetic_end_to_end_returns_a_structured_result_without_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _, result = _run_synthetic_e2e(tmp_path, run_id="synthetic-e2e")

    assert isinstance(result, EndToEndResult)
    assert result.schema_version == 1
    assert result.run_id == "synthetic-e2e"
    assert result.status == "PASS"
    assert result.dataset == _SYNTHETIC_E2E_DATASET
    assert result.experiment.final_known_emitters == (
        "radio-a",
        "radio-b",
        "radio-c",
    )
    assert result.to_dict()["dataset_identity"]["name"] == (
        _SYNTHETIC_E2E_DATASET.name
    )
    assert not (tmp_path / "artifacts").exists()


def test_end_to_end_rejects_training_samples_that_overlap_calibration(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    unsafe_splits = SignalSplits(
        train=splits.train,
        validation=splits.train,
        test=splits.test,
    )
    with pytest.raises(ExperimentError, match=r"train.*validation"):
        run_end_to_end(
            unsafe_splits,
            _synthetic_e2e_configuration(),
            plan=_synthetic_e2e_plan(),
            dataset=DatasetIdentity(
                name="unsafe synthetic I/Q",
                version="1",
                loader="test fixture",
                source="temporary files",
            ),
            run_id="unsafe-e2e",
        )


def test_end_to_end_rejects_capture_groups_shared_across_partitions(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    train_capture = splits.train.captures[0]
    validation_capture = splits.validation.captures[0]
    contaminated_validation = WindowDataset(
        (
            replace(
                validation_capture,
                split_group_id=train_capture.split_group_id,
            ),
            *splits.validation.captures[1:],
        ),
        window_length=splits.validation.window_length,
        stride=splits.validation.stride,
        normalization=splits.validation.normalization,
    )
    unsafe_splits = SignalSplits(
        train=splits.train,
        validation=contaminated_validation,
        test=splits.test,
    )

    with pytest.raises(
        ExperimentError,
        match=r"train.*split group.*validation",
    ):
        run_end_to_end(
            unsafe_splits,
            _synthetic_e2e_configuration(),
            plan=_synthetic_e2e_plan(),
            dataset=_SYNTHETIC_E2E_DATASET,
            run_id="group-leakage-e2e",
        )


def test_end_to_end_rejects_base_training_that_overlaps_enrollment(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    base_capture = next(
        capture
        for capture in splits.train.captures
        if capture.emitter_id == "radio-a"
    )
    overlapping_incremental = replace(
        base_capture,
        capture_id="radio-c-overlapping-base",
        emitter_id="radio-c",
        split_group_id=("radio-c", "overlapping-base"),
    )
    contaminated_train = WindowDataset(
        tuple(
            capture
            for capture in splits.train.captures
            if capture.emitter_id != "radio-c"
        )
        + (overlapping_incremental,),
        window_length=splits.train.window_length,
        stride=splits.train.stride,
        normalization=splits.train.normalization,
    )
    unsafe_splits = SignalSplits(
        train=contaminated_train,
        validation=splits.validation,
        test=splits.test,
    )

    with pytest.raises(ExperimentError, match=r"base training.*enrollment"):
        run_end_to_end(
            unsafe_splits,
            _synthetic_e2e_configuration(),
            plan=_synthetic_e2e_plan(),
            dataset=_SYNTHETIC_E2E_DATASET,
            run_id="overlapping-enrollment-e2e",
        )


def test_end_to_end_reports_five_shot_and_isolation_checks(tmp_path: Path) -> None:
    _, result = _run_synthetic_e2e(tmp_path, run_id="checked-e2e")

    checks = {check.name: check for check in result.validation_checks}
    assert {
        "emitter_roles_disjoint",
        "sample_partitions_disjoint",
        "threshold_uses_no_test_data",
        "enrollment_uses_exactly_five_samples",
    } <= checks.keys()
    assert all(check.passed for check in checks.values())
    assert checks["enrollment_uses_exactly_five_samples"].evidence == (
        "session shot counts: 5"
    )
    assert all(
        len(evaluation.support_samples) == 5
        for evaluation in result.experiment.evaluations[1:]
    )
    assert all(
        sample[0] == "validation"
        for evaluation in result.experiment.evaluations
        for sample in evaluation.calibration_samples
    )
    assert result.to_dict()["validation_checks"][
        "enrollment_uses_exactly_five_samples"
    ]["status"] == "PASS"


def test_end_to_end_confirms_enrollment_does_not_change_encoder(
    tmp_path: Path,
) -> None:
    _, result = _run_synthetic_e2e(tmp_path, run_id="frozen-enrollment-e2e")

    checks = {check.name: check for check in result.validation_checks}
    assert checks["enrollment_preserves_encoder_parameters"].passed
    assert result.experiment.encoder_unchanged_after_enrollment


def test_end_to_end_uses_validation_for_early_stopping_without_test_data(
    tmp_path: Path,
) -> None:
    _, result = _run_synthetic_e2e(tmp_path, run_id="isolated-calibration-e2e")

    training = result.experiment.training_report
    assert len(training.validation_losses) == training.epochs_run
    assert all(
        sample[0] == "validation"
        for evaluation in result.experiment.evaluations
        for sample in evaluation.calibration_samples
    )
    assert {
        check.name: check for check in result.validation_checks
    }["lifecycle_samples_disjoint"].passed


def test_end_to_end_requires_an_incremental_five_shot_session(tmp_path: Path) -> None:
    splits = _synthetic_splits(
        tmp_path,
        emitters=("radio-a", "radio-b", "radio-d"),
    )
    result = run_end_to_end(
        splits,
        ExperimentConfig(
            seed=29,
            base_emitter_count=2,
            incremental_emitter_count=0,
            unknown_emitter_count=1,
            device="cpu",
            epochs=1,
            batch_size=12,
        ),
        plan=ExperimentPlan(
            seed=29,
            base_emitters=("radio-a", "radio-b"),
            incremental_emitters=(),
            unknown_emitters=("radio-d",),
        ),
        dataset=_SYNTHETIC_E2E_DATASET,
        run_id="missing-enrollment-e2e",
    )

    checks = {check.name: check for check in result.validation_checks}
    assert result.status == "FAIL"
    assert not checks["enrollment_uses_exactly_five_samples"].passed
    assert checks["enrollment_uses_exactly_five_samples"].evidence == (
        "no incremental enrollment sessions"
    )


def test_end_to_end_restores_identical_predictions_after_store_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    splits, result = _run_synthetic_e2e(tmp_path, run_id="stored-e2e")

    checks = {check.name: check for check in result.validation_checks}
    assert result.predictions_before_restore == result.predictions_after_restore
    assert len(result.predictions_before_restore) == len(splits.test)
    assert checks["encoder_frozen_after_base"].passed
    assert checks["model_state_saved_through_store"].passed
    assert checks["store_close_reopen_restores_model"].passed
    assert checks["restored_predictions_identical"].passed
    assert checks["base_emitters_remain_available"].passed
    assert checks["unknown_signals_remain_rejectable"].passed
    assert checks["temporary_database_removed"].passed
    assert not tuple(tmp_path.rglob("*.sqlite3"))


def test_end_to_end_document_contains_finite_consistent_validation_evidence(
    tmp_path: Path,
) -> None:
    splits, result = _run_synthetic_e2e(
        tmp_path,
        run_id="evidence-e2e",
        limitations=("one training epoch; synthetic signals",),
    )

    document = result.to_dict()
    assert {
        "schema_version",
        "run_id",
        "status",
        "dataset_identity",
        "seed",
        "effective_configuration",
        "versions",
        "emitter_roles",
        "session_plan",
        "sample_counts",
        "validation_checks",
        "before_enrollment_metrics",
        "per_session_metrics",
        "final_metrics",
        "confusion_matrices",
        "runtime",
        "limitations",
        "lifecycle",
        "restoration",
    } <= document.keys()
    assert document["effective_configuration"]["epochs"] == 1
    assert document["versions"]["result_schema"] == 1
    assert document["versions"]["model_state_schema"] == 2
    assert document["versions"]["encoder"]
    assert document["emitter_roles"] == {
        "base": ["radio-a", "radio-b"],
        "incremental": ["radio-c"],
        "unknown": ["radio-d"],
    }
    assert document["session_plan"] == [
        {"session_index": 1, "emitter_id": "radio-c", "enrollment_shots": 5}
    ]
    assert document["sample_counts"] == {
        "train_partition": 24,
        "validation_partition": 24,
        "test_partition": 24,
        "base_training": 12,
        "threshold_calibration": [12, 18],
        "enrollment": [5],
        "test_evaluation": [24, 24],
    }
    assert document["limitations"] == ["one training epoch; synthetic signals"]
    assert document["runtime"]["seconds"] >= 0.0
    assert {
        "input",
        "base_training",
        "threshold_calibration",
        "identification",
        "enrollment",
        "persistence",
        "output",
    } == document["lifecycle"].keys()

    for stage in document["confusion_matrices"]:
        matrix = stage["values"]
        labels = stage["labels"]
        assert len(matrix) == len(labels)
        assert all(len(row) == len(labels) for row in matrix)
        assert sum(sum(row) for row in matrix) == len(splits.test)
    for metrics in (
        document["before_enrollment_metrics"],
        *(session["metrics"] for session in document["per_session_metrics"]),
        document["final_metrics"],
    ):
        assert all(
            value is None or not isinstance(value, float) or math.isfinite(value)
            for value in metrics.values()
        )
    assert document["validation_checks"][
        "metrics_and_confusion_matrices_consistent"
    ]["status"] == "PASS"


def test_explicit_end_to_end_report_writes_exactly_two_files(tmp_path: Path) -> None:
    _, result = _run_synthetic_e2e(
        tmp_path,
        run_id="report-e2e",
        limitations=("one training epoch; synthetic signals",),
    )
    artifact_root = tmp_path / "artifacts" / "e2e"

    run_directory = write_end_to_end_report(result, artifact_root)

    assert run_directory == artifact_root / "report-e2e"
    assert {path.name for path in run_directory.iterdir()} == {
        "result.json",
        "report.html",
    }
    assert json.loads(
        (run_directory / "result.json").read_text(encoding="utf-8")
    ) == result.to_dict()
    assert (run_directory / "report.html").read_text(
        encoding="utf-8"
    ).startswith("<!doctype html>")
    assert not tuple(run_directory.rglob("*.sqlite3"))


def test_html_deterministically_matches_json_status_metrics_and_lifecycle(
    tmp_path: Path,
) -> None:
    _, result = _run_synthetic_e2e(
        tmp_path,
        run_id="matching-e2e",
        limitations=("one training epoch; synthetic signals",),
    )
    run_directory = write_end_to_end_report(
        result,
        tmp_path / "artifacts" / "e2e",
    )

    result_bytes = (run_directory / "result.json").read_bytes()
    document = json.loads(result_bytes)
    report = (run_directory / "report.html").read_text(encoding="utf-8")
    digest = hashlib.sha256(result_bytes).hexdigest()

    assert f'name="sei-result-sha256" content="{digest}"' in report
    assert f'data-status="{document["status"]}"' in report
    for stage, metrics in (
        ("before", document["before_enrollment_metrics"]),
        ("final", document["final_metrics"]),
    ):
        for metric in (
            "overall_accuracy",
            "known_identification_accuracy",
            "unknown_detection_accuracy",
            "unknown_detection_f1",
            "old_emitter_accuracy",
            "new_emitter_accuracy",
            "harmonic_accuracy",
        ):
            assert (
                f'data-metric="{stage}.{metric}" '
                f'data-value="{metrics[metric]}"'
            ) in report
    for matrix in (
        document["confusion_matrices"][0],
        document["confusion_matrices"][-1],
    ):
        for actual, row in zip(matrix["labels"], matrix["values"], strict=True):
            for predicted, value in zip(matrix["labels"], row, strict=True):
                assert (
                    f'data-matrix-cell="{matrix["stage"]}:{actual}:{predicted}" '
                    f'data-value="{value}"'
                ) in report
    for section in (
        "pipeline",
        "dataset-roles",
        "lifecycle",
        "metric-comparison",
        "confusion-matrices",
        "runtime-limitations",
    ):
        assert f'id="{section}"' in report
    for description in document["lifecycle"].values():
        assert description in report
    lifecycle_order = (
        "input",
        "base_training",
        "threshold_calibration",
        "identification",
        "enrollment",
        "persistence",
        "output",
    )
    lifecycle_positions = [
        report.index(document["lifecycle"][stage]) for stage in lifecycle_order
    ]
    assert lifecycle_positions == sorted(lifecycle_positions)
    assert "<svg" in report
    assert "<style>" in report
    assert "<script" not in report
    assert "http://" not in report
    assert "https://" not in report


def test_same_seed_reproduces_a_generated_plan_and_complete_run(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(tmp_path)
    configuration = ExperimentConfig(
        seed=32,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )

    first = run_experiment(splits, configuration)
    second = run_experiment(splits, configuration)

    assert first.plan == second.plan
    assert first.evaluations[-1].support_samples == (
        second.evaluations[-1].support_samples
    )
    assert first.to_dict() == second.to_dict()


def test_sequential_sessions_preserve_previously_enrolled_emitters(
    tmp_path: Path,
) -> None:
    splits = _synthetic_splits(
        tmp_path,
        emitters=("radio-a", "radio-b", "radio-c", "radio-d", "radio-e"),
    )
    configuration = ExperimentConfig(
        seed=30,
        base_emitter_count=2,
        incremental_emitter_count=2,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )
    plan = ExperimentPlan(
        seed=30,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c", "radio-d"),
        unknown_emitters=("radio-e",),
    )

    result = run_experiment(splits, configuration, plan=plan)

    first_session, second_session = result.evaluations[1:]
    assert first_session.known_emitters == ("radio-a", "radio-b", "radio-c")
    assert second_session.old_emitters == ("radio-a", "radio-b", "radio-c")
    assert second_session.new_emitters == ("radio-d",)
    assert second_session.known_emitters == (
        "radio-a",
        "radio-b",
        "radio-c",
        "radio-d",
    )
    assert set(second_session.threshold_statistics.calibrated_emitters) == set(
        second_session.known_emitters
    )


def test_artifacts_reproduce_the_in_memory_result(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    artifact_directory = tmp_path / "artifacts"
    configuration = ExperimentConfig(
        seed=31,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
        learning_rate=2e-3,
        weight_decay=2e-4,
        patience=3,
        min_delta=2e-4,
        max_gradient_norm=4.0,
    )
    plan = ExperimentPlan(
        seed=31,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    result = run_experiment(
        splits,
        configuration,
        plan=plan,
        artifact_dir=artifact_directory,
    )

    assert {path.name for path in artifact_directory.iterdir()} == {
        "result.json",
        "summary.json",
    }
    artifact = json.loads(
        (artifact_directory / "result.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (artifact_directory / "summary.json").read_text(encoding="utf-8")
    )
    assert artifact == result.to_dict()
    assert summary == result.summary
    assert artifact["configuration"]["seed"] == 31
    assert artifact["configuration"]["learning_rate"] == pytest.approx(2e-3)
    assert artifact["configuration"]["weight_decay"] == pytest.approx(2e-4)
    assert artifact["configuration"]["patience"] == 3
    assert artifact["configuration"]["min_delta"] == pytest.approx(2e-4)
    assert artifact["configuration"]["max_gradient_norm"] == pytest.approx(4.0)
    assert artifact["model_configuration"]["representative_shots"] == 5
    assert artifact["model_reproducibility"]["seed"] == 31
    assert artifact["model_reproducibility"]["resolved_device"] == "cpu"
    assert artifact["encoder_version"]
    assert {
        "base_emitter_count",
        "incremental_emitter_count",
        "unknown_emitter_count",
        "seed",
        "device",
        "deterministic",
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "patience",
        "min_delta",
        "max_gradient_norm",
        "threshold_confidence",
        "threshold_scale",
        "calibrate_enrollment",
    } <= artifact["configuration"].keys()
    assert artifact["plan"]["base_emitters"] == ["radio-a", "radio-b"]
    assert artifact["plan"]["incremental_emitters"] == ["radio-c"]
    assert artifact["plan"]["unknown_emitters"] == ["radio-d"]
    assert artifact["plan"]["sessions"] == [
        {"emitter_id": "radio-c", "session_index": 1}
    ]
    assert len(artifact["evaluations"]) == 2
    metric_keys = {
        "sample_count",
        "known_identification_accuracy",
        "unknown_detection_accuracy",
        "unknown_detection_precision",
        "unknown_detection_recall",
        "unknown_detection_f1",
        "overall_accuracy",
        "old_emitter_accuracy",
        "new_emitter_accuracy",
        "harmonic_accuracy",
        "confusion_labels",
        "confusion_matrix",
    }
    for evaluation in artifact["evaluations"]:
        metrics = evaluation["metrics"]
        assert metric_keys <= metrics.keys()
        assert metrics["confusion_labels"][-1] == "UNKNOWN"
        assert len(metrics["confusion_matrix"]) == len(metrics["confusion_labels"])
        assert all(
            len(row) == len(metrics["confusion_labels"])
            for row in metrics["confusion_matrix"]
        )
    assert summary["seed"] == 31
    assert summary["sessions_completed"] == 1
    assert summary["final_known_emitters"] == ["radio-a", "radio-b", "radio-c"]
    assert {
        "known_identification_accuracy",
        "unknown_detection_accuracy",
        "unknown_detection_precision",
        "unknown_detection_recall",
        "unknown_detection_f1",
        "overall_accuracy",
        "old_emitter_accuracy",
        "new_emitter_accuracy",
        "harmonic_accuracy",
    } == summary["final_metrics"].keys()


def test_artifacts_never_overwrite_an_existing_research_run(tmp_path: Path) -> None:
    splits = _synthetic_splits(tmp_path)
    artifact_directory = tmp_path / "artifacts"
    artifact_directory.mkdir()
    existing_result = artifact_directory / "result.json"
    existing_result.write_text("keep this run\n", encoding="utf-8")
    configuration = ExperimentConfig(
        seed=33,
        base_emitter_count=2,
        incremental_emitter_count=1,
        unknown_emitter_count=1,
        device="cpu",
        epochs=1,
        batch_size=12,
    )
    plan = ExperimentPlan(
        seed=33,
        base_emitters=("radio-a", "radio-b"),
        incremental_emitters=("radio-c",),
        unknown_emitters=("radio-d",),
    )

    with pytest.raises(ExperimentError, match=r"artifact.*result\.json.*exists"):
        run_experiment(
            splits,
            configuration,
            plan=plan,
            artifact_dir=artifact_directory,
        )

    assert existing_result.read_text(encoding="utf-8") == "keep this run\n"
    assert {path.name for path in artifact_directory.iterdir()} == {"result.json"}


@pytest.mark.skipif(
    not _UAV_SMOKE_ROOT,
    reason="set SEI_UAV_SMOKE_ROOT to opt into the capped real-UAV smoke test",
)
def test_capped_real_uav_experiment_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from sei.experiments.__main__ import main as run_e2e_command

    repository_root = Path(__file__).resolve().parents[1]
    source_config = repository_root / "configs/e2e/hovering-smoke.toml"
    test_config = tmp_path / "hovering-smoke.toml"
    test_config.write_text(
        source_config.read_text(encoding="utf-8").replace(
            "stride = 2048",
            "stride = 1024",
        ),
        encoding="utf-8",
    )
    artifact_root = tmp_path / "artifacts" / "e2e"
    exit_code = run_e2e_command(
        [
            "--config",
            str(test_config),
            "--dataset-root",
            str(Path(_UAV_SMOKE_ROOT or "")),
            "--artifact-root",
            str(artifact_root),
            "--run-id",
            "real-uav-test",
        ]
    )

    run_directory = artifact_root / "real-uav-test"
    document = json.loads(
        (run_directory / "result.json").read_text(encoding="utf-8")
    )
    assert exit_code == 0
    assert str(run_directory) in capsys.readouterr().out
    assert {path.name for path in run_directory.iterdir()} == {
        "result.json",
        "report.html",
    }
    assert document["status"] == "PASS"
    assert document["emitter_roles"] == {
        "base": ["m1001", "m1005"],
        "incremental": ["m1007"],
        "unknown": ["m1009"],
    }
    assert document["session_plan"][0]["enrollment_shots"] == 5
    assert document["sample_counts"]["test_partition"] == 24
    assert document["effective_configuration"]["signal_preparation"] == {
        "captures_per_group": 1,
        "groups_per_emitter": 3,
        "normalization": "unit_power",
        "ratios": [1 / 3, 1 / 3, 1 / 3],
        "stride": 1024,
        "window_length": 2048,
        "windows_per_capture": 6,
    }
    assert not tuple(run_directory.rglob("*.sqlite3"))
