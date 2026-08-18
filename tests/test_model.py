from __future__ import annotations

import math
import struct
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from sei.model import EmitterModel
from sei.model._emitter import _angular_target_cosine
from sei.signals import CaptureRecord, IQEncoding, SignalCorpus


def test_encoder_produces_normalized_embeddings_for_single_signals_and_batches() -> (
    None
):
    model = EmitterModel(device="cpu", seed=17)
    signals = torch.randn(4, 2, 128, dtype=torch.float32)

    single_embedding = model.embed(signals[0])
    batch_embeddings = model.embed(signals)

    assert single_embedding.shape == (38,)
    assert batch_embeddings.shape == (4, 38)
    assert single_embedding.dtype is torch.float32
    torch.testing.assert_close(single_embedding, batch_embeddings[0])
    torch.testing.assert_close(
        torch.linalg.vector_norm(batch_embeddings, dim=1),
        torch.ones(4),
    )


def test_silent_signal_still_has_a_finite_unit_embedding() -> None:
    model = EmitterModel(device="cpu", seed=19)

    embedding = model.embed(torch.zeros(2, 64, dtype=torch.float32))

    assert torch.isfinite(embedding).all()
    torch.testing.assert_close(torch.linalg.vector_norm(embedding), torch.tensor(1.0))


def test_encoder_accepts_the_shortest_nonempty_signal_contract() -> None:
    model = EmitterModel(device="cpu", seed=21)

    embedding = model.embed(torch.ones(2, 1, dtype=torch.float32))

    assert embedding.shape == (38,)
    torch.testing.assert_close(torch.linalg.vector_norm(embedding), torch.tensor(1.0))


def test_large_finite_signal_still_has_a_finite_unit_embedding() -> None:
    model = EmitterModel(device="cpu", seed=22)

    embedding = model.embed(torch.full((2, 64), 1e30, dtype=torch.float32))

    assert torch.isfinite(embedding).all()
    torch.testing.assert_close(torch.linalg.vector_norm(embedding), torch.tensor(1.0))


def test_base_training_reports_finite_objectives_and_nonzero_gradients() -> None:
    generator = torch.Generator().manual_seed(23)
    signals = torch.randn(8, 2, 64, generator=generator, dtype=torch.float32)
    signals[4:, 0] += 1.5
    labels = ["radio-a"] * 4 + ["radio-b"] * 4
    model = EmitterModel(
        device="cpu",
        seed=23,
        angular_weight=1.0,
        prototype_weight=0.25,
        augmentation_weight=0.1,
    )
    before_training = model.state.encoder_parameters

    report = model.fit_base(
        signals,
        labels,
        epochs=2,
        batch_size=4,
        learning_rate=1e-3,
        patience=2,
    )

    assert 1 <= report.epochs_run <= 2
    for values in (
        report.losses,
        report.angular_losses,
        report.prototype_losses,
        report.augmentation_losses,
        report.gradient_norms,
    ):
        assert values
        assert torch.isfinite(torch.tensor(values)).all()
    assert any(norm > 0.0 for norm in report.gradient_norms)
    assert model.encoder_frozen
    learned_parameter_names = tuple(
        name
        for name in before_training
        if not name.endswith(("running_mean", "running_var", "num_batches_tracked"))
    )
    after_training = model.state.encoder_parameters
    assert any(
        not torch.equal(before_training[name], after_training[name])
        for name in learned_parameter_names
    )


def test_fit_base_bounds_every_internal_encoder_forward() -> None:
    generator = torch.Generator().manual_seed(25)
    signals = torch.randn(10, 2, 64, generator=generator, dtype=torch.float32)
    labels = ["radio-a"] * 5 + ["radio-b"] * 5
    validation = torch.randn(7, 2, 64, generator=generator, dtype=torch.float32)
    validation_labels = ["radio-a"] * 4 + ["radio-b"] * 3
    model = EmitterModel(
        device="cpu",
        seed=25,
        prototype_weight=0.0,
        augmentation_weight=0.0,
    )
    observed_forwards: list[tuple[bool, int]] = []
    hook = model._encoder.register_forward_pre_hook(
        lambda module, arguments: observed_forwards.append(
            (module.training, int(arguments[0].shape[0]))
        )
    )

    try:
        model.fit_base(
            signals,
            labels,
            validation_signals=validation,
            validation_labels=validation_labels,
            epochs=1,
            batch_size=3,
        )
    finally:
        hook.remove()

    assert any(training for training, _ in observed_forwards)
    assert any(not training for training, _ in observed_forwards)
    assert max(size for _, size in observed_forwards) <= 3


def test_odd_batch_size_two_uses_every_sample_once_and_remains_deterministic() -> None:
    signals = torch.arange(5 * 2 * 32, dtype=torch.float32).reshape(5, 2, 32) / 100.0
    labels = ["radio-a"] * 3 + ["radio-b"] * 2
    configuration = {
        "device": "cpu",
        "seed": 26,
        "prototype_weight": 0.0,
        "augmentation_weight": 0.0,
    }
    model = EmitterModel(**configuration)
    observed_forwards: list[tuple[bool, bool, torch.Tensor]] = []

    def record_forward(
        module: torch.nn.Module,
        arguments: tuple[torch.Tensor, ...],
    ) -> None:
        observed_forwards.append(
            (
                module.training,
                model.encoder_frozen,
                arguments[0].detach().cpu().clone(),
            )
        )

    hook = model._encoder.register_forward_pre_hook(record_forward)
    try:
        report = model.fit_base(signals, labels, epochs=1, batch_size=2)
    finally:
        hook.remove()

    training_inputs = torch.cat(
        [batch for _, frozen, batch in observed_forwards if not frozen],
        dim=0,
    )
    assert training_inputs.shape == signals.shape
    assert sorted(training_inputs[:, 0, 0].tolist()) == sorted(
        signals[:, 0, 0].tolist()
    )
    assert any(
        not training and not frozen and batch.shape[0] == 1
        for training, frozen, batch in observed_forwards
    )
    assert max(batch.shape[0] for _, _, batch in observed_forwards) <= 2

    repeated = EmitterModel(**configuration)
    repeated_report = repeated.fit_base(signals, labels, epochs=1, batch_size=2)
    assert repeated_report == report
    for name, tensor in model.state.encoder_parameters.items():
        assert torch.equal(tensor, repeated.state.encoder_parameters[name])


def test_epoch_losses_weight_uneven_batches_by_sample_count() -> None:
    seed = 10
    signals = torch.randn(
        7,
        2,
        32,
        generator=torch.Generator().manual_seed(999),
        dtype=torch.float32,
    )
    labels = ["radio-a"] * 4 + ["radio-b"] * 3
    model_configuration = {
        "device": "cpu",
        "seed": seed,
        "angular_weight": 1.0,
        "prototype_weight": 0.0,
        "augmentation_weight": 0.0,
    }
    fit_configuration = {
        "epochs": 1,
        "learning_rate": 1e-30,
        "weight_decay": 0.0,
        "patience": 1,
    }

    full_report = EmitterModel(**model_configuration).fit_base(
        signals,
        labels,
        batch_size=4,
        **fit_configuration,
    )
    permutation = torch.randperm(
        len(labels), generator=torch.Generator().manual_seed(seed)
    )
    chunk_indices = (permutation[:4].sort().values, permutation[4:].sort().values)
    chunk_reports = []
    for indices in chunk_indices:
        chunk_reports.append(
            EmitterModel(**model_configuration).fit_base(
                signals[indices],
                [labels[index] for index in indices],
                batch_size=len(indices),
                **fit_configuration,
            )
        )

    first_loss, second_loss = (report.losses[0] for report in chunk_reports)
    expected_loss = (4 * first_loss + 3 * second_loss) / 7
    expected_gradient_norm = sum(
        report.gradient_norms[0] for report in chunk_reports
    ) / len(chunk_reports)
    assert full_report.losses[0] == pytest.approx(expected_loss, abs=1e-6)
    assert full_report.gradient_norms[0] == pytest.approx(
        expected_gradient_norm,
        abs=1e-6,
    )


def test_augmentation_only_validation_has_a_meaningful_early_stopping_metric() -> None:
    generator = torch.Generator().manual_seed(27)
    signals = torch.randn(8, 2, 64, generator=generator, dtype=torch.float32)
    labels = ["radio-a"] * 4 + ["radio-b"] * 4
    model = EmitterModel(
        device="cpu",
        seed=27,
        angular_weight=0.0,
        prototype_weight=0.0,
        augmentation_weight=1.0,
    )
    repeated_model = EmitterModel(
        device="cpu",
        seed=27,
        angular_weight=0.0,
        prototype_weight=0.0,
        augmentation_weight=1.0,
    )

    report = model.fit_base(
        signals,
        labels,
        validation_signals=signals[:7],
        validation_labels=labels[:7],
        epochs=2,
        batch_size=3,
        patience=2,
    )
    repeated_report = repeated_model.fit_base(
        signals,
        labels,
        validation_signals=signals[:7],
        validation_labels=labels[:7],
        epochs=2,
        batch_size=3,
        patience=2,
    )

    assert len(report.validation_losses) == report.epochs_run
    assert all(loss > 0.0 for loss in report.validation_losses)
    assert torch.isfinite(torch.tensor(report.validation_losses)).all()
    assert report.validation_losses == repeated_report.validation_losses


def test_augmentation_only_training_requires_positive_noise() -> None:
    with pytest.raises(ValueError, match="augmentation_noise_std"):
        EmitterModel(
            device="cpu",
            angular_weight=0.0,
            prototype_weight=0.0,
            augmentation_weight=1.0,
            augmentation_noise_std=0.0,
        )


@pytest.mark.parametrize(
    ("configuration", "message"),
    (
        ({"angular_adaptivity": 1.01}, "angular_adaptivity"),
        ({"angular_margin": math.pi + 0.01}, "angular_margin"),
        (
            {"angular_margin": 2.0, "angular_adaptivity": 0.6},
            r"angular_margin \* angular_adaptivity",
        ),
    ),
)
def test_angular_configuration_rejects_unsafe_margins(
    configuration: dict[str, float],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        EmitterModel(device="cpu", **configuration)


def test_angular_only_boundary_margin_never_improves_the_target_logit() -> None:
    generator = torch.Generator().manual_seed(1_001)
    signals = torch.randn(8, 2, 64, generator=generator, dtype=torch.float32)
    labels = ["radio-a"] * 4 + ["radio-b"] * 4
    common = {
        "device": "cpu",
        "seed": 1,
        "angular_weight": 1.0,
        "prototype_weight": 0.0,
        "augmentation_weight": 0.0,
        "angular_adaptivity": 1.0,
    }
    baseline = EmitterModel(**common, angular_margin=0.0)
    boundary_margin = EmitterModel(**common, angular_margin=1.0)

    baseline_report = baseline.fit_base(signals, labels, epochs=1, batch_size=8)
    boundary_report = boundary_margin.fit_base(
        signals,
        labels,
        epochs=1,
        batch_size=8,
    )

    assert boundary_report.angular_losses[0] >= baseline_report.angular_losses[0]
    assert boundary_report.gradient_norms[0] > 0.0


def test_boundary_angular_transform_is_monotone_across_cosine_grid() -> None:
    target_cosines = torch.linspace(
        -1.0 + 1e-9,
        1.0 - 1e-9,
        steps=1_001,
        dtype=torch.float64,
    )

    transformed = _angular_target_cosine(
        target_cosines,
        margin=1.0,
        adaptivity=1.0,
    )

    assert torch.all(torch.diff(transformed) >= 0.0)
    assert torch.all(transformed <= target_cosines)


def test_prototype_objective_remains_active_with_small_training_batches() -> None:
    generator = torch.Generator().manual_seed(28)
    signals = torch.randn(8, 2, 64, generator=generator, dtype=torch.float32)
    labels = ["radio-a"] * 4 + ["radio-b"] * 4
    model = EmitterModel(
        device="cpu",
        seed=28,
        angular_weight=0.0,
        prototype_weight=1.0,
        augmentation_weight=0.0,
        prototype_margin=0.5,
    )

    report = model.fit_base(
        signals,
        labels,
        epochs=1,
        batch_size=2,
    )

    assert report.prototype_losses[0] > 0.0
    assert report.gradient_norms[0] > 0.0


def test_tensor_labels_are_canonicalized_to_physical_emitter_values() -> None:
    generator = torch.Generator().manual_seed(29)
    signals = torch.randn(4, 2, 64, generator=generator, dtype=torch.float32)
    model = EmitterModel(device="cpu", seed=29, augmentation_weight=0.0)

    model.fit_base(
        signals,
        torch.tensor([101, 101, 202, 202]),
        epochs=1,
        batch_size=4,
    )

    assert model.known_emitters == (101, 202)


def test_base_prototypes_use_the_same_representative_count_for_each_emitter() -> None:
    generator = torch.Generator().manual_seed(31)
    signals = torch.randn(12, 2, 64, generator=generator, dtype=torch.float32)
    signals[6:, 1] += 1.25
    labels = ["radio-a"] * 6 + ["radio-b"] * 6
    model = EmitterModel(
        device="cpu",
        seed=31,
        representative_shots=3,
        augmentation_weight=0.0,
    )

    model.fit_base(signals, labels, epochs=1, batch_size=6)

    assert model.known_emitters == ("radio-a", "radio-b")
    embeddings = model.embed(signals)
    for emitter_id, class_embeddings in (
        ("radio-a", embeddings[:6]),
        ("radio-b", embeddings[6:]),
    ):
        full_center = F.normalize(class_embeddings.mean(dim=0), dim=0)
        nearest = torch.topk(
            1.0 - class_embeddings @ full_center,
            k=3,
            largest=False,
        ).indices
        expected = F.normalize(class_embeddings[nearest].mean(dim=0), dim=0)
        torch.testing.assert_close(model.prototypes[emitter_id], expected)
        torch.testing.assert_close(
            torch.linalg.vector_norm(model.prototypes[emitter_id]),
            torch.tensor(1.0),
        )


def test_five_shot_and_one_shot_enrollment_leave_the_encoder_unchanged() -> None:
    generator = torch.Generator().manual_seed(47)
    base = torch.randn(8, 2, 64, generator=generator, dtype=torch.float32)
    base[4:, 0] += 1.0
    model = EmitterModel(device="cpu", seed=47, augmentation_weight=0.0)
    model.fit_base(
        base,
        ["radio-a"] * 4 + ["radio-b"] * 4,
        epochs=1,
        batch_size=4,
    )
    frozen_encoder = model.state.encoder_parameters
    probe = torch.randn(2, 64, generator=generator, dtype=torch.float32)
    before = model.embed(probe)
    five_shot = torch.randn(5, 2, 64, generator=generator, dtype=torch.float32)
    one_shot = torch.randn(2, 64, generator=generator, dtype=torch.float32)

    five_shot_prototype = model.enroll("radio-c", five_shot)
    one_shot_prototype = model.enroll("radio-d", one_shot)

    assert model.known_emitters == ("radio-a", "radio-b", "radio-c", "radio-d")
    torch.testing.assert_close(
        five_shot_prototype,
        F.normalize(model.embed(five_shot).mean(dim=0), dim=0),
    )
    torch.testing.assert_close(
        torch.linalg.vector_norm(one_shot_prototype), torch.tensor(1.0)
    )
    torch.testing.assert_close(one_shot_prototype, model.embed(one_shot))
    assert torch.equal(model.embed(probe), before)
    assert model.encoder_frozen
    after_enrollment = model.state.encoder_parameters
    for name, tensor in frozen_encoder.items():
        assert torch.equal(tensor, after_enrollment[name])


def test_enrollment_invalidates_a_threshold_fitted_to_the_old_prototype_set() -> None:
    generator = torch.Generator().manual_seed(53)
    base = torch.randn(4, 2, 64, generator=generator, dtype=torch.float32)
    labels = ["radio-a", "radio-a", "radio-b", "radio-b"]
    model = EmitterModel(device="cpu", seed=53, augmentation_weight=0.0)
    model.fit_base(base, labels, epochs=1, batch_size=4)
    model.fit_threshold(base, labels)

    model.enroll(
        "radio-c",
        torch.randn(1, 2, 64, generator=generator, dtype=torch.float32),
    )

    assert model.threshold_statistics is None
    with pytest.raises(RuntimeError, match="threshold"):
        model.identify(base[0])


def test_optional_enrollment_calibration_blends_with_similar_base_prototypes() -> None:
    generator = torch.Generator().manual_seed(59)
    base = torch.randn(10, 2, 64, generator=generator, dtype=torch.float32)
    base[5:, 1] += 1.2
    model = EmitterModel(
        device="cpu",
        seed=59,
        augmentation_weight=0.0,
        calibration_strength=0.2,
        calibration_temperature=8.0,
    )
    model.fit_base(
        base,
        ["radio-a"] * 5 + ["radio-b"] * 5,
        epochs=1,
        batch_size=5,
    )
    support = torch.randn(5, 2, 64, generator=generator, dtype=torch.float32)
    raw = F.normalize(model.embed(support).mean(dim=0), dim=0)
    base_prototypes = torch.stack(tuple(model.prototypes.values()))
    weights = torch.softmax(8.0 * (base_prototypes @ raw), dim=0)
    correction = (weights[:, None] * base_prototypes).sum(dim=0)
    expected = F.normalize(0.8 * raw + 0.2 * correction, dim=0)

    calibrated = model.enroll("radio-c", support, calibrate=True)

    torch.testing.assert_close(calibrated, expected)
    assert not torch.equal(calibrated, raw)
    torch.testing.assert_close(torch.linalg.vector_norm(calibrated), torch.tensor(1.0))


def test_rejection_threshold_is_fitted_only_from_labeled_known_emitters() -> None:
    generator = torch.Generator().manual_seed(67)
    signals = torch.randn(10, 2, 64, generator=generator, dtype=torch.float32)
    signals[5:, 0] += 1.1
    labels = ["radio-a"] * 5 + ["radio-b"] * 5
    model = EmitterModel(device="cpu", seed=67, augmentation_weight=0.0)
    model.fit_base(signals, labels, epochs=1, batch_size=5)

    with pytest.raises(ValueError, match="known emitters"):
        model.fit_threshold(signals[:2], ["radio-a", "intruder"])

    statistics = model.fit_threshold(
        signals,
        labels,
        confidence=0.95,
        scale=1.0,
    )

    assert statistics.sample_count == 10
    assert statistics.calibrated_emitters == ("radio-a", "radio-b")
    assert 0.0 <= statistics.mean <= 2.0
    assert statistics.std >= 0.0
    assert 0.0 <= statistics.threshold <= 2.0
    assert model.threshold_statistics == statistics


def test_identification_returns_known_and_unknown_cosine_distance_decisions() -> None:
    generator = torch.Generator().manual_seed(71)
    signals = torch.randn(12, 2, 64, generator=generator, dtype=torch.float32)
    signals[6:, 1] += 1.4
    labels = ["radio-a"] * 6 + ["radio-b"] * 6
    model = EmitterModel(device="cpu", seed=71, augmentation_weight=0.0)
    model.fit_base(signals, labels, epochs=1, batch_size=6)
    statistics = model.fit_threshold(signals, labels, confidence=0.5)
    prototype_matrix = torch.stack(tuple(model.prototypes.values()))

    calibration_embeddings = model.embed(signals)
    calibration_distances = (
        (1.0 - calibration_embeddings @ prototype_matrix.T).min(dim=1).values
    )
    known_index = calibration_distances.argmin()

    candidates = torch.randn(64, 2, 64, generator=generator, dtype=torch.float32)
    candidates[:, 0] *= 4.0
    candidate_embeddings = model.embed(candidates)
    candidate_distances = (
        (1.0 - candidate_embeddings @ prototype_matrix.T).min(dim=1).values
    )
    unknown_index = candidate_distances.argmax()
    assert candidate_distances[unknown_index] > statistics.threshold

    known, unknown = model.identify(
        torch.stack((signals[known_index], candidates[unknown_index]))
    )

    assert known.known
    assert known.predicted_emitter == known.nearest_emitter
    assert known.predicted_emitter == labels[int(known_index)]
    assert known.distance <= known.threshold == statistics.threshold
    assert not unknown.known
    assert unknown.predicted_emitter is None
    assert unknown.nearest_emitter in model.known_emitters
    assert unknown.distance > unknown.threshold == statistics.threshold


def test_complete_model_state_reconstructs_identical_portable_behavior() -> None:
    generator = torch.Generator().manual_seed(83)
    signals = torch.randn(10, 2, 64, generator=generator, dtype=torch.float32)
    signals[5:, 0] += 1.3
    labels = ["radio-a"] * 5 + ["radio-b"] * 5
    model = EmitterModel(device="cpu", seed=83, augmentation_weight=0.0)
    model.fit_base(signals, labels, epochs=1, batch_size=5)
    support = torch.randn(1, 2, 64, generator=generator, dtype=torch.float32)
    model.enroll("radio-c", support)
    model.fit_threshold(signals, labels, confidence=0.9)
    query = signals[0]

    mutable_snapshot = model.state
    parameter_name = next(iter(mutable_snapshot.encoder_parameters))
    original_parameter = mutable_snapshot.encoder_parameters[parameter_name].clone()
    mutable_snapshot.encoder_parameters[parameter_name].zero_()
    torch.testing.assert_close(
        model.state.encoder_parameters[parameter_name], original_parameter
    )

    state = model.state
    assert state.encoder_version == model.encoder_version
    assert state.encoder_frozen
    assert tuple(state.prototypes) == model.known_emitters
    assert state.threshold_statistics == model.threshold_statistics
    assert state.reproducibility["seed"] == 83
    assert state.reproducibility["deterministic"] is True
    assert all(
        tensor.device.type == "cpu" for tensor in state.encoder_parameters.values()
    )
    restored = EmitterModel.from_state(state, device="cpu")

    assert restored.known_emitters == model.known_emitters
    assert restored.threshold_statistics == model.threshold_statistics
    torch.testing.assert_close(restored.embed(query), model.embed(query))
    assert restored.identify(query) == model.identify(query)
    for emitter_id in model.known_emitters:
        torch.testing.assert_close(
            restored.prototypes[emitter_id], model.prototypes[emitter_id]
        )


def test_state_reconstruction_rejects_a_fitted_state_without_base_emitters() -> None:
    generator = torch.Generator().manual_seed(89)
    signals = torch.randn(4, 2, 64, generator=generator, dtype=torch.float32)
    model = EmitterModel(device="cpu", seed=89, augmentation_weight=0.0)
    model.fit_base(signals, ["a", "a", "b", "b"], epochs=1, batch_size=4)

    impossible_state = replace(model.state, base_emitters=())

    with pytest.raises(ValueError, match="base emitters"):
        EmitterModel.from_state(impossible_state, device="cpu")


def test_state_reconstruction_requires_the_exact_versioned_configuration() -> None:
    state = EmitterModel(device="cpu", seed=91).state
    incomplete_configuration = dict(state.configuration)
    incomplete_configuration.pop("calibration_strength")

    with pytest.raises(ValueError, match="configuration fields"):
        EmitterModel.from_state(
            replace(state, configuration=incomplete_configuration),
            device="cpu",
        )


def test_deterministic_configuration_requires_an_actual_boolean() -> None:
    with pytest.raises(TypeError, match="deterministic"):
        EmitterModel(device="cpu", deterministic="false")  # type: ignore[arg-type]


def test_model_lifecycle_does_not_reset_the_applications_global_torch_rng() -> None:
    generator = torch.Generator().manual_seed(95)
    signals = torch.randn(4, 2, 64, generator=generator, dtype=torch.float32)
    torch.manual_seed(1_234)
    expected_next_values = torch.rand(4)
    torch.manual_seed(1_234)

    model = EmitterModel(device="cpu", seed=95, augmentation_weight=0.1)
    model.fit_base(
        signals,
        ["a", "a", "b", "b"],
        epochs=1,
        batch_size=4,
    )
    actual_next_values = torch.rand(4)

    assert torch.equal(actual_next_values, expected_next_values)


def test_same_seed_reproduces_training_and_early_stopping() -> None:
    generator = torch.Generator().manual_seed(96)
    signals = torch.randn(8, 2, 64, generator=generator, dtype=torch.float32)
    labels = ["a"] * 4 + ["b"] * 4
    first = EmitterModel(device="cpu", seed=96)
    second = EmitterModel(device="cpu", seed=96)

    first_report = first.fit_base(
        signals,
        labels,
        epochs=5,
        batch_size=4,
        patience=1,
        min_delta=1e6,
    )
    second_report = second.fit_base(
        signals,
        labels,
        epochs=5,
        batch_size=4,
        patience=1,
        min_delta=1e6,
    )

    assert first_report == second_report
    assert first_report.stopped_early
    assert first_report.epochs_run == 2
    for name, parameter in first.state.encoder_parameters.items():
        assert torch.equal(parameter, second.state.encoder_parameters[name])


def test_failed_base_training_rolls_back_the_encoder_transactionally() -> None:
    generator = torch.Generator().manual_seed(98)
    signals = torch.randn(4, 2, 64, generator=generator, dtype=torch.float32)
    model = EmitterModel(
        device="cpu",
        seed=98,
        cosine_scale=1e308,
        augmentation_weight=0.0,
    )
    before = model.state

    with pytest.raises((RuntimeError, OverflowError)):
        model.fit_base(
            signals,
            ["a", "a", "b", "b"],
            epochs=1,
            batch_size=4,
        )

    after = model.state
    assert not model.encoder_frozen
    assert not model.known_emitters
    for name, parameter in before.encoder_parameters.items():
        assert torch.equal(parameter, after.encoder_parameters[name])


def test_state_reconstruction_rejects_mutable_threshold_emitter_ids() -> None:
    generator = torch.Generator().manual_seed(93)
    signals = torch.randn(4, 2, 64, generator=generator, dtype=torch.float32)
    labels = ["a", "a", "b", "b"]
    model = EmitterModel(device="cpu", seed=93, augmentation_weight=0.0)
    model.fit_base(signals, labels, epochs=1, batch_size=4)
    model.fit_threshold(signals, labels)
    state = model.state
    assert state.threshold_statistics is not None
    mutable_statistics = replace(
        state.threshold_statistics,
        calibrated_emitters=["a", "b"],  # type: ignore[arg-type]
    )

    with pytest.raises(TypeError, match="calibrated_emitters"):
        EmitterModel.from_state(
            replace(state, threshold_statistics=mutable_statistics),
            device="cpu",
        )


def test_model_trains_on_a_small_batch_from_the_signals_pipeline(
    tmp_path: Path,
) -> None:
    captures = []
    for capture_index, emitter_id in enumerate(
        ("physical-a", "physical-a", "physical-b", "physical-b")
    ):
        offset = 0.0 if emitter_id == "physical-a" else 1.5
        pairs = [
            (
                offset + sample / 64.0,
                (-1.0 if capture_index % 2 else 1.0) * sample / 64.0,
            )
            for sample in range(64)
        ]
        capture_path = tmp_path / f"capture-{capture_index}.bin"
        capture_path.write_bytes(
            struct.pack("<128f", *(value for pair in pairs for value in pair))
        )
        captures.append(
            CaptureRecord(
                capture_id=f"capture-{capture_index}",
                capture_path=capture_path,
                emitter_id=emitter_id,
                split_group_id=(emitter_id, str(capture_index)),
                sample_count=64,
                sample_rate=10_000_000,
                center_frequency=2_406_500_000,
                encoding=IQEncoding("<f4"),
            )
        )
    windows = (
        SignalCorpus(captures)
        .split(
            window_length=64,
            ratios=(1.0, 0.0, 0.0),
            normalization="unit_power",
        )
        .train
    )
    signals = torch.stack([windows[index].iq for index in range(len(windows))])
    labels = [windows[index].emitter_id for index in range(len(windows))]
    model = EmitterModel(device="cpu", seed=97, augmentation_weight=0.0)

    report = model.fit_base(signals, labels, epochs=1, batch_size=4)

    assert report.epochs_run == 1
    assert model.embed(signals).shape == (4, 38)
    assert model.known_emitters == ("physical-a", "physical-b")
    assert model.device.type == "cpu"
