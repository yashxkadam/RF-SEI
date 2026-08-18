"""Cohesive implementation behind :class:`sei.model.EmitterModel`.

The encoder follows the lightweight CNN in Zhang et al.'s OFSCIL paper: one
I/Q stem, four detail blocks, and a final 38-channel pooled embedding. The
cosine classifier is training-only; frozen embeddings and evolving prototypes
serve all later enrollment and identification.

Deliberate paper extensions and simplifications
------------------------------------------------
The paper is architectural guidance rather than an executable specification.
It omits padding and several numerical details, so convolutions use same-length
padding and pooling uses ceiling behavior to honor every nonempty ``[2, L]``
input. Embeddings, means, and calibrated prototypes are explicitly normalized,
with a deterministic unit fallback for zero or degenerate feature vectors.
Detached global class means are refreshed each epoch for the prototype objective,
resolving the paper's iteration-versus-epoch ambiguity and keeping tiny minibatches
useful.

The paper's auxiliary-class mixing labels are underspecified. Here the
configurable augmentation objective instead enforces embedding consistency
under power-scaled Gaussian I/Q noise. Optional enrollment calibration applies
the paper's first, base-to-new soft-weighted stage; its simultaneous new-to-new
second stage does not apply to this one-emitter-at-a-time interface. One-shot
uses the sole support embedding directly. Gaussian threshold fitting uses
population standard deviation, clips to cosine distance ``[0, 2]``, and is
invalidated whenever the prototype set changes. Unknown clustering is
intentionally absent from identification: callers may cluster rejected
embeddings independently without changing decisions or model state.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from numbers import Real
from statistics import NormalDist
from types import MappingProxyType
from typing import Final, TypeAlias

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

_ENCODER_VERSION: Final = "ofscil-lightweight-cnn-v1"
_STATE_SCHEMA_VERSION: Final = 1
_EMBEDDING_DIM: Final = 38
_MIN_SIGNAL_LENGTH: Final = 1
_MAX_TORCH_SEED: Final = 2**64 - 1
_EmitterLabels: TypeAlias = Iterable[Hashable] | Tensor
_CONFIGURATION_FIELDS: Final = frozenset(
    {
        "angular_weight",
        "prototype_weight",
        "augmentation_weight",
        "angular_margin",
        "angular_adaptivity",
        "cosine_scale",
        "prototype_margin",
        "augmentation_noise_std",
        "representative_shots",
        "calibration_strength",
        "calibration_temperature",
    }
)
_REPRODUCIBILITY_FIELDS: Final = frozenset(
    {"seed", "deterministic", "requested_device", "resolved_device"}
)


@dataclass(frozen=True, slots=True)
class TrainingReport:
    """Finite epoch diagnostics returned by :meth:`EmitterModel.fit_base`."""

    epochs_run: int
    best_epoch: int
    stopped_early: bool
    losses: tuple[float, ...]
    angular_losses: tuple[float, ...]
    prototype_losses: tuple[float, ...]
    augmentation_losses: tuple[float, ...]
    gradient_norms: tuple[float, ...]
    validation_losses: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ThresholdStatistics:
    """Known-data distribution used by the open-set decision boundary."""

    sample_count: int
    mean: float
    std: float
    confidence: float
    scale: float
    threshold: float
    calibrated_emitters: tuple[Hashable, ...]


@dataclass(frozen=True, slots=True)
class Identification:
    """One open-set decision with auditable nearest-prototype details."""

    known: bool
    predicted_emitter: Hashable | None
    nearest_emitter: Hashable
    distance: float
    threshold: float


@dataclass(frozen=True, slots=True)
class EmitterModelState:
    """Portable, complete in-memory state for reconstructing an emitter model.

    Encoder tensors include learned parameters and batch-normalization buffers.
    Every tensor returned by :attr:`EmitterModel.state` is a defensive CPU copy.
    """

    schema_version: int
    encoder_version: str
    encoder_frozen: bool
    encoder_parameters: Mapping[str, Tensor]
    base_emitters: tuple[Hashable, ...]
    prototypes: Mapping[Hashable, Tensor]
    threshold_statistics: ThresholdStatistics | None
    configuration: Mapping[str, int | float]
    reproducibility: Mapping[str, object]


class _FeatureEncoder(nn.Module):
    """Paper-guided 1-D CNN whose public output is a unit embedding."""

    def __init__(self) -> None:
        super().__init__()
        self.stem_conv = nn.Conv1d(2, _EMBEDDING_DIM, kernel_size=2, bias=False)
        self.stem_norm = nn.BatchNorm1d(_EMBEDDING_DIM)
        self.stem_pool = nn.MaxPool1d(2, 2, ceil_mode=True)
        self.detail_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        _EMBEDDING_DIM,
                        _EMBEDDING_DIM,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm1d(_EMBEDDING_DIM),
                    nn.ReLU(),
                    nn.MaxPool1d(2, 2, ceil_mode=True),
                )
                for _ in range(4)
            ]
        )
        self.tail = nn.Sequential(
            nn.Conv1d(
                _EMBEDDING_DIM,
                _EMBEDDING_DIM,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm1d(_EMBEDDING_DIM),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, signals: Tensor) -> Tensor:
        features = self.stem_pool(
            self.stem_norm(self.stem_conv(F.pad(signals, (0, 1))))
        )
        features = F.relu(features)
        for block in self.detail_blocks:
            features = block(features)
        features = self.tail(features).squeeze(-1)
        return _safe_normalize(features, dim=1)


class _CosineClassifier(nn.Module):
    """Bias-free normalized class weights used only during base training."""

    def __init__(self, class_count: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(class_count, _EMBEDDING_DIM))
        nn.init.xavier_uniform_(self.weight)

    def cosine_similarities(self, embeddings: Tensor) -> Tensor:
        weights = _safe_normalize(self.weight, dim=1)
        return embeddings @ weights.transpose(0, 1)


class EmitterModel:
    """Train and evolve an open-set RF-fingerprint model.

    Parameters are initialized deterministically from ``seed``. ``device`` may
    be ``"auto"``, ``"cpu"``, ``"cuda"``, ``"mps"``, or any valid concrete
    :class:`torch.device` string such as ``"cuda:1"``.

    Angular-margin, global-prototype, and Gaussian-consistency objectives are
    independently weighted; a zero weight disables that objective. Base
    training is deliberately one-shot and freezes the encoder on completion.
    ``representative_shots=5`` implements the paper's balanced five-shot base
    prototype protocol, while :meth:`enroll` accepts any positive support count.
    """

    def __init__(
        self,
        *,
        device: str | torch.device = "auto",
        seed: int = 0,
        deterministic: bool = True,
        angular_weight: float = 1.0,
        prototype_weight: float = 0.25,
        augmentation_weight: float = 0.1,
        angular_margin: float = 0.2,
        angular_adaptivity: float = 0.1,
        cosine_scale: float = 16.0,
        prototype_margin: float = 0.2,
        augmentation_noise_std: float = 0.02,
        representative_shots: int = 5,
        calibration_strength: float = 0.1,
        calibration_temperature: float = 16.0,
    ) -> None:
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
            or seed > _MAX_TORCH_SEED
        ):
            raise ValueError(f"seed must be an integer between 0 and {_MAX_TORCH_SEED}")
        self._seed = seed
        self._deterministic = _boolean(deterministic, "deterministic")
        self._angular_weight = _nonnegative_finite(angular_weight, "angular_weight")
        self._prototype_weight = _nonnegative_finite(
            prototype_weight, "prototype_weight"
        )
        self._augmentation_weight = _nonnegative_finite(
            augmentation_weight, "augmentation_weight"
        )
        if not any(
            weight > 0.0
            for weight in (
                self._angular_weight,
                self._prototype_weight,
                self._augmentation_weight,
            )
        ):
            raise ValueError("at least one training objective weight must be positive")
        self._angular_margin = _nonnegative_finite(angular_margin, "angular_margin")
        if self._angular_margin > math.pi:
            raise ValueError("angular_margin must be at most pi radians")
        self._angular_adaptivity = _unit_interval(
            angular_adaptivity, "angular_adaptivity"
        )
        if self._angular_margin * self._angular_adaptivity > 1.0:
            raise ValueError("angular_margin * angular_adaptivity must be at most 1")
        self._cosine_scale = _positive_finite(cosine_scale, "cosine_scale")
        self._prototype_margin = _nonnegative_finite(
            prototype_margin, "prototype_margin"
        )
        self._augmentation_noise_std = _nonnegative_finite(
            augmentation_noise_std, "augmentation_noise_std"
        )
        if (
            self._angular_weight == 0.0
            and self._prototype_weight == 0.0
            and self._augmentation_noise_std == 0.0
        ):
            raise ValueError(
                "augmentation_noise_std must be positive when augmentation is "
                "the only enabled objective"
            )
        self._representative_shots = _positive_integer(
            representative_shots, "representative_shots"
        )
        self._calibration_strength = _unit_interval(
            calibration_strength, "calibration_strength"
        )
        self._calibration_temperature = _positive_finite(
            calibration_temperature, "calibration_temperature"
        )
        self._requested_device = str(device)
        self._device = _resolve_device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            encoder = _FeatureEncoder()
        self._encoder = encoder.to(self._device)
        self._base_fitted = False
        self._base_emitter_ids: tuple[Hashable, ...] = ()
        self._prototypes: dict[Hashable, Tensor] = {}
        self._threshold_statistics: ThresholdStatistics | None = None

    def embed(self, signals: Tensor) -> Tensor:
        """Return unit-normalized embeddings, preserving single/batch rank."""

        batch, was_single = _validate_signals(signals)
        was_training = self._encoder.training
        self._encoder.eval()
        try:
            with torch.no_grad():
                embeddings = self._encoder(batch.to(self._device))
        finally:
            self._encoder.train(was_training)
        result = embeddings.detach()
        return result[0] if was_single else result

    @property
    def encoder_frozen(self) -> bool:
        """Whether base training has completed and encoder gradients are disabled."""

        return self._base_fitted and not any(
            parameter.requires_grad for parameter in self._encoder.parameters()
        )

    @property
    def encoder_version(self) -> str:
        """Stable identifier for the encoder architecture and tensor layout."""

        return _ENCODER_VERSION

    @property
    def device(self) -> torch.device:
        """Resolved PyTorch device used for encoder computation."""

        return self._device

    @property
    def encoder_parameter_count(self) -> int:
        """Number of learned scalar parameters in the feature encoder."""

        return sum(parameter.numel() for parameter in self._encoder.parameters())

    @property
    def known_emitters(self) -> tuple[Hashable, ...]:
        """Physical-emitter IDs in stable enrollment order."""

        return tuple(self._prototypes)

    @property
    def prototypes(self) -> Mapping[Hashable, Tensor]:
        """Defensive CPU copies of all unit-normalized emitter prototypes."""

        return MappingProxyType(
            {
                emitter_id: prototype.detach().cpu().clone()
                for emitter_id, prototype in self._prototypes.items()
            }
        )

    @property
    def threshold_statistics(self) -> ThresholdStatistics | None:
        """Current rejection-threshold fit, or ``None`` before calibration."""

        return self._threshold_statistics

    @property
    def state(self) -> EmitterModelState:
        """Return a complete, defensive, backend-portable model snapshot."""

        encoder_parameters = MappingProxyType(
            {
                name: tensor.detach().cpu().clone()
                for name, tensor in self._encoder.state_dict().items()
            }
        )
        prototypes = MappingProxyType(
            {
                emitter_id: prototype.detach().cpu().clone()
                for emitter_id, prototype in self._prototypes.items()
            }
        )
        configuration = MappingProxyType(
            {
                "angular_weight": self._angular_weight,
                "prototype_weight": self._prototype_weight,
                "augmentation_weight": self._augmentation_weight,
                "angular_margin": self._angular_margin,
                "angular_adaptivity": self._angular_adaptivity,
                "cosine_scale": self._cosine_scale,
                "prototype_margin": self._prototype_margin,
                "augmentation_noise_std": self._augmentation_noise_std,
                "representative_shots": self._representative_shots,
                "calibration_strength": self._calibration_strength,
                "calibration_temperature": self._calibration_temperature,
            }
        )
        reproducibility = MappingProxyType(
            {
                "seed": self._seed,
                "deterministic": self._deterministic,
                "requested_device": self._requested_device,
                "resolved_device": str(self._device),
            }
        )
        return EmitterModelState(
            schema_version=_STATE_SCHEMA_VERSION,
            encoder_version=_ENCODER_VERSION,
            encoder_frozen=self.encoder_frozen,
            encoder_parameters=encoder_parameters,
            base_emitters=self._base_emitter_ids,
            prototypes=prototypes,
            threshold_statistics=self._threshold_statistics,
            configuration=configuration,
            reproducibility=reproducibility,
        )

    @classmethod
    def from_state(
        cls,
        state: EmitterModelState,
        *,
        device: str | torch.device = "auto",
    ) -> EmitterModel:
        """Reconstruct a model on CPU, CUDA, or MPS from :attr:`state`."""

        if not isinstance(state, EmitterModelState):
            raise TypeError("state must be an EmitterModelState")
        if (
            type(state.schema_version) is not int
            or state.schema_version != _STATE_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported model-state schema {state.schema_version!r}")
        if state.encoder_version != _ENCODER_VERSION:
            raise ValueError(f"unsupported encoder version {state.encoder_version!r}")
        reproducibility = dict(state.reproducibility)
        if reproducibility.keys() != _REPRODUCIBILITY_FIELDS:
            raise ValueError("state reproducibility fields do not match schema")
        if not isinstance(reproducibility["requested_device"], str) or not isinstance(
            reproducibility["resolved_device"], str
        ):
            raise TypeError("state device metadata must be strings")
        configuration = dict(state.configuration)
        if configuration.keys() != _CONFIGURATION_FIELDS:
            missing = sorted(_CONFIGURATION_FIELDS - configuration.keys())
            extra = sorted(configuration.keys() - _CONFIGURATION_FIELDS)
            raise ValueError(
                "state configuration fields do not match schema; "
                f"missing={missing!r}, extra={extra!r}"
            )
        try:
            model = cls(
                device=device,
                seed=reproducibility["seed"],
                deterministic=reproducibility["deterministic"],
                **configuration,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"invalid model configuration in state: {error}"
            ) from error

        expected = model._encoder.state_dict()
        supplied = dict(state.encoder_parameters)
        if supplied.keys() != expected.keys():
            raise ValueError("encoder state has unexpected or missing tensor names")
        copied_encoder: dict[str, Tensor] = {}
        for name, expected_tensor in expected.items():
            tensor = supplied[name]
            if not isinstance(tensor, Tensor):
                raise TypeError(f"encoder state {name!r} must be a tensor")
            if (
                tensor.shape != expected_tensor.shape
                or tensor.dtype != expected_tensor.dtype
            ):
                raise ValueError(
                    f"encoder state {name!r} has incompatible shape or dtype"
                )
            if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
                raise ValueError(f"encoder state {name!r} contains non-finite values")
            copied_encoder[name] = tensor.detach().cpu().clone()
        model._encoder.load_state_dict(copied_encoder, strict=True)

        prototypes: dict[Hashable, Tensor] = {}
        for emitter_id, prototype in state.prototypes.items():
            emitter_id = _canonical_emitter_id(emitter_id)
            if emitter_id in prototypes:
                raise ValueError("state contains duplicate physical-emitter IDs")
            if not isinstance(prototype, Tensor):
                raise TypeError("prototype values must be tensors")
            if (
                prototype.shape != (_EMBEDDING_DIM,)
                or prototype.dtype is not torch.float32
            ):
                raise ValueError(
                    f"prototype for {emitter_id!r} must be float32 [{_EMBEDDING_DIM}]"
                )
            if not torch.isfinite(prototype).all().item():
                raise ValueError(f"prototype for {emitter_id!r} is not finite")
            norm = float(torch.linalg.vector_norm(prototype.detach().cpu()))
            if abs(norm - 1.0) > 1e-4:
                raise ValueError(f"prototype for {emitter_id!r} is not normalized")
            prototypes[emitter_id] = prototype.detach().cpu().clone()
        base_emitters = tuple(
            _canonical_emitter_id(emitter_id) for emitter_id in state.base_emitters
        )
        if not isinstance(state.encoder_frozen, bool):
            raise TypeError("encoder_frozen state must be boolean")
        if state.encoder_frozen:
            if len(base_emitters) < 2 or len(set(base_emitters)) != len(base_emitters):
                raise ValueError(
                    "a fitted state requires at least two unique base emitters"
                )
            if tuple(prototypes)[: len(base_emitters)] != base_emitters:
                raise ValueError(
                    "state base emitters must be the ordered prefix of prototypes"
                )
        elif prototypes or base_emitters or state.threshold_statistics is not None:
            raise ValueError(
                "an unfitted encoder cannot have prototypes, base emitters, or a threshold"
            )
        threshold_statistics = _validated_threshold_state(
            state.threshold_statistics, prototypes
        )

        model._base_fitted = state.encoder_frozen
        model._base_emitter_ids = base_emitters
        model._prototypes = prototypes
        model._threshold_statistics = threshold_statistics
        model._encoder.requires_grad_(not state.encoder_frozen)
        model._encoder.eval() if state.encoder_frozen else model._encoder.train()
        return model

    def fit_base(
        self,
        signals: Tensor,
        labels: _EmitterLabels,
        *,
        validation_signals: Tensor | None = None,
        validation_labels: _EmitterLabels | None = None,
        epochs: int = 50,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 8,
        min_delta: float = 1e-4,
        max_gradient_norm: float = 5.0,
    ) -> TrainingReport:
        """Train base emitters once, restore the best checkpoint, and freeze.

        When validation data is supplied it drives early stopping; otherwise
        training loss is monitored. Failed training is transactional: encoder
        tensors, mode, gradient flags, prototypes, and threshold state are
        restored before the exception is re-raised.
        """

        if self._base_fitted:
            raise RuntimeError("base training has already completed")
        encoder_state = {
            name: tensor.detach().clone()
            for name, tensor in self._encoder.state_dict().items()
        }
        encoder_training = self._encoder.training
        gradient_flags = tuple(
            parameter.requires_grad for parameter in self._encoder.parameters()
        )
        base_fitted = self._base_fitted
        base_emitter_ids = self._base_emitter_ids
        prototypes = {
            emitter_id: prototype.clone()
            for emitter_id, prototype in self._prototypes.items()
        }
        threshold_statistics = self._threshold_statistics

        def run() -> TrainingReport:
            return self._fit_base(
                signals,
                labels,
                validation_signals=validation_signals,
                validation_labels=validation_labels,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                patience=patience,
                min_delta=min_delta,
                max_gradient_norm=max_gradient_norm,
            )

        try:
            if self._device.type == "cuda":
                with torch.backends.cudnn.flags(
                    enabled=torch.backends.cudnn.enabled,
                    benchmark=False
                    if self._deterministic
                    else torch.backends.cudnn.benchmark,
                    deterministic=True
                    if self._deterministic
                    else torch.backends.cudnn.deterministic,
                    allow_tf32=torch.backends.cudnn.allow_tf32,
                ):
                    return run()
            return run()
        except BaseException:
            self._encoder.load_state_dict(encoder_state, strict=True)
            self._encoder.train(encoder_training)
            for parameter, requires_grad in zip(
                self._encoder.parameters(), gradient_flags, strict=True
            ):
                parameter.requires_grad_(requires_grad)
            self._base_fitted = base_fitted
            self._base_emitter_ids = base_emitter_ids
            self._prototypes = prototypes
            self._threshold_statistics = threshold_statistics
            raise

    def _fit_base(
        self,
        signals: Tensor,
        labels: _EmitterLabels,
        *,
        validation_signals: Tensor | None = None,
        validation_labels: _EmitterLabels | None = None,
        epochs: int = 50,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 8,
        min_delta: float = 1e-4,
        max_gradient_norm: float = 5.0,
    ) -> TrainingReport:
        if self._base_fitted:
            raise RuntimeError("base training has already completed")
        train_batch, train_was_single = _validate_signals(signals)
        if train_was_single:
            raise ValueError("base training requires a batch of signals")
        train_labels, emitter_ids, label_indices = _encode_base_labels(
            labels, train_batch.shape[0]
        )
        if len(emitter_ids) < 2:
            raise ValueError("base training requires at least two emitters")
        validation = _prepare_validation(
            validation_signals,
            validation_labels,
            emitter_ids,
        )
        epochs = _positive_integer(epochs, "epochs")
        batch_size = _positive_integer(batch_size, "batch_size")
        if batch_size < 2:
            raise ValueError("batch_size must be at least 2 for batch normalization")
        patience = _positive_integer(patience, "patience")
        learning_rate = _positive_finite(learning_rate, "learning_rate")
        weight_decay = _nonnegative_finite(weight_decay, "weight_decay")
        min_delta = _nonnegative_finite(min_delta, "min_delta")
        max_gradient_norm = _positive_finite(max_gradient_norm, "max_gradient_norm")

        self._encoder.train()
        self._encoder.requires_grad_(True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(_derived_seed(self._seed, 3))
            classifier = _CosineClassifier(len(emitter_ids))
        classifier = classifier.to(self._device)
        optimizer = torch.optim.Adam(
            (*self._encoder.parameters(), *classifier.parameters()),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        generator = torch.Generator(device="cpu").manual_seed(self._seed)
        augmentation_generator = torch.Generator(device="cpu").manual_seed(
            _derived_seed(self._seed, 1)
        )
        validation_noise: Tensor | None = None
        if validation is not None and self._augmentation_weight > 0.0:
            validation_generator = torch.Generator(device="cpu").manual_seed(
                _derived_seed(self._seed, 2)
            )
            validation_noise = torch.randn(
                validation[0].shape,
                generator=validation_generator,
                dtype=torch.float32,
            )

        losses: list[float] = []
        angular_losses: list[float] = []
        prototype_losses: list[float] = []
        augmentation_losses: list[float] = []
        gradient_norms: list[float] = []
        validation_losses: list[float] = []
        best_metric = float("inf")
        best_epoch = 0
        stale_epochs = 0
        best_encoder: dict[str, Tensor] | None = None
        objective_prototypes: Tensor | None = None
        if self._prototype_weight > 0.0:
            objective_prototypes = self._training_prototypes(
                train_batch,
                label_indices,
                batch_size=batch_size,
                class_count=len(emitter_ids),
            )

        for epoch in range(epochs):
            permutation = torch.randperm(train_batch.shape[0], generator=generator)
            chunks = list(permutation.split(batch_size))
            if batch_size >= 3 and len(chunks) > 1 and chunks[-1].numel() == 1:
                donor = chunks[-2]
                chunks[-2] = donor[:-1]
                chunks[-1] = torch.cat((donor[-1:], chunks[-1]))
            epoch_component_sums = [0.0, 0.0, 0.0, 0.0]
            epoch_gradient_norms: list[float] = []
            epoch_sample_count = 0
            self._encoder.train()
            classifier.train()
            for indices in chunks:
                batch = train_batch[indices].to(self._device)
                targets = label_indices[indices].to(self._device)
                optimizer.zero_grad(set_to_none=True)
                encoder_was_training = self._encoder.training
                if indices.numel() == 1:
                    self._encoder.eval()
                try:
                    total, angular, prototype, augmentation = self._training_objective(
                        batch,
                        targets,
                        classifier,
                        augment=True,
                        noise_generator=augmentation_generator,
                        objective_prototypes=objective_prototypes,
                    )
                finally:
                    self._encoder.train(encoder_was_training)
                if not torch.isfinite(total).item():
                    raise RuntimeError("base training produced a non-finite loss")
                total.backward()
                gradient_norm = nn.utils.clip_grad_norm_(
                    (*self._encoder.parameters(), *classifier.parameters()),
                    max_gradient_norm,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                sample_count = indices.numel()
                component_values = (
                    float(total.detach().cpu()),
                    float(angular.detach().cpu()),
                    float(prototype.detach().cpu()),
                    float(augmentation.detach().cpu()),
                )
                for index, value in enumerate(component_values):
                    epoch_component_sums[index] += value * sample_count
                epoch_sample_count += sample_count
                epoch_gradient_norms.append(float(gradient_norm.detach().cpu()))

            means = tuple(value / epoch_sample_count for value in epoch_component_sums)
            losses.append(means[0])
            angular_losses.append(means[1])
            prototype_losses.append(means[2])
            augmentation_losses.append(means[3])
            gradient_norms.append(sum(epoch_gradient_norms) / len(epoch_gradient_norms))

            if not _state_tensors_are_finite(self._encoder.state_dict()):
                raise RuntimeError("base training produced non-finite encoder state")

            if self._prototype_weight > 0.0:
                objective_prototypes = self._training_prototypes(
                    train_batch,
                    label_indices,
                    batch_size=batch_size,
                    class_count=len(emitter_ids),
                )

            metric = losses[-1]
            if validation is not None:
                metric = self._validation_loss(
                    *validation,
                    classifier,
                    standard_noise=validation_noise,
                    objective_prototypes=objective_prototypes,
                    batch_size=batch_size,
                )
                validation_losses.append(metric)
            if metric < best_metric - min_delta:
                best_metric = metric
                best_epoch = epoch + 1
                stale_epochs = 0
                best_encoder = {
                    name: value.detach().cpu().clone()
                    for name, value in self._encoder.state_dict().items()
                }
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break

        if best_encoder is None:
            raise RuntimeError("base training did not produce a finite checkpoint")
        self._encoder.load_state_dict(best_encoder, strict=True)
        self._encoder.requires_grad_(False)
        self._encoder.eval()
        self._base_fitted = True
        self._base_emitter_ids = emitter_ids
        base_embeddings = self._batched_embeddings(
            train_batch,
            batch_size=batch_size,
        )
        self._prototypes = _build_base_prototypes(
            base_embeddings,
            train_labels,
            emitter_ids,
            representative_shots=self._representative_shots,
        )
        return TrainingReport(
            epochs_run=len(losses),
            best_epoch=best_epoch,
            stopped_early=len(losses) < epochs,
            losses=tuple(losses),
            angular_losses=tuple(angular_losses),
            prototype_losses=tuple(prototype_losses),
            augmentation_losses=tuple(augmentation_losses),
            gradient_norms=tuple(gradient_norms),
            validation_losses=tuple(validation_losses),
        )

    def enroll(
        self,
        emitter_id: Hashable,
        support_signals: Tensor,
        *,
        calibrate: bool = False,
    ) -> Tensor:
        """Add one emitter from one or more labeled support signals.

        Five support examples are the default protocol described by the paper,
        while any ``K >= 1`` is accepted so one-shot enrollment follows the
        same path. Encoder weights are never updated by enrollment. Because a
        changed prototype set changes minimum-distance statistics, successful
        enrollment invalidates any previously fitted rejection threshold.
        """

        if not self.encoder_frozen:
            raise RuntimeError("fit the base emitters before enrollment")
        emitter_id = _canonical_emitter_id(emitter_id)
        if emitter_id in self._prototypes:
            raise ValueError(f"emitter {emitter_id!r} is already known")
        calibrate = _boolean(calibrate, "calibrate")
        _, was_single = _validate_signals(support_signals)
        embeddings = self.embed(support_signals).detach().cpu()
        if was_single:
            embeddings = embeddings.unsqueeze(0)
        prototype = _normalized_mean(embeddings)
        if calibrate:
            prototype = self._calibrate_new_prototype(prototype)
        self._prototypes[emitter_id] = prototype
        self._threshold_statistics = None
        return prototype.clone()

    def fit_threshold(
        self,
        known_signals: Tensor,
        known_labels: _EmitterLabels,
        *,
        confidence: float = 0.95,
        scale: float = 1.0,
    ) -> ThresholdStatistics:
        """Fit a Gaussian cosine-distance boundary from labeled known data only.

        Every label is checked against the current prototypes, preventing
        unknown samples from entering calibration by label. ``confidence`` is
        the normal-distribution quantile and ``scale`` is the paper's threshold
        multiplier.
        """

        if not self._prototypes:
            raise RuntimeError("fit base prototypes before fitting a threshold")
        batch, was_single = _validate_signals(known_signals)
        labels = tuple(_canonical_emitter_id(label) for label in known_labels)
        if len(labels) != batch.shape[0]:
            raise ValueError(
                f"received {len(labels)} labels for {batch.shape[0]} calibration samples"
            )
        if was_single and len(labels) != 1:
            raise ValueError("a single calibration signal requires one label")
        unknown = tuple(
            dict.fromkeys(label for label in labels if label not in self._prototypes)
        )
        if unknown:
            raise ValueError(
                "threshold calibration accepts only known emitters; "
                f"unknown IDs: {unknown!r}"
            )
        confidence = _open_unit_interval(confidence, "confidence")
        scale = _positive_finite(scale, "scale")
        embeddings = self.embed(batch)
        distances, _ = self._nearest_distances(embeddings)
        distances = distances.detach().to(device="cpu", dtype=torch.float64)
        mean = float(distances.mean())
        std = float(distances.std(correction=0))
        quantile = NormalDist().inv_cdf(confidence)
        threshold = min(2.0, max(0.0, (mean + std * quantile) * scale))
        calibrated_emitters = tuple(dict.fromkeys(labels))
        statistics = ThresholdStatistics(
            sample_count=len(labels),
            mean=mean,
            std=std,
            confidence=confidence,
            scale=scale,
            threshold=threshold,
            calibrated_emitters=calibrated_emitters,
        )
        self._threshold_statistics = statistics
        return statistics

    def identify(self, signals: Tensor) -> Identification | tuple[Identification, ...]:
        """Identify known emitters and reject distant samples as unknown.

        A single ``[2, L]`` signal returns one :class:`Identification`; a
        ``[B, 2, L]`` batch returns a tuple in input order. Unknown samples use
        ``predicted_emitter=None`` while retaining their nearest known emitter.
        """

        if self._threshold_statistics is None:
            raise RuntimeError("fit a rejection threshold before identification")
        batch, was_single = _validate_signals(signals)
        embeddings = self.embed(batch)
        distances, nearest_indices = self._nearest_distances(embeddings)
        emitter_ids = tuple(self._prototypes)
        threshold = self._threshold_statistics.threshold
        results: list[Identification] = []
        for distance_tensor, index_tensor in zip(
            distances, nearest_indices, strict=True
        ):
            distance = float(distance_tensor.detach().cpu())
            nearest_emitter = emitter_ids[int(index_tensor.detach().cpu())]
            known = distance <= threshold
            results.append(
                Identification(
                    known=known,
                    predicted_emitter=nearest_emitter if known else None,
                    nearest_emitter=nearest_emitter,
                    distance=distance,
                    threshold=threshold,
                )
            )
        return results[0] if was_single else tuple(results)

    def _calibrate_new_prototype(self, prototype: Tensor) -> Tensor:
        references = torch.stack(
            [self._prototypes[emitter_id] for emitter_id in self._base_emitter_ids]
        )
        similarities = references @ prototype
        weights = torch.softmax(self._calibration_temperature * similarities, dim=0)
        correction = (weights[:, None] * references).sum(dim=0)
        return _normalized_mean(
            torch.stack(
                (
                    (1.0 - self._calibration_strength) * prototype,
                    self._calibration_strength * correction,
                )
            ).sum(dim=0, keepdim=True)
        )

    def _nearest_distances(self, embeddings: Tensor) -> tuple[Tensor, Tensor]:
        prototypes = torch.stack(tuple(self._prototypes.values())).to(
            device=embeddings.device, dtype=embeddings.dtype
        )
        similarities = (embeddings @ prototypes.transpose(0, 1)).clamp(-1.0, 1.0)
        return (1.0 - similarities).clamp(0.0, 2.0).min(dim=1)

    def _training_objective(
        self,
        signals: Tensor,
        targets: Tensor,
        classifier: _CosineClassifier,
        *,
        augment: bool,
        noise_generator: torch.Generator | None = None,
        standard_noise: Tensor | None = None,
        objective_prototypes: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        embeddings = self._encoder(signals)
        angular = embeddings.new_zeros(())
        if self._angular_weight > 0.0:
            cosine = classifier.cosine_similarities(embeddings).clamp(
                -1.0 + 1e-7, 1.0 - 1e-7
            )
            row_indices = torch.arange(targets.numel(), device=targets.device)
            target_cosine = cosine[row_indices, targets]
            target_with_margin = _angular_target_cosine(
                target_cosine,
                margin=self._angular_margin,
                adaptivity=self._angular_adaptivity,
            )
            logits = cosine.clone()
            logits[row_indices, targets] = target_with_margin
            angular = F.cross_entropy(self._cosine_scale * logits, targets)

        prototype = embeddings.new_zeros(())
        if self._prototype_weight > 0.0:
            prototype = _prototype_margin_loss(
                embeddings,
                targets,
                self._prototype_margin,
                prototypes=objective_prototypes,
            )
        augmentation = embeddings.new_zeros(())
        if augment and self._augmentation_weight > 0.0:
            signal_scale = (
                signals.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
            )
            if standard_noise is None:
                standard_noise = torch.randn(
                    signals.shape,
                    generator=noise_generator,
                    dtype=signals.dtype,
                    device="cpu",
                )
            noise = standard_noise.to(device=signals.device, dtype=signals.dtype)
            augmented = signals + noise * signal_scale * self._augmentation_noise_std
            augmented_embeddings = self._encoder(augmented)
            augmentation = (
                (1.0 - (embeddings * augmented_embeddings).sum(dim=1))
                .clamp_min(0.0)
                .mean()
            )
        total = (
            self._angular_weight * angular
            + self._prototype_weight * prototype
            + self._augmentation_weight * augmentation
        )
        return total, angular, prototype, augmentation

    def _validation_loss(
        self,
        signals: Tensor,
        targets: Tensor,
        classifier: _CosineClassifier,
        *,
        standard_noise: Tensor | None,
        objective_prototypes: Tensor | None,
        batch_size: int,
    ) -> float:
        self._encoder.eval()
        classifier.eval()
        weighted_total = 0.0
        with torch.no_grad():
            for start in range(0, signals.shape[0], batch_size):
                stop = min(start + batch_size, signals.shape[0])
                noise = None if standard_noise is None else standard_noise[start:stop]
                total, _, _, _ = self._training_objective(
                    signals[start:stop].to(self._device),
                    targets[start:stop].to(self._device),
                    classifier,
                    augment=self._augmentation_weight > 0.0,
                    standard_noise=noise,
                    objective_prototypes=objective_prototypes,
                )
                weighted_total += float(total.cpu()) * (stop - start)
        metric = weighted_total / signals.shape[0]
        if not np.isfinite(metric):
            raise RuntimeError("validation produced a non-finite loss")
        return metric

    def _batched_embeddings(self, signals: Tensor, *, batch_size: int) -> Tensor:
        """Embed a validated batch without exceeding the training batch size."""

        was_training = self._encoder.training
        self._encoder.eval()
        embeddings: list[Tensor] = []
        try:
            with torch.no_grad():
                for start in range(0, signals.shape[0], batch_size):
                    stop = min(start + batch_size, signals.shape[0])
                    embeddings.append(
                        self._encoder(signals[start:stop].to(self._device))
                        .detach()
                        .cpu()
                    )
        finally:
            self._encoder.train(was_training)
        return torch.cat(embeddings, dim=0)

    def _training_prototypes(
        self,
        signals: Tensor,
        targets: Tensor,
        *,
        batch_size: int,
        class_count: int,
    ) -> Tensor:
        """Compute detached global class means without retaining all embeddings."""

        self._encoder.eval()
        sums = torch.zeros(
            class_count,
            _EMBEDDING_DIM,
            dtype=torch.float32,
            device="cpu",
        )
        counts = torch.zeros(class_count, 1, dtype=torch.float32, device="cpu")
        with torch.no_grad():
            for start in range(0, signals.shape[0], batch_size):
                stop = min(start + batch_size, signals.shape[0])
                batch_targets = targets[start:stop].cpu()
                embeddings = (
                    self._encoder(signals[start:stop].to(self._device)).detach().cpu()
                )
                sums.index_add_(0, batch_targets, embeddings)
                counts.index_add_(
                    0,
                    batch_targets,
                    torch.ones(
                        batch_targets.shape[0],
                        1,
                        dtype=torch.float32,
                        device="cpu",
                    ),
                )
        return (
            _safe_normalize(sums / counts.clamp_min(1.0), dim=1)
            .to(self._device)
            .detach()
        )


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, str) and device.lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    try:
        resolved = torch.device(device)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"invalid torch device {device!r}") from error
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if resolved.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise ValueError("MPS was requested but is not available")
    if resolved.type not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must use the CPU, CUDA, or MPS backend")
    return resolved


def _validate_signals(signals: Tensor) -> tuple[Tensor, bool]:
    if not isinstance(signals, Tensor):
        raise TypeError("signals must be a torch.Tensor")
    if signals.dtype is not torch.float32:
        raise ValueError("signals must have dtype torch.float32")
    if signals.ndim == 2:
        if signals.shape[0] != 2:
            raise ValueError("a single signal must have shape [2, L]")
        batch = signals.unsqueeze(0)
        was_single = True
    elif signals.ndim == 3:
        if signals.shape[1] != 2:
            raise ValueError("a signal batch must have shape [B, 2, L]")
        batch = signals
        was_single = False
    else:
        raise ValueError("signals must have shape [2, L] or [B, 2, L]")
    if batch.shape[0] == 0:
        raise ValueError("a signal batch must contain at least one sample")
    if batch.shape[-1] < _MIN_SIGNAL_LENGTH:
        raise ValueError(f"signal length must be at least {_MIN_SIGNAL_LENGTH} samples")
    if not torch.isfinite(batch).all().item():
        raise ValueError("signals must contain only finite values")
    return batch, was_single


def _encode_base_labels(
    labels: _EmitterLabels, sample_count: int
) -> tuple[tuple[Hashable, ...], tuple[Hashable, ...], Tensor]:
    try:
        values = tuple(labels)
    except TypeError as error:
        raise TypeError("labels must be a sequence of physical-emitter IDs") from error
    if len(values) != sample_count:
        raise ValueError(
            f"received {len(values)} labels for {sample_count} signal samples"
        )
    values = tuple(_canonical_emitter_id(value) for value in values)
    emitter_ids: list[Hashable] = []
    indices_by_id: dict[Hashable, int] = {}
    encoded: list[int] = []
    for emitter_id in values:
        if emitter_id not in indices_by_id:
            indices_by_id[emitter_id] = len(emitter_ids)
            emitter_ids.append(emitter_id)
        encoded.append(indices_by_id[emitter_id])
    return values, tuple(emitter_ids), torch.tensor(encoded, dtype=torch.long)


def _canonical_emitter_id(emitter_id: Hashable) -> Hashable:
    if isinstance(emitter_id, Tensor):
        if emitter_id.ndim != 0:
            raise TypeError("each physical-emitter ID tensor must be scalar")
        emitter_id = emitter_id.item()
    elif isinstance(emitter_id, np.generic):
        emitter_id = emitter_id.item()
    if emitter_id is None:
        raise ValueError("physical-emitter IDs cannot be None")
    if isinstance(emitter_id, bool):
        raise TypeError("physical-emitter IDs cannot be boolean")
    if isinstance(emitter_id, str) and not emitter_id.strip():
        raise ValueError("physical-emitter IDs cannot be empty strings")
    if isinstance(emitter_id, Real) and not math.isfinite(float(emitter_id)):
        raise ValueError("numeric physical-emitter IDs must be finite")
    try:
        hash(emitter_id)
    except TypeError as error:
        raise TypeError("physical-emitter IDs must be hashable") from error
    try:
        reflexive = operator.eq(emitter_id, emitter_id)
    except Exception as error:
        raise TypeError("physical-emitter IDs must support stable equality") from error
    if not isinstance(reflexive, (bool, np.bool_)) or not bool(reflexive):
        raise ValueError("physical-emitter IDs must compare equal to themselves")
    return emitter_id


def _prepare_validation(
    signals: Tensor | None,
    labels: _EmitterLabels | None,
    emitter_ids: tuple[Hashable, ...],
) -> tuple[Tensor, Tensor] | None:
    if signals is None and labels is None:
        return None
    if signals is None or labels is None:
        raise ValueError(
            "validation_signals and validation_labels must be supplied together"
        )
    batch, was_single = _validate_signals(signals)
    if was_single:
        raise ValueError("validation requires a batch of signals")
    values = tuple(_canonical_emitter_id(value) for value in labels)
    if len(values) != batch.shape[0]:
        raise ValueError(
            f"received {len(values)} validation labels for {batch.shape[0]} samples"
        )
    by_id = {emitter_id: index for index, emitter_id in enumerate(emitter_ids)}
    unknown = tuple(dict.fromkeys(value for value in values if value not in by_id))
    if unknown:
        raise ValueError(
            f"validation labels contain emitters absent from base training: {unknown!r}"
        )
    return batch, torch.tensor([by_id[value] for value in values], dtype=torch.long)


def _prototype_margin_loss(
    embeddings: Tensor,
    targets: Tensor,
    margin: float,
    *,
    prototypes: Tensor | None = None,
) -> Tensor:
    if prototypes is None:
        classes = torch.unique(targets, sorted=True)
        if classes.numel() < 2:
            return embeddings.sum() * 0.0
        prototypes = torch.stack(
            [embeddings[targets == class_index].mean(dim=0) for class_index in classes]
        )
        prototypes = _safe_normalize(prototypes, dim=1)
        local_targets = torch.searchsorted(classes, targets)
    else:
        if prototypes.shape[0] < 2:
            return embeddings.sum() * 0.0
        local_targets = targets
    similarities = embeddings @ prototypes.transpose(0, 1)
    rows = torch.arange(targets.numel(), device=targets.device)
    positive = similarities[rows, local_targets]
    negative_mask = torch.ones_like(similarities, dtype=torch.bool)
    negative_mask[rows, local_targets] = False
    hardest_negative = (
        similarities.masked_fill(~negative_mask, -torch.inf).max(dim=1).values
    )
    return F.relu(hardest_negative - positive + margin).mean()


def _angular_target_cosine(
    target_cosine: Tensor,
    *,
    margin: float,
    adaptivity: float,
) -> Tensor:
    """Apply a non-rewarding, monotone adaptive angular margin."""

    theta = torch.acos(target_cosine)
    adaptive_margin = margin * (1.0 + adaptivity * target_cosine)
    # Cosine reverses direction beyond pi; saturating the hard angle and
    # capping it at the original cosine keeps every margin non-rewarding.
    hard_angle = (theta + adaptive_margin).clamp(max=math.pi)
    return torch.minimum(torch.cos(hard_angle), target_cosine)


def _build_base_prototypes(
    embeddings: Tensor,
    labels: tuple[Hashable, ...],
    emitter_ids: tuple[Hashable, ...],
    *,
    representative_shots: int,
) -> dict[Hashable, Tensor]:
    counts = [
        sum(label == emitter_id for label in labels) for emitter_id in emitter_ids
    ]
    balanced_count = min(representative_shots, min(counts))
    prototypes: dict[Hashable, Tensor] = {}
    for emitter_id in emitter_ids:
        indices = [index for index, label in enumerate(labels) if label == emitter_id]
        class_embeddings = embeddings[indices]
        full_center = _normalized_mean(class_embeddings)
        distances = (1.0 - class_embeddings @ full_center).clamp(0.0, 2.0)
        representative_indices = torch.topk(
            distances,
            k=balanced_count,
            largest=False,
        ).indices
        prototypes[emitter_id] = _normalized_mean(
            class_embeddings[representative_indices]
        )
    return prototypes


def _normalized_mean(vectors: Tensor) -> Tensor:
    center = vectors.mean(dim=0)
    norm = torch.linalg.vector_norm(center)
    if torch.isfinite(norm).item() and float(norm) > 1e-12:
        return center / norm
    similarities = vectors @ vectors.transpose(0, 1)
    medoid_index = similarities.mean(dim=1).argmax()
    return _safe_normalize(vectors[medoid_index], dim=0)


def _safe_normalize(vectors: Tensor, *, dim: int) -> Tensor:
    """Scale-stable normalization with a deterministic unit fallback."""

    finite_vectors = torch.where(torch.isfinite(vectors), vectors, 0.0)
    scale = finite_vectors.abs().amax(dim=dim, keepdim=True)
    scaled = finite_vectors / scale.clamp_min(torch.finfo(vectors.dtype).tiny)
    norms = torch.linalg.vector_norm(scaled, dim=dim, keepdim=True)
    normalized = scaled / norms.clamp_min(1e-12)
    fallback = torch.zeros_like(vectors)
    fallback.select(dim, 0).fill_(1.0)
    valid = (scale > 0.0) & torch.isfinite(norms) & (norms > 1e-12)
    return torch.where(valid, normalized, fallback)


def _state_tensors_are_finite(state: Mapping[str, Tensor]) -> bool:
    return all(
        not tensor.is_floating_point() or torch.isfinite(tensor).all().item()
        for tensor in state.values()
    )


def _validated_threshold_state(
    statistics: ThresholdStatistics | None,
    prototypes: Mapping[Hashable, Tensor],
) -> ThresholdStatistics | None:
    if statistics is None:
        return None
    if not isinstance(statistics, ThresholdStatistics):
        raise TypeError("threshold state must be ThresholdStatistics or None")
    sample_count = _positive_integer(statistics.sample_count, "threshold sample_count")
    confidence = _open_unit_interval(statistics.confidence, "threshold confidence")
    scale = _positive_finite(statistics.scale, "threshold scale")
    for value, name in (
        (statistics.mean, "threshold mean"),
        (statistics.std, "threshold std"),
        (statistics.threshold, "threshold"),
    ):
        _nonnegative_finite(value, name)
    if statistics.mean > 2.0 or statistics.threshold > 2.0:
        raise ValueError("cosine-distance threshold statistics must be at most 2")
    if not isinstance(statistics.calibrated_emitters, tuple):
        raise TypeError("threshold calibrated_emitters must be a tuple")
    calibrated_emitters = tuple(
        _canonical_emitter_id(emitter_id)
        for emitter_id in statistics.calibrated_emitters
    )
    if not calibrated_emitters:
        raise ValueError("threshold calibrated_emitters cannot be empty")
    if len(set(calibrated_emitters)) != len(calibrated_emitters):
        raise ValueError("threshold calibrated_emitters must be unique")
    if sample_count < len(calibrated_emitters):
        raise ValueError("threshold sample_count is smaller than its emitter count")
    if any(emitter_id not in prototypes for emitter_id in calibrated_emitters):
        raise ValueError("threshold calibration references an unknown emitter")
    expected_threshold = min(
        2.0,
        max(
            0.0,
            (
                float(statistics.mean)
                + float(statistics.std) * NormalDist().inv_cdf(confidence)
            )
            * scale,
        ),
    )
    if not math.isclose(
        float(statistics.threshold), expected_threshold, rel_tol=1e-12, abs_tol=1e-12
    ):
        raise ValueError("threshold value is inconsistent with its statistics")
    return ThresholdStatistics(
        sample_count=sample_count,
        mean=float(statistics.mean),
        std=float(statistics.std),
        confidence=confidence,
        scale=scale,
        threshold=float(statistics.threshold),
        calibrated_emitters=calibrated_emitters,
    )


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _derived_seed(seed: int, offset: int) -> int:
    return (seed + offset) % (_MAX_TORCH_SEED + 1)


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")
    return value


def _nonnegative_finite(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


def _positive_finite(value: object, name: str) -> float:
    result = _nonnegative_finite(value, name)
    if result == 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _unit_interval(value: object, name: str) -> float:
    result = _nonnegative_finite(value, name)
    if result > 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return result


def _open_unit_interval(value: object, name: str) -> float:
    result = _unit_interval(value, name)
    if result == 0.0 or result == 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1")
    return result
