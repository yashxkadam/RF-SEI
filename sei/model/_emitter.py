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

The paper's auxiliary-class mixing labels are underspecified. Augmentation is
therefore explicit: the historical objective enforces embedding consistency
under power-scaled Gaussian I/Q noise, while ``ofscil_class`` implements
``alpha * (x_a + noise) + (1-alpha) * x_b`` and uses a configured hard label
from source ``a`` or ``b``. It never applies soft-label MixUp implicitly.
Optional OFSCIL enrollment calibration first corrects every new prototype from
a snapshot of existing prototypes, then simultaneously corrects same-session
new prototypes from one another. The paper does not define the second-stage
weights, so both stages use the same temperature-scaled cosine softmax. Optional
Meta-RFF-inspired training uses temporary base-only old/new/unknown roles; its
direct unknown-distance margin is a surrogate because reciprocal points are
deliberately absent. A single-head residual attention block may be learned for
combined old/new prototype context and is frozen before real enrollment.
Gaussian threshold fitting uses population standard deviation, clips to cosine
distance ``[0, 2]``, and is invalidated whenever the prototype set changes.
Unknown clustering is intentionally absent from identification: callers may
cluster rejected embeddings independently without changing decisions or state.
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
_STATE_SCHEMA_VERSION: Final = 2
_V1_STATE_SCHEMA_VERSION: Final = 1
_EMBEDDING_DIM: Final = 38
_MIN_SIGNAL_LENGTH: Final = 1
_MAX_TORCH_SEED: Final = 2**64 - 1
MAX_AUTOMATIC_UNKNOWN_CLUSTERS: Final = 32
_MAX_SILHOUETTE_SAMPLES: Final = 1_024
_CLUSTER_SIMILARITY_CHUNK_SIZE: Final = 256
_EmitterLabels: TypeAlias = Iterable[Hashable] | Tensor
_SignalInput: TypeAlias = Tensor | torch.utils.data.Dataset[Tensor]
_AUGMENTATION_MODES: Final = frozenset(
    {"none", "noise_consistency", "ofscil_class"}
)
_AUGMENTATION_LABEL_STRATEGIES: Final = frozenset({"source_a", "source_b"})
_CONFIGURATION_FIELDS: Final = frozenset(
    {
        "angular_weight",
        "prototype_weight",
        "augmentation_weight",
        "augmentation_mode",
        "augmentation_alpha",
        "augmentation_noise_variance",
        "augmentation_probability",
        "augmentation_label_strategy",
        "angular_margin",
        "angular_adaptivity",
        "cosine_scale",
        "prototype_margin",
        "augmentation_noise_std",
        "representative_shots",
        "calibration_strength",
        "calibration_temperature",
        "learned_meta_calibrator",
    }
)
_V1_CONFIGURATION_FIELDS: Final = frozenset(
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
_V1_CONFIGURATION_DEFAULTS: Final = MappingProxyType(
    {
        "augmentation_mode": "noise_consistency",
        "augmentation_alpha": 0.5,
        "augmentation_noise_variance": 4e-4,
        "augmentation_probability": 1.0,
        "augmentation_label_strategy": "source_a",
        "learned_meta_calibrator": False,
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
    stopping_reason: str
    losses: tuple[float, ...]
    angular_losses: tuple[float, ...]
    prototype_losses: tuple[float, ...]
    augmentation_losses: tuple[float, ...]
    gradient_norms: tuple[float, ...]
    validation_losses: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MetaTrainingReport:
    """Finite diagnostics from first-order episodic prototype training."""

    episodes_run: int
    losses: tuple[float, ...]
    known_query_losses: tuple[float, ...]
    new_query_losses: tuple[float, ...]
    unknown_margin_losses: tuple[float, ...]
    prototype_separation_losses: tuple[float, ...]
    gradient_norms: tuple[float, ...]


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
class UnknownClustering:
    """Cosine semi-supervised clustering of already-rejected embeddings."""

    assignments: tuple[int, ...]
    centers: Tensor
    known_center_labels: tuple[Hashable, ...]
    unknown_cluster_count: int
    iterations: int
    converged: bool
    estimated: bool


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
    meta_calibrator_parameters: Mapping[str, Tensor] | None
    meta_calibrator_trained: bool
    base_emitters: tuple[Hashable, ...]
    prototypes: Mapping[Hashable, Tensor]
    threshold_statistics: ThresholdStatistics | None
    configuration: Mapping[str, bool | int | float | str]
    reproducibility: Mapping[str, object]


def _migrate_model_state(state: EmitterModelState) -> EmitterModelState:
    """Return the current representation of a supported model-state schema."""

    schema_version = getattr(state, "schema_version", None)
    if type(schema_version) is not int:
        raise ValueError(f"unsupported model-state schema {schema_version!r}")
    if schema_version == _STATE_SCHEMA_VERSION:
        return state
    if schema_version != _V1_STATE_SCHEMA_VERSION:
        raise ValueError(f"unsupported model-state schema {schema_version!r}")

    configuration = dict(state.configuration)
    if configuration.keys() != _V1_CONFIGURATION_FIELDS:
        missing = sorted(_V1_CONFIGURATION_FIELDS - configuration.keys())
        extra = sorted(configuration.keys() - _V1_CONFIGURATION_FIELDS)
        raise ValueError(
            "state configuration fields do not match schema 1; "
            f"missing={missing!r}, extra={extra!r}"
        )
    if (
        getattr(state, "meta_calibrator_parameters", None) is not None
        or getattr(state, "meta_calibrator_trained", False) is not False
    ):
        raise ValueError("schema 1 state cannot contain meta-calibrator state")

    configuration.update(_V1_CONFIGURATION_DEFAULTS)
    return EmitterModelState(
        schema_version=_STATE_SCHEMA_VERSION,
        encoder_version=state.encoder_version,
        encoder_frozen=state.encoder_frozen,
        encoder_parameters=state.encoder_parameters,
        meta_calibrator_parameters=None,
        meta_calibrator_trained=False,
        base_emitters=state.base_emitters,
        prototypes=state.prototypes,
        threshold_statistics=state.threshold_statistics,
        configuration=MappingProxyType(configuration),
        reproducibility=state.reproducibility,
    )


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


class _PrototypeCalibrator(nn.Module):
    """One single-head residual self-attention block for prototype context."""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(_EMBEDDING_DIM, _EMBEDDING_DIM, bias=False)
        self.key = nn.Linear(_EMBEDDING_DIM, _EMBEDDING_DIM, bias=False)
        self.value = nn.Linear(_EMBEDDING_DIM, _EMBEDDING_DIM, bias=False)

    def forward(self, prototypes: Tensor) -> Tensor:
        query = self.query(prototypes)
        key = self.key(prototypes)
        value = self.value(prototypes)
        attention = torch.softmax(
            query @ key.transpose(0, 1) / math.sqrt(_EMBEDDING_DIM), dim=1
        )
        return _safe_normalize(prototypes + attention @ value, dim=1)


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
        augmentation_mode: str = "noise_consistency",
        angular_margin: float = 0.2,
        angular_adaptivity: float = 0.1,
        cosine_scale: float = 16.0,
        prototype_margin: float = 0.2,
        augmentation_noise_std: float = 0.02,
        augmentation_alpha: float = 0.5,
        augmentation_noise_variance: float = 4e-4,
        augmentation_probability: float = 1.0,
        augmentation_label_strategy: str = "source_a",
        representative_shots: int = 5,
        calibration_strength: float = 0.1,
        calibration_temperature: float = 16.0,
        learned_meta_calibrator: bool = False,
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
        self._augmentation_mode = _choice(
            augmentation_mode, "augmentation_mode", _AUGMENTATION_MODES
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
        self._augmentation_alpha = _unit_interval(
            augmentation_alpha, "augmentation_alpha"
        )
        self._augmentation_noise_variance = _nonnegative_finite(
            augmentation_noise_variance, "augmentation_noise_variance"
        )
        self._augmentation_probability = _unit_interval(
            augmentation_probability, "augmentation_probability"
        )
        self._augmentation_label_strategy = _choice(
            augmentation_label_strategy,
            "augmentation_label_strategy",
            _AUGMENTATION_LABEL_STRATEGIES,
        )
        if (
            self._angular_weight == 0.0
            and self._prototype_weight == 0.0
            and (
                self._augmentation_mode == "none"
                or self._augmentation_probability == 0.0
            )
        ):
            raise ValueError(
                "at least one effective training objective must be enabled"
            )
        if (
            self._angular_weight == 0.0
            and self._prototype_weight == 0.0
            and self._augmentation_mode == "noise_consistency"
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
        self._learned_meta_calibrator = _boolean(
            learned_meta_calibrator, "learned_meta_calibrator"
        )
        self._requested_device = str(device)
        self._device = _resolve_device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            encoder = _FeatureEncoder()
        self._encoder = encoder.to(self._device)
        calibrator: _PrototypeCalibrator | None = None
        if self._learned_meta_calibrator:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(
                    _derived_seed(seed, 4)
                )
                calibrator = _PrototypeCalibrator()
        self._meta_calibrator = (
            None if calibrator is None else calibrator.to(self._device)
        )
        self._meta_calibrator_trained = False
        self._base_fitted = False
        self._base_emitter_ids: tuple[Hashable, ...] = ()
        self._prototypes: dict[Hashable, Tensor] = {}
        self._threshold_statistics: ThresholdStatistics | None = None

    def embed(
        self,
        signals: _SignalInput,
        *,
        batch_size: int = 256,
    ) -> Tensor:
        """Return unit-normalized embeddings, preserving single/batch rank."""

        if not isinstance(signals, Tensor):
            source = _SignalSource(signals, name="embedding signals")
            batch_size = _positive_integer(batch_size, "batch_size")
            return torch.cat(
                tuple(
                    self.embed(source.take(range(start, stop)))
                    for start in range(0, source.sample_count, batch_size)
                    for stop in (min(start + batch_size, source.sample_count),)
                ),
                dim=0,
            )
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
    def meta_calibrator_frozen(self) -> bool:
        """Whether the optional learned calibrator is trained and immutable."""

        return (
            self._meta_calibrator is not None
            and self._meta_calibrator_trained
            and not any(
                parameter.requires_grad
                for parameter in self._meta_calibrator.parameters()
            )
        )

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
        meta_calibrator_parameters = None
        if self._meta_calibrator is not None:
            meta_calibrator_parameters = MappingProxyType(
                {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in self._meta_calibrator.state_dict().items()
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
                "augmentation_mode": self._augmentation_mode,
                "angular_margin": self._angular_margin,
                "angular_adaptivity": self._angular_adaptivity,
                "cosine_scale": self._cosine_scale,
                "prototype_margin": self._prototype_margin,
                "augmentation_noise_std": self._augmentation_noise_std,
                "augmentation_alpha": self._augmentation_alpha,
                "augmentation_noise_variance": self._augmentation_noise_variance,
                "augmentation_probability": self._augmentation_probability,
                "augmentation_label_strategy": self._augmentation_label_strategy,
                "representative_shots": self._representative_shots,
                "calibration_strength": self._calibration_strength,
                "calibration_temperature": self._calibration_temperature,
                "learned_meta_calibrator": self._learned_meta_calibrator,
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
            meta_calibrator_parameters=meta_calibrator_parameters,
            meta_calibrator_trained=self._meta_calibrator_trained,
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
        state = _migrate_model_state(state)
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

        if not isinstance(state.meta_calibrator_trained, bool):
            raise TypeError("meta_calibrator_trained state must be boolean")
        if model._meta_calibrator is None:
            if (
                state.meta_calibrator_parameters is not None
                or state.meta_calibrator_trained
            ):
                raise ValueError(
                    "disabled learned meta-calibration cannot have saved state"
                )
        else:
            if state.meta_calibrator_parameters is None:
                raise ValueError(
                    "enabled learned meta-calibration requires parameter state"
                )
            expected_calibrator = model._meta_calibrator.state_dict()
            supplied_calibrator = dict(state.meta_calibrator_parameters)
            if supplied_calibrator.keys() != expected_calibrator.keys():
                raise ValueError(
                    "meta-calibrator state has unexpected or missing tensor names"
                )
            copied_calibrator: dict[str, Tensor] = {}
            for name, expected_tensor in expected_calibrator.items():
                tensor = supplied_calibrator[name]
                if not isinstance(tensor, Tensor):
                    raise TypeError(f"meta-calibrator state {name!r} must be a tensor")
                if (
                    tensor.shape != expected_tensor.shape
                    or tensor.dtype != expected_tensor.dtype
                ):
                    raise ValueError(
                        f"meta-calibrator state {name!r} has incompatible "
                        "shape or dtype"
                    )
                if not torch.isfinite(tensor).all().item():
                    raise ValueError(
                        f"meta-calibrator state {name!r} contains non-finite values"
                    )
                copied_calibrator[name] = tensor.detach().cpu().clone()
            model._meta_calibrator.load_state_dict(copied_calibrator, strict=True)
            model._meta_calibrator_trained = state.meta_calibrator_trained
            model._meta_calibrator.requires_grad_(
                not state.meta_calibrator_trained
            )
            (
                model._meta_calibrator.eval()
                if state.meta_calibrator_trained
                else model._meta_calibrator.train()
            )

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
        if state.meta_calibrator_trained and not state.encoder_frozen:
            raise ValueError("a trained meta-calibrator requires a fitted encoder")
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
        signals: _SignalInput,
        labels: _EmitterLabels,
        *,
        validation_signals: _SignalInput | None = None,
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
        signals: _SignalInput,
        labels: _EmitterLabels,
        *,
        validation_signals: _SignalInput | None = None,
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
        train_source = _SignalSource(signals, name="base training signals")
        if train_source.sample_count == 1:
            raise ValueError("base training requires a batch of signals")
        train_labels, emitter_ids, label_indices = _encode_base_labels(
            labels, train_source.sample_count
        )
        if len(emitter_ids) < 2:
            raise ValueError("base training requires at least two emitters")
        validation = _prepare_validation_source(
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
            objective_prototypes = self._training_prototypes_source(
                train_source,
                label_indices,
                batch_size=batch_size,
                class_count=len(emitter_ids),
            )

        for epoch in range(epochs):
            permutation = torch.randperm(
                train_source.sample_count, generator=generator
            )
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
                batch = train_source.take(indices).to(self._device)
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
                objective_prototypes = self._training_prototypes_source(
                    train_source,
                    label_indices,
                    batch_size=batch_size,
                    class_count=len(emitter_ids),
                )

            metric = losses[-1]
            if validation is not None:
                metric = self._validation_loss_source(
                    *validation,
                    classifier,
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
        base_embeddings = self._batched_embeddings_source(
            train_source,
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
            stopping_reason=(
                "patience_exhausted" if len(losses) < epochs else "max_epochs"
            ),
            losses=tuple(losses),
            angular_losses=tuple(angular_losses),
            prototype_losses=tuple(prototype_losses),
            augmentation_losses=tuple(augmentation_losses),
            gradient_norms=tuple(gradient_norms),
            validation_losses=tuple(validation_losses),
        )

    def meta_train(
        self,
        base_training_signals: _SignalInput,
        base_training_labels: _EmitterLabels,
        episodes: Iterable[object],
        *,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.0,
        max_gradient_norm: float = 5.0,
        unknown_margin_weight: float = 0.0,
        unknown_distance_margin: float = 0.5,
        prototype_separation_weight: float = 0.0,
    ) -> MetaTrainingReport:
        """Run episodic training under the model's deterministic backend policy."""

        arguments = {
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "max_gradient_norm": max_gradient_norm,
            "unknown_margin_weight": unknown_margin_weight,
            "unknown_distance_margin": unknown_distance_margin,
            "prototype_separation_weight": prototype_separation_weight,
        }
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
                return self._meta_train(
                    base_training_signals,
                    base_training_labels,
                    episodes,
                    **arguments,
                )
        return self._meta_train(
            base_training_signals,
            base_training_labels,
            episodes,
            **arguments,
        )

    def _meta_train(
        self,
        base_training_signals: _SignalInput,
        base_training_labels: _EmitterLabels,
        episodes: Iterable[object],
        *,
        learning_rate: float,
        weight_decay: float,
        max_gradient_norm: float,
        unknown_margin_weight: float,
        unknown_distance_margin: float,
        prototype_separation_weight: float,
    ) -> MetaTrainingReport:
        """Optimize the base-pretrained encoder over temporary meta episodes.

        Episodes are produced by :func:`sei.experiments.sample_meta_episodes`.
        Pseudo-new support embeddings create differentiable temporary
        prototypes; pseudo-old classes use the pre-trained stored prototypes;
        and disjoint old/new queries provide classification loss. This is
        first-order prototypical training, not second-order MAML. On success,
        base prototypes are rebuilt and the encoder is frozen again.
        """

        if not self.encoder_frozen:
            raise RuntimeError("meta-training requires a base-pretrained encoder")
        if tuple(self._prototypes) != self._base_emitter_ids:
            raise RuntimeError("meta-training must run before real enrollment")
        signal_source = _SignalSource(
            base_training_signals,
            name="meta-training signals",
        )
        if signal_source.sample_count == 1:
            raise ValueError("meta-training requires a batch of base signals")
        labels, emitter_ids, _ = _encode_base_labels(
            base_training_labels, signal_source.sample_count
        )
        if set(emitter_ids) != set(self._base_emitter_ids):
            raise ValueError(
                "meta-training labels must contain only and all base emitters"
            )
        episode_values = tuple(episodes)
        if not episode_values:
            raise ValueError("meta-training requires at least one episode")
        learning_rate = _positive_finite(learning_rate, "learning_rate")
        weight_decay = _nonnegative_finite(weight_decay, "weight_decay")
        max_gradient_norm = _positive_finite(
            max_gradient_norm, "max_gradient_norm"
        )
        unknown_margin_weight = _nonnegative_finite(
            unknown_margin_weight, "unknown_margin_weight"
        )
        unknown_distance_margin = _nonnegative_finite(
            unknown_distance_margin, "unknown_distance_margin"
        )
        if unknown_distance_margin > 2.0:
            raise ValueError("unknown_distance_margin must be at most 2")
        prototype_separation_weight = _nonnegative_finite(
            prototype_separation_weight, "prototype_separation_weight"
        )
        encoder_state = {
            name: tensor.detach().clone()
            for name, tensor in self._encoder.state_dict().items()
        }
        calibrator_state = (
            None
            if self._meta_calibrator is None
            else {
                name: tensor.detach().clone()
                for name, tensor in self._meta_calibrator.state_dict().items()
            }
        )
        calibrator_trained_before = self._meta_calibrator_trained
        prototypes_before = {
            emitter_id: prototype.clone()
            for emitter_id, prototype in self._prototypes.items()
        }
        threshold_before = self._threshold_statistics

        losses: list[float] = []
        known_losses: list[float] = []
        new_losses: list[float] = []
        unknown_losses: list[float] = []
        separation_losses: list[float] = []
        gradient_norms: list[float] = []
        self._encoder.requires_grad_(True)
        self._encoder.train()
        optimization_parameters = list(self._encoder.parameters())
        if self._meta_calibrator is not None:
            self._meta_calibrator.requires_grad_(True)
            self._meta_calibrator.train()
            optimization_parameters.extend(self._meta_calibrator.parameters())
        optimizer = torch.optim.Adam(
            optimization_parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        try:
            for episode in episode_values:
                old_emitters = _episode_emitters(episode, "pseudo_old_emitters")
                new_emitters = _episode_emitters(episode, "pseudo_new_emitters")
                unknown_emitters = _episode_emitters(
                    episode, "pseudo_unknown_emitters"
                )
                if (
                    set(old_emitters) & set(new_emitters)
                    or set(old_emitters) & set(unknown_emitters)
                    or set(new_emitters) & set(unknown_emitters)
                ):
                    raise ValueError("meta episode emitter roles must be disjoint")
                if set(old_emitters + new_emitters + unknown_emitters) - set(
                    self._base_emitter_ids
                ):
                    raise ValueError("meta episode roles must use base emitters only")
                support = _episode_samples(
                    episode,
                    "support_samples",
                    labels,
                    signal_source.sample_count,
                )
                old_queries = _episode_samples(
                    episode,
                    "old_query_samples",
                    labels,
                    signal_source.sample_count,
                )
                new_queries = _episode_samples(
                    episode,
                    "new_query_samples",
                    labels,
                    signal_source.sample_count,
                )
                unknown_queries = _episode_samples(
                    episode,
                    "unknown_query_samples",
                    labels,
                    signal_source.sample_count,
                )
                collections = (support, old_queries, new_queries, unknown_queries)
                all_indices = [index for values in collections for index, _ in values]
                if len(all_indices) != len(set(all_indices)):
                    raise ValueError("meta episode support and queries must be disjoint")
                if {label for _, label in support} != set(new_emitters):
                    raise ValueError("meta support must contain every pseudo-new emitter")
                if {label for _, label in old_queries} != set(old_emitters):
                    raise ValueError("old queries must match pseudo-old emitters")
                if {label for _, label in new_queries} != set(new_emitters):
                    raise ValueError("new queries must match pseudo-new emitters")
                if {label for _, label in unknown_queries} != set(unknown_emitters):
                    raise ValueError("unknown queries must match pseudo-unknown emitters")
                support_counts = {
                    emitter_id: sum(label == emitter_id for _, label in support)
                    for emitter_id in new_emitters
                }
                if len(set(support_counts.values())) != 1 or next(
                    iter(support_counts.values()), 0
                ) <= 0:
                    raise ValueError(
                        "every pseudo-new emitter must have the same positive K-shot support"
                    )

                known_samples = support + old_queries + new_queries
                optimization_samples = known_samples
                if unknown_margin_weight > 0.0:
                    optimization_samples += unknown_queries
                optimization_indices = torch.tensor(
                    [index for index, _ in optimization_samples], dtype=torch.long
                )
                optimizer.zero_grad(set_to_none=True)
                embeddings = self._encoder(
                    signal_source.take(optimization_indices).to(self._device)
                )
                support_stop = len(support)
                old_stop = support_stop + len(old_queries)
                support_embeddings = embeddings[:support_stop]
                old_query_embeddings = embeddings[support_stop:old_stop]
                known_stop = old_stop + len(new_queries)
                new_query_embeddings = embeddings[old_stop:known_stop]
                unknown_query_embeddings = embeddings[known_stop:]
                episode_emitters = old_emitters + new_emitters
                episode_prototypes = [
                    self._prototypes[emitter_id].to(self._device).detach()
                    for emitter_id in old_emitters
                ]
                for emitter_id in new_emitters:
                    positions = torch.tensor(
                        [
                            index
                            for index, (_, label) in enumerate(support)
                            if label == emitter_id
                        ],
                        dtype=torch.long,
                        device=self._device,
                    )
                    episode_prototypes.append(
                        _normalized_mean(support_embeddings[positions])
                    )
                prototype_matrix = torch.stack(episode_prototypes)
                if self._meta_calibrator is not None:
                    prototype_matrix = self._meta_calibrator(prototype_matrix)
                target_by_emitter = {
                    emitter_id: index
                    for index, emitter_id in enumerate(episode_emitters)
                }
                old_targets = torch.tensor(
                    [target_by_emitter[label] for _, label in old_queries],
                    dtype=torch.long,
                    device=self._device,
                )
                new_targets = torch.tensor(
                    [target_by_emitter[label] for _, label in new_queries],
                    dtype=torch.long,
                    device=self._device,
                )
                known_loss = F.cross_entropy(
                    self._cosine_scale
                    * (old_query_embeddings @ prototype_matrix.transpose(0, 1)),
                    old_targets,
                )
                new_loss = F.cross_entropy(
                    self._cosine_scale
                    * (new_query_embeddings @ prototype_matrix.transpose(0, 1)),
                    new_targets,
                )
                unknown_loss = embeddings.new_zeros(())
                if unknown_margin_weight > 0.0:
                    minimum_distances = (
                        1.0
                        - unknown_query_embeddings
                        @ prototype_matrix.transpose(0, 1)
                    ).clamp(0.0, 2.0).min(dim=1).values
                    unknown_loss = F.relu(
                        unknown_distance_margin - minimum_distances
                    ).mean()
                separation_loss = embeddings.new_zeros(())
                if prototype_separation_weight > 0.0:
                    separation_loss = _prototype_separation_loss(prototype_matrix)
                total = (
                    known_loss
                    + new_loss
                    + unknown_margin_weight * unknown_loss
                    + prototype_separation_weight * separation_loss
                )
                if not torch.isfinite(total).item():
                    raise RuntimeError("meta-training produced a non-finite loss")
                total.backward()
                gradient_norm = nn.utils.clip_grad_norm_(
                    optimization_parameters,
                    max_gradient_norm,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                losses.append(float(total.detach().cpu()))
                known_losses.append(float(known_loss.detach().cpu()))
                new_losses.append(float(new_loss.detach().cpu()))
                unknown_losses.append(float(unknown_loss.detach().cpu()))
                separation_losses.append(float(separation_loss.detach().cpu()))
                gradient_norms.append(float(gradient_norm.detach().cpu()))

            if not _state_tensors_are_finite(self._encoder.state_dict()):
                raise RuntimeError("meta-training produced non-finite encoder state")
            if self._meta_calibrator is not None and not _state_tensors_are_finite(
                self._meta_calibrator.state_dict()
            ):
                raise RuntimeError(
                    "meta-training produced non-finite meta-calibrator state"
                )
            self._encoder.requires_grad_(False)
            self._encoder.eval()
            if self._meta_calibrator is not None:
                self._meta_calibrator.requires_grad_(False)
                self._meta_calibrator.eval()
                self._meta_calibrator_trained = True
            embeddings = self._batched_embeddings_source(
                signal_source,
                batch_size=min(64, signal_source.sample_count),
            )
            self._prototypes = _build_base_prototypes(
                embeddings,
                labels,
                self._base_emitter_ids,
                representative_shots=self._representative_shots,
            )
            self._threshold_statistics = None
        except BaseException:
            self._encoder.load_state_dict(encoder_state, strict=True)
            self._encoder.requires_grad_(False)
            self._encoder.eval()
            if self._meta_calibrator is not None:
                if calibrator_state is None:
                    raise RuntimeError(
                        "missing transactional meta-calibrator checkpoint"
                    )
                self._meta_calibrator.load_state_dict(calibrator_state, strict=True)
                self._meta_calibrator_trained = calibrator_trained_before
                self._meta_calibrator.requires_grad_(
                    not calibrator_trained_before
                )
                (
                    self._meta_calibrator.eval()
                    if calibrator_trained_before
                    else self._meta_calibrator.train()
                )
            self._prototypes = prototypes_before
            self._threshold_statistics = threshold_before
            raise
        return MetaTrainingReport(
            episodes_run=len(losses),
            losses=tuple(losses),
            known_query_losses=tuple(known_losses),
            new_query_losses=tuple(new_losses),
            unknown_margin_losses=tuple(unknown_losses),
            prototype_separation_losses=tuple(separation_losses),
            gradient_norms=tuple(gradient_norms),
        )

    def enroll(
        self,
        emitter_id: Hashable | Mapping[Hashable, Tensor],
        support_signals: Tensor | None = None,
        *,
        calibrate: bool = False,
    ) -> Tensor | Mapping[Hashable, Tensor]:
        """Atomically add one emitter or a mapping of emitters and supports.

        Five support examples are the default protocol described by the paper,
        while any ``K >= 1`` is accepted so one-shot enrollment follows the
        same path. Encoder weights are never updated by enrollment. Because a
        changed prototype set changes minimum-distance statistics, successful
        enrollment invalidates any previously fitted rejection threshold. A
        mapping session is committed only after every ID and support tensor has
        validated and embedded successfully.
        """

        if not self.encoder_frozen:
            raise RuntimeError("fit the base emitters before enrollment")
        calibrate = _boolean(calibrate, "calibrate")
        if self._meta_calibrator is not None and not self._meta_calibrator_trained:
            raise RuntimeError(
                "learned meta-calibration must complete before real enrollment"
            )
        is_session = isinstance(emitter_id, Mapping)
        if is_session:
            if support_signals is not None:
                raise TypeError(
                    "support_signals must be omitted for a mapping enrollment session"
                )
            items = tuple(emitter_id.items())
            if not items:
                raise ValueError("an enrollment session cannot be empty")
        else:
            if support_signals is None:
                raise TypeError("support_signals are required for one emitter")
            items = ((emitter_id, support_signals),)

        candidates: dict[Hashable, Tensor] = {}
        for candidate_id, candidate_signals in items:
            candidate_id = _canonical_emitter_id(candidate_id)
            if candidate_id in self._prototypes or candidate_id in candidates:
                raise ValueError(f"emitter {candidate_id!r} is already known")
            _, was_single = _validate_signals(candidate_signals)
            embeddings = self.embed(candidate_signals).detach().cpu()
            if was_single:
                embeddings = embeddings.unsqueeze(0)
            candidates[candidate_id] = _normalized_mean(embeddings)
        if calibrate:
            candidates = {
                candidate_id: self._calibrate_new_prototype(prototype)
                for candidate_id, prototype in candidates.items()
            }
            candidates = self._calibrate_session_prototypes(candidates)
        finalized = {**self._prototypes, **candidates}
        if self._meta_calibrator is not None:
            finalized = self._apply_learned_calibrator(finalized)
            candidates = {
                candidate_id: finalized[candidate_id] for candidate_id in candidates
            }
        self._prototypes = finalized
        self._threshold_statistics = None
        if is_session:
            return MappingProxyType(
                {
                    candidate_id: prototype.clone()
                    for candidate_id, prototype in candidates.items()
                }
            )
        return next(iter(candidates.values())).clone()

    def fit_threshold(
        self,
        known_signals: _SignalInput,
        known_labels: _EmitterLabels,
        *,
        confidence: float = 0.95,
        scale: float = 1.0,
        batch_size: int = 256,
    ) -> ThresholdStatistics:
        """Fit a Gaussian cosine-distance boundary from labeled known data only.

        Every label is checked against the current prototypes, preventing
        unknown samples from entering calibration by label. ``confidence`` is
        the normal-distribution quantile and ``scale`` is the paper's threshold
        multiplier.
        """

        if not self._prototypes:
            raise RuntimeError("fit base prototypes before fitting a threshold")
        source = _SignalSource(
            known_signals,
            name="threshold calibration signals",
        )
        labels = tuple(_canonical_emitter_id(label) for label in known_labels)
        if len(labels) != source.sample_count:
            raise ValueError(
                f"received {len(labels)} labels for "
                f"{source.sample_count} calibration samples"
            )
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
        batch_size = _positive_integer(batch_size, "batch_size")
        distance_batches: list[Tensor] = []
        for start in range(0, source.sample_count, batch_size):
            stop = min(start + batch_size, source.sample_count)
            embeddings = self.embed(source.take(range(start, stop)))
            distances, _ = self._nearest_distances(embeddings)
            distance_batches.append(
                distances.detach().cpu().to(dtype=torch.float64)
            )
        distances = torch.cat(distance_batches)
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

    def identify(
        self,
        signals: _SignalInput,
        *,
        batch_size: int = 256,
    ) -> Identification | tuple[Identification, ...]:
        """Identify known emitters and reject distant samples as unknown.

        A single ``[2, L]`` signal returns one :class:`Identification`; a
        ``[B, 2, L]`` batch returns a tuple in input order. Unknown samples use
        ``predicted_emitter=None`` while retaining their nearest known emitter.
        """

        if self._threshold_statistics is None:
            raise RuntimeError("fit a rejection threshold before identification")
        if not isinstance(signals, Tensor):
            source = _SignalSource(signals, name="identification signals")
            batch_size = _positive_integer(batch_size, "batch_size")
            streamed: list[Identification] = []
            for start in range(0, source.sample_count, batch_size):
                stop = min(start + batch_size, source.sample_count)
                identified = self.identify(source.take(range(start, stop)))
                streamed.extend(
                    identified if isinstance(identified, tuple) else (identified,)
                )
            return tuple(streamed)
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
            known = distance < threshold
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

    def cluster_unknown(
        self,
        unknown_embeddings: Tensor,
        *,
        known_embeddings: Tensor,
        known_labels: _EmitterLabels,
        unknown_cluster_count: int | None = None,
        min_unknown_clusters: int = 1,
        max_unknown_clusters: int = 8,
        max_iterations: int = 100,
        tolerance: float = 1e-5,
    ) -> UnknownClustering:
        """Cluster embeddings already rejected by :meth:`identify`.

        Labeled known embeddings initialize known centers and remain assigned
        to those centers. Novel centers are selected from rejected embeddings
        by seeded cosine k-means++. When the novel count is omitted, a bounded
        search of at most 32 candidates chooses the count with the best mean
        cosine-silhouette score; large searches score a deterministic bounded
        sample, and ties prefer fewer clusters. The operation neither predicts
        nor enrolls.
        """

        unknown = _validate_embedding_matrix(
            unknown_embeddings, "unknown_embeddings"
        )
        known = _validate_embedding_matrix(known_embeddings, "known_embeddings")
        if unknown.shape[1] != known.shape[1]:
            raise ValueError("known and unknown embeddings must have equal width")
        label_values = tuple(_canonical_emitter_id(label) for label in known_labels)
        if len(label_values) != known.shape[0]:
            raise ValueError(
                f"received {len(label_values)} known labels for "
                f"{known.shape[0]} embeddings"
            )
        max_iterations = _positive_integer(max_iterations, "max_iterations")
        tolerance = _nonnegative_finite(tolerance, "tolerance")

        known = _safe_normalize(known.detach().cpu(), dim=1)
        unknown = _safe_normalize(unknown.detach().cpu(), dim=1)
        estimated = unknown_cluster_count is None
        if estimated:
            min_unknown_clusters = _positive_integer(
                min_unknown_clusters, "min_unknown_clusters"
            )
            max_unknown_clusters = _positive_integer(
                max_unknown_clusters, "max_unknown_clusters"
            )
            if min_unknown_clusters > max_unknown_clusters:
                raise ValueError(
                    "min_unknown_clusters cannot exceed max_unknown_clusters"
                )
            if max_unknown_clusters > MAX_AUTOMATIC_UNKNOWN_CLUSTERS:
                raise ValueError(
                    "max_unknown_clusters must be at most "
                    f"{MAX_AUTOMATIC_UNKNOWN_CLUSTERS}"
                )
            if max_unknown_clusters > unknown.shape[0]:
                raise ValueError(
                    "max_unknown_clusters cannot exceed the rejected sample count"
                )
            unknown_cluster_count = _estimate_unknown_cluster_count(
                unknown,
                minimum=min_unknown_clusters,
                maximum=max_unknown_clusters,
                seed=_derived_seed(self._seed, 12),
                max_iterations=max_iterations,
                tolerance=tolerance,
            )
        else:
            unknown_cluster_count = _positive_integer(
                unknown_cluster_count, "unknown_cluster_count"
            )
            if unknown_cluster_count > unknown.shape[0]:
                raise ValueError(
                    "unknown_cluster_count cannot exceed the rejected sample count"
                )
        known_center_labels = tuple(dict.fromkeys(label_values))
        known_centers = torch.stack(
            [
                _normalized_mean(
                    known[
                        [
                            index
                            for index, label in enumerate(label_values)
                            if label == emitter_id
                        ]
                    ]
                )
                for emitter_id in known_center_labels
            ]
        )
        generator = torch.Generator(device="cpu").manual_seed(
            _derived_seed(self._seed, 11)
        )
        novel_centers = _cosine_kmeans_plus_plus(
            unknown,
            known_centers,
            unknown_cluster_count,
            generator=generator,
        )
        centers = torch.cat((known_centers, novel_centers), dim=0)
        known_indices = {
            emitter_id: index
            for index, emitter_id in enumerate(known_center_labels)
        }
        fixed_known_assignments = torch.tensor(
            [known_indices[label] for label in label_values], dtype=torch.long
        )
        previous_assignments: Tensor | None = None
        converged = False
        assignments = torch.empty(unknown.shape[0], dtype=torch.long)
        for iteration in range(1, max_iterations + 1):
            assignments = _nearest_center_assignments(unknown, centers)
            updated: list[Tensor] = []
            for center_index in range(centers.shape[0]):
                members: list[Tensor] = []
                if center_index < len(known_center_labels):
                    members.append(known[fixed_known_assignments == center_index])
                rejected_members = unknown[assignments == center_index]
                if rejected_members.numel():
                    members.append(rejected_members)
                populated = [member for member in members if member.numel()]
                updated.append(
                    _normalized_mean(torch.cat(populated, dim=0))
                    if populated
                    else centers[center_index]
                )
            next_centers = torch.stack(updated)
            center_shift = (1.0 - (centers * next_centers).sum(dim=1)).abs().max()
            if (
                previous_assignments is not None
                and torch.equal(assignments, previous_assignments)
                and float(center_shift) <= tolerance
            ):
                centers = next_centers
                converged = True
                break
            centers = next_centers
            previous_assignments = assignments.clone()

        final_assignments = _nearest_center_assignments(unknown, centers)
        if converged and not torch.equal(final_assignments, assignments):
            converged = False
        assignments = final_assignments
        return UnknownClustering(
            assignments=tuple(int(value) for value in assignments.tolist()),
            centers=centers.detach().clone(),
            known_center_labels=known_center_labels,
            unknown_cluster_count=unknown_cluster_count,
            iterations=iteration,
            converged=converged,
            estimated=estimated,
        )

    def _calibrate_new_prototype(self, prototype: Tensor) -> Tensor:
        references = torch.stack(tuple(self._prototypes.values()))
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

    def _calibrate_session_prototypes(
        self, prototypes: Mapping[Hashable, Tensor]
    ) -> dict[Hashable, Tensor]:
        """Apply OFSCIL's simultaneous new-to-new calibration stage."""

        if len(prototypes) < 2:
            return dict(prototypes)
        calibrated: dict[Hashable, Tensor] = {}
        for emitter_id, prototype in prototypes.items():
            references = torch.stack(
                [
                    other
                    for other_id, other in prototypes.items()
                    if other_id != emitter_id
                ]
            )
            similarities = references @ prototype
            weights = torch.softmax(
                self._calibration_temperature * similarities,
                dim=0,
            )
            correction = (weights[:, None] * references).sum(dim=0)
            calibrated[emitter_id] = _normalized_mean(
                (
                    (1.0 - self._calibration_strength) * prototype
                    + self._calibration_strength * correction
                ).unsqueeze(0)
            )
        return calibrated

    def _apply_learned_calibrator(
        self, prototypes: Mapping[Hashable, Tensor]
    ) -> dict[Hashable, Tensor]:
        """Contextualize one combined old/new set without updating weights."""

        if self._meta_calibrator is None or not self._meta_calibrator_trained:
            raise RuntimeError("learned meta-calibration is not trained")
        emitter_ids = tuple(prototypes)
        matrix = torch.stack(tuple(prototypes.values())).to(self._device)
        with torch.no_grad():
            calibrated = self._meta_calibrator(matrix).detach().cpu()
        if not torch.isfinite(calibrated).all().item():
            raise RuntimeError("learned meta-calibration produced non-finite prototypes")
        return {
            emitter_id: calibrated[index].clone()
            for index, emitter_id in enumerate(emitter_ids)
        }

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
        augmentation_selection: Tensor | None = None,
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
        if (
            augment
            and self._augmentation_mode == "noise_consistency"
            and self._augmentation_weight > 0.0
        ):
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
        elif (
            augment
            and self._augmentation_mode == "ofscil_class"
            and self._augmentation_weight > 0.0
        ):
            partner_indices, has_partner = _different_class_partners(targets)
            if augmentation_selection is None:
                augmentation_selection = torch.rand(
                    targets.shape[0], generator=noise_generator, device="cpu"
                ) < self._augmentation_probability
            selected = augmentation_selection.to(targets.device) & has_partner
            if selected.any().item():
                if standard_noise is None:
                    standard_noise = torch.randn(
                        signals.shape,
                        generator=noise_generator,
                        dtype=signals.dtype,
                        device="cpu",
                    )
                noise = standard_noise.to(device=signals.device, dtype=signals.dtype)
                source = signals[selected]
                partner = signals[partner_indices[selected]]
                augmented = self._augmentation_alpha * (
                    source + noise[selected] * math.sqrt(self._augmentation_noise_variance)
                ) + (1.0 - self._augmentation_alpha) * partner
                augmented_embeddings = self._encoder(augmented)
                augmented_targets = targets[selected]
                if self._augmentation_label_strategy == "source_b":
                    augmented_targets = targets[partner_indices[selected]]
                augmented_logits = self._cosine_scale * classifier.cosine_similarities(
                    augmented_embeddings
                )
                augmentation = F.cross_entropy(augmented_logits, augmented_targets)
            else:
                augmentation = embeddings.sum() * 0.0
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
        augmentation_selection: Tensor | None,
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
                selection = (
                    None
                    if augmentation_selection is None
                    else augmentation_selection[start:stop]
                )
                total, _, _, _ = self._training_objective(
                    signals[start:stop].to(self._device),
                    targets[start:stop].to(self._device),
                    classifier,
                    augment=self._augmentation_weight > 0.0,
                    standard_noise=noise,
                    augmentation_selection=selection,
                    objective_prototypes=objective_prototypes,
                )
                weighted_total += float(total.cpu()) * (stop - start)
        metric = weighted_total / signals.shape[0]
        if not np.isfinite(metric):
            raise RuntimeError("validation produced a non-finite loss")
        return metric

    def _validation_loss_source(
        self,
        source: _SignalSource,
        targets: Tensor,
        classifier: _CosineClassifier,
        *,
        objective_prototypes: Tensor | None,
        batch_size: int,
    ) -> float:
        self._encoder.eval()
        classifier.eval()
        weighted_total = 0.0
        validation_generator = torch.Generator(device="cpu").manual_seed(
            _derived_seed(self._seed, 2)
        )
        with torch.no_grad():
            for start in range(0, source.sample_count, batch_size):
                stop = min(start + batch_size, source.sample_count)
                total, _, _, _ = self._training_objective(
                    source.take(range(start, stop)).to(self._device),
                    targets[start:stop].to(self._device),
                    classifier,
                    augment=self._augmentation_weight > 0.0,
                    noise_generator=validation_generator,
                    objective_prototypes=objective_prototypes,
                )
                weighted_total += float(total.cpu()) * (stop - start)
        metric = weighted_total / source.sample_count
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

    def _batched_embeddings_source(
        self,
        source: _SignalSource,
        *,
        batch_size: int,
    ) -> Tensor:
        """Embed an indexed source while retaining only compact embeddings."""

        was_training = self._encoder.training
        self._encoder.eval()
        embeddings: list[Tensor] = []
        try:
            with torch.no_grad():
                for start in range(0, source.sample_count, batch_size):
                    stop = min(start + batch_size, source.sample_count)
                    embeddings.append(
                        self._encoder(
                            source.take(range(start, stop)).to(self._device)
                        )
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

    def _training_prototypes_source(
        self,
        source: _SignalSource,
        targets: Tensor,
        *,
        batch_size: int,
        class_count: int,
    ) -> Tensor:
        """Compute detached global class means from bounded signal batches."""

        self._encoder.eval()
        sums = torch.zeros(
            class_count,
            _EMBEDDING_DIM,
            dtype=torch.float32,
            device="cpu",
        )
        counts = torch.zeros(class_count, 1, dtype=torch.float32, device="cpu")
        with torch.no_grad():
            for start in range(0, source.sample_count, batch_size):
                stop = min(start + batch_size, source.sample_count)
                batch_targets = targets[start:stop].cpu()
                embeddings = (
                    self._encoder(
                        source.take(range(start, stop)).to(self._device)
                    )
                    .detach()
                    .cpu()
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


class _SignalSource:
    """Uniform bounded indexing over an in-memory tensor or lazy dataset."""

    def __init__(self, signals: _SignalInput, *, name: str) -> None:
        self._name = name
        self._tensor: Tensor | None = None
        self._dataset: torch.utils.data.Dataset[Tensor] | None = None
        if isinstance(signals, Tensor):
            batch, _ = _validate_signals(signals)
            self._tensor = batch
            self.sample_count = int(batch.shape[0])
        elif isinstance(signals, torch.utils.data.Dataset):
            self._dataset = signals
            self.sample_count = len(signals)
            if self.sample_count <= 0:
                raise ValueError(f"{name} must contain at least one sample")
        else:
            raise TypeError(
                f"{name} must be a torch.Tensor or indexable torch Dataset"
            )

    def take(self, indices: Iterable[int] | Tensor) -> Tensor:
        if isinstance(indices, Tensor):
            index_values = tuple(int(index) for index in indices.tolist())
        else:
            index_values = tuple(int(index) for index in indices)
        if not index_values:
            raise ValueError(f"{self._name} batch cannot be empty")
        if any(
            index < 0 or index >= self.sample_count for index in index_values
        ):
            raise IndexError(f"{self._name} batch index is out of range")
        if self._tensor is not None:
            return self._tensor[torch.tensor(index_values, dtype=torch.long)]
        assert self._dataset is not None
        samples: list[Tensor] = []
        for index in index_values:
            sample, was_single = _validate_signals(self._dataset[index])
            if not was_single:
                raise ValueError(
                    f"{self._name} dataset items must have shape [2, L]"
                )
            samples.append(sample[0])
        try:
            return torch.stack(samples)
        except RuntimeError as error:
            raise ValueError(
                f"{self._name} dataset items must have a consistent shape"
            ) from error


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


def _validate_embedding_matrix(embeddings: Tensor, name: str) -> Tensor:
    if not isinstance(embeddings, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if embeddings.dtype is not torch.float32:
        raise ValueError(f"{name} must have dtype torch.float32")
    if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError(f"{name} must have shape [N, D] with N and D positive")
    if not torch.isfinite(embeddings).all().item():
        raise ValueError(f"{name} must contain only finite values")
    return embeddings


def _episode_emitters(episode: object, field: str) -> tuple[Hashable, ...]:
    try:
        values = tuple(getattr(episode, field))
    except (AttributeError, TypeError) as error:
        raise TypeError(f"meta episode {field} must be an iterable") from error
    if not values:
        raise ValueError(f"meta episode {field} cannot be empty")
    canonical = tuple(_canonical_emitter_id(value) for value in values)
    if len(canonical) != len(set(canonical)):
        raise ValueError(f"meta episode {field} must contain unique emitters")
    return canonical


def _episode_samples(
    episode: object,
    field: str,
    labels: tuple[Hashable, ...],
    sample_count: int,
) -> tuple[tuple[int, Hashable], ...]:
    try:
        values = tuple(getattr(episode, field))
    except (AttributeError, TypeError) as error:
        raise TypeError(f"meta episode {field} must be an iterable") from error
    if not values:
        raise ValueError(f"meta episode {field} cannot be empty")
    validated: list[tuple[int, Hashable]] = []
    for value in values:
        if not isinstance(value, tuple) or len(value) != 2:
            raise TypeError(f"meta episode {field} entries must be (index, emitter_id)")
        index, emitter_id = value
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"meta episode {field} indices must be integers")
        if index < 0 or index >= sample_count:
            raise ValueError(f"meta episode {field} index {index} is out of range")
        emitter_id = _canonical_emitter_id(emitter_id)
        if labels[index] != emitter_id:
            raise ValueError(
                f"meta episode {field} label does not match base-training sample"
            )
        validated.append((index, emitter_id))
    return tuple(validated)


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


def _prepare_validation_source(
    signals: _SignalInput | None,
    labels: _EmitterLabels | None,
    emitter_ids: tuple[Hashable, ...],
) -> tuple[_SignalSource, Tensor] | None:
    if signals is None and labels is None:
        return None
    if signals is None or labels is None:
        raise ValueError(
            "validation_signals and validation_labels must be supplied together"
        )
    source = _SignalSource(signals, name="validation signals")
    if source.sample_count == 1:
        raise ValueError("validation requires a batch of signals")
    values = tuple(_canonical_emitter_id(value) for value in labels)
    if len(values) != source.sample_count:
        raise ValueError(
            f"received {len(values)} validation labels for "
            f"{source.sample_count} samples"
        )
    by_id = {emitter_id: index for index, emitter_id in enumerate(emitter_ids)}
    unknown = tuple(dict.fromkeys(value for value in values if value not in by_id))
    if unknown:
        raise ValueError(
            f"validation labels contain emitters absent from base training: {unknown!r}"
        )
    return source, torch.tensor(
        [by_id[value] for value in values], dtype=torch.long
    )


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


def _prototype_separation_loss(prototypes: Tensor) -> Tensor:
    """Mean squared off-diagonal similarity; diagonal terms never contribute."""

    if prototypes.shape[0] < 2:
        return prototypes.sum() * 0.0
    normalized = _safe_normalize(prototypes, dim=1)
    gram = normalized @ normalized.transpose(0, 1)
    off_diagonal = ~torch.eye(
        gram.shape[0], dtype=torch.bool, device=gram.device
    )
    return gram[off_diagonal].square().mean()


def _different_class_partners(targets: Tensor) -> tuple[Tensor, Tensor]:
    """Choose a stable cross-class partner for each item in a training batch."""

    different = targets[:, None] != targets[None, :]
    has_partner = different.any(dim=1)
    partners = different.to(dtype=torch.int64).argmax(dim=1)
    return partners, has_partner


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
    if torch.isfinite(norm).item() and float(norm.detach()) > 1e-12:
        return center / norm
    medoid_index = _cosine_medoid_index(vectors)
    return _safe_normalize(vectors[medoid_index], dim=0)


def _cosine_medoid_index(vectors: Tensor) -> Tensor:
    if vectors.shape[0] <= _CLUSTER_SIMILARITY_CHUNK_SIZE:
        similarities = vectors @ vectors.transpose(0, 1)
        return similarities.mean(dim=1).argmax()

    similarity_sums = torch.zeros(
        vectors.shape[0], dtype=vectors.dtype, device=vectors.device
    )
    for row_start in range(
        0, vectors.shape[0], _CLUSTER_SIMILARITY_CHUNK_SIZE
    ):
        row_stop = min(
            row_start + _CLUSTER_SIMILARITY_CHUNK_SIZE, vectors.shape[0]
        )
        row_sums = similarity_sums[row_start:row_stop]
        for column_start in range(
            0, vectors.shape[0], _CLUSTER_SIMILARITY_CHUNK_SIZE
        ):
            column_stop = min(
                column_start + _CLUSTER_SIMILARITY_CHUNK_SIZE,
                vectors.shape[0],
            )
            row_sums += (
                vectors[row_start:row_stop]
                @ vectors[column_start:column_stop].transpose(0, 1)
            ).sum(dim=1)
    return similarity_sums.argmax()


def _cosine_kmeans_plus_plus(
    samples: Tensor,
    existing_centers: Tensor,
    count: int,
    *,
    generator: torch.Generator,
) -> Tensor:
    """Select novel centers with cosine-distance-squared k-means++ weights."""

    centers = [center for center in existing_centers]
    if (
        samples.shape[0] <= _CLUSTER_SIMILARITY_CHUNK_SIZE
        and len(centers) + count <= _CLUSTER_SIMILARITY_CHUNK_SIZE
    ):
        return _dense_cosine_kmeans_plus_plus(
            samples, centers, count, generator=generator
        )

    selected = torch.zeros(samples.shape[0], dtype=torch.bool)
    novel: list[Tensor] = []
    if not centers:
        sample_index = int(
            torch.randint(samples.shape[0], (1,), generator=generator).item()
        )
        selected[sample_index] = True
        center = samples[sample_index]
        novel.append(center)
        centers.append(center)
    nearest = (
        1.0
        - _nearest_center_similarities(samples, torch.stack(centers))[0]
    ).clamp(0.0, 2.0)
    for _ in range(count):
        if len(novel) == count:
            break
        weights = nearest.square().masked_fill(selected, 0.0)
        if float(weights.sum()) <= 0.0:
            available = (~selected).nonzero(as_tuple=False).flatten()
            sample_index = int(available[0])
        else:
            sample_index = int(torch.multinomial(weights, 1, generator=generator))
        selected[sample_index] = True
        center = samples[sample_index]
        novel.append(center)
        centers.append(center)
        distances = (1.0 - samples @ center).clamp(0.0, 2.0)
        nearest = torch.minimum(nearest, distances)
    return torch.stack(novel)


def _dense_cosine_kmeans_plus_plus(
    samples: Tensor,
    centers: list[Tensor],
    count: int,
    *,
    generator: torch.Generator,
) -> Tensor:
    """Preserve the original dense path for small clustering inputs."""

    selected = torch.zeros(samples.shape[0], dtype=torch.bool)
    novel: list[Tensor] = []
    if not centers:
        sample_index = int(
            torch.randint(samples.shape[0], (1,), generator=generator).item()
        )
        selected[sample_index] = True
        center = samples[sample_index]
        novel.append(center)
        centers.append(center)
    for _ in range(count):
        if len(novel) == count:
            break
        center_matrix = torch.stack(centers)
        distances = (1.0 - samples @ center_matrix.transpose(0, 1)).clamp(0.0, 2.0)
        nearest = distances.min(dim=1).values
        weights = nearest.square().masked_fill(selected, 0.0)
        if float(weights.sum()) <= 0.0:
            available = (~selected).nonzero(as_tuple=False).flatten()
            sample_index = int(available[0])
        else:
            sample_index = int(torch.multinomial(weights, 1, generator=generator))
        selected[sample_index] = True
        center = samples[sample_index]
        novel.append(center)
        centers.append(center)
    return torch.stack(novel)


def _nearest_center_assignments(samples: Tensor, centers: Tensor) -> Tensor:
    return _nearest_center_similarities(samples, centers)[1]


def _nearest_center_similarities(
    samples: Tensor, centers: Tensor
) -> tuple[Tensor, Tensor]:
    """Return exact nearest-center values without an unbounded dense matrix."""

    if (
        samples.shape[0] <= _CLUSTER_SIMILARITY_CHUNK_SIZE
        and centers.shape[0] <= _CLUSTER_SIMILARITY_CHUNK_SIZE
    ):
        return (samples @ centers.transpose(0, 1)).max(dim=1)

    best_values = torch.full(
        (samples.shape[0],),
        -math.inf,
        dtype=samples.dtype,
        device=samples.device,
    )
    best_indices = torch.zeros(
        samples.shape[0], dtype=torch.long, device=samples.device
    )
    for sample_start in range(
        0, samples.shape[0], _CLUSTER_SIMILARITY_CHUNK_SIZE
    ):
        sample_stop = min(
            sample_start + _CLUSTER_SIMILARITY_CHUNK_SIZE, samples.shape[0]
        )
        sample_chunk = samples[sample_start:sample_stop]
        chunk_values = best_values[sample_start:sample_stop]
        chunk_indices = best_indices[sample_start:sample_stop]
        for center_start in range(
            0, centers.shape[0], _CLUSTER_SIMILARITY_CHUNK_SIZE
        ):
            center_stop = min(
                center_start + _CLUSTER_SIMILARITY_CHUNK_SIZE,
                centers.shape[0],
            )
            similarities = (
                sample_chunk @ centers[center_start:center_stop].transpose(0, 1)
            )
            candidate_values, candidate_indices = similarities.max(dim=1)
            better = candidate_values > chunk_values
            chunk_values = torch.where(better, candidate_values, chunk_values)
            chunk_indices = torch.where(
                better, candidate_indices + center_start, chunk_indices
            )
        best_values[sample_start:sample_stop] = chunk_values
        best_indices[sample_start:sample_stop] = chunk_indices
    return best_values, best_indices


def _estimate_unknown_cluster_count(
    samples: Tensor,
    *,
    minimum: int,
    maximum: int,
    seed: int,
    max_iterations: int,
    tolerance: float,
) -> int:
    """Bounded deterministic search by mean cosine silhouette."""

    best_count = minimum
    best_score = -math.inf
    silhouette_indices: Tensor | None = None
    silhouette_samples = samples
    if samples.shape[0] > _MAX_SILHOUETTE_SAMPLES:
        generator = torch.Generator(device="cpu").manual_seed(
            _derived_seed(seed, 0)
        )
        silhouette_indices = torch.randperm(
            samples.shape[0], generator=generator
        )[:_MAX_SILHOUETTE_SAMPLES]
        silhouette_samples = samples[silhouette_indices]
    pairwise_distances = (
        1.0 - silhouette_samples @ silhouette_samples.transpose(0, 1)
    ).clamp(0.0, 2.0)
    for count in range(minimum, maximum + 1):
        generator = torch.Generator(device="cpu").manual_seed(
            _derived_seed(seed, count)
        )
        centers = _cosine_kmeans_plus_plus(
            samples,
            torch.empty(0, samples.shape[1], dtype=samples.dtype),
            count,
            generator=generator,
        )
        previous: Tensor | None = None
        assignments = torch.empty(samples.shape[0], dtype=torch.long)
        for _ in range(max_iterations):
            assignments = _nearest_center_assignments(samples, centers)
            updated = torch.stack(
                [
                    _normalized_mean(samples[assignments == index])
                    if (assignments == index).any().item()
                    else centers[index]
                    for index in range(count)
                ]
            )
            shift = (1.0 - (centers * updated).sum(dim=1)).abs().max()
            if (
                previous is not None
                and torch.equal(assignments, previous)
                and float(shift) <= tolerance
            ):
                centers = updated
                break
            centers = updated
            previous = assignments.clone()
        silhouette_assignments = (
            assignments
            if silhouette_indices is None
            else assignments[silhouette_indices]
        )
        score = _mean_cosine_silhouette(
            pairwise_distances, silhouette_assignments, count
        )
        if score > best_score + 1e-12:
            best_score = score
            best_count = count
    return best_count


def _mean_cosine_silhouette(
    pairwise_distances: Tensor, assignments: Tensor, cluster_count: int
) -> float:
    if cluster_count < 2:
        return -1.0
    scores: list[Tensor] = []
    for sample_index, assignment in enumerate(assignments):
        own = assignments == assignment
        own[sample_index] = False
        if not own.any().item():
            scores.append(pairwise_distances.new_zeros(()))
            continue
        intra = pairwise_distances[sample_index, own].mean()
        other_means = [
            pairwise_distances[sample_index, assignments == other].mean()
            for other in range(cluster_count)
            if other != int(assignment) and (assignments == other).any().item()
        ]
        if not other_means:
            scores.append(pairwise_distances.new_zeros(()))
            continue
        nearest_other = torch.stack(other_means).min()
        denominator = torch.maximum(intra, nearest_other).clamp_min(1e-12)
        scores.append((nearest_other - intra) / denominator)
    return float(torch.stack(scores).mean())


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


def _choice(value: object, name: str, choices: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {sorted(choices)!r}")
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
