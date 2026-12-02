"""Settings shared by the Transformers DETR workers."""

import math
from dataclasses import asdict, dataclass
from typing import Any

from wvision.adapters.shared.devices import canonical_device, validate_devices, validate_precision
from wvision.core.config import reject_unknown


@dataclass(frozen=True)
class DetrTrainingConfig:
    schema_version: int = 1
    learning: str = "supervised"
    max_iters: int = 1000
    imgsz: int = 640
    batch: int = 2
    seed: int = 0
    device: str = "cpu"
    precision: str = "fp32"
    devices: list[int] | None = None
    checkpoint_interval: int = 100
    lr: float = 0.0001
    initialization: str = "local_backbone"
    freeze_backbone: bool = True

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("DETR schema_version must be 1")
        if self.learning != "supervised":
            raise ValueError("DETR supports downstream supervised detection")
        for key in ("max_iters", "imgsz", "batch"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if self.imgsz < 64 or self.imgsz % 32:
            raise ValueError("imgsz must be at least 64 and divisible by 32")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        object.__setattr__(self, "device", canonical_device(self.device))
        validate_precision(self.precision, self.device, ("fp32", "bf16"))
        validate_devices(self.devices, self.device)
        if type(self.checkpoint_interval) is not int or self.checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be a positive integer")
        if type(self.lr) not in (int, float) or not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if self.initialization not in ("local_backbone", "random"):
            raise ValueError("initialization must be local_backbone or explicit random")
        if type(self.freeze_backbone) is not bool:
            raise ValueError("freeze_backbone must be a boolean")

    @classmethod
    def resolve(cls, values: dict[str, Any]) -> "DetrTrainingConfig":
        reject_unknown(values, set(cls.__dataclass_fields__), "DETR configuration")
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
