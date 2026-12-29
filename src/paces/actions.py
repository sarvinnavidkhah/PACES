"""Discrete PACES action space and execution plan contracts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Action:
    mode: str  # "cloud", "edge", "split"
    cut: int = 0
    prefill_codec: str = "fp16"
    decode_codec: str = "fp16"

    def __post_init__(self) -> None:
        if self.mode not in ("cloud", "edge", "split"):
            raise ValueError(f"Unsupported action mode: {self.mode!r}")
        if self.mode == "split" and self.cut <= 0:
            raise ValueError("split cut must be positive (1 <= k < L)")
        if self.mode != "split" and self.cut != 0:
            raise ValueError("non-split mode must have cut == 0")
        if self.prefill_codec not in ("fp16", "int8", "int4"):
            raise ValueError(f"Unsupported prefill_codec: {self.prefill_codec!r}")
        if self.decode_codec not in ("fp16", "int8", "int4"):
            raise ValueError(f"Unsupported decode_codec: {self.decode_codec!r}")

    def label(self) -> str:
        return self.mode if self.mode != "split" else f"split:k{self.cut}:{self.prefill_codec}:{self.decode_codec}"


@dataclass(frozen=True)
class ExecutionPlan:
    """Validated action returned by a scheduler to the runtime or simulator."""
    mode: str
    cut: int
    prefill_codec: str
    decode_codec: str
    fallback: str = "cloud"
    profile_id: str = ""
    quality_gate_version: str = "unvalidated"
    controller_overhead_ms: float = 0.0
    used_fallback: bool = False
    fallback_reason: str = ""

    @classmethod
    def from_action(
        cls,
        action: Action,
        *,
        profile_id: str = "",
        quality_gate_version: str = "unvalidated",
        controller_overhead_ms: float = 0.0,
        used_fallback: bool = False,
        fallback_reason: str = "",
    ) -> "ExecutionPlan":
        return cls(
            mode=action.mode,
            cut=action.cut,
            prefill_codec=action.prefill_codec,
            decode_codec=action.decode_codec,
            profile_id=profile_id,
            quality_gate_version=quality_gate_version,
            controller_overhead_ms=controller_overhead_ms,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
        )

    def to_action(self) -> Action:
        return Action(self.mode, self.cut, self.prefill_codec, self.decode_codec)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_actions(cuts, codecs=("fp16", "int8", "int4"), num_layers: int | None = None) -> list[Action]:
    """Enumerate discrete action set A = {cloud, edge} U {(k, q_p, q_d)} (Eq. 21)."""
    actions = [Action("cloud"), Action("edge")]
    for k in sorted(set(int(x) for x in cuts)):
        if k <= 0:
            raise ValueError("split cut must be positive")
        if num_layers is not None and k >= num_layers:
            raise ValueError(f"split cut {k} must be < L={num_layers}")
        for p in codecs:
            for d in codecs:
                actions.append(Action("split", k, p, d))
    return actions


def feasibility_mask(actions, available_edge_mb, available_cloud_mb, quality_valid=None, margin_mb=0):
    """Refuse uncalibrated memory bounds; callers must use ProfileStore.feasible_mask."""
    raise RuntimeError("Use ProfileStore.feasible_mask: resource bounds must originate from measured profiles")
