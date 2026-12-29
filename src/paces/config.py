"""Typed configuration schema, validation, and canonical SHA-256 hashing for PACES."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any
import yaml


@dataclass(frozen=True)
class ModelConfig:
    smoke_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    primary_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    transformers_version: str = "4.51.3"
    revision: str = "main"
    tokenizer_revision: str = "main"
    torch_dtype: str = "float32"
    attention_backend: str = "eager"

    def validate(self) -> None:
        if not self.smoke_id or not self.primary_id:
            raise ValueError("Model IDs must be non-empty")
        if self.torch_dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError(f"Unsupported torch_dtype: {self.torch_dtype}")
        if self.attention_backend not in ("eager", "sdpa"):
            raise ValueError(f"Unsupported attention_backend: {self.attention_backend}")


@dataclass(frozen=True)
class ExecutionConfig:
    edge_backend: str = "cpu"
    cloud_backend: str = "cuda:0"
    cut_candidates: tuple[int, ...] = (4, 8, 12, 16, 20, 24)
    active_cut: int = 4
    allow_mid_request_migration: bool = False
    local_kv_cache: bool = True
    cloud_fallback: bool = True
    token_batch_size: int = 1

    def validate(self) -> None:
        if any(k <= 0 for k in self.cut_candidates):
            raise ValueError("All cut_candidates must be positive integers (1 <= k < L)")
        if self.active_cut <= 0:
            raise ValueError("active_cut must be positive")
        if self.token_batch_size != 1:
            raise ValueError("Current split runtime supports token_batch_size == 1")
        if self.allow_mid_request_migration:
            raise ValueError("Mid-request KV migration is disabled by Assumption A2/A3")


@dataclass(frozen=True)
class NetworkConfig:
    bandwidth_mbps: tuple[float, ...] = (5.0, 20.0, 50.0, 100.0)
    rtt_ms: tuple[float, ...] = (10.0, 40.0, 100.0)
    jitter_ms: tuple[float, ...] = (0.0, 5.0)
    drop_probability: float = 0.0
    charge_one_rtt_per_split_transaction: bool = True
    count_actual_serialized_bytes: bool = True
    account_cloud_prompt_upload: bool = False

    def validate(self) -> None:
        if not self.bandwidth_mbps or any(b <= 0 for b in self.bandwidth_mbps):
            raise ValueError("bandwidth_mbps values must be > 0")
        if not self.rtt_ms or any(r < 0 for r in self.rtt_ms):
            raise ValueError("rtt_ms values must be >= 0")
        if any(j < 0 for j in self.jitter_ms):
            raise ValueError("jitter_ms values must be >= 0")
        if not 0.0 <= self.drop_probability < 1.0:
            raise ValueError("drop_probability must be in [0, 1)")
        if not self.charge_one_rtt_per_split_transaction:
            raise ValueError("Math contract requires charging exactly one RTT per split transaction")
        if not self.count_actual_serialized_bytes:
            raise ValueError("Math contract requires counting actual serialized bytes")


@dataclass(frozen=True)
class CodecConfig:
    options: tuple[str, ...] = ("fp16", "int8", "int4")
    group_size: int = 64

    def validate(self) -> None:
        allowed = {"fp16", "int8", "int4"}
        if not self.options or any(o not in allowed for o in self.options):
            raise ValueError(f"Unsupported codec option in {self.options}")
        if self.group_size <= 0:
            raise ValueError("group_size must be positive")


@dataclass(frozen=True)
class QualityConfig:
    max_relative_ppl_increase: float = 0.02
    max_absolute_boolq_drop: float = 0.01
    max_absolute_arc_drop: float = 0.01

    def validate(self) -> None:
        if self.max_relative_ppl_increase < 0:
            raise ValueError("max_relative_ppl_increase must be >= 0")
        if self.max_absolute_boolq_drop < 0 or self.max_absolute_arc_drop < 0:
            raise ValueError("Accuracy drop tolerances must be >= 0")


@dataclass(frozen=True)
class WorkloadConfig:
    prompt_tokens: tuple[int, ...] = (128, 512, 2048)
    generation_tokens: tuple[int, ...] = (32, 128)
    requests_per_cell: int = 20
    trace_seeds: tuple[int, ...] = (17, 29, 43)

    def validate(self) -> None:
        if any(p <= 0 for p in self.prompt_tokens):
            raise ValueError("prompt_tokens must be positive")
        if any(g <= 0 for g in self.generation_tokens):
            raise ValueError("generation_tokens must be positive")
        if self.requests_per_cell <= 0:
            raise ValueError("requests_per_cell must be positive")
        if not self.trace_seeds:
            raise ValueError("trace_seeds must be non-empty")


@dataclass(frozen=True)
class SLOConfig:
    ttft_ms: float = 2000.0
    tpot_ms: float = 150.0
    e2e_ms: float = 15000.0

    def validate(self) -> None:
        if self.ttft_ms <= 0 or self.tpot_ms <= 0 or self.e2e_ms <= 0:
            raise ValueError("SLO thresholds must be positive")

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.ttft_ms, self.tpot_ms, self.e2e_ms)


@dataclass(frozen=True)
class RLConfig:
    algorithm: str = "MaskablePPO"
    learning_rate: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    n_steps: int = 128
    batch_size: int = 64
    total_timesteps_pilot: int = 10000
    total_timesteps_candidate: int = 200000
    training_seeds: tuple[int, ...] = (17, 29, 43)
    lambda_step: float = 0.01
    constraint_budgets: tuple[float, float, float] = (0.05, 0.05, 0.05)
    objective_weights: tuple[float, float, float] = (1.0, 0.25, 0.02)
    normalizers: tuple[float, float, float] = (15000.0, 1e7, 1.0)
    initial_duals: tuple[float, float, float] = (0.5, 0.5, 0.5)

    def validate(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")
        if self.n_steps <= 0 or self.batch_size <= 0:
            raise ValueError("n_steps and batch_size must be positive")
        if self.lambda_step < 0:
            raise ValueError("lambda_step must be >= 0")
        if len(self.constraint_budgets) != 3 or any(not 0.0 <= b <= 1.0 for b in self.constraint_budgets):
            raise ValueError("constraint_budgets must be 3 probabilities in [0, 1]")
        if len(self.objective_weights) != 3 or any(w < 0 for w in self.objective_weights):
            raise ValueError("objective_weights must be 3 non-negative floats")
        if len(self.normalizers) != 3 or any(n <= 0 for n in self.normalizers):
            raise ValueError("normalizers (T0, B0, C0) must be 3 positive floats")
        if len(self.initial_duals) != 3 or any(d < 0 for d in self.initial_duals):
            raise ValueError("initial_duals must be 3 non-negative floats")


@dataclass(frozen=True)
class ExperimentConfig:
    project_name: str = "PACES"
    research_status: str = "pre_experiment"
    seed_list: tuple[int, ...] = (17, 29, 43)
    model: ModelConfig = field(default_factory=ModelConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    codec: CodecConfig = field(default_factory=CodecConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    slo: SLOConfig = field(default_factory=SLOConfig)
    rl: RLConfig = field(default_factory=RLConfig)

    def validate(self) -> None:
        if not self.seed_list:
            raise ValueError("seed_list must be non-empty")
        self.model.validate()
        self.execution.validate()
        self.network.validate()
        self.codec.validate()
        self.quality.validate()
        self.workload.validate()
        self.slo.validate()
        self.rl.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def _to_tuple(val: Any, cast: Any) -> tuple:
    return tuple(cast(x) for x in val)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML or JSON file."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {p}")

    model_d = dict(raw.get("model", {}))
    exec_d = dict(raw.get("execution", {}))
    if "cut_candidates" in exec_d:
        exec_d["cut_candidates"] = _to_tuple(exec_d["cut_candidates"], int)

    net_d = dict(raw.get("network", {}))
    for k in ("bandwidth_mbps", "rtt_ms", "jitter_ms"):
        if k in net_d:
            net_d[k] = _to_tuple(net_d[k], float)

    codec_d = dict(raw.get("codec", {}))
    if "options" in codec_d:
        codec_d["options"] = _to_tuple(codec_d["options"], str)

    qual_d = dict(raw.get("quality", {}))

    work_d = dict(raw.get("workload", {}))
    for k in ("prompt_tokens", "generation_tokens", "trace_seeds"):
        if k in work_d:
            work_d[k] = _to_tuple(work_d[k], int)

    slo_d = dict(raw.get("slo", {}))

    rl_d = dict(raw.get("rl", {}))
    if "training_seeds" in rl_d:
        rl_d["training_seeds"] = _to_tuple(rl_d["training_seeds"], int)
    for k in ("constraint_budgets", "objective_weights", "normalizers", "initial_duals"):
        if k in rl_d:
            rl_d[k] = _to_tuple(rl_d[k], float)

    cfg = ExperimentConfig(
        project_name=str(raw.get("project_name", "PACES")),
        research_status=str(raw.get("research_status", "pre_experiment")),
        seed_list=_to_tuple(raw.get("seed_list", (17, 29, 43)), int),
        model=ModelConfig(**model_d),
        execution=ExecutionConfig(**exec_d),
        network=NetworkConfig(**net_d),
        codec=CodecConfig(**codec_d),
        quality=QualityConfig(**qual_d),
        workload=WorkloadConfig(**work_d),
        slo=SLOConfig(**slo_d),
        rl=RLConfig(**rl_d),
    )
    cfg.validate()
    return cfg
