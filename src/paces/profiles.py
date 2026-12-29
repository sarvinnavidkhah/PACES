"""Immutable calibration profile store, leakage-proof RequestObservation, and trace IO.

Never silently substitute synthetic data for measurements or interpolate missing buckets.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from .actions import Action
from .network import LinkCondition


@dataclass(frozen=True)
class ProfileRow:
    mode: str
    cut: int
    prefill_codec: str
    decode_codec: str
    prompt_tokens: int
    generated_tokens: int
    ttft_compute_ms: float
    decode_compute_ms_per_token: float | None
    prefill_payload_bytes: int
    decode_payload_bytes_per_token: int
    edge_used_mb: float
    cloud_used_mb: float
    valid_quality: bool
    measured: bool
    codec_encode_ms: float = 0.0
    codec_decode_ms: float = 0.0
    staging_ms: float = 0.0
    reconfiguration_ms: float = 0.0
    gpu_reserved_mb: float = 0.0
    raw_ttft_samples_ms: tuple[float, ...] = ()
    raw_decode_samples_ms: tuple[float, ...] = ()

    def action(self) -> Action:
        return Action(self.mode, self.cut, self.prefill_codec, self.decode_codec)


class ProfileStore:
    """Immutable measured-profile lookup table keyed by exact (action, prompt, generation)."""

    def __init__(self, source: str | Path | dict[str, Any], allow_synthetic: bool = False):
        d = json.loads(Path(source).read_text(encoding="utf-8")) if isinstance(source, (str, Path)) else source
        self.schema_version = str(d.get("schema_version", "paces.profile.v1"))
        self.provenance = str(d.get("provenance", "UNSPECIFIED"))
        if self.provenance.startswith("SYNTHETIC") and not allow_synthetic:
            raise ValueError("Synthetic toy profiles cannot be loaded without explicit allow_synthetic=True")
        self.profile_id = str(d.get("profile_id", f"{d['model_id']}:{d.get('model_revision', 'unpinned')}"))
        self.model_id = str(d["model_id"])
        self.model_revision = str(d.get("model_revision", "unpinned"))
        self.tokenizer_revision = str(d.get("tokenizer_revision", "unpinned"))
        self.model_dtype = str(d.get("model_dtype", "float32"))
        self.hidden_size = int(d["hidden_size"])
        self.model_layers = int(d["model_layers"])
        self.edge_mem_mb = float(d["edge_mem_mb"])
        self.cloud_mem_mb = float(d["cloud_mem_mb"])
        self.hardware = d.get("hardware", {})
        self.source_sha256 = str(d.get("source_sha256", ""))
        self.quality_gate_version = str(d.get("quality_gate_version", "unfrozen"))

        parsed_rows: list[ProfileRow] = []
        for raw_row in d["rows"]:
            row_d = dict(raw_row)
            if "raw_ttft_samples_ms" in row_d and isinstance(row_d["raw_ttft_samples_ms"], list):
                row_d["raw_ttft_samples_ms"] = tuple(float(v) for v in row_d["raw_ttft_samples_ms"])
            if "raw_decode_samples_ms" in row_d and isinstance(row_d["raw_decode_samples_ms"], list):
                row_d["raw_decode_samples_ms"] = tuple(float(v) for v in row_d["raw_decode_samples_ms"])
            parsed_rows.append(ProfileRow(**row_d))
        self.rows = parsed_rows
        if not self.rows:
            raise ValueError("empty profiles")

        # Fast exact lookup index (never interpolates missing buckets).
        self._index: dict[tuple[Action, int, int], ProfileRow] = {}
        for r in self.rows:
            key = (r.action(), int(r.prompt_tokens), int(r.generated_tokens))
            if key in self._index:
                raise ValueError(f"ambiguous duplicate measured profile for {key}")
            self._index[key] = r

    def buckets(self) -> list[tuple[int, int]]:
        return sorted({(r.prompt_tokens, r.generated_tokens) for r in self.rows})

    def candidates(self, prompt_tokens: int, generated_tokens: int) -> list[ProfileRow]:
        return [r for r in self.rows if r.prompt_tokens == prompt_tokens and r.generated_tokens == generated_tokens]

    def get(self, action: Action, prompt_tokens: int, generated_tokens: int) -> ProfileRow | None:
        return self._index.get((action, int(prompt_tokens), int(generated_tokens)))

    def memory_feasible(
        self,
        row: ProfileRow | None,
        edge_free_mb: float | None = None,
        cloud_free_mb: float | None = None,
        margin_mb: float = 0.0,
    ) -> bool:
        if row is None:
            return False
        e = self.edge_mem_mb if edge_free_mb is None else float(edge_free_mb)
        c = self.cloud_mem_mb if cloud_free_mb is None else float(cloud_free_mb)
        return (row.edge_used_mb + margin_mb) <= e and (row.cloud_used_mb + margin_mb) <= c

    def valid(
        self,
        row: ProfileRow | None,
        edge_free_mb: float | None = None,
        cloud_free_mb: float | None = None,
        *,
        enforce_quality: bool = True,
        enforce_memory: bool = True,
        margin_mb: float = 0.0,
    ) -> bool:
        if row is None:
            return False
        if enforce_quality and not row.valid_quality:
            return False
        if enforce_memory and not self.memory_feasible(row, edge_free_mb, cloud_free_mb, margin_mb=margin_mb):
            return False
        return True

    def actions(self) -> list[Action]:
        return sorted(set(r.action() for r in self.rows), key=lambda a: (a.mode, a.cut, a.prefill_codec, a.decode_codec))

    def feasible_mask(
        self,
        actions: list[Action],
        prompt: int,
        generation: int,
        edge_free_mb: float | None = None,
        cloud_free_mb: float | None = None,
        *,
        enforce_quality: bool = True,
        enforce_memory: bool = True,
        margin_mb: float = 0.0,
    ) -> list[bool]:
        return [
            bool(
                self.valid(
                    self.get(a, prompt, generation),
                    edge_free_mb,
                    cloud_free_mb,
                    enforce_quality=enforce_quality,
                    enforce_memory=enforce_memory,
                    margin_mb=margin_mb,
                )
            )
            for a in actions
        ]

    def missing_buckets(self, trace: list["Request"]) -> list[tuple[int, int]]:
        """Report any (prompt, actual_generation) or (prompt, predicted_generation) buckets absent from store."""
        known = set(self.buckets())
        missing: set[tuple[int, int]] = set()
        for req in trace:
            for g in (req.predicted_generation_tokens, req.actual_generation_tokens):
                pair = (int(req.prompt_tokens), int(g))
                if pair not in known:
                    missing.add(pair)
        return sorted(missing)


@dataclass(frozen=True)
class RequestObservation:
    """Strictly decision-time observable fields.

    NEVER includes `actual_generation_tokens`, future link states, test labels,
    or future request arrivals.
    """
    request_id: int
    prompt_tokens: int
    predicted_generation_tokens: int
    bandwidth_mbps: float
    rtt_ms: float
    jitter_ms: float = 0.0
    loss_probability: float = 0.0
    offered_load: float = 0.0
    edge_free_mb: float | None = None
    cloud_free_mb: float | None = None
    arrival_time_ms: float = 0.0
    queue_depth: float = 0.0
    edge_utilization: float = 0.0
    cloud_utilization: float = 0.0
    last_action: Action | None = None

    def link(self) -> LinkCondition:
        return LinkCondition(
            self.bandwidth_mbps,
            self.rtt_ms,
            self.jitter_ms,
            drop_probability=self.loss_probability,
        )


@dataclass(frozen=True)
class Request:
    """Full workload trace row (`paces.request-trace.v1`).

    `actual_generation_tokens` is evaluator-only and MUST NOT be exposed to any scheduler/policy.
    """
    request_id: int
    prompt_tokens: int
    predicted_generation_tokens: int
    actual_generation_tokens: int
    bandwidth_mbps: float
    rtt_ms: float
    jitter_ms: float = 0.0
    offered_load: float = 0.0
    edge_free_mb: float | None = None
    cloud_free_mb: float | None = None
    arrival_time_ms: float = 0.0
    loss_probability: float = 0.0
    trace_seed: int = 17
    split: str = "test"
    provenance: str = "SYNTHETIC_TOY_NOT_FOR_PAPER"
    source_record_id: str | None = None
    schema_version: str = "paces.request-trace.v1"

    def link(self) -> LinkCondition:
        return LinkCondition(
            self.bandwidth_mbps,
            self.rtt_ms,
            self.jitter_ms,
            drop_probability=self.loss_probability,
        )

    def to_observation(
        self,
        *,
        queue_depth: float = 0.0,
        edge_utilization: float = 0.0,
        cloud_utilization: float = 0.0,
        last_action: Action | None = None,
    ) -> RequestObservation:
        return RequestObservation(
            request_id=self.request_id,
            prompt_tokens=self.prompt_tokens,
            predicted_generation_tokens=self.predicted_generation_tokens,
            bandwidth_mbps=self.bandwidth_mbps,
            rtt_ms=self.rtt_ms,
            jitter_ms=self.jitter_ms,
            loss_probability=self.loss_probability,
            offered_load=self.offered_load,
            edge_free_mb=self.edge_free_mb,
            cloud_free_mb=self.cloud_free_mb,
            arrival_time_ms=self.arrival_time_ms,
            queue_depth=float(queue_depth),
            edge_utilization=float(edge_utilization),
            cloud_utilization=float(cloud_utilization),
            last_action=last_action,
        )


def fixed_observation(
    req_or_obs: Request | RequestObservation,
    queue_depth: float = 0.0,
    last_action: Action | None = None,
):
    """Construct the fixed 10-element normalized policy observation vector.

    Normalizers are fixed a priori (never fit on test data). Always projects
    through `RequestObservation` so `actual_generation_tokens` cannot be read.
    """
    import numpy as np

    if isinstance(req_or_obs, Request):
        obs = req_or_obs.to_observation(queue_depth=queue_depth, last_action=last_action)
    else:
        obs = req_or_obs
        if last_action is None:
            last_action = obs.last_action
        if queue_depth == 0.0 and obs.queue_depth != 0.0:
            queue_depth = obs.queue_depth

    return np.asarray(
        [
            min(obs.bandwidth_mbps / 100.0, 5.0),
            min(obs.rtt_ms / 200.0, 5.0),
            min(obs.jitter_ms / 50.0, 5.0),
            min(obs.prompt_tokens / 4096.0, 5.0),
            min(obs.predicted_generation_tokens / 512.0, 5.0),
            min(obs.offered_load, 5.0),
            min(queue_depth / 20.0, 5.0),
            1.0 if last_action is not None and last_action.mode == "split" else 0.0,
            1.0 if last_action is not None and last_action.mode == "cloud" else 0.0,
            1.0,
        ],
        dtype=np.float32,
    )


def make_trace(
    n: int = 12,
    seed: int = 17,
    prompt_tokens: int = 128,
    predicted_output: int = 32,
    actual_output: int = 32,
    *,
    arrival_rate_rps: float = 0.5,
    split: str = "test",
    provenance: str = "SYNTHETIC_TOY_NOT_FOR_PAPER",
) -> list[Request]:
    """Generate a deterministic seeded synthetic request trace with Poisson inter-arrivals."""
    import numpy as np

    if n <= 0:
        raise ValueError("n must be positive")
    if arrival_rate_rps <= 0:
        raise ValueError("arrival_rate_rps must be positive")
    rng = np.random.default_rng(seed)
    vals: list[Request] = []
    t_ms = 0.0
    for i in range(n):
        if i > 0:
            t_ms += float(rng.exponential(1000.0 / arrival_rate_rps))
        vals.append(
            Request(
                request_id=i,
                prompt_tokens=int(prompt_tokens),
                predicted_generation_tokens=int(predicted_output),
                actual_generation_tokens=int(actual_output),
                bandwidth_mbps=float(rng.choice([5, 20, 50, 100])),
                rtt_ms=float(rng.choice([10, 40, 100])),
                jitter_ms=0.0,
                offered_load=float(rng.uniform(0.1, 0.9)),
                arrival_time_ms=round(t_ms, 4),
                trace_seed=int(seed),
                split=split,
                provenance=provenance,
            )
        )
    return vals


def save_trace(path: str | Path, requests: list[Request]) -> None:
    from .util import write_json

    write_json(path, [asdict(r) for r in requests])


def load_trace(path: str | Path) -> list[Request]:
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if p.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = json.loads(text)
    known_fields = set(Request.__dataclass_fields__.keys())
    return [Request(**{k: v for k, v in r.items() if k in known_fields}) for r in rows]


def load_public_trace_csv(
    path: str | Path,
    *,
    prompt_buckets: tuple[int, ...] = (128, 512, 2048),
    generation_buckets: tuple[int, ...] = (32, 128),
    bandwidth_mbps: float = 50.0,
    rtt_ms: float = 40.0,
    jitter_ms: float = 0.0,
    split: str = "test",
    limit: int | None = None,
    seed: int = 17,
) -> list[Request]:
    """Load an observed public trace (e.g., BurstGPT CSV) into Request records.

    Preserves exact source record IDs and timestamps, buckets prompt/output lengths
    to the nearest profiled bucket, and tags records with `PUBLIC_TRACE` provenance.
    Predicted output length is computed causally using an expanding-window historical
    median (zero future leakage!).
    """
    import pandas as pd
    import numpy as np

    df = pd.read_csv(path)
    col_map = {c.lower().strip(): c for c in df.columns}
    ts_col = next((col_map[k] for k in ("timestamp", "arrival_time_ms", "time_ms", "time") if k in col_map), None)
    p_col = next((col_map[k] for k in ("request tokens", "prompt_tokens", "input_tokens") if k in col_map), None)
    g_col = next((col_map[k] for k in ("response tokens", "generated_tokens", "output_tokens") if k in col_map), None)
    if p_col is None or g_col is None:
        raise ValueError(f"Public trace CSV missing prompt/output token columns: {list(df.columns)}")
    if limit is not None:
        df = df.iloc[:limit]

    def snap(val: float, choices: tuple[int, ...]) -> int:
        return int(min(choices, key=lambda c: abs(c - val)))

    history_g: list[int] = []
    default_g = int(generation_buckets[0])
    t0 = float(df[ts_col].iloc[0]) if ts_col is not None and len(df) > 0 else 0.0
    reqs: list[Request] = []
    for idx, row in df.iterrows():
        raw_p = float(row[p_col])
        raw_g = float(row[g_col])
        actual_p = snap(raw_p, prompt_buckets)
        actual_g = snap(raw_g, generation_buckets)
        # Causal predictor: median of past realized outputs only (no future leakage).
        pred_g = snap(float(np.median(history_g)), generation_buckets) if history_g else default_g
        history_g.append(actual_g)
        arr_ms = (float(row[ts_col]) - t0) * 1000.0 if ts_col is not None else float(len(reqs) * 1000.0)
        reqs.append(
            Request(
                request_id=len(reqs),
                prompt_tokens=actual_p,
                predicted_generation_tokens=pred_g,
                actual_generation_tokens=actual_g,
                bandwidth_mbps=float(bandwidth_mbps),
                rtt_ms=float(rtt_ms),
                jitter_ms=float(jitter_ms),
                offered_load=0.0,
                arrival_time_ms=max(0.0, arr_ms),
                trace_seed=int(seed),
                split=split,
                provenance="PUBLIC_TRACE",
                source_record_id=str(idx),
            )
        )
    return reqs
