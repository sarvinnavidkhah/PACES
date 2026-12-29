"""Immutable manifests, provenance validation, and source-integrity helpers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from .util import hardware, sha256, write_json

VALID_PROVENANCES = frozenset({
    "SYNTHETIC_TOY_NOT_FOR_PAPER",
    "MEASURED_KAGGLE_CPU_GPU_WITHOUT_EMULATED_LINK",
    "APPLICATION_LEVEL_EMULATION",
    "PROFILE_DRIVEN_EMULATED_OUTCOME_NOT_PHYSICAL_REQUEST",
    "PUBLIC_TRACE",
    "PHYSICAL_TESTBED_MEASURED",
})

PUBLICATION_ALLOWED_PROFILE_PROVENANCES = frozenset({
    "MEASURED_KAGGLE_CPU_GPU_WITHOUT_EMULATED_LINK",
    "PHYSICAL_TESTBED_MEASURED",
})

_SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
)


class ProvenanceError(ValueError):
    """Raised when synthetic, mismatched, or unverified artifacts enter a publication path."""


def validate_provenance(label: str, *, allow_synthetic: bool = False) -> str:
    if label not in VALID_PROVENANCES:
        raise ProvenanceError(f"Unknown provenance label: {label!r}")
    if label.startswith("SYNTHETIC") and not allow_synthetic:
        raise ProvenanceError(
            f"Provenance {label!r} is forbidden in publication paths (use allow_synthetic=True for software tests only)"
        )
    return label


def scan_for_secrets(text: str) -> list[str]:
    """Return masked hits if credential-like token strings appear in serialized text."""
    hits: list[str] = []
    for pat in _SECRET_PATTERNS:
        for m in pat.finditer(text):
            tok = m.group(0)
            hits.append(f"{tok[:4]}...{tok[-3:]}")
    return hits


def assert_no_secrets(obj: Any) -> None:
    serialized = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    hits = scan_for_secrets(serialized)
    if hits:
        raise ValueError(f"Refusing to persist secret-like credentials: {hits}")


def compute_source_tree_hash(root: str | Path | None = None) -> dict[str, Any]:
    """Compute deterministic SHA-256 over all Python files under src/paces."""
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    src_dir = base / "src" / "paces"
    if not src_dir.is_dir():
        src_dir = Path(__file__).resolve().parent
    file_hashes: dict[str, str] = {}
    agg = hashlib.sha256()
    for p in sorted(src_dir.rglob("*.py")):
        rel = str(p.relative_to(src_dir)).replace(os.sep, "/")
        h = sha256(p)
        file_hashes[rel] = h
        agg.update(f"{rel}:{h}\n".encode("utf-8"))
    return {
        "source_sha256": agg.hexdigest(),
        "file_count": len(file_hashes),
        "files": file_hashes,
    }


@dataclass(frozen=True)
class ModelManifest:
    model_id: str
    model_revision: str
    tokenizer_revision: str
    model_config_hash: str
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    torch_dtype: str
    transformers_version: str
    schema_version: str = "paces.model-manifest.v1"
    created_utc: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        d = self.to_dict()
        assert_no_secrets(d)
        write_json(path, d)
        return Path(path)


@dataclass
class RunManifest:
    run_id: str
    config_sha256: str
    source_sha256: str
    model_id: str
    model_revision: str
    tokenizer_revision: str
    seeds: list[int]
    commands: list[str]
    provenance: list[str]
    planned_cells: list[str] = field(default_factory=list)
    completed_cells: list[str] = field(default_factory=list)
    failed_cells: list[dict[str, Any]] = field(default_factory=list)
    not_run_cells: list[str] = field(default_factory=list)
    dataset_manifests: dict[str, str] = field(default_factory=dict)
    output_hashes: dict[str, str] = field(default_factory=dict)
    exclusions: list[str] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=hardware)
    schema_version: str = "paces.run-manifest.v1"
    created_utc: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def record_outputs(self, output_dir: str | Path) -> None:
        base = Path(output_dir)
        hashes: dict[str, str] = {}
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.name != "run_manifest.json":
                rel = str(p.relative_to(base)).replace(os.sep, "/")
                hashes[rel] = sha256(p)
        self.output_hashes = hashes

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        d = self.to_dict()
        assert_no_secrets(d)
        write_json(path, d)
        return Path(path)

    @classmethod
    def load(cls, path: str | Path) -> "RunManifest":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("schema_version") != "paces.run-manifest.v1":
            raise ValueError(f"Unsupported run manifest schema: {d.get('schema_version')}")
        return cls(**d)


class StructuredLogger:
    """Append-only structured JSONL logger with automatic secret screening."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **fields: Any) -> dict[str, Any]:
        record = {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "event": event,
            **fields,
        }
        assert_no_secrets(record)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        return record
