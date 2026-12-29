"""Independent quality calibration, frozen split manifests, and leakage prevention.

CRITICAL RULES:
- Calibration, validation, and test example IDs MUST be strictly disjoint.
- Validation-only results may update quality masks (`valid_quality`).
- Test-set results are strictly prohibited from influencing masks or thresholds.
- Unparseable benchmark answers are counted as incorrect and explicitly tallied.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any

from .util import write_json


def parse_yes_no(text: str) -> str | None:
    hits = re.findall(r"\b(?:yes|no)\b", text.strip().lower())
    return hits[0] if hits else None


def parse_choice(text: str) -> str | None:
    m = re.search(r"\b([A-D])\b", text.upper())
    return m.group(1) if m else None


def format_boolq_prompt(passage: str, question: str) -> str:
    return f"Answer yes or no only.\nPassage: {passage}\nQuestion: {question}\nAnswer:"


def format_arc_prompt(question: str, labels: list[str], texts: list[str]) -> str:
    options = "\n".join(f"{label}. {choice}" for label, choice in zip(labels, texts))
    return f"Choose A, B, C or D. Reply with only one letter.\nQuestion: {question}\n{options}\nAnswer:"


def wilson_ci(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return None
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def assert_disjoint(calibration_ids, validation_ids, test_ids) -> None:
    a, b, c = map(set, (calibration_ids, validation_ids, test_ids))
    if a & b or a & c or b & c:
        raise AssertionError("Data leakage: overlapping IDs across calibration/validation/test splits")


def gate(
    reference_ppl: float,
    candidate_ppl: float,
    reference_accuracies: dict[str, float],
    candidate_accuracies: dict[str, float],
    max_relative_ppl_increase: float = 0.02,
    max_absolute_accuracy_drop: float = 0.01,
    per_task_drop_limits: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Validation quality screening gate matching manuscript Eqs. (15)-(16)."""
    if reference_ppl <= 0:
        raise ValueError("reference_ppl must be >0")
    if candidate_ppl <= 0:
        raise ValueError("candidate_ppl must be >0")
    rel_ppl = float((candidate_ppl - reference_ppl) / reference_ppl)
    ppl_ok = rel_ppl <= max_relative_ppl_increase
    if set(reference_accuracies) != set(candidate_accuracies):
        raise ValueError("task sets differ")
    per_task = {key: float(reference_accuracies[key] - candidate_accuracies[key]) for key in reference_accuracies}
    limits = per_task_drop_limits or {}
    accuracy_ok = all(drop <= float(limits.get(k, max_absolute_accuracy_drop)) for k, drop in per_task.items())
    return {
        "accepted": bool(ppl_ok and accuracy_ok),
        "ppl_ok": bool(ppl_ok),
        "accuracy_ok": bool(accuracy_ok),
        "relative_ppl_increase": rel_ppl,
        "accuracy_drop_by_task": per_task,
        "max_relative_ppl_increase": float(max_relative_ppl_increase),
        "max_absolute_accuracy_drop": float(max_absolute_accuracy_drop),
        "validation_only": True,
    }


@dataclass(frozen=True)
class TaskSplitIDs:
    calibration: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]

    def validate(self) -> None:
        if len(self.calibration) != len(set(self.calibration)):
            raise ValueError("Duplicate IDs inside calibration split")
        if len(self.validation) != len(set(self.validation)):
            raise ValueError("Duplicate IDs inside validation split")
        if len(self.test) != len(set(self.test)):
            raise ValueError("Duplicate IDs inside test split")
        assert_disjoint(self.calibration, self.validation, self.test)

    def ids_for(self, part: str) -> tuple[int, ...]:
        if part == "calibration":
            return self.calibration
        if part == "validation":
            return self.validation
        if part == "test":
            return self.test
        raise ValueError(f"Unknown split part: {part!r}")


@dataclass(frozen=True)
class SplitManifest:
    """Frozen disjoint example-ID manifest across WikiText-2, BoolQ, and ARC-Challenge."""
    wikitext: TaskSplitIDs
    boolq: TaskSplitIDs
    arc_challenge: TaskSplitIDs
    seed: int = 17
    dataset_versions: dict[str, str] = field(
        default_factory=lambda: {
            "wikitext": "wikitext/wikitext-2-raw-v1",
            "boolq": "google/boolq",
            "arc_challenge": "allenai/ai2_arc/ARC-Challenge",
        }
    )
    schema_version: str = "paces.split-manifest.v1"
    created_utc: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def validate(self) -> None:
        self.wikitext.validate()
        self.boolq.validate()
        self.arc_challenge.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        payload = {
            "wikitext": asdict(self.wikitext),
            "boolq": asdict(self.boolq),
            "arc_challenge": asdict(self.arc_challenge),
            "seed": self.seed,
            "dataset_versions": self.dataset_versions,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> Path:
        self.validate()
        d = self.to_dict()
        d["manifest_sha256"] = self.sha256()
        write_json(path, d)
        return Path(path)

    @classmethod
    def load(cls, path: str | Path) -> "SplitManifest":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("schema_version") != "paces.split-manifest.v1":
            raise ValueError(f"Unsupported split manifest schema: {d.get('schema_version')}")
        obj = cls(
            wikitext=TaskSplitIDs(
                tuple(d["wikitext"]["calibration"]),
                tuple(d["wikitext"]["validation"]),
                tuple(d["wikitext"]["test"]),
            ),
            boolq=TaskSplitIDs(
                tuple(d["boolq"]["calibration"]),
                tuple(d["boolq"]["validation"]),
                tuple(d["boolq"]["test"]),
            ),
            arc_challenge=TaskSplitIDs(
                tuple(d["arc_challenge"]["calibration"]),
                tuple(d["arc_challenge"]["validation"]),
                tuple(d["arc_challenge"]["test"]),
            ),
            seed=int(d.get("seed", 17)),
            dataset_versions=dict(d.get("dataset_versions", {})),
            created_utc=str(d.get("created_utc", "")),
        )
        obj.validate()
        expected = d.get("manifest_sha256")
        if expected and expected != obj.sha256():
            raise ValueError("SplitManifest SHA-256 mismatch (file tampered or corrupted)")
        return obj

    @classmethod
    def build_disjoint(
        cls,
        *,
        cal_size: int = 32,
        val_size: int = 64,
        test_size: int = 128,
        seed: int = 17,
    ) -> "SplitManifest":
        """Create a deterministic, strictly disjoint ID partition for all three benchmarks."""
        if cal_size <= 0 or val_size <= 0 or test_size <= 0:
            raise ValueError("Split sizes must be positive")
        c = tuple(range(0, cal_size))
        v = tuple(range(cal_size, cal_size + val_size))
        t = tuple(range(cal_size + val_size, cal_size + val_size + test_size))
        m = cls(
            wikitext=TaskSplitIDs(c, v, t),
            boolq=TaskSplitIDs(c, v, t),
            arc_challenge=TaskSplitIDs(c, v, t),
            seed=seed,
        )
        m.validate()
        return m


def apply_quality_gate_to_profile(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    profile: dict[str, Any],
    *,
    max_relative_ppl: float = 0.02,
    max_accuracy_drop: float = 0.01,
    per_task_drop_limits: dict[str, float] | None = None,
    reference_file: str = "",
    candidate_file: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply a validation-only quality gate to a measured profile dictionary.

    Raises ValueError on any test-set leakage, synthetic profile, or sample/model mismatch.
    """
    if reference.get("part") != "validation":
        raise ValueError(f"Reference run must be part='validation', got {reference.get('part')!r}")
    if candidate.get("part") != "validation":
        raise ValueError(f"Candidate run must be part='validation', got {candidate.get('part')!r}")

    for field_name in ("model", "part", "start_index", "limit"):
        if field_name in reference or field_name in candidate:
            if reference.get(field_name) != candidate.get(field_name):
                raise ValueError(f"mismatched field {field_name}")

    for opt_field in ("model_revision", "manifest_sha256"):
        if reference.get(opt_field) != candidate.get(opt_field):
            raise ValueError(f"mismatched {opt_field}: {reference.get(opt_field)} vs {candidate.get(opt_field)}")

    if reference.get("mode") != "cloud":
        raise ValueError("reference quality must be cloud-only")
    if candidate.get("prefill_codec") not in ("fp16", "int8", "int4") or candidate.get("decode_codec") not in (
        "fp16",
        "int8",
        "int4",
    ):
        raise ValueError("invalid codec pair")
    if candidate.get("mode") not in ("split", "gpu_split"):
        raise ValueError("candidate must be a split execution")

    for task in ("boolq", "arc_challenge"):
        if not reference[task]["total"] or reference[task]["total"] != candidate[task]["total"]:
            raise ValueError(f"calibration mismatch {task}")
        if "example_ids" in reference[task] and "example_ids" in candidate[task]:
            if reference[task]["example_ids"] != candidate[task]["example_ids"]:
                raise ValueError(f"example_ids mismatch for {task}")

    res = gate(
        reference["wikitext_continuation_nll"]["exp_avg_nll"],
        candidate["wikitext_continuation_nll"]["exp_avg_nll"],
        {k: reference[k]["accuracy"] for k in ("boolq", "arc_challenge")},
        {k: candidate[k]["accuracy"] for k in ("boolq", "arc_challenge")},
        max_relative_ppl,
        max_accuracy_drop,
        per_task_drop_limits=per_task_drop_limits,
    )

    if not str(profile.get("provenance", "")).startswith("MEASURED_"):
        raise ValueError("cannot certify synthetic profiles")
    if profile.get("model_id") != reference.get("model"):
        raise ValueError("model profile does not match validation")

    updated_prof = json.loads(json.dumps(profile))
    matches = 0
    for row in updated_prof["rows"]:
        if (
            row["mode"] == "split"
            and row["cut"] == candidate["cut"]
            and row["prefill_codec"] == candidate["prefill_codec"]
            and row["decode_codec"] == candidate["decode_codec"]
        ):
            row["valid_quality"] = bool(res["accepted"])
            matches += 1
    if matches == 0:
        raise ValueError("codec/cut not found in measured profile")

    gate_record = {
        "schema_version": "paces.quality-gate.v1",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reference_file": reference_file,
        "candidate_file": candidate_file,
        "model_id": reference["model"],
        "model_revision": reference.get("model_revision", "unpinned"),
        "manifest_sha256": reference.get("manifest_sha256"),
        "codec_pair": [candidate["prefill_codec"], candidate["decode_codec"]],
        "cut": candidate["cut"],
        "rows_updated": matches,
        "accepted": res["accepted"],
        "quality_delta": res,
    }
    updated_prof.setdefault("quality_validation_provenance", []).append(gate_record)
    updated_prof["quality_gate_version"] = "paces.quality-gate.v1"
    return updated_prof, gate_record
