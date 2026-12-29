from pathlib import Path
import pytest

from paces.config import ExperimentConfig, load_config
from paces.manifest import (
    ModelManifest,
    ProvenanceError,
    RunManifest,
    StructuredLogger,
    assert_no_secrets,
    compute_source_tree_hash,
    validate_provenance,
)
from paces.util import resolve_safe_output_dir

ROOT = Path(__file__).resolve().parents[1]


def test_load_kaggle_yaml_and_deterministic_hash():
    cfg1 = load_config(ROOT / "configs" / "kaggle.yaml")
    cfg2 = load_config(ROOT / "configs" / "kaggle.yaml")
    assert cfg1.project_name == "PACES"
    assert cfg1.model.transformers_version == "4.51.3"
    assert cfg1.sha256() == cfg2.sha256()
    assert len(cfg1.sha256()) == 64


def test_invalid_config_rejected():
    cfg = ExperimentConfig()
    cfg.validate()
    bad_exec = cfg.execution.__class__(cut_candidates=(0, 4))
    with pytest.raises(ValueError):
        bad_exec.validate()
    bad_net = cfg.network.__class__(charge_one_rtt_per_split_transaction=False)
    with pytest.raises(ValueError):
        bad_net.validate()


def test_provenance_validation_and_secret_guard(tmp_path):
    assert validate_provenance("MEASURED_KAGGLE_CPU_GPU_WITHOUT_EMULATED_LINK")
    with pytest.raises(ProvenanceError):
        validate_provenance("SYNTHETIC_TOY_NOT_FOR_PAPER")
    assert validate_provenance("SYNTHETIC_TOY_NOT_FOR_PAPER", allow_synthetic=True)
    with pytest.raises(ProvenanceError):
        validate_provenance("MADE_UP_LABEL")

    with pytest.raises(ValueError, match="secret"):
        assert_no_secrets({"token": "hf_abcdefghijklmnopqrstuvwxyz123456"})

    logger = StructuredLogger(tmp_path / "events.jsonl")
    logger.log("test_event", step=1)
    with pytest.raises(ValueError):
        logger.log("leak_attempt", key="ghp_1234567890abcdefghij123456")


def test_safe_output_dir_refuses_kaggle_input(tmp_path):
    with pytest.raises(ValueError, match="read-only"):
        resolve_safe_output_dir("/kaggle/input/some_dataset/out")
    d = resolve_safe_output_dir(tmp_path / "safe_out")
    assert d.is_dir()


def test_manifests_and_source_tree_hash(tmp_path):
    src = compute_source_tree_hash(ROOT)
    assert src["file_count"] >= 15
    assert len(src["source_sha256"]) == 64

    mm = ModelManifest(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        model_revision="abc123",
        tokenizer_revision="abc123",
        model_config_hash="cfg123",
        num_hidden_layers=24,
        hidden_size=896,
        num_attention_heads=14,
        num_key_value_heads=2,
        torch_dtype="torch.float32",
        transformers_version="4.51.3",
    )
    mm_path = mm.save(tmp_path / "model_manifest.json")
    assert mm_path.is_file()

    (tmp_path / "dummy.txt").write_text("ok", encoding="utf-8")
    rm = RunManifest(
        run_id="r1",
        config_sha256="c" * 64,
        source_sha256=src["source_sha256"],
        model_id=mm.model_id,
        model_revision=mm.model_revision,
        tokenizer_revision=mm.tokenizer_revision,
        seeds=[17],
        commands=["pytest"],
        provenance=["MEASURED_KAGGLE_CPU_GPU_WITHOUT_EMULATED_LINK"],
    )
    rm.record_outputs(tmp_path)
    p = rm.save(tmp_path / "run_manifest.json")
    loaded = RunManifest.load(p)
    assert loaded.run_id == "r1"
    assert "dummy.txt" in loaded.output_hashes
