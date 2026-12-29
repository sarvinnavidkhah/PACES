"""Guarded LaTeX table and Matplotlib figure exporter for PACES.

RESEARCH INTEGRITY GUARD:
Refuses to export publication artifacts if inputs are missing, toy/synthetic
(`SYNTHETIC_TOY_NOT_FOR_PAPER`), incomplete (`not_run_cells` or `failed_cells`
unaccounted), have mismatched output SHA-256 hashes, or have unpinned model
revisions (`main`/`unpinned`).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .manifest import ProvenanceError, RunManifest
from .util import resolve_safe_output_dir, sha256


def _tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _fmt_num(val: Any, decimals: int = 1, na: str = "N/A") -> str:
    if val is None:
        return na
    try:
        f = float(val)
        if f != f:  # NaN
            return na
        return f"{f:.{decimals}f}"
    except (TypeError, ValueError):
        return _tex_escape(str(val))


def validate_run_bundle_for_publication(
    run_dir: str | Path,
    *,
    allow_toy_software_test: bool = False,
    allow_incomplete: bool = False,
    expected_model_revision: str | None = None,
    expected_config_sha256: str | None = None,
) -> RunManifest:
    """Validate provenance, completeness, model revision, and file integrity before export."""
    base = Path(run_dir)
    manifest_path = base / "run_manifest.json"
    if not manifest_path.is_file():
        raise ProvenanceError(f"Missing immutable run_manifest.json in {base}")

    manifest = RunManifest.load(manifest_path)

    # 1. Provenance guard: strictly reject synthetic/toy data for publication.
    bad_provs = [p for p in manifest.provenance if "SYNTHETIC" in p.upper() or "TOY" in p.upper()]
    if bad_provs and not allow_toy_software_test:
        raise ProvenanceError(
            f"REFUSING PUBLICATION EXPORT: synthetic/toy provenance detected: {bad_provs}"
        )

    # 2. Model revision & config hash pin guard.
    if not allow_toy_software_test and manifest.model_revision in ("", "main", "unpinned", "TOY_QWEN_PLACEHOLDER"):
        raise ProvenanceError(
            f"REFUSING PUBLICATION EXPORT: unpinned model_revision={manifest.model_revision!r}"
        )
    if expected_model_revision and manifest.model_revision != expected_model_revision:
        raise ProvenanceError(
            f"Model revision mismatch: expected {expected_model_revision}, got {manifest.model_revision}"
        )
    if expected_config_sha256 and manifest.config_sha256 != expected_config_sha256:
        raise ProvenanceError(
            f"Config SHA-256 mismatch: expected {expected_config_sha256}, got {manifest.config_sha256}"
        )

    # 3. Completeness guard.
    if not allow_incomplete and (manifest.not_run_cells or manifest.failed_cells):
        raise ProvenanceError(
            f"REFUSING PUBLICATION EXPORT: incomplete run "
            f"(not_run={len(manifest.not_run_cells)}, failed={len(manifest.failed_cells)})"
        )

    # 4. File integrity SHA-256 verification.
    if not manifest.output_hashes:
        raise ProvenanceError("run_manifest.json contains no output_hashes")
    for rel, expected_hash in manifest.output_hashes.items():
        fp = base / rel
        if not fp.is_file():
            raise ProvenanceError(f"Missing output file referenced by manifest: {rel}")
        actual = sha256(fp)
        if actual != expected_hash:
            raise ProvenanceError(f"SHA-256 mismatch for {rel}: expected {expected_hash}, got {actual}")

    return manifest


def export_main_results_table(
    e4_summary: dict[str, Any],
    out_path: str | Path,
    *,
    watermark: str = "",
) -> Path:
    """Export IEEE booktabs LaTeX table matching `tab:main_results`."""
    methods = e4_summary.get("methods", {})
    if not methods:
        raise ProvenanceError("e4_summary contains no method summaries")

    display_order = [
        ("cloud_only", "Cloud-only (B0)"),
        ("edge_only", "Edge-only (B1)"),
        ("static_split_fp16", "Static split FP16 (B2)"),
        ("edgeshard_adapted", "EdgeShard-style adapted (B3)"),
        ("mix_or_split_adapted", "Mix-or-Split-style adapted (B4)"),
        ("slice_adapted", "SLICE-style adapted (B5)"),
        ("joint_greedy", "Joint greedy (B6)"),
        ("finite_horizon_dp", "Finite-horizon DP (B6b)"),
        ("random_feasible", "Random feasible"),
    ]
    lines = [
        "% Auto-generated from validated PACES raw experiment artifacts. Do not hand-edit.",
    ]
    if watermark:
        lines.append(f"% WARNING: {watermark}")
    lines.extend(
        [
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"\textbf{Method} & \textbf{TTFT p95 (ms)} & \textbf{TPOT p95 (ms)} & \textbf{E2E p95 (ms)} & \textbf{Goodput (req/s)} & \textbf{Bytes/req (MB)} & \textbf{SLO Attain. (\%)} \\",
            r"\midrule",
        ]
    )
    for key, label in display_order:
        if key not in methods:
            continue
        m = methods[key]
        if m.get("requests_completed", 0) == 0:
            lines.append(f"{_tex_escape(label)} & Infeasible & Infeasible & Infeasible & 0.00 & 0.000 & 0.0 \\\\")
            continue
        bytes_mb = float(m.get("bytes_per_request", 0.0)) / 1e6
        slo_pct = float(m.get("slo_attainment", 0.0)) * 100.0
        lines.append(
            f"{_tex_escape(label)} & "
            f"{_fmt_num(m.get('p95_ttft_ms'), 1)} & "
            f"{_fmt_num(m.get('p95_tpot_ms'), 1)} & "
            f"{_fmt_num(m.get('p95_e2e_ms'), 1)} & "
            f"{_fmt_num(m.get('goodput_rps'), 2)} & "
            f"{_fmt_num(bytes_mb, 3)} & "
            f"{_fmt_num(slo_pct, 1)} \\\\"
        )
    rl_strata = e4_summary.get("rl_seed_strata", {})
    if rl_strata and rl_strata.get("n_seeds", 0) > 0:
        rm = rl_strata["metrics"]
        b_mb = (rm["bytes_per_request"]["mean"] / 1e6) if rm.get("bytes_per_request", {}).get("mean") is not None else None
        slo_p = (rm["slo_attainment"]["mean"] * 100.0) if rm.get("slo_attainment", {}).get("mean") is not None else None
        lines.append(
            f"PACES MaskablePPO (n={rl_strata['n_seeds']} seeds) & "
            f"{_fmt_num(rm.get('p95_ttft_ms', {}).get('mean'), 1)} & "
            f"N/A & "
            f"{_fmt_num(rm.get('p95_e2e_ms', {}).get('mean'), 1)} & "
            f"{_fmt_num(rm.get('goodput_rps', {}).get('mean'), 2)} & "
            f"{_fmt_num(b_mb, 3)} & "
            f"{_fmt_num(slo_p, 1)} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}"])
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def export_ablation_table(e7_summary: dict[str, Any], out_path: str | Path, *, watermark: str = "") -> Path:
    variants = e7_summary.get("variants", {})
    if not variants:
        raise ProvenanceError("e7_summary contains no ablation variants")
    lines = ["% Auto-generated PACES ablation table."]
    if watermark:
        lines.append(f"% WARNING: {watermark}")
    lines.extend(
        [
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"\textbf{Variant} & \textbf{E2E p95 (ms)} & \textbf{Bytes/req (MB)} & \textbf{Goodput (req/s)} & \textbf{SLO Attain. (\%)} \\",
            r"\midrule",
        ]
    )
    for name, m in variants.items():
        tag = " (diagnostic)" if m.get("diagnostic_only") else ""
        bytes_mb = float(m.get("bytes_per_request", 0.0)) / 1e6
        slo_pct = float(m.get("slo_attainment", 0.0)) * 100.0
        lines.append(
            f"{_tex_escape(name + tag)} & "
            f"{_fmt_num(m.get('p95_e2e_ms'), 1)} & "
            f"{_fmt_num(bytes_mb, 3)} & "
            f"{_fmt_num(m.get('goodput_rps'), 2)} & "
            f"{_fmt_num(slo_pct, 1)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def export_baseline_fidelity_table(fidelity_csv: str | Path, out_path: str | Path) -> Path:
    rows = list(csv.DictReader(Path(fidelity_csv).open("r", encoding="utf-8")))
    lines = [
        "% Auto-generated from configs/baseline_fidelity.csv.",
        r"\begin{tabular}{llll}",
        r"\toprule",
        r"\textbf{Baseline ID} & \textbf{Ref.} & \textbf{Status} & \textbf{Primary Caveat} \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{_tex_escape(r['baseline_id'])} & {_tex_escape(r['citation_key'])} & "
            f"{_tex_escape(r['fidelity_status'])} & {_tex_escape(r['known_limitations'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def export_paired_stats_table(e4_summary: dict[str, Any], out_path: str | Path, *, watermark: str = "") -> Path:
    paired = e4_summary.get("paired_statistics", {})
    holm = e4_summary.get("holm_bonferroni", {})
    lines = ["% Auto-generated paired bootstrap & Holm-Bonferroni table."]
    if watermark:
        lines.append(f"% WARNING: {watermark}")
    lines.extend(
        [
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"\textbf{Comparison} & \textbf{$\Delta$ Mean E2E (ms)} & \textbf{95\% Bootstrap CI} & \textbf{Holm adj. $p$} & \textbf{$n$} \\",
            r"\midrule",
        ]
    )
    for comp_name, val in paired.items():
        if "error" in val:
            continue
        me = val["mean_e2e"]
        hp = holm.get(comp_name, {}).get("adjusted_p_value")
        ci = f"[{_fmt_num(me['ci95_lower'], 1)}, {_fmt_num(me['ci95_upper'], 1)}]"
        lines.append(
            f"{_tex_escape(comp_name)} & {_fmt_num(me['a_minus_b_mean'], 1)} & {ci} & "
            f"{_fmt_num(hp, 4)} & {me['n_paired']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def export_figures(run_dir: str | Path, out_fig_dir: str | Path, *, watermark: str = "") -> list[Path]:
    """Generate publication Matplotlib PDF/PNG figures from validated run outputs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = Path(run_dir)
    fig_dir = resolve_safe_output_dir(out_fig_dir)
    created: list[Path] = []

    e4_path = base / "e4_main" / "e4_main_summary.json"
    if e4_path.is_file():
        e4 = json.loads(e4_path.read_text(encoding="utf-8"))
        methods = e4.get("methods", {})
        labels = [k for k, v in methods.items() if v.get("requests_completed", 0) > 0]
        p95s = [float(methods[k]["p95_e2e_ms"]) for k in labels]
        if labels:
            fig, ax = plt.subplots(figsize=(7.2, 3.6))
            ax.bar(range(len(labels)), p95s, color="#2b5c8f")
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("p95 E2E Latency (ms)")
            ax.set_title("Main Comparison: p95 E2E Latency (Profile-Driven Emulation)")
            if watermark:
                fig.text(0.5, 0.5, watermark, fontsize=14, color="red", alpha=0.35, ha="center", va="center", rotation=20)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                out_f = fig_dir / f"fig_main_p95_e2e.{ext}"
                fig.savefig(out_f, dpi=200)
                created.append(out_f)
            plt.close(fig)

    e5_path = base / "e5_sensitivity" / "e5_sensitivity.csv"
    if e5_path.is_file():
        df = pd.read_csv(e5_path)
        sub = df[df["account_cloud_prompt_upload"] == False] if "account_cloud_prompt_upload" in df.columns else df
        if not sub.empty:
            fig, ax = plt.subplots(figsize=(6.8, 3.8))
            for (method, rtt), grp in sub.groupby(["method", "rtt_ms"]):
                grp = grp.sort_values("bandwidth_mbps")
                ax.plot(grp["bandwidth_mbps"], grp["p95_e2e_ms"], marker="o", label=f"{method} (RTT={int(rtt)}ms)")
            ax.set_xlabel("Emulated Link Bandwidth (Mbps)")
            ax.set_ylabel("p95 E2E Latency (ms)")
            ax.set_title("Bandwidth & RTT Sensitivity (Application-Level Emulation)")
            ax.legend(fontsize=7, ncol=2)
            ax.grid(True, alpha=0.3)
            if watermark:
                fig.text(0.5, 0.5, watermark, fontsize=14, color="red", alpha=0.35, ha="center", va="center", rotation=20)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                out_f = fig_dir / f"fig_sensitivity_bw_rtt.{ext}"
                fig.savefig(out_f, dpi=200)
                created.append(out_f)
            plt.close(fig)

    e7_path = base / "e7_ablations" / "e7_ablation_summary.json"
    if e7_path.is_file():
        e7 = json.loads(e7_path.read_text(encoding="utf-8"))
        variants = e7.get("variants", {})
        labels = [k for k, v in variants.items() if v.get("requests_completed", 0) > 0]
        p95s = [float(variants[k]["p95_e2e_ms"]) for k in labels]
        if labels:
            fig, ax = plt.subplots(figsize=(7.0, 3.5))
            ax.barh(range(len(labels)), p95s, color="#3d8064")
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel("p95 E2E Latency (ms)")
            ax.set_title("Ablation Study: p95 E2E Latency")
            if watermark:
                fig.text(0.5, 0.5, watermark, fontsize=14, color="red", alpha=0.35, ha="center", va="center", rotation=20)
            fig.tight_layout()
            for ext in ("pdf", "png"):
                out_f = fig_dir / f"fig_ablation_e2e.{ext}"
                fig.savefig(out_f, dpi=200)
                created.append(out_f)
            plt.close(fig)

    return created


def export_all_manuscript_artifacts(
    run_dir: str | Path,
    out_dir: str | Path,
    *,
    fidelity_csv: str | Path | None = None,
    allow_toy_software_test: bool = False,
    allow_incomplete: bool = False,
) -> dict[str, Any]:
    """Full guarded export pipeline: validates manifest + provenance, then writes LaTeX tables & figures."""
    out_base = resolve_safe_output_dir(out_dir)
    norm_out = str(out_base.resolve()).replace("\\", "/").lower()
    if allow_toy_software_test and "manuscript/manuscript" in norm_out:
        raise ProvenanceError("REFUSING TO WRITE TOY SOFTWARE-TEST EXPORTS INTO manuscript/manuscript/")

    manifest = validate_run_bundle_for_publication(
        run_dir,
        allow_toy_software_test=allow_toy_software_test,
        allow_incomplete=allow_incomplete,
    )
    watermark = "SYNTHETIC TOY — NOT FOR PAPER" if allow_toy_software_test else ""
    base = Path(run_dir)
    tables_dir = resolve_safe_output_dir(out_base / "tables")
    figures_dir = resolve_safe_output_dir(out_base / "figures")

    exported_tables: list[str] = []
    e4_path = base / "e4_main" / "e4_main_summary.json"
    if e4_path.is_file():
        e4 = json.loads(e4_path.read_text(encoding="utf-8"))
        exported_tables.append(str(export_main_results_table(e4, tables_dir / "tab_main_results.tex", watermark=watermark)))
        exported_tables.append(str(export_paired_stats_table(e4, tables_dir / "tab_paired_stats.tex", watermark=watermark)))

    e7_path = base / "e7_ablations" / "e7_ablation_summary.json"
    if e7_path.is_file():
        e7 = json.loads(e7_path.read_text(encoding="utf-8"))
        exported_tables.append(str(export_ablation_table(e7, tables_dir / "tab_ablation.tex", watermark=watermark)))

    if fidelity_csv and Path(fidelity_csv).is_file():
        exported_tables.append(str(export_baseline_fidelity_table(fidelity_csv, tables_dir / "tab_baseline_fidelity.tex")))

    exported_figures = [str(p) for p in export_figures(base, figures_dir, watermark=watermark)]

    return {
        "run_id": manifest.run_id,
        "provenance": manifest.provenance,
        "watermark": watermark,
        "tables": exported_tables,
        "figures": exported_figures,
    }
