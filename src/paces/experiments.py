"""Configuration-driven, incremental, resumable experiment orchestrator (E4-E8).

Records every planned, completed, failed, OOM, and not-run cell explicitly in
`cell_status.jsonl` and emits an immutable `paces.run-manifest.v1` with config
and source SHA-256 hashes.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import pandas as pd

from .config import ExperimentConfig
from .evaluate import run_eval, summarize
from .manifest import RunManifest, StructuredLogger, compute_source_tree_hash
from .profiles import ProfileStore, Request, load_trace
from .simulator import generate_bursty_trace, generate_poisson_trace
from .stats import aggregate_seed_strata, holm_bonferroni, paired_bootstrap, request_level_ci
from .util import resolve_safe_output_dir, write_json

MAIN_METHODS = (
    "cloud_only",
    "edge_only",
    "static_split_fp16",
    "edgeshard_adapted",
    "mix_or_split_adapted",
    "slice_adapted",
    "joint_greedy",
    "random_feasible",
    "finite_horizon_dp",
)

ABLATION_METHODS = (
    "joint_greedy",
    "ablation_no_phase_codec",
    "ablation_fixed_cut",
    "ablation_fp16_only",
    "ablation_no_cloud_fallback",
    "ablation_no_switch_penalty",
    "ablation_no_quality_mask_diagnostic",
)


class ExperimentOrchestrator:
    """Resumable runner for controlled PACES evaluation matrices."""

    def __init__(
        self,
        config: ExperimentConfig,
        store: ProfileStore,
        out_dir: str | Path,
        *,
        run_id: str | None = None,
    ):
        self.config = config
        self.store = store
        self.out_dir = resolve_safe_output_dir(out_dir)
        self.run_id = run_id or f"paces_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        self.cell_log_path = self.out_dir / "cell_status.jsonl"
        self.logger = StructuredLogger(self.out_dir / "events.jsonl")
        self.completed_cells = self._load_completed_cells()
        self.failed_cells: list[dict[str, Any]] = []
        self.planned_cells: list[str] = []

    def _load_completed_cells(self) -> set[str]:
        done: set[str] = set()
        if not self.cell_log_path.is_file():
            return done
        for line in self.cell_log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("status") == "completed" and "cell_id" in rec:
                done.add(str(rec["cell_id"]))
        return done

    def _record_cell(self, cell_id: str, status: str, **extra: Any) -> None:
        rec = {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cell_id": cell_id,
            "status": status,
            **extra,
        }
        with self.cell_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        if status == "completed":
            self.completed_cells.add(cell_id)
        elif status in ("failed", "oom"):
            self.failed_cells.append(rec)

    def run_main_comparison(
        self,
        trace: list[Request],
        *,
        methods: tuple[str, ...] = MAIN_METHODS,
        rl_checkpoints: dict[int, str | Path] | None = None,
        seed: int = 17,
        resume: bool = True,
        resamples: int = 2000,
    ) -> dict[str, Any]:
        """Run E4 main comparison + E8 paired statistics across identical request IDs."""
        e4_dir = resolve_safe_output_dir(self.out_dir / "e4_main")
        summaries: dict[str, dict[str, Any]] = {}
        dfs: dict[str, pd.DataFrame] = {}

        for m in methods:
            cell_id = f"e4:{m}:seed{seed}"
            self.planned_cells.append(cell_id)
            csv_path = e4_dir / f"{m}_requests.csv"
            sum_path = e4_dir / f"{m}_summary.json"
            if resume and cell_id in self.completed_cells and csv_path.is_file() and sum_path.is_file():
                dfs[m] = pd.read_csv(csv_path)
                summaries[m] = json.loads(sum_path.read_text(encoding="utf-8"))
                continue
            try:
                df = run_eval(
                    self.store,
                    trace,
                    m,
                    seed=seed,
                    fixed_cut=self.config.execution.active_cut,
                    account_cloud_input=self.config.network.account_cloud_prompt_upload,
                    slo=self.config.slo.as_tuple(),
                    weights=self.config.rl.objective_weights,
                    normalizers=self.config.rl.normalizers,
                )
                summ = summarize(df)
                comp = df[df["status"] == "completed"] if "status" in df.columns else df
                if len(comp) > 0:
                    summ["p95_e2e_ci95"] = request_level_ci(comp["e2e_ms"], stat="p95", seed=seed, resamples=resamples)
                    summ["p95_ttft_ci95"] = request_level_ci(comp["ttft_ms"], stat="p95", seed=seed, resamples=resamples)
                df.to_csv(csv_path, index=False)
                write_json(sum_path, summ)
                dfs[m] = df
                summaries[m] = summ
                self._record_cell(cell_id, "completed", requests=len(df))
            except Exception as exc:
                st = "oom" if "out of memory" in str(exc).lower() else "failed"
                self._record_cell(cell_id, st, error=str(exc))

        # Evaluate multi-seed RL checkpoints if provided.
        rl_seed_summaries: list[dict[str, Any]] = []
        if rl_checkpoints:
            from sb3_contrib import MaskablePPO

            for rl_seed, ckpt_path in sorted(rl_checkpoints.items()):
                cell_id = f"e4:paces_maskable_ppo:seed{rl_seed}"
                self.planned_cells.append(cell_id)
                csv_path = e4_dir / f"paces_maskable_ppo_seed{rl_seed}_requests.csv"
                sum_path = e4_dir / f"paces_maskable_ppo_seed{rl_seed}_summary.json"
                if resume and cell_id in self.completed_cells and csv_path.is_file() and sum_path.is_file():
                    df = pd.read_csv(csv_path)
                    summ = json.loads(sum_path.read_text(encoding="utf-8"))
                    rl_seed_summaries.append(summ)
                    dfs[f"paces_maskable_ppo_seed{rl_seed}"] = df
                    continue
                try:
                    pol = MaskablePPO.load(str(ckpt_path))
                    df = run_eval(
                        self.store,
                        trace,
                        "paces_maskable_ppo",
                        seed=int(rl_seed),
                        fixed_cut=self.config.execution.active_cut,
                        model_policy=pol,
                        account_cloud_input=self.config.network.account_cloud_prompt_upload,
                        slo=self.config.slo.as_tuple(),
                        weights=self.config.rl.objective_weights,
                        normalizers=self.config.rl.normalizers,
                    )
                    summ = summarize(df)
                    summ["rl_seed"] = int(rl_seed)
                    df.to_csv(csv_path, index=False)
                    write_json(sum_path, summ)
                    rl_seed_summaries.append(summ)
                    dfs[f"paces_maskable_ppo_seed{rl_seed}"] = df
                    self._record_cell(cell_id, "completed", requests=len(df))
                except Exception as exc:
                    st = "oom" if "out of memory" in str(exc).lower() else "failed"
                    self._record_cell(cell_id, st, error=str(exc))

        # E8 Paired statistics vs cloud_only reference
        paired_results: dict[str, Any] = {}
        pvals: dict[str, float] = {}
        ref_key = "cloud_only"
        if ref_key in dfs:
            ref_df = dfs[ref_key]
            for m, df in dfs.items():
                if m == ref_key:
                    continue
                try:
                    pb = paired_bootstrap(df, ref_df, metric="e2e_ms", stat="mean", seed=seed, resamples=resamples)
                    pb_p95 = paired_bootstrap(df, ref_df, metric="e2e_ms", stat="p95", seed=seed, resamples=resamples)
                    paired_results[f"{m}_vs_{ref_key}"] = {"mean_e2e": pb, "p95_e2e": pb_p95}
                    pvals[f"{m}_vs_{ref_key}"] = pb["wilcoxon_p_value"]
                except Exception as exc:
                    paired_results[f"{m}_vs_{ref_key}"] = {"error": str(exc)}

        holm = holm_bonferroni(pvals)
        rl_strata = aggregate_seed_strata(rl_seed_summaries) if rl_seed_summaries else {}

        result = {
            "schema_version": "paces.e4-summary.v1",
            "provenance": self.store.provenance,
            "methods": summaries,
            "rl_seed_strata": rl_strata,
            "paired_statistics": paired_results,
            "holm_bonferroni": holm,
        }
        write_json(e4_dir / "e4_main_summary.json", result)
        return result

    def run_sensitivity_sweep(
        self,
        *,
        bandwidths: tuple[float, ...] | None = None,
        rtts: tuple[float, ...] | None = None,
        requests_per_cell: int = 12,
        seed: int = 17,
        include_prompt_upload_sensitivity: bool = True,
        resume: bool = True,
    ) -> pd.DataFrame:
        """Run E5 bandwidth x RTT sensitivity and split-vs-cloud break-even sweep."""
        e5_dir = resolve_safe_output_dir(self.out_dir / "e5_sensitivity")
        bws = bandwidths or self.config.network.bandwidth_mbps
        rtt_list = rtts or self.config.network.rtt_ms
        buckets = self.store.buckets()
        rows: list[dict[str, Any]] = []

        upload_flags = (False, True) if include_prompt_upload_sensitivity else (False,)
        for account_upload in upload_flags:
            for bw in bws:
                for rtt in rtt_list:
                    cell_id = f"e5:bw{bw}:rtt{rtt}:up{int(account_upload)}"
                    self.planned_cells.append(cell_id)
                    cell_json = e5_dir / f"cell_bw{bw}_rtt{rtt}_up{int(account_upload)}.json"
                    if resume and cell_id in self.completed_cells and cell_json.is_file():
                        rows.extend(json.loads(cell_json.read_text(encoding="utf-8")))
                        continue
                    try:
                        tr = generate_poisson_trace(
                            buckets,
                            n_requests=requests_per_cell,
                            bandwidth_choices=(float(bw),),
                            rtt_choices=(float(rtt),),
                            jitter_choices=(0.0,),
                            seed=seed,
                            split="test",
                            provenance=self.store.provenance,
                        )
                        cell_rows = []
                        for m in ("cloud_only", "static_split_fp16", "joint_greedy"):
                            df = run_eval(
                                self.store,
                                tr,
                                m,
                                seed=seed,
                                fixed_cut=self.config.execution.active_cut,
                                account_cloud_input=account_upload,
                                slo=self.config.slo.as_tuple(),
                                weights=self.config.rl.objective_weights,
                                normalizers=self.config.rl.normalizers,
                            )
                            s = summarize(df)
                            cell_rows.append(
                                {
                                    "bandwidth_mbps": float(bw),
                                    "rtt_ms": float(rtt),
                                    "account_cloud_prompt_upload": bool(account_upload),
                                    "method": m,
                                    "p95_ttft_ms": s.get("p95_ttft_ms"),
                                    "p95_tpot_ms": s.get("p95_tpot_ms"),
                                    "p95_e2e_ms": s.get("p95_e2e_ms"),
                                    "mean_e2e_ms": s.get("mean_e2e_ms"),
                                    "bytes_per_request": s.get("bytes_per_request"),
                                    "goodput_rps": s.get("goodput_rps"),
                                    "slo_attainment": s.get("slo_attainment"),
                                    "provenance": self.store.provenance,
                                }
                            )
                        write_json(cell_json, cell_rows)
                        rows.extend(cell_rows)
                        self._record_cell(cell_id, "completed")
                    except Exception as exc:
                        self._record_cell(cell_id, "failed", error=str(exc))

        out_df = pd.DataFrame(rows)
        out_df.to_csv(e5_dir / "e5_sensitivity.csv", index=False)
        return out_df

    def run_robustness_suite(
        self,
        *,
        n_requests: int = 24,
        seed: int = 43,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Run E6 robustness evaluation under jitter and bursty arrivals."""
        e6_dir = resolve_safe_output_dir(self.out_dir / "e6_robustness")
        buckets = self.store.buckets()
        scenarios = {
            "poisson_jitter": generate_poisson_trace(
                buckets,
                n_requests=n_requests,
                arrival_rate_rps=1.5,
                jitter_choices=(5.0, 10.0),
                seed=seed,
                split="test",
                provenance=self.store.provenance,
            ),
            "bursty_load": generate_bursty_trace(
                buckets,
                n_requests=n_requests,
                base_rate_rps=0.5,
                burst_rate_rps=4.0,
                seed=seed + 1,
                split="test",
                provenance=self.store.provenance,
            ),
        }
        results: dict[str, Any] = {}
        for scen_name, tr in scenarios.items():
            results[scen_name] = {}
            for m in ("cloud_only", "static_split_fp16", "slice_adapted", "joint_greedy"):
                cell_id = f"e6:{scen_name}:{m}"
                self.planned_cells.append(cell_id)
                sum_path = e6_dir / f"{scen_name}_{m}_summary.json"
                if resume and cell_id in self.completed_cells and sum_path.is_file():
                    results[scen_name][m] = json.loads(sum_path.read_text(encoding="utf-8"))
                    continue
                try:
                    df = run_eval(
                        self.store,
                        tr,
                        m,
                        seed=seed,
                        fixed_cut=self.config.execution.active_cut,
                        slo=self.config.slo.as_tuple(),
                        weights=self.config.rl.objective_weights,
                        normalizers=self.config.rl.normalizers,
                    )
                    s = summarize(df)
                    df.to_csv(e6_dir / f"{scen_name}_{m}_requests.csv", index=False)
                    write_json(sum_path, s)
                    results[scen_name][m] = s
                    self._record_cell(cell_id, "completed")
                except Exception as exc:
                    self._record_cell(cell_id, "failed", error=str(exc))

        write_json(e6_dir / "e6_robustness_summary.json", results)
        return results

    def run_ablation_suite(
        self,
        trace: list[Request],
        *,
        methods: tuple[str, ...] = ABLATION_METHODS,
        seed: int = 17,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Run E7 ablations on identical held-out request IDs."""
        e7_dir = resolve_safe_output_dir(self.out_dir / "e7_ablations")
        summaries: dict[str, Any] = {}
        for m in methods:
            cell_id = f"e7:{m}:seed{seed}"
            self.planned_cells.append(cell_id)
            sum_path = e7_dir / f"{m}_summary.json"
            if resume and cell_id in self.completed_cells and sum_path.is_file():
                summaries[m] = json.loads(sum_path.read_text(encoding="utf-8"))
                continue
            try:
                df = run_eval(
                    self.store,
                    trace,
                    m,
                    seed=seed,
                    fixed_cut=self.config.execution.active_cut,
                    account_cloud_input=self.config.network.account_cloud_prompt_upload,
                    slo=self.config.slo.as_tuple(),
                    weights=self.config.rl.objective_weights,
                    normalizers=self.config.rl.normalizers,
                )
                s = summarize(df)
                if m == "ablation_no_quality_mask_diagnostic":
                    s["diagnostic_only"] = True
                df.to_csv(e7_dir / f"{m}_requests.csv", index=False)
                write_json(sum_path, s)
                summaries[m] = s
                self._record_cell(cell_id, "completed")
            except Exception as exc:
                self._record_cell(cell_id, "failed", error=str(exc))
        write_json(e7_dir / "e7_ablation_summary.json", {"provenance": self.store.provenance, "variants": summaries})
        return summaries

    def finalize_manifest(self, commands: list[str] | None = None) -> RunManifest:
        """Write immutable `paces.run-manifest.v1` including planned/completed/failed/not_run cells."""
        failed_ids = {f["cell_id"] for f in self.failed_cells}
        not_run = sorted(set(self.planned_cells) - self.completed_cells - failed_ids)
        src_hash = compute_source_tree_hash()["source_sha256"]
        manifest = RunManifest(
            run_id=self.run_id,
            config_sha256=self.config.sha256(),
            source_sha256=src_hash,
            model_id=self.store.model_id,
            model_revision=self.store.model_revision,
            tokenizer_revision=self.store.tokenizer_revision,
            seeds=list(self.config.seed_list),
            commands=commands or [],
            provenance=[
                self.store.provenance,
                "PROFILE_DRIVEN_EMULATED_OUTCOME_NOT_PHYSICAL_REQUEST",
                "APPLICATION_LEVEL_EMULATION",
            ],
            planned_cells=sorted(set(self.planned_cells)),
            completed_cells=sorted(self.completed_cells),
            failed_cells=self.failed_cells,
            not_run_cells=not_run,
        )
        manifest.record_outputs(self.out_dir)
        manifest.save(self.out_dir / "run_manifest.json")
        write_json(self.out_dir / "config_snapshot.json", self.config.to_dict())
        return manifest
