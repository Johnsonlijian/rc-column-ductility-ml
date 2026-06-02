"""R18 EESD structure increment: evidence hierarchy and claim boundaries.

This round does not add new specimens, targets, models or synthetic data.  It
turns the accumulated R05-R17 evidence into submission-facing tables that make
the argument easier to audit:

1. Evidence hierarchy and claim-boundary table.
2. Main-text mechanism-observability table.
3. Main-text mixed-effect hierarchy table.
4. Conservative validation-unit literature matrix.
5. Results-section compression map.
"""

from __future__ import annotations

from pathlib import Path
import textwrap

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_DIR / "results"
ROUND_DIR = PROJECT_DIR / "rounds" / "R18_eesd_structure_evidence_compression_2026-06-02"


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")
    return path


def _fmt_float(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def build_evidence_hierarchy() -> pd.DataFrame:
    rows = [
        {
            "evidence_tier": "Primary model-ready transfer chain",
            "data_scope": "79 specimens / 16 campaigns",
            "source_files": "data/processed/rc_ml_dataset.csv; results/r05_*; results/r09_*",
            "main_result": (
                "Campaign hierarchy, random-vs-grouped gap and strict LOGO "
                "transfer for the model-ready table."
            ),
            "supports": (
                "RC-column ductility modelling should be evaluated as "
                "cross-campaign source-domain transfer."
            ),
            "does_not_support": (
                "Deployment-ready ductility prediction, external validation or "
                "population-level accuracy beyond the PEER-derived source set."
            ),
            "manuscript_role": "Primary evidence chain for Abstract, Results 4.1-4.3 and Conclusions.",
        },
        {
            "evidence_tier": "Official-property expansion audit",
            "data_scope": "83 valid targets / 20 official source domains",
            "source_files": "data/processed/rc_ml_dataset_expanded_official_r10.csv; results/r10_r40_r41_*",
            "main_result": (
                "Four added official domains are valid single-specimen boundary "
                "rows; the expanded LOGO check remains bounded."
            ),
            "supports": (
                "The main conclusion is robust to official-property expansion "
                "and provenance repair."
            ),
            "does_not_support": (
                "Replacement of the 79/16 chain or stable per-source inference "
                "for the four singletons."
            ),
            "manuscript_role": "Supplementary robustness and Results 4.4-4.6 boundary evidence.",
        },
        {
            "evidence_tier": "Mechanism observability audit",
            "data_scope": "83 valid targets with PEER failure codes and XML metadata",
            "source_files": "results/r12_mechanism_metadata_maintext_table.csv; results/r14_*; results/r15_*",
            "main_result": (
                "Failure code, XML damage blocks and force-history links are "
                "observable; protocol text and degradation criteria remain incomplete."
            ),
            "supports": (
                "Mechanism metadata improve auditability and explain why the "
                "current table cannot support a complete transfer theory."
            ),
            "does_not_support": (
                "Use of post-test failure/damage labels as deployable predictors "
                "or a claim that labels collapse transfer error."
            ),
            "manuscript_role": "Main-text mechanism-observability table and Results 4.4.",
        },
        {
            "evidence_tier": "Target-definition boundary audit",
            "data_scope": "36 property-matched target-repair candidates",
            "source_files": "results/r23_target_repair_candidates_audit.csv; results/r23_target_repair_summary.csv",
            "main_result": (
                "All 36 candidates require a target-rule change; none is "
                "admitted under the existing positive-backbone target rule."
            ),
            "supports": (
                "Dataset expansion must be rule-consistent before model comparison."
            ),
            "does_not_support": (
                "Immediate sample-size increase or retrospective target switching."
            ),
            "manuscript_role": "Results 4.6 and Discussion boundary statement.",
        },
        {
            "evidence_tier": "Mixed-effect hierarchy diagnostic",
            "data_scope": "83 valid targets / 20 source domains",
            "source_files": "results/r28_hierarchical_source_effect_models.csv",
            "main_result": (
                "Mechanical-core fixed effects explain part of the target, but "
                "a substantial source random effect remains."
            ),
            "supports": (
                "Campaign membership behaves as a mechanical source-domain effect, "
                "not merely a bibliographic label."
            ),
            "does_not_support": (
                "Causal attribution of source effects or removal of campaign "
                "dependence by current descriptors."
            ),
            "manuscript_role": "Main-text source-hierarchy table and Results 4.6.",
        },
        {
            "evidence_tier": "Source-design and boundary-probe diagnostics",
            "data_scope": "83/20 source-selection runs plus 4 boundary probes",
            "source_files": "results/r26_*; results/r29_*",
            "main_result": (
                "Mechanical coverage improves source design more consistently than "
                "observability-first selection, but boundary probes remain unsafe."
            ),
            "supports": (
                "Future databases should optimize mechanical edge coverage, "
                "observability and target consistency jointly."
            ),
            "does_not_support": (
                "A solved source-selection algorithm, monotonic R2 improvement or "
                "external validation."
            ),
            "manuscript_role": "Results 4.6 and practical database-design implication.",
        },
    ]
    return pd.DataFrame(rows)


def build_mechanism_table() -> pd.DataFrame:
    src = pd.read_csv(_require(RESULTS / "r12_mechanism_metadata_maintext_table.csv"))
    src = src.rename(
        columns={
            "metadata_layer": "observable_layer",
            "what_it_supports": "permitted_interpretation",
        }
    )
    src["claim_boundary"] = src.pop("boundary")
    return src


def build_hierarchy_table() -> pd.DataFrame:
    src = pd.read_csv(_require(RESULTS / "r28_hierarchical_source_effect_models.csv"))
    keep = [
        "model",
        "fit_status",
        "marginal_R2_fixed_only",
        "conditional_R2_fixed_plus_source",
        "source_share_of_total_variance",
        "source_share_of_random_plus_residual",
        "boundary",
    ]
    out = src[keep].copy()
    out["model"] = out["model"].replace(
        {
            "M0_null_random_source": "Null random-source intercept",
            "M1_mechanical_core_random_source": "Mechanical-core + random source",
            "M2_mechanical_plus_failure_code": "Mechanical core + official failure code",
            "M3_mechanical_plus_damage_flag": "Mechanical core + XML damage flags",
            "M4_mechanical_plus_observability_score": "Mechanical core + observability score",
        }
    )
    for col in [
        "marginal_R2_fixed_only",
        "conditional_R2_fixed_plus_source",
        "source_share_of_total_variance",
        "source_share_of_random_plus_residual",
    ]:
        out[col] = out[col].map(lambda x: _fmt_float(float(x), 3))
    out = out.rename(
        columns={
            "fit_status": "fit",
            "marginal_R2_fixed_only": "marginal_R2",
            "conditional_R2_fixed_plus_source": "conditional_R2",
            "source_share_of_total_variance": "source_share_total",
            "source_share_of_random_plus_residual": "source_share_random_residual",
            "boundary": "interpretation_boundary",
        }
    )
    return out


def build_validation_matrix() -> pd.DataFrame:
    src = pd.read_csv(_require(RESULTS / "r16_validation_unit_literature_matrix_v2.csv"))
    out = src.copy()
    out = out.rename(
        columns={
            "reference_no": "reference_block",
            "validation_unit_comparison": "validation_unit_message",
        }
    )
    out["safe_main_text_use"] = out["role_in_current_paper"]
    out["boundary"] = out["verification_status"].map(
        lambda value: (
            "Use as family-level positioning only; do not make article-level "
            "protocol claims until full-text methods are coded."
            if "article-level" in str(value)
            else "Verified metadata supports the general methodological statement."
        )
    )
    return out[
        [
            "reference_block",
            "study_family",
            "object_or_target",
            "validation_unit_message",
            "source_domain_treatment",
            "safe_main_text_use",
            "boundary",
        ]
    ]


def build_results_structure_map() -> pd.DataFrame:
    rows = [
        {
            "new_section": "4.1 Campaigns form mechanical source domains",
            "absorbs_current": "4.1",
            "core_claim": "Campaigns encode mechanical regime and source hierarchy.",
            "primary_evidence": "Fig. 1; target and predictor ICC values.",
            "reader_job": "Establish research object and why campaign is the validation unit.",
        },
        {
            "new_section": "4.2 Random validation misreads source interpolation as transfer",
            "absorbs_current": "4.2",
            "core_claim": "Random K-fold overstates unseen-campaign transfer.",
            "primary_evidence": "Table 1; random versus grouped HistGBDT comparison.",
            "reader_job": "Show the methodological failure mode without attacking a single algorithm.",
        },
        {
            "new_section": "4.3 LOGO transfer is bounded and campaign-dependent",
            "absorbs_current": "4.3 and 4.8",
            "core_claim": "Sparse/regularized learners preserve only a bounded model-relative signal.",
            "primary_evidence": "Table 2; Fig. 2; source-level bootstrap.",
            "reader_job": "State what works, how much it works and why it remains non-deployable.",
        },
        {
            "new_section": "4.4 Transfer errors expose unobserved mechanism gaps",
            "absorbs_current": "4.4 and 4.5",
            "core_claim": "Distance, proxy regimes and PEER metadata reveal mechanism-observability limits.",
            "primary_evidence": "Fig. 3; Fig. 4; mechanism-observability table; R14 diagnostic upper bound.",
            "reader_job": "Move from model metrics to mechanism interpretation and claim boundaries.",
        },
        {
            "new_section": "4.5 Source diversity must be designed, not counted",
            "absorbs_current": "4.6",
            "core_claim": "Mechanical coverage and source balance matter more than raw source count.",
            "primary_evidence": "Table 3; Fig. 5; R26 source-selection outputs.",
            "reader_job": "Convert the learning curve into an experimental/database design result.",
        },
        {
            "new_section": "4.6 Expansion is limited by target consistency, hierarchy and boundary probes",
            "absorbs_current": "4.7",
            "core_claim": "83/20, repair candidates, mixed effects and boundary probes define limits.",
            "primary_evidence": "Fig. 7; evidence hierarchy table; mixed-effect hierarchy table.",
            "reader_job": "Prevent overclaim and close the evidence chain with database-design implications.",
        },
    ]
    return pd.DataFrame(rows)


def write_markdown_report(outputs: dict[str, Path]) -> None:
    ROUND_DIR.mkdir(parents=True, exist_ok=True)
    report = PROJECT_DIR / "R18_EESD_STRUCTURE_INCREMENT_REPORT.md"
    lines = [
        "# R18 EESD Structure and Evidence-Compression Increment",
        "",
        "Date: 2026-06-02",
        "",
        "## Purpose",
        "",
        (
            "R18 converts the accumulated R05-R17 analyses into a cleaner "
            "submission-facing evidence chain. It does not add new data, "
            "targets, models, synthetic rows or AI-generated scientific figures."
        ),
        "",
        "## Generated outputs",
        "",
    ]
    for label, path in outputs.items():
        lines.append(f"- {label}: `{path.relative_to(PROJECT_DIR)}`")
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            (
                "The central claim is that RC-column ductility transfer across "
                "cyclic-test campaigns is bounded by mechanical source coverage, "
                "mechanism observability and target-definition consistency. "
                "R18 deliberately avoids upgrading this into a deployment-ready "
                "prediction claim."
            ),
            "",
            "## Manuscript actions supported",
            "",
            "- Replace the title with an EESD-style source-domain transfer title.",
            "- Add a main-text evidence-hierarchy table.",
            "- Keep mechanism observability in the main text rather than only in Supplementary Information.",
            "- Add a compact mixed-effect hierarchy table as empirical support for the source-domain model.",
            "- Compress Results into six claim-driven subsections.",
            "- Add a database-design implication paragraph in Discussion.",
            "",
        ]
    )
    report.write_text("\n".join(lines), encoding="utf-8")

    task_packet = ROUND_DIR / "task_packet.md"
    task_packet.write_text(
        textwrap.dedent(
            """\
            # R18 Task Packet

            ## Objective

            Convert R05-R17 evidence into a concise EESD-style manuscript structure
            with explicit evidence hierarchy and claim boundaries.

            ## Required actions

            1. Add evidence hierarchy and claim-boundary table.
            2. Keep mechanism observability and mixed-effect hierarchy as main-text evidence.
            3. Compress Results into six claim-driven sections.
            4. Avoid new model claims, target-rule switching, synthetic data and article-level literature claims not yet audited from full text.
            """
        ),
        encoding="utf-8",
    )
    gate_report = ROUND_DIR / "gate_report.md"
    gate_report.write_text(
        textwrap.dedent(
            """\
            # R18 Gate Report

            | Gate | Result | Evidence |
            |---|---|---|
            | No synthetic data added | PASS | R18 only summarizes existing R05-R17 outputs. |
            | No target-rule change | PASS | 36 repair candidates remain excluded unless a new rule is pre-specified. |
            | Evidence hierarchy explicit | PASS | `results/r18_evidence_hierarchy_claim_boundary.csv`. |
            | Mechanism observability bounded | PASS | `results/r18_mechanism_observability_maintext.csv`. |
            | Mixed-effect hierarchy bounded | PASS | `results/r18_hierarchical_source_effect_maintext.csv`. |
            | Literature matrix conservative | PASS | `results/r18_validation_unit_literature_matrix_maintext.csv`. |

            ## Remaining risks

            - Final article-level validation-protocol coding for individual structural-ML papers remains a literature-audit task.
            - Final journal formatting and official policy checks must be re-fetched for the chosen target before submission.
            """
        ),
        encoding="utf-8",
    )
    orchestrator_state = ROUND_DIR / "orchestrator_state.md"
    orchestrator_state.write_text(
        textwrap.dedent(
            """\
            # R18 Orchestrator State

            Status: completed

            ## Change Log

            - Created R18 evidence-compression tables from existing verified project outputs.
            - Prepared the manuscript-structure map for six Results sections.
            - Preserved all prior evidence boundaries: no synthetic data, no new admitted target rows, no deployment claim.
            """
        ),
        encoding="utf-8",
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    tables = {
        "Evidence hierarchy": build_evidence_hierarchy(),
        "Mechanism observability": build_mechanism_table(),
        "Mixed-effect hierarchy": build_hierarchy_table(),
        "Validation-unit literature matrix": build_validation_matrix(),
        "Results structure map": build_results_structure_map(),
    }
    filenames = {
        "Evidence hierarchy": RESULTS / "r18_evidence_hierarchy_claim_boundary.csv",
        "Mechanism observability": RESULTS / "r18_mechanism_observability_maintext.csv",
        "Mixed-effect hierarchy": RESULTS / "r18_hierarchical_source_effect_maintext.csv",
        "Validation-unit literature matrix": RESULTS / "r18_validation_unit_literature_matrix_maintext.csv",
        "Results structure map": RESULTS / "r18_results_structure_map.csv",
    }
    for label, frame in tables.items():
        frame.to_csv(filenames[label], index=False, encoding="utf-8-sig")

    write_markdown_report(filenames)

    print("R18 outputs written:")
    for label, path in filenames.items():
        print(f"- {label}: {path.relative_to(PROJECT_DIR)}")
    print(f"- Report: {(PROJECT_DIR / 'R18_EESD_STRUCTURE_INCREMENT_REPORT.md').relative_to(PROJECT_DIR)}")
    print(f"- Round: {ROUND_DIR.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
