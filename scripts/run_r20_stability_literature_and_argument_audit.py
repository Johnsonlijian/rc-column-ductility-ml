"""R20 stability increment for the RC-column source-domain manuscript.

The script creates manuscript-support tables for:
1. validation-unit positioning in the verified literature;
2. innovation-to-evidence mapping;
3. figure argument roles and remaining review risks.

It does not introduce new references, data rows, labels, or model results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ROUND = ROOT / "rounds" / "R20_stability_literature_argument_2026-06-03"


def build_literature_validation_audit() -> pd.DataFrame:
    rows = [
        {
            "reference_block": "[13], [15], [18]",
            "study_family": "Visible structural-component ML split/CV examples",
            "object_or_target": "RC columns, RC deep beams and RC walls; failure mode, capacity, shear strength or drift capacity",
            "visible_validation_unit": "Accessible records report train/test split, 10-fold CV or nested CV as model-performance checks.",
            "source_domain_treatment": "Campaign- or source-disjoint transfer is not established as the central validation unit from the accessible record.",
            "role_in_this_manuscript": "Shows that high predictive metrics in structural ML may answer a specimen/fold validation question rather than the cross-campaign transfer question tested here.",
            "claim_boundary": "Use as validation-unit positioning only; do not accuse individual studies of leakage without full methods coding.",
            "evidence_basis": "Verified references plus accessible landing-page/abstract/method snippets checked in R20.",
        },
        {
            "reference_block": "[11], [12], [14], [16], [17], [19], [20]",
            "study_family": "Other structural-component ML context studies",
            "object_or_target": "Beam-column joints, circular bridge columns, squat walls, plastic hinge length, FRP-RC beams, drift capacity and structural seismic response",
            "visible_validation_unit": "The verified records establish the object, target and ML context; not every full method section was coded.",
            "source_domain_treatment": "Source-domain transfer cannot be inferred from metadata alone.",
            "role_in_this_manuscript": "Provides the modelling context while keeping article-level protocol claims out of the main argument.",
            "claim_boundary": "Keep statements at family level until full texts are coded.",
            "evidence_basis": "Verified metadata and local reference audit.",
        },
        {
            "reference_block": "[21]-[27]",
            "study_family": "Cross-validation, leakage and hierarchical-data methodology",
            "object_or_target": "Use-case approximation, hierarchical/spatial/temporal validation, model-selection bias and bootstrap uncertainty",
            "visible_validation_unit": "Validation unit should approximate the intended use case and dependence structure.",
            "source_domain_treatment": "Directly supports grouped/LOGO validation when observations are source-dependent.",
            "role_in_this_manuscript": "Methodological basis for treating experimental campaign as the validation unit.",
            "claim_boundary": "Supports the general validation principle, not an RC-column mechanism by itself.",
            "evidence_basis": "Verified metadata and established methodological scope.",
        },
        {
            "reference_block": "[3]-[8], [10], [46]-[48]",
            "study_family": "Classical RC-column mechanics and deformation-capacity models",
            "object_or_target": "Ductility, deformation capacity, confinement, shear-span effects, bar stability and drift capacity",
            "visible_validation_unit": "Calibration domain and input-definition matching govern valid comparison.",
            "source_domain_treatment": "Mechanics define why a campaign can be a source domain rather than a neutral label.",
            "role_in_this_manuscript": "Supports the feature taxonomy and the formula-domain caution.",
            "claim_boundary": "Does not justify using simplified formula-surrogate errors as headline model-ranking evidence.",
            "evidence_basis": "Verified references and existing formula-domain audit.",
        },
        {
            "reference_block": "[28]-[34]",
            "study_family": "Physics-informed ML and domain-generalization literature",
            "object_or_target": "Scientific-knowledge integration, invariant/generalized prediction and physics-guided structural response modelling",
            "visible_validation_unit": "Generalization is meaningful only relative to a specified target domain and constraints.",
            "source_domain_treatment": "Supports separating physical signal from source-specific correlation.",
            "role_in_this_manuscript": "Frames low-capacity, mechanics-aware modelling as a bounded diagnostic principle.",
            "claim_boundary": "Does not imply that physics-informed methods solve the present RC-column transfer problem.",
            "evidence_basis": "Verified metadata and general domain-generalization rationale.",
        },
        {
            "reference_block": "[37]-[39]",
            "study_family": "Interpretable structural ML and SHAP-oriented mechanism discussion",
            "object_or_target": "Failure effects, shear/flexural capacity and reliability-oriented interpretation",
            "visible_validation_unit": "Interpretability explains model behaviour but is not equivalent to source-domain transfer validation.",
            "source_domain_treatment": "Mechanism-readable diagnostics remain separate from deployable prediction.",
            "role_in_this_manuscript": "Supports the distinction between feature taxonomy, post-test metadata and deployable pre-test predictors.",
            "claim_boundary": "Use for interpretability context only; do not treat SHAP or feature importance as causal mechanism proof.",
            "evidence_basis": "Verified metadata and local reference audit.",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "r20_literature_validation_unit_audit.csv", index=False)
    return df


def build_innovation_evidence_map() -> pd.DataFrame:
    rows = [
        {
            "innovation_layer": "Research object",
            "stable_claim": "RC-column displacement-ductility surrogate modelling is evaluated as cross-campaign transfer reliability.",
            "evidence_path": "Primary 79/16 chain; campaign hierarchy; grouped and LOGO validation.",
            "manuscript_anchor": "Abstract; Introduction; Sections 4.1-4.3",
            "not_claimed": "A general RC-column ductility predictor or a population-level accuracy estimate.",
        },
        {
            "innovation_layer": "Theoretical framing",
            "stable_claim": "Campaigns are mechanical source domains because they encode shared design intent, protocol, material batches, detailing and mechanism coverage.",
            "evidence_path": "Source-domain model y_ij=f_mech(x_ij)+b_j+epsilon_ij; ICC target and predictor hierarchy.",
            "manuscript_anchor": "Introduction; Section 2; Table 1; Fig. 1",
            "not_claimed": "A new physical law for RC-column ductility.",
        },
        {
            "innovation_layer": "Mechanism insight",
            "stable_claim": "Failure-code and XML damage metadata improve auditability, but post-test mechanism labels do not close the transfer gap.",
            "evidence_path": "Table 5; diagnostic upper-bound label tests; damage-label bootstrap intervals crossing no-effect.",
            "manuscript_anchor": "Section 4.4; Table 5; Supplementary Figs. S5-S6",
            "not_claimed": "Failure mode has been fully observed or can be used as a deployable pre-test predictor.",
        },
        {
            "innovation_layer": "Method contribution",
            "stable_claim": "Source-aware LOGO, paired bootstrap against dummy, campaign-balanced fitting and boundary probes expose a limited model-relative transfer signal and unsafe extrapolation.",
            "evidence_path": "Table 2; Table 3; Fig. 2; Fig. 7D; R19 source-bootstrap intervals.",
            "manuscript_anchor": "Sections 4.2, 4.3 and 4.6",
            "not_claimed": "Statistically significant positive absolute R2 or deployment-grade generalization.",
        },
        {
            "innovation_layer": "Database-design contribution",
            "stable_claim": "Useful expansion means reducing mechanical coverage gaps, improving mechanism traceability or repairing target-definition inconsistency under a pre-specified rule.",
            "evidence_path": "Source-count curves; coverage-aware selection; target-repair audit; mixed-effect hierarchy; boundary probes.",
            "manuscript_anchor": "Sections 4.5, 4.6 and Discussion",
            "not_claimed": "A solved source-selection algorithm or monotonic improvement with more sources.",
        },
        {
            "innovation_layer": "Literature positioning",
            "stable_claim": "The manuscript adds a validation-unit and source-domain perspective to structural-component ML studies that often emphasize specimen/fold performance.",
            "evidence_path": "R20 literature validation-unit audit; Table 8.",
            "manuscript_anchor": "Discussion; Table 8",
            "not_claimed": "Article-by-article leakage accusations or complete systematic review.",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "r20_innovation_evidence_boundary_map.csv", index=False)
    return df


def build_figure_argument_map() -> pd.DataFrame:
    rows = [
        {
            "figure": "Fig. 1",
            "argument_job": "Establish campaigns as mechanical source domains.",
            "claim_supported": "Ductility target and governing predictors are campaign-structured.",
            "review_risk": "Low; avoid treating PCA as mechanism proof.",
            "caption_guard": "Source-domain atlas, not causal map.",
        },
        {
            "figure": "Fig. 2",
            "argument_job": "Show LOGO transfer pattern and campaign-specific errors.",
            "claim_supported": "Sparse model preserves limited model-relative signal but errors are campaign-dependent.",
            "review_risk": "Medium; point estimate can be overread.",
            "caption_guard": "Pair with Table 3 source intervals.",
        },
        {
            "figure": "Fig. 3",
            "argument_job": "Diagnose mechanical distance and source-space sparsity.",
            "claim_supported": "Distance locates sparse domains but does not deterministically predict error.",
            "review_risk": "Medium; distance may be mistaken for a prediction rule.",
            "caption_guard": "Diagnostic only.",
        },
        {
            "figure": "Fig. 4",
            "argument_job": "Map proxy regimes back to mechanics.",
            "claim_supported": "Transfer error is not uniform across mechanical regions.",
            "review_risk": "Medium; proxy labels may be mistaken for observed failure modes.",
            "caption_guard": "Proxy, non-causal, not observed failure classification.",
        },
        {
            "figure": "Fig. 5",
            "argument_job": "Show that source diversity must be designed.",
            "claim_supported": "Coverage-aware selection can reduce MAE but does not solve transfer.",
            "review_risk": "Medium; heuristic can be overclaimed.",
            "caption_guard": "Design diagnostic, not optimization solution.",
        },
        {
            "figure": "Fig. 6",
            "argument_job": "Separate pre-test engineering descriptors from source-risk carriers.",
            "claim_supported": "Mechanically meaningful variables can also encode source identity.",
            "review_risk": "Low-to-medium; feature taxonomy is interpretive.",
            "caption_guard": "Pre-test descriptors only; post-test metadata elsewhere.",
        },
        {
            "figure": "Fig. 7",
            "argument_job": "Synthesize target boundary, hierarchy, source design and unsafe boundary probes.",
            "claim_supported": "Expansion must be rule-consistent and boundary extrapolation can be non-conservative.",
            "review_risk": "High; boundary probes may be mistaken for external validation.",
            "caption_guard": "Shaded region marks non-conservative overprediction; not external validation.",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "r20_main_figure_argument_map.csv", index=False)
    return df


def write_report(lit: pd.DataFrame, innovation: pd.DataFrame, figs: pd.DataFrame) -> None:
    ROUND.mkdir(parents=True, exist_ok=True)
    report = [
        "# R20 stability, literature and argument audit",
        "",
        "Date: 2026-06-03",
        "",
        "## Purpose",
        "",
        "R20 turns the remaining R19 deferred issues into bounded manuscript support: a validation-unit literature audit, an innovation-evidence-boundary map and a figure argument map. The round does not add unverified references or new data.",
        "",
        "## Generated outputs",
        "",
        "- `results/r20_literature_validation_unit_audit.csv`",
        "- `results/r20_innovation_evidence_boundary_map.csv`",
        "- `results/r20_main_figure_argument_map.csv`",
        "",
        "## Adversarial reviewer synthesis",
        "",
        "1. The manuscript should read as earthquake-engineering database-design science, not as a generic ML validation note.",
        "2. The strongest stable contribution is the triad: mechanical source coverage, mechanism traceability/observability and target-definition consistency.",
        "3. Literature comparison can be strengthened, but only as validation-unit positioning unless each full method section is coded.",
        "4. Empirical-formula stress tests must remain outside all headline model-ranking claims.",
        "5. Fig. 7 is the safety-critical synthesis figure because it shows non-conservative boundary overprediction.",
        "",
        "## Literature audit preview",
        "",
        lit.to_markdown(index=False),
        "",
        "## Innovation-evidence map preview",
        "",
        innovation.to_markdown(index=False),
        "",
        "## Figure argument map preview",
        "",
        figs.to_markdown(index=False),
        "",
    ]
    text = "\n".join(report)
    (ROOT / "R20_STABILITY_INCREMENT_REPORT.md").write_text(text, encoding="utf-8")
    (ROUND / "gate_report.md").write_text(text, encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    lit = build_literature_validation_audit()
    innovation = build_innovation_evidence_map()
    figs = build_figure_argument_map()
    write_report(lit, innovation, figs)
    print("R20 stability literature and argument audit written.")


if __name__ == "__main__":
    main()
