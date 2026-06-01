"""
Build a single "superpack" Markdown file for external review.

Goal: embed full, unabridged contents of manuscript/docs/scripts/data/results into ONE md file.
This avoids chat/tool size limits while still producing a single file for sharing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Item:
    title: str
    relpath: str
    fence_lang: str


ITEMS: list[Item] = [
    Item(
        "docs/FOR_EXTERNAL_AI_STATUS_AND_PROMPT.md",
        "docs/FOR_EXTERNAL_AI_STATUS_AND_PROMPT.md",
        "markdown",
    ),
    Item("requirements.txt", "requirements.txt", "text"),
    Item("README.md", "README.md", "markdown"),
    Item("docs/SUBMISSION_JOURNAL_NOTES.md", "docs/SUBMISSION_JOURNAL_NOTES.md", "markdown"),
    Item("docs/cover_letter_ES.md", "docs/cover_letter_ES.md", "markdown"),
    Item("docs/ZENODO_AND_HARVARD_NOTES.md", "docs/ZENODO_AND_HARVARD_NOTES.md", "markdown"),
    Item("docs/FINAL_DELIVERABLES.md", "docs/FINAL_DELIVERABLES.md", "markdown"),
    Item("docs/DATA_LINEAGE.md", "docs/DATA_LINEAGE.md", "markdown"),
    Item("docs/RESULTS_NUMBERS_LOCKED.md", "docs/RESULTS_NUMBERS_LOCKED.md", "markdown"),
    Item("docs/manuscript/manuscript_final.md", "docs/manuscript/manuscript_final.md", "markdown"),
    Item("scripts/paths_paper4.py", "scripts/paths_paper4.py", "python"),
    Item("scripts/extract_peer_spd.py", "scripts/extract_peer_spd.py", "python"),
    Item("scripts/merge_rc_for_ml.py", "scripts/merge_rc_for_ml.py", "python"),
    Item("scripts/run_rc_ml_analysis.py", "scripts/run_rc_ml_analysis.py", "python"),
    Item("scripts/run_extended_analyses.py", "scripts/run_extended_analyses.py", "python"),
    Item("scripts/build_review_superpack.py", "scripts/build_review_superpack.py", "python"),
    Item("scripts/plot_paper4_figures.py", "scripts/plot_paper4_figures.py", "python"),
    Item("scripts/run_supplementary_diagnostics.py", "scripts/run_supplementary_diagnostics.py", "python"),
    Item("results/rc_delta_r2.json", "results/rc_delta_r2.json", "json"),
    Item("results/rc_ml_performance.csv", "results/rc_ml_performance.csv", "csv"),
    Item("results/rc_random_fold_metrics.csv", "results/rc_random_fold_metrics.csv", "csv"),
    Item("results/rc_group_fold_metrics.csv", "results/rc_group_fold_metrics.csv", "csv"),
    Item("results/rc_random_fold_metrics_dummy.csv", "results/rc_random_fold_metrics_dummy.csv", "csv"),
    Item("results/rc_group_fold_metrics_dummy.csv", "results/rc_group_fold_metrics_dummy.csv", "csv"),
    Item("results/rc_oof_predictions.csv", "results/rc_oof_predictions.csv", "csv"),
    Item("results/seed_sweep_random_kfold.csv", "results/seed_sweep_random_kfold.csv", "csv"),
    Item("results/seed_sweep_random_kfold_summary.json", "results/seed_sweep_random_kfold_summary.json", "json"),
    Item("results/rc_ridge_oof_performance.csv", "results/rc_ridge_oof_performance.csv", "csv"),
    Item("results/rc_logo_oof_performance.csv", "results/rc_logo_oof_performance.csv", "csv"),
    Item("results/rc_logo_fold_metrics.csv", "results/rc_logo_fold_metrics.csv", "csv"),
    Item("results/permutation_importance_groupcv_mean.csv", "results/permutation_importance_groupcv_mean.csv", "csv"),
    Item("results/sensitivity_yield_ratio.csv", "results/sensitivity_yield_ratio.csv", "csv"),
    Item("results/sensitivity_yield_ratio.json", "results/sensitivity_yield_ratio.json", "json"),
    Item("results/extended_analyses_summary.json", "results/extended_analyses_summary.json", "json"),
    Item("results/ablation_no_P_over_D.json", "results/ablation_no_P_over_D.json", "json"),
    Item("results/permutation_test_shuffled_source_labels.json", "results/permutation_test_shuffled_source_labels.json", "json"),
    Item("results/icc_source_group_ductility.json", "results/icc_source_group_ductility.json", "json"),
    Item("results/rc_lasso_oof_performance.csv", "results/rc_lasso_oof_performance.csv", "csv"),
    Item("results/nested_cv_summary.json", "results/nested_cv_summary.json", "json"),
    Item("results/bootstrap_delta_r2_summary.json", "results/bootstrap_delta_r2_summary.json", "json"),
    Item("results/bootstrap_delta_r2_samples.csv", "results/bootstrap_delta_r2_samples.csv", "csv"),
    Item("results/shap_mean_abs_random_fold.csv", "results/shap_mean_abs_random_fold.csv", "csv"),
    Item("data/processed/rc_ml_dataset.csv", "data/processed/rc_ml_dataset.csv", "csv"),
    Item("data/features/rc_hysteresis_features.csv", "data/features/rc_hysteresis_features.csv", "csv"),
]


def _read_text(p: Path) -> str:
    # Preserve exact bytes as much as possible; fall back gently.
    data = p.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "gb18030", "cp936", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def build(out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# Paper04 外发审阅超级包（单文件，无省略）\n")
    lines.append(
        "> 本文件由 `scripts/build_review_superpack.py` 自动生成：首篇为**当前状态说明 + 给其他 AI 的完整 prompt**，其余为正文、说明、`requirements.txt`、代码、主/扩展/补充结果与数据表**完整原样**嵌入（**不含**二进制图片）。\n"
    )
    lines.append("> 生成原则：**不省略任何字符**；每个源文件用代码块包裹。\n")
    lines.append("\n---\n\n## 目录\n")
    for i, it in enumerate(ITEMS, start=1):
        lines.append(f"- {i}. `{it.title}`\n")

    lines.append("\n---\n")

    for idx, it in enumerate(ITEMS, start=1):
        p = ROOT / it.relpath
        lines.append(f"\n## {idx}. `{it.title}`\n\n")
        if not p.exists():
            lines.append(f"**缺失**：`{it.relpath}`（该路径在本机不存在，生成器未能读取）。\n")
            continue
        content = _read_text(p)
        # Normalize line endings to LF inside Markdown for stable diff/viewing,
        # but keep content otherwise identical.
        content = content.replace("\r\n", "\n").replace("\r", "\n")
        lines.append(f"```{it.fence_lang}\n")
        lines.append(content)
        if not content.endswith("\n"):
            lines.append("\n")
        lines.append("```\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    out = ROOT / "docs" / "REVIEW_SUPERPACK.md"
    build(out)
    print(f"Wrote: {out}")


if __name__ == "__main__":
    main()

