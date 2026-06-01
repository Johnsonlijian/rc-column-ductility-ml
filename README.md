# rc-column-ductility-ml

Source-aware machine learning for RC column displacement ductility prediction with physics constraints.

This repository accompanies the manuscript:  
**"Physics-constrained machine learning resolves the generalization failure of cross-campaign ductility prediction in reinforced concrete columns"**

## Overview

Machine learning models trained on pooled structural engineering datasets often achieve deceptively high test-set performance when evaluated with random cross-validation. This repository demonstrates that for hierarchical experimental databases—where specimens cluster within distinct experimental campaigns—random evaluation protocols systematically inflate performance estimates. We provide a complete analysis pipeline and benchmark for source-aware ML validation in structural engineering.

### Key findings

- **Random K-fold CV inflates R² by ΔR² = 0.395** compared to source-aware (grouped) CV
- **Only LASSO with physics-derived features achieves positive cross-group R²** (+0.150)
- All established empirical formulas (Panagiotakos-Fardis, Elwood-Moehle, Haselton, ACI 318) fail under source-aware evaluation
- **Sparsity, not model complexity, enables cross-campaign generalization**

## Repository structure

```
.
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
├── .gitignore                   # Git ignore rules
├── data/
│   └── processed/
│       └── rc_ml_dataset.csv    # Processed dataset (79 specimens, 16 campaigns)
├── scripts/
│   ├── 00_extract_peer_spd.py           # PEER Structural Performance Database extraction
│   ├── 01_merge_rc_for_ml.py            # Merge hysteretic data with specimen properties
│   ├── 02_run_physics_constrained_ml.py # Main ML analysis pipeline
│   ├── 03_run_extended_analyses.py      # Supplementary diagnostics (LOGO, ICC, bootstrap)
│   ├── 04_figure_style.py               # Shared plot settings and color schemes
│   ├── 05_plot_figures.py               # All manuscript figures
│   └── 06_build_reproducibility.py      # Reproducibility package builder
├── results/
│   ├── model_comparison.csv      # Model performance summary
│   ├── bootstrap_results.json    # Bootstrap stability analysis
│   └── feature_importance.csv    # Physics feature contributions
└── figures/                      # Generated manuscript figures (PNG + PDF)
```

## Installation

```bash
# Clone the repository
git clone https://github.com/Johnsonlijian/rc-column-ductility-ml.git
cd rc-column-ductility-ml

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Quick start: reproduce all results

```bash
# Run the full analysis pipeline
cd scripts
python 00_extract_peer_spd.py    # Extract data from PEER SPD
python 01_merge_rc_for_ml.py     # Merge with specimen properties
python 02_run_physics_constrained_ml.py  # Main ML analysis
python 03_run_extended_analyses.py       # Supplementary diagnostics
python 05_plot_figures.py                 # Generate all figures
```

### Data requirements

The analysis requires access to the PEER Structural Performance Database (SPD). If you have the processed dataset (`data/processed/rc_ml_dataset.csv`), you can skip directly to Step 02.

The processed dataset contains 79 RC column specimens from 16 experimental campaigns with 12 base features and 8 physics-derived features.

## Dependencies

- Python ≥ 3.10
- numpy ≥ 1.24
- pandas ≥ 2.0
- scikit-learn ≥ 1.3
- matplotlib ≥ 3.7
- jupyter (optional, for exploration)

See `requirements.txt` for the complete list with locked versions.

## Citation

If you use this code or dataset in your research, please cite:

```
Ren, L. Physics-constrained machine learning resolves the generalization failure
of cross-campaign ductility prediction in reinforced concrete columns. (2026).
```

## License

MIT License. See `LICENSE` for details.

## Author

Lijian Ren  
School of Civil Engineering, Inner Mongolia University of Technology  
ORCID: [0000-0003-1629-4368](https://orcid.org/0000-0003-1629-4368)  
Email: renlijian@imut.edu.cn

## Data availability

The processed RC column dataset is included in `data/processed/rc_ml_dataset.csv`. The full PEER Structural Performance Database is publicly available at: https://nisee.berkeley.edu/spd/
