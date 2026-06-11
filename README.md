# RC Column Ductility Source-Domain Transfer

This repository accompanies the manuscript:

**From validation diagnosis to bounded deployment: cross-campaign screening of RC column displacement ductility with certified conservative margins**

The repository provides derived data tables, source identifiers, analysis scripts, model outputs and generated figures for a source-aware validation study of reinforced-concrete column displacement ductility under cyclic loading.

## Study Overview

Machine-learning models trained on pooled structural-engineering databases can appear accurate when specimens from the same experimental campaign are split across training and testing folds. This project treats each cyclic-test campaign as a mechanical source domain and evaluates whether displacement-ductility mappings transfer to previously unseen campaigns.

The discovery evidence chain contains 79 PEER-derived specimens from 16 experimental campaigns. Supplementary audits use official PEER/NISEE property fields, coarse failure-mode labels, XML damage metadata, target-repair checks, source-effect hierarchy models and boundary probes. A verified post-freeze public-data acquisition adds 32 specimens from three source families and supports an external-domain test within the same public database universe. The expanded deliverable chain contains 111 specimens across 19 non-single-source campaign domains after public PEER/NISEE link tracing and target-rule screening.

## Main Evidence Boundaries

- The discovery-chain diagnosis uses the 79-specimen / 16-campaign chain.
- The 83-target / 20-source official-property audit is robustness and boundary evidence.
- The post-freeze external-domain test uses 32 specimens from three source families acquired after analysis freeze under the same target rule.
- The expanded deliverable chain reaches 111 specimens / 19 robust source domains and supports the closed-form screening equation and conformal conservative margin.
- Failure-code and XML damage fields are post-test audit metadata, not deployable pre-test predictors.
- Target-repair candidates are not added to the main analysis when they require a changed target rule.
- Empirical-formula outputs are out-of-domain stress-test surrogates until calibration domains and input definitions are matched specimen by specimen.
- All scientific figures are generated from derived project data and scripts. AI-generated images are not used as scientific evidence.

## Repository Structure

```text
.
|-- README.md
|-- REPRODUCIBLE_RUNBOOK.md
|-- DATASETS_AND_LINKS.csv
|-- CITATION.cff
|-- LICENSE
|-- requirements.txt
|-- data/
|   |-- processed/
|   |-- features/
|-- results/
|-- figures/
|-- scripts/
```

Raw third-party PEER database files are not redistributed. Derived feature tables, filtering logs, source identifiers, model outputs and figure source data are included where redistribution is appropriate.

## Installation

```bash
git clone https://github.com/Johnsonlijian/rc-column-ductility-ml.git
cd rc-column-ductility-ml

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproducing the Analyses

The recommended execution order is documented in `REPRODUCIBLE_RUNBOOK.md`.

Core steps include:

```bash
python scripts/run_r05_source_domain_transfer.py
python scripts/run_r08_eesd_transfer_risk_increment.py
python scripts/run_r09_domain_aware_baselines.py
python scripts/run_r10_r40_r41_official_expansion_failure_labels.py
python scripts/run_r11_peer_xml_damage_protocol_labels.py
python scripts/run_r12_r15_mechanism_observability_diagnostics.py
python scripts/run_r17_eesd_hard_increment.py
python scripts/create_r20_fig7_evidence_bound_expansion.py
python scripts/run_r30_verified_public_campaign_expansion.py
python scripts/run_r31_submission_ready_expansion_figure.py
python scripts/run_r42_acceptance_rescue.py
python scripts/run_r42_rescue_figures.py
```

The script names retain historical analysis identifiers for reproducibility. They should be interpreted as reproducible analysis modules, not as manuscript sections.

## External Data Requirements

The processed primary table is included under `data/processed/`. Some provenance audits require official PEER/NISEE property tables (`rectangular_properties.txt` and `spiral_properties.txt`). These raw third-party files are not redistributed; obtain them from the PEER Structural Performance Database before rerunning property-table matching from raw sources.

The XML metadata script can fetch PEER/NISEE XML detail records from the official display endpoint when local XML files are absent. Raw XML detail files are not redistributed.

## Figure Provenance

Submission-facing figures are generated from scripts and derived source tables in this repository. Conceptual figures, where used, must be labelled as conceptual and cannot be used as empirical evidence. See `FIGURE_PROVENANCE.md` for the figure-evidence boundary.

## Citation

If you use this code or derived dataset, please cite the accompanying manuscript:

Ren, L. (2026). *From validation diagnosis to bounded deployment: cross-campaign screening of RC column displacement ductility with certified conservative margins*.

## License

MIT License. See `LICENSE` for details.

## Author

Lijian Ren  
School of Civil Engineering, Inner Mongolia University of Technology  
ORCID: [0000-0003-1629-4368](https://orcid.org/0000-0003-1629-4368)
