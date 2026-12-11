# DxEvolve

This repository contains the implementation code for **DxEvolve**.

## Directory structure and data access

Place the code and the MIMIC Clinical Decision-Making dataset in the same parent directory:

```text
.
├── DxEvolve
└── MIMIC-Clinical-Decision-Making-Dataset
```

Access to MIMIC-IV and MIMIC-CDM is governed by the applicable PhysioNet credentialing and data-use requirements. See the [MIMIC Clinical Decision-Making dataset repository](https://github.com/paulhager/MIMIC-Clinical-Decision-Making-Dataset) for access instructions. Controlled clinical records are not redistributed here.

## Tested environment

The code was run with Python 3.11 on four servers running Ubuntu 22.04, each equipped with eight NVIDIA A100 GPUs (80 GB). The resources required for an individual evaluation depend on the selected backbone and serving configuration; this study hardware is not a universal minimum requirement.

## Installation

```bash
conda create -n dxevolve python=3.11
conda activate dxevolve
pip install -r requirements.txt
```

Environment creation and dependency installation typically require approximately 30-60 min on a networked Linux workstation with a compatible GPU driver. Actual time depends on network and package-mirror conditions and excludes system-level CUDA configuration, model weights and controlled-access data.

The following command checks that the main command-line entry point and installed dependencies can be loaded without starting an evaluation:

```bash
python run.py --help
```

## Synthetic demo

The repository includes one wholly synthetic biliary-presentation trajectory that follows the staged action-observation structure used by DxEvolve. It was authored solely for software demonstration and is not derived from MIMIC, the external hospital cohort or any other patient record. The offline demo validates the serialized action contract, sequential evidence-release boundary and automated final-diagnosis matching without loading an LLM, accessing clinical data or using a network service.

From the repository root, run:

```bash
python demo/run_demo.py
```

Expected output:

```text
DxEvolve synthetic demo
Case: synthetic-biliary-001
Actions: 4 (3 medical-evaluation, 1 contextual-search)
Evidence boundary: PASS
Final diagnosis: Acute calculous cholecystitis
Reference category: cholecystitis
Automated diagnosis match: PASS
```

The demo is CPU-only and completes in less than 1 s on the tested Ubuntu 22.04 environment. It verifies the serialized trajectory and final-diagnosis contract; it is not a clinical evaluation and does not reproduce a manuscript accuracy estimate.

## Local vLLM backend

Full evaluations use a locally deployed vLLM server. Set `DXEVOLVE_BASE_URL` for a custom endpoint. The default is `http://127.0.0.1:8002/v1/`. Set `DXEVOLVE_API_KEY` if the server requires authentication.

Optional retrieval settings, when enabled, should be provided at run time through environment variables or command-line arguments rather than stored in the repository.

## Reproduce the Article experiments

Copy the settings file once. The default model is `DeepSeek-V3.2`. Put your authorized study inputs in `data/` or set `data_dir` in the settings file. [Input layout and optional settings](scripts/README.md)

```bash
cp scripts/experiments.example.json scripts/experiments.local.json
```

Start with **DxEvolve** to build the experience library. Conditions that use it automatically pick up the primary DxEvolve run for the same model and seed. Add `--dry-run` to see the underlying commands.

| Article condition | Run | Article figure or table |
| --- | --- | --- |
| CDM | `python scripts/experiment.py cdm` | Fig. 2a–c, Fig. 4d, Supplementary Fig. 1 |
| Task-adapted ReAct | `python scripts/experiment.py react` | Fig. 2a |
| No-DCP | `python scripts/experiment.py no-dcp` | Fig. 2a,b, Fig. 3c, Fig. 4a,b, Fig. 5a–c |
| DxEvolve | `python scripts/experiment.py dxevolve` | Figs. 2–5 |
| FI | `python scripts/experiment.py fi` | Fig. 2c, Supplementary Fig. 1 |
| FI+DCP | `python scripts/experiment.py fi-dcp` | Supplementary Fig. 1 |
| CDM+DCP | `python scripts/experiment.py cdm-dcp` | Supplementary Fig. 1 |
| Raw-case retrieval | `python scripts/experiment.py raw-case` | Fig. 3a, Supplementary Table 5 |
| Label-only retrieval | `python scripts/experiment.py label-only` | Fig. 3a, Supplementary Table 5 |
| Mention masking | `python scripts/experiment.py mention-masking` | Fig. 3b |
| Category-discordant replacement | `python scripts/experiment.py category-discordant` | Fig. 3b |
| Test Ordering Experience only | `python scripts/experiment.py test-ordering-only` | Fig. 3c (left) |
| Diagnostic Decision Experience only | `python scripts/experiment.py diagnostic-decision-only` | Fig. 3c (left) |
| No auxiliary construction signal | `python scripts/experiment.py no-auxiliary-signal` | Fig. 3c (left), Supplementary Tables 2–3 |
| DCP-only | `python scripts/experiment.py dcp-only` | Fig. 3c (right) |
| Relaxed-action protocol | `python scripts/experiment.py relaxed` | Fig. 4c |
| Repository accrual | `python scripts/experiment.py accrual` | Fig. 5, Supplementary Tables 7 and 17 |
| External cohort, English translation | `python scripts/experiment.py external-en` | Fig. 6a–c, Supplementary Table 15 |
| External cohort, original Chinese | `python scripts/experiment.py external-zh` | Fig. 6a–c, Supplementary Table 15 |

For Fig. 2c, add `--cohort reader` to CDM and DxEvolve. FI uses the reader split by default. Add `--cohort primary` to FI for Supplementary Fig. 1.

## Outputs and analysis boundary

Each run creates a timestamped directory under `new_logs/` containing the execution log and serialized per-encounter results (`*_results.pkl`). Accrual runs also save the resulting experience index.

The automated encounter-level scoring implementation is provided in `evaluate_cdm.py` and `evaluate_cdm_full.py`. Manuscript-level summaries were assembled from the exported evaluation records, and the numerical data underlying the reported figures and tables are provided as Source Data with the paper. The repository does not claim a single command that reconstructs every manuscript panel from raw logs.
