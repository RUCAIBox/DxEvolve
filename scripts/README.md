# Experiment settings

From the repository root, copy `scripts/experiments.example.json` to `scripts/experiments.local.json`. The launcher uses a local model server at `http://127.0.0.1:8002/v1/` by default. Set `base_url` in the JSON or `DXEVOLVE_BASE_URL` in the environment if needed. For a single run, `--model` and `--seed` override the settings file. Use the same model, seed and splits for paired experiments.

## Study inputs

Paths in the settings file are relative to the repository root unless absolute.

| Default location | Contents | Settings key |
| --- | --- | --- |
| `hosp/` | Per-pathology `*_hadm_info_first_diag.pkl` files | `mimic_cases` |
| `../MIMIC-Clinical-Decision-Making-Dataset/` | Per-pathology `*_hadm_info_clean.pkl` and `lab_test_mapping.pkl` | `mimic_eval`, `lab_mapping` |
| `data/primary-split.json` | Ordered 2,000 accrual IDs and 400 held-out IDs | `primary_split` |
| `data/reader-split.json` | Ordered 2,320 accrual IDs and 80 reader-study IDs | `reader_split` |
| `data/verified-mentions.json` | Verified diagnosis mentions and category-discordant replacements for Fig. 3b | `mention_rules` |
| `data/external/encounters.json` | Harmonized English and Chinese records for Fig. 6 | `external_cohort` (directory) |

`data_dir` changes the common `data/` prefix. Set individual paths only where they differ. A split file has the form `{"accrual": [101, 102], "evaluation": [201, 202]}`. Use the study IDs in their original order.

The mention file is a JSON list with a `mention` in each row. The replacement preset also reads `category`, `replacement` and `replacement_category`. To use the same frozen library across Fig. 3b runs, set `mention_run` to the verified native run directory. To pin another frozen primary run instead of the most recent one for the selected model and seed, set `primary_run` to its directory. Both directories contain `experience_faiss/` and one `*_results.pkl`.

The external file is a JSON list with `id`, `pathology`, `reference_diagnosis`, optional `diagnosis_aliases`, and `en` and `zh` evidence objects. Each evidence object contains `Patient History`, `Laboratory Tests` as consolidated text, optional `Physical Examination`, and `Radiology` as a list of `Region`, `Modality` and `Report` objects. Use English region and modality keys in both representations. The English fields are the validated MADLAD-400 translations.

## Presets and outputs

- `relaxed` runs relaxed DxEvolve and no-DCP.
- `accrual` runs the same held-out encounters at 0, 100, 200, 500, 1,000 and 2,000 DCPs.
- `external-en` and `external-zh` each run CDM, no-DCP and DxEvolve on the same three diagnosis categories. `external-exploratory` runs the two exploratory English strata in Fig. 6d,e.
- The built-in CDM and ReAct prompts follow Methods §4.6. To provide the study prompt text, set `workflow_prompts` in the JSON, for example `{"cdm": "path/to/cdm-prompt.txt", "react": "path/to/react-prompt.txt"}`. Use `{input}` and `{agent_scratchpad}` as placeholders in the prompt files.

Outputs go under `new_logs/article/<model>/<seed>/` by default. Set `output_dir` to change the base. For a primary run, report scores on results marked `split=evaluation`. The Article uses 32 repeated runs for Figs. 2, 3 and 6 where applicable, and five for Figs. 4–5. Supplementary Fig. 1 reports five runs for each of CDM, CDM+DCP, FI and FI+DCP.
