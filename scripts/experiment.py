#!/usr/bin/env python3
"""Run an Article condition using shared paths and experiment presets."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study import CONDITIONS

PRESETS = ("relaxed", "accrual", "external-en", "external-zh", "external-exploratory")
INDEX_CONDITIONS = set(CONDITIONS) - {"cdm", "react", "no-dcp", "dxevolve", "fi", "no-auxiliary-signal"}
MENTION_CONDITIONS = {"mention-masking", "category-discordant"}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=(*CONDITIONS, *PRESETS))
    parser.add_argument("--cohort", choices=("primary", "reader"), help="Default: reader for FI, primary otherwise.")
    parser.add_argument("--model", help="Override the model in the settings file.")
    parser.add_argument("--seed", type=int, help="Override the inference seed in the settings file.")
    parser.add_argument("--config", type=Path, default=ROOT / "scripts/experiments.local.json")
    parser.add_argument("--dry-run", action="store_true", help="Print the underlying commands.")
    args = parser.parse_args()
    if args.cohort == "reader" and args.experiment not in {"cdm", "dxevolve", "fi"}:
        parser.error("The reader cohort is available for cdm, dxevolve and fi.")
    if args.cohort and args.experiment.startswith("external-"):
        parser.error("External presets select their own cohort.")
    return args


def configured_path(settings, key, default=None):
    value = settings.get(key, default)
    if not value:
        raise ValueError(f"Set '{key}' in the experiment settings.")
    return (ROOT / value).resolve()


def source_run(settings, output, override):
    if settings.get(override):
        candidates = [configured_path(settings, override)]
    else:
        candidates = sorted(output.glob("*"), key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True)
    for directory in candidates:
        index = directory / "experience_faiss"
        results = list(directory.glob("*_results.pkl"))
        if (index / "index.faiss").is_file() and (index / "index.pkl").is_file() and len(results) == 1:
            return index, results[0]
    raise ValueError(f"Run 'python scripts/experiment.py dxevolve' for this model and seed first, or set '{override}'.")


def commands(args, settings):
    model = args.model or settings.get("model", "DeepSeek-V3.2")
    if not (ROOT / "configs/model" / f"{model}.yaml").is_file() or Path(model).name != model:
        raise ValueError(f"Unknown model {model!r}. Use a model key from configs/model/.")
    seed = args.seed if args.seed is not None else settings.get("seed", 2023)
    experiment = args.experiment
    cohort = args.cohort or ("reader" if experiment == "fi" else "primary")
    external = experiment.startswith("external-")
    data = configured_path(settings, "data_dir", "data")
    mimic = configured_path(settings, "mimic_eval", "../MIMIC-Clinical-Decision-Making-Dataset")
    output = configured_path(settings, "output_dir", "new_logs/article") / model / str(seed)
    common = [sys.executable, "run.py", "--model", model, "--seed", str(seed),
              "--base_mimic", str(configured_path(settings, "mimic_cases", "hosp")),
              "--base_mimic_eval", str(mimic),
              "--lab_test_mapping_path", str(configured_path(settings, "lab_mapping", mimic / "lab_test_mapping.pkl"))]
    if external:
        exploratory = experiment == "external-exploratory"
        pathologies = ("liver-abscess", "urinary-tract-infection") if exploratory else (
            "appendicitis", "cholecystitis", "pancreatitis")
        common += ["--external_cohort", str(configured_path(settings, "external_cohort", data / "external")),
                   "--test_lang", "zh" if experiment == "external-zh" else "en", "--pathologies", *pathologies]
        conditions = ("no-dcp", "dxevolve") if exploratory else ("cdm", "no-dcp", "dxevolve")
        variants = [(name, name, []) for name in conditions]
    else:
        split = configured_path(settings, f"{cohort}_split", data / f"{cohort}-split.json")
        common += ["--split_manifest", str(split)]
        if experiment == "relaxed":
            variants = [(name, name, ["--action_protocol", "relaxed"]) for name in ("dxevolve", "no-dcp")]
        elif experiment == "accrual":
            variants = [("dxevolve", str(size), ["--exp_seq_range", f"0:{size}"])
                        for size in (0, 100, 200, 500, 1000, 2000)]
        else:
            variants = [(experiment, "", [])]

    output_group = experiment if experiment in PRESETS else f"{cohort}/{experiment}"
    native_output = output / "primary/dxevolve"
    source = None
    for condition, variant, extra in variants:
        command = [*common, "--condition", condition, *extra,
                   "--local_logging_dir", str(output / output_group / variant)]
        if condition in INDEX_CONDITIONS or (condition == "dxevolve" and experiment in PRESETS):
            if source is None:
                override = "mention_run" if experiment in MENTION_CONDITIONS and settings.get("mention_run") else "primary_run"
                source = source_run(settings, native_output, override)
            command += ["--experience_index", str(source[0])]
        if condition in MENTION_CONDITIONS:
            rules = configured_path(settings, "mention_rules", data / "verified-mentions.json")
            command += ["--mention_rules", str(rules)]
        if condition == "no-auxiliary-signal":
            _, results = source_run(settings, native_output, "primary_run")
            command += ["--source_results", str(results)]
        prompt = settings.get("workflow_prompts", {}).get(CONDITIONS[condition].workflow)
        if prompt and experiment != "relaxed":
            command += ["--workflow_prompt", str((ROOT / prompt).resolve())]
        yield command


def main():
    args = arguments()
    try:
        settings = json.loads(args.config.read_text(encoding="utf-8"))
        planned = list(commands(args, settings))
        env = os.environ.copy()
        if settings.get("base_url"):
            env.setdefault("DXEVOLVE_BASE_URL", settings["base_url"])
        for command in planned:
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=ROOT, env=env, check=True)
    except FileNotFoundError as error:
        sys.exit(f"{error}. Copy scripts/experiments.example.json to scripts/experiments.local.json if needed.")
    except ValueError as error:
        sys.exit(str(error))
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)


if __name__ == "__main__":
    main()
