"""Article conditions, cohort inputs and evidence formatting."""

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Condition:
    workflow: str = "dcr"
    experience: str = "none"
    literature: bool = False


CONDITIONS = {
    "cdm": Condition("cdm"),
    "react": Condition("react"),
    "no-dcp": Condition(experience="empty", literature=True),
    "dxevolve": Condition(experience="native", literature=True),
    "fi": Condition("fi"),
    "fi-dcp": Condition("fi", "native"),
    "cdm-dcp": Condition("cdm", "native"),
    "raw-case": Condition(experience="raw-case", literature=True),
    "label-only": Condition(experience="label-only", literature=True),
    "mention-masking": Condition(experience="mention-masking", literature=True),
    "category-discordant": Condition(experience="category-discordant", literature=True),
    "test-ordering-only": Condition(experience="test-ordering-only", literature=True),
    "diagnostic-decision-only": Condition(experience="diagnostic-decision-only", literature=True),
    "no-auxiliary-signal": Condition(experience="no-auxiliary-signal", literature=True),
    "dcp-only": Condition(experience="native"),
}


CDM_TEMPLATE = """{system_tag_start}You are a medical assistant. Diagnose the patient using the initial history and the available clinical findings. Start the workup with a physical examination. Use laboratory tests and imaging as indicated. Evidence is returned after each request.
{tool_instructions}
When you have enough evidence, return a single Final Diagnosis.{system_tag_end}{user_tag_start}
Patient History:
{input}{user_tag_end}{ai_tag_start}
Thought:{agent_scratchpad}"""

REACT_TEMPLATE = """{system_tag_start}Solve the diagnosis by alternating reasoning, actions and observations. In Thought, reason about the current evidence and what to investigate next. Select one action and wait for the environment to supply the Observation. Use the observation in your next Thought.
{tool_instructions}
When ready, give a Thought followed by a single Final Diagnosis.{system_tag_end}{user_tag_start}
Patient History:
{input}{user_tag_end}{ai_tag_start}
Thought:{agent_scratchpad}"""

TOOL_INSTRUCTIONS = """For each request, output Thought, Action and Action Input on separate lines. Use one of: {tools}. For Laboratory Tests, specify test names. For Imaging, specify region and modality. Never write an Observation yourself."""


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_by_manifest(records, path):
    manifest = read_json(path)
    keys = {str(key): key for key in records}
    accrual = [str(key) for key in manifest["accrual"]]
    evaluation = [str(key) for key in manifest["evaluation"]]
    selected = accrual + evaluation
    if not evaluation or len(set(selected)) != len(selected):
        raise ValueError("Split requires a nonempty evaluation set and unique, disjoint encounter IDs.")
    missing = set(selected) - keys.keys()
    if missing:
        raise ValueError(f"Split contains {len(missing)} encounter IDs absent from the input data.")
    return [(keys[key], records[keys[key]]) for key in selected], len(accrual)


def load_external(root, language, pathologies):
    records, references = {}, {}
    for row in read_json(Path(root) / "encounters.json"):
        category = row["pathology"]
        if category not in pathologies:
            continue
        encounter_id = str(row["id"])
        if encounter_id in records:
            raise ValueError(f"Duplicate external encounter ID: {encounter_id}")
        evidence = row[language]
        if not isinstance(evidence["Laboratory Tests"], str):
            raise ValueError("External Laboratory Tests must be a consolidated text field.")
        records[encounter_id] = {
            "Patient History": evidence["Patient History"],
            "Laboratory Tests": evidence["Laboratory Tests"],
            "Radiology": evidence.get("Radiology", []),
            "pathology": category,
        }
        if "Physical Examination" in evidence:
            records[encounter_id]["Physical Examination"] = evidence["Physical Examination"]
        references[encounter_id] = {
            "Discharge Diagnosis": row["reference_diagnosis"],
            "aliases": row.get("diagnosis_aliases", []),
        }
    if set(pathologies) != {record["pathology"] for record in records.values()}:
        raise ValueError("The external cohort must include each requested pathology.")
    return list(records.items()), references


def full_evidence(patient, laboratory_mapping):
    # Explicitly allowlist evidence fields, including imaging metadata used in the task.
    from utils.nlp import create_lab_test_string

    sections = [f"Patient History:\n{patient['Patient History']}"]
    physical = patient.get("Physical Examination")
    if physical:
        sections.append(f"Physical Examination:\n{physical}")
    known_tests = set(laboratory_mapping["itemid"])
    for field in ("Laboratory Tests", "Microbiology"):
        results = patient.get(field, {})
        if isinstance(results, dict):
            results = "\n".join(
                create_lab_test_string(item, laboratory_mapping, patient).strip()
                if item in known_tests else f"{item}: {value}"
                for item, value in results.items()
            )
        if results:
            sections.append(f"{field}:\n{results}")
    imaging = [f"{scan['Region']} {scan['Modality']}: {scan['Report']}"
               for scan in patient.get("Radiology", [])]
    if imaging:
        sections.append("Imaging:\n" + "\n".join(imaging))
    return "\n\n".join(sections)


def run_full_information(llm, tags, evidence, experience_search=None):
    from agents.prompts import FULL_INFO_TEMPLATE

    prompt_input = evidence
    steps = []
    if experience_search is not None:
        from agents.AgentAction import AgentAction

        observation = experience_search.invoke({"action_input": evidence})
        action = AgentAction(tool="Experience Search", tool_input={"action_input": evidence},
                             log="Single full-information retrieval", custom_parsings=0)
        steps.append((action, observation))
        prompt_input += "\n\nRetrieved experience:\n" + observation
    prompt = FULL_INFO_TEMPLATE.format(**tags, fewshot_examples="", input=prompt_input,
                                       diagnostic_criteria="")
    diagnosis = llm.invoke(prompt, stop=[]).strip()
    if not re.match(r"(?:final\s+)?diagnosis\s*:", diagnosis, re.IGNORECASE):
        diagnosis = f"Final Diagnosis: {diagnosis}"
    return {"input": evidence, "output": diagnosis, "intermediate_steps": steps}


DCP_FIELDS = ("Experience Pattern", "Test Ordering Experience", "Diagnostic Decision Experience")
VISIBLE_FIELD = {
    "test-ordering-only": DCP_FIELDS[1],
    "diagnostic-decision-only": DCP_FIELDS[2],
}


def restrict_summary(summary, field):
    headings = re.compile(r"^[ \t]*(?:\*\*)?(" + "|".join(DCP_FIELDS) + r")(?:\*\*)?:(?:\*\*)?[ \t]*", re.M)
    headings_found = list(headings.finditer(summary))
    for offset, match in enumerate(headings_found):
        if match.group(1) == field:
            end = headings_found[offset + 1].start() if offset + 1 < len(headings_found) else len(summary)
            return f"{field}: {summary[match.end():end].strip()}"
    raise ValueError(f"DCP summary is missing {field}.")


def mention_transform(rules_path, condition):
    replacements = {}
    for row in read_json(rules_path):
        mention = row["mention"].strip()
        key = mention.casefold()
        if not mention or key in replacements:
            raise ValueError("Verified mentions must be nonempty and unique.")
        if condition == "mention-masking":
            replacements[key] = "[MASKED]"
        else:
            replacement = row["replacement"].strip()
            if not replacement or row["category"] == row["replacement_category"] or key == replacement.casefold():
                raise ValueError(f"Replacement must be from a different diagnosis category: {mention}")
            replacements[key] = replacement
    if not replacements:
        raise ValueError("The verified mention list is empty.")
    alternatives = sorted(replacements, key=len, reverse=True)
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, alternatives)) + r")(?!\w)", re.I)
    return lambda text: pattern.sub(lambda match: replacements[match.group().casefold()], text)


def prepare_experience(store, experience, source_records, laboratory_mapping, rules_path):
    from tools.retrieve import ExperienceStore

    if experience in {"native", "none", "empty", "no-auxiliary-signal"}:
        return store
    if experience in {"mention-masking", "category-discordant"}:
        transform = mention_transform(rules_path, experience)
    prepared = ExperienceStore(embeddings=store.embeddings)
    entries = []
    for entry in store.documents():
        ranking_text = entry.page_content
        metadata = dict(entry.metadata)
        if experience in {"raw-case", "label-only"}:
            try:
                patient, reference = source_records[str(metadata["source_id"])]
            except KeyError as error:
                raise ValueError("Raw-case and label-only require a source-linked index. Rebuild it with --condition dxevolve.") from error
            ranking_text = full_evidence(patient, laboratory_mapping)
            label = reference["Discharge Diagnosis"]
            metadata["summary"] = label if experience == "label-only" else f"{ranking_text}\n\nReference diagnosis: {label}"
        elif experience in VISIBLE_FIELD:
            metadata["summary"] = restrict_summary(metadata["summary"], VISIBLE_FIELD[experience])
        else:
            ranking_text = transform(ranking_text)
            metadata["summary"] = transform(metadata["summary"])
        entries.append((ranking_text, metadata))
    if entries:
        prepared.replace_documents(entries)
    return prepared


def external_feedback(source, result, category):
    # The external cohort has a prespecified category and optional adjudicated aliases.
    diagnosis = re.search(r"(?:Final\s+)?Diagnosis:\s*([^\n]+)", result["output"], re.I)
    answer = diagnosis.group(1).strip() if diagnosis else ""
    terms = [category.replace("-", " "), source["Discharge Diagnosis"], *source["aliases"]]
    from utils.nlp import keyword_positive

    match = any(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", answer, re.I)
                and keyword_positive(answer.lower(), term.lower()) for term in terms if term)
    return {"scores": {"Gracious Diagnosis": int(match)}, "answers": {"Diagnosis": answer}}
