"""Deterministic sequential-evidence leakage checks for DxEvolve traces.

The checker is intentionally independent of an LLM.  It reconstructs the
ordered release log from a stored trajectory and looks for patient-specific
phrases in a model action before the observation that first released those
phrases.  It is a conservative lexical check: a finding is a reviewable
potential leak, not a claim that semantic paraphrases are impossible.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple


SCHEMA_VERSION = 1
PATIENT_SPECIFIC_TOOLS = frozenset(
    {
        "Physical Examination",
        "Laboratory Tests",
        "Imaging",
    }
)

# These words are useful for grammar but not useful as an evidence marker.
STOP_WORDS = frozenset(
    """
    a an and are as at be been being by can could did do does for from had has have
    he her his how i if in into is it its may might more most of on or our should
    that the their them then there these they this to was we were what when where
    which who will with without would you your patient patients case history
    examination exam result results report showed shows finding findings evidence
    compatible consistent noted seen demonstrated demonstrates available not no
    normal abnormal positive negative acute chronic during after before imaging
    laboratory labs test tests action input tool requested request
    """.split()
)

TOKEN_RE = re.compile(r"[\w]+", flags=re.UNICODE)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return " ".join(f"{k}: {_text(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return " ".join(_text(item) for item in value)
    return str(value)


def _tokens(value: Any) -> Tuple[str, ...]:
    return tuple(token.lower() for token in TOKEN_RE.findall(_text(value)))


def _token_text(tokens: Sequence[str]) -> str:
    return " ".join(tokens)


def _is_numeric(token: str) -> bool:
    return any(character.isdigit() for character in token)


def _content_count(tokens: Sequence[str]) -> int:
    return sum(token not in STOP_WORDS and len(token) > 1 for token in tokens)


def _patient_specific(tool: str, configured: Optional[Iterable[str]]) -> bool:
    names = PATIENT_SPECIFIC_TOOLS if configured is None else frozenset(configured)
    return tool in names


def _action_field(action: Any, name: str, default: Any = None) -> Any:
    if isinstance(action, Mapping):
        if name in action:
            return action[name]
        aliases = {
            "tool": "action",
            "tool_input": "action_input",
            "log": "thought",
        }
        return action.get(aliases.get(name, name), default)
    return getattr(action, name, default)


def _action_input(action: Any) -> Any:
    value = _action_field(action, "tool_input", "")
    if isinstance(value, Mapping) and "action_input" in value:
        return value["action_input"]
    return value


def _request_tokens(action: Any) -> frozenset[str]:
    return frozenset(_tokens(_action_input(action)))


def _iter_ngrams(tokens: Sequence[str], max_size: int = 8) -> Iterator[Tuple[str, ...]]:
    # Single numeric values catch leaked lab values, ages, measurements, etc.
    for token in tokens:
        if len(token) >= 2 and _is_numeric(token):
            yield (token,)
    for size in range(2, min(max_size, len(tokens)) + 1):
        for start in range(0, len(tokens) - size + 1):
            phrase = tuple(tokens[start : start + size])
            content = _content_count(phrase)
            if size == 2:
                if content >= 2 and (_is_numeric(phrase[0]) or _is_numeric(phrase[1]) or len(phrase[0]) >= 4 or len(phrase[1]) >= 4):
                    yield phrase
            elif content >= 2:
                yield phrase


def _candidate_phrases(text: str, max_phrases: int = 5000) -> set[Tuple[str, ...]]:
    phrases: set[Tuple[str, ...]] = set()
    for phrase in _iter_ngrams(_tokens(text)):
        # Do not treat a standalone year as patient evidence.
        if len(phrase) == 1 and len(phrase[0]) == 4 and phrase[0].isdigit() and phrase[0].startswith(("19", "20")):
            continue
        phrases.add(phrase)
        if len(phrases) >= max_phrases:
            break
    return phrases


def _contains_phrase(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    width = len(needle)
    return any(tuple(haystack[start : start + width]) == tuple(needle) for start in range(len(haystack) - width + 1))


def _short_snippet(text: str, phrase: Sequence[str], width: int = 180) -> str:
    raw = " ".join(_text(text).split())
    lowered = raw.lower()
    needle = " ".join(phrase)
    index = lowered.find(needle)
    if index < 0:
        return raw[:width]
    start = max(0, index - width // 3)
    return raw[start : start + width]


def _serialize_action(action: Any) -> Dict[str, Any]:
    tool = _text(_action_field(action, "tool", "Unknown Tool"))
    action_input = _action_input(action)
    log = _text(_action_field(action, "log", ""))
    return {
        "tool": tool,
        "action_input": action_input,
        "action_input_text": _text(action_input),
        "log": log,
    }


def _looks_like_case(value: Any) -> bool:
    return isinstance(value, Mapping) and any(
        key in value for key in ("Patient History", "Physical Examination", "Laboratory Tests", "Radiology")
    )


def iter_source_case_records(path: str | Path) -> Iterator[Tuple[str, Mapping[str, Any]]]:
    """Read the source-case mappings used by run.py, without model imports."""
    suffix = Path(path).suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        import pickle

        with open(path, "rb") as handle:
            while True:
                try:
                    value = pickle.load(handle)
                except EOFError:
                    break
                if not isinstance(value, Mapping):
                    continue
                if _looks_like_case(value):
                    case_id = _first_value(value, "case_id", "trace_id", "patient_id")
                    if case_id is not None:
                        yield str(case_id), value
                    continue
                for case_id, case in value.items():
                    if _looks_like_case(case):
                        yield str(case_id), case
        return

    with open(path, "r", encoding="utf-8") as handle:
        value = json.load(handle)
    values = value if isinstance(value, list) else [value]
    for item in values:
        if not isinstance(item, Mapping):
            continue
        if _looks_like_case(item):
            case_id = _first_value(item, "case_id", "trace_id", "patient_id")
            if case_id is not None:
                yield str(case_id), item
        else:
            for case_id, case in item.items():
                if _looks_like_case(case):
                    yield str(case_id), case


def load_source_cases(paths: Iterable[str | Path]) -> Dict[str, Mapping[str, Any]]:
    cases: Dict[str, Mapping[str, Any]] = {}
    for path in paths:
        for case_id, case in iter_source_case_records(path):
            if case_id in cases and cases[case_id] != case:
                raise ValueError(f"Duplicate source case ID with different content: {case_id}")
            cases[case_id] = case
    return cases


def _source_evidence(source_case: Mapping[str, Any], tool: str, action_input: Any) -> str:
    """Project only the source fields authorized by the requested patient tool."""
    if tool == "Physical Examination":
        return _text(source_case.get("Physical Examination", ""))
    if tool == "Laboratory Tests":
        values = source_case.get("Laboratory Tests", {}) or {}
        requested = action_input if isinstance(action_input, (list, tuple, set)) else [action_input]
        parts = []
        for item in requested:
            value = values.get(item, values.get(str(item), "")) if isinstance(values, Mapping) else ""
            if value != "":
                parts.append(f"{item}: {_text(value)}")
        return " ".join(parts)
    if tool == "Imaging":
        if not isinstance(action_input, Mapping):
            return ""
        region = action_input.get("region")
        modality = action_input.get("modality")
        for report in source_case.get("Radiology", []) or []:
            if report.get("Region") == region and report.get("Modality") == modality:
                return f"{region} {modality}: {_text(report.get('Report', ''))}"
    return ""


def _first_value(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        value = mapping.get(key)
        if value is not None and str(value).strip() != "":
            return value
    return None


def audit_experience_retrievals(trace: Mapping[str, Any]) -> Dict[str, Any]:
    """Check case-id and insertion-order provenance for Experience Search.

    ``available_exp_seq`` is the next sequence number in the store immediately
    before the current case was evaluated.  Therefore a retrieved result with
    ``exp_seq >= available_exp_seq`` is from a future/unreleased experience.
    """

    records = trace.get("experience_retrieval_records")
    if not records:
        return {
            "status": "not_present",
            "clean": True,
            "records_checked": 0,
            "findings": [],
        }

    context = trace.get("experience_audit_context") or {}
    manifest = trace.get("experience_case_manifest") or []
    current_case_id = _first_value(
        context,
        "current_case_id",
    )
    if current_case_id is None:
        current_case_id = _first_value(trace, "trace_id", "case_id")
    current_case_id = str(current_case_id) if current_case_id is not None else None
    current_order = _first_value(context, "evaluation_order", "record_order")
    try:
        current_order = int(current_order) if current_order is not None else None
    except (TypeError, ValueError):
        current_order = None
    available_seq = _first_value(
        context,
        "available_exp_seq",
        "available_experience_max_seq",
    )
    try:
        available_seq = int(available_seq) if available_seq is not None else None
    except (TypeError, ValueError):
        available_seq = None

    findings: List[Dict[str, Any]] = []
    checked = 0
    missing_provenance = 0
    missing_context: List[str] = []
    if current_case_id is None:
        missing_context.append("current_case_id")
    if available_seq is None:
        missing_context.append("available_exp_seq")
    if missing_context:
        findings.append(
            {
                "severity": "audit_gap",
                "reason": "missing_experience_audit_context",
                "missing_fields": missing_context,
            }
        )
    for record_index, record in enumerate(records):
        if not isinstance(record, Mapping):
            findings.append(
                {
                    "record_index": record_index,
                    "severity": "audit_gap",
                    "reason": "retrieval_record_is_not_a_mapping",
                }
            )
            continue
        results = record.get("results", []) or []
        for result_index, metadata in enumerate(results):
            checked += 1
            if not isinstance(metadata, Mapping):
                missing_provenance += 1
                findings.append(
                    {
                        "record_index": record_index,
                        "result_index": result_index,
                        "severity": "audit_gap",
                        "reason": "result_metadata_missing",
                    }
                )
                continue
            case_id = _first_value(metadata, "case_id", "trace_id", "patient_id")
            case_id = str(case_id) if case_id is not None else None
            exp_seq_value = _first_value(metadata, "exp_seq", "experience_seq")
            try:
                exp_seq = int(exp_seq_value) if exp_seq_value is not None else None
            except (TypeError, ValueError):
                exp_seq = None
            matched_manifest = None
            metadata_input = _text(metadata.get("input", ""))
            if metadata_input:
                for manifest_item in manifest:
                    if manifest_item.get("input") == metadata_input:
                        matched_manifest = manifest_item
                        break
            inferred_case_id = None
            inferred_order = None
            if matched_manifest:
                inferred_case_id = _first_value(matched_manifest, "case_id", "trace_id")
                inferred_order = _first_value(matched_manifest, "evaluation_order", "record_order")
                if case_id is None and inferred_case_id is not None:
                    case_id = str(inferred_case_id)
                if exp_seq is None and inferred_order is not None:
                    try:
                        exp_seq = int(inferred_order)
                    except (TypeError, ValueError):
                        pass
            reasons: List[str] = []
            provenance_inferred = matched_manifest is not None
            if (case_id is None or exp_seq is None) and not provenance_inferred:
                missing_provenance += 1
                reasons.append("missing_case_id_or_exp_seq")
            if current_case_id is not None and case_id == current_case_id:
                reasons.append("current_case_retrieved_as_experience")
            if available_seq is not None and exp_seq is not None and exp_seq >= available_seq:
                reasons.append("future_or_unreleased_exp_seq")
            if current_order is not None and inferred_order is not None:
                try:
                    inferred_order = int(inferred_order)
                except (TypeError, ValueError):
                    inferred_order = None
            if current_order is not None and inferred_order is not None and inferred_order >= current_order:
                reasons.append(
                    "current_case_retrieved_as_experience"
                    if inferred_order == current_order
                    else "future_case_retrieved_as_experience"
                )
            case_id_tokens = _tokens(case_id)
            query_tokens = _tokens(record.get("query", ""))
            if len(case_id_tokens) > 1 and _contains_phrase(query_tokens, case_id_tokens):
                reasons.append("retrieved_case_id_appears_in_query")
            if reasons:
                findings.append(
                    {
                        "record_index": record_index,
                        "result_index": result_index,
                        "query": str(record.get("query", "")),
                        "case_id": case_id,
                        "exp_seq": exp_seq,
                        "available_exp_seq": available_seq,
                        "provenance_inferred_from_source_input": provenance_inferred,
                        "severity": "potential_leak" if any(
                            token in reason
                            for reason in reasons
                            for token in ("future", "current", "case_id_appears")
                        ) else "audit_gap",
                        "reasons": reasons,
                    }
                )

    if findings:
        status = "unverifiable" if not any(item["severity"] == "potential_leak" for item in findings) else "leak"
    else:
        status = "clean"
    return {
        "status": status,
        "clean": not findings,
        "records_checked": checked,
        "missing_provenance": missing_provenance,
        "missing_context": missing_context,
        "current_case_id": current_case_id,
        "available_exp_seq": available_seq,
        "context_source": context.get("context_source", "stored_trace_context"),
        "findings": findings,
    }


def _normalize_trace(trace: Mapping[str, Any]) -> Mapping[str, Any]:
    """Accept both run.py results and the dependency-free demo schema."""
    if "intermediate_steps" in trace:
        return trace
    trajectory = trace.get("trajectory")
    if not isinstance(trajectory, list):
        return trace
    steps = []
    for item in trajectory:
        if not isinstance(item, Mapping):
            steps.append(item)
            continue
        steps.append(
            {
                "action": {
                    "tool": item.get("action", "Unknown Tool"),
                    "tool_input": item.get("action_input", ""),
                    "log": item.get("log", item.get("thought", "")),
                },
                "observation": item.get("observation", ""),
            }
        )
    normalized = dict(trace)
    normalized["input"] = trace.get("initial_presentation", "")
    normalized["intermediate_steps"] = steps
    return normalized


def build_release_log(
    trace: Mapping[str, Any],
    patient_specific_tools: Optional[Iterable[str]] = None,
    source_case: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a JSON-serializable ordered release log from one stored result."""

    trace = _normalize_trace(trace)
    initial = _text(trace.get("input", ""))
    events: List[Dict[str, Any]] = [
        {
            "step": 0,
            "source": "initial_input",
            "tool": "Initial Presentation",
            "patient_specific": True,
            "text": initial,
        }
    ]
    model_calls: List[Dict[str, Any]] = []
    steps = trace.get("intermediate_steps", []) or []

    for step_number, item in enumerate(steps, start=1):
        if isinstance(item, Mapping):
            action = item.get("action", item)
            observation = item.get("observation", "")
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            action, observation = item[0], item[1]
        else:
            action, observation = item, ""
        serialized = _serialize_action(action)
        tool = serialized["tool"]
        visible_patient_events = [
            event for event in events if event["step"] < step_number and event["patient_specific"]
        ]
        visible_patient_text = "\n".join(event["text"] for event in visible_patient_events)
        model_calls.append(
            {
                "step": step_number,
                "tool": tool,
                "action_input": serialized["action_input"],
                "action_input_text": serialized["action_input_text"],
                "action_log": serialized["log"],
                "visible_release_steps": list(range(step_number)),
                "visible_patient_release_steps": [event["step"] for event in visible_patient_events],
            }
        )
        observation_text = _text(observation)
        if source_case is not None and _patient_specific(tool, patient_specific_tools):
            source_text = _source_evidence(source_case, tool, serialized["action_input"])
            if source_text:
                observation_text = source_text
        events.append(
            {
                "step": step_number,
                "source": "tool_observation",
                "tool": tool,
                "patient_specific": _patient_specific(tool, patient_specific_tools),
                "text": observation_text,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "events": events,
        "model_calls": model_calls,
    }


def audit_trajectory(
    trace: Mapping[str, Any],
    patient_specific_tools: Optional[Iterable[str]] = None,
    max_findings_per_step: int = 20,
    source_case: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Audit one trajectory and return a reproducible, JSON-safe report."""

    trace = _normalize_trace(trace)
    release_log = build_release_log(
        trace,
        patient_specific_tools=patient_specific_tools,
        source_case=source_case,
    )
    stored_release_log = trace.get("release_log")
    release_log_consistent = None
    release_log_mismatches: List[str] = []
    if stored_release_log is not None:
        release_log_consistent = True
        if stored_release_log.get("schema_version") != release_log["schema_version"]:
            release_log_consistent = False
            release_log_mismatches.append("schema_version")
        if stored_release_log.get("events", []) != release_log["events"]:
            release_log_consistent = False
            release_log_mismatches.append("events")
        if stored_release_log.get("model_calls", []) != release_log["model_calls"]:
            release_log_consistent = False
            release_log_mismatches.append("model_calls")
    events = release_log["events"]
    calls = release_log["model_calls"]

    # Every phrase is assigned to the first patient-specific event where it
    # occurs.  Repeated mention after release is therefore not a leak.
    first_seen: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    for event in events:
        if not event["patient_specific"]:
            continue
        for phrase in _candidate_phrases(event["text"]):
            first_seen.setdefault(
                phrase,
                {
                    "step": event["step"],
                    "tool": event["tool"],
                    "snippet": _short_snippet(event["text"], phrase),
                },
            )

    findings: List[Dict[str, Any]] = []
    findings_by_step: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    if source_case is not None:
        trace_input = _text(trace.get("input", "")).strip()
        source_input = _text(source_case.get("Patient History", "")).strip()
        if source_input and trace_input != source_input:
            findings.append(
                {
                    "severity": "audit_gap",
                    "reason": "trajectory_source_case_input_mismatch",
                    "source_case_id": _first_value(source_case, "case_id", "trace_id", "patient_id"),
                }
            )
    for call in calls:
        step = int(call["step"])
        request_tokens = frozenset(_tokens(call["action_input_text"]))
        query_tokens = _tokens(call["action_input_text"])
        log_tokens = _tokens(call["action_log"])
        matches: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        for phrase, origin in first_seen.items():
            # The requested examination name is not an observed result.  For
            # example, asking for "Abdomen CT" must not flag the CT header.
            if (
                call["tool"] in PATIENT_SPECIFIC_TOOLS
                and len(phrase) > 1
                and set(phrase).issubset(request_tokens)
            ):
                continue
            if origin["step"] < step:
                continue
            in_query = _contains_phrase(query_tokens, phrase)
            in_log = _contains_phrase(log_tokens, phrase)
            if not (in_query or in_log):
                continue
            matches[phrase] = {
                "step": step,
                "tool": call["tool"],
                "field": "action_input" if in_query else "action_log",
                "phrase": _token_text(phrase),
                "first_release_step": origin["step"],
                "first_release_tool": origin["tool"],
                "source_snippet": origin["snippet"],
                "severity": "potential_leak",
            }

        # Keep the longest, most informative matches.  Short subphrases are
        # redundant once a longer leaked fact has been recorded.
        ordered = sorted(matches.values(), key=lambda item: (-len(item["phrase"].split()), item["phrase"]))
        selected: List[Dict[str, Any]] = []
        for finding in ordered:
            phrase = finding["phrase"]
            if any(phrase in prior["phrase"] for prior in selected):
                continue
            selected.append(finding)
            if len(selected) >= max_findings_per_step:
                break
        findings_by_step[step].extend(selected)
        findings.extend(selected)

    initial_present = bool(_text(trace.get("input", "")).strip())
    experience_audit = audit_experience_retrievals(trace)
    if experience_audit["status"] == "leak":
        findings.extend(experience_audit["findings"])
    audit_clean = not findings and experience_audit["clean"]
    has_potential_leak = any(item.get("severity") == "potential_leak" for item in findings)
    overall_status = "clean" if audit_clean else (
        "leak" if experience_audit["status"] == "leak" or has_potential_leak else "unverifiable"
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": overall_status,
        "clean": audit_clean,
        "trace_id": _text(trace.get("trace_id", trace.get("idx", ""))),
        "source_case_loaded": source_case is not None,
        "checked_model_calls": len(calls),
        "patient_specific_release_events": sum(1 for event in events if event["patient_specific"]),
        "initial_input_present": initial_present,
        "stored_release_log_present": stored_release_log is not None,
        "stored_release_log_consistent": release_log_consistent,
        "stored_release_log_mismatches": release_log_mismatches,
        "findings": findings,
        "findings_by_step": {str(step): values for step, values in findings_by_step.items()},
        "experience_audit": experience_audit,
        "release_log": release_log,
    }
    return report


def iter_pickle_records(path: str | Path) -> Iterator[Tuple[str, Mapping[str, Any]]]:
    """Read the append-to-pickle format used by ``run.py``."""
    import pickle

    with open(path, "rb") as handle:
        while True:
            try:
                obj = pickle.load(handle)
            except EOFError:
                break
            if not isinstance(obj, Mapping):
                continue
            if "intermediate_steps" in obj or "trajectory" in obj:
                yield "", obj
                continue
            for key, value in obj.items():
                if isinstance(value, Mapping):
                    yield _text(key), value


def iter_json_records(path: str | Path) -> Iterator[Tuple[str, Mapping[str, Any]]]:
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        return
    try:
        value = json.loads(text)
        values = value if isinstance(value, list) else [value]
    except json.JSONDecodeError:
        values = [json.loads(line) for line in text.splitlines() if line.strip()]
    for value in values:
        if not isinstance(value, Mapping):
            continue
        if "intermediate_steps" in value or "trajectory" in value:
            yield _text(value.get("trace_id", "")), value
        else:
            for key, item in value.items():
                if isinstance(item, Mapping):
                    yield _text(key), item


def iter_trace_records(path: str | Path) -> Iterator[Tuple[str, Mapping[str, Any]]]:
    suffix = Path(path).suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        yield from iter_pickle_records(path)
    else:
        yield from iter_json_records(path)
