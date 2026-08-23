#!/usr/bin/env python3
"""Audit stored DxEvolve trajectories for sequential evidence leakage.

Examples:
  python audit_release_log.py --input new_logs/run/results.pkl
  python audit_release_log.py --input results.pkl --output audit.jsonl --fail-on-leak
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tools.release_log_audit import audit_trajectory, iter_trace_records, load_source_cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Stored .pkl, .jsonl, or .json trajectory file.")
    parser.add_argument("--output", help="Write one JSON audit report per trace.")
    parser.add_argument(
        "--source-case-file",
        action="append",
        default=[],
        help="Source-case pickle/JSON used by the evaluation; may be repeated.",
    )
    parser.add_argument("--fail-on-leak", action="store_true", help="Exit 2 if any potential leak is found.")
    args = parser.parse_args()

    records = list(iter_trace_records(args.input))
    source_cases = load_source_cases(args.source_case_file)
    manifest = []
    for position, (record_id, trace) in enumerate(records):
        manifest.append(
            {
                "case_id": record_id or trace.get("trace_id", trace.get("case_id")),
                "evaluation_order": position,
                "input": str(trace.get("input", trace.get("initial_presentation", ""))),
            }
        )

    reports = []
    leak_count = 0
    inconsistent_log_count = 0
    unverifiable_count = 0
    trace_count = 0
    for position, (record_id, trace) in enumerate(records):
        trace_count += 1
        enriched = dict(trace)
        if record_id and not enriched.get("trace_id"):
            enriched["trace_id"] = record_id
        if enriched.get("experience_retrieval_records") and not enriched.get("experience_audit_context"):
            # The standard run writes append-to-pickle records in evaluation
            # order.  Use that order only as an explicit post-hoc inference;
            # the report labels it so a reviewer can replace it with a
            # stronger manifest when one is available.
            enriched["experience_audit_context"] = {
                "current_case_id": record_id or enriched.get("trace_id"),
                "available_exp_seq": position,
                "evaluation_order": position,
                "context_source": "inferred_append_order",
            }
        if enriched.get("experience_retrieval_records"):
            enriched["experience_case_manifest"] = manifest
        source_case_id = record_id or enriched.get("trace_id") or enriched.get("case_id")
        source_case = source_cases.get(str(source_case_id)) if source_case_id is not None else None
        report = audit_trajectory(enriched, source_case=source_case)
        if source_cases and source_case is None:
            report["status"] = "unverifiable"
            report["clean"] = False
            report["findings"].append(
                {
                    "severity": "audit_gap",
                    "reason": "source_case_id_not_found",
                    "trace_id": report["trace_id"] or record_id,
                }
            )
        reports.append(report)
        if report["status"] == "leak":
            leak_count += 1
        if report["stored_release_log_consistent"] is False:
            inconsistent_log_count += 1
        if report["status"] == "unverifiable":
            unverifiable_count += 1
        print(
            f"{report['trace_id'] or record_id or trace_count}: "
            f"{report['status']} ({len(report['findings'])} potential findings)",
            file=sys.stderr,
        )

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for report in reports:
                handle.write(json.dumps(report, ensure_ascii=False, sort_keys=True) + "\n")

    summary = {
        "traces": trace_count,
        "traces_with_potential_leak": leak_count,
        "traces_with_inconsistent_stored_release_log": inconsistent_log_count,
        "traces_with_unverifiable_experience_provenance": unverifiable_count,
    }
    print(json.dumps(summary, ensure_ascii=False), file=sys.stderr)
    if args.fail_on_leak and (leak_count or inconsistent_log_count or unverifiable_count):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
