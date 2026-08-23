import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tools.release_log_audit import audit_experience_retrievals, audit_trajectory, iter_trace_records


def action(tool, action_input, log=""):
    return SimpleNamespace(
        tool=tool,
        tool_input={"action_input": action_input},
        log=log,
    )


class ReleaseLogAuditTest(unittest.TestCase):
    def test_future_patient_finding_in_search_query_is_flagged(self):
        trace = {
            "input": "Four days of right upper quadrant pain.",
            "intermediate_steps": [
                (
                    action("Imaging", {"region": "Abdomen", "modality": "Ultrasound"}),
                    "Abdomen Ultrasound: gallstones.",
                ),
                (
                    action(
                        "Experience Search",
                        "acute cholecystitis gallbladder wall edema papillary stenosis from passed stones",
                    ),
                    "Experience result.",
                ),
                (
                    action("Imaging", {"region": "Biliary Tract", "modality": "MRCP"}),
                    "Biliary Tract MRCP: acute cholecystitis; gallbladder wall edema; papillary stenosis from passed stones.",
                ),
            ],
        }
        report = audit_trajectory(trace)
        self.assertEqual(report["status"], "leak")
        self.assertTrue(any("gallbladder wall edema" in item["phrase"] for item in report["findings"]))
        self.assertTrue(any(item["first_release_step"] == 3 for item in report["findings"]))

    def test_future_finding_in_model_thought_is_flagged(self):
        trace = {
            "input": "Abdominal pain.",
            "intermediate_steps": [
                (
                    action("Experience Search", "biliary disease", "Thought: MRCP shows papillary stenosis."),
                    "Experience result.",
                ),
                (
                    action("Imaging", {"region": "Biliary Tract", "modality": "MRCP"}),
                    "Biliary Tract MRCP: papillary stenosis from passed stones.",
                ),
            ],
        }
        report = audit_trajectory(trace)
        self.assertEqual(report["status"], "leak")
        self.assertTrue(any(item["field"] == "action_log" for item in report["findings"]))

    def test_reusing_released_finding_is_clean(self):
        trace = {
            "input": "Right upper quadrant pain.",
            "intermediate_steps": [
                (
                    action("Imaging", {"region": "Abdomen", "modality": "Ultrasound"}),
                    "Abdomen Ultrasound: gallstones and gallbladder wall edema.",
                ),
                (
                    action("Experience Search", "gallstones gallbladder wall edema"),
                    "Experience result.",
                ),
            ],
        }
        self.assertTrue(audit_trajectory(trace)["clean"])

    def test_requested_scan_name_is_not_an_observed_result(self):
        trace = {
            "input": "Abdominal pain.",
            "intermediate_steps": [
                (
                    action("Imaging", {"region": "Abdomen", "modality": "CT"}),
                    "Abdomen CT: no acute abnormality.",
                )
            ],
        }
        report = audit_trajectory(trace)
        self.assertTrue(report["clean"], report["findings"])

    def test_pickle_stream_loader_accepts_run_format(self):
        trace = {"input": "Pain.", "intermediate_steps": []}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.pkl"
            with path.open("wb") as handle:
                pickle.dump({"patient-1": trace}, handle)
                pickle.dump({"patient-2": trace}, handle)
            records = list(iter_trace_records(path))
        self.assertEqual([record_id for record_id, _ in records], ["patient-1", "patient-2"])

    def test_stored_release_log_is_verified_against_trace(self):
        trace = {
            "input": "Pain.",
            "intermediate_steps": [
                (action("Physical Examination", None), "No fever.")
            ],
        }
        trace["release_log"] = audit_trajectory(trace)["release_log"]
        self.assertTrue(audit_trajectory(trace)["stored_release_log_consistent"])
        trace["release_log"]["events"][1]["text"] = "tampered"
        report = audit_trajectory(trace)
        self.assertFalse(report["stored_release_log_consistent"])
        self.assertIn("events", report["stored_release_log_mismatches"])

    def test_synthetic_trajectory_schema_is_supported(self):
        trace = {
            "case_id": "synthetic-1",
            "initial_presentation": "Right upper quadrant pain.",
            "trajectory": [
                {
                    "action": "Imaging",
                    "action_input": "Right upper-quadrant ultrasound",
                    "observation": "Ultrasound shows gallstones and wall thickening.",
                },
                {
                    "action": "Experience Search",
                    "action_input": "gallstones and wall thickening",
                    "observation": "Relevant experience.",
                },
            ],
        }
        report = audit_trajectory(trace)
        self.assertTrue(report["clean"], report["findings"])

    def test_source_case_reconstructs_patient_release_content(self):
        trace = {
            "trace_id": "case-source",
            "input": "Right upper quadrant pain.",
            "intermediate_steps": [
                (
                    action("Experience Search", "papillary stenosis from passed stones"),
                    "Relevant experience.",
                ),
                (
                    action("Imaging", {"region": "Biliary Tract", "modality": "MRCP"}),
                    "stored observation",
                ),
            ],
        }
        source_case = {
            "Patient History": "Right upper quadrant pain.",
            "Radiology": [
                {
                    "Region": "Biliary Tract",
                    "Modality": "MRCP",
                    "Report": "Papillary stenosis from passed stones.",
                }
            ],
        }
        report = audit_trajectory(trace, source_case=source_case)
        self.assertEqual(report["status"], "leak")
        self.assertTrue(report["source_case_loaded"])

    def test_experience_retrieval_rejects_current_and_future_cases(self):
        trace = {
            "trace_id": "case-2",
            "experience_audit_context": {
                "current_case_id": "case-2",
                "available_exp_seq": 2,
            },
            "experience_retrieval_records": [
                {
                    "query": "biliary pain",
                    "results": [
                        {"case_id": "case-1", "exp_seq": 0},
                        {"case_id": "case-2", "exp_seq": 1},
                        {"case_id": "case-3", "exp_seq": 2},
                    ],
                }
            ],
        }
        report = audit_experience_retrievals(trace)
        self.assertEqual(report["status"], "leak")
        reasons = {reason for finding in report["findings"] for reason in finding["reasons"]}
        self.assertIn("current_case_retrieved_as_experience", reasons)
        self.assertIn("future_or_unreleased_exp_seq", reasons)

    def test_case_id_in_experience_query_is_reported(self):
        trace = {
            "trace_id": "case-9",
            "experience_audit_context": {"current_case_id": "case-9", "available_exp_seq": 9},
            "experience_retrieval_records": [
                {"query": "similar case-42 biliary case", "results": [{"case_id": "case-42", "exp_seq": 2}]}
            ],
        }
        report = audit_experience_retrievals(trace)
        self.assertEqual(report["status"], "leak")
        reasons = {reason for finding in report["findings"] for reason in finding["reasons"]}
        self.assertIn("retrieved_case_id_appears_in_query", reasons)

    def test_experience_retrieval_without_provenance_is_unverifiable(self):
        trace = {
            "trace_id": "case-1",
            "experience_audit_context": {"current_case_id": "case-1", "available_exp_seq": 1},
            "experience_retrieval_records": [{"query": "pain", "results": [{"score": 0.1}]}],
        }
        report = audit_experience_retrievals(trace)
        self.assertEqual(report["status"], "unverifiable")
        self.assertFalse(report["clean"])

    def test_source_input_manifest_detects_future_case_without_explicit_id(self):
        trace = {
            "trace_id": "case-current",
            "experience_audit_context": {
                "current_case_id": "case-current",
                "available_exp_seq": 1,
                "evaluation_order": 1,
            },
            "experience_case_manifest": [
                {"case_id": "case-before", "evaluation_order": 0, "input": "before"},
                {"case_id": "case-current", "evaluation_order": 1, "input": "current"},
            ],
            "experience_retrieval_records": [],
        }
        future_input = "future patient's exact input"
        trace["experience_case_manifest"].append(
            {
                "case_id": "case-future",
                "evaluation_order": 2,
                "input": future_input,
            }
        )
        trace["experience_retrieval_records"] = [
            {"query": "similar case", "results": [{"input": future_input, "score": 0.1}]}
        ]
        report = audit_experience_retrievals(trace)
        self.assertEqual(report["status"], "leak")
        self.assertEqual(report["findings"][0]["case_id"], "case-future")
        self.assertTrue(report["findings"][0]["provenance_inferred_from_source_input"])


if __name__ == "__main__":
    unittest.main()
