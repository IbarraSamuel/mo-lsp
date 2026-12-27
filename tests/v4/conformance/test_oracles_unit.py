#!/usr/bin/env python3
"""Unit tests for Python oracle and lit harness helpers.

Covers:
  - `test_lifetimes_suite.is_deprecation_message` and `classify_message`
    (20 positive and 16 negative deprecation phrasings).
  - `run_lit` multi-run category priority and history preservation across
    `run_one_split_test`, `run_one_multi_file_test`, and `run_one_test`.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFORMANCE_DIR = str(REPO_ROOT / "tests" / "v4" / "conformance")
_ORACLES_DIR = str(REPO_ROOT / "tools" / "v4_oracles")
if _CONFORMANCE_DIR not in sys.path:
    sys.path.insert(0, _CONFORMANCE_DIR)
if _ORACLES_DIR not in sys.path:
    sys.path.insert(0, _ORACLES_DIR)

import run_lit  # noqa: E402
import test_lifetimes_suite  # noqa: E402


def _make_args() -> SimpleNamespace:
    return SimpleNamespace(
        bin="/fake/checker",
        checker_flag=[],
        timeout=5.0,
        ignore_notes=False,
        include_kgen_opt=False,
    )


def _err_res(test_id: str, cls: str, category: str, details: dict[str, object]) -> dict[str, object]:
    return {
        "id": test_id,
        "classification": cls,
        "status": "fail",
        "category": category,
        "details": details,
    }


class DeprecationClassificationTests(unittest.TestCase):
    POSITIVE_MESSAGES = (
        "method 'foo' is deprecated",
        "functions are deprecated",
        "symbol was deprecated in 1.0",
        "these APIs were deprecated",
        "method 'guard' is now deprecated",
        "APIs have already been deprecated",
        "symbol has been officially deprecated",
        "alias had previously been deprecated",
        "type 'origin' is being deprecated",
        "feature is going to be deprecated",
        "feature is scheduled to be deprecated",
        "feature is expected to be deprecated",
        "feature is planned to be deprecated",
        "feature is about to be deprecated",
        "method 'linear' is marked deprecated",
        "method 'exclusivity' is marked as deprecated",
        "feature will be deprecated",
        "feature will soon be deprecated",
        "feature may be deprecated",
        "feature should officially be marked as deprecated",
    )

    NEGATIVE_MESSAGES = (
        "symbol is not deprecated",
        "symbol is never deprecated",
        "symbol is no longer deprecated",
        "symbol is not going to be deprecated",
        "symbol will not be deprecated",
        "symbol has not been deprecated",
        "origin escapes from deprecated function 'foo'",
        "invalid @deprecated attribute usage",
        "@deprecated requires a string literal",
        "identifier is_deprecated is undefined",
        "flag will_be_deprecated is unknown",
        "symbol is deprecated_value",
        "field this_is deprecated",
        "API was never marked as deprecated",
        "API has never been deprecated",
        "feature cannot be deprecated",
    )

    def test_positive_deprecation_forms(self) -> None:
        self.assertEqual(len(self.POSITIVE_MESSAGES), 20)
        for msg in self.POSITIVE_MESSAGES:
            with self.subTest(msg=msg):
                self.assertTrue(test_lifetimes_suite.is_deprecation_message(msg))
                self.assertEqual(test_lifetimes_suite.classify_message(msg), "other")

    def test_negative_deprecation_forms(self) -> None:
        self.assertEqual(len(self.NEGATIVE_MESSAGES), 16)
        for msg in self.NEGATIVE_MESSAGES:
            with self.subTest(msg=msg):
                self.assertFalse(test_lifetimes_suite.is_deprecation_message(msg))

    def test_negative_messages_keep_lifetime_categories(self) -> None:
        self.assertEqual(
            test_lifetimes_suite.classify_message(
                "origin escapes from deprecated function 'foo'"
            ),
            "origin",
        )
        self.assertEqual(
            test_lifetimes_suite.classify_message(
                "missing case in 'match' that is not deprecated"
            ),
            "match",
        )


class RunLitPriorityTests(unittest.TestCase):
    def test_cat_priority_helpers(self) -> None:
        self.assertEqual(run_lit._cat_priority("ok"), 0)
        self.assertEqual(run_lit._cat_priority("missing_expected_error"), 1)
        self.assertEqual(run_lit._cat_priority("checker_timeout"), 2)
        self.assertEqual(run_lit._cat_priority("invalid_json"), 3)
        self.assertEqual(run_lit._cat_priority("checker_crash"), 4)
        self.assertTrue(run_lit._pick_higher_priority_cat("ok", "parse_ok_rejected"))
        self.assertTrue(
            run_lit._pick_higher_priority_cat("missing_expected_error", "checker_timeout")
        )
        self.assertTrue(
            run_lit._pick_higher_priority_cat("checker_timeout", "invalid_json")
        )
        self.assertTrue(
            run_lit._pick_higher_priority_cat("invalid_json", "checker_crash")
        )
        self.assertFalse(
            run_lit._pick_higher_priority_cat("checker_crash", "invalid_json")
        )
        self.assertFalse(
            run_lit._pick_higher_priority_cat(
                "missing_expected_error", "unexpected_error"
            )
        )

    def test_split_three_runs_forward_priority_and_history(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_oracle_unit_") as td:
            suite_root = Path(td)
            test_file = suite_root / "forward.mojo"
            test_file.write_text("# expected-error {{boom}}\nfn f(): pass\n", encoding="utf-8")
            entry = {
                "id": "forward.mojo",
                "path": "forward.mojo",
                "abs_path": str(test_file),
                "runs": [
                    {"tool": "parse-mojo-isolated", "verify_diagnostics": True, "raw": "run0"},
                    {"tool": "parse-mojo-isolated", "verify_diagnostics": True, "raw": "run1"},
                    {"tool": "parse-mojo-isolated", "verify_diagnostics": True, "raw": "run2"},
                ],
            }
            responses = [
                (1, [], None),
                (-1, [], _err_res("forward.mojo", "verify_diagnostics", "checker_timeout", {"timeout_s": 5.0})),
                (0, [], _err_res("forward.mojo", "verify_diagnostics", "invalid_json", {"error": "bad json"})),
            ]
            with mock.patch.object(run_lit, "_run_checker_once", side_effect=responses):
                res = run_lit.run_one_split_test(entry, _make_args(), suite_root)

        self.assertEqual(res["status"], "fail")
        self.assertEqual(res["category"], "invalid_json")
        seg = res["segment_results"][0]
        self.assertTrue(
            {"segment", "start_line", "status", "category", "details"}.issubset(seg.keys())
        )
        self.assertEqual(seg["status"], "fail")
        self.assertEqual(seg["category"], "invalid_json")
        self.assertEqual(seg["details"], {"error": "bad json"})
        self.assertEqual(
            [r["category"] for r in seg["run_results"]],
            ["missing_expected_error", "checker_timeout", "invalid_json"],
        )
        self.assertEqual([r["run_index"] for r in seg["run_results"]], [0, 1, 2])
        self.assertEqual(
            seg["failure_categories"],
            ["missing_expected_error", "checker_timeout", "invalid_json"],
        )

    def test_split_three_runs_reverse_priority_and_history(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_oracle_unit_") as td:
            suite_root = Path(td)
            test_file = suite_root / "reverse.mojo"
            test_file.write_text("# expected-error {{boom}}\nfn f(): pass\n", encoding="utf-8")
            entry = {
                "id": "reverse.mojo",
                "path": "reverse.mojo",
                "abs_path": str(test_file),
                "runs": [
                    {"tool": "parse-mojo-isolated", "verify_diagnostics": True, "raw": "run0"},
                    {"tool": "parse-mojo-isolated", "verify_diagnostics": True, "raw": "run1"},
                    {"tool": "parse-mojo-isolated", "verify_diagnostics": True, "raw": "run2"},
                ],
            }
            responses = [
                (-11, [], _err_res("reverse.mojo", "verify_diagnostics", "checker_crash", {"signal": 11})),
                (0, [], _err_res("reverse.mojo", "verify_diagnostics", "invalid_json", {"error": "bad json"})),
                (1, [], None),
            ]
            with mock.patch.object(run_lit, "_run_checker_once", side_effect=responses):
                res = run_lit.run_one_split_test(entry, _make_args(), suite_root)

        self.assertEqual(res["status"], "fail")
        self.assertEqual(res["category"], "checker_crash")
        seg = res["segment_results"][0]
        self.assertEqual(seg["status"], "fail")
        self.assertEqual(seg["category"], "checker_crash")
        self.assertEqual(seg["details"], {"signal": 11})
        self.assertEqual(
            [r["category"] for r in seg["run_results"]],
            ["checker_crash", "invalid_json", "missing_expected_error"],
        )
        self.assertEqual([r["run_index"] for r in seg["run_results"]], [0, 1, 2])
        self.assertEqual(
            seg["failure_categories"],
            ["checker_crash", "invalid_json", "missing_expected_error"],
        )

    def test_split_multiple_prio1_failures_all_preserved(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_oracle_unit_") as td:
            suite_root = Path(td)
            test_file = suite_root / "prio1.mojo"
            test_file.write_text("# expected-error {{boom}}\nfn f(): pass\n", encoding="utf-8")
            entry = {
                "id": "prio1.mojo",
                "path": "prio1.mojo",
                "abs_path": str(test_file),
                "runs": [
                    {"tool": "parse-mojo-isolated", "verify_diagnostics": True, "raw": "run0"},
                    {"tool": "parse-mojo-isolated", "verify_diagnostics": False, "uses_filecheck": False, "raw": "run1"},
                ],
            }
            responses = [
                (1, [], None),
                (1, [{"severity": "error", "message": "oops", "file": str(test_file), "line": 2, "col": 1}], None),
            ]
            with mock.patch.object(run_lit, "_run_checker_once", side_effect=responses):
                res = run_lit.run_one_split_test(entry, _make_args(), suite_root)

        seg = res["segment_results"][0]
        self.assertEqual(res["category"], "missing_expected_error")
        self.assertEqual(seg["category"], "missing_expected_error")
        self.assertEqual(
            [r["category"] for r in seg["run_results"]],
            ["missing_expected_error", "parse_ok_rejected"],
        )
        self.assertEqual(
            seg["failure_categories"],
            ["missing_expected_error", "parse_ok_rejected"],
        )

    def test_split_filecheck_infra_error_on_seg0_keeps_seg1_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_oracle_unit_") as td:
            suite_root = Path(td)
            test_file = suite_root / "fc_crash.mojo"
            test_file.write_text(
                "# CHECK: error: boom\nfn bad(): pass\n# -----\nfn good(): pass\n",
                encoding="utf-8",
            )
            entry = {
                "id": "fc_crash.mojo",
                "path": "fc_crash.mojo",
                "abs_path": str(test_file),
                "runs": [
                    {
                        "tool": "parse-mojo-isolated",
                        "verify_diagnostics": False,
                        "uses_filecheck": True,
                        "filecheck_prefixes": ["CHECK"],
                        "raw": "fc-run",
                    }
                ],
            }
            responses = [
                (-11, [], _err_res("fc_crash.mojo", "check_diagnostics", "checker_crash", {"signal": 11})),
                (0, [], None),
            ]
            with (
                mock.patch.object(run_lit, "_run_checker_once", side_effect=responses),
                mock.patch.object(run_lit, "match_check_diagnostics") as mock_match_fc,
            ):
                res = run_lit.run_one_split_test(entry, _make_args(), suite_root)
                mock_match_fc.assert_not_called()

        self.assertEqual(res["status"], "fail")
        self.assertEqual(res["category"], "checker_crash")
        self.assertEqual(res["segments_pass"], 1)
        self.assertEqual(res["segments_fail"], 1)
        seg0, seg1 = res["segment_results"]
        self.assertEqual(seg0["status"], "fail")
        self.assertEqual(seg0["category"], "checker_crash")
        self.assertEqual(seg1["status"], "pass")
        self.assertEqual(seg1["category"], "ok")
        self.assertEqual(seg1["run_results"], [])
        self.assertEqual(seg1["failure_categories"], [])
        self.assertEqual(len(res["filecheck_run_results"]), 1)
        self.assertEqual(res["filecheck_run_results"][0]["status"], "skip")
        self.assertEqual(
            res["filecheck_run_results"][0]["category"],
            "skipped_due_to_infra_error",
        )

    def test_split_all_segments_failed_records_filecheck_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_oracle_unit_") as td:
            suite_root = Path(td)
            test_file = suite_root / "fc_after_fail.mojo"
            test_file.write_text(
                "# expected-error {{first}}\n"
                "# CHECK: error: missing_fc\n"
                "fn a(): pass\n"
                "# -----\n"
                "# expected-error {{second}}\n"
                "fn b(): pass\n",
                encoding="utf-8",
            )
            entry = {
                "id": "fc_after_fail.mojo",
                "path": "fc_after_fail.mojo",
                "abs_path": str(test_file),
                "runs": [
                    {
                        "tool": "parse-mojo-isolated",
                        "verify_diagnostics": True,
                        "uses_filecheck": False,
                        "raw": "verify-run",
                    },
                    {
                        "tool": "parse-mojo-isolated",
                        "verify_diagnostics": False,
                        "uses_filecheck": True,
                        "filecheck_prefixes": ["CHECK"],
                        "raw": "fc-run",
                    },
                ],
            }
            responses = [
                (1, [], None),
                (0, [], None),
                (1, [], None),
                (0, [], None),
            ]
            with mock.patch.object(run_lit, "_run_checker_once", side_effect=responses):
                res = run_lit.run_one_split_test(entry, _make_args(), suite_root)

        self.assertEqual(res["status"], "fail")
        self.assertEqual(res["category"], "missing_expected_error")
        self.assertEqual(res["segments_pass"], 0)
        self.assertEqual(res["segments_fail"], 2)
        for seg in res["segment_results"]:
            self.assertEqual(seg["status"], "fail")
            self.assertEqual(seg["category"], "missing_expected_error")
        self.assertEqual(len(res["filecheck_run_results"]), 1)
        fc_res = res["filecheck_run_results"][0]
        self.assertEqual(fc_res["run_index"], 1)
        self.assertEqual(fc_res["status"], "fail")
        self.assertEqual(fc_res["category"], "check_diag_mismatch")

    def test_multi_file_crash_overrides_prior_parse_ok_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_oracle_unit_") as td:
            suite_root = Path(td)
            test_file = suite_root / "mf.mojo"
            test_file.write_text("fn main(): pass\n", encoding="utf-8")
            entry = {
                "id": "mf.mojo",
                "path": "mf.mojo",
                "abs_path": str(test_file),
                "runs": [
                    {"tool": "parse-mojo-isolated", "verify_diagnostics": False, "raw": "run0"},
                    {"tool": "parse-mojo-isolated", "verify_diagnostics": False, "raw": "run1"},
                ],
            }
            fwd_responses = [
                (1, [{"severity": "error", "message": "bad", "file": str(test_file), "line": 1, "col": 1}], None),
                (-6, [], _err_res("mf.mojo", "multi_file_temp_dir", "checker_crash", {"signal": 6})),
            ]
            with mock.patch.object(run_lit, "_run_checker_once", side_effect=fwd_responses):
                res_fwd = run_lit.run_one_multi_file_test(entry, _make_args(), suite_root)

            rev_responses = list(reversed(fwd_responses))
            with mock.patch.object(run_lit, "_run_checker_once", side_effect=rev_responses):
                res_rev = run_lit.run_one_multi_file_test(entry, _make_args(), suite_root)

        self.assertEqual(res_fwd["status"], "fail")
        self.assertEqual(res_fwd["category"], "checker_crash")
        self.assertEqual(
            [r["category"] for r in res_fwd["run_results"]],
            ["parse_ok_rejected", "checker_crash"],
        )
        self.assertEqual(res_rev["status"], "fail")
        self.assertEqual(res_rev["category"], "checker_crash")
        self.assertEqual(
            [r["category"] for r in res_rev["run_results"]],
            ["checker_crash", "parse_ok_rejected"],
        )

    def test_run_one_test_multi_run_does_not_short_circuit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_oracle_unit_") as td:
            suite_root = Path(td)
            test_file = suite_root / "multi_run.mojo"
            test_file.write_text("fn main(): pass\n", encoding="utf-8")
            entry = {
                "id": "multi_run.mojo",
                "path": "multi_run.mojo",
                "abs_path": str(test_file),
                "classification": "runnable_check_diagnostics",
                "runs": [
                    {
                        "tool": "parse-mojo-isolated",
                        "filecheck_prefixes": ["ERR"],
                        "raw": "run0 --check-prefix=ERR",
                    },
                    {
                        "tool": "parse-mojo-isolated",
                        "filecheck_prefixes": ["WARN"],
                        "raw": "run1 --check-prefix=WARN",
                    },
                ],
                "check_diagnostics": [
                    {
                        "kind": "CHECK",
                        "prefix": "ERR",
                        "negated": False,
                        "severity": "error",
                        "line": None,
                        "col": None,
                        "is_regex": False,
                        "pattern": "expected err",
                        "raw": "error: expected err",
                        "source_line": 1,
                    },
                    {
                        "kind": "CHECK",
                        "prefix": "WARN",
                        "negated": False,
                        "severity": "warning",
                        "line": None,
                        "col": None,
                        "is_regex": False,
                        "pattern": "expected warn",
                        "raw": "warning: expected warn",
                        "source_line": 2,
                    },
                ],
            }
            responses = [
                (0, [], None),
                (-6, [], _err_res("multi_run.mojo", "runnable_check_diagnostics", "checker_crash", {"signal": 6})),
            ]
            with mock.patch.object(run_lit, "_run_checker_once", side_effect=responses):
                res = run_lit.run_one_test(entry, _make_args(), suite_root)

        self.assertEqual(res["status"], "fail")
        self.assertEqual(res["category"], "checker_crash")
        self.assertEqual(res["details"]["runs_executed"], 2)
        self.assertEqual(res["details"]["signal"], 6)
        self.assertEqual(
            [r["category"] for r in res["details"]["run_results"]],
            ["check_diag_mismatch", "checker_crash"],
        )


if __name__ == "__main__":
    unittest.main()
