"""Tests for ``testuary.results``.

The writer combines the phases' results, the last phase measurement with
its suite timing, and durable phase timing records. These tests
cover row composition, missing values, score derivation and replacement on
resume.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from testuary import results as csv_writer

# The code under test reads the run's settings: each test runs in one.
pytestmark = pytest.mark.usefixtures("default_run")


def _read_one_row(results_dir: Path) -> dict:
    """Read the single row of ``results_dir/tests.csv`` as a dict."""
    csv_path = results_dir / "tests.csv"
    assert csv_path.exists(), f"tests.csv not written at {csv_path}"
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1, f"expected exactly 1 row, got {len(rows)}"
    return rows[0]


def _read_csv_path(csv_path: Path) -> list:
    """Return every row of a CSV as a list of dicts."""
    assert csv_path.exists(), f"CSV not written at {csv_path}"
    with csv_path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _measured(phase="mutation", **values):
    """``phase``'s measurement record holding ``values``, as a phase keeps
    it in ``phase_measurements``."""
    return {"phase": phase, "source_sha256": "a1", "execution_name": "test_foo.py",
            "values": values}


# ---------------------------------------------------------------------------
# Schema invariants: every Result whose tokens land in tests.csv carries
# input_tokens and output_tokens, or the writer would emit 0 silently.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "import_path,class_name",
    [
        ("testuary.agent.coverage_agent",  "CoverageTestResult"),
        ("testuary.agent.mutation_agent",  "MutationTestResult"),
    ],
)
def test_per_phase_result_carries_usage_fields(import_path, class_name):
    """Each per-phase result declares request and token telemetry fields."""
    import importlib
    mod = importlib.import_module(import_path)
    cls = getattr(mod, class_name)
    fields = cls.model_fields
    assert "model_requests" in fields, (
        f"{class_name} regressed: missing model_requests field"
    )
    assert "input_tokens" in fields, (
        f"{class_name} regressed: missing input_tokens field"
    )
    assert "output_tokens" in fields, (
        f"{class_name} regressed: missing output_tokens field"
    )
    assert fields["input_tokens"].default is None
    assert fields["output_tokens"].default is None
    assert fields["model_requests"].default is None
    assert "model_requests" not in cls.model_json_schema()["properties"]


# ---------------------------------------------------------------------------
# write_tests_row
# ---------------------------------------------------------------------------

def test_write_tests_row_minimal(tmp_path: Path) -> None:
    """All optional sources are None. Row still writes with the
    identification columns + a sensible default score."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo",
        target_number=1,
        file_path="src/foo.py",
    )
    row = _read_one_row(tmp_path)
    assert row["target_number"] == "1"
    assert "foo.py" in row["file_path"]
    # No coverage result and no reuse, so no coverage status.
    assert row.get("coverage_status") == ""


def test_the_result_cells_are_the_last_measurement_s(tmp_path: Path) -> None:
    """The run's result cells come from the measurement of the phase that ran
    last, and the coverage phase's result gives its own columns."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=SimpleNamespace(line_coverage=60.0, agent_iterations=8, model_requests=11,
                                    agent_duration_s=120.5, status="ok", error=""),
        phase_measurements={"coverage": _measured(
            "coverage", line_coverage=85.0, branch_coverage=78.0, test_count_delivered=42,
            target_loc=300, source_observations={"delivered": {"tests": 42}})},
    )
    row = _read_one_row(tmp_path)
    assert (row["line_coverage"], row["branch_coverage"]) == ("85.0", "78.0")
    assert (row["test_count_delivered"], row["target_loc"]) == ("42", "300")
    assert json.loads(row["source_observations"]) == {"delivered": {"tests": 42}}
    assert (row["coverage_requests"], row["coverage_status"]) == ("11", "ok")


def test_a_later_phase_s_measurement_replaces_an_earlier_one_s(tmp_path: Path) -> None:
    """The mutation phase's measurement replaces the coverage phase's in the
    result cells, and a cell it has no value for is emptied. The mutation
    phase's result gives its own columns."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        mutation_result=SimpleNamespace(test_count_mutation=15, test_loc_mutation=40,
                                        agent_iterations=3, model_requests=17,
                                        agent_duration_s=300.0, status="ok", error=""),
        phase_measurements={
            "coverage": _measured("coverage", line_coverage=85.0, mutation_score=50.0,
                                  target_loc=300),
            "mutation": _measured(line_coverage=90.0, mutation_score=72.5)},
    )
    row = _read_one_row(tmp_path)
    assert (row["line_coverage"], row["mutation_score"], row["target_loc"]) == (
        "90.0", "72.5", "")
    assert (row["mutation_requests"], row["mutation_test_count"]) == ("17", "15")


def test_the_mutation_score_is_the_measured_score_not_the_loop_s_best(tmp_path: Path) -> None:
    """The headline mutation_score is the measured score of the delivered suite,
    not the mutation phase's in-loop best, and ``score`` follows it."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=_switch_test_result(),
        mutation_result=SimpleNamespace(
            mutation_score=100.0, test_count_mutation=15, test_loc_mutation=40,
            agent_iterations=3, agent_duration_s=300.0, status="ok", error=""),
        phase_measurements={"mutation": _measured(
            mutation_score=92.73, mutation_measurement_state="complete")},
    )
    row = _read_one_row(tmp_path)
    assert (row["mutation_score"], row["score"]) == ("92.73", "92.73")


def _incomplete(**more) -> dict:
    """A mutation measurement that did not resolve its catalogue: no score,
    the resolved mutants' counts as evidence."""
    return _measured(mutation_measurement_state="incomplete", mutation_score=None,
                     mutants_killed=5, mutants_survived=3, mutants_total=8, **more)


def test_an_unresolved_measurement_leaves_the_headline_empty(tmp_path: Path) -> None:
    """Neither the in-loop score, a partial ratio nor a placeholder stands for
    a measurement that did not resolve its catalogue. The counts stay as
    evidence."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=_switch_test_result(),
        mutation_result=SimpleNamespace(
            mutation_score=100.0, test_count_mutation=15, test_loc_mutation=40,
            agent_iterations=3, agent_duration_s=300.0, status="ok", error=""),
        phase_measurements={"mutation": _incomplete()},
    )
    row = _read_one_row(tmp_path)
    assert (row["mutation_score"], row["score"]) == ("", "")
    assert row["mutation_measurement_state"] == "incomplete"
    assert (row["mutants_killed"], row["mutants_total"]) == ("5", "8")


def test_a_resumed_unresolved_measurement_does_not_keep_the_earlier_score(
        tmp_path: Path) -> None:
    """A resumed run whose last measurement did not resolve writes over a row
    that had a score: the preserved row refills neither the headline, the
    selective score, the mutation phase's columns nor the score key."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(
            mutation_measurement_state="complete", mutation_score=90.0,
            mutation_score_selective=85.0, line_coverage=91.0)},
    )
    assert _read_one_row(tmp_path)["mutation_score"] == "90.0"
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _incomplete(line_coverage=91.0)},
        preserve_existing=True,
    )
    row = _read_one_row(tmp_path)
    for key in ("mutation_score", "score", "mutation_score_selective",
                "mutation_original_mutation_full", "mutation_original_mutation_selective"):
        assert row[key] == "", key
    assert (row["mutation_measurement_state"], row["line_coverage"]) == ("incomplete", "91.0")


def test_a_resumed_complete_measurement_keeps_no_bound_of_the_earlier_one(
        tmp_path: Path) -> None:
    """A resumed run whose measurement resolved its catalogue writes over a
    row from one that did not: the lower bound and the untested count, which
    only an incomplete measurement has, stay in neither the row nor its
    summary."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _incomplete(
            mutation_score_lower_bound=62.5, mutants_untested=3)},
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(
            mutation_measurement_state="complete", mutation_score=90.0, mutants_killed=9,
            mutants_survived=1, mutants_total=10)},
        preserve_existing=True,
    )
    row = _read_one_row(tmp_path)
    assert (row["mutation_score_lower_bound"], row["mutants_untested"]) == ("", "")
    run = csv_writer.run_summary(row)
    assert (run["mutation_score"], run["mutation_score_lower_bound"],
            run["mutants_untested"]) == (90.0, None, None)


def test_a_resumed_measurement_without_a_matrix_keeps_no_earlier_count(
        tmp_path: Path) -> None:
    """A resumed run whose measurement gave no kill matrix writes over a row
    from an incomplete one: none of the earlier measurement's counts, its
    lower bound or its untested count stays."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _incomplete(
            timeout_kills=2, mutation_score_lower_bound=62.5, mutants_untested=3)},
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(mutation_measurement_state="failed")},
        preserve_existing=True,
    )
    row = _read_one_row(tmp_path)
    for key in ("mutants_killed", "mutants_survived", "mutants_total", "timeout_kills",
                "mutation_score_lower_bound", "mutants_untested"):
        assert row[key] == "", key
    assert row["mutation_measurement_state"] == "failed"
    run = csv_writer.run_summary(row)
    assert (run["mutation_score_lower_bound"], run["mutants_untested"]) == (None, None)


def test_a_resumed_clean_result_does_not_bring_back_the_earlier_error(
        tmp_path: Path) -> None:
    """A crashed attempt's row holds the crash's error. A later write whose
    phases ended without an error leaves the error cell empty beside their
    statuses."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        crashed=("coverage", "the coverage phase crashed: RuntimeError: boom"),
    )
    assert _read_one_row(tmp_path)["error"] != ""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=_switch_test_result(),
        phase_measurements={"coverage": _measured("coverage", line_coverage=85.0)},
        preserve_existing=True,
    )
    row = _read_one_row(tmp_path)
    assert (row["coverage_status"], row["error"]) == ("ok", "")


def test_tests_csv_has_no_column_no_measurement_fills(tmp_path: Path) -> None:
    """The mutation phase revises the one delivered suite, so no measurement
    gives a complexity of its own, and the header names none."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py")
    header = (tmp_path / "tests.csv").read_text(encoding="utf-8-sig").splitlines()[0].split(",")
    assert "test_complexity_sum_delivered" in header
    assert not {"mutation_test_complexity_sum", "mutation_test_complexity_max"} & set(header)


def test_a_complete_zero_score_is_a_score(tmp_path: Path) -> None:
    """A measurement that resolved its catalogue and killed nothing reports
    0.0, not an empty cell."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(
            mutation_measurement_state="complete", mutation_score=0.0, mutants_killed=0,
            mutants_total=4)},
    )
    row = _read_one_row(tmp_path)
    assert (row["mutation_score"], row["score"]) == ("0.0", "0.0")


def test_a_later_write_without_a_measurement_keeps_no_earlier_score(tmp_path: Path) -> None:
    """A later write that passes no measurement, such as a timing pass, keeps
    no earlier score, also when the run kept every phase."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(
            mutation_measurement_state="complete", mutation_score=90.0)},
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        preserve_existing=True,
        kept_phases=("starter", "coverage", "mutation"),
    )
    row = _read_one_row(tmp_path)
    assert (row["mutation_score"], row["score"]) == ("", "")


def _switch_test_result() -> SimpleNamespace:
    return SimpleNamespace(
        line_coverage=85.0, branch_coverage=78.0, mutation_score=None,
        test_count_standard=42, test_loc_standard=120,
        target_loc=300, target_complexity=15,
        agent_iterations=8, agent_duration_s=120.5, status="ok", error="",
    )


def test_write_tests_row_records_catalogue_switch_columns(tmp_path: Path) -> None:
    """The mutation catalogue-switch analysis columns flow from the mutation
    result into tests.csv so a run can be analyzed for where the selective
    proxy converged and how far the full score was at the switch."""
    mutation_result = SimpleNamespace(
        mutation_score=91.0,
        mutation_switched=True,
        mutation_selective_final=100.0,
        mutation_full_at_switch=88.0,
        test_count_mutation=15, test_loc_mutation=40,
        agent_iterations=3, agent_duration_s=300.0, status="ok", error="",
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=_switch_test_result(), mutation_result=mutation_result,
    )
    row = _read_one_row(tmp_path)
    assert row["mutation_switched"] == "True"
    assert row["mutation_selective_final"] == "100.0"
    assert row["mutation_full_at_switch"] == "88.0"


def test_write_tests_row_switch_columns_blank_when_no_switch(tmp_path: Path) -> None:
    """A run that never switched leaves the analysis columns blank (the
    mutation result carries None), not a misleading 0."""
    mutation_result = SimpleNamespace(
        mutation_score=72.5,
        mutation_switched=False,
        mutation_selective_final=None,
        mutation_full_at_switch=None,
        test_count_mutation=15, test_loc_mutation=40,
        agent_iterations=3, agent_duration_s=300.0, status="ok", error="",
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=_switch_test_result(), mutation_result=mutation_result,
    )
    row = _read_one_row(tmp_path)
    assert row["mutation_switched"] == "False"
    assert row["mutation_selective_final"] == ""
    assert row["mutation_full_at_switch"] == ""


def test_write_tests_row_mutation_error_appends_to_existing_error(tmp_path: Path) -> None:
    """Append the mutation error without discarding the coverage error."""
    test_result = SimpleNamespace(
        line_coverage=None, branch_coverage=None, mutation_score=None,
        test_count_standard=0, test_loc_standard=0, target_loc=0,
        target_complexity=0, agent_iterations=0, agent_duration_s=0,
        status="failed", error="phase-2.1 fail",
    )
    mutation_result = SimpleNamespace(
        mutation_score=None, test_count_mutation=0, test_loc_mutation=0,
        agent_iterations=0, agent_duration_s=0, status="failed",
        error="phase-2.2 fail",
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo",
        target_number=1,
        file_path="src/foo.py",
        test_result=test_result,
        mutation_result=mutation_result,
    )
    row = _read_one_row(tmp_path)
    assert "phase-2.1 fail" in row["error"]
    assert "phase-2.2 fail" in row["error"]
    assert " / " in row["error"]


@pytest.mark.parametrize("coverage, mutation, expected", [
    (("budget_exhausted", "Budget exhausted: UsageLimitExceeded: max_requests_per_phase (20) exceeded"),
     ("agent_error", "the provider refused the request"), "the provider refused the request"),
    (("stagnation", "coverage_stagnation"),
     ("budget_exhausted", "Budget exhausted: UsageLimitExceeded: max_wall_clock_seconds_per_phase (600s) exceeded"),
     "coverage_stagnation"),
])
def test_a_loop_a_limit_ended_leaves_the_error_cell(tmp_path: Path, coverage, mutation, expected) -> None:
    """A request, token or time limit the settings set is a designed ending:
    the loop's status names it, and the ``error`` cell holds only the other
    loop's note."""
    test_result = SimpleNamespace(
        line_coverage=80.0, branch_coverage=70.0, mutation_score=None,
        test_count_standard=3, test_loc_standard=30, target_loc=50,
        target_complexity=5, agent_iterations=4, agent_duration_s=10,
        status=coverage[0], error=coverage[1],
    )
    mutation_result = SimpleNamespace(
        mutation_score=None, test_count_mutation=0, test_loc_mutation=0,
        agent_iterations=0, agent_duration_s=0, status=mutation[0], error=mutation[1],
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=test_result, mutation_result=mutation_result,
    )
    row = _read_one_row(tmp_path)
    assert (row["coverage_status"], row["mutation_status"]) == (coverage[0], mutation[0])
    assert row["error"] == expected


def test_a_measurement_without_coverage_leaves_the_coverage_cells_empty(
        tmp_path: Path) -> None:
    """A last measurement without coverage leaves the coverage cells empty:
    no earlier phase's value fills in, not even through a preserved row, and
    the run summary is not complete."""
    no_coverage = _measured(mutation_measurement_state="complete", mutation_score=88.0)
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=SimpleNamespace(line_coverage=85.0, branch_coverage=78.0,
                                    status="ok", error=""),
        phase_measurements={"coverage": _measured("coverage", line_coverage=85.0,
                                                   branch_coverage=78.0),
                            "mutation": no_coverage},
    )
    row = _read_one_row(tmp_path)
    assert (row["line_coverage"], row["branch_coverage"]) == ("", "")
    assert row["mutation_score"] == "88.0"
    assert csv_writer.run_summary(row)["fully_measured"] is False
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(line_coverage=91.0, branch_coverage=80.0,
                                                   mutation_score=88.0)},
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": no_coverage},
        preserve_existing=True,
    )
    row = _read_one_row(tmp_path)
    assert (row["line_coverage"], row["branch_coverage"]) == ("", "")


def test_a_reuse_writes_the_result_cells_from_the_recorded_measurements(
        tmp_path: Path) -> None:
    """A reuse (preserve_existing, the reused phases kept) writes the result
    cells from the measurements the reused phases took from their records,
    keeps the reused phases' own columns, and ``score`` follows the measured
    mutation score."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=SimpleNamespace(
            agent_iterations=8, agent_duration_s=120.5, input_tokens=111,
            output_tokens=222, status="ok", error=""),
        mutation_result=SimpleNamespace(
            mutation_score=72.5, test_count_mutation=15, test_loc_mutation=40,
            agent_iterations=3, agent_duration_s=300.0, input_tokens=333,
            output_tokens=444, status="ok", error=""),
        phase_measurements={"mutation": _measured(line_coverage=90.0, mutation_score=88.0,
                                                   test_count_delivered=40)},
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(line_coverage=97.0, mutation_score=91.0,
                                                   test_count_delivered=42)},
        preserve_existing=True,
        kept_phases=("starter", "coverage", "mutation"),
    )
    rows = _read_csv_path(tmp_path / "tests.csv")
    assert len(rows) == 1
    row = rows[0]
    assert (row["line_coverage"], row["mutation_score"], row["score"]) == (
        "97.0", "91.0", "91.0")
    assert (row["test_count_delivered"], row["mutation_test_count"]) == ("42", "15")
    assert (row["coverage_input_tokens"], row["mutation_input_tokens"]) == ("111", "333")


def test_the_mutation_cells_carry_the_measurement_s_values(tmp_path: Path) -> None:
    """The measurement's mutation values fill the run's mutation cells under
    their own names, and no column of an earlier name is written."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(
            mutation_score=80.0, mutation_score_selective=72.0,
            mutation_measurement_state="complete", mutants_killed=9, mutants_survived=1,
            mutants_total=10, timeout_kills=2)},
    )
    row = _read_one_row(tmp_path)
    assert [row[name] for name in (
        "mutation_score", "mutation_score_selective", "mutation_measurement_state",
        "mutants_killed", "mutants_survived", "mutants_total", "timeout_kills")] == [
        "80.0", "72.0", "complete", "9", "1", "10", "2"]
    assert not {"finishing_mutation_score_full", "finishing_status",
                "mutation_assertion_count"} & set(row)


def test_a_row_written_into_an_older_file_rewrites_it_with_the_current_columns(
        tmp_path: Path) -> None:
    """A resumed run writes into an earlier version's tests.csv with dropped
    columns. The file is rewritten with the current columns: the other
    target's row keeps its values and the dropped columns go."""
    old_header = csv_writer.TESTS_FIELDNAMES + ["scaled_line_coverage",
                                                "final_kill_jaccard"]
    with open(tmp_path / "tests.csv", "w", newline="",
              encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=old_header,
                                lineterminator="\r\n")
        writer.writeheader()
        writer.writerow({"target_number": 2, "run": 0, "file_path": "src/bar.py",
                         "line_coverage": 70.0, "scaled_line_coverage": "",
                         "final_kill_jaccard": 0.0})
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(line_coverage=92.5)},
    )
    with open(tmp_path / "tests.csv", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames, list(reader)
    assert "scaled_line_coverage" not in header
    assert "final_kill_jaccard" not in header
    assert [(r["target_number"], r["line_coverage"]) for r in rows] == [
        ("2", "70.0"), ("1", "92.5")]


def test_tests_fieldnames_carry_suite_runtime_columns() -> None:
    """The suite timing columns are in the tests.csv header, so
    append_csv_row's extrasaction='ignore' does not drop a written value."""
    for col in (
        "suite_timing_median_ms", "suite_timing_samples_ms",
        "suite_timing_run_count", "suite_timing_warmup_count",
        "suite_timing_requested_cpus", "suite_timing_allowed_cpus",
    ):
        assert col in csv_writer.TESTS_FIELDNAMES


def test_write_tests_row_emits_suite_runtime_columns(tmp_path: Path) -> None:
    """The last measurement's suite timing fills the row's timing cells."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(
            suite_timing_median_ms=142.0, suite_timing_samples_ms="140.0;142.0;150.0",
            suite_timing_run_count=3, suite_timing_warmup_count=1,
            suite_timing_requested_cpus="0-3", suite_timing_allowed_cpus="0,1,2,3")},
    )
    row = _read_one_row(tmp_path)
    assert row["suite_timing_median_ms"] == "142.0"
    assert row["suite_timing_samples_ms"] == "140.0;142.0;150.0"
    assert (row["suite_timing_run_count"], row["suite_timing_warmup_count"]) == ("3", "1")
    assert row["suite_timing_requested_cpus"] == "0-3"
    assert row["suite_timing_allowed_cpus"] == "0,1,2,3"


def test_write_tests_row_suite_runtime_default_off_leaves_columns_empty(
    tmp_path: Path,
) -> None:
    """A last measurement without timing leaves the timing cells in the
    header but empty."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(line_coverage=90.0)},
    )
    row = _read_one_row(tmp_path)
    assert (row["suite_timing_median_ms"], row["suite_timing_samples_ms"],
            row["suite_timing_run_count"]) == ("", "", "")


def test_a_later_measurement_without_timing_keeps_no_earlier_timing(
    tmp_path: Path,
) -> None:
    """A later run whose last measurement has no suite timing keeps no
    earlier timing cell, while the phases it reused keep their columns."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=SimpleNamespace(
            agent_iterations=8, agent_duration_s=120.5, input_tokens=111,
            output_tokens=222, status="ok", error=""),
        phase_measurements={"mutation": _measured(
            line_coverage=90.0, mutation_score=88.0, suite_timing_median_ms=142.0, suite_timing_samples_ms="140.0;142.0;150.0",
            suite_timing_run_count=3, suite_timing_warmup_count=1,
            suite_timing_requested_cpus="0-3", suite_timing_allowed_cpus="0,1,2,3")},
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(line_coverage=97.0)},
        preserve_existing=True,
        kept_phases=("starter", "coverage", "mutation"),
    )
    row = _read_one_row(tmp_path)
    assert (row["suite_timing_median_ms"], row["suite_timing_samples_ms"],
            row["suite_timing_run_count"]) == ("", "", "")
    assert (row["line_coverage"], row["coverage_input_tokens"]) == ("97.0", "111")


def test_each_phase_s_columns_come_from_its_own_measurement(tmp_path: Path) -> None:
    """Each phase's ``<phase>_original_*`` columns are its own measurement's,
    with coverage rising from phase to phase."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={
            "starter": _measured("starter", line_coverage=55.0, mutation_score=33.0),
            "coverage": _measured("coverage", line_coverage=80.0, mutation_score=50.0),
            "mutation": _measured(line_coverage=88.0, mutation_score=61.0)},
    )
    row = _read_one_row(tmp_path)
    assert row["starter_original_line"] == "55.0"
    assert row["starter_original_mutation_full"] == "33.0"
    assert row["coverage_original_line"] == "80.0"
    assert row["mutation_original_line"] == "88.0"
    assert row["mutation_original_mutation_full"] == "61.0"


def test_a_reused_coverage_phase_reads_reused(tmp_path: Path) -> None:
    """Without a coverage result the coverage_reused flag, not the missing
    result, makes the status ``reused``: a failed starter phase has none
    either."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        coverage_reused=True,
    )
    assert _read_one_row(tmp_path)["coverage_status"] == "reused"


def test_write_tests_row_score_from_mutation_score(tmp_path: Path) -> None:
    """Use the measured mutation score for the cross-model score column."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        phase_measurements={"mutation": _measured(mutation_score=72.5)},
    )
    assert _read_one_row(tmp_path)["score"] == "72.5"


def test_write_tests_row_score_fallback_on_tests_failed(tmp_path: Path) -> None:
    """Write a zero headline score when the coverage result reports tests_failed."""
    test_result = SimpleNamespace(
        line_coverage=None, branch_coverage=None, mutation_score=None,
        test_count_standard=0, test_loc_standard=0, target_loc=0,
        target_complexity=0, agent_iterations=5, agent_duration_s=300,
        status="tests_failed", error="couldn't make tests green",
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo",
        target_number=1,
        file_path="src/foo.py",
        test_result=test_result,
    )
    row = _read_one_row(tmp_path)
    assert row["score"] == "0"


def test_write_tests_row_appends_not_overwrites(tmp_path: Path) -> None:
    """Two ``write_tests_row`` calls for different targets give two rows."""
    for target_number in (1, 2):
        csv_writer.write_tests_row(
            results_dir=tmp_path, workspace="rank1_foo",
            target_number=target_number,
            file_path=f"src/file_{target_number}.py",
        )
    csv_path = tmp_path / "tests.csv"
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["target_number"] == "1"
    assert rows[1]["target_number"] == "2"


# ---------------------------------------------------------------------------
# Per-phase token columns
# ---------------------------------------------------------------------------


def test_write_tests_row_populates_phase_token_columns(tmp_path: Path) -> None:
    """Each phase result's ``input_tokens`` and ``output_tokens`` land in the
    matching tests.csv columns."""
    coverage = SimpleNamespace(
        line_coverage=92.5, branch_coverage=88.0, mutation_score=None,
        test_count_standard=10, test_loc_standard=120,
        target_loc=80, target_complexity=12,
        agent_iterations=14, agent_duration_s=45.2,
        input_tokens=12345, output_tokens=2345,
        status="success", error="",
    )
    mutation = SimpleNamespace(
        mutation_score=78.5, test_count_mutation=4, test_loc_mutation=50,
        agent_iterations=8, agent_duration_s=22.1,
        input_tokens=9876, output_tokens=1234,
        status="success", error="",
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=coverage, mutation_result=mutation,
    )
    row = _read_one_row(tmp_path)
    assert row["coverage_input_tokens"] == "12345"
    assert row["coverage_output_tokens"] == "2345"
    assert row["mutation_input_tokens"] == "9876"
    assert row["mutation_output_tokens"] == "1234"
    assert "input_tokens_scaled" not in row


def test_write_tests_row_token_columns_blank_when_result_omits_tokens(
    tmp_path: Path,
) -> None:
    """A skipped phase or a result without token fields leaves the columns
    blank, not 0, so a skipped phase and zero tokens stay distinguishable."""
    coverage = SimpleNamespace(
        line_coverage=90.0, branch_coverage=85.0, mutation_score=None,
        test_count_standard=5, test_loc_standard=60,
        target_loc=40, target_complexity=8,
        agent_iterations=2, agent_duration_s=10.0,
        status="success", error="",
        # NOT setting input_tokens / output_tokens
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=coverage,
    )
    row = _read_one_row(tmp_path)
    # A count the result does not carry is not measured: empty, never 0.
    assert row["coverage_input_tokens"] == ""
    assert row["coverage_output_tokens"] == ""
    # Skipped mutation columns stay empty.
    assert row["mutation_input_tokens"] == ""


def test_a_count_the_result_carries_as_zero_is_written_zero(tmp_path: Path) -> None:
    """A phase that made no model request (it stopped at its start) carries
    0, which is a measurement and is written."""
    coverage = SimpleNamespace(
        line_coverage=90.0, branch_coverage=85.0, mutation_score=None,
        status="success", error="", input_tokens=0, output_tokens=0,
        model_requests=0, logical_requests=0)
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=coverage,
    )
    row = _read_one_row(tmp_path)
    assert (row["coverage_input_tokens"], row["coverage_output_tokens"]) == ("0", "0")
    assert row["coverage_logical_requests"] == "0"


# ---------------------------------------------------------------------------
# Idempotent-by-rank writes (resume safety)
# ---------------------------------------------------------------------------

def test_write_tests_row_same_target_is_idempotent(tmp_path: Path) -> None:
    """A resumed target that rewrites its row replaces it: last write wins."""
    for cov in (70.0, 91.5):
        csv_writer.write_tests_row(
            results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
            phase_measurements={"coverage": _measured("coverage", line_coverage=cov)},
        )
    rows = _read_csv_path(tmp_path / "tests.csv")
    assert len(rows) == 1
    assert rows[0]["target_number"] == "1"
    # Last write wins.
    assert float(rows[0]["line_coverage"]) == 91.5


def test_write_tests_row_idempotent_preserves_other_targets(tmp_path: Path) -> None:
    """Rewriting rank 2 must leave ranks 1 and 3 intact and ordered."""
    for target_number in (1, 2, 3):
        csv_writer.write_tests_row(
            results_dir=tmp_path, workspace="rank1_foo", target_number=target_number,
            file_path=f"src/f{target_number}.py",
        )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=2,
        file_path="src/f2.py",
    )
    with (tmp_path / "tests.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [r["target_number"] for r in rows] == ["1", "3", "2"]
    assert len(rows) == 3


def test_append_csv_row_no_dedup_key_still_plain_appends(tmp_path: Path) -> None:
    """Without dedup_key, append_csv_row appends plainly (two rows, one key)."""
    p = tmp_path / "x.csv"
    for i in (1, 1):
        csv_writer.append_csv_row(p, ["target_number", "v"], {"target_number": i, "v": i})
    with p.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2


# ---------------------------------------------------------------------------
# Repeated-phase run_idx column
# ---------------------------------------------------------------------------


def test_tests_csv_carries_the_run_column_from_0(tmp_path: Path) -> None:
    """Every row has ``run``, the run as its directory names it (0 for r0, the
    default), placed right after ``rank``."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="x.py",
    )
    rows = _read_csv_path(tmp_path / "tests.csv")
    assert rows[0]["run"] == "0" and "run_idx" not in rows[0]
    assert csv_writer.TESTS_FIELDNAMES[:2] == ["target_number", "run"]


def test_tests_csv_dedup_key_is_target_number_plus_run(
    tmp_path: Path,
) -> None:
    """Replace an existing rank/run-index row without removing other repetitions."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="x.py",
        run_idx=0,
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="x.py",
        run_idx=1,
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="x.py",
        run_idx=0,
    )
    rows = _read_csv_path(tmp_path / "tests.csv")
    # One row per (rank, run): rewriting the first run replaced its row only.
    assert len(rows) == 2
    pairs = sorted((r["target_number"], r["run"]) for r in rows)
    assert pairs == [("1", "0"), ("1", "1")]


def test_append_csv_row_composite_dedup_key(tmp_path: Path) -> None:
    """Match all composite-key fields while retaining single-key deduplication."""
    csv_path = tmp_path / "x.csv"
    fields = ["target_number", "run_idx", "value"]
    csv_writer.append_csv_row(
        csv_path, fields,
        {"target_number": 1, "run_idx": 1, "value": "a"},
        dedup_key=("target_number", "run_idx"),
    )
    csv_writer.append_csv_row(
        csv_path, fields,
        {"target_number": 1, "run_idx": 2, "value": "b"},
        dedup_key=("target_number", "run_idx"),
    )
    csv_writer.append_csv_row(
        csv_path, fields,
        {"target_number": 1, "run_idx": 1, "value": "c"},  # replaces row 1
        dedup_key=("target_number", "run_idx"),
    )
    rows = _read_csv_path(csv_path)
    assert len(rows) == 2
    by_key = {(r["target_number"], r["run_idx"]): r["value"] for r in rows}
    assert by_key[("1", "1")] == "c"  # replaced
    assert by_key[("1", "2")] == "b"  # preserved


# ---------------------------------------------------------------------------
# Durations come from the target's own durable record
# ---------------------------------------------------------------------------

def _target_with_segments(tmp_path: Path) -> str:
    """A results dir holding one target whose phases recorded their time."""
    from testuary import phase_state

    workspace = "proj__mod_calc"
    target_dir = tmp_path / workspace
    target_dir.mkdir(parents=True)
    with phase_state.timed_segment(target_dir, phase_state.SEGMENT_PIPELINE):
        with phase_state.timed_segment(target_dir, "coverage"):
            phase_state.record_time(phase_state.TIME_MODEL, 120.0)
            phase_state.record_time(phase_state.TIME_COVERAGE, 30.0)
        with phase_state.timed_segment(target_dir, "mutation"):
            phase_state.record_time(phase_state.TIME_MUTATION, 200.0)
    return workspace


def test_phase_duration_is_the_recorded_phase_not_the_agent_loop(
        tmp_path: Path) -> None:
    """The column says what the phase cost. The agent loop's own time is a
    smaller number and gets a column that says so."""
    workspace = _target_with_segments(tmp_path)

    csv_writer.write_tests_row(
        results_dir=tmp_path,
        workspace=workspace,
        target_number=1,
        file_path="proj/mod/calc.py",
        test_result=SimpleNamespace(agent_duration_s=5.0, status="ok"),
        mutation_result=SimpleNamespace(agent_duration_s=7.0, status="ok"),
    )

    row = _read_one_row(tmp_path)
    assert row["coverage_agent_duration_s"] == "5.0"
    assert row["mutation_agent_duration_s"] == "7.0"
    assert float(row["coverage_duration_s"]) >= 0.0
    assert row["coverage_duration_s"] != "5.0"
    assert row["mutation_duration_s"] != "7.0"


def test_the_row_carries_the_target_number_total_and_where_it_went(
        tmp_path: Path) -> None:
    workspace = _target_with_segments(tmp_path)

    csv_writer.write_tests_row(
        results_dir=tmp_path,
        workspace=workspace,
        target_number=1,
        file_path="proj/mod/calc.py",
    )

    row = _read_one_row(tmp_path)
    assert float(row["duration_s_target"]) > 0.0
    assert row["time_model_s"] == "120.0"
    assert row["time_coverage_s"] == "30.0"
    assert row["time_mutation_s"] == "200.0"
    # Nothing else was instrumented, so those cells are empty, not zero.
    assert row["time_merge_s"] == ""
    assert row["time_other_s"] != ""


def test_the_measurement_copies_have_their_own_column(tmp_path: Path) -> None:
    """Copying the project for a measurement is its own part, not test,
    coverage or mutation time."""
    from testuary import phase_state

    workspace = "proj__mod_calc"
    target_dir = tmp_path / workspace
    target_dir.mkdir(parents=True)
    with phase_state.timed_segment(target_dir, phase_state.SEGMENT_PIPELINE):
        with phase_state.timed_segment(target_dir, "coverage"):
            phase_state.record_time(phase_state.TIME_TEST, 4.0)
            phase_state.record_time(phase_state.TIME_PREPARATION, 1.5)
    csv_writer.write_tests_row(results_dir=tmp_path, workspace=workspace, target_number=1,
                               file_path="proj/mod/calc.py")
    row = _read_one_row(tmp_path)
    assert (row["time_test_s"], row["time_preparation_s"]) == ("4.0", "1.5")


def test_target_duration_is_refreshed_after_the_pipeline_segment_closes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import time

    from testuary import phase_state

    readings = iter((1000.0, 1000.01))
    original_clock = time.perf_counter
    segment_methods = (
        phase_state._TimedSegment.__enter__.__code__,
        phase_state._TimedSegment.__exit__.__code__,
    )

    def clock():
        if sys._getframe(1).f_code in segment_methods:
            return next(readings)
        return original_clock()

    monkeypatch.setattr(time, "perf_counter", clock)
    workspace = "proj__mod_calc"
    target_dir = tmp_path / workspace
    target_dir.mkdir(parents=True)
    with phase_state.timed_segment(target_dir, phase_state.SEGMENT_PIPELINE):
        csv_writer.write_tests_row(
            results_dir=tmp_path,
            workspace=workspace,
            target_number=1,
            file_path="proj/mod/calc.py",
        )
        assert _read_one_row(tmp_path)["duration_s_target"] == ""

    csv_writer.refresh_tests_row_durations(
        tmp_path, workspace=workspace, target_number=1,
    )

    row = _read_one_row(tmp_path)
    assert float(row["duration_s_target"]) > 0.0
    assert row["time_other_s"] != ""
    assert next(readings, None) is None


def test_a_reused_phase_reports_what_producing_it_cost(tmp_path: Path) -> None:
    """The reuse path passes no result for the phase it skipped. Without the
    record the cell would be empty, which reads as a phase that took no time."""
    from testuary import phase_state

    workspace = _target_with_segments(tmp_path)
    produced = phase_state.output_seconds(tmp_path / workspace, "coverage")
    phase_state.record_restored(tmp_path / workspace, "coverage")

    csv_writer.write_tests_row(
        results_dir=tmp_path,
        workspace=workspace,
        target_number=1,
        file_path="proj/mod/calc.py",
        test_result=None,
    )

    row = _read_one_row(tmp_path)
    assert float(row["coverage_duration_s"]) == pytest.approx(produced)


def test_without_a_record_the_in_process_wall_clock_still_lands(
        tmp_path: Path) -> None:
    """A crash before any phase opened a segment still reports what it burned."""
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo",
        target_number=1,
        file_path="proj/mod/calc.py",
        phase_durations={"coverage": 12.5},
    )

    row = _read_one_row(tmp_path)
    assert row["coverage_duration_s"] == "12.5"
    assert row["duration_s_target"] == ""


# ---------------------------------------------------------------------------
# Request accounting columns
# ---------------------------------------------------------------------------

_ACCOUNTING_COLUMNS = [
    "starter_logical_requests", "starter_unknown_usage_requests",
    "coverage_logical_requests", "coverage_unknown_usage_requests",
    "mutation_logical_requests", "mutation_unknown_usage_requests",
]


def test_request_accounting_columns_are_appended_after_the_existing_ones():
    """The accounting columns follow the earlier columns, which keep their
    names and order, so old and new tables agree on shared columns."""
    assert csv_writer.TESTS_FIELDNAMES[-11:-5] == _ACCOUNTING_COLUMNS
    assert csv_writer.TESTS_FIELDNAMES[-5] == "source_observations"
    assert csv_writer.TESTS_FIELDNAMES[-4:-1] == [
        "starter_unknown_cache_requests", "coverage_unknown_cache_requests",
        "mutation_unknown_cache_requests"]
    assert csv_writer.TESTS_FIELDNAMES[-1] == "below_minimum_reason"
    assert csv_writer.TESTS_FIELDNAMES[-12] == "error"
    assert len(csv_writer.TESTS_FIELDNAMES) == len(set(csv_writer.TESTS_FIELDNAMES))


def test_request_accounting_columns_are_filled_from_results(tmp_path: Path) -> None:
    """The request columns count requests sent, the accounting columns
    model requests and requests with unknown usage per phase."""
    starter_result = SimpleNamespace(
        requests_used=27, logical_requests=25, unknown_usage_requests=2,
        input_tokens=1000, output_tokens=500, cache_hit_tokens=0,
        duration_s=3.0, suite_generation_attempts={},
    )
    test_result = SimpleNamespace(
        test_file_name="test_foo.py", model_requests=41, logical_requests=40,
        unknown_usage_requests=1, status="success", error="",
    )
    mutation_result = SimpleNamespace(
        mutation_score=72.5, model_requests=17, logical_requests=17,
        unknown_usage_requests=0, status="success", error="",
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        starter_result=starter_result, test_result=test_result,
        mutation_result=mutation_result,
    )
    row = _read_one_row(tmp_path)
    assert row["starter_requests"] == "27"
    assert row["starter_logical_requests"] == "25"
    assert row["starter_unknown_usage_requests"] == "2"
    assert row["coverage_requests"] == "41"
    assert row["coverage_logical_requests"] == "40"
    assert row["coverage_unknown_usage_requests"] == "1"
    assert row["mutation_requests"] == "17"
    assert row["mutation_logical_requests"] == "17"
    assert row["mutation_unknown_usage_requests"] == "0"


def test_request_accounting_columns_are_blank_when_results_lack_them(
    tmp_path: Path,
) -> None:
    """A result restored from an older record carries no counts, so the
    columns stay empty rather than reading zero."""
    starter_result = SimpleNamespace(
        requests_used=27, logical_requests=None, unknown_usage_requests=None,
        input_tokens=1000, output_tokens=500, cache_hit_tokens=0,
        duration_s=3.0, suite_generation_attempts={},
    )
    test_result = SimpleNamespace(
        test_file_name="test_foo.py", model_requests=41, status="success",
        error="",
    )
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        starter_result=starter_result, test_result=test_result,
    )
    row = _read_one_row(tmp_path)
    assert row["starter_requests"] == "27"
    assert row["starter_logical_requests"] == ""
    assert row["starter_unknown_usage_requests"] == ""
    assert row["coverage_requests"] == "41"
    assert row["coverage_logical_requests"] == ""
    assert row["coverage_unknown_usage_requests"] == ""
    assert row["mutation_logical_requests"] == ""


def test_a_failed_starter_phase_row_claims_no_coverage_reuse(
    tmp_path: Path,
) -> None:
    """A starter phase without a green suite ends the target before the
    coverage phase. Its row has no coverage result, which is not a reuse, so
    the coverage status stays empty."""
    from testuary.starters import StarterResult

    starter_result = StarterResult(
        status="cancelled_zero_passing", n_sets_requested=10, n_generated=10,
        requests_used=10, input_tokens=9000, output_tokens=7000)
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=None, starter_result=starter_result,
        phase_durations={}, run_idx=0, preserve_existing=False,
    )
    row = _read_one_row(tmp_path)
    assert row["starter_status"] == "cancelled_zero_passing"
    assert row["coverage_status"] == ""


def test_a_row_without_a_measured_suite_has_no_score(tmp_path: Path) -> None:
    """A failed starter phase measured no suite, so the score stays empty."""
    from testuary.starters import StarterResult

    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=None, starter_result=StarterResult(status="cancelled_zero_passing"),
        phase_durations={}, run_idx=0, preserve_existing=False,
    )
    assert _read_one_row(tmp_path)["score"] == ""


def test_a_phase_s_measurement_failure_joins_the_error(tmp_path: Path) -> None:
    """The reason a phase's measurement failed it joins the error cell."""
    reason = "the coverage phase's measurement of its delivered suite gave no line coverage"
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=_switch_test_result(), measurement_failures={"coverage": reason},
    )
    assert _read_one_row(tmp_path)["error"] == reason


def test_a_phase_whose_measurement_raised_leaves_the_result_cells_empty(tmp_path: Path) -> None:
    """The mutation phase ran and its measurement raised: the result cells
    follow it and stay empty, no value of the coverage phase's suite stands
    for it, and its status reads failed beside the reason."""
    reason = ("the mutation phase's measurement of its delivered suite failed "
              "(OSError: disk full)")
    csv_writer.write_tests_row(
        results_dir=tmp_path, workspace="rank1_foo", target_number=1, file_path="src/foo.py",
        test_result=SimpleNamespace(status="success"),
        mutation_result=SimpleNamespace(status="success"),
        phase_measurements={"coverage": _measured(
            "coverage", line_coverage=81.0, branch_coverage=70.0, mutation_score=55.0,
            mutation_measurement_state="complete", mutants_total=20)},
        measurement_failures={"mutation": reason})
    row = _read_one_row(tmp_path)
    assert [row[cell] for cell in ("line_coverage", "mutation_score", "score", "mutants_total")] == [
        "", "", "", ""]
    assert (row["mutation_status"], row["coverage_status"], row["error"]) == (
        "failed", "success", reason)
    assert csv_writer.run_summary(row)["fully_measured"] is False
