"""Each phase's measurement of the suite it delivered.

A phase takes the coverage and the kill matrix its phase end recorded for the
delivered bytes, adds the descriptive numbers and the coverage-matrix capture,
and writes measurement.json and coverage_matrix.json in its archive and the
two matrices in the tests directory. An inherited phase end and a reused phase
take a record of the same bytes."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from phase_values import set_phase_value
from test_csv_writer import _read_one_row
from test_orchestrator_phases import _make_ctx
from testuary import measurement, results
from testuary import target_phases as orchestrator
from testuary.generation_evidence import source_sha256
from testuary.languages import mutation

# The code under test reads the run's settings: each test runs in one.
pytestmark = pytest.mark.usefixtures("default_run")

SUITE = "from foo import f\n\n\ndef test_f():\n    assert f() == 1\n"
OTHER = source_sha256("another suite")


def _bound(payload, digest, name="test_foo.py"):
    return {**payload, "source_sha256": digest, "execution_name": name}


def _phase_end(ctx, phase, *, matrices_of=None, **record):
    """``phase``'s archive after its phase end delivered SUITE: the record and
    the delivered suite's coverage (line 90, branch 85) and kill matrix (two
    of three mutants killed), bound to ``matrices_of`` (SUITE's hash unless
    given). Returns the delivered file in the tests directory."""
    suite = ctx.work_tests / "test_foo.py"
    suite.write_text(SUITE, encoding="utf-8")
    digest = source_sha256(SUITE)
    archive = orchestrator._archive_dir(ctx, phase)
    (archive / "consolidation_record.json").write_text(
        json.dumps({"selected_source_sha256": digest, "execution_name": suite.name, **record}),
        encoding="utf-8")
    bound_to = matrices_of or digest
    (archive / "selected_coverage_matrix.json").write_text(
        json.dumps(_bound({"line": 90.0, "branch": 85.0}, bound_to)), encoding="utf-8")
    (archive / "selected_kill_matrix.json").write_text(json.dumps(_bound({
        "schema_version": 3,
        "mutants": [{"id": "a", "status": "killed", "killers": ["t"], "line": 1},
                    {"id": "b", "status": "killed", "killers": ["t"], "line": 1},
                    {"id": "c", "status": "survived", "killers": [], "line": 1}]}, bound_to)),
        encoding="utf-8")
    return suite


@pytest.fixture
def no_capture(monkeypatch):
    """The coverage-matrix capture writes a fixed matrix instead of running."""
    def capture(phase, target, source_dir, suite_path, out_path, timeout):
        out_path.write_text(json.dumps(_bound({"lines": {"1": "covered"}},
                                              source_sha256(Path(suite_path).read_text(encoding="utf-8")))),
                            encoding="utf-8")
    monkeypatch.setattr(measurement, "_capture_coverage_matrix", capture)


def test_a_phase_measures_its_delivered_suite_from_its_phase_end_records(tmp_path, no_capture):
    """The measurement takes the phase end's coverage and kill matrix of the
    delivered bytes, writes its record and coverage matrix in the archive,
    and publishes both matrices in the tests directory."""
    ctx = _make_ctx(tmp_path)
    suite = _phase_end(ctx, "coverage")
    result = orchestrator.TestPipelineResult(test_file_name=suite.name)
    orchestrator._measure_phase(ctx, result, "coverage", suite)
    archive = orchestrator._archive_dir(ctx, "coverage")
    recorded = json.loads((archive / measurement._MEASUREMENT_FILE).read_text(encoding="utf-8"))
    assert recorded == result.phase_measurements["coverage"]
    assert (recorded["schema"], recorded["phase"], recorded["source_sha256"],
            recorded["execution_name"]) == (
        measurement._MEASUREMENT_SCHEMA, "coverage", source_sha256(SUITE), "test_foo.py")
    values = recorded["values"]
    assert (values["line_coverage"], values["branch_coverage"]) == (90.0, 85.0)
    assert values["mutation_score"] == pytest.approx(200 / 3)
    assert (values["mutants_killed"], values["mutants_survived"], values["mutants_total"],
            values["mutation_measurement_state"]) == (2, 1, 3, "complete")
    assert values["test_count_delivered"] == 1
    assert json.loads((ctx.work_tests / "kill_matrix.json").read_text(encoding="utf-8")) == json.loads(
        (archive / "selected_kill_matrix.json").read_text(encoding="utf-8"))
    assert (ctx.work_tests / measurement._COVERAGE_MATRIX_FILE).read_bytes() == (
        archive / measurement._COVERAGE_MATRIX_FILE).read_bytes()


def test_evidence_of_other_bytes_gives_no_values(tmp_path, no_capture):
    """A coverage or kill matrix bound to bytes other than the delivered ones
    is not read: the measurement has no coverage and a failed mutation
    measurement, never another suite's numbers."""
    ctx = _make_ctx(tmp_path)
    suite = _phase_end(ctx, "coverage", matrices_of=OTHER)
    result = orchestrator.TestPipelineResult(test_file_name=suite.name)
    orchestrator._measure_phase(ctx, result, "coverage", suite)
    values = result.phase_measurements["coverage"]["values"]
    assert values["line_coverage"] is None and values["mutation_score"] is None
    assert values["mutation_measurement_state"] == "failed"
    assert not (ctx.work_tests / "kill_matrix.json").exists()


def test_an_inherited_phase_end_takes_its_predecessors_measurement(tmp_path, monkeypatch, no_capture):
    """A phase end that inherited the starter phase's evidence of the same
    bytes takes the starter phase's measurement and coverage matrix, rebound
    to the coverage phase, and captures nothing."""
    ctx = _make_ctx(tmp_path)
    suite = _phase_end(ctx, "starter")
    starter = orchestrator.TestPipelineResult(test_file_name=suite.name)
    orchestrator._measure_phase(ctx, starter, "starter", suite)
    _phase_end(ctx, "coverage", inherited_from="starter")
    monkeypatch.setattr(measurement, "_capture_coverage_matrix",
                        lambda *a, **kw: pytest.fail("an inherited measurement captured"))
    result = orchestrator.TestPipelineResult(test_file_name=suite.name)
    orchestrator._measure_phase(ctx, result, "coverage", suite)
    taken = result.phase_measurements["coverage"]
    assert taken["phase"] == "coverage"
    assert taken["values"] == starter.phase_measurements["starter"]["values"]
    assert (orchestrator._archive_dir(ctx, "coverage") / measurement._COVERAGE_MATRIX_FILE).read_bytes() == (
        orchestrator._archive_dir(ctx, "starter") / measurement._COVERAGE_MATRIX_FILE).read_bytes()


def test_a_reused_phase_takes_its_own_record(tmp_path, monkeypatch, no_capture):
    """A reused or resumed phase takes the measurement it recorded for the
    bytes its record names, and measures nothing again."""
    ctx = _make_ctx(tmp_path)
    suite = _phase_end(ctx, "mutation")
    orchestrator._measure_phase(ctx, orchestrator.TestPipelineResult(), "mutation", suite)
    reused = replace(ctx, reuse=orchestrator.ReuseFlags(starter=True, coverage=True, mutation=True))
    monkeypatch.setattr(measurement, "_descriptive_values",
                        lambda *a, **kw: pytest.fail("a reused phase measured again"))
    result = orchestrator.TestPipelineResult(test_file_name=suite.name)
    orchestrator._measure_phase(reused, result, "mutation", suite)
    assert result.phase_measurements["mutation"]["values"]["mutants_killed"] == 2


def test_a_restored_phase_whose_file_was_replaced_is_measured_from_its_records(
        tmp_path, monkeypatch, no_capture):
    """A reused starter and coverage phase without measurement records, whose
    file the reused mutation phase replaced, take their measurements from
    their phase end's records alone, bound to the bytes their records name,
    and record it. Neither measures the tests directory's file."""
    ctx = _make_ctx(tmp_path)
    _phase_end(ctx, "starter")
    _phase_end(ctx, "coverage")
    suite = ctx.work_tests / "test_foo.py"
    suite.write_text(SUITE + "\n\ndef test_g():\n    assert f() != 2\n", encoding="utf-8")
    reused = replace(ctx, reuse=orchestrator.ReuseFlags(starter=True, coverage=True, mutation=True))
    monkeypatch.setattr(measurement, "_descriptive_values",
                        lambda *a, **kw: pytest.fail("the tests directory's file was measured"))
    result = orchestrator.TestPipelineResult(test_file_name=suite.name)
    orchestrator._measure_phase(reused, result, "starter", None)
    orchestrator._measure_phase(reused, result, "coverage", suite)
    for phase in ("starter", "coverage"):
        measured = result.phase_measurements[phase]
        assert (measured["phase"], measured["source_sha256"], measured["execution_name"]) == (
            phase, source_sha256(SUITE), "test_foo.py")
        values = measured["values"]
        assert (values["line_coverage"], values["branch_coverage"], values["mutants_killed"],
                values["mutation_measurement_state"]) == (90.0, 85.0, 2, "complete")
        written = orchestrator._archive_dir(ctx, phase) / measurement._MEASUREMENT_FILE
        assert json.loads(written.read_text(encoding="utf-8")) == measured


def test_a_reused_row_counts_no_other_targets_file(tmp_path, monkeypatch, no_capture):
    """A tests folder holding only another target's file gives a reused
    coverage phase no suite, although its phase end's records remain: the
    phase is not measured, and the row has no delivered counts."""
    ctx = _make_ctx(tmp_path)
    _phase_end(ctx, "coverage").unlink()
    (ctx.work_tests / "test_bar.py").write_text(SUITE, encoding="utf-8")
    # The restored file passes its validity and collection checks, so its
    # name alone decides.
    monkeypatch.setattr(orchestrator, "_verify_restored_phase_validity", lambda *_a, **_kw: (True, ""))
    monkeypatch.setattr(orchestrator, "_restored_test_file_collects", lambda _ctx, _name: (True, ""))
    reused = replace(ctx, reuse=orchestrator.ReuseFlags(starter=True, coverage=True))
    result = orchestrator.TestPipelineResult()
    restored = orchestrator._restore_coverage_test_file_from_disk(reused, result)
    # The restore path measures the file it restores.
    if restored:
        orchestrator._measure_phase(reused, result, "coverage", reused.work_tests / restored)
    results.write_tests_row(results_dir=tmp_path, workspace="rank1_foo", target_number=1,
                            file_path="src/foo.py", phase_measurements=result.phase_measurements,
                            coverage_reused=True)
    assert _read_one_row(tmp_path)["test_count_delivered"] == ""


@pytest.mark.parametrize("matrices_of, incomplete, reason", [
    (OTHER, False, "the coverage phase's measurement of its delivered suite gave no line coverage"),
    (None, True, "the coverage phase's measurement of its delivered suite left mutants "
                 "untested, so it reports no full-catalogue score"),
])
def test_a_phase_whose_measurement_lacks_a_result_is_recorded_failed(
        tmp_path, no_capture, matrices_of, incomplete, reason):
    """A phase that ran in this run and whose measurement gives no line
    coverage or no full-catalogue score is recorded failed with its reason.
    Its suite stays, so the target goes on: it is no failed coverage phase,
    and a requested stop after it is reached."""
    ctx = _make_ctx(tmp_path, stop_after_phase="coverage")
    ctx.started_phases.add("coverage")
    suite = _phase_end(ctx, "coverage", matrices_of=matrices_of)
    if incomplete:
        path = orchestrator._archive_dir(ctx, "coverage") / "selected_kill_matrix.json"
        matrix = json.loads(path.read_text(encoding="utf-8"))
        matrix[mutation.INCOMPLETE_KEY] = {"reason": "time limit"}
        path.write_text(json.dumps(matrix), encoding="utf-8")
    result = orchestrator.TestPipelineResult(test_file_name=suite.name,
                                             phase_outcomes={"coverage": "ok"})
    orchestrator._measure_phase(ctx, result, "coverage", suite)
    assert (result.phase_outcomes["coverage"], result.phase_outcomes["coverage_detail"]) == (
        "failed", reason)
    assert result.measurement_failures == {"coverage": reason}
    assert suite.read_text(encoding="utf-8") == SUITE
    assert not result.coverage_phase_failed
    assert orchestrator._requested_phase_stop(ctx, result, "coverage")


def test_a_reused_phase_is_judged_by_its_recorded_measurement(tmp_path, monkeypatch, no_capture):
    """A reused phase takes the measurement it recorded, without measuring
    again, and is judged by it again: its missing coverage is a measurement
    failure, which the row shows, while the phase keeps its restored
    outcome and its suite stays usable."""
    ctx = _make_ctx(tmp_path)
    suite = _phase_end(ctx, "coverage", matrices_of=OTHER)
    orchestrator._measure_phase(ctx, orchestrator.TestPipelineResult(), "coverage", suite)
    monkeypatch.setattr(measurement, "_descriptive_values",
                        lambda *a, **kw: pytest.fail("a reused phase measured again"))
    result = orchestrator.TestPipelineResult(test_file_name=suite.name,
                                             phase_outcomes={"coverage": "skipped_reused"})
    orchestrator._measure_phase(replace(ctx, reuse=orchestrator.ReuseFlags(coverage=True)),
                                result, "coverage", suite)
    assert result.measurement_failures == {
        "coverage": "the coverage phase's measurement of its delivered suite gave no line coverage"}
    assert result.phase_outcomes["coverage"] == "skipped_reused"
    assert not result.coverage_phase_failed


def test_a_phase_without_a_phase_end_record_is_not_measured(tmp_path, no_capture):
    """A phase that wrote no phase end record delivered no suite of its own,
    so it has no measurement and writes no files."""
    ctx = _make_ctx(tmp_path)
    suite = ctx.work_tests / "test_foo.py"
    suite.write_text(SUITE, encoding="utf-8")
    result = orchestrator.TestPipelineResult(test_file_name=suite.name)
    orchestrator._measure_phase(ctx, result, "mutation", suite)
    assert result.phase_measurements == {}
    assert not (orchestrator._archive_dir(ctx, "mutation") / measurement._MEASUREMENT_FILE).exists()


def test_a_failed_measurement_removes_the_tests_directory_matrices(tmp_path, monkeypatch, no_capture):
    """A measurement that fails leaves no measurement, the matrices an
    earlier phase published are removed, so they describe no other suite,
    and the phase that ran is recorded failed with the error."""
    ctx = _make_ctx(tmp_path)
    ctx.started_phases.add("coverage")
    suite = _phase_end(ctx, "coverage")
    for name in ("kill_matrix.json", measurement._COVERAGE_MATRIX_FILE):
        (ctx.work_tests / name).write_text("{}", encoding="utf-8")

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(measurement, "_descriptive_values", broken)
    result = orchestrator.TestPipelineResult(test_file_name=suite.name)
    orchestrator._measure_phase(ctx, result, "coverage", suite)
    assert result.phase_measurements == {}
    assert not (ctx.work_tests / "kill_matrix.json").exists()
    assert not (ctx.work_tests / measurement._COVERAGE_MATRIX_FILE).exists()
    assert result.measurement_failures == {"coverage": (
        "the coverage phase's measurement of its delivered suite failed "
        "(OSError: disk full)")}


def test_the_capture_stages_the_suite_alone_and_removes_no_test(tmp_path, monkeypatch):
    """The coverage-matrix capture runs the delivered suite staged alone under
    its delivered name in a directory of its own, and the measurement leaves
    the delivered file as it was."""
    ctx = _make_ctx(tmp_path)
    suite = _phase_end(ctx, "coverage")
    backend = orchestrator.languages.get_backend("python")
    real = type(backend).capture_coverage_matrix
    staged = []

    def capture(self, *, test_paths, **kwargs):
        staged.extend(Path(path) for path in test_paths)
        return real(self, test_paths=test_paths, **kwargs)

    monkeypatch.setattr(type(backend), "capture_coverage_matrix", capture)
    result = orchestrator.TestPipelineResult(test_file_name=suite.name)
    orchestrator._measure_phase(ctx, result, "coverage", suite)
    assert [path.name for path in staged] == ["test_foo.py"]
    assert staged[0].parent != ctx.work_tests
    assert suite.read_text(encoding="utf-8") == SUITE
    matrix = json.loads((orchestrator._archive_dir(ctx, "coverage")
                         / measurement._COVERAGE_MATRIX_FILE).read_text(encoding="utf-8"))
    assert matrix["source_sha256"] == source_sha256(SUITE)


def test_an_incomplete_catalogue_gives_its_lower_bound_and_untested_count():
    """A kill matrix the engine stamped incomplete gives no score, its lower
    bound and how many mutants it left untested."""
    matrix = {mutation.INCOMPLETE_KEY: {"reason": "time limit"},
              "mutants": [{"id": "a", "status": "killed", "killers": ["t"]},
                          {"id": "b", "status": "survived", "killers": []},
                          {"id": "c", "status": "untested", "killers": []}]}
    values = measurement._mutation_values(matrix)
    assert values["mutation_measurement_state"] == "incomplete"
    assert values["mutation_score"] is None
    assert values["mutants_untested"] == 1
    assert values["mutation_score_lower_bound"] == pytest.approx(100 / 3)


def _measured(phase, line, mutation_score):
    return {"phase": phase, "source_sha256": source_sha256(SUITE), "execution_name": "test_foo.py",
            "values": {"line_coverage": line, "branch_coverage": line - 10,
                       "mutation_score": mutation_score, "mutation_score_selective": mutation_score,
                       "mutation_measurement_state": "complete"}}


def test_each_phase_s_columns_hold_its_own_measurement():
    """A phase's tests.csv columns are its own measurement's values, for
    every phase."""
    coverage = measurement.phase_columns("coverage", _measured("coverage", 80.0, 50.0))
    assert (coverage["coverage_original_line"],
            coverage["coverage_original_mutation_full"]) == (80.0, 50.0)
    mutation = measurement.phase_columns("mutation", _measured("mutation", 85.0, 70.0))
    assert (mutation["mutation_original_line"],
            mutation["mutation_original_mutation_full"]) == (85.0, 70.0)


@pytest.mark.parametrize("value, timed", [
    ("off", set()), ("all", {"starter", "coverage", "mutation"}), ("last", {"mutation"}),
    ("starter, mutation", {"starter", "mutation"}),
])
def test_each_timing_value_times_its_phases(monkeypatch, value, timed):
    """off times no phase, all every phase, last the mutation phase and a
    list the phases it names."""
    set_phase_value(monkeypatch, measurement._TIMING_CONFIG, "measure", value)
    assert {phase for phase in ("starter", "coverage", "mutation")
            if measurement._timed(phase)} == timed


def _timing_spy(monkeypatch):
    """Each suite timing's file and timeout, the timing a median of 7 ms."""
    calls = []

    def timing(phase, target_file_path, suite_path, timeout):
        calls.append((Path(suite_path).name, timeout))
        return {**dict.fromkeys(measurement._TIMING_VALUES), "suite_timing_median_ms": 7.0}

    monkeypatch.setattr(measurement, "_suite_timing", timing)
    return calls


@pytest.mark.parametrize("value, timed", [("coverage", True), ("mutation", False)])
def test_a_timed_phase_records_its_suite_timing_with_its_own_timeout(
        tmp_path, monkeypatch, no_capture, value, timed):
    """A phase [timing] measure names times its delivered suite at its end,
    each run under the phase's suite_run_timeout_seconds, and its measurement
    holds the timing and says so. Another phase times nothing."""
    set_phase_value(monkeypatch, measurement._TIMING_CONFIG, "measure", value)
    calls = _timing_spy(monkeypatch)
    ctx = _make_ctx(tmp_path)
    suite = _phase_end(ctx, "coverage")
    result = orchestrator.TestPipelineResult(test_file_name=suite.name)
    orchestrator._measure_phase(ctx, result, "coverage", suite)
    measured = result.phase_measurements["coverage"]
    assert measured["settings"]["timing"] is timed
    assert measured["values"].get("suite_timing_median_ms") == (7.0 if timed else None)
    assert calls == ([("test_foo.py", measurement._suite_run_timeout("coverage"))] if timed else [])


def test_a_reused_phase_whose_record_lacks_timing_is_timed(tmp_path, monkeypatch, no_capture):
    """A reused phase takes its record, and the suite timing this run asks
    for and the record lacks is measured when the tests directory holds its
    suite, as a finished run is timed through a reuse."""
    ctx = _make_ctx(tmp_path)
    suite = _phase_end(ctx, "mutation")
    orchestrator._measure_phase(ctx, orchestrator.TestPipelineResult(), "mutation", suite)
    set_phase_value(monkeypatch, measurement._TIMING_CONFIG, "measure", "last")
    calls = _timing_spy(monkeypatch)
    result = orchestrator.TestPipelineResult(test_file_name=suite.name)
    orchestrator._measure_phase(replace(ctx, reuse=orchestrator.ReuseFlags(mutation=True)),
                                result, "mutation", suite)
    measured = result.phase_measurements["mutation"]
    assert (measured["settings"]["timing"], measured["values"]["suite_timing_median_ms"]) == (True, 7.0)
    assert measured["values"]["mutants_killed"] == 2
    assert len(calls) == 1
