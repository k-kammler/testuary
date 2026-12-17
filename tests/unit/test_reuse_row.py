"""tests.csv's row after a reuse or a resume holds only this run's phases.

The run starts from the earlier row of the same file and run. It keeps the
cells of the phases it reused or resumed, and every other phase's cells
are what this run wrote, or empty. A crash row rebuilds only the phases
this run started, reused or resumed."""
from __future__ import annotations

import copy
import csv
from types import SimpleNamespace

import pytest

from testuary import measurement, orchestrator, phase_state
from testuary import results as csv_writer
from testuary import target_phases as phases

# The code under test reads the run's settings: each test runs in one.
pytestmark = pytest.mark.usefixtures("default_run")

#: Cells of the earlier run's mutation phase and the run's result cells
#: that a run which did not take those phases over must not keep.
NOT_KEPT = ("mutation_status", "mutation_turns", "mutation_requests", "mutation_input_tokens",
            "mutation_merged_tests", "mutation_delivered_from", "mutation_switched",
            "mutation_score_selective", "mutants_total", "mutation_original_line",
            "assertion_count_delivered", "lint_smells_tests", "mutation_score",
            "line_coverage", "score")


def _earlier_row(results_dir) -> dict:
    """An earlier complete row of target 1, run 0: every cell holds 11, the
    statuses their words and the error its text."""
    header = csv_writer.TESTS_FIELDNAMES + measurement.phase_column_names()
    row = {column: "11" for column in header}
    row.update(target_number="1", run="0", file_path="calc.py", starter_status="ok",
               coverage_status="success", mutation_status="success",
               error="the earlier run's error", below_minimum_reason="",
               source_observations="")
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "tests.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerow(row)
    return row


def _row(results_dir) -> dict:
    with (results_dir / "tests.csv").open(encoding="utf-8-sig", newline="") as handle:
        [row] = list(csv.DictReader(handle))
    return row


def _earlier_block(target_dir, phase: str, seconds: float, **metrics) -> None:
    """The earlier run's complete block of ``phase`` with one ran segment."""
    state = phase_state.load(target_dir)
    state[phase] = {"0": {"status": phase_state.COMPLETE, "metrics": metrics,
                          "segments": [{"outcome": "ran", "seconds": seconds}]}}
    phase_state.save(target_dir, state)


def _invocation(tmp_path, reused):
    """A one-file invocation that reuses ``reused`` phases: the invocation,
    its file and the file's target directory."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("", encoding="utf-8")
    target = project / "calc.py"
    target.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    output = tmp_path / "output"
    invocation = orchestrator._Invocation(
        SimpleNamespace(resume=False, runs=1, run=None, stop_after_phase=None),
        project_name="project", projects_root=project.resolve(), container_run=False,
        results_dir=output / "results", logs_dir=output / "logs", work_root=output / "_work",
        file_count=1, reused=frozenset(reused))
    top_file = {"target_number": 1, "file_path": str(target)}
    target_dir = invocation.results_dir / invocation.locate(top_file)[2]
    target_dir.mkdir(parents=True)
    return invocation, top_file, target_dir


def _file_run(tmp_path, monkeypatch, *, reused, started, result):
    """One file's run with ``reused`` phases from the earlier run whose
    phases report ``result``: the earlier row and its row afterwards. The
    phases this run started are ``started``."""
    invocation, top_file, target_dir = _invocation(tmp_path, reused)
    earlier = _earlier_row(invocation.results_dir)
    if "mutation" not in reused and "mutation" not in started:
        _earlier_block(target_dir, "mutation", 100.0)

    def run_phases(ctx, **_kwargs):
        getattr(ctx, "started_phases", set()).update(started)
        return result

    monkeypatch.setattr(orchestrator, "_restore_preserved_tests", lambda **_k: True)
    monkeypatch.setattr(orchestrator, "_run_target_phases_guarded", run_phases)
    orchestrator._FileRun(invocation, top_file).execute()
    return earlier, _row(invocation.results_dir)


def _segment(seconds, *, start, domain, parts=None):
    """A ran segment of ``seconds`` that started at ``start`` in clock domain
    ``domain``, with its time ``parts``."""
    return {"outcome": phase_state.SEGMENT_RAN, "seconds": seconds, "start_t_mono_s": start,
            "clock_domain_id": domain, "parts": parts or {}}


def _timed_file_run(tmp_path, monkeypatch, *, reused, started, result, blocks):
    """``_file_run`` over the earlier run's phase_state ``blocks``, whose run
    timer stops and whose time cells refresh as the invocation's file loop
    does. The phases this run started are marked started, as their start
    marks them. Returns the row and the target directory."""
    invocation, top_file, target_dir = _invocation(tmp_path, reused)
    _earlier_row(invocation.results_dir)
    phase_state.save(target_dir, blocks)

    def run_phases(ctx, **_kwargs):
        for phase in started:
            phase_state.mark_started(target_dir, phase, target_number=1, stem="calc",
                                     target_file_path="calc.py",
                                     canonical_source_path=ctx.canonical_path)
        getattr(ctx, "started_phases", set()).update(started)
        return result

    monkeypatch.setattr(orchestrator, "_restore_preserved_tests", lambda **_k: True)
    monkeypatch.setattr(orchestrator, "_run_target_phases_guarded", run_phases)
    orchestrator._FileRun(invocation, top_file).execute()
    invocation.run_timer.stop()
    csv_writer.refresh_tests_row_durations(
        invocation.results_dir, workspace=target_dir.name, target_number=1)
    return _row(invocation.results_dir), target_dir


#: The earlier run's records: its pipeline took 1000 s in an earlier boot,
#: its starter and coverage phases 30 s and 50 s of model time 20 s and
#: 40 s, its mutation phase 400 s with 300 s of mutation time.
EARLIER_BLOCKS = {
    phase_state.SEGMENT_PIPELINE: {"0": {"segments": [
        _segment(1000.0, start=5.0, domain="boot-earlier")]}},
    "starter": {"0": {"status": phase_state.COMPLETE, "segments": [
        _segment(30.0, start=10.0, domain="boot-earlier", parts={"model": 20.0})]}},
    "coverage": {"0": {"status": phase_state.COMPLETE, "segments": [
        _segment(50.0, start=40.0, domain="boot-earlier", parts={"model": 40.0})]}},
    "mutation": {"0": {"status": phase_state.COMPLETE, "segments": [
        _segment(400.0, start=90.0, domain="boot-earlier", parts={"mutation": 300.0})]}},
}


def test_every_column_has_one_owner():
    """Each column of tests.csv belongs to one phase, the delivered suite
    or the run itself, whose cells each write sets anew."""
    header = csv_writer.TESTS_FIELDNAMES + measurement.phase_column_names()
    owned = [column for columns in csv_writer._phase_cells().values() for column in columns]
    run_own = [column for column in header
               if column in ("target_number", "run", "file_path", "score", "error",
                             "below_minimum_reason")
               or column.startswith(("duration_s_", "time_"))]
    assert len(owned) == len(set(owned))
    assert sorted(owned + run_own) == sorted(header)


def test_a_run_that_never_reached_the_mutation_phase_keeps_no_earlier_cells_of_it(
        tmp_path, monkeypatch):
    """--reuse starter, and this run's coverage phase fails: the row keeps
    the reused starter phase and holds nothing of the earlier mutation
    phase or the delivered suite, their times included."""
    result = phases.TestPipelineResult(phase_outcomes={
        "starter": "skipped_reused", "coverage": "failed", "coverage_detail": "no tests"})
    earlier, row = _file_run(tmp_path, monkeypatch, reused={"starter"}, started={"coverage"},
                             result=result)
    assert {column: row[column] for column in NOT_KEPT} == dict.fromkeys(NOT_KEPT, "")
    assert row["mutation_duration_s"] == ""
    assert row["error"] != "the earlier run's error"
    assert (row["starter_status"], row["starter_requests"]) == ("ok", "11")


def test_a_mutation_phase_that_ended_early_keeps_no_earlier_cells(tmp_path, monkeypatch):
    """--reuse coverage, and this run's mutation phase fails without a
    result: the row keeps the reused starter and coverage phases and none
    of the earlier mutation phase's cells or the run's result cells."""
    result = phases.TestPipelineResult(phase_outcomes={
        "starter": "skipped_reused", "coverage": "skipped_reused", "mutation": "failed"})
    earlier, row = _file_run(tmp_path, monkeypatch, reused={"starter", "coverage"},
                             started={"mutation"}, result=result)
    assert {column: row[column] for column in NOT_KEPT} == dict.fromkeys(NOT_KEPT, "")
    # The reused coverage phase's status reads reused, and its cells stay.
    assert (row["coverage_status"], row["coverage_requests"], row["coverage_merged_tests"]) == (
        "reused", "11", "11")


def test_the_cells_of_a_reused_mutation_phase_stay(tmp_path, monkeypatch):
    """--reuse mutation: the row keeps the reused mutation phase's cells,
    while the result cells, which no measurement of this run gave, keep
    none."""
    result = phases.TestPipelineResult(phase_outcomes={
        "starter": "skipped_reused", "coverage": "skipped_reused",
        "mutation": "skipped_reused"})
    earlier, row = _file_run(tmp_path, monkeypatch, reused={"starter", "coverage", "mutation"},
                             started=set(), result=result)
    assert (row["mutation_status"], row["mutation_requests"], row["mutation_switched"]) == (
        "success", "11", "11")
    assert (row["mutation_score"], row["mutants_total"]) == ("", "")


def test_a_crash_row_rebuilds_only_the_phases_this_run_took(tmp_path, default_run):
    """--reuse starter, and this run's coverage phase crashes: the crash row
    holds nothing of the earlier run's complete mutation phase."""
    target = tmp_path / "calc.py"
    target.write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    results_dir = tmp_path / "results"
    target_dir = results_dir / "calc"
    target_dir.mkdir(parents=True)
    _earlier_row(results_dir)
    _earlier_block(target_dir, "mutation", 100.0, mutation_score=80.0,
                   mutation_file="test_calc.py")
    phase_state.mark_started(target_dir, "coverage", target_number=1, stem="calc",
                             target_file_path="calc.py", canonical_source_path=target)
    ctx = phases.TargetPhasesContext(
        log_print=lambda *a, **k: None, project_name="p", workspace="calc",
        top_file={"target_number": 1, "file_path": str(target), "key_functions": []},
        canonical_path=target, work_tests=tmp_path / "work" / "tests", results_dir=results_dir,
        target_logs_dir=tmp_path / "logs", reuse=phases.ReuseFlags(starter=True))
    getattr(ctx, "started_phases", set()).add("coverage")

    def crash(_ctx):
        raise ValueError("the coverage loop broke")

    assert orchestrator._run_target_phases_guarded(
        ctx, run_phase=crash, results_dir=results_dir, workspace="calc", target_number=1,
        file_path=str(target), run_idx=0, log=lambda message, level=0: None) is None
    row = _row(results_dir)
    assert row["coverage_status"] == "crashed"
    assert (row["mutation_status"], row["mutation_score"], row["mutation_requests"]) == ("", "", "")


def test_a_reuse_row_counts_this_runs_work_and_the_reused_phases(tmp_path, monkeypatch):
    """--reuse coverage, and this run's mutation phase ends without work:
    the run's total is its own pipeline plus the 80 s the reused starter
    and coverage phases took to produce, and holds nothing of the earlier
    run's pipeline or mutation phase. The run records where it began and
    what it reused."""
    result = phases.TestPipelineResult(phase_outcomes={
        "starter": "skipped_reused", "coverage": "skipped_reused", "mutation": "failed"})
    row, target_dir = _timed_file_run(
        tmp_path, monkeypatch, reused={"starter", "coverage"}, started={"mutation"},
        result=result, blocks=copy.deepcopy(EARLIER_BLOCKS))
    assert 80.0 <= float(row["duration_s_target"]) < 90.0
    assert float(row["time_model_s"]) == 60.0
    assert row["time_mutation_s"] == ""
    assert 20.0 <= float(row["time_other_s"]) < 30.0
    assert (row["starter_duration_s"], row["coverage_duration_s"]) == ("30.0", "50.0")
    reuse = phase_state.load(target_dir)[phase_state.SEGMENT_PIPELINE]["0"].get("reuse", {})
    assert reuse.get("phases") == ["coverage", "starter"]


def test_a_run_that_reuses_no_phase_counts_from_its_own_start(tmp_path, monkeypatch):
    """A run that reuses no phase, in a run directory that an earlier
    --reuse starter run left and the starter-suite reuse setting kept: its
    total is its own pipeline, without the earlier run's 1000 s pipeline or
    the 30 s of the starter phase that run reused. It records its own start
    and no reused phase."""
    blocks = copy.deepcopy(EARLIER_BLOCKS)
    blocks[phase_state.SEGMENT_PIPELINE]["0"]["reuse"] = {
        "started_t_mono_s": 4.0, "started_clock_domain_id": "boot-earlier", "phases": ["starter"]}
    result = phases.TestPipelineResult(phase_outcomes={"coverage": "failed"})
    row, target_dir = _timed_file_run(tmp_path, monkeypatch, reused=set(), started={"coverage"},
                                      result=result, blocks=blocks)
    assert 0.0 <= float(row["duration_s_target"]) < 10.0
    reuse = phase_state.load(target_dir)[phase_state.SEGMENT_PIPELINE]["0"]["reuse"]
    assert (reuse["phases"], reuse["started_clock_domain_id"] == "boot-earlier") == ([], False)


def test_a_run_in_a_new_run_directory_records_no_reuse(tmp_path, monkeypatch):
    """A run in a run directory without an earlier run's work counts
    every segment as its own, and its phase record holds no reuse."""
    result = phases.TestPipelineResult(phase_outcomes={"coverage": "failed"})
    row, target_dir = _timed_file_run(tmp_path, monkeypatch, reused=set(), started={"coverage"},
                                      result=result, blocks={})
    assert 0.0 <= float(row["duration_s_target"]) < 10.0
    assert "reuse" not in phase_state.load(target_dir)[phase_state.SEGMENT_PIPELINE]["0"]


def test_a_resumed_reuse_run_counts_from_the_reuse(tmp_path):
    """A run that began as a reuse and was resumed after a restart counts
    both its attempts, in either boot, and the reused starter phase's 30 s,
    and nothing of the earlier run's pipeline."""
    target_dir = tmp_path / "calc"
    target_dir.mkdir()
    blocks = {phase: copy.deepcopy(EARLIER_BLOCKS[phase])
              for phase in (phase_state.SEGMENT_PIPELINE, "starter")}
    pipeline = blocks[phase_state.SEGMENT_PIPELINE]["0"]
    pipeline["reuse"] = {"started_t_mono_s": 100.0, "started_clock_domain_id": "boot-reuse",
                         "phases": ["starter"]}
    pipeline["segments"] += [_segment(40.0, start=101.0, domain="boot-reuse"),
                             _segment(60.0, start=3.0, domain="boot-resume")]
    phase_state.save(target_dir, blocks)
    assert phase_state.target_seconds(target_dir, 0) == 130.0


def test_a_resumed_run_without_a_reuse_counts_every_attempt(tmp_path):
    """A resumed run whose record holds no reuse key, as a run directory
    of an earlier Testuary version holds, counts every attempt of the run."""
    target_dir = tmp_path / "calc"
    target_dir.mkdir()
    phase_state.save(target_dir, {phase_state.SEGMENT_PIPELINE: {"0": {"segments": [
        _segment(40.0, start=1.0, domain="boot-a"), _segment(60.0, start=3.0, domain="boot-b")]}},
        "starter": copy.deepcopy(EARLIER_BLOCKS["starter"])})
    assert phase_state.target_seconds(target_dir, 0) == 100.0
