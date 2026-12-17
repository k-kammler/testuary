"""The phases' measurements after inherited phase ends run no mutation engine.

Each phase measures the suite it delivered at its end, and a phase end that
inherited its evidence takes its predecessor's measurement. The target here
measured the starter phase's end on an unchanged suite and reused that
evidence at the ends of the coverage and mutation phases, so every per-phase
number and the run's result equal the starter measurement and the records
name the source phases.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest
from langadapter.mutation import upgrade_kill_matrix

import test_unchanged_suite_mutation_boundary as mutation_boundary
from testuary import languages
from testuary.languages import mutation as _kill_matrix
from testuary import measurement
from testuary import target_phases as orchestrator

# The code under test reads the run's settings: each test runs in one.
pytestmark = pytest.mark.usefixtures("default_run")


@pytest.fixture
def target(tmp_path, monkeypatch):
    """A target after all three phase ends ran on an unchanged suite, with
    each phase's measurement taken as the phases take it at their ends."""
    run, _work = mutation_boundary._drive_unchanged(
        tmp_path, monkeypatch, agent_matrix=True)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("a measurement touched the mutation engine")

    monkeypatch.setattr(
        orchestrator.measurement, "union_mutation_runner", forbidden)
    monkeypatch.setattr(
        type(languages.get_backend("python")), "mutation_runner", forbidden)
    monkeypatch.setattr(measurement, "_capture_coverage_matrix", lambda *a, **kw: None)
    for phase in ("starter", "coverage", "mutation"):
        orchestrator._measure_phase(run.ctx, run.result, phase, run.suite_path)
    return run


def _archived(run, phase, name):
    return json.loads(
        (run.ctx.results_dir / run.ctx.workspace / "r0" / "archive" / phase / name)
        .read_text("utf-8"))


def test_each_phase_s_measurement_reads_its_delivered_suite_s_matrices(target):
    """Each phase's measurement is its delivered suite's persisted matrix and
    coverage. A reusing coverage phase end inherited the starter files, so
    its measurement equals the starter one, and so does the mutation
    phase's."""
    starter_km = _archived(target, "starter", "selected_kill_matrix.json")
    starter_cov = _archived(target, "starter", "selected_coverage_matrix.json")
    measured = target.result.phase_measurements
    for phase in ("starter", "coverage", "mutation"):
        values = measured[phase]["values"]
        assert measured[phase]["phase"] == phase
        assert values["mutation_score"] == _kill_matrix.matrix_score_percent(starter_km)
        assert (values["line_coverage"], values["branch_coverage"]) == (
            starter_cov["line"], starter_cov["branch"])
    assert _archived(target, "coverage", "consolidation_record.json")[
        "inherited_from"] == "starter"
    assert _archived(target, "mutation", "consolidation_record.json")[
        "inherited_from"] == "coverage"


def test_the_run_s_mutation_score_after_two_reuses_is_the_starter_measurement(target):
    """Both later phase ends inherited, so the run's mutation score, the
    last measurement's, and every phase's columns equal the starter
    measurement."""
    score = _kill_matrix.matrix_score_percent(
        _archived(target, "starter", "selected_kill_matrix.json"))
    measured = target.result.phase_measurements
    columns = {phase: measurement.phase_columns(phase, measured[phase])[
        f"{phase}_original_mutation_full"] for phase in ("starter", "coverage", "mutation")}
    assert columns == dict.fromkeys(("starter", "coverage", "mutation"), score)
    last = measurement.measurement_of_last_phase(measured)["values"]
    assert (last["mutation_score"], last["mutation_measurement_state"]) == (score, "complete")


def test_a_resumed_mutation_phase_takes_its_recorded_measurement(target, monkeypatch):
    """A resume restores the mutation phase, which takes the measurement it
    recorded of the matrix persisted at its end, and measures nothing
    again."""
    recorded = target.result.phase_measurements["mutation"]
    resumed_ctx = replace(target.ctx, reuse=orchestrator.ReuseFlags(mutation=True))
    monkeypatch.setattr(measurement, "_descriptive_values",
                        lambda *a, **kw: pytest.fail("the resumed phase measured again"))
    result = orchestrator.TestPipelineResult(test_file_name=target.suite_path.name)
    orchestrator._measure_phase(resumed_ctx, result, "mutation", target.suite_path)
    assert result.phase_measurements["mutation"]["values"] == recorded["values"]
    assert json.loads((target.ctx.work_tests / "kill_matrix.json").read_text("utf-8")) == (
        upgrade_kill_matrix(_archived(target, "mutation", "selected_kill_matrix.json")))
