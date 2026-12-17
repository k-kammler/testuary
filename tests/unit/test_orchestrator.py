"""Tests for the helpers of ``testuary.orchestrator``, which drives the test
phases of one target: result shapes, phase decisions and outcome
bookkeeping, with isolated fixtures and mocked dependencies."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from testuary import results as csv_writer
from testuary.generation_evidence import source_sha256
from testuary import target_phases as orchestrator

# The code under test reads the run's settings: each test runs in one.
pytestmark = pytest.mark.usefixtures("default_run")


@pytest.fixture(autouse=True)
def _restored_suites_pass_as_delivered(monkeypatch):
    """Accept the check of a restored delivered suite. These
    tests restore suites under --reuse, and the check would run them against
    whatever project tree the fake target resolves to.
    test_orchestrator_phases.py and test_phase_end_normal_run.py cover it."""
    monkeypatch.setattr(orchestrator, "_check_restored_delivered_suite",
                        lambda _ctx, _path: (True, ""))


# ReuseFlags / TestPipelineResult defaults

def test_reuse_flags_default_all_phases_run() -> None:
    sf = orchestrator.ReuseFlags()
    assert (sf.starter, sf.coverage, sf.mutation) == (False, False, False)


def test_test_pipeline_result_default_is_empty() -> None:
    """The orchestrator fills the fields as each phase finishes. The list
    and dict defaults are not shared between instances."""
    r1 = orchestrator.TestPipelineResult()
    r2 = orchestrator.TestPipelineResult()
    r1.phase_outcomes["coverage"] = "ok"
    assert r2.phase_outcomes == {}


# coverage_phase_failed property

def test_a_coverage_outcome_the_phase_never_records_is_not_a_failure() -> None:
    """Only ``failed`` fails the coverage phase, the one failing outcome it
    records."""
    r = orchestrator.TestPipelineResult()
    r.phase_outcomes["coverage"] = "skipped_no_file"
    assert r.coverage_phase_failed is False


def test_coverage_phase_failed_default_no_outcome_recorded() -> None:
    """Before any phase recorded an outcome, the property is False."""
    r = orchestrator.TestPipelineResult()
    assert r.coverage_phase_failed is False


# _record_outcome

# _coverage_failure_reason

def test_coverage_failure_reason_for_missing_file_on_disk() -> None:
    """Another file name than test_failed.py, missing on disk, gives 'file
    missing on disk', which points to a lost write or an early return
    before the flush."""
    result_obj = SimpleNamespace(
        status="ok",
        test_file_name="test_collections_abc.py",
    )
    reason = orchestrator._coverage_failure_reason(result_obj)
    assert "file missing on disk" in reason


# The restore of a reused phase's delivered suite

def _make_ctx(tmp_path: Path, **overrides) -> orchestrator.TargetPhasesContext:
    """Build a minimal TargetPhasesContext for the file-discovery helpers
    that do not need the full agent stack."""
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    work_tests = work_dir / "tests"
    work_tests.mkdir()
    canonical_path = tmp_path / "src" / "foo.py"
    canonical_path.parent.mkdir()
    canonical_path.write_text("def f():\n    return 1\n", encoding="utf-8")
    (canonical_path.parent / "pyproject.toml").write_text("", encoding="utf-8")
    defaults = dict(
        project_name="proj",
        workspace="rank1_test",
        top_file={
            "file_path": str(canonical_path),
            "canonical_path": str(canonical_path),
            "target_number": 1,
        },
        canonical_path=canonical_path,
        work_tests=work_tests,
        results_dir=tmp_path / "results",
        target_logs_dir=tmp_path / "logs",
        reuse=orchestrator.ReuseFlags(starter=True),
        log_print=lambda *a, **k: None,
    )
    defaults.update(overrides)
    return orchestrator.TargetPhasesContext(**defaults)


def _persist_restored_validity(
    ctx: orchestrator.TargetPhasesContext, phase: str, source_path: Path,
) -> None:
    from testuary import languages
    from testuary import evidence as validity
    from testuary import project

    archive = ctx.results_dir / ctx.workspace / "r0" / "archive" / phase
    archive.mkdir(parents=True, exist_ok=True)
    source = source_path.read_text(encoding="utf-8")
    backend = languages.get_backend("python")
    identity = backend.generated_test_target_identity(
        str(ctx.canonical_path), project.resolve_source_dir(str(ctx.canonical_path)),
    )
    validity.write_json_atomic(
        archive / "consolidation_record.json", {"delivered_from": "merged"},
    )
    validity.write_json_atomic(
        archive / "validity_delivered.json",
        validity.direct_record(
            identity=identity,
            analyzed_source=source,
            stage=f"test.{phase}.delivered",
        ),
    )


@pytest.mark.parametrize("outcome, duration", [("ran", 20.0), ("crashed", None)])
@pytest.mark.parametrize("unmeasured", [None, (2, 1)])
def test_restore_starter_baseline_from_snapshot_and_marker(tmp_path: Path, unmeasured, outcome,
                                                          duration) -> None:
    """Restore the starter suite and measurements from its durable snapshot and marker.
    The suites that left without complete numbers come from the generation
    manifest. One written before suites could leave leaves them unknown.
    The phase's time is its ran segments', none without one."""
    ctx = _make_ctx(tmp_path)
    target_dir = ctx.results_dir / ctx.workspace
    arch = target_dir / "r0" / "archive" / "starter"
    arch.mkdir(parents=True)
    snap = arch / "result.py"
    snap.write_text("def test_a():\n    assert True\n", encoding="utf-8")
    _persist_restored_validity(ctx, "starter", snap)
    (arch / "consolidation_record.json").write_text(json.dumps({
        "delivered_from": "merged",
        "merged_tests": 9,
        "delivered_tests": 6,
    }), encoding="utf-8")
    starter_dir = arch / "suites"
    starter_dir.mkdir()
    (starter_dir / "_generation.json").write_text(json.dumps({
        "requests_used": 25,
        "input_tokens": 1000,
        "cache_hit_tokens": 500,
        "output_tokens": 200,
        "generation_seconds": 12.5,
        "n_generated": 25,
        "generation_attempts_per_suite": {"1": 1},
        **({} if unmeasured is None else {
            "n_unmeasured_coverage": unmeasured[0], "n_unmeasured_mutation": unmeasured[1]}),
    }), encoding="utf-8")
    target_dir.joinpath("phase_state.json").write_text(json.dumps({
        "starter": {"0": {"segments": [{
            "seconds": 20.0, "outcome": outcome,
        }], "metrics": {
            "baseline_line": 75.0, "baseline_branch": 60.0,
            "suites_passing": 20, "baseline_suite_seconds": 1.5,
            "selected_tests": 6,
            "suite_line_stats": {
                "mean": 71.0, "median": 72.0, "std": 3.0,
                "min": 60.0, "max": 80.0,
            },
            "suite_branch_stats": {
                "mean": 61.0, "median": 62.0, "std": 4.0,
                "min": 50.0, "max": 70.0,
            },
            "suite_mutation_stats": {
                "mean": 51.0, "median": 52.0, "std": 5.0,
                "min": 40.0, "max": 60.0,
            },
            "baseline_missing_lines": [3, 4],
            "baseline_missing_branches": ["2->4"],
        }}},
    }), encoding="utf-8")

    ir = orchestrator._restore_starter_baseline(ctx)
    assert ir is not None
    assert ir.baseline_file == str(snap)
    assert ir.baseline_line_coverage == 75.0
    assert ir.baseline_branch_coverage == 60.0
    assert ir.baseline_suite_seconds == 1.5
    assert ir.selected_tests == 6
    assert ir.pool_tests == 9
    assert ir.n_green == 20
    assert ir.requests_used == 25
    assert ir.input_tokens == 1000
    assert ir.duration_s == duration
    assert ir.suite_line_stats["mean"] == 71.0
    assert ir.suite_branch_stats["median"] == 62.0
    assert ir.suite_mutation_stats["max"] == 60.0
    expected = unmeasured or (None, None)
    assert (ir.n_unmeasured_coverage, ir.n_unmeasured_mutation) == expected

    result = orchestrator.TestPipelineResult()
    result.starter_result = ir
    handoff = orchestrator._baseline_handoff(result)
    assert handoff is not None
    assert handoff["content"].startswith("def test_a")
    assert handoff["line_coverage"] == 75.0
    assert handoff["test_count"] == 6
    assert handoff["missing_lines"] == (3, 4)
    assert handoff["missing_branches"] == ("2->4",)

    orchestrator._restore_consolidation_stats(ctx, result)
    csv_dir = tmp_path / "fresh_csv"
    csv_dir.mkdir()
    csv_writer.write_tests_row(
        csv_dir, workspace="rank1_csv",
        target_number=1,
        file_path="pkg/demo.py",
        starter_result=ir,
        consolidation_stats=result.consolidation_stats,
    )
    with (csv_dir / "tests.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        row = next(csv.DictReader(handle))
    assert row["starter_requests"] == "25"
    assert row["starter_merged_tests"] == "9"
    assert row["starter_delivered_tests"] == "6"
    for metric in ("line", "branch", "mutation"):
        for statistic in ("mean", "median", "std", "min", "max"):
            assert row[f"starter_suite_{metric}_{statistic}"] != ""
    assert (row["starter_suites_unmeasured_coverage"], row["starter_suites_unmeasured_mutation"]) == tuple(
        "" if count is None else str(count) for count in expected)


def test_restore_starter_baseline_without_snapshot_fails(tmp_path: Path) -> None:
    captured: list = []
    ctx = _make_ctx(tmp_path, log_print=lambda m, level=0: captured.append(m))
    with pytest.raises(RuntimeError, match="no starter snapshot"):
        orchestrator._restore_starter_baseline(ctx)


def test_the_steps_between_two_phases_are_timed_in_the_log(tmp_path: Path, monkeypatch) -> None:
    """The checkpoint writes and the display after a phase's END marker, and
    the origin, checkpoint and display around the next START marker, each log
    their time, so minutes between two phases never go unattributed. A
    checkpoint that takes 300 s reads so."""
    clock = [0.0]
    monkeypatch.setattr(orchestrator.time, "perf_counter", lambda: clock[0])
    captured: list = []

    def slow_checkpoint(*_args):
        clock[0] += 300.0

    monkeypatch.setattr(orchestrator, "_record_start", slow_checkpoint)
    monkeypatch.setattr(orchestrator, "_record_done", slow_checkpoint)
    ctx = _make_ctx(tmp_path, log_print=lambda m, level=0: captured.append(m))
    result = orchestrator.TestPipelineResult()
    orchestrator._record_outcome(result, "coverage", "ok", None)
    orchestrator._checkpoint_phase(ctx, result, "coverage")
    assert captured[-1] == "[pipeline] coverage recorded: checkpoint 300.0s, display 0.0s"
    orchestrator._start_phase(ctx, "coverage")
    assert captured[-1] == "[pipeline] coverage started: origin 0.0s, checkpoint 300.0s, display 0.0s"


# _has_usable_test_file

def test_has_usable_test_file_false_when_test_failed_marker(tmp_path: Path) -> None:
    """The synthesized ``test_failed.py`` records the failure and contains
    no passing tests."""
    ctx = _make_ctx(tmp_path)
    (ctx.work_tests / "test_failed.py").write_text("# fail", encoding="utf-8")
    r = orchestrator.TestPipelineResult(test_file_name="test_failed.py")
    assert orchestrator._has_usable_test_file(ctx, r) is False


def test_has_usable_test_file_false_when_missing_on_disk(tmp_path: Path) -> None:
    """A name without a file on disk, typically after an incomplete write,
    keeps later phases from using a nonexistent suite."""
    ctx = _make_ctx(tmp_path)
    r = orchestrator.TestPipelineResult(test_file_name="test_foo.py")
    assert orchestrator._has_usable_test_file(ctx, r) is False


def test_has_usable_test_file_false_when_no_name(tmp_path: Path) -> None:
    """No name at all, as when the agent crashed before writing its first
    file."""
    ctx = _make_ctx(tmp_path)
    r = orchestrator.TestPipelineResult()
    assert orchestrator._has_usable_test_file(ctx, r) is False


# Coverage restore: CoverageTestResult from the metrics the per-run
# phase_state marker holds under its phase and run number.

def test_consolidated_resume_uses_mutation_validity_for_delivered_suite(
    tmp_path: Path, monkeypatch,
) -> None:
    """A completed mutation phase replaces the coverage-named canonical file.

    A resume of every phase restores that final file, so its bytes are
    bound by the mutation phase's delivered validity record. The coverage phase's
    record describes the unchanged pre-mutation source and does not reject
    the delivered suite.
    """
    ctx = _make_ctx(
        tmp_path,
        reuse=orchestrator.ReuseFlags(starter=True, coverage=True, mutation=True),
    )
    delivered_suite = ctx.work_tests / "test_foo.py"
    delivered_suite.write_text(
        "def test_coverage():\n    assert True\n\n"
        "def test_mutation():\n    assert True\n",
        encoding="utf-8",
    )
    coverage_source = tmp_path / "coverage_source.py"
    coverage_source.write_text(
        "def test_coverage():\n    assert True\n",
        encoding="utf-8",
    )
    _persist_restored_validity(ctx, "coverage", coverage_source)
    _persist_restored_validity(ctx, "mutation", delivered_suite)
    monkeypatch.setattr(
        orchestrator, "_restored_test_file_collects",
        lambda _ctx, _name: (True, ""),
    )

    result = orchestrator.TestPipelineResult()
    restored = orchestrator._restore_coverage_test_file_from_disk(ctx, result)

    assert restored == "test_foo.py"
    assert result.phase_outcomes["coverage"] == "skipped_reused"


def test_the_last_measurement_names_the_delivered_source_whatever_its_line_ends(tmp_path):
    """The tests directory's matrices come from the last phase whose
    measurement names the delivered source. The measurement hashes the
    source text, and the file on disk may carry the platform's line ends
    (CRLF on Windows). A measurement of another source gives none."""
    delivered = tmp_path / "test_foo.py"
    source = "def test_a():\n    assert True\n"
    delivered.write_text(source, encoding="utf-8", newline="\r\n")
    measured = {"phase": "coverage", "source_sha256": source_sha256(source),
                "execution_name": delivered.name,
                "values": {"line_coverage": 92.5, "branch_coverage": 80.0,
                           "mutation_score": 70.0, "mutation_measurement_state": "complete"}}
    result = orchestrator.TestPipelineResult(test_file_name=delivered.name)
    result.phase_measurements.update(
        starter={**measured, "phase": "starter", "values": {"line_coverage": 50.0}},
        coverage=measured)
    assert orchestrator._last_measurement(result, delivered) is measured
    delivered.write_text("def test_b():\n    assert True\n", encoding="utf-8")
    assert orchestrator._last_measurement(result, delivered) is None


# _dump_resolved_preset: the run's record of the settings it ran under

def test_dump_resolved_preset_never_raises_when_results_dir_unwritable(
    tmp_path: Path, monkeypatch,
) -> None:
    """A dump write failure is logged and swallowed: the dump is a record, not
    a gate on the run."""
    from testuary import config as config_module

    monkeypatch.setattr(
        config_module, "resolved_test_preset",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    logs: list[str] = []
    ctx = _make_ctx(tmp_path, log_print=lambda *a, **k: logs.append(a[0] if a else ""))
    orchestrator._dump_resolved_preset(ctx)  # must not raise
    assert any("dump skipped" in m for m in logs)
    assert any("RuntimeError: boom" in m for m in logs)


def test_restore_agent_usage_noop_without_data(tmp_path) -> None:
    """Without checkpoint tokens nothing is set, not zeros."""
    obj = SimpleNamespace(
        input_tokens=None, output_tokens=None, agent_iterations=None)
    orchestrator._restore_agent_usage(obj, {})
    assert obj.input_tokens is None
    assert obj.output_tokens is None
    assert obj.agent_iterations is None



def test_restore_agent_usage_leaves_request_accounting_unset_without_it(
    tmp_path,
) -> None:
    """A checkpoint without request counts: the counts stay unset, not
    zero."""
    obj = SimpleNamespace(
        input_tokens=None, output_tokens=None, agent_iterations=None,
        cache_hit_tokens=None, model_requests=None, logical_requests=None,
        unknown_usage_requests=None)
    orchestrator._restore_agent_usage(
        obj, {"input_tokens": 100, "output_tokens": 50})
    assert obj.input_tokens == 100
    assert obj.model_requests is None
    assert obj.logical_requests is None
    assert obj.unknown_usage_requests is None
