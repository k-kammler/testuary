"""The mutation phase after the coverage phase is reused or resumed, in the
directory of an earlier run whose mutation phase delivered a suite.

A reuse or a resume keeps the earlier run's archive, its mutation phase's
record and delivered matrix included. When this run's mutation phase ends
before its phase end, the suite this run delivers is the restored coverage
suite, and the tests directory holds the matrices of the restored coverage
phase's measurement of it.
The earlier mutation phase's record and matrix describe another suite and
stand for no part of this run. With ``--reuse mutation`` the earlier
mutation phase's suite is the delivered one, and each restored phase without
a measurement record takes its measurement from its phase end's records."""
from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from testuary import languages, measurement, model_requests, orchestrator, phase_state
from testuary import target_phases as phases
from testuary.__main__ import _build_parser, _check_run_options
from testuary.agent import mutation_agent
from testuary.generation_evidence import source_sha256

# The code under test reads the run's settings: each test runs in one.
pytestmark = pytest.mark.usefixtures("default_run")

TARGET = "def sign(n):\n    return 1 if n > 0 else -1\n"
#: The starter phase's delivered suite.
STARTER_SUITE = (
    "from calc import sign\n\n\n"
    "def test_sign():\n"
    "    assert sign(3)\n"
)
#: The coverage phase's delivered suite, which this run restores.
COVERAGE_SUITE = (
    "from calc import sign\n\n\n"
    "def test_positive():\n"
    "    assert sign(3) == 1\n"
)
#: The suite the earlier run's mutation phase delivered.
EARLIER_MUTATION_SUITE = (
    "from calc import sign\n\n\n"
    "def test_positive():\n"
    "    assert sign(3) == 1\n\n\n"
    "def test_negative():\n"
    "    assert sign(-3) == -1\n"
)
#: The starter phase end's matrix of the suite it delivered: no mutant killed.
STARTER_MUTANTS = [{"id": "m1", "status": "survived"}, {"id": "m2", "status": "survived"}]
#: The earlier mutation phase's matrix of its own suite: every mutant killed.
EARLIER_MUTANTS = [{"id": "m1", "status": "killed"}, {"id": "m2", "status": "killed"}]
#: The coverage phase end's matrix of the suite it delivered.
MEASURED_MUTANTS = [{"id": "m1", "status": "killed"}, {"id": "m2", "status": "survived"}]


def _write_json(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(data).encode("utf-8"))


def _reuse(phase: str) -> "phases.ReuseFlags":
    """The reuse flags of ``--reuse <phase>`` on the command line, made as
    the pipeline makes them for a target."""
    args = _build_parser().parse_args(["--source-files", "calc.py", "--reuse", phase])
    _check_run_options(args)
    reused = orchestrator._reused_phases(args)
    return phases.ReuseFlags(**{name: name in reused for name in orchestrator.PHASES})


#: How each kind of run enters the target's phases: its reuse flags and the
#: phases its resume found complete. A resume whose starter and coverage
#: phases completed skips them, as the pipeline builds its flags from them.
RUN_KINDS = {
    "reuse": lambda: (_reuse("coverage"), frozenset()),
    "resume": lambda: (phases.ReuseFlags(starter=True, coverage=True),
                       frozenset({"starter", "coverage"})),
}


class _Session:
    def close(self) -> None:
        pass


class _Runner:
    """A mutation engine whose session would measure MEASURED_MUTANTS."""

    attribution = "all"

    def full_operators(self):
        return []

    def configured_operators(self):
        return []

    def open(self, workers, suite_dirs=()):
        return _Session()


def _prepare(tmp_path, monkeypatch, reuse, resumed, delivered):
    """The target's context in the directory of an earlier run whose
    coverage phase this run restores and whose mutation phase delivered
    EARLIER_MUTATION_SUITE, with ``delivered`` in the tests directory and no
    measurement record in the archive."""
    target = tmp_path / "calc.py"
    target.write_bytes(TARGET.encode("utf-8"))
    (tmp_path / "pyproject.toml").write_bytes(b"")
    work_tests = tmp_path / "work" / "tests"
    work_tests.mkdir(parents=True)
    suite = work_tests / "test_calc.py"
    suite.write_bytes(delivered.encode("utf-8"))
    ctx = phases.TargetPhasesContext(
        log_print=lambda *a, **k: None, project_name="p", workspace="rank1_calc",
        top_file={"target_number": 1, "file_path": str(target), "key_functions": []},
        canonical_path=target, work_tests=work_tests, results_dir=tmp_path / "results",
        target_logs_dir=tmp_path / "logs", reuse=reuse, resumed=resumed,
    )
    target_dir = ctx.results_dir / ctx.workspace
    archive = target_dir / "r0" / "archive"
    # The coverage phase this run restores: its suite, its record and the
    # coverage and kill matrix its phase end measured.
    coverage_sha = source_sha256(COVERAGE_SUITE)
    (archive / "coverage").mkdir(parents=True)
    (archive / "coverage" / "result.py").write_bytes(COVERAGE_SUITE.encode("utf-8"))
    _write_json(archive / "coverage" / "consolidation_record.json",
                {"selected_source_sha256": coverage_sha, "execution_name": "test_calc.py"})
    _write_json(archive / "coverage" / "selected_coverage_matrix.json",
                {"source_sha256": coverage_sha, "line": 100.0, "branch": 100.0})
    _write_json(archive / "coverage" / "selected_kill_matrix.json",
                {"schema_version": 3, "mutants": MEASURED_MUTANTS,
                 "source_sha256": coverage_sha})
    phase_state.save(target_dir, {
        "coverage": {"0": {"metrics": {"coverage": 100.0, "branch_coverage": 100.0}}}})
    # The earlier run's mutation phase delivered another suite, with its
    # record, its counts and its matrices.
    earlier_sha = source_sha256(EARLIER_MUTATION_SUITE)
    _write_json(archive / "mutation" / "consolidation_record.json",
                {"selected_source_sha256": earlier_sha, "execution_name": "test_calc.py",
                 "merged_tests": 4, "delivered_tests": 2, "delivered_from": "agent"})
    _write_json(archive / "mutation" / "selected_coverage_matrix.json",
                {"source_sha256": earlier_sha, "line": 100.0, "branch": 100.0})
    _write_json(archive / "mutation" / "selected_kill_matrix.json",
                {"schema_version": 3, "mutants": EARLIER_MUTANTS, "source_sha256": earlier_sha})

    # The restored phases are restored as a reuse or a resume restores them.
    # Their own checks and the generation records are not under test here.
    monkeypatch.setattr(phases, "_dump_resolved_preset", lambda ctx: None)
    monkeypatch.setattr(phases, "_guard_generation_reuse", lambda ctx: None)
    monkeypatch.setattr(phases, "_restore_starter_baseline", lambda ctx: SimpleNamespace(
        baseline_file=str(suite), baseline_line_coverage=100.0,
        baseline_branch_coverage=100.0, baseline_suite_seconds=0.1,
        selected_tests=1, status="ok"))
    monkeypatch.setattr(phases, "_verify_restored_phase_validity", lambda *a: (True, ""))
    monkeypatch.setattr(phases, "_restored_test_file_collects", lambda *a: (True, ""))
    monkeypatch.setattr(phases, "_check_restored_delivered_suite", lambda *a: (True, ""))

    # A mutation phase this run starts opens no engine session.
    @contextmanager
    def no_session(ctx):
        yield None

    monkeypatch.setattr(phases, "_open_mutation_session", no_session)
    monkeypatch.setattr(type(languages.get_backend("python")), "mutation_runner",
                        lambda backend, cfg, **kwargs: _Runner())
    return ctx


@pytest.fixture(params=sorted(RUN_KINDS))
def failed_mutation_run(request, tmp_path, monkeypatch):
    """A run of the target whose coverage phase is reused or resumed and
    whose mutation phase then ends before its phase end, in the directory
    of an earlier run whose mutation phase delivered another suite."""
    return _failed_mutation_run(request.param, tmp_path, monkeypatch)


def _failed_mutation_run(kind, tmp_path, monkeypatch):
    """``failed_mutation_run`` of the run kind ``kind``."""
    ctx = _prepare(tmp_path, monkeypatch, *RUN_KINDS[kind](), COVERAGE_SUITE)
    assert (ctx.reuse.starter, ctx.reuse.coverage, ctx.reuse.mutation) == (True, True, False)

    # This run's mutation phase ends before its phase end: the model's
    # service does not answer.
    def unanswered(**kwargs):
        raise model_requests.TransportExhausted("the model's service did not answer", None)

    monkeypatch.setattr(mutation_agent, "generate_mutation_tests", unanswered)
    measured = []

    def measure(directory):
        measured.append(directory)
        return {"schema_version": 3, "mutants": MEASURED_MUTANTS}

    monkeypatch.setattr(measurement, "_session_mutation_fn", lambda *a, **k: measure)

    result = phases.run_target_phases(ctx)

    assert result.mutation_result is None
    assert result.mutation_merge_result is None
    # The failed phase hands on the suite it received, as text with the
    # platform's line ends.
    assert (ctx.work_tests / "test_calc.py").read_text(encoding="utf-8") == COVERAGE_SUITE
    return SimpleNamespace(result=result, measured=measured, work_tests=ctx.work_tests)


def test_the_tests_directory_keeps_the_restored_suite_s_matrices(failed_mutation_run):
    """A mutation phase without a measurement of its own leaves the tests
    directory with the last measurement of the suite it holds, the restored
    coverage phase's, which no engine measures again."""
    run = failed_mutation_run
    assert run.measured == [], "an engine measured the restored suite again"
    assert set(run.result.phase_measurements) == {"coverage"}
    written = json.loads((run.work_tests / "kill_matrix.json").read_bytes())
    assert written["mutants"] == MEASURED_MUTANTS


def test_the_mutation_phase_publishes_the_matrices_before_its_checkpoint(tmp_path, monkeypatch):
    """The mutation phase itself publishes the matrices again, so they are in
    place when its checkpoint is written."""
    seen = {}
    checkpoint = phases._checkpoint_phase

    def observed(ctx, result, phase):
        seen[phase] = (ctx.work_tests / "kill_matrix.json").is_file()
        return checkpoint(ctx, result, phase)

    monkeypatch.setattr(phases, "_checkpoint_phase", observed)
    _failed_mutation_run("reuse", tmp_path, monkeypatch)
    assert seen["mutation"] is True


def test_the_earlier_mutation_record_gives_no_counts(failed_mutation_run):
    stats = failed_mutation_run.result.consolidation_stats
    assert "mutation" not in stats, f"the earlier mutation phase's counts: {stats.get('mutation')}"


def test_a_crash_after_an_edit_leaves_no_matrix_beside_the_changed_suite(tmp_path, monkeypatch):
    """The coverage phase's restore publishes its matrices in the tests
    directory. A mutation phase that changes the suite and then crashes
    leaves neither of them beside the changed suite."""
    ctx = _prepare(tmp_path, monkeypatch, _reuse("coverage"), frozenset(), COVERAGE_SUITE)
    suite = ctx.work_tests / "test_calc.py"

    def crash(**kwargs):
        suite.write_bytes(EARLIER_MUTATION_SUITE.encode("utf-8"))
        error = RuntimeError("mutation session cleanup failed")
        error.mutation_cleanup_handle = object()
        raise error

    monkeypatch.setattr(mutation_agent, "generate_mutation_tests", crash)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        phases.run_target_phases(ctx)
    assert suite.read_text(encoding="utf-8") == EARLIER_MUTATION_SUITE
    assert not (ctx.work_tests / "kill_matrix.json").exists()
    assert not (ctx.work_tests / measurement._COVERAGE_MATRIX_FILE).exists()


def test_restored_phases_without_measurement_records_keep_their_phase_ends_numbers(
        tmp_path, monkeypatch):
    """``--reuse mutation`` in a run directory without measurement records,
    whose tests directory holds the mutation phase's suite. The starter and
    coverage phases take their measurements from their phase end's records,
    so their columns are their phase ends' numbers, and the run's result is
    the mutation phase's measurement of the delivered suite."""
    reuse = _reuse("mutation")
    assert (reuse.starter, reuse.coverage, reuse.mutation) == (True, True, True)
    ctx = _prepare(tmp_path, monkeypatch, reuse, frozenset(), EARLIER_MUTATION_SUITE)
    starter_sha = source_sha256(STARTER_SUITE)
    archive = ctx.results_dir / ctx.workspace / "r0" / "archive" / "starter"
    _write_json(archive / "consolidation_record.json",
                {"selected_source_sha256": starter_sha, "execution_name": "test_calc.py"})
    _write_json(archive / "selected_coverage_matrix.json",
                {"source_sha256": starter_sha, "line": 50.0, "branch": 40.0})
    _write_json(archive / "selected_kill_matrix.json",
                {"schema_version": 3, "mutants": STARTER_MUTANTS, "source_sha256": starter_sha})
    monkeypatch.setattr(measurement, "_capture_coverage_matrix", lambda *a, **kw: None)

    result = phases.run_target_phases(ctx)

    last = measurement.measurement_of_last_phase(result.phase_measurements,
                                                 result.measurement_failures)
    assert (last["phase"], last["source_sha256"]) == (
        "mutation", source_sha256(EARLIER_MUTATION_SUITE))
    columns = {phase: (own[f"{phase}_original_line"], own[f"{phase}_original_mutation_full"])
               for phase in ("starter", "coverage", "mutation")
               for own in [measurement.phase_columns(phase, result.phase_measurements[phase])]}
    assert columns == {"starter": (50.0, 0.0), "coverage": (100.0, 50.0),
                       "mutation": (100.0, 100.0)}
    for phase in ("starter", "coverage"):
        assert result.phase_measurements[phase]["source_sha256"] == source_sha256(
            STARTER_SUITE if phase == "starter" else COVERAGE_SUITE)
