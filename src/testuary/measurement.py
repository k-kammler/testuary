"""Each phase's measurement of the suite it delivered, and the mutation
phase end's merge and selection of its suites.

``measure_delivered_suite`` takes a phase end's coverage and kill matrix of
the delivered bytes and adds the descriptive numbers, the coverage-matrix
capture, with ``measure_lint`` the lint findings, and the suite timing when
``[timing] measure`` times the phase. The engine session helpers serve the
phase ends' union and per-suite measurements. Nothing here makes a model
request."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Any, Dict, List, Tuple, TYPE_CHECKING
from langadapter.mutation import (
    DETECTED_STATUSES, KILLED_STATUS, NON_VIABLE_STATUS, UNTESTED_MUTANTS_IN_CATALOGUE,
    UNTESTED_STATUS, VERDICTS)
from langadapter.outcomes import Outcome
from langadapter.sources import SourceObservation, SourceStatus, TestMetrics
from testuary import languages, normal_run, project
import math
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from testuary import config as config_module
from testuary.languages import mutation
from testuary.agent._helpers import MAIN_LOG
from testuary.generation_evidence import source_sha256
if TYPE_CHECKING:
    from testuary.consolidation import ReductionSettings


def observe_file(
    path, *, backend=None, read_text: Optional[Callable[[str], str]] = None,
) -> SourceObservation[TestMetrics]:
    """The source observation of a host file, or of a target read via ``read_text``."""
    if path is None:
        return SourceObservation(
            SourceStatus.INFRASTRUCTURE_FAILURE, reason="no delivered source file",
        )
    try:
        text = (read_text(str(path)) if read_text is not None
                else Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as exc:
        return SourceObservation(
            SourceStatus.INFRASTRUCTURE_FAILURE,
            reason=f"source could not be read: {type(exc).__name__}: {exc}",
        )
    if backend is None:
        backend = languages.get_backend(languages.detect_language(str(path)))
    if backend is None:
        return SourceObservation(
            SourceStatus.UNSUPPORTED, reason="no language adapter for source",
        )
    try:
        return backend.test_metrics_observation(text)
    except NotImplementedError:
        return SourceObservation(
            SourceStatus.UNSUPPORTED, reason="backend does not provide source metrics",
        )


def record(observation: SourceObservation[TestMetrics]) -> dict:
    """The record to persist: status, reason, parser and counts. A measured
    zero stays distinct from an absent count (None)."""
    value = observation.value
    return {
        "status": observation.status.value,
        "reason": observation.reason,
        "parser": observation.parser,
        **{name: getattr(value, name) if value is not None else None
           for name in ("code_lines", "tests", "assertions", "fixtures",
                        "parametrized_cases")},
    }


def floor_pct(value: Optional[float], decimals: int = 1) -> Optional[float]:
    """``value`` truncated toward zero to ``decimals`` places, for the
    coverage and mutation percentages the phase agents give the model, the
    display shows and the minimum messages name: rounding shows 89.55 as
    89.6, read as 90% and the goal met, and the model stops short."""
    if value is None:
        return None
    factor = 10 ** decimals
    return math.floor(value * factor) / factor


def compute_file_complexity_stats(
    file_path,
) -> "tuple[Optional[int], Optional[int]]":
    """``(sum, max)`` of the McCabe complexity over every function lizard finds
    in the file (language from the file extension). ``(None, None)`` is not
    measured (the file missing, unreadable or unparseable, or lizard not
    importable), an empty CSV cell. ``(0, 0)`` is a file without functions, a
    real zero."""
    try:
        import lizard
    except ImportError:
        return None, None
    p = Path(file_path)
    if not p.exists() or not p.is_file():
        return None, None
    try:
        info = lizard.analyze_file(str(p))
    except Exception:
        return None, None
    ccs = [f.cyclomatic_complexity for f in info.function_list]
    if not ccs:
        return 0, 0
    return sum(ccs), max(ccs)


def compute_file_complexity(file_path) -> Optional[int]:
    """The sum of per-function McCabe complexity, or None when not measured."""
    total, _ = compute_file_complexity_stats(file_path)
    return total


def level_tolerant_log(fn):
    """``fn`` adapted to the mutation session's ``log(msg, level=...)`` calls:
    a callable without a ``level`` keyword or ``**kwargs`` (such as the
    one-argument lambdas callers pass) is wrapped to drop the level, any
    other is returned unchanged."""
    if fn is None:
        return None
    import inspect
    try:
        params = inspect.signature(fn).parameters
        if "level" in params or any(
            p.kind == p.VAR_KEYWORD for p in params.values()
        ):
            return fn
    except (TypeError, ValueError):
        return fn
    return lambda msg, level=1: fn(msg)


# The [main] section, whose measure_lint switches the lint count.
_MAIN_CONFIG = config_module.PhaseConfiguration("main", raw=True)
_TIMING_CONFIG = config_module.PhaseConfiguration("timing", raw=True)


def _bool_flag(config, key: str) -> bool:
    """Whether the switch ``key`` of ``config`` is on."""
    return str(config[key]).lower() in ("true", "1", "yes")

# The phases whose output suite has columns in tests.csv: "starter" (the
# merged starter suites), "coverage" and "mutation" (the merged suite).
_PHASE_ORIGINAL_PHASES = ("starter", "coverage", "mutation")

#: Attempts, with backoff, of the final un-mutated green check. "No tests
#: collected" (pytest rc 5) or a runner usage error (rc 4) from a suite that
#: holds tests is a transient seen only after a phase's cosmic-ray runs in the
#: full-pipeline container. It clears within tens of seconds, which the backoff
#: spans so the mutation score is not lost.
_GREEN_CHECK_ATTEMPTS = 5
_GREEN_CHECK_BACKOFF_S = (5, 10, 15, 20)


def phase_original_path(originals_dir: Path, base_stem: str,
                        suffix: str, phase: str) -> Path:
    """The immutable snapshot path of one phase's output suite under
    ``originals_dir``, named from the suite's stem (``test_groupby_coverage.py``).
    The phase joins with ``_``: a dotted stem makes pytest import
    ``test_groupby.coverage`` as a package, so the snapshot never collects. A
    class language must keep its public class name matching this file name."""
    return Path(originals_dir) / f"{base_stem}_{phase}{suffix}"


# Logging

# Each phase end's measurement lines join the run's main log, beside its
# consolidation lines, and name the phase.
_log = MAIN_LOG

log_print = _log.log


# Result records

@dataclass
class TestFileMetrics:
    """One test file's metrics: the backend's counts and lizard's complexity."""
    name: str
    loc: Optional[int] = None
    test_count: Optional[int] = None
    assertion_count: Optional[int] = None
    parametrize_case_count: Optional[int] = None
    fixture_count: Optional[int] = None
    cyclomatic_complexity_sum: Optional[int] = None
    cyclomatic_complexity_max: Optional[int] = None
    source_observation: Dict[str, Any] = field(default_factory=dict)


# Test file analysis

def _analyze_test_file(path: Path) -> TestFileMetrics:
    """One test file's structural counts and the backend's observation record."""
    metrics = TestFileMetrics(name=path.name)
    observed = record(observe_file(path))
    metrics.source_observation = observed
    metrics.loc = observed["code_lines"]
    metrics.test_count = observed["tests"]
    metrics.assertion_count = observed["assertions"]
    metrics.fixture_count = observed["fixtures"]
    metrics.parametrize_case_count = observed["parametrized_cases"]
    return metrics


# Suite timing

def _timed(phase: str) -> bool:
    """Whether ``[timing] measure`` times ``phase``'s delivered suite: off
    times none, all every phase, last the mutation phase, the last of the
    run's phases, and a list the phases it names."""
    from testuary.settings import RUN_PHASES

    value = str(_TIMING_CONFIG["measure"]).strip().lower()
    if value in ("off", "all"):
        return value == "all"
    if value == "last":
        return phase == RUN_PHASES[-1]
    return phase in [name.strip() for name in value.split(",")]


def _suite_run_timeout(phase: str) -> int:
    """``phase``'s ``suite_run_timeout_seconds``, the limit of each of its test
    runs."""
    from testuary.settings import AGENT_NAMES

    return int(config_module.get_agent_config(
        AGENT_NAMES[phase], parent="test_coverage" if phase == "mutation" else None,
    )["suite_run_timeout_seconds"])


def _suite_timing(phase: str, target_file_path: str, suite_path: Path,
                  timeout: int) -> Dict[str, Any]:
    """The timing values of ``phase``'s delivered suite ``suite_path``, timed without
    coverage through ``backend.benchmark_tests`` (warmup and every configured
    timed run, under the process-wide benchmark lock), each run limited to
    ``timeout``. A backend without it, a red suite, a timeout or an error
    leaves every value None."""
    values: Dict[str, Any] = dict.fromkeys(_TIMING_VALUES)
    backend = languages.get_backend(languages.detect_language(target_file_path))
    benchmark = getattr(backend, "benchmark_tests", None)
    if benchmark is None:
        return values
    try:
        stats = benchmark(
            source_dir=project.resolve_source_dir(target_file_path),
            test_file_paths=[str(suite_path)],
            warmup_runs=int(_TIMING_CONFIG["warmup_count"]),
            benchmark_runs=int(_TIMING_CONFIG["run_count"]),
            timeout=timeout,
            suite_label="delivered",
            progress_fn=lambda msg: log_print(f"[measurement] {phase}: {msg}", level=1),
            instrument_target=target_file_path,
        )
    except Exception as exc:
        log_print(f"[measurement] {phase}: suite runtime measurement failed: {exc}", level=1)
        return values
    if not stats.get("ok"):
        log_print(f"[measurement] {phase}: suite runtime unmeasurable "
                  f"({stats.get('error', 'suite did not run green')})", level=1)
        return values
    allowed = stats.get("allowed_cpus")
    values.update(
        suite_timing_median_ms=stats.get("median_ms"),
        suite_timing_samples_ms=";".join(f"{v:.4f}" for v in stats.get("times_ms") or []),
        suite_timing_run_count=stats.get("timing_run_count"),
        suite_timing_warmup_count=stats.get("warmup_runs"),
        suite_timing_requested_cpus=stats.get("requested_cpus"),
        suite_timing_allowed_cpus=",".join(str(cpu) for cpu in allowed) if allowed else None)
    if values["suite_timing_median_ms"] is not None:
        log_print(f"[measurement] {phase}: suite runtime: "
                  f"median={values['suite_timing_median_ms']:.0f}ms "
                  f"over {values['suite_timing_run_count']} reps "
                  f"(warmup {values['suite_timing_warmup_count']})", level=1)
    return values


# The measurement of a phase's delivered suite

#: A phase's record of the measurement of the suite it delivered, and the
#: per-line coverage matrix that measurement captures, in the phase's archive.
_MEASUREMENT_FILE = "measurement.json"
_COVERAGE_MATRIX_FILE = "coverage_matrix.json"
#: The delivered suite's kill matrix in the tests directory.
_KILL_MATRIX_FILE = "kill_matrix.json"
#: The schema of measurement.json.
_MEASUREMENT_SCHEMA = "testuary.phase_measurement/1"
#: The mutation values of a measurement, under the names of the run's cells.
_MUTATION_VALUES = (
    "mutation_score", "mutation_score_selective", "mutation_measurement_state",
    "mutants_killed", "mutants_survived", "mutants_total", "mutants_untested",
    "timeout_kills", "mutation_score_lower_bound")
#: A measurement's suite timing values, under the names of the run's cells,
#: which a timed phase's measurement holds.
_TIMING_VALUES = (
    "suite_timing_median_ms", "suite_timing_samples_ms", "suite_timing_run_count",
    "suite_timing_warmup_count", "suite_timing_requested_cpus", "suite_timing_allowed_cpus")
#: A measurement's values under the names of the run's result cells of
#: tests.csv, which the last phase measurement of a run writes.
RESULT_CELLS = (
    "line_coverage", "branch_coverage", *_MUTATION_VALUES,
    "test_count_delivered", "test_loc_delivered", "assertion_count_delivered",
    "parametrize_count_delivered", "fixture_count_delivered",
    "test_complexity_sum_delivered", "test_complexity_max_delivered",
    "target_loc", "target_complexity", "lint_smells_target", "lint_smells_tests",
    "source_observations", *_TIMING_VALUES)


def _mutation_values(kill_matrix: Optional[Dict[str, Any]],
                    selective: Optional[set] = None) -> Dict[str, Any]:
    """The mutation values of a full-catalogue kill matrix: its score, the
    selective score by the operators ``selective`` when the matrix carries
    operators, the counts of the mutants with a result, the timeout kills,
    and for a catalogue the engine left unresolved its lower bound and how
    many mutants it left untested. Without a matrix the state is ``failed``
    and every other value None."""
    values: Dict[str, Any] = dict.fromkeys(_MUTATION_VALUES)
    values["mutation_measurement_state"] = _mutation_measurement(kill_matrix)
    if not kill_matrix:
        return values
    full = mutation.matrix_counts(kill_matrix)
    values.update(
        mutation_score=full["mutation_score"], mutants_killed=full["killed"],
        mutants_survived=full["survived"], mutants_total=full["total"],
        timeout_kills=mutation.timeout_kill_count(kill_matrix))
    if values["mutation_measurement_state"] == "incomplete":
        values.update(mutation_score_lower_bound=full["mutation_score_lower_bound"],
                      mutants_untested=full["untested"])
    if selective and mutation.has_operators(kill_matrix):
        values["mutation_score_selective"] = mutation.matrix_counts(
            kill_matrix, operators=selective)["mutation_score"]
    return values


def _target_complexity(target_file_path: str, observation: SourceObservation) -> Optional[int]:
    """The target's cyclomatic complexity, None when its observation did not
    complete. In container mode the source lives in the container, so the
    complexity tool analyses a host temporary copy."""
    if not observation.completed:
        return None
    target_path = Path(target_file_path)
    if config_module.project_exec_mode() != "container":
        return compute_file_complexity_stats(target_path)[0]
    try:
        text = project.read_project_text(target_file_path)
    except OSError:
        return None
    with tempfile.TemporaryDirectory() as directory:
        copy = Path(directory) / f"target{target_path.suffix or '.txt'}"
        copy.write_text(text, encoding="utf-8")
        return compute_file_complexity_stats(copy)[0]


def _descriptive_values(target_file_path: str, suite_path: Path) -> Dict[str, Any]:
    """The target's lines, complexity and observation, and the delivered
    suite file's lines, tests, assertions, parametrized cases, fixtures and
    complexity, under the names of the run's cells."""
    backend = languages.get_backend(languages.detect_language(target_file_path))
    target = observe_file(Path(target_file_path), backend=backend,
                          read_text=project.read_project_text)
    suite = _analyze_test_file(Path(suite_path))
    if suite.source_observation["status"] == "completed":
        suite.cyclomatic_complexity_sum, suite.cyclomatic_complexity_max = (
            compute_file_complexity_stats(Path(suite_path)))
    observations = {"target": record(target), "delivered": suite.source_observation}
    return {
        "target_loc": observations["target"]["code_lines"],
        "target_complexity": _target_complexity(target_file_path, target),
        "test_count_delivered": suite.test_count,
        "test_loc_delivered": suite.loc,
        "assertion_count_delivered": suite.assertion_count,
        "parametrize_count_delivered": suite.parametrize_case_count,
        "fixture_count_delivered": suite.fixture_count,
        "test_complexity_sum_delivered": suite.cyclomatic_complexity_sum,
        "test_complexity_max_delivered": suite.cyclomatic_complexity_max,
        "source_observations": observations,
    }


def _lint_values(target_file_path: str, suite_path: Path) -> Dict[str, Any]:
    """The language linter's findings in the target and the delivered suite,
    None for a language without a linter."""
    backend = languages.get_backend(languages.detect_language(target_file_path))
    if backend is None:
        return {"lint_smells_target": None, "lint_smells_tests": None}
    return {"lint_smells_target": backend.code_smells([Path(target_file_path)]),
            "lint_smells_tests": backend.code_smells([Path(suite_path)])}


def _capture_coverage_matrix(phase: str, target_file_path: str, source_dir: str,
                             suite_path: Path, out_path: Path, timeout: int) -> None:
    """``phase``'s delivered suite's per-line coverage matrix at ``out_path``, the
    coverage counterpart of the kill matrix, captured with the suite staged
    alone under its delivered name and bound to its bytes. A backend without
    per-line detail writes none. A failure is logged and leaves no file."""
    from testuary.consolidation import _stage_in

    out_path.unlink(missing_ok=True)
    backend = languages.get_backend(languages.detect_language(target_file_path))
    if backend is None:
        return
    source = Path(suite_path).read_text(encoding="utf-8")
    try:
        with project.scratch_dir(prefix="testuary_measurement_") as directory:
            staged = _stage_in(backend, directory, source, target_file_path,
                               stage_as_delivered=True)
            backend.capture_coverage_matrix(
                target=Path(target_file_path), source_dir=Path(source_dir),
                test_paths=[str(staged)], out_path=out_path, timeout=timeout)
        if out_path.is_file():
            _atomic_write_text(out_path, json.dumps(_bound_to_delivered(
                json.loads(out_path.read_text(encoding="utf-8")), Path(suite_path)), indent=2))
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        log_print(f"[measurement] {phase}: the coverage-matrix capture failed: {exc}",
                  level=1)


def _read_record(path: Path) -> Optional[Dict[str, Any]]:
    """The JSON object at ``path``, None when it is absent or unreadable."""
    try:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def read_phase_measurement(archive_dir: Path) -> Optional[Dict[str, Any]]:
    """The measurement record in a phase's archive ``archive_dir``, None
    without one."""
    return _read_record(Path(archive_dir) / _MEASUREMENT_FILE)


def unpublish(tests_dir: Path) -> None:
    """Remove tests/kill_matrix.json and tests/coverage_matrix.json, so they
    describe no suite the tests directory does not hold."""
    for name in (_KILL_MATRIX_FILE, _COVERAGE_MATRIX_FILE):
        (Path(tests_dir) / name).unlink(missing_ok=True)


def publish(measured: Dict[str, Any], archive_dir: Path, tests_dir: Path,
            kill_matrix: Optional[Dict[str, Any]]) -> None:
    """tests/kill_matrix.json and tests/coverage_matrix.json from the
    measurement ``measured`` in ``archive_dir``, when the tests directory
    holds the suite it describes. A file the measurement has none of is
    removed, and both are removed when the suite there is another one, so
    they never describe another suite."""
    suite = Path(tests_dir) / str(measured.get("execution_name"))
    try:
        on_disk = source_sha256(suite.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        on_disk = None
    unpublish(tests_dir)
    if on_disk is None or on_disk != measured.get("source_sha256"):
        return
    if kill_matrix:
        _atomic_write_text(Path(tests_dir) / _KILL_MATRIX_FILE, json.dumps(kill_matrix, indent=2))
    matrix = Path(archive_dir) / _COVERAGE_MATRIX_FILE
    if matrix.is_file():
        shutil.copyfile(matrix, Path(tests_dir) / _COVERAGE_MATRIX_FILE)


def _log_measurement(phase: str, values: Dict[str, Any]) -> None:
    log_print(f"[measurement] {phase}: line={values.get('line_coverage')} "
              f"branch={values.get('branch_coverage')} "
              f"mutation={values.get('mutation_score')} "
              f"({values.get('mutation_measurement_state')})", level=1)


def selective_operators(language: str, config: Dict[str, Any]) -> Optional[List[str]]:
    """The engine's configured selective operators under ``config``, by which
    the selective score filters a full-catalogue kill matrix. None when the
    engine has no selective catalogue."""
    try:
        runner = languages.get_backend(language).mutation_runner(dict(config))
        return runner.configured_operators()
    except Exception:
        return None


def _phase_end_values(phase: str, target_file_path: str, kill_matrix: Optional[Dict[str, Any]],
                      coverage: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The line and branch coverage of a phase end's ``coverage`` and the
    mutation values of its ``kill_matrix``, with the selective score by the
    engine's configured operators. The kill matrix's alarms are logged."""
    selective = selective_operators(languages.detect_language(target_file_path),
                                    mutation_config())
    for alarm in (mutation.unattributed_kill_alarm(kill_matrix),
                  mutation.timeout_kill_alarm(kill_matrix),
                  mutation.unresolved_kill_alarm(kill_matrix)):
        if alarm:
            log_print(f"[measurement] {phase}: {alarm}", level=1)
    return {"line_coverage": (coverage or {}).get("line"),
            "branch_coverage": (coverage or {}).get("branch"),
            **_mutation_values(kill_matrix, set(selective) if selective else None)}


def measurement_from_phase_end_records(
    *,
    phase: str,
    record: Dict[str, Any],
    target_file_path: str,
    archive_dir: Path,
    kill_matrix: Optional[Dict[str, Any]],
    coverage: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """``phase``'s measurement from its phase end's records alone, for a
    restored phase whose delivered file is not on disk: the values of the
    phase end's ``coverage`` and ``kill_matrix``, bound to the bytes and the
    file name its ``record`` names, without the descriptive numbers, lint
    findings or a coverage-matrix capture. Writes measurement.json in
    ``archive_dir`` and returns the record."""
    values = _phase_end_values(phase, target_file_path, kill_matrix, coverage)
    measured = {"schema": _MEASUREMENT_SCHEMA, "phase": phase,
                "settings": {"measure_lint": False, "timing": False},
                "values": values,
                "source_sha256": record["selected_source_sha256"],
                "execution_name": record.get("execution_name")}
    _atomic_write_text(Path(archive_dir) / _MEASUREMENT_FILE, json.dumps(measured, indent=2))
    _log_measurement(phase, values)
    return measured


def measure_delivered_suite(
    *,
    phase: str,
    target_file_path: str,
    suite_path: Path,
    archive_dir: Path,
    tests_dir: Path,
    kill_matrix: Optional[Dict[str, Any]],
    coverage: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """``phase``'s measurement of its delivered suite ``suite_path``: the line
    and branch coverage of the phase end's ``coverage`` and the mutation
    values of its ``kill_matrix``, both of these bytes, with the selective
    score by the engine's configured operators, the descriptive numbers,
    the lint findings when ``measure_lint`` is on, the coverage-matrix
    capture and, when ``[timing] measure`` times the phase, the suite
    timing, whose runs take the phase's ``suite_run_timeout_seconds``.
    Writes measurement.json and the coverage matrix in ``archive_dir`` and
    their copies in ``tests_dir``, and returns the record. It removes no
    test."""
    suite_path = Path(suite_path)
    measure_lint = _bool_flag(_MAIN_CONFIG, "measure_lint")
    timeout = _suite_run_timeout(phase)
    values = {**_phase_end_values(phase, target_file_path, kill_matrix, coverage),
              **_descriptive_values(target_file_path, suite_path)}
    if measure_lint:
        values.update(_lint_values(target_file_path, suite_path))
    _capture_coverage_matrix(phase, target_file_path, project.resolve_source_dir(target_file_path),
                             suite_path, Path(archive_dir) / _COVERAGE_MATRIX_FILE, timeout)
    timed = _timed(phase)
    if timed:
        values.update(_suite_timing(phase, target_file_path, suite_path, timeout))
    measured = _bound_to_delivered(
        {"schema": _MEASUREMENT_SCHEMA, "phase": phase,
         "settings": {"measure_lint": measure_lint, "timing": timed}, "values": values},
        suite_path)
    _atomic_write_text(Path(archive_dir) / _MEASUREMENT_FILE, json.dumps(measured, indent=2))
    publish(measured, archive_dir, tests_dir, kill_matrix)
    _log_measurement(phase, values)
    return measured


def _measure_requested(measured: Dict[str, Any], phase: str, suite: Path,
                       delivered_sha256: str, target_file_path: str) -> None:
    """Add to the taken record ``measured`` the lint findings and the suite
    timing this run requests and the record lacks, when ``suite`` holds the
    bytes ``delivered_sha256``."""
    lint = (_bool_flag(_MAIN_CONFIG, "measure_lint")
            and not measured["settings"].get("measure_lint"))
    timing = _timed(phase) and not measured["settings"].get("timing")
    try:
        holds_suite = (lint or timing) and source_sha256(
            suite.read_text(encoding="utf-8")) == delivered_sha256
    except (OSError, UnicodeDecodeError):
        holds_suite = False
    if holds_suite and lint:
        measured["values"].update(_lint_values(target_file_path, suite))
        measured["settings"]["measure_lint"] = True
    if holds_suite and timing:
        measured["values"].update(_suite_timing(phase, target_file_path, suite,
                                                _suite_run_timeout(phase)))
        measured["settings"]["timing"] = True


def recorded_measurement(
    source_archive: Path,
    *,
    phase: str,
    delivered_sha256: Optional[str],
    target_file_path: str,
    archive_dir: Path,
    tests_dir: Path,
    kill_matrix: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """``phase``'s measurement taken from the record in ``source_archive`` of
    the bytes ``delivered_sha256``: the predecessor of a phase end that
    inherited its evidence, or the phase's own record when the phase is
    reused or resumed. It is rebound to ``phase`` and written with its
    coverage matrix in ``archive_dir``, and the lint findings and the suite
    timing this run requests and the record lacks are measured when the
    tests directory holds the suite. None without a record of these
    bytes."""
    recorded = _read_record(Path(source_archive) / _MEASUREMENT_FILE)
    if (recorded is None or delivered_sha256 is None
            or recorded.get("source_sha256") != delivered_sha256
            or not isinstance(recorded.get("values"), dict)):
        return None
    measured = {**recorded, "phase": phase,
                "settings": dict(recorded.get("settings") or {}),
                "values": dict(recorded["values"])}
    _measure_requested(measured, phase, Path(tests_dir) / str(recorded.get("execution_name")),
                       delivered_sha256, target_file_path)
    if Path(source_archive) != Path(archive_dir):
        matrix = _read_record(Path(source_archive) / _COVERAGE_MATRIX_FILE)
        destination = Path(archive_dir) / _COVERAGE_MATRIX_FILE
        if matrix is not None and matrix.get("source_sha256") == delivered_sha256:
            shutil.copyfile(Path(source_archive) / _COVERAGE_MATRIX_FILE, destination)
        else:
            destination.unlink(missing_ok=True)
    _atomic_write_text(Path(archive_dir) / _MEASUREMENT_FILE, json.dumps(measured, indent=2))
    publish(measured, archive_dir, tests_dir, kill_matrix)
    log_print(f"[measurement] {phase}: taken from the record of the same suite in "
              f"{Path(source_archive).name}", level=1)
    _log_measurement(phase, measured["values"])
    return measured


# The mutation phase end: merge and select its suites


@dataclass
class MergeResult:
    """The mutation phase end's selected suite. ``merged_path`` is the
    delivered test file (it keeps the inherited file's name). The two input
    suites are kept in a sibling ``_pre_merge`` directory, outside the test
    directory, so neither pytest nor the Java compiler picks them up."""

    merged_path: str
    pre_merge_coverage_path: str
    pre_merge_mutation_path: str
    #: The full-catalogue kill matrix of the adopted suite, as consolidation
    #: measured it. None when no matrix was measured.
    kill_matrix: Optional[dict] = None
    #: For the CSV: the test counts of the merged pool and of the delivered
    #: suite (None when not measured).
    union_tests: Optional[int] = None
    delivered_tests: Optional[int] = None
    winner: str = "merged"
    winner_source_label: Optional[str] = None


def _atomic_write_text(path: Path, content: str) -> None:
    """Write ``content`` to ``path`` through a temporary file and
    ``os.replace``, so a crash never leaves it half-written."""
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, str(path))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _bound_to_delivered(evidence: Dict[str, Any], suite: Path) -> Dict[str, Any]:
    """``evidence`` stamped, as the phase archive's matrices are, with the
    delivered suite ``suite`` it describes: the hash of its text, which the
    phase records hash, and its file name."""
    from testuary.consolidation import _bound_to_source

    return _bound_to_source(evidence, source_sha256(suite.read_text(encoding="utf-8")),
                            suite.name)


from contextlib import ExitStack, contextmanager, nullcontext  # noqa: E402

#: How every phase end attributes kills: every killing test of each mutant.
PHASE_END_ATTRIBUTION = "all"


@contextmanager
def union_mutation_runner(
    *,
    phase: str,
    language: str,
    target_file: str,
    source_dir: str,
    config: Dict[str, Any],
    log_fn: Optional[Any] = None,
):
    """One engine session for one full-catalogue measurement of a suite
    union at ``phase``'s phase end, yielding the ``run_mutation_on``
    callable. Every phase end measures kills, so an engine that cannot
    start is logged and fails the target. The session closes on exit. A
    session whose cleanup failed ends the caller's work: its error propagates
    from the opening, the body or the closing, and an error that ended the
    body is never replaced by the closing's."""
    from testuary.languages.mutation import close_mutation_session, mutation_cleanup_pending
    def _log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    session = None
    scratch = ExitStack()
    try:
        # The logger makes this multi-minute pass log its progress. The
        # session calls log(msg, level), so a one-argument log_fn is adapted.
        mutation = languages.get_backend(language).mutation_runner(
            config, source_dir=source_dir,
            log=(level_tolerant_log(log_fn)
                 if log_fn is not None else None),
        )
        # The phase end's engine drops -x, so every killer is recorded and the
        # runtime cover keeps the cheapest. The loops keep -x.
        mutation.attribution = PHASE_END_ATTRIBUTION
        # The session declares the directory its suites are copied into, so a
        # run writes nothing beside a caller's suite.
        suites_root = Path(scratch.enter_context(
            project.scratch_dir(prefix="testuary_mutation_suites_")))
        session = mutation.open(
            int(config["engine_workers"]),
            suite_dirs=(suites_root,))
        runner = _session_mutation_fn(
            session, suites_root, mutation.full_operators(), target_file=target_file,
            source_dir=source_dir, config=config, language=language, log_fn=log_fn)
    except Exception as exc:
        failure = exc
        if not mutation_cleanup_pending(exc):
            _log(
                f"[consolidate] the mutation engine did not start for the union "
                f"measurement ({type(exc).__name__}), so this step fails"
            )
            failure = RuntimeError(
                f"the {phase} phase end measures mutation and the mutation "
                "engine could not start, so this target fails"
            )
        try:
            if session is not None:
                close_mutation_session(session, primary=failure)
        finally:
            scratch.close()
        if failure is exc:
            raise
        raise failure from exc
    try:
        yield runner
    except BaseException as exc:
        close_mutation_session(session, primary=exc)
        raise
    else:
        close_mutation_session(session)
    finally:
        scratch.close()


#: Schema of the persisted per-suite attribution record: each starter suite
#: measured alone, from per-suite verdicts.
STARTER_POOL_ATTRIBUTION_SCHEMA = "testuary.starter_pool_attribution/3"


def _with_suites_not_measured(union: Dict[str, Any], names, own: Dict[str, Dict[str, Any]]) -> None:
    """Add the suites ``names``, which never entered the per-suite request
    (not green), to ``union`` as the backend adds a suite whose run measured
    nothing: each has no result for any mutant, so a row no suite killed is
    untested and the union is stamped incomplete. A non_viable row stays
    non_viable when a measured suite's own matrix in ``own`` shows that its
    mutant did not load (the C engine's native status ``load_error``), since
    the load error belongs to the mutant, not to a suite."""

    did_not_load = {json.dumps(row["key"], sort_keys=True)
                    for matrix in own.values() for row in matrix.get("mutants") or []
                    if row.get("native_status") == "load_error" and row.get("key")}
    for row in union.get("mutants") or []:
        verdicts = row.setdefault("suite_verdicts", {})
        for name in names:
            verdicts.setdefault(name, {"verdict": UNTESTED_STATUS, "killers": []})
        kept = row.get("status") == KILLED_STATUS or (
            row.get("status") == NON_VIABLE_STATUS
            and json.dumps(row.get("key"), sort_keys=True) in did_not_load)
        if not kept:
            row["status"] = UNTESTED_STATUS
    summary = mutation.refresh_summary(union)["summary"]
    if summary["untested"]:
        union[mutation.INCOMPLETE_KEY] = {
            "reason": UNTESTED_MUTANTS_IN_CATALOGUE,
            "untested": summary["untested"], "total": summary["total"]}


def per_suite_attribution_record(measured: Optional[Dict[str, Any]], *, slots_by_name: Dict[str, int],
                                 requested_slots: int) -> Optional[Dict[str, Any]]:
    """The version 3 record of starter suites each measured alone, from a
    per-suite measurement ``measured`` (``run_mutation_on.per_suite``). A
    slot's ``valid`` and ``killed`` count its suite's own matrix as a
    standalone measurement scores it, and ``verdicts`` counts the union
    matrix's verdicts for that suite. A slot without an accepted or measured
    suite has no counts, never zeros. One whose suite was in the request
    carries its run's ``outcome`` (a run the wall clock cut shows as such)."""

    if measured is None:
        return None
    rows = (measured.get("union") or {}).get("mutants") or []
    by_slot = {slot: name for name, slot in slots_by_name.items()}
    entries = []
    for slot in range(1, requested_slots + 1):
        name = by_slot.get(slot)
        own = measured["suites"].get(name) if name is not None else None
        entry: Dict[str, Any] = {"slot": slot, "accepted": name is not None, "measured": own is not None}
        if name in (measured.get("outcomes") or {}):
            entry["outcome"] = measured["outcomes"][name]
        if own is None:
            entry["killed"] = None
        else:
            valid = mutation.valid_ids(own)
            entry["valid"] = len(valid)
            entry["killed"] = sum(1 for m in own.get("mutants") or []
                                  if m.get("id") in valid and m.get("status") in DETECTED_STATUSES)
            counts = dict.fromkeys(VERDICTS, 0)
            for row in rows:
                verdict = ((row.get("suite_verdicts") or {}).get(name) or {}).get("verdict")
                counts[verdict if verdict in counts else UNTESTED_STATUS] += 1
            entry["verdicts"] = counts
        entries.append(entry)
    return {
        "schema": STARTER_POOL_ATTRIBUTION_SCHEMA,
        "basis": "per_suite_verdicts",
        "implementation": measured.get("implementation"),
        "union_mutants": len(rows),
        "slots": entries,
    }


def per_suite_scores(measured: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Each measured suite's own mutation score, as a standalone run gives it."""

    scores = {}
    for name, own in ((measured or {}).get("suites") or {}).items():
        score = mutation.matrix_score_percent(own)
        if score is not None:
            scores[name] = score
    return scores


def consolidate_test_suite(
    *,
    test_output_dir: str,
    coverage_file_name: str,
    language: str,
    target_file_path: str,
    source_dir: str,
    candidate1_source: str,
    candidate2_source: str,
    run_mutation_on: Any,
    candidate1_km: Optional[dict] = None,
    candidate1_coverage: Optional[dict] = None,
    candidate1_measurement_identity: Optional[dict] = None,
    candidate2_km: Optional[dict] = None,
    candidate2_source_sha256: Optional[str] = None,
    candidate2_execution_name: Optional[str] = None,
    candidate2_measurement_identity: Optional[dict] = None,
    measurement_identity: Optional[dict] = None,
    timeout: int = 300,
    reduction: "ReductionSettings",
    matrices_dir: Optional[str] = None,
    selective_operators: Optional[List[str]] = None,
    log_fn: Optional[Any] = None,
    generation_scope: Optional[dict] = None,
    generation_inputs: Optional[dict] = None,
) -> Optional[MergeResult]:
    """Merge the inherited and the agent's suite (separate candidates even
    when one delivered path produced both), then select the phase's delivered
    suite. Existing measurements are reused only when the caller binds them to
    the exact source and execution name. An inherited matrix of another
    measurement identity is measured again. The merge and its reduction carry
    this call's measurements, so selection repeats no coverage or mutation
    work. Returns None without a backend. Raises RuntimeError
    when the backend lacks a needed operation or no candidate passes with
    complete required scores."""
    def _log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    backend = languages.get_backend(language)
    if backend is None:
        return None
    out_dir = Path(test_output_dir)
    coverage_path = out_dir / coverage_file_name
    coverage_src = candidate1_source
    mutation_src = candidate2_source
    execution_name = coverage_path.name

    # The merged suite is measured in its own namespace: full-catalogue
    # mutation gives the cover's kill tokens, per-test coverage its line and
    # branch tokens. The reduced suite is also measured on its own.
    from testuary.consolidation import measure_candidate_standalone

    candidate1_remeasured = None
    # The inherited suite as the coverage phase delivered it, and the removals
    # of its place of the removal fallback.
    inherited_src = coverage_src
    candidate1_removals: List[Dict[str, Any]] = []
    if (
        candidate1_km is not None
        and candidate1_measurement_identity != measurement_identity
    ):
        _log(
            "[consolidate] inherited mutation matrix has a stale measurement "
            "identity, so the unchanged inherited suite is measured again"
        )
        candidate1_remeasured = measure_candidate_standalone(
            backend,
            coverage_src,
            target_file_path=target_file_path,
            source_dir=source_dir,
            timeout=timeout,
            mutation_runner=run_mutation_on,
            stage_as_delivered=True,
            log=_log,
            expected_measurement_identity=measurement_identity,
            candidate_label="standalone_0",
            candidate_name="candidate-1",
            place="phase_end.inherited",
            removals=candidate1_removals,
        )
        coverage_src = candidate1_remeasured.source
        candidate1_source = coverage_src
        candidate1_km = candidate1_remeasured.kill_matrix
        candidate1_coverage = candidate1_remeasured.coverage_evidence
        candidate1_measurement_identity = measurement_identity

    from testuary.consolidation import (
        PHASE_END_MEASUREMENTS,
        InheritedMatrix,
        PhaseEnd,
        PhaseEndContext,
        PhaseEndOptions,
        _note_removals,
        run_phase_end,
        scored_from_measurement,
        source_test_count,
    )
    inherited_changed = any("removed" in entry for entry in candidate1_removals)

    def _with_inputs(phase, consolidated):
        # The two input suites, each measured on its own, follow the
        # consolidation's candidates.
        candidates = list(consolidated)
        if candidate1_remeasured is not None:
            candidates.append(candidate1_remeasured)
            _note_removals(
                PhaseEndContext(backend, target_file_path, source_dir, timeout), phase,
                "phase_end.inherited", candidate1_removals, inherited_src,
                candidate1_remeasured.source,
                archive_name=f"candidate_standalone_0_removed{coverage_path.suffix}")
        else:
            candidate1_green = bool(
                candidate1_coverage
                and candidate1_km is not None
            )
            candidates.append(scored_from_measurement(
                label="standalone_0",
                source=coverage_src,
                kill_matrix=candidate1_km,
                coverage=candidate1_coverage,
                execution_name=execution_name,
                test_count=source_test_count(backend, coverage_src),
                green=candidate1_green,
                status=("passing" if candidate1_green else "incomplete"),
                target_revision=phase.target_revision,
                measurement_identity=(
                    candidate1_measurement_identity or phase.measurement_identity
                ),
            ))
        if phase.candidate2_candidate is not None:
            candidates.append(phase.candidate2_candidate)
        else:
            candidates.append(scored_from_measurement(
                label="standalone_1",
                source=(phase.candidate2_source or mutation_src),
                kill_matrix=phase.candidate2_km,
                coverage=phase.candidate2_coverage,
                execution_name=(
                    phase.candidate2_execution_name or execution_name
                ),
                test_count=source_test_count(backend, phase.candidate2_source or mutation_src),
                green=phase.candidate2_green,
                status=("passing" if phase.candidate2_green else "incomplete"),
                status_reason=phase.candidate2_status_reason,
                target_revision=phase.target_revision,
                measurement_identity=phase.measurement_identity,
            ))
        return candidates

    # The one persistence point, on every outcome.
    outcome = run_phase_end(
        PhaseEnd(
            name="mutation", backend=backend, sources=[coverage_src, mutation_src],
            target_file_path=target_file_path, source_dir=source_dir,
            timeout=timeout, matrices_dir=matrices_dir, execution_name=execution_name,
            log=_log,
            options=PhaseEndOptions(
                reduction=reduction,
                candidate_evidence=[
                    (candidate1_coverage or {}).get("per_test_tokens") or None,
                    None,
                ],
                inherited1=InheritedMatrix(
                    candidate1_km, source_sha256(coverage_src), execution_name,
                    candidate1_measurement_identity),
                inherited2=InheritedMatrix(
                    candidate2_km, candidate2_source_sha256, candidate2_execution_name,
                    candidate2_measurement_identity),
                measurement_identity=measurement_identity,
            ),
            generation_scope=generation_scope,
            generation_inputs=generation_inputs,
            unresolved_bound=True,
        ),
        nullcontext(run_mutation_on),
        own_candidates=_with_inputs,
        no_winner=(
            "the mutation phase end produced no passing candidate with "
            f"complete {PHASE_END_MEASUREMENTS} measurements"
        ),
        single_suite="standalone_",
        delivered_tests=lambda winner: (
            winner.test_count if winner.test_count is not None
            else source_test_count(backend, winner.source)
        ),
    )
    phase, winner = outcome.phase, outcome.winner
    km_ = phase.merged_km
    if km_ is not None and matrices_dir is not None and selective_operators:
        # The selective operator set's union view, beside the full union matrix.
        sel = set(selective_operators)
        mutants = [m for m in (km_.get("mutants") or [])
                   if m.get("operator") in sel]
        _atomic_write_text(
            Path(matrices_dir) / "merged_kill_matrix_selective.json",
            json.dumps({
                "operators": sorted(sel),
                "mutants": mutants,
                "killed": len(mutation.killed_ids(km_, operators=sel)),
                "total": len(mutation.valid_ids(km_, operators=sel)),
                "score": mutation.matrix_score_percent(km_, operators=sel),
            }, indent=2))
    if winner is None:
        raise RuntimeError(outcome.detail)

    merged = winner.source
    kill_matrix = winner.kill_matrix
    winner_label = outcome.label
    winner_source_label = outcome.source_label
    delivered_n = outcome.delivered_tests

    pre_dir = out_dir.parent / "_pre_merge"
    pre_dir.mkdir(parents=True, exist_ok=True)
    pre_cov = pre_dir / f"candidate_inherited{coverage_path.suffix}"
    pre_mut = pre_dir / f"candidate_agent{coverage_path.suffix}"
    _atomic_write_text(pre_cov, inherited_src if inherited_changed else coverage_src)
    _atomic_write_text(pre_mut, mutation_src)
    _atomic_write_text(coverage_path, merged)
    _log(
        f"[consolidate] the selected candidate {winner.label} is now "
        f"{coverage_file_name}. The two input suites are kept under "
        f"{pre_dir.name}/"
    )
    return MergeResult(
        merged_path=str(coverage_path),
        pre_merge_coverage_path=str(pre_cov),
        pre_merge_mutation_path=str(pre_mut),
        kill_matrix=kill_matrix,
        union_tests=phase.pool_tests,
        delivered_tests=delivered_n,
        winner=winner_label,
        winner_source_label=winner_source_label,
    )


# A phase end's mutation runs of its suites


def _green_check_with_retry(backend, test_dir, source_dir, timeout, log, *,
                            test_paths, instrument_target=None):
    """The un-mutated suite's final green check: its normal run
    (:mod:`testuary.normal_run`), or for several files one run of them as
    the mutation tool runs them, in one session, since its time sizes the
    per-mutant timeout. Retried with
    backoff while it returns "no tests collected" (returncode 5) or a runner
    error (4): a hiccup under load, not a failing test (1), on which refusing
    to mutate would lose the mutation score. A red or empty suite stays not
    ok and the caller refuses to mutate. Returns the run's result, or None
    when the run raised (a TypeError or a pending session cleanup propagates)."""
    pre = None
    for _attempt in range(_GREEN_CHECK_ATTEMPTS):
        try:
            if len(test_paths) > 1:
                pre = backend.run_test_files(
                    list(test_paths), source_dir, timeout=int(timeout),
                    instrument_target=instrument_target, tb="line")
            else:
                pre = normal_run.run(
                    backend, list(test_paths), source_dir, timeout=int(timeout),
                    target=instrument_target, tb="line")
        except TypeError:
            # A signature mismatch is a wiring bug, not a suite outcome: caught,
            # it would give "no mutation score" for a reason no record explains.
            raise
        except Exception as exc:
            if mutation.mutation_cleanup_pending(exc):
                raise
            log(f"[consolidate] baseline suite run raised ({exc}), so "
                "mutation is skipped and no score is reported")
            return None
        if pre.ok or pre.returncode not in (4, 5):
            return pre
        tail = "\n".join(
            (getattr(pre, "output", "") or "").splitlines()[-20:])
        log(f"[consolidate] un-mutated green check returned returncode="
            f"{pre.returncode} (spurious, attempt {_attempt + 1}/"
            f"{_GREEN_CHECK_ATTEMPTS}). Output tail:\n{tail}")
        if _attempt + 1 == _GREEN_CHECK_ATTEMPTS:
            # What the run was pointed at, since a run collecting nothing says
            # nothing else. On the last attempt only, so a recovered hiccup is quiet.
            try:
                listing = sorted(p.name for p in Path(test_dir).iterdir())
            except OSError as exc:
                listing = [f"<unreadable: {type(exc).__name__}: {exc}>"]
            log(f"[consolidate] the green check never passed. It ran "
                f"{test_dir} (contents: {listing}) against source directory "
                f"{source_dir}, collected="
                f"{getattr(pre, 'collected', None)} "
                f"passed={getattr(pre, 'passed', None)}")
        if _attempt + 1 < _GREEN_CHECK_ATTEMPTS:
            delay = _GREEN_CHECK_BACKOFF_S[
                min(_attempt, len(_GREEN_CHECK_BACKOFF_S) - 1)]
            time.sleep(delay)
    return pre


def _mutation_measurement(matrix: Optional[Dict[str, Any]]) -> str:
    """How a phase's mutation measurement ended: ``failed`` without a matrix,
    ``incomplete`` when the engine stamped its catalogue unresolved, else
    ``complete``."""
    if not matrix:
        return "failed"
    if matrix.get(mutation.INCOMPLETE_KEY):
        return "incomplete"
    return "complete"


#: A phase's columns of tests.csv, ``<phase>_original_<name>``, by the
#: value of its measurement each one holds.
_PHASE_COLUMN_VALUES = {"line": "line_coverage", "branch": "branch_coverage",
                        "mutation_full": "mutation_score",
                        "mutation_selective": "mutation_score_selective"}


def phase_column_names() -> List[str]:
    """The per-phase column names of tests.csv: for each phase's output suite,
    its line and branch coverage and full and selective mutation score (the
    one source for the schema and the row writer)."""
    return [f"{phase}_original_{name}" for phase in _PHASE_ORIGINAL_PHASES
            for name in _PHASE_COLUMN_VALUES]


def phase_columns(phase: str, measured: Dict[str, Any]) -> Dict[str, Any]:
    """``phase``'s columns of tests.csv from its measurement ``measured``:
    its line and branch coverage and its full and selective mutation scores."""
    values = measured["values"]
    return {f"{phase}_original_{name}": values.get(value)
            for name, value in _PHASE_COLUMN_VALUES.items()}


def measurement_of_last_phase(
        phase_measurements: Dict[str, Dict[str, Any]],
        measurement_failures: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    """The measurement of the phase that ran last among ``phase_measurements``
    and the phases whose measurement failed (``measurement_failures``), which
    gives the run's result cells. A failed phase without a measurement gives
    a record without values, so no earlier phase's suite stands for it. None
    without either."""
    phase = next((phase for phase in ("mutation", "coverage", "starter")
                  if phase in phase_measurements or phase in (measurement_failures or {})),
                 None)
    if phase is None:
        return None
    return phase_measurements.get(phase) or {"phase": phase, "values": {}}


def mutation_config() -> Dict[str, Any]:
    """The phase measurement's mutation engine settings: ``[mutation]`` over
    ``[coverage]``, with the resolved maximum per-mutant timeout."""
    cfg = dict(config_module.load_config("test_mutation"))
    parent = config_module.load_config("test_coverage")
    for key, value in parent.items():
        cfg.setdefault(key, value)
    cfg["mutation_max_timeout"] = config_module.resolve_mutation_max_timeout(cfg)
    return cfg


def _requested_timeout(session: Any, per_mutant_timeout: int) -> str:
    """What the session's requests ask for as the per-mutant timeout, for a
    log line: the derived timeout, or the engine's own rule."""
    describe = getattr(getattr(session, "runner", None), "requested_timeout_text", None)
    return describe(per_mutant_timeout) if callable(describe) else f"{per_mutant_timeout}s"


def _session_mutation_fn(session, suites_root, operators, *, target_file, source_dir,
                         config, language, log_fn):
    """``make_phase_end_mutation_fn`` for ``session`` over ``operators``,
    with the per-mutant and wall-clock limits ``config`` sets."""
    return make_phase_end_mutation_fn(
        session=session,
        suites_root=suites_root,
        target_file=target_file,
        source_dir=source_dir,
        operators=operators,
        configured_per_mutant_timeout=config["per_mutant_timeout_seconds"],
        wall_clock_timeout=int(config["measurement_timeout_seconds"]),
        per_mutant_timeout_max=int(config["mutation_max_timeout"]),
        per_mutant_timeout_min=int(config["min_per_mutant_timeout_seconds"]),
        per_mutant_timeout_factor=float(config["per_mutant_timeout_factor"]),
        language=language,
        log_fn=log_fn,
    )


def make_phase_end_mutation_fn(
    *,
    session: Any,
    suites_root: Optional[Path] = None,
    target_file: str,
    source_dir: str,
    operators: Optional[List[str]] = None,
    configured_per_mutant_timeout: object,
    wall_clock_timeout: int,
    per_mutant_timeout_max: int,
    per_mutant_timeout_min: int,
    per_mutant_timeout_factor: float,
    language: str = "python",
    log_fn: Optional[Any] = None,
) -> Callable[[Path], Optional[Dict[str, Any]]]:
    """The ``run_mutation_on`` callable of a phase end's measurements: each
    call runs the live ``session`` on one clean per-suite directory and returns its
    parsed kill matrix, or None on any failure (empty columns, not an error).
    A session whose cleanup failed admits no further run, so its error ends
    the work. An interruption propagates. With ``suites_root``, the directory
    the session declared, each measured directory is copied into a fresh one there
    under its own name and measured from the copy.

    ``operators`` None runs the engine's configured catalogue. As in the
    loops, a positive ``configured_per_mutant_timeout`` fixes the per-mutant
    timeout. ``0`` scales it as ``per_mutant_timeout_factor`` times the
    suite's green run time, within ``[per_mutant_timeout_min,
    per_mutant_timeout_max]``."""

    def _log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)

    @contextmanager
    def _declared(test_dir: Path):
        if suites_root is None:
            yield Path(test_dir)
            return
        parent = Path(tempfile.mkdtemp(prefix="suite_", dir=str(suites_root)))
        staged = parent / Path(test_dir).name
        shutil.copytree(str(test_dir), str(staged))
        try:
            yield staged
        finally:
            shutil.rmtree(parent, ignore_errors=True)

    def _green_limit(test_dir: Path):
        """The suite's test files and its per-mutant timeout, or None when its
        un-mutated run is not green. The same rule sizes a standalone run and
        each suite of a per-suite measurement."""
        # The un-mutated run sizes the automatic timeout and gates the mutation:
        # cosmic-ray scores every mutant killed when the baseline cannot run
        # green, a false 100% that looks like a real one.
        _log("[consolidate] checking the un-mutated suite runs green + timing it")
        # The normal run, as every other verdict on this target. Several
        # files run in one session, as the tool runs them.
        backend = languages.get_backend(language)
        setup = {Path(path).resolve() for path in backend.shared_setup_files(str(test_dir))}
        test_paths = [str(path) for path in sorted(Path(test_dir).iterdir())
                      if path.is_file() and path.suffix in backend.test_file_extensions()
                      and path.resolve() not in setup]
        pre = _green_check_with_retry(
            backend, test_dir, source_dir, int(wall_clock_timeout), _log,
            instrument_target=target_file, test_paths=test_paths)
        if pre is None:
            return None
        if not pre.ok:
            _keep_names(test_dir, pre, timed_out=bool(getattr(pre, "timed_out", False)))
            _log(f"[consolidate] un-mutated suite is NOT green "
                 f"(returncode={pre.returncode}), so no mutant is run: a failing "
                 "suite would kill every mutant. No mutation score.")
            return None
        pmt = config_module.fixed_per_mutant_timeout(configured_per_mutant_timeout)
        if pmt <= 0:
            pmt = config_module.per_mutant_timeout(
                "auto", pre.elapsed_s, cap_s=per_mutant_timeout_max,
                floor_s=per_mutant_timeout_min,
                multiplier=per_mutant_timeout_factor)
        return test_paths, pmt

    def _note_cut(measurement) -> None:
        # A measurement its clock cut notes the time limit in the phase that
        # ran it.
        from testuary import results

        cut = (getattr(measurement, "truncated", False)
               or str(getattr(getattr(measurement, "outcome", None), "value", "")) == "timed_out")
        phase = results.current_phase()
        if cut and phase:
            _log("WARNING: " + results.note(
                phase, "mutation.measurement_timeout_seconds", wall_clock_timeout))

    #: Each run the mutation tool's origin check stopped, in order: the suite,
    #: the reason and every stopping test's name.
    stops: List[Dict[str, Any]] = []
    #: Per measured directory, the id objects of the tests its last run's
    #: green check or check before the first mutant named, for a place where
    #: no model is active: a red green check or origin, or an instrument fault
    #: that names them. A timed-out run names none.
    named: Dict[str, Tuple[Any, ...]] = {}

    def _keep_names(test_dir: Path, failed: Any, *, timed_out: bool = False) -> None:
        """Keep the tests ``failed`` names for ``test_dir``, none for a
        timed-out run."""
        named[str(test_dir)] = () if timed_out else tuple(
            getattr(failed, "stopping_tests", ()) or ())

    def _stopped(name: str, reason: str, tests) -> str:
        """Log and keep why the origin check stopped suite ``name``: a test
        failed without a mutant, so no mutant ran. Returns the logged text."""
        tests = list(tests)
        text = f"{reason} (stopping tests: {', '.join(tests) if tests else 'none named'})"
        _log(f"[consolidate] the mutation tool's origin check stopped {name}: {text}")
        stops.append({"suite": name, "reason": reason, "stopping_tests": tests})
        return text

    def _measure_once(test_dir: Path) -> Optional[Dict[str, Any]]:
        with _declared(test_dir) as staged:
            result = _measure_staged(staged)
            named[str(test_dir)] = named.pop(str(staged), ())
            return result

    def _measure_staged(test_dir: Path) -> Optional[Dict[str, Any]]:
        named.pop(str(test_dir), None)
        limit = _green_limit(test_dir)
        if limit is None:
            return None
        test_paths, pmt = limit
        _log(f"[consolidate] full-catalogue mutation on {Path(test_dir).name}: "
             f"per-mutant timeout {_requested_timeout(session, pmt)}")
        try:
            measurement = session.run(
                target=Path(target_file),
                test_dir=Path(test_dir),
                test_files=test_paths,
                operators=operators,
                per_mutant_timeout=pmt,
                wall_clock_timeout=wall_clock_timeout,
            )
        except Exception as exc:
            if mutation.mutation_cleanup_pending(exc):
                raise
            _log(f"[consolidate] mutation run failed on {Path(test_dir).name}: {exc}")
            _keep_names(test_dir, exc)
            return None
        if getattr(measurement, "suite_failed", False):
            _keep_names(test_dir, measurement)
            _stopped(Path(test_dir).name, measurement.reason,
                     mutation.test_texts(measurement.stopping_tests))
            return None
        _note_cut(measurement)
        fd, raw = tempfile.mkstemp(suffix="_km.json")
        os.close(fd)
        km_path = Path(raw)
        try:
            mutation.write_kill_matrix(
                measurement, km_path,
                level_tolerant_log(log_fn) if log_fn is not None
                else None)
            if km_path.exists() and km_path.stat().st_size > 0:
                return json.loads(km_path.read_text(encoding="utf-8"))
            return None
        except Exception as exc:
            _log(f"[consolidate] kill-matrix capture failed on {Path(test_dir).name}: {exc}")
            return None
        finally:
            if km_path.exists():
                km_path.unlink()

    def _measure_per_suite(suites: Dict[str, Path]) -> Optional[Dict[str, Any]]:
        """Measure each suite directory alone against every mutant in one
        per-suite request, each with its own green-run timeout, as a standalone
        run would. Returns the union matrix, each measured suite's matrix, each
        requested suite's run outcome, the implementation, each green suite's
        timeout and the suites left unmeasured (not green, or measuring
        nothing: no score, never a zero), or None when nothing could be
        measured. A run the wall clock cut keeps its matrix and outcome. The
        tests a suite's checks named are ``named_of`` its directory."""
        with ExitStack() as staging:
            staged = {name: staging.enter_context(_declared(test_dir))
                      for name, test_dir in suites.items()}
            for test_dir in staged.values():
                named.pop(str(test_dir), None)
            try:
                return _measure_suites(staged)
            finally:
                for name, test_dir in suites.items():
                    named[str(test_dir)] = named.pop(str(staged[name]), ())

    def _measure_suites(suites: Dict[str, Path]) -> Optional[Dict[str, Any]]:
        entries, unmeasured = [], []
        for name, test_dir in suites.items():
            limit = _green_limit(test_dir)
            if limit is None:
                unmeasured.append(name)
                continue
            test_paths, pmt = limit
            entries.append((name, Path(test_dir), test_paths, pmt))
        if not entries:
            return None
        _log(f"[consolidate] per-suite mutation of {len(entries)} suite(s), each alone")
        try:
            run = session.per_suite(target=Path(target_file), suites=entries,
                                    wall_clock_timeout=wall_clock_timeout, operators=operators)
        except (AttributeError, TypeError):
            raise
        except Exception as exc:
            if mutation.mutation_cleanup_pending(exc):
                raise
            _log(f"[consolidate] per-suite mutation run failed: {exc}")
            return None
        own, outcomes, stopped = {}, {}, {}
        for name, suite_run in run.runs.items():
            outcomes[name] = suite_run.outcome.value
            _note_cut(suite_run)
            if not suite_run.measured:
                _keep_names(suites[name], suite_run)
                if suite_run.outcome is Outcome.TEST_FAILURES:
                    stopped[name] = _stopped(name, suite_run.reason, mutation.test_texts(
                        getattr(suite_run, "stopping_tests", ()) or ()))
                else:
                    _log(f"[consolidate] suite {name} measured nothing "
                         f"({suite_run.outcome.value}: {suite_run.reason})")
                continue
            own[name] = run.kill_matrix(name)
        union = run.kill_matrix()
        if unmeasured:
            _with_suites_not_measured(union, unmeasured, own)
        return {"union": union, "suites": own, "outcomes": outcomes, "stopped": stopped,
                "implementation": run.implementation,
                "unmeasured": sorted({*unmeasured, *(set(suites) - set(own))})}

    #: Each suite of several measured alone in one request (starter suites).
    _measure_once.per_suite = _measure_per_suite
    _measure_once.stops = stops
    #: The tests a measured directory's run named, as id objects, () for none.
    _measure_once.named_of = lambda test_dir: named.get(str(test_dir), ())
    return _measure_once
