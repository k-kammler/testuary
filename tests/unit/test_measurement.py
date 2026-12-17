"""Tests for the metrics helpers without model requests: measurement records,
structural counts and settings handling."""
from __future__ import annotations

from pathlib import Path

import pytest

from testuary import measurement as metrics
from phase_values import set_phase_value

# The code under test reads the run's settings: each test runs in one.
pytestmark = pytest.mark.usefixtures("default_run")


# Dataclass defaults

def test_test_file_metrics_defaults_are_unavailable() -> None:
    """An unobserved source must not look like a measured empty suite."""
    m = metrics.TestFileMetrics(name="test_foo.py")
    assert m.loc is None
    assert m.test_count is None
    assert m.assertion_count is None
    assert m.fixture_count is None
    assert m.parametrize_case_count is None
    assert m.cyclomatic_complexity_sum is None
    assert m.cyclomatic_complexity_max is None


# Per-phase snapshots of the standard suite

def test_phase_column_names_shape() -> None:
    cols = metrics.phase_column_names()
    for phase in ("starter", "coverage", "mutation"):
        for kind in ("line", "branch", "mutation_full", "mutation_selective"):
            assert f"{phase}_original_{kind}" in cols
    assert len(cols) == 12


def test_phase_original_path_named_off_canonical_stem() -> None:
    p = metrics.phase_original_path(
        Path("/w/originals"), "test_groupby", ".py", "coverage",
    )
    assert p.name == "test_groupby_coverage.py"
    # The phase joins with "_", never ".": pytest cannot import a dotted stem,
    # so the snapshot would silently not be collected.
    assert "." not in p.stem
    assert p.parent.name == "originals"


# _analyze_test_file: AST-based structural counts

def test_analyze_test_file_counts_tests_and_assertions(tmp_path: Path) -> None:
    """``def test_*`` counts as a test and ``assert`` as an assertion. A
    ``pytest.raises`` with-block also counts as one assertion, the only
    assertion-shaped check pytest offers besides ``assert``."""
    f = tmp_path / "test_foo.py"
    f.write_text(
        "import pytest\n"
        "def test_one():\n"
        "    assert 1 == 1\n"
        "    assert True\n"
        "def test_two():\n"
        "    with pytest.raises(ValueError):\n"
        "        raise ValueError\n"
        "def helper():\n"           # not a test_, not counted
        "    return 1\n",
        encoding="utf-8",
    )
    m = metrics._analyze_test_file(f)
    assert m.test_count == 2
    assert m.assertion_count == 3   # 2 asserts and 1 pytest.raises


def test_code_line_count_excludes_blanks_and_comments(tmp_path) -> None:
    """loc is code lines: blank lines and pure comment lines do not
    count, indented comments included. Trailing comments on a code
    line leave the line a code line."""
    text = (
        "# banner\n"
        "\n"
        "def test_a():\n"
        "    # rationale\n"
        "    assert 1 == 1  # trailing\n"
        "\n"
        "    # === section ===\n"
    )
    path = tmp_path / "test_a.py"
    path.write_text(text, encoding="utf-8")
    assert metrics._analyze_test_file(path).loc == 2


def test_analyze_test_file_java_comments_are_not_code(tmp_path: Path) -> None:
    """Java's source-only metrics use its parser, not Python comments."""
    f = tmp_path / "FooTest.java"
    f.write_text(
        "// comment\n"
        "\n"
        "/* comment */\n"
        "class FooTest {}\n",
        encoding="utf-8",
    )
    m = metrics._analyze_test_file(f)
    assert m.test_count == 0
    assert m.loc == 1


def test_analyze_test_file_counts_fixtures(tmp_path: Path) -> None:
    """Both ``@pytest.fixture`` (qualified) and ``@fixture`` (imported)
    count, so a project that imports ``fixture`` is not undercounted."""
    f = tmp_path / "test_foo.py"
    f.write_text(
        "import pytest\n"
        "from pytest import fixture\n"
        "@pytest.fixture\n"
        "def alpha(): return 1\n"
        "@fixture\n"
        "def beta(): return 2\n"
        "@pytest.fixture(scope='session')\n"
        "def gamma(): return 3\n",
        encoding="utf-8",
    )
    m = metrics._analyze_test_file(f)
    assert m.fixture_count == 3


def test_analyze_test_file_counts_parametrize_cases(tmp_path: Path) -> None:
    """A ``@pytest.mark.parametrize("name", [a, b, c])`` decorator
    adds len(case_list) to parametrize_case_count, the row's effective
    test count."""
    f = tmp_path / "test_foo.py"
    f.write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('x', [1, 2, 3])\n"
        "def test_one(x):\n"
        "    assert x > 0\n"
        "@pytest.mark.parametrize('y', [(1, 2), (3, 4)])\n"
        "def test_two(y):\n"
        "    assert y\n",
        encoding="utf-8",
    )
    m = metrics._analyze_test_file(f)
    assert m.parametrize_case_count == 5   # 3 + 2


def test_analyze_test_file_handles_syntax_error_gracefully(
    tmp_path: Path,
) -> None:
    """A test file with a SyntaxError does not crash the measurement. The
    metrics keep the filename and the parse-failure reason."""
    f = tmp_path / "test_broken.py"
    f.write_text("def test_x(:\n    syntax error\n", encoding="utf-8")
    m = metrics._analyze_test_file(f)
    assert m.name == "test_broken.py"
    assert m.test_count is None
    assert m.assertion_count is None
    assert m.source_observation["status"] == "parse_error"
    assert m.source_observation["reason"]


def test_analyze_test_file_missing_file_is_unavailable(tmp_path: Path) -> None:
    """Unreadable evidence retains its reason, not fabricated zeros."""
    m = metrics._analyze_test_file(tmp_path / "missing.py")
    assert m.name == "missing.py"
    assert m.loc is None
    assert m.source_observation["status"] == "infrastructure_failure"


def test_analyze_test_file_loc_excludes_blank_trailing_newline(
    tmp_path: Path,
) -> None:
    """A last line without a trailing newline still counts."""
    f = tmp_path / "no_trailing.py"
    f.write_text("def test_x():\n    assert True", encoding="utf-8")  # no \n
    m = metrics._analyze_test_file(f)
    assert m.loc == 2


# _bool_flag: truthiness of configuration values

def test_bool_flag_recognizes_canonical_true_values() -> None:
    """``true``, ``1`` and ``yes`` map to True, case-insensitively. Anything
    else is False."""
    for v in ("true", "TRUE", "1", "yes", "Yes"):
        assert metrics._bool_flag({"flag_x": v}, "flag_x") is True
    for v in ("false", "0", "no", "off", ""):
        assert metrics._bool_flag({"flag_x": v}, "flag_x") is False


def test_bool_flag_has_no_default_for_a_missing_switch() -> None:
    """config.ini holds every switch, so a section without the one read
    is an error, not a default."""
    with pytest.raises(KeyError):
        metrics._bool_flag({}, "not_there")


# Cyclomatic complexity comes from measurement.compute_file_complexity_stats
# (lizard). The measurement only passes its values on.


# The suite timing of a timed phase, with backend.benchmark_tests mocked.

def _timing_backend(stats):
    """A backend stub whose ``benchmark_tests`` returns ``stats`` and records
    the kwargs it was called with."""
    from types import SimpleNamespace
    seen: dict = {}

    def _bench(**kwargs):
        seen.update(kwargs)
        return stats

    return SimpleNamespace(benchmark_tests=_bench), seen


def _timing(monkeypatch, backend):
    """The suite timing of ``test_foo.py`` with ``backend``, each run limited
    to 60 seconds."""
    monkeypatch.setattr(metrics.languages, "get_backend", lambda language: backend)
    monkeypatch.setattr(metrics.project, "resolve_source_dir", lambda target: "/proj")
    return metrics._suite_timing("coverage", "t.py", Path("test_foo.py"), 60)


def test_the_suite_timing_gives_the_median_samples_and_counts(monkeypatch) -> None:
    """A green benchmark gives the median, the samples joined by semicolons,
    the runs and the warmups. No early-stop option is passed, so the
    measurement matches the baseline's, and each run takes the timeout."""
    backend, seen = _timing_backend({
        "ok": True, "median_ms": 123.0, "times_ms": [120.0, 123.0, 130.0],
        "timing_run_count": 3, "warmup_runs": 1,
        "requested_cpus": "0-3", "allowed_cpus": [0, 1, 2, 3],
    })
    set_phase_value(monkeypatch, metrics._TIMING_CONFIG, "run_count", 3)
    set_phase_value(monkeypatch, metrics._TIMING_CONFIG, "warmup_count", 1)
    assert _timing(monkeypatch, backend) == {
        "suite_timing_median_ms": 123.0, "suite_timing_samples_ms": "120.0000;123.0000;130.0000",
        "suite_timing_run_count": 3, "suite_timing_warmup_count": 1,
        "suite_timing_requested_cpus": "0-3", "suite_timing_allowed_cpus": "0,1,2,3"}
    assert "early_stop_baseline_ms" not in seen and "early_stop_factor" not in seen
    assert (seen["warmup_runs"], seen["benchmark_runs"], seen["timeout"]) == (1, 3, 60)


def test_a_red_suite_gives_no_timing(monkeypatch) -> None:
    """A benchmark that is not green leaves every timing value None, like any
    failed measurement, and raises nothing."""
    backend, _ = _timing_backend({"ok": False, "error": "suite red"})
    assert set(_timing(monkeypatch, backend).values()) == {None}


def test_a_backend_without_timing_gives_no_timing(monkeypatch) -> None:
    """A backend without benchmark_tests leaves every timing value None and
    raises nothing."""
    from types import SimpleNamespace
    assert set(_timing(monkeypatch, SimpleNamespace()).values()) == {None}


# The phase measurement's mutation values and alarms.


def _km(statuses: dict, operators: dict = None) -> dict:
    """Kill matrix from {mutant_id: status}. ``operators`` optionally maps
    {mutant_id: operator_name} so a selective filter can be exercised."""
    mutants = []
    for i, s in statuses.items():
        entry = {"id": i, "status": s}
        if operators is not None and i in operators:
            entry["operator"] = operators[i]
        mutants.append(entry)
    return {"mutants": mutants, "summary": {}}


def test_the_descriptive_values_measure_the_target_and_the_suite(monkeypatch, tmp_path) -> None:
    """The target's lines and complexity and the suite file's counts land in
    the measurement's descriptive values."""
    target = tmp_path / "foo.py"
    target.write_text("def f(x):\n    return x + 1\ndef g(y):\n    return y\n", encoding="utf-8")
    suite = tmp_path / "test_foo.py"
    suite.write_text("def test_one():\n    assert 1 == 1\n"
                     "def test_two():\n    assert 2 == 2\n", encoding="utf-8")
    monkeypatch.setattr(metrics, "compute_file_complexity_stats", lambda path: (5, 3))
    values = metrics._descriptive_values(str(target), suite)
    assert (values["target_loc"], values["target_complexity"]) == (4, 5)
    assert values["test_count_delivered"] == 2
    assert (values["test_complexity_sum_delivered"], values["test_complexity_max_delivered"]) == (5, 3)


def test_a_missing_target_has_no_target_values(tmp_path) -> None:
    """Without the target source on disk, its lines and complexity stay None,
    so the row shows them as not measured."""
    suite = tmp_path / "test_foo.py"
    suite.write_text("def test_x(): assert True\n", encoding="utf-8")
    values = metrics._descriptive_values(str(tmp_path / "src" / "missing.py"), suite)
    assert values["target_loc"] is None and values["target_complexity"] is None


def _measure(tmp_path, monkeypatch, kill_matrix, selective=None):
    """measure_delivered_suite of a one-test suite with the phase end's
    ``kill_matrix`` and line 80, branch 70, its capture writing nothing.
    Returns the measured values and the lines it logged."""
    logs: list = []
    monkeypatch.setattr(metrics, "log_print", lambda line, **kw: logs.append(line))
    monkeypatch.setattr(metrics, "_capture_coverage_matrix", lambda *a, **kw: None)
    tests = tmp_path / "tests"
    tests.mkdir(exist_ok=True)
    suite = tests / "test_mod.py"
    suite.write_text("def test_a(): pass\n", encoding="utf-8")
    archive = tmp_path / "archive"
    archive.mkdir(exist_ok=True)
    target = tmp_path / "mod.py"
    target.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(metrics, "selective_operators", lambda language, config: selective)
    measured = metrics.measure_delivered_suite(
        phase="mutation", target_file_path=str(target), suite_path=suite,
        archive_dir=archive, tests_dir=tests, kill_matrix=kill_matrix,
        coverage={"line": 80.0, "branch": 70.0})
    return measured["values"], logs


def test_a_heavily_unattributed_matrix_is_logged_and_scored(tmp_path, monkeypatch) -> None:
    """A matrix whose kills mostly name no killing test, the signature of a
    broken baseline or contaminated run, is logged. The score stays the
    matrix's kill rate."""
    contaminated = _km({**{f"n{i}": "killed" for i in range(8)},
                        **{f"s{i}": "survived" for i in range(4)}})
    values, logs = _measure(tmp_path, monkeypatch, contaminated)
    assert any("no named killer" in line for line in logs), logs
    assert round(values["mutation_score"], 1) == 66.7


def test_an_unresolved_kill_is_logged(tmp_path, monkeypatch) -> None:
    """A matrix with a kill the verification pass could not confirm is
    logged beside the unattributed and timeout alarms."""
    km = _km({**{f"n{i}": "killed" for i in range(8)},
              **{f"s{i}": "survived" for i in range(4)}})
    for mutant in km["mutants"]:
        if mutant["status"] == "killed":
            mutant["killer"] = "tests/test_mod.py::test_a"
    km["mutants"][0]["unresolved"] = True
    _values, logs = _measure(tmp_path, monkeypatch, km)
    assert any("UNRESOLVED" in line for line in logs), logs


def test_timeout_kills_are_logged_and_counted(tmp_path, monkeypatch) -> None:
    """A kill by the per-mutant timeout depends on machine load: it is logged
    and counted, so such rows can be found and measured again with a longer
    timeout. The score is unchanged: 2 killed of 3."""
    values, logs = _measure(tmp_path, monkeypatch,
                            _km({"k1": "killed", "t1": "timeout", "s1": "survived"}))
    assert values["timeout_kills"] == 1
    assert any("(status timeout" in line for line in logs), logs
    assert round(values["mutation_score"], 2) == 66.67


def test_the_selective_score_filters_the_full_matrix(tmp_path, monkeypatch) -> None:
    """With a selective operator set and a matrix that carries operators, the
    selective score filters the same full-catalogue matrix. OpA kills both
    of its mutants, the full catalogue 3 of 4."""
    km = _km({1: "killed", 2: "killed", 3: "killed", 4: "survived"},
             operators={1: "OpA", 2: "OpA", 3: "OpB", 4: "OpB"})
    values, _logs = _measure(tmp_path, monkeypatch, km, selective={"OpA"})
    assert (values["mutation_score"], values["mutation_score_selective"]) == (75.0, 100.0)


def test_no_selective_score_without_operators(tmp_path, monkeypatch) -> None:
    """A matrix without operator labels gives no selective score rather than
    the score of an empty subset."""
    values, _logs = _measure(tmp_path, monkeypatch, _km({1: "killed", 2: "survived"}),
                             selective={"OpA"})
    assert (values["mutation_score"], values["mutation_score_selective"]) == (50.0, None)


def test_a_measurement_takes_the_phase_end_s_coverage(tmp_path, monkeypatch) -> None:
    values, _logs = _measure(tmp_path, monkeypatch, _km({1: "killed", 2: "survived"}))
    assert (values["mutation_score"], values["mutation_measurement_state"]) == (50.0, "complete")
    assert (values["line_coverage"], values["branch_coverage"]) == (80.0, 70.0)


def test_a_phase_end_without_a_kill_matrix_gives_a_failed_measurement(tmp_path, monkeypatch) -> None:
    """Without the phase end's kill matrix the mutation measurement failed:
    no score and no counts. The coverage is still the phase end's."""
    values, _logs = _measure(tmp_path, monkeypatch, None)
    assert values["mutation_score"] is None
    assert values["mutation_measurement_state"] == "failed"
    assert (values["mutants_killed"], values["mutants_survived"], values["mutants_total"]) == (
        None, None, None)
    assert values["line_coverage"] == 80.0


def test_an_unresolved_catalogue_gives_no_score(tmp_path, monkeypatch) -> None:
    """A matrix whose engine left the catalogue unresolved (its wall clock
    ended the run with mutants outstanding) has no score, only the counts of
    the resolved mutants. Its verdicts are not reclassified."""
    matrix = _km({1: "killed", 2: "timeout", 3: "survived"})
    matrix["incomplete"] = {"reason": "wall clock", "outstanding": 7}
    values, _logs = _measure(tmp_path, monkeypatch, matrix)
    assert values["mutation_measurement_state"] == "incomplete"
    assert values["mutation_score"] is None
    assert (values["mutants_killed"], values["mutants_survived"], values["mutants_total"]) == (2, 1, 3)


# The phase end's wiring builder: the mutation callable runs the live
# session and captures the kill matrix.


@pytest.fixture
def _phase_end_green(monkeypatch):
    """Make the finalize baseline green-check pass so the session/capture logic
    can be tested without a real project and suite."""
    from types import SimpleNamespace
    monkeypatch.setattr(
        metrics.languages, "get_backend",
        lambda lang: SimpleNamespace(
            file_extensions=(".py",), test_file_extensions=lambda: (".py",), shared_setup_files=lambda root: [],
            run_test_files=lambda paths, root, **kw: SimpleNamespace(
                ok=True, elapsed_s=0.1, returncode=0)))


class _Measured:
    """A measurement whose kill matrix is ``matrix`` (None: the run has
    none). ``calls`` counts the captures."""

    def __init__(self, matrix):
        self._matrix = matrix
        self.calls = 0

    def kill_matrix(self):
        self.calls += 1
        return self._matrix


class _MutSession:
    """A session whose runs all return ``measurement``. ``runs`` holds each
    run's arguments."""

    def __init__(self, measurement):
        self.measurement = measurement
        self.runs = []

    def run(self, **kw):
        self.runs.append(kw)
        return self.measurement


def test_make_phase_end_mutation_fn_runs_session_and_parses(tmp_path, _phase_end_green) -> None:
    matrix = {"mutants": [{"id": 1, "status": "killed"}], "summary": {}}
    measured = _Measured(matrix)
    session = _MutSession(measured)
    fn = metrics.make_phase_end_mutation_fn(
        session=session,
        target_file="src/foo.py",
        source_dir="/proj",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0,
    )
    test_dir = tmp_path / "delivered"
    test_dir.mkdir()
    out = fn(test_dir)
    assert out == matrix
    assert len(session.runs) == 1
    assert session.runs[0]["test_dir"] == test_dir
    assert session.runs[0]["operators"] is None
    assert measured.calls == 1


def test_make_phase_end_mutation_fn_run_failure_returns_none(tmp_path, _phase_end_green) -> None:
    class BoomSession:
        def run(self, **kw):
            raise RuntimeError("worker pool died")

    fn = metrics.make_phase_end_mutation_fn(
        session=BoomSession(), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0,
    )
    assert fn(tmp_path) is None


def test_a_run_the_origin_check_stopped_names_its_stopping_tests(tmp_path, _phase_end_green) -> None:
    """The mutation tool's origin check stopped the run, a test failing
    without a mutant: the log line and the runner's stops name every
    stopping test, and the run gives no matrix."""
    from testuary.languages.mutation import MutationMeasurement

    reason = "the unmutated suite failed on the Mull build"
    stopping = ("test_floats.c::floats.width_seven", "test_floats.c::floats.half")

    class Session:
        def run(self, **kw):
            return MutationMeasurement.empty(reason=reason, suite_failed=True,
                                             stopping_tests=stopping)

    logged = []
    fn = metrics.make_phase_end_mutation_fn(
        session=Session(), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0, log_fn=logged.append)
    assert fn(tmp_path) is None
    assert (f"[consolidate] the mutation tool's origin check stopped {tmp_path.name}: {reason} "
            f"(stopping tests: {stopping[0]}, {stopping[1]})") in logged
    assert fn.stops == [{"suite": tmp_path.name, "reason": reason,
                         "stopping_tests": list(stopping)}]


def test_a_suite_the_origin_check_stopped_is_named_with_its_stopping_tests(
        tmp_path, _phase_end_green) -> None:
    """A per-suite run: the suite the origin check stopped is named with its
    stopping tests, and a suite that measured nothing for another reason
    keeps its line."""
    from types import SimpleNamespace

    stopping = (SimpleNamespace(text="test_a.c::a.one"), SimpleNamespace(text="test_a.c::a.two"))

    class Session:
        def per_suite(self, **kw):
            run = _PerSuiteRun({"suite_001": ("test_failures", False),
                                "suite_002": ("infrastructure_failure", False)}, {})
            run.runs["suite_001"].stopping_tests = stopping
            return run

    logged = []
    fn = metrics.make_phase_end_mutation_fn(
        session=Session(), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0, log_fn=logged.append)
    dirs = {name: tmp_path / name for name in ("suite_001", "suite_002")}
    for path in dirs.values():
        path.mkdir()
    out = fn.per_suite(dirs)
    text = "suite_001 reason (stopping tests: test_a.c::a.one, test_a.c::a.two)"
    assert out["stopped"] == {"suite_001": text}
    assert f"[consolidate] the mutation tool's origin check stopped suite_001: {text}" in logged
    assert any("suite_002 measured nothing (infrastructure_failure" in str(line) for line in logged)
    assert out["unmeasured"] == ["suite_001", "suite_002"]
    assert fn.stops == [{"suite": "suite_001", "reason": "suite_001 reason",
                         "stopping_tests": ["test_a.c::a.one", "test_a.c::a.two"]}]


def test_the_runner_hands_on_the_tests_an_instrument_fault_names(
        tmp_path, _phase_end_green) -> None:
    """At a model-silent place the runner keeps the test id objects that an
    instrument fault's run names, such as Python's origin refusal, while it
    logs the failed run as today."""
    from langadapter.suites import TestId
    from testuary.languages.mutation import MutationInstrumentFault

    named = TestId("test_a.py", "test_loaded", text="test_a.py::test_loaded")

    class Session:
        def run(self, **kw):
            fault = MutationInstrumentFault("the origin check refused")
            fault.stopping_tests = (named,)
            raise fault

    logged = []
    fn = metrics.make_phase_end_mutation_fn(
        session=Session(), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0, log_fn=logged.append)
    assert fn(tmp_path) is None
    assert fn.named_of(tmp_path) == (named,)
    assert (f"[consolidate] mutation run failed on {tmp_path.name}: the origin check refused"
            in logged)
    assert fn.stops == []


def test_the_runner_hands_on_a_red_origin_and_records_its_texts(
        tmp_path, _phase_end_green) -> None:
    """A red origin (test_failures) hands on its test id objects, and its
    stop keeps the texts it records today."""
    from langadapter.suites import TestId
    from testuary.languages.mutation import MutationMeasurement

    named = TestId("test_a.py", "test_loaded", text="test_a.py::test_loaded")

    class Session:
        def run(self, **kw):
            return MutationMeasurement.empty(reason="red", suite_failed=True,
                                             stopping_tests=(named,))

    fn = metrics.make_phase_end_mutation_fn(
        session=Session(), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0)
    assert fn(tmp_path) is None
    assert fn.named_of(tmp_path) == (named,)
    assert fn.stops == [{"suite": tmp_path.name, "reason": "red",
                         "stopping_tests": ["test_a.py::test_loaded"]}]


def test_a_per_suite_run_hands_on_the_tests_it_names(tmp_path, _phase_end_green) -> None:
    """A per-suite run that measured nothing hands on the tests each suite's
    run names under each suite's own directory, and logs each suite as
    today."""
    from langadapter.suites import TestId

    named = TestId("test_a.py", "test_loaded", text="test_a.py::test_loaded")

    class Session:
        def per_suite(self, **kw):
            run = _PerSuiteRun({"suite_001": ("infrastructure_failure", False),
                                "suite_002": ("infrastructure_failure", False)}, {})
            run.runs["suite_001"].stopping_tests = (named,)
            return run

    logged = []
    fn = metrics.make_phase_end_mutation_fn(
        session=Session(), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0, log_fn=logged.append)
    dirs = {name: tmp_path / name for name in ("suite_001", "suite_002")}
    for path in dirs.values():
        path.mkdir()
    out = fn.per_suite(dirs)
    assert fn.named_of(dirs["suite_001"]) == (named,)
    assert fn.named_of(dirs["suite_002"]) == ()
    assert "named" not in out
    assert any("suite_001 measured nothing (infrastructure_failure" in str(line)
               for line in logged)


def _red_green_check(monkeypatch, failing, *, timed_out=False):
    """A backend whose green check fails the directories in ``failing`` with
    their tests and passes every other one."""
    from types import SimpleNamespace

    def run_test_files(paths, root, **kw):
        tests = next((tests for name, tests in failing.items()
                      if any(name in str(path) for path in paths)), ())
        return SimpleNamespace(ok=not tests, elapsed_s=0.1, returncode=1 if tests else 0,
                               timed_out=timed_out and bool(tests), stopping_tests=tests)

    monkeypatch.setattr(
        metrics.languages, "get_backend",
        lambda lang: SimpleNamespace(
            file_extensions=(".py",), test_file_extensions=lambda: (".py",),
            shared_setup_files=lambda root: [], run_test_files=run_test_files))


def test_a_green_check_hands_on_the_tests_it_fails_unless_timed_out(
        tmp_path, monkeypatch) -> None:
    """A standalone run whose green check fails hands on the tests that check
    names, and a timed-out check names none, as a mutation run does."""
    from langadapter.suites import TestId

    named = TestId("test_a.py", "test_loaded", text="test_a.py::test_loaded")
    for timed_out, expected in ((False, (named,)), (True, ())):
        suite = tmp_path / f"suite_{timed_out}"
        suite.mkdir()
        (suite / "test_a.py").write_text("x", encoding="utf-8")
        _red_green_check(monkeypatch, {suite.name: (named,)}, timed_out=timed_out)
        fn = metrics.make_phase_end_mutation_fn(
            session=object(), target_file="f", source_dir="r",
            configured_per_mutant_timeout=60, wall_clock_timeout=3600,
            per_mutant_timeout_max=900, per_mutant_timeout_min=30,
            per_mutant_timeout_factor=10.0)
        assert fn(suite) is None
        assert fn.named_of(suite) == expected


def test_a_per_suite_green_check_hands_on_the_tests_it_fails(
        tmp_path, monkeypatch) -> None:
    """Each suite whose green check fails before a per-suite run hands on the
    tests that check names, also where no suite is green and nothing runs."""
    from langadapter.suites import TestId

    named = TestId("test_a.py", "test_loaded", text="test_a.py::test_loaded")
    dirs = {name: tmp_path / name for name in ("suite_001", "suite_002")}
    for path in dirs.values():
        path.mkdir()
        (path / "test_a.py").write_text("x", encoding="utf-8")
    _red_green_check(monkeypatch, {"suite_001": (named,), "suite_002": (named,)})

    class Session:
        def per_suite(self, **kw):
            raise AssertionError("no suite is green")

    fn = metrics.make_phase_end_mutation_fn(
        session=Session(), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0)
    assert fn.per_suite(dirs) is None
    assert fn.named_of(dirs["suite_001"]) == (named,)
    assert fn.named_of(dirs["suite_002"]) == (named,)


class _PerSuiteRun:
    """A per-suite result: ``runs`` maps each suite to its outcome and
    whether it measured, and a measured suite's own matrix is ``matrices``."""

    implementation = "per_suite_runs"

    def __init__(self, runs, matrices, union=None):
        from types import SimpleNamespace

        from langadapter.outcomes import Outcome

        self.runs = {name: SimpleNamespace(outcome=Outcome(outcome), measured=measured,
                                           reason=f"{name} reason")
                     for name, (outcome, measured) in runs.items()}
        self._matrices = matrices
        self._union = union

    def kill_matrix(self, name=None):
        if name is None:
            return self._union or {"mutants": [], "union": True}
        return self._matrices[name]


def test_per_suite_measurement_keeps_a_failed_suite_unmeasured(tmp_path, _phase_end_green) -> None:
    # A suite whose run measured nothing has no matrix, so no score and never
    # zeros. A run cut by the wall clock keeps its matrix and its outcome.
    cut = {"mutants": [{"id": 1, "status": "killed"}]}
    logged = []

    class Session:
        def per_suite(self, **kw):
            assert [entry[0] for entry in kw["suites"]] == ["suite_001", "suite_002"]
            return _PerSuiteRun({"suite_001": ("timed_out", True),
                                 "suite_002": ("infrastructure_failure", False)},
                                {"suite_001": cut, "suite_002": {"mutants": []}})

    fn = metrics.make_phase_end_mutation_fn(
        session=Session(), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0, log_fn=logged.append)
    dirs = {name: tmp_path / name for name in ("suite_001", "suite_002")}
    for path in dirs.values():
        path.mkdir()
    out = fn.per_suite(dirs)
    assert out is not None, logged
    assert out["suites"] == {"suite_001": cut}
    assert out["outcomes"] == {"suite_001": "timed_out", "suite_002": "infrastructure_failure"}
    assert out["unmeasured"] == ["suite_002"]
    assert any("suite_002 measured nothing (infrastructure_failure" in str(line) for line in logged)


def test_a_suite_not_green_leaves_the_merged_matrix_incomplete():
    # A suite that never entered the per-suite request has no result for any
    # mutant: a row no suite killed is untested, and ``merged_matrix`` is incomplete.
    merged_matrix = {"mutants": [
        {"id": 1, "status": "killed", "suite_verdicts": {"suite_001": {"verdict": "killed", "killers": ["t"]}}},
        {"id": 2, "status": "survived", "suite_verdicts": {"suite_001": {"verdict": "survived", "killers": []}}},
    ], "summary": {}, "schema_version": 3}
    metrics._with_suites_not_measured(merged_matrix, ["suite_002"], {})
    # The killed row stays killed: only a row no suite killed is untested.
    assert [m["status"] for m in merged_matrix["mutants"]] == ["killed", "untested"]
    assert merged_matrix["mutants"][1]["suite_verdicts"]["suite_002"] == {"verdict": "untested", "killers": []}
    assert merged_matrix["incomplete"]["untested"] == 1
    from testuary.languages.mutation import matrix_score_percent
    assert matrix_score_percent(merged_matrix) is None


@pytest.mark.parametrize("verdict", ["killed", "collection_error", "non_viable", "timeout",
                                     "survived", "untested"])
def test_a_suite_not_measured_merges_as_langadapter_merges_it(verdict):
    """_with_suites_not_measured restates LangAdapter's per-suite merge for a
    suite outside the request. A union LangAdapter merges over both suites
    and one it merges over the measured suite, completed here, agree on
    each row's status and on the incomplete stamp."""
    from langadapter.mutation import (
        INCOMPLETE_KEY, UNTESTED, MutantKey, MutantVerdicts, MutationRun, PerSuiteRun,
        SuiteVerdict)
    from langadapter.outcomes import Outcome

    key = MutantKey("t.py", "op", 0, 3, 0, "0" * 64)
    measured = SuiteVerdict(verdict, ("test_t.py::test_a",) if verdict == "killed" else ())

    def union(verdicts):
        runs = {name: MutationRun.failed("t.py", Outcome.COMPLETED, "") for name in verdicts}
        return PerSuiteRun(target="t.py", outcome=Outcome.COMPLETED, reason="",
                           implementation="test", runs=runs,
                           mutants=(MutantVerdicts(key, None, verdicts),)).kill_matrix()

    both = union({"suite_001": measured, "suite_002": SuiteVerdict(UNTESTED)})
    completed = union({"suite_001": measured})
    metrics._with_suites_not_measured(completed, ["suite_002"], {})
    assert [m["status"] for m in completed["mutants"]] == [m["status"] for m in both["mutants"]]
    assert completed.get(INCOMPLETE_KEY) == both.get(INCOMPLETE_KEY)


def test_a_mutant_that_did_not_load_merges_as_langadapter_merges_it():
    """A measured suite's mutant that did not load (the native status
    load_error) beside a suite outside the request: the union LangAdapter
    merges over both suites and the one it merges over the measured suite,
    completed here from that suite's own matrix, agree on the row's status
    and on the incomplete stamp."""
    from langadapter.mutation import (
        INCOMPLETE_KEY, NON_VIABLE, UNTESTED, Classification, Mutant, MutantVerdicts,
        MutationClass, MutationRun, PerSuiteRun, SuiteVerdict, mutant_key)
    from langadapter.outcomes import Outcome

    key = mutant_key("t.c", "op", 0, 3, 0, "-a +b")
    did_not_load = Mutant(
        key=key, engine_id="m1", test_outcome=None, worker_outcome=None,
        classification=Classification(NON_VIABLE, MutationClass.DETECTED, NON_VIABLE),
        killers=(), diff="-a +b",
        row={"id": "m1", "line": 3, "operator": "op", "status": NON_VIABLE,
             "native_status": "load_error", "load_error": "the extension did not load"})

    def per_suite(verdicts):
        runs = {name: MutationRun.failed("t.c", Outcome.COMPLETED, "") for name in verdicts}
        runs["suite_001"] = MutationRun("t.c", (did_not_load,), {}, "full", ())
        return PerSuiteRun(target="t.c", outcome=Outcome.COMPLETED, reason="",
                           implementation="test", runs=runs,
                           mutants=(MutantVerdicts(key, None, verdicts),))

    both = per_suite({"suite_001": SuiteVerdict(NON_VIABLE),
                      "suite_002": SuiteVerdict(UNTESTED)}).kill_matrix()
    measured = per_suite({"suite_001": SuiteVerdict(NON_VIABLE)})
    completed = measured.kill_matrix()
    metrics._with_suites_not_measured(completed, ["suite_002"],
                                      {"suite_001": measured.kill_matrix("suite_001")})
    assert [m["status"] for m in completed["mutants"]] == [m["status"] for m in both["mutants"]]
    assert completed.get(INCOMPLETE_KEY) == both.get(INCOMPLETE_KEY)


def test_a_mutant_that_did_not_load_stays_detected_beside_a_suite_not_green(tmp_path, monkeypatch) -> None:
    """A C mutant under which the Python extension did not load (the native
    status load_error) is non_viable for its suite. The load error belongs to
    the mutant, not to a suite, so a suite left out of the request as not
    green does not make the union row untested, and the union stays
    complete, as LangAdapter merges a suite without a result."""
    import dataclasses
    from types import SimpleNamespace

    from langadapter.mutation import MutantKey

    def run_test_files(paths, root, **kw):
        green = "suite_001" in " ".join(paths)
        return SimpleNamespace(ok=green, elapsed_s=0.1, returncode=0 if green else 1)

    monkeypatch.setattr(metrics.languages, "get_backend", lambda lang: SimpleNamespace(
        file_extensions=(".py",), test_file_extensions=lambda: (".py",),
        shared_setup_files=lambda root: [], run_test_files=run_test_files))
    key = dataclasses.asdict(MutantKey("t.c", "op", 0, 3, 0, "0" * 64))
    own = {"mutants": [{"id": 1, "status": "non_viable", "native_status": "load_error",
                        "load_error": "the extension did not load", "key": key}]}
    union = {"schema_version": 3, "summary": {}, "mutants": [
        {"id": 1, "status": "non_viable", "key": key, "killer": None, "killers": [],
         "suite_verdicts": {"suite_001": {"verdict": "non_viable", "killers": []}}}]}

    class Session:
        def per_suite(self, **kw):
            assert [entry[0] for entry in kw["suites"]] == ["suite_001"]
            return _PerSuiteRun({"suite_001": ("completed", True)}, {"suite_001": own}, union)

    fn = metrics.make_phase_end_mutation_fn(
        session=Session(), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0)
    dirs = {name: tmp_path / name for name in ("suite_001", "suite_002")}
    for path in dirs.values():
        path.mkdir()
        (path / "test_t.py").write_text("def test_t():\n    pass\n", encoding="utf-8")
    out = fn.per_suite(dirs)
    assert out["unmeasured"] == ["suite_002"]
    (row,) = out["union"]["mutants"]
    assert row["status"] == "non_viable"
    assert row["suite_verdicts"]["suite_002"] == {"verdict": "untested", "killers": []}
    assert "incomplete" not in out["union"] and out["union"]["summary"]["untested"] == 0


def test_per_suite_measurement_does_not_hide_a_session_without_it(tmp_path, _phase_end_green) -> None:
    fn = metrics.make_phase_end_mutation_fn(
        session=_MutSession(_Measured(None)), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0)
    (tmp_path / "suite_001").mkdir()
    with pytest.raises(AttributeError):
        fn.per_suite({"suite_001": tmp_path / "suite_001"})


def test_make_phase_end_mutation_fn_empty_capture_returns_none(tmp_path, _phase_end_green) -> None:
    # A run that measured nothing has no matrix.
    fn = metrics.make_phase_end_mutation_fn(
        session=_MutSession(_Measured(None)), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0,
    )
    assert fn(tmp_path) is None


def test_the_phase_end_mutation_measures_once_and_returns_unchanged(
    tmp_path, _phase_end_green,
) -> None:
    """The phase end runs the engine once and returns the captured matrix
    verbatim: no re-measure loop, no reliability flag, no edit to the summary."""
    matrix = {
        "mutants": [
            {"id": "k0", "status": "killed"},
            {"id": "s0", "status": "survived"},
        ],
        "summary": {"total": 2, "killed": 1, "survived": 1},
    }
    eng = _Measured(matrix)
    fn = metrics.make_phase_end_mutation_fn(
        session=_MutSession(eng), target_file="f", source_dir="r",
        configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0,
    )
    km = fn(tmp_path)
    assert eng.calls == 1
    assert km == matrix
    assert "mutation_unreliable" not in km["summary"]


def test_make_phase_end_mutation_fn_refuses_red_baseline(tmp_path, monkeypatch) -> None:
    """A finalize whose unmutated suite is not green does not mutate:
    cosmic-ray scores every mutant killed on a broken baseline, a false 100%.
    The check returns None and never opens the session."""
    from types import SimpleNamespace
    monkeypatch.setattr(
        metrics.languages, "get_backend",
        lambda lang: SimpleNamespace(
            file_extensions=(".py",), test_file_extensions=lambda: (".py",), shared_setup_files=lambda root: [],
            run_test_files=lambda paths, root, **kw: SimpleNamespace(
                ok=False, elapsed_s=0.1, returncode=2)))   # collection error

    class MustNotRun:
        def run(self, **kw):
            raise AssertionError("must not mutate a red baseline")

    fn = metrics.make_phase_end_mutation_fn(
        session=MustNotRun(),
        target_file="f", source_dir="r", configured_per_mutant_timeout=60, wall_clock_timeout=3600,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0,
    )
    assert fn(tmp_path) is None


def test_phase_end_green_check_names_test_files_not_setup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    test_file = tmp_path / "test_generated.py"
    test_file.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    setup_file = tmp_path / "conftest.py"
    setup_file.write_text("", encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    calls = []

    def green(paths, root, **kwargs):
        calls.append((paths, kwargs))
        return SimpleNamespace(ok=True, elapsed_s=0.1, returncode=0)

    monkeypatch.setattr(metrics.languages, "get_backend", lambda lang: SimpleNamespace(
        file_extensions=(".py",), test_file_extensions=lambda: (".py",), shared_setup_files=lambda root: [str(setup_file)],
        run_test_files=green))
    matrix = {"mutants": [], "summary": {}}
    session = _MutSession(_Measured(matrix))
    measure = metrics.make_phase_end_mutation_fn(
        session=session, target_file="src/foo.py",
        source_dir="/proj", configured_per_mutant_timeout=60,
        wall_clock_timeout=3600, per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0)
    assert measure(tmp_path) == matrix
    assert len(calls) == 1
    assert calls[0][0] == [str(test_file)]
    assert calls[0][1]["instrument_target"] == "src/foo.py"
    # The mutation run measures the files the green check ran.
    assert session.runs[0]["test_files"] == [str(test_file)]


def test_loc_counts_code_lines_not_comment_residue():
    """Removed tests leave their comment blocks behind in a merged suite.
    loc measures the code that remains, not the residue."""
    from testuary import languages

    source = (
        "# ----------------------------\n"
        "# tests for removed_function\n"
        "# ----------------------------\n"
        "\n"
        "# rationale for a pruned test\n"
        "def test_kept():\n"
        "    assert 1 == 1\n"
    )
    m = languages.get_backend("python").test_metrics(source)
    assert m["loc"] == 2
    assert m["test_count"] == 1


@pytest.mark.parametrize("phase", ["coverage", "mutation"])
def test_a_shared_measurement_its_clock_cut_is_noted_for_its_phase(
        tmp_path, _phase_end_green, phase) -> None:
    """A measurement the time limit cut is one of the warnings of the phase
    that ran it."""
    from testuary import results as _time_limits

    measured = _Measured({"mutants": [{"id": 1, "status": "killed"}], "summary": {}})
    measured.truncated = True
    fn = metrics.make_phase_end_mutation_fn(
        session=_MutSession(measured), target_file="src/foo.py", source_dir="/proj",
        configured_per_mutant_timeout=60, wall_clock_timeout=900,
        per_mutant_timeout_max=900, per_mutant_timeout_min=30,
        per_mutant_timeout_factor=10.0)
    test_dir = tmp_path / "delivered"
    test_dir.mkdir()
    with _time_limits.collecting(tmp_path / "r0"), _time_limits.in_phase(phase):
        fn(test_dir)
    [warning] = _time_limits.warnings(tmp_path / "r0")
    assert (warning["phase"], warning["setting"], warning["value"]) == (
        phase, "mutation.measurement_timeout_seconds", 900)
