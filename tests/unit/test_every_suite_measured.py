"""Every suite is measured: no mutation score is derived from a kill
matrix. A settings file that names a derivation method is refused as
naming an unknown setting, a phase end measures its reduced suite and keeps
no derived record of it, and tests.csv names no derivation method."""
from __future__ import annotations

import configparser
import csv
import json
from pathlib import Path

import pytest

from phase_end_calls import phase_end
from test_consolidate_phase_end import (
    SUITE_A,
    SUITE_B,
    SUITE_SIGN,
    _project,
    _runner_fixed_catalogue,
)
from testuary import results as csv_writer
from testuary.consolidation import PhaseEndDelivery, persist_phase_end
from testuary.languages import mutation
from testuary.settings import resolve_settings

# The code under test reads the run's settings: each test runs in one.
pytestmark = pytest.mark.usefixtures("default_run")

MODELS = {"chosen": {"provider": "openai", "model": "fixture", "api_url": "https://example.test/v1"}}


def _settings_file(tmp_path: Path, sections: dict) -> Path:
    parser = configparser.ConfigParser(interpolation=None)
    parser.read_dict(sections)
    path = tmp_path / "project.ini"
    with path.open("w", encoding="utf-8") as handle:
        parser.write(handle)
    return path


@pytest.mark.parametrize("section, key, value", [
    ("main", "reduced_suite_mutation", "both"),
    ("starter", "suite_mutation", "derive"),
])
def test_a_settings_file_with_a_derivation_method_is_refused(tmp_path, section, key, value):
    path = _settings_file(tmp_path, {section: {key: value}})
    with pytest.raises(ValueError, match=f"unknown setting '{key}'"):
        resolve_settings(config_files=[str(path)], base_dir=tmp_path, environment={},
                         models=MODELS, overrides={"api": {"model": "chosen"}})


def test_a_phase_end_measures_its_reduced_suite_and_keeps_no_derived_record(tmp_path):
    """The cover drops one of two redundant tests. The reduced suite is
    measured by the mutation tool, its matrix is the measured one, and the
    archive holds no derived matrix, no second copy of the measured one and
    no comparison of a derived score with a measured one."""
    backend, target, root = _project(tmp_path)
    measured = []

    def runner(directory):
        km = _runner_fixed_catalogue(directory)
        measured.append(km)
        return km

    res = phase_end(backend, [SUITE_A, SUITE_B, SUITE_SIGN], target_file_path=target,
                    source_dir=root, timeout=120, mutation_runner=runner, log=lambda _m: None)
    assert res.reduced_source is not None and res.reduced_source != res.merged_source
    assert len(measured) == 2

    archive = tmp_path / "archive"
    persist_phase_end(
        matrices_dir=archive, target_file=target, phase=res,
        delivery=PhaseEndDelivery(winner_label="reduced", delivered_km=res.reduced_km,
                                  delivered_tests=res.selected_tests,
                                  delivered_source=res.reduced_source,
                                  execution_name=res.execution_name))
    names = {path.name for path in archive.iterdir()}
    assert not names & {"derived_reduced_kill_matrix.json", "measured_reduced_kill_matrix.json"}
    reduced = json.loads((archive / "reduced_kill_matrix.json").read_text(encoding="utf-8"))
    assert "derived" not in reduced
    assert mutation.matrix_score_percent(reduced) == mutation.matrix_score_percent(measured[1])
    record = json.loads((archive / "consolidation_record.json").read_text(encoding="utf-8"))
    assert not {"derive_measure_delta", "derive_measure_differences",
                "consolidation_mutation_method"} & set(record)


def test_tests_csv_names_no_derivation_method(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    csv_writer.write_tests_row(results, workspace="calc", target_number=1, file_path="calc.py")
    with (results / "tests.csv").open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle))
    assert not [column for column in header if "mutation_method" in column]
