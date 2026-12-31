import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark_2027 import (
    _check_benchmark_versions,
    _check_resources,
    _process_tree_rss,
    make_dataset,
)


ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_dataset_is_reproducible_and_has_nulls():
    with tempfile.TemporaryDirectory(prefix="benchmark-test-", dir=ROOT) as temp_dir:
        first = Path(temp_dir) / "first.csv"
        second = Path(temp_dir) / "second.csv"

        assert make_dataset(None, first, rows=300, seed=2027) == 300
        assert make_dataset(None, second, rows=300, seed=2027) == 300
        assert first.read_bytes() == second.read_bytes()
        assert ",," in first.read_text(encoding="utf-8")


def test_existing_repository_schema_normalizes_to_shared_contract():
    with tempfile.TemporaryDirectory(prefix="benchmark-test-", dir=ROOT) as temp_dir:
        directory = Path(temp_dir)
        source = directory / "source.csv"
        output = directory / "canonical.csv"
        source.write_text(
            "id,valor_numerico,categoria,fecha,valor_entero\n"
            "7,1.25,A,2020-01-01 00:00:00,2\n"
            "8,,B,2020-01-01 00:00:01,3\n",
            encoding="utf-8",
        )

        assert make_dataset(source, output, rows=0, seed=2027) == 2
        assert output.read_text(encoding="utf-8").splitlines()[1:] == [
            "7,7,1.25,A,2020-01-01 00:00:00,2",
            "8,8,,B,2020-01-01 00:00:01,3",
        ]


def test_smoke_entrypoint_validates_all_available_engines():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmark_2027.py"),
            "--smoke",
            "--synthetic-rows",
            "256",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert payload["status"] == "smoke passed"
    assert payload["rows"] == 256
    assert all(len(validation["equivalent_outputs"]) == 6 for validation in payload["validations"])
    if shutil.which("Rscript"):
        assert all(
            set(validation["R_data_table"])
            == {"csv_read", "csv_write", "join", "filter_aggregate", "sort", "pipeline"}
            for validation in payload["validations"]
        )


def test_r_csv_read_preserves_event_time_as_string():
    rscript = shutil.which("Rscript")
    if not rscript:
        pytest.skip("Rscript is unavailable")
    with tempfile.TemporaryDirectory(prefix="benchmark-test-", dir=ROOT) as temp_dir:
        directory = Path(temp_dir)
        source = directory / "source.csv"
        output = directory / "output.csv"
        source.write_text(
            "id,join_key,value,category,event_time,quantity\n"
            "1,1,1.5,A,2020-01-01 00:00:00,2\n",
            encoding="utf-8",
        )
        environment = os.environ.copy()
        environment["R_LIBS_USER"] = str(ROOT / ".venv" / "r-library")

        subprocess.run(
            [
                rscript,
                str(ROOT / "scripts" / "benchmark_2027.R"),
                "--dataset",
                str(source),
                "--operation",
                "csv_read",
                "--threads",
                "1",
                "--output",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )

        assert output.read_text(encoding="utf-8").splitlines() == [
            "id,join_key,value,category,event_time,quantity",
            "1,1,1.5,A,2020-01-01 00:00:00,2",
        ]


def test_cli_requires_seven_repetitions():
    result = subprocess.run(
        [sys.executable, str(ROOT / "benchmark_2027.py"), "--repeats", "2"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "--repeats must be at least 7" in result.stderr


def test_benchmark_version_guard_rejects_unpinned_releases():
    with pytest.raises(RuntimeError, match="pandas 2.3.2"):
        _check_benchmark_versions(
            SimpleNamespace(__version__="2.3.2"),
            SimpleNamespace(__version__="1.32.3"),
        )


def test_resource_guard_ignores_windows_idle_process(monkeypatch):
    class IdleProcess:
        pid = 0
        info = {"name": "System Idle Process"}

        def cpu_percent(self, _interval):
            return 100.0

    monkeypatch.setattr(
        "benchmark_2027.psutil.virtual_memory",
        lambda: SimpleNamespace(available=4 * 1024**3, total=16 * 1024**3),
    )
    monkeypatch.setattr("benchmark_2027.psutil.process_iter", lambda _attrs: [IdleProcess()])
    monkeypatch.setattr("benchmark_2027.psutil.cpu_percent", lambda interval: 12.0)

    result = _check_resources(1024)

    assert result["cpu_load_percent_at_start"] == 12.0
    assert result["busy_processes_at_start"] == []


def test_resource_guard_still_blocks_a_busy_real_process(monkeypatch):
    class BusyProcess:
        pid = 1234
        info = {"name": "real-heavy-process"}
        samples = iter((0.0, 100.0))

        def cpu_percent(self, _interval):
            return next(self.samples)

    monkeypatch.setattr(
        "benchmark_2027.psutil.virtual_memory",
        lambda: SimpleNamespace(available=4 * 1024**3, total=16 * 1024**3),
    )
    monkeypatch.setattr("benchmark_2027.psutil.process_iter", lambda _attrs: [BusyProcess()])
    monkeypatch.setattr("benchmark_2027.psutil.cpu_percent", lambda interval: 12.0)

    with pytest.raises(RuntimeError, match="real-heavy-process"):
        _check_resources(1024)


def test_rss_sampling_includes_rscript_descendant_processes():
    class Process:
        def __init__(self, rss, children=()):
            self.rss = rss
            self._children = children

        def children(self, recursive):
            assert recursive is True
            return self._children

        def memory_info(self):
            return SimpleNamespace(rss=self.rss)

    tree = Process(10, [Process(20), Process(30)])

    assert _process_tree_rss(tree) == 60
