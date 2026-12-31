"""Reproducible 2027 benchmark for pandas, Polars, and optional R data.table."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psutil


ROOT = Path(__file__).resolve().parent
DATA_COLUMNS = ("id", "join_key", "value", "category", "event_time", "quantity")
OPERATIONS = ("csv_read", "csv_write", "join", "filter_aggregate", "sort", "pipeline")
ENGINES = ("pandas", "polars")
OPTIONAL_ENGINE = "R data.table"
ENGINE_COLORS = {"pandas": "#2563eb", "polars": "#e87924", OPTIONAL_ENGINE: "#20876f"}
NULLS = {"", "na", "nan", "null", "none"}
FLOAT_COLUMNS = {"value", "total", "average"}
THREADS_MULTI = 4
SAMPLE_INTERVAL = 0.01
REQUIRED_VERSIONS = {"pandas": "3.1.2", "polars": "2.2.0"}


def _canonical_value(value: str | None) -> str:
    if value is None or value.strip().lower() in NULLS:
        return ""
    return value


def make_dataset(
    source: Path | None,
    destination: Path,
    rows: int,
    seed: int,
) -> int:
    """Write a shared, typed-by-convention CSV from the repository or a seeded generator."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(DATA_COLUMNS)
        if source is None:
            rng = random.Random(seed)
            start = dt.datetime(2020, 1, 1)
            categories = ("A", "B", "C", "D")
            for row_id in range(rows):
                value = "" if row_id % 101 == 0 else format(rng.uniform(-1000, 1000), ".17g")
                category = "" if row_id % 97 == 0 else categories[rng.randrange(len(categories))]
                event_time = (start + dt.timedelta(seconds=row_id)).isoformat(sep=" ")
                quantity = rng.randrange(1, 100)
                writer.writerow((row_id, row_id % 257, value, category, event_time, quantity))
            return rows

        with source.open("r", encoding="utf-8-sig", newline="") as input_handle:
            reader = csv.DictReader(input_handle)
            if reader.fieldnames is None:
                raise ValueError(f"Dataset has no header: {source}")
            fields = {name.strip().lower(): name for name in reader.fieldnames}
            aliases = {
                "id": ("id",),
                "value": ("value", "valor_numerico", "valor"),
                "category": ("category", "categoria"),
                "event_time": ("event_time", "date", "fecha"),
                "quantity": ("quantity", "valor_entero", "units"),
            }
            resolved: dict[str, str] = {}
            for target, candidates in aliases.items():
                field = next((fields[candidate] for candidate in candidates if candidate in fields), None)
                if field is None:
                    raise ValueError(
                        f"Dataset is missing {target!r}; supported headers: {', '.join(candidates)}"
                    )
                resolved[target] = field
            count = 0
            for row in reader:
                row_id = int(row[resolved["id"]])
                value = _canonical_value(row[resolved["value"]])
                if value:
                    value = format(float(value), ".17g")
                category = _canonical_value(row[resolved["category"]])
                event_time = _canonical_value(row[resolved["event_time"]])
                quantity = _canonical_value(row[resolved["quantity"]])
                writer.writerow((row_id, row_id % 257, value, category, event_time, quantity))
                count += 1
    return count


def _imports() -> tuple[Any, Any]:
    import pandas as pd
    import polars as pl

    return pd, pl


def _check_benchmark_versions(pd: Any, pl: Any) -> None:
    actual = {"pandas": pd.__version__, "polars": pl.__version__}
    mismatches = [
        f"{name} {actual[name]} (required {version})"
        for name, version in REQUIRED_VERSIONS.items()
        if actual[name] != version
    ]
    if mismatches:
        raise RuntimeError(
            "Refusing to produce 2027 performance results with non-pinned packages: "
            + ", ".join(mismatches)
        )


def _read_frame(engine: str, path: Path, pd: Any, pl: Any) -> Any:
    if engine == "pandas":
        return pd.read_csv(
            path,
            dtype={"category": "string", "event_time": "string"},
            keep_default_na=False,
            na_values=[""],
        )
    return pl.read_csv(
        path,
        schema_overrides={"category": pl.String, "event_time": pl.String},
        null_values="",
    )


def _write_frame(engine: str, frame: Any, path: Path, pd: Any, pl: Any) -> None:
    if engine == "pandas":
        frame.to_csv(path, index=False, na_rep="", float_format="%.17g", lineterminator="\n")
    else:
        frame.write_csv(path, null_value="", float_precision=17, line_terminator="\n")


def _operation(engine: str, name: str, frame: Any, path: Path, pd: Any, pl: Any) -> Any:
    if name == "csv_read":
        return _read_frame(engine, path, pd, pl)
    if name == "csv_write":
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as output:
            output_path = Path(output.name)
        try:
            _write_frame(engine, frame, output_path, pd, pl)
        finally:
            output_path.unlink(missing_ok=True)
        return None

    if engine == "pandas":
        if name == "join":
            dimension = pd.DataFrame(
                {
                    "join_key": range(257),
                    "join_label": [f"group-{key % 8}" for key in range(257)],
                }
            )
            return frame.merge(
                dimension,
                on="join_key",
                how="left",
                validate="many_to_one",
                sort=False,
            ).sort_values("id", kind="stable")
        if name == "filter_aggregate":
            selected = frame.loc[frame["value"] >= 0]
            return (
                selected.groupby("category", dropna=False, sort=True)
                .agg(total=("value", "sum"), count=("id", "size"))
                .reset_index()
            )
        if name == "sort":
            return frame.sort_values(
                ["value", "id"], ascending=[True, True], na_position="last", kind="stable"
            )
        if name == "pipeline":
            selected = frame.loc[frame["value"] >= 0]
            dimension = pd.DataFrame(
                {
                    "join_key": range(257),
                    "join_label": [f"group-{key % 8}" for key in range(257)],
                }
            )
            joined = selected.merge(
                dimension,
                on="join_key",
                how="left",
                validate="many_to_one",
                sort=False,
            )
            return (
                joined.groupby("category", dropna=False, sort=True)
                .agg(
                    total=("value", "sum"),
                    average=("value", "mean"),
                    count=("id", "size"),
                )
                .reset_index()
                .sort_values(
                    ["total", "category"],
                    ascending=[False, True],
                    na_position="last",
                    kind="stable",
                )
            )
    else:
        if name == "join":
            dimension = pl.DataFrame(
                {
                    "join_key": list(range(257)),
                    "join_label": [f"group-{key % 8}" for key in range(257)],
                }
            )
            return frame.join(
                dimension, on="join_key", how="left", validate="m:1"
            ).sort("id")
        if name == "filter_aggregate":
            return (
                frame.filter(pl.col("value") >= 0)
                .group_by("category")
                .agg(
                    pl.col("value").sum().alias("total"),
                    pl.len().alias("count"),
                )
                .sort("category", nulls_last=True)
            )
        if name == "sort":
            return frame.sort(["value", "id"], nulls_last=True, maintain_order=True)
        if name == "pipeline":
            dimension = pl.DataFrame(
                {
                    "join_key": list(range(257)),
                    "join_label": [f"group-{key % 8}" for key in range(257)],
                }
            )
            return (
                frame.filter(pl.col("value") >= 0)
                .join(dimension, on="join_key", how="left", validate="m:1")
                .group_by("category")
                .agg(
                    pl.col("value").sum().alias("total"),
                    pl.col("value").mean().alias("average"),
                    pl.len().alias("count"),
                )
                .sort(["total", "category"], descending=[True, False], nulls_last=True)
            )
    raise ValueError(f"Unsupported operation {name!r}")


def _validate_schema(engine: str, frame: Any, expected_rows: int, pd: Any, pl: Any) -> dict[str, Any]:
    if engine == "pandas":
        if tuple(frame.columns) != DATA_COLUMNS:
            raise AssertionError(f"pandas schema mismatch: {tuple(frame.columns)}")
        if not pd.api.types.is_integer_dtype(frame["id"].dtype):
            raise AssertionError(f"pandas id must be integer, got {frame['id'].dtype}")
        if not pd.api.types.is_integer_dtype(frame["join_key"].dtype):
            raise AssertionError(f"pandas join_key must be integer, got {frame['join_key'].dtype}")
        if not pd.api.types.is_float_dtype(frame["value"].dtype):
            raise AssertionError(f"pandas value must be float, got {frame['value'].dtype}")
        if not pd.api.types.is_integer_dtype(frame["quantity"].dtype):
            raise AssertionError(f"pandas quantity must be integer, got {frame['quantity'].dtype}")
        for column in ("category", "event_time"):
            if not pd.api.types.is_string_dtype(frame[column].dtype):
                raise AssertionError(f"pandas {column} must be string, got {frame[column].dtype}")
        nulls = {column: int(frame[column].isna().sum()) for column in DATA_COLUMNS}
        count = len(frame)
    else:
        if tuple(frame.columns) != DATA_COLUMNS:
            raise AssertionError(f"Polars schema mismatch: {tuple(frame.columns)}")
        schema = frame.schema
        if not schema["id"].is_integer() or not schema["join_key"].is_integer():
            raise AssertionError(f"Polars key columns must be integers: {schema}")
        if not schema["value"].is_float():
            raise AssertionError(f"Polars value must be float: {schema['value']}")
        if not schema["quantity"].is_integer():
            raise AssertionError(f"Polars quantity must be integer: {schema['quantity']}")
        for column in ("category", "event_time"):
            if schema[column] != pl.String:
                raise AssertionError(f"Polars {column} must be string: {schema[column]}")
        nulls = {column: int(frame[column].null_count()) for column in DATA_COLUMNS}
        count = frame.height
    if count != expected_rows:
        raise AssertionError(f"{engine} read {count} rows; expected {expected_rows}")
    return {"rows": count, "nulls": nulls}


def _same_cell(left: str, right: str, column: str) -> bool:
    if left.strip().lower() in NULLS or right.strip().lower() in NULLS:
        return left.strip().lower() in NULLS and right.strip().lower() in NULLS
    if column in FLOAT_COLUMNS:
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)
    return left == right


def _assert_csv_equivalent(first: Path, second: Path) -> int:
    with first.open("r", encoding="utf-8", newline="") as left_handle, second.open(
        "r", encoding="utf-8", newline=""
    ) as right_handle:
        left_reader = csv.reader(left_handle)
        right_reader = csv.reader(right_handle)
        left_header = next(left_reader)
        right_header = next(right_reader)
        if left_header != right_header:
            raise AssertionError(f"Output columns differ: {left_header} vs {right_header}")
        row_count = 0
        for row_count, (left, right) in enumerate(
            itertools.zip_longest(left_reader, right_reader, fillvalue=None), start=1
        ):
            if left is None or right is None or len(left) != len(right):
                raise AssertionError(f"Output row counts differ at row {row_count}")
            for column, left_value, right_value in zip(left_header, left, right):
                if not _same_cell(left_value, right_value, column):
                    raise AssertionError(
                        f"Output mismatch at row {row_count}, {column}: "
                        f"{left_value!r} != {right_value!r}"
                    )
    return row_count


def _r_command(
    script: str,
    operation: str,
    data_path: Path,
    output_path: Path,
    threads: int,
) -> list[str]:
    return [
        script,
        str(ROOT / "scripts" / "benchmark_2027.R"),
        "--dataset",
        str(data_path),
        "--operation",
        operation,
        "--threads",
        str(threads),
        "--output",
        str(output_path),
    ]


def _validate_r_equivalence(
    path: Path, directory: Path, pandas_outputs: dict[str, Path]
) -> dict[str, str]:
    rscript = shutil.which("Rscript")
    if not rscript:
        return {"status": "not run: Rscript is not installed or unavailable on PATH"}
    results: dict[str, str] = {}
    for operation in OPERATIONS:
        output = directory / f"r-{operation}.csv"
        completed = subprocess.run(
            _r_command(rscript, operation, path, output, 1),
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout)
        count = _assert_csv_equivalent(pandas_outputs[operation], output)
        results[operation] = (
            f"{count} rows; R {payload['r_version']}; "
            f"data.table {payload['data_table_version']}"
        )
    return results


def _validate_equivalence(path: Path, expected_rows: int, pd: Any, pl: Any) -> dict[str, Any]:
    frames = {engine: _read_frame(engine, path, pd, pl) for engine in ENGINES}
    schemas = {
        engine: _validate_schema(engine, frame, expected_rows, pd, pl)
        for engine, frame in frames.items()
    }
    if schemas["pandas"]["nulls"] != schemas["polars"]["nulls"]:
        raise AssertionError("Null counts differ between pandas and Polars")

    validated: list[str] = []
    pandas_outputs: dict[str, Path] = {}
    with tempfile.TemporaryDirectory(prefix="benchmark-validate-") as temp_dir:
        directory = Path(temp_dir)
        for operation in OPERATIONS:
            outputs: list[Path] = []
            for engine in ENGINES:
                frame = frames[engine]
                result = _operation(engine, operation, frame, path, pd, pl)
                if operation == "csv_write":
                    roundtrip = directory / f"{engine}-{operation}-roundtrip.csv"
                    _write_frame(engine, frame, roundtrip, pd, pl)
                    result = _read_frame(engine, roundtrip, pd, pl)
                if operation == "csv_read":
                    result = _read_frame(engine, path, pd, pl)
                if result is None:
                    raise AssertionError(f"{engine}/{operation} returned no result")
                normalized = directory / f"{engine}-{operation}.csv"
                _write_frame(engine, result, normalized, pd, pl)
                outputs.append(normalized)
                if engine == "pandas":
                    pandas_outputs[operation] = normalized
            count = _assert_csv_equivalent(outputs[0], outputs[1])
            validated.append(f"{operation}:{count}")
        r_validation = _validate_r_equivalence(path, directory, pandas_outputs)
    return {
        "schemas": schemas,
        "equivalent_outputs": validated,
        "R_data_table": r_validation,
    }


class _PeakRss:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.wait(SAMPLE_INTERVAL):
            try:
                self.peak = max(self.peak, self.process.memory_info().rss)
            except psutil.Error:
                return

    def __enter__(self) -> "_PeakRss":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def _measure(engine: str, operation: str, path: Path, pd: Any, pl: Any) -> tuple[float, float]:
    with _PeakRss() as sampler:
        frame = None if operation == "csv_read" else _read_frame(engine, path, pd, pl)
        start = time.perf_counter()
        result = _operation(engine, operation, frame, path, pd, pl)
        elapsed = time.perf_counter() - start
        del result, frame
    return elapsed, sampler.peak / (1024 * 1024)


def _measure_r(operation: str, path: Path, threads: int) -> tuple[float, float]:
    script = shutil.which("Rscript")
    if not script:
        raise RuntimeError("Rscript disappeared during the benchmark.")
    with tempfile.TemporaryDirectory(prefix="benchmark-r-") as temp_dir:
        output_path = Path(temp_dir) / "result.csv"
        process = subprocess.Popen(
            _r_command(script, operation, path, output_path, threads),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        rss_peak = 0
        try:
            child = psutil.Process(process.pid)
            while process.poll() is None:
                rss_peak = max(rss_peak, _process_tree_rss(child))
                time.sleep(SAMPLE_INTERVAL)
            stdout, stderr = process.communicate()
            rss_peak = max(rss_peak, _process_tree_rss(child))
        except Exception:
            process.kill()
            process.communicate()
            raise
        if process.returncode:
            raise RuntimeError(f"R benchmark failed: {stderr.strip()}")
        payload = json.loads(stdout)
        return float(payload["seconds"]), rss_peak / (1024 * 1024)


def _process_tree_rss(process: psutil.Process) -> int:
    try:
        processes = [process, *process.children(recursive=True)]
    except psutil.Error:
        processes = [process]
    rss = 0
    for child in processes:
        try:
            rss += child.memory_info().rss
        except psutil.Error:
            continue
    return rss


def _worker(path: Path, expected_rows: int, repeats: int, warmups: int, threads: int) -> dict[str, Any]:
    pd, pl = _imports()
    versions = {"python": platform.python_version(), "pandas": pd.__version__, "polars": pl.__version__}
    validation = _validate_equivalence(path, expected_rows, pd, pl)
    records: list[dict[str, Any]] = []
    engines = ENGINES + ((OPTIONAL_ENGINE,) if shutil.which("Rscript") else ())
    for warmup in range(warmups):
        for operation in OPERATIONS:
            start = warmup % len(engines)
            order = engines[start:] + engines[:start]
            for engine in order:
                if engine == OPTIONAL_ENGINE:
                    _measure_r(operation, path, threads)
                else:
                    _measure(engine, operation, path, pd, pl)
    for replicate in range(1, repeats + 1):
        start = (replicate - 1) % len(engines)
        order = engines[start:] + engines[:start]
        for operation in OPERATIONS:
            for engine in order:
                if engine == OPTIONAL_ENGINE:
                    seconds, rss_mb = _measure_r(operation, path, threads)
                else:
                    seconds, rss_mb = _measure(engine, operation, path, pd, pl)
                records.append(
                    {
                        "engine": engine,
                        "operation": operation,
                        "phase": "io" if operation.startswith("csv_") else "compute",
                        "threads": threads,
                        "replicate": replicate,
                        "seconds": seconds,
                        "rss_peak_mb": rss_mb,
                    }
                )
    return {"versions": versions, "validation": validation, "records": records}


def _check_resources(dataset_bytes: int) -> dict[str, Any]:
    memory = psutil.virtual_memory()
    required = max(768 * 1024 * 1024, dataset_bytes * 12)
    if memory.available < required:
        raise RuntimeError(
            f"Unsafe memory budget: {memory.available / 1024**3:.2f} GiB available, "
            f"{required / 1024**3:.2f} GiB estimated minimum."
        )
    watched = []
    for process in psutil.process_iter(("pid", "name")):
        try:
            if process.pid not in (0, os.getpid()):
                process.cpu_percent(None)
                watched.append(process)
        except psutil.Error:
            continue
    cpu_total = psutil.cpu_percent(interval=1.0)
    busy_processes = []
    for process in watched:
        try:
            if process.cpu_percent(None) >= 100:
                busy_processes.append(process.info.get("name") or str(process.pid))
        except psutil.Error:
            continue
    if cpu_total >= 85 or busy_processes:
        detail = ", ".join(busy_processes) or "system-wide CPU load"
        raise RuntimeError(
            f"Heavy concurrent load detected ({detail}; system CPU {cpu_total:.0f}%); "
            "refusing to benchmark."
        )
    return {
        "total_memory_gib": round(memory.total / 1024**3, 2),
        "available_memory_gib": round(memory.available / 1024**3, 2),
        "cpu_load_percent_at_start": cpu_total,
        "busy_processes_at_start": busy_processes,
        "logical_cpus": psutil.cpu_count() or 1,
        "cpu_model": platform.processor() or platform.machine(),
        "platform": platform.platform(),
    }


def _summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(
            (record["operation"], record["engine"], record["threads"]), []
        ).append(record)
    output = []
    for (operation, engine, threads), rows in sorted(grouped.items()):
        times = [row["seconds"] for row in rows]
        q1, _, q3 = statistics.quantiles(times, n=4, method="inclusive")
        output.append(
            {
                "operation": operation,
                "engine": engine,
                "threads": threads,
                "repeats": len(times),
                "median_seconds": statistics.median(times),
                "q1_seconds": q1,
                "q3_seconds": q3,
                "iqr_seconds": q3 - q1,
                "median_rss_peak_mb": statistics.median(row["rss_peak_mb"] for row in rows),
            }
        )
    return output


def _write_svg(summary: list[dict[str, Any]], destination: Path) -> None:
    width, panel_width, panel_height = 1120, 520, 118
    height = 100 + len(OPERATIONS) * panel_height
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f8fa"/>',
        '<text x="36" y="36" font-family="Arial,sans-serif" font-size="24" font-weight="700" fill="#182230">2027 DataFrame benchmark</text>',
        '<text x="36" y="60" font-family="Arial,sans-serif" font-size="13" fill="#526071">Median elapsed time; whiskers show Q1–Q3. Each panel has an independent scale.</text>',
    ]
    parts.extend(
        [
            '<rect x="790" y="23" width="13" height="13" rx="3" fill="#2563eb"/>',
            '<text x="810" y="34" font-family="Arial,sans-serif" font-size="13" fill="#344054">pandas</text>',
            '<rect x="880" y="23" width="13" height="13" rx="3" fill="#e87924"/>',
            '<text x="900" y="34" font-family="Arial,sans-serif" font-size="13" fill="#344054">Polars</text>',
            '<rect x="980" y="23" width="13" height="13" rx="3" fill="#20876f"/>',
            '<text x="1000" y="34" font-family="Arial,sans-serif" font-size="13" fill="#344054">R data.table</text>',
        ]
    )
    engines = ENGINES + (OPTIONAL_ENGINE,)
    for index, operation in enumerate(OPERATIONS):
        y0 = 76 + index * panel_height
        for column, threads in enumerate((1, THREADS_MULTI)):
            x0 = 36 + column * panel_width
            panel = [
                item
                for item in summary
                if item["operation"] == operation and item["threads"] == threads
            ]
            parts.append(f'<rect x="{x0}" y="{y0}" width="496" height="103" rx="9" fill="#ffffff" stroke="#d8dee8"/>')
            parts.append(f'<text x="{x0 + 16}" y="{y0 + 21}" font-family="Arial,sans-serif" font-size="14" font-weight="700" fill="#182230">{operation.replace("_", " ")} · {threads} thread{"s" if threads != 1 else ""}</text>')
            maximum = max((item["q3_seconds"] for item in panel), default=1.0) or 1.0
            x_start, x_end = x0 + 112, x0 + 320
            scale = (x_end - x_start) / maximum
            for engine_index, engine in enumerate(engines):
                thread_row = next((item for item in panel if item["engine"] == engine), None)
                if thread_row is None:
                    continue
                y = y0 + 44 + engine_index * 21
                bar_width = max(1.0, thread_row["median_seconds"] * scale)
                low = thread_row["q1_seconds"] * scale
                high = thread_row["q3_seconds"] * scale
                parts.extend(
                    [
                        f'<text x="{x0 + 12}" y="{y + 4}" font-family="Arial,sans-serif" font-size="11" fill="#344054">{engine}</text>',
                        f'<rect x="{x_start}" y="{y - 6}" width="{bar_width:.2f}" height="12" rx="4" fill="{ENGINE_COLORS[engine]}"/>',
                        f'<line x1="{x_start + low:.2f}" y1="{y}" x2="{x_start + high:.2f}" y2="{y}" stroke="#182230" stroke-width="2"/>',
                        f'<text x="{x_end + 8}" y="{y + 4}" font-family="Arial,sans-serif" font-size="10" fill="#344054">{thread_row["median_seconds"]:.4g}s · RSS {thread_row["median_rss_peak_mb"]:.0f} MB</text>',
                    ]
                )
    parts.append("</svg>")
    destination.write_text("\n".join(parts), encoding="utf-8")


def _action_log(output_dir: Path, lines: list[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "actions.log"
    with log_path.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(f"{dt.datetime.now(dt.timezone.utc).isoformat()} {line}\n")


def _run_cli(args: argparse.Namespace) -> int:
    source = Path(args.dataset).resolve() if args.dataset else ROOT / "data" / "sample_large.csv"
    if not args.synthetic_rows and not (args.smoke and not args.dataset) and not source.is_file():
        raise FileNotFoundError(f"Dataset does not exist: {source}")
    output_dir = Path(args.output).resolve() if args.output else ROOT / "results" / "2027"
    with tempfile.TemporaryDirectory(prefix="benchmark-2027-") as temp_dir:
        canonical = Path(temp_dir) / "dataset.csv"
        source_path = (
            None
            if args.synthetic_rows or (args.smoke and not args.dataset)
            else source
        )
        source_rows = args.synthetic_rows or (256 if args.smoke and not args.dataset else 0)
        if args.smoke:
            resource_info = {"mode": "smoke", "rows": source_rows or "repository dataset"}
        else:
            estimated_bytes = (
                source.stat().st_size if source_path is not None else source_rows * 80
            )
            resource_info = _check_resources(estimated_bytes)
        row_count = make_dataset(
            source_path,
            canonical,
            source_rows,
            args.seed,
        )
        if row_count < 2:
            raise ValueError("Benchmark dataset must contain at least two rows")
        if args.smoke and row_count > 2_000:
            raise ValueError("--smoke is limited to 2,000 rows")
        run_dir = output_dir
        hardware = resource_info
        if not args.smoke:
            run_dir = output_dir / dt.datetime.now().strftime("%Y%m%dT%H%M%S%f")
            run_dir.mkdir(parents=True, exist_ok=False)
        all_records: list[dict[str, Any]] = []
        validations: list[dict[str, Any]] = []
        for thread_count in (1, THREADS_MULTI):
            env = os.environ.copy()
            for key in (
                "POLARS_MAX_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                env[key] = str(thread_count)
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--dataset",
                str(canonical),
                "--rows",
                str(row_count),
                "--threads",
                str(thread_count),
                "--repeats",
                str(1 if args.smoke else args.repeats),
                "--warmups",
                str(0 if args.smoke else args.warmups),
            ]
            if not args.smoke:
                command.append("--strict-versions")
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                env=env,
            )
            if completed.returncode:
                raise RuntimeError(
                    f"Benchmark worker failed for {thread_count} thread(s): "
                    f"{completed.stderr.strip()}"
                )
            payload = json.loads(completed.stdout)
            validations.append(payload["validation"])
            all_records.extend(payload["records"])
            if args.smoke:
                continue
        if args.smoke:
            print(json.dumps({"status": "smoke passed", "rows": row_count, "validations": validations}))
            return 0

        summary = _summary(all_records)
        metadata = {
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "dataset": (f"synthetic(seed={args.seed})" if args.synthetic_rows else source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else "external CSV"),
            "rows": row_count,
            "dataset_bytes": canonical.stat().st_size,
            "null_policy": "CSV empty cells are null; filters exclude null values; group-by keeps null categories.",
            "float_validation": {"relative_tolerance": 1e-9, "absolute_tolerance": 1e-9},
            "repetitions": args.repeats,
            "warmups": args.warmups,
            "thread_counts": [1, THREADS_MULTI],
            "rss_sampling_interval_seconds": SAMPLE_INTERVAL,
            "hardware": hardware,
            "python": platform.python_version(),
            "pandas": _version("pandas"),
            "polars": _version("polars"),
            "R_data_table": {
                "status": (
                    "validated and benchmarked; CRAN data.table 1.18.6.1"
                    if shutil.which("Rscript")
                    else "not run: Rscript is not installed or unavailable on PATH"
                ),
                "official_version": "1.18.6.1",
            },
            "python_datatable": {
                "status": "optional, separate engine; not included in pandas/Polars comparison",
                "official_version": "1.1.0 (2023-12-01)",
            },
            "parquet": "omitted: no shared R Arrow environment was available to validate all engines.",
            "validation": validations,
            "summary": summary,
        }
        run_dir.mkdir(parents=True, exist_ok=True)
        raw_path = run_dir / "benchmark.csv"
        with raw_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=tuple(all_records[0]))
            writer.writeheader()
            writer.writerows(all_records)
        (run_dir / "benchmark.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        _write_svg(summary, run_dir / "benchmark.svg")
        _action_log(
            run_dir,
            [
                f"completed {row_count} rows; engines={','.join(sorted({row['engine'] for row in all_records}))}; repeats={args.repeats}; warmups={args.warmups}",
                "Python datatable kept separate and not run",
                f"resources {json.dumps(hardware, sort_keys=True)}",
            ],
        )
        print(
            json.dumps(
                {
                    "status": "benchmark complete",
                    "output": str(run_dir),
                    "rows": row_count,
                    "summary": summary,
                },
                indent=2,
            )
        )
    return 0


def _version(package: str) -> str:
    module = __import__(package)
    return str(module.__version__)


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="Existing repository CSV; defaults to data/sample_large.csv.")
    parser.add_argument("--synthetic-rows", type=int, help="Use a deterministic synthetic dataset.")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--output", help="Output directory (default: results/2027).")
    parser.add_argument("--smoke", action="store_true", help="Validate behavior on a small dataset only.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rows", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, choices=(1, THREADS_MULTI), help=argparse.SUPPRESS)
    parser.add_argument("--strict-versions", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if not all((args.dataset, args.rows, args.threads)):
            parser.error("Internal worker requires dataset, rows, and threads.")
        os.environ["POLARS_MAX_THREADS"] = str(args.threads)
        pd, pl = _imports()
        if args.strict_versions:
            _check_benchmark_versions(pd, pl)
        result = _worker(
            Path(args.dataset), args.rows, args.repeats, args.warmups, args.threads
        )
        print(json.dumps(result, separators=(",", ":")))
        return 0
    if args.repeats < 7:
        parser.error("--repeats must be at least 7.")
    if args.warmups < 1:
        parser.error("--warmups must be at least 1.")
    if args.synthetic_rows is not None and args.synthetic_rows < 2:
        parser.error("--synthetic-rows must be at least 2.")
    if args.smoke and (args.synthetic_rows or 256) > 2_000:
        parser.error("--smoke is limited to 2,000 rows.")
    if args.smoke and args.dataset and not args.synthetic_rows:
        parser.error("Smoke mode uses seeded synthetic data; omit --dataset.")
    return _run_cli(args)


if __name__ == "__main__":
    raise SystemExit(_main())
