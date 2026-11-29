"""SQLite result store for MINERVA experiments."""
from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import datetime, timezone

from . import config

DB_PATH = config.DB_PATH


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


@contextlib.contextmanager
def _db():
    """Transaction-scoped connection that also CLOSES the handle.

    Plain `with _db() as con:` commits/rolls back but never closes -
    on Windows the leftover handle keeps the file locked (tearDown
    errors in tests, unremovable db on exit).
    """
    con = connect()
    try:
        with con:
            yield con
    finally:
        con.close()


def init_db() -> None:
    with _db() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS probes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                data TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                model TEXT NOT NULL,
                data TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS metrics3 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                session TEXT NOT NULL,
                model TEXT NOT NULL,
                config TEXT NOT NULL,
                peak_rss_mb REAL,
                vmhwm_mb REAL,
                vmpeak_mb REAL,
                ttft_s REAL,
                prefill_ms REAL,
                decode_ms REAL,
                tps REAL,
                load_s REAL,
                avail_before_mb REAL,
                avail_after_mb REAL,
                errors INTEGER DEFAULT 0,
                restarts INTEGER DEFAULT 0,
                quality REAL,
                predicted_mb REAL,
                actual_mb REAL,
                engine TEXT DEFAULT 'llama-server',
                cores INTEGER DEFAULT 0,
                freq_mhz REAL DEFAULT 0,
                thermal_status TEXT DEFAULT '',
                efficiency TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                session TEXT NOT NULL,
                level TEXT NOT NULL,
                message TEXT NOT NULL,
                config TEXT
            );
            CREATE TABLE IF NOT EXISTS validation (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                section TEXT NOT NULL,
                label TEXT NOT NULL,
                model TEXT NOT NULL,
                config TEXT NOT NULL,
                metrics TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS query_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                query_hash TEXT NOT NULL,
                task_type TEXT NOT NULL,
                complexity REAL NOT NULL,
                context_tokens INTEGER NOT NULL,
                requirements TEXT NOT NULL,
                analysis TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS routing_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                query_hash TEXT NOT NULL,
                selected_model TEXT NOT NULL,
                engine TEXT NOT NULL,
                score REAL NOT NULL,
                reasons TEXT NOT NULL,
                alternatives TEXT NOT NULL,
                fallback_used INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS task_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                query_hash TEXT NOT NULL,
                task_type TEXT NOT NULL,
                model TEXT NOT NULL,
                engine TEXT NOT NULL,
                stage TEXT NOT NULL,
                score REAL,
                score_kind TEXT NOT NULL,
                latency_s REAL,
                rss_mb REAL,
                tps REAL,
                answer TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS routing_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                name TEXT NOT NULL,
                policy TEXT NOT NULL,
                offline_eval TEXT NOT NULL,
                active INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lifecycle_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                model TEXT NOT NULL,
                from_state TEXT NOT NULL,
                to_state TEXT NOT NULL,
                reason TEXT NOT NULL,
                detail TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                model TEXT NOT NULL,
                engine TEXT NOT NULL,
                action TEXT NOT NULL,
                load_s REAL,
                rss_mb REAL,
                tps REAL,
                quality REAL
            );
            CREATE TABLE IF NOT EXISTS memory_schedule (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                plan TEXT NOT NULL,
                decision TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_registry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                path TEXT NOT NULL,
                format TEXT NOT NULL,
                architecture TEXT,
                quant TEXT,
                size_mb REAL,
                params_b REAL,
                kv_heads INTEGER,
                head_dim INTEGER,
                context_length INTEGER,
                engines TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS hardware_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                device TEXT NOT NULL,
                arch TEXT NOT NULL,
                cores INTEGER NOT NULL,
                online TEXT NOT NULL,
                features TEXT NOT NULL,
                clusters TEXT NOT NULL,
                frequencies TEXT NOT NULL,
                accelerators TEXT NOT NULL,
                capabilities TEXT NOT NULL,
                limits TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS thermal_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                source TEXT NOT NULL,
                temp_c REAL,
                status TEXT NOT NULL,
                throttling INTEGER NOT NULL,
                detail TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runtime_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                device TEXT NOT NULL,
                model TEXT NOT NULL,
                engine TEXT NOT NULL,
                config TEXT NOT NULL,
                metrics TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS engines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                name TEXT NOT NULL,
                version TEXT,
                detected INTEGER NOT NULL,
                capabilities TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cross_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                engine TEXT NOT NULL,
                model TEXT NOT NULL,
                config TEXT NOT NULL,
                metrics TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                label TEXT NOT NULL,
                engine TEXT NOT NULL,
                model TEXT NOT NULL,
                quant TEXT,
                config TEXT NOT NULL,
                prompt TEXT NOT NULL,
                answer TEXT,
                prompt_tps REAL,
                gen_tps REAL,
                peak_rss_mb REAL,
                peak_hwm_mb REAL,
                min_available_mb REAL,
                elapsed_s REAL,
                returncode INTEGER,
                ok INTEGER,
                rlimit_as_mb INTEGER,
                quality REAL
            );
            """
        )
        # One-time migration: heuristic scores recorded before 7.0 were
        # computed against unrelated prompts and must not train routing.
        with _db() as con:
            version = con.execute("PRAGMA user_version").fetchone()[0]
            if version < 7:
                con.execute(
                    "UPDATE task_results SET score=NULL, "
                    "score_kind='invalidated' WHERE score_kind='heuristic'"
                )
                con.execute("PRAGMA user_version=7")
        # Backward-compatible additive migrations (4.0).
        with _db() as con:
            for table in ("runs", "metrics3"):
                cols = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
                if "engine" not in cols:
                    con.execute(
                        f"ALTER TABLE {table} ADD COLUMN engine TEXT "
                        "DEFAULT 'llama-server'"
                    )
                for col, decl in (("cores", "INTEGER DEFAULT 0"),
                                  ("freq_mhz", "REAL DEFAULT 0"),
                                  ("thermal_status", "TEXT DEFAULT ''"),
                                  ("efficiency", "TEXT DEFAULT ''")):
                    if col not in cols:
                        con.execute(
                            f"ALTER TABLE {table} ADD COLUMN {col} {decl}"
                        )


def save_query_metrics(query_hash: str, analysis: dict) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            """INSERT INTO query_metrics
               (ts, query_hash, task_type, complexity, context_tokens,
                requirements, analysis) VALUES (?,?,?,?,?,?,?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             query_hash, analysis.get("task_type", "general"),
             float(analysis.get("complexity", 0.0)),
             int(analysis.get("context_tokens", 0)),
             json.dumps(analysis.get("requirements", {}), ensure_ascii=False),
             json.dumps(analysis, ensure_ascii=False)),
        )
        return cur.lastrowid


def save_routing(query_hash: str, selected_model: str, engine: str,
                 score: float, reasons: dict, alternatives: list,
                 fallback_used: bool = False) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            """INSERT INTO routing_decisions
               (ts, query_hash, selected_model, engine, score, reasons,
                alternatives, fallback_used) VALUES (?,?,?,?,?,?,?,?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             query_hash, selected_model, engine, float(score),
             json.dumps(reasons, ensure_ascii=False),
             json.dumps(alternatives, ensure_ascii=False),
             int(bool(fallback_used))),
        )
        return cur.lastrowid


def save_task_result(query_hash: str, task_type: str, model: str,
                     engine: str, stage: str, score: float | None,
                     score_kind: str, latency_s: float | None,
                     rss_mb: float | None, tps: float | None,
                     answer: str) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            """INSERT INTO task_results
               (ts, query_hash, task_type, model, engine, stage, score,
                score_kind, latency_s, rss_mb, tps, answer)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             query_hash, task_type, model, engine, stage, score, score_kind,
             latency_s, rss_mb, tps, answer[:2000]),
        )
        return cur.lastrowid


def save_routing_profile(name: str, policy: dict,
                         offline_eval: dict, active: bool = False) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            """INSERT INTO routing_profiles
               (ts, name, policy, offline_eval, active) VALUES (?,?,?,?,?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             name, json.dumps(policy, ensure_ascii=False),
             json.dumps(offline_eval, ensure_ascii=False), int(bool(active))),
        )
        return cur.lastrowid


def save_lifecycle(model: str, from_state: str, to_state: str,
                   reason: str, detail: dict | None = None) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            "INSERT INTO lifecycle_events(ts, model, from_state, to_state, "
            "reason, detail) VALUES (?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             model, from_state, to_state, reason,
             json.dumps(detail or {}, ensure_ascii=False)),
        )
        return cur.lastrowid


def save_usage(model: str, engine: str, action: str,
               load_s: float | None = None, rss_mb: float | None = None,
               tps: float | None = None, quality: float | None = None) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            "INSERT INTO model_usage(ts, model, engine, action, load_s, "
            "rss_mb, tps, quality) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             model, engine, action, load_s, rss_mb, tps, quality),
        )
        return cur.lastrowid


def save_schedule(plan: dict, decision: dict) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            "INSERT INTO memory_schedule(ts, plan, decision) VALUES (?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             json.dumps(plan, ensure_ascii=False),
             json.dumps(decision, ensure_ascii=False)),
        )
        return cur.lastrowid


def save_model_registry(desc: dict) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            """INSERT INTO model_registry
               (ts, path, format, architecture, quant, size_mb, params_b,
                kv_heads, head_dim, context_length, engines)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             desc["path"], desc.get("format", "unknown"),
             desc.get("architecture"), desc.get("quant"),
             desc.get("size_mb"), desc.get("params_b"),
             desc.get("kv_heads"), desc.get("head_dim"),
             desc.get("context_length"),
             json.dumps(desc.get("compatible_engines", []))),
        )
        return cur.lastrowid


def save_hardware_profile(data: dict) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            """INSERT INTO hardware_profiles
               (ts, device, arch, cores, online, features, clusters,
                frequencies, accelerators, capabilities, limits)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (data.get("timestamp", ""), data.get("device", ""),
             data.get("arch", ""), int(data.get("cores", 0)),
             json.dumps(data.get("online", [])),
             json.dumps(data.get("features", []), ensure_ascii=False),
             json.dumps(data.get("clusters", {}), ensure_ascii=False),
             json.dumps(data.get("frequencies", {}), ensure_ascii=False),
             json.dumps(data.get("accelerators", {}), ensure_ascii=False),
             json.dumps(data.get("capabilities", {}), ensure_ascii=False),
             json.dumps(data.get("limits", []), ensure_ascii=False)),
        )
        return cur.lastrowid


def save_thermal(data: dict) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            """INSERT INTO thermal_metrics
               (ts, source, temp_c, status, throttling, detail)
               VALUES (?,?,?,?,?,?)""",
            (data.get("timestamp", ""), data.get("source", "unknown"),
             data.get("temp_c"), data.get("status", "unknown"),
             int(bool(data.get("throttling"))),
             json.dumps(data.get("detail", {}), ensure_ascii=False)),
        )
        return cur.lastrowid


def save_runtime_profile(device: str, model: str, engine: str,
                         config: dict, metrics: dict) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            """INSERT INTO runtime_profiles
               (ts, device, model, engine, config, metrics)
               VALUES (?,?,?,?,?,?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             device, model, engine,
             json.dumps(config, ensure_ascii=False),
             json.dumps(metrics, ensure_ascii=False)),
        )
        return cur.lastrowid


def save_engine(name: str, version: str, detected: bool,
                capabilities: dict) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            "INSERT INTO engines(ts, name, version, detected, capabilities) "
            "VALUES (?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             name, version, int(bool(detected)),
             json.dumps(capabilities, ensure_ascii=False)),
        )
        return cur.lastrowid


def save_cross_run(engine: str, model: str, config: dict,
                   metrics: dict) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            "INSERT INTO cross_runs(ts, engine, model, config, metrics) "
            "VALUES (?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             engine, model, json.dumps(config, ensure_ascii=False),
             json.dumps(metrics, ensure_ascii=False)),
        )
        return cur.lastrowid


def save_probe(data: dict) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            "INSERT INTO probes(ts, data) VALUES (?, ?)",
            (data.get("timestamp", ""), json.dumps(data, ensure_ascii=False)),
        )
        return cur.lastrowid


def save_plan(data: dict) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            "INSERT INTO plans(ts, model, data) VALUES (?, ?, ?)",
            (data.get("timestamp", ""), data.get("model", ""),
             json.dumps(data, ensure_ascii=False)),
        )
        return cur.lastrowid


def save_run(data: dict, quality: float | None = None,
             hardware: dict | None = None) -> int:
    if hardware is None:
        try:
            from . import hardware as hwmod
            snap = hwmod.snapshot()
            freq = snap.get("freq_mean_mhz") or 0
            hardware = {
                "cores": snap.get("core_count") or 0,
                "freq_mhz": freq if isinstance(freq, (int, float)) else 0,
                "thermal_status": "",  # not measured; do not invent "normal"
            }
        except Exception:
            hardware = {}
    init_db()
    with _db() as con:
        cur = con.execute(
            """INSERT INTO runs
               (ts, label, engine, model, quant, config, prompt, answer,
                prompt_tps, gen_tps, peak_rss_mb, peak_hwm_mb, min_available_mb,
                elapsed_s, returncode, ok, rlimit_as_mb, quality,
                cores, freq_mhz, thermal_status)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                data.get("timestamp", ""), data.get("label", ""),
                data.get("engine", ""), data.get("model", ""),
                data.get("quant", ""),
                json.dumps(data.get("config", {}), ensure_ascii=False),
                data.get("prompt", ""), data.get("answer", ""),
                data.get("prompt_tps"), data.get("gen_tps"),
                data.get("peak_rss_mb"), data.get("peak_hwm_mb"),
                data.get("min_available_mb"), data.get("elapsed_s"),
                data.get("returncode"), int(bool(data.get("ok"))),
                data.get("rlimit_as_mb"), quality,
                (hardware or {}).get("cores", 0),
                (hardware or {}).get("freq_mhz", 0),
                (hardware or {}).get("thermal_status", ""),
            ),
        )
        return cur.lastrowid


def save_metrics3(session: str, model: str, config: dict, metrics: dict,
                  engine: str = "llama-server",
                  hardware: dict | None = None) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            """INSERT INTO metrics3
               (ts, session, model, config, peak_rss_mb, vmhwm_mb, vmpeak_mb,
                ttft_s, prefill_ms, decode_ms, tps, load_s, avail_before_mb,
                avail_after_mb, errors, restarts, quality, predicted_mb, actual_mb,
                 engine, cores, freq_mhz, thermal_status, efficiency)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             session, model, json.dumps(config, ensure_ascii=False),
             metrics.get("peak_rss_mb"), metrics.get("vmhwm_mb"),
             metrics.get("vmpeak_mb"), metrics.get("ttft_s"),
             metrics.get("prefill_ms"), metrics.get("decode_ms"),
             metrics.get("tps"), metrics.get("load_s"),
             metrics.get("avail_before_mb"), metrics.get("avail_after_mb"),
             int(bool(metrics.get("errors"))), int(metrics.get("restarts") or 0),
             metrics.get("quality"), metrics.get("predicted_mb"),
             metrics.get("actual_mb"), engine,
              (hardware or {}).get("cores", 0),
              (hardware or {}).get("freq_mhz", 0),
              (hardware or {}).get("thermal_status", ""),
              json.dumps((hardware or {}).get("efficiency", {}),
                         ensure_ascii=False)),
        )
        return cur.lastrowid


def save_event(session: str, level: str, message: str,
               config: dict | None = None) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            "INSERT INTO events(ts, session, level, message, config) "
            "VALUES (?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             session, level, message,
             json.dumps(config or {}, ensure_ascii=False)),
        )
        return cur.lastrowid


def save_validation(section: str, label: str, model: str, config: dict,
                    metrics: dict) -> int:
    init_db()
    with _db() as con:
        cur = con.execute(
            """INSERT INTO validation(ts, section, label, model, config, metrics)
               VALUES (?,?,?,?,?,?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             section, label, model,
             json.dumps(config, ensure_ascii=False),
             json.dumps(metrics, ensure_ascii=False)),
        )
        return cur.lastrowid


def query(sql: str, params: tuple = ()) -> list[dict]:
    init_db()
    con = connect()
    try:
        return [dict(row) for row in con.execute(sql, params).fetchall()]
    finally:
        con.close()


def latest_summary(limit: int = 30) -> list[dict]:
    return query(
        """SELECT id, ts, label, engine, quant, prompt_tps, gen_tps,
                  peak_rss_mb, elapsed_s, ok, quality
           FROM runs ORDER BY id DESC LIMIT ?""",
        (limit,),
    )
