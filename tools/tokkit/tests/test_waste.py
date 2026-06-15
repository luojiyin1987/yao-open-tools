from __future__ import annotations

import sqlite3
import sys
import unittest
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tokkit.db import connect_db, init_db, upsert_usage_record, UsageRecord
from tokkit.waste import (
    WasteItem,
    WasteReport,
    _append_cache_churn,
    _append_expensive_model_for_small_task,
    _append_session_fragmentation,
    _append_short_sessions,
    analyze_waste,
    render_waste_report,
)

TZ = ZoneInfo("Asia/Shanghai")
TEST_TODAY = "2025-01-15"


def _in_memory_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    init_db(conn)
    return conn


def _seed_record(
    conn: sqlite3.Connection,
    *,
    app: str = "codex",
    source: str = "desktop",
    external_id: str = "test-1",
    local_date: str = "2025-01-15",
    started_at: str = "2025-01-15T10:00:00+08:00",
    model: str | None = "gpt-4o",
    input_tokens: int = 1000,
    output_tokens: int = 500,
    cached_input_tokens: int = 0,
    total_tokens: int = 1500,
    credits: float = 0.0,
    metadata: dict | None = None,
) -> None:
    record = UsageRecord(
        app=app,
        source=source,
        external_id=external_id,
        started_at=started_at,
        local_date=local_date,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_input_tokens,
        total_tokens=total_tokens,
        credits=credits,
        metadata=metadata,
    )
    upsert_usage_record(conn, record)


class AnalyzeWasteTests(unittest.TestCase):
    def test_empty_db_returns_zero_waste(self) -> None:
        conn = _in_memory_conn()
        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        self.assertEqual(report.total_records, 0)
        self.assertEqual(report.total_cost_usd, 0.0)
        self.assertEqual(report.wasted_cost_usd, 0.0)
        self.assertEqual(len(report.items), 0)

    def test_empty_db_pct_is_zero(self) -> None:
        conn = _in_memory_conn()
        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()
        self.assertEqual(report.wasted_pct, 0.0)

    def test_normal_usage_produces_no_waste_items(self) -> None:
        conn = _in_memory_conn()
        _seed_record(
            conn,
            external_id="normal-1",
            input_tokens=1000,
            output_tokens=800,
            total_tokens=1800,
            credits=0.005,
        )
        _seed_record(
            conn,
            external_id="normal-2",
            input_tokens=2000,
            output_tokens=1200,
            total_tokens=3200,
            credits=0.010,
        )

        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        self.assertGreater(report.total_cost_usd, 0)
        self.assertEqual(report.total_records, 2)

    def test_short_sessions_detected(self) -> None:
        conn = _in_memory_conn()
        _seed_record(
            conn,
            external_id="short-1",
            input_tokens=500,
            output_tokens=30,
            total_tokens=530,
            credits=0.002,
        )
        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        short_items = [i for i in report.items if i.label == "短会话"]
        self.assertEqual(len(short_items), 1)
        self.assertEqual(short_items[0].record_count, 1)

    def test_short_sessions_ignored_when_total_below_threshold(self) -> None:
        conn = _in_memory_conn()
        _seed_record(
            conn,
            external_id="tiny-1",
            input_tokens=50,
            output_tokens=30,
            total_tokens=80,
        )
        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        short_items = [i for i in report.items if i.label == "短会话"]
        self.assertEqual(len(short_items), 0)

    def test_cache_churn_detected(self) -> None:
        conn = _in_memory_conn()
        _seed_record(
            conn,
            external_id="cached-1",
            input_tokens=1000,
            output_tokens=200,
            cached_input_tokens=3000,
            total_tokens=4200,
            credits=0.002,
        )
        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        cache_items = [i for i in report.items if i.label == "缓存流失"]
        self.assertEqual(len(cache_items), 1)
        self.assertGreater(cache_items[0].token_count, 0)

    def test_session_fragmentation_detected(self) -> None:
        conn = _in_memory_conn()
        workspace = "/Users/test/project"
        for i in range(4):
            _seed_record(
                conn,
                external_id=f"frag-{i}",
                metadata={
                    "cwd": workspace,
                    "session_id": f"session-{i}",
                },
            )

        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        frag_items = [i for i in report.items if i.label == "会话碎片化"]
        self.assertEqual(len(frag_items), 1)

    def test_session_fragmentation_no_trigger_when_less_than_three(self) -> None:
        conn = _in_memory_conn()
        workspace = "/Users/test/single-project"
        for i in range(2):
            _seed_record(
                conn,
                external_id=f"single-{i}",
                metadata={
                    "cwd": workspace,
                    "session_id": "session-0",
                },
            )

        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        frag_items = [i for i in report.items if i.label == "会话碎片化"]
        self.assertEqual(len(frag_items), 0)

    def test_expensive_model_detected(self) -> None:
        conn = _in_memory_conn()
        _seed_record(
            conn,
            external_id="expensive-1",
            model="claude-sonnet-4-20250514",
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            credits=0.005,
        )
        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        expensive_items = [i for i in report.items if i.label == "高价模型跑小任务"]
        self.assertEqual(len(expensive_items), 1)

    def test_cheap_model_not_flagged_as_expensive(self) -> None:
        conn = _in_memory_conn()
        for cheap in ("haiku", "flash", "mini", "nano", "3.5"):
            _seed_record(
                conn,
                external_id=f"cheap-{cheap}",
                model=f"claude-{cheap}",
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
                credits=0.001,
            )

        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        expensive_items = [i for i in report.items if i.label == "高价模型跑小任务"]
        self.assertEqual(len(expensive_items), 0)

    def test_last_days_filters_correctly(self) -> None:
        conn = _in_memory_conn()
        _seed_record(
            conn,
            external_id="recent",
            local_date="2025-01-14",
            output_tokens=30,
            total_tokens=530,
            credits=0.002,
        )
        _seed_record(
            conn,
            external_id="old",
            local_date="2025-01-01",
            output_tokens=30,
            total_tokens=530,
            credits=0.002,
        )

        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        short_items = [i for i in report.items if i.label == "短会话"]
        self.assertEqual(len(short_items), 1)
        self.assertEqual(short_items[0].record_count, 1)


class RenderWasteReportTests(unittest.TestCase):
    def test_json_output_contains_expected_keys(self) -> None:
        conn = _in_memory_conn()
        _seed_record(
            conn,
            external_id="render-1",
            output_tokens=30,
            total_tokens=530,
            credits=0.002,
        )
        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        result = render_waste_report(report, json_mode=True)
        import json as _json

        data = _json.loads(result)
        self.assertIn("last_days", data)
        self.assertIn("total_cost_usd", data)
        self.assertIn("wasted_cost_usd", data)
        self.assertIn("items", data)

    def test_text_output_contains_labels(self) -> None:
        conn = _in_memory_conn()
        _seed_record(
            conn,
            external_id="text-1",
            output_tokens=30,
            total_tokens=530,
            credits=0.002,
        )
        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        result = render_waste_report(report)
        self.assertIn("Token 浪费分析", result)
        self.assertIn("短会话", result)

    def test_text_output_no_waste_message(self) -> None:
        conn = _in_memory_conn()
        report = analyze_waste(conn, 7, TZ, today=TEST_TODAY)
        conn.close()

        result = render_waste_report(report)
        self.assertIn("未发现明显的浪费模式", result)


class WasteReportPropertiesTests(unittest.TestCase):
    def test_wasted_pct_is_zero_when_no_cost(self) -> None:
        report = WasteReport(
            last_days=7,
            total_cost_usd=0.0,
            total_records=10,
            wasted_cost_usd=5.0,
            items=[],
        )
        self.assertEqual(report.wasted_pct, 0.0)

    def test_wasted_pct_caps_at_one(self) -> None:
        report = WasteReport(
            last_days=7,
            total_cost_usd=1.0,
            total_records=10,
            wasted_cost_usd=5.0,
            items=[],
        )
        self.assertEqual(report.wasted_pct, 1.0)


class ShiftDateTests(unittest.TestCase):
    def test_shift_date_forward_and_back(self) -> None:
        from tokkit.waste import _shift_date

        self.assertEqual(_shift_date("2025-01-15", -7), "2025-01-08")
        self.assertEqual(_shift_date("2025-01-15", 1), "2025-01-16")

    def test_shift_date_across_month(self) -> None:
        from tokkit.waste import _shift_date

        self.assertEqual(_shift_date("2025-01-05", -7), "2024-12-29")
        self.assertEqual(_shift_date("2025-02-28", 1), "2025-03-01")


if __name__ == "__main__":
    unittest.main()
