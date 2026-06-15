from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from .pricing import estimate_cost_usd, resolve_price_book
from .utils import format_float, format_int, today_string


@dataclass(frozen=True)
class WasteItem:
    label: str
    description: str
    record_count: int
    token_count: int
    cost_usd: float
    suggestion: str


@dataclass(frozen=True)
class WasteReport:
    last_days: int
    total_cost_usd: float
    total_records: int
    wasted_cost_usd: float
    items: list[WasteItem]

    @property
    def wasted_pct(self) -> float:
        if self.total_cost_usd <= 0:
            return 0.0
        return min(self.wasted_cost_usd / self.total_cost_usd, 1.0)


_SHORT_OUTPUT_THRESHOLD = 100
_MIN_TOTAL_FOR_SHORT = 200
_CHEAP_MODEL_PATTERNS = (
    "haiku",
    "flash",
    "mini",
    "nano",
    "3.5",
)


def analyze_waste(conn: sqlite3.Connection, last_days: int, tz, *, today: str | None = None) -> WasteReport:
    pricing = resolve_price_book()
    today_date = today if today else today_string(tz)
    start_date = _shift_date(today_date, -last_days)

    total_row = conn.execute(
        """
        SELECT
            COALESCE(SUM(total_tokens), 0) AS total_tokens,
            COALESCE(SUM(credits), 0.0) AS credits,
            COUNT(*) AS records
        FROM usage_records
        WHERE local_date >= ?
          AND local_date <= ?
        """,
        (start_date, today_date),
    ).fetchone()
    total_tokens = int(total_row["total_tokens"])
    total_credits = float(total_row["credits"])
    total_records = int(total_row["records"])
    total_cost = _estimated_total_cost(conn, start_date, today_date, pricing, total_credits)

    items: list[WasteItem] = []

    _append_short_sessions(conn, start_date, today_date, pricing, items)
    _append_cache_churn(conn, start_date, today_date, pricing, items)
    _append_session_fragmentation(conn, start_date, today_date, pricing, items)
    _append_expensive_model_for_small_task(conn, start_date, today_date, pricing, items)

    wasted_cost = sum(item.cost_usd for item in items)

    return WasteReport(
        last_days=last_days,
        total_cost_usd=total_cost,
        total_records=total_records,
        wasted_cost_usd=wasted_cost,
        items=items,
    )


def _append_short_sessions(
    conn: sqlite3.Connection,
    start_date: str,
    end_date: str,
    pricing,
    items: list[WasteItem],
) -> None:
    rows = conn.execute(
        """
        SELECT
            app,
            source,
            COALESCE(input_tokens, 0) AS input_tokens,
            COALESCE(output_tokens, 0) AS output_tokens,
            COALESCE(total_tokens, 0) AS total_tokens,
            COALESCE(credits, 0.0) AS credits,
            model,
            category
        FROM usage_records
        WHERE local_date >= ?
          AND local_date <= ?
          AND output_tokens IS NOT NULL
          AND output_tokens < ?
          AND total_tokens >= ?
        """,
        (start_date, end_date, _SHORT_OUTPUT_THRESHOLD, _MIN_TOTAL_FOR_SHORT),
    ).fetchall()

    if not rows:
        return

    record_count = len(rows)
    token_count = sum(int(r["total_tokens"]) for r in rows)
    credits = sum(float(r["credits"]) for r in rows)
    cost = _cost_for_rows(rows, "total_tokens", pricing, credits)

    by_app: dict[str, int] = {}
    for r in rows:
        app = r["app"]
        by_app[app] = by_app.get(app, 0) + 1

    top_apps = sorted(by_app.items(), key=lambda x: -x[1])[:3]
    app_detail = ", ".join(f"{a}({c})" for a, c in top_apps)

    items.append(
        WasteItem(
            label="短会话",
            description=f"低输出（<{_SHORT_OUTPUT_THRESHOLD} tokens）的高消耗请求 ({record_count} 次)",
            record_count=record_count,
            token_count=token_count,
            cost_usd=cost,
            suggestion=f"影响最多的客户端: {app_detail}。尝试在同一个会话中继续追问，而不是开新对话。",
        )
    )


def _append_cache_churn(
    conn: sqlite3.Connection,
    start_date: str,
    end_date: str,
    pricing,
    items: list[WasteItem],
) -> None:
    rows = conn.execute(
        """
        SELECT
            app,
            COALESCE(cached_input_tokens, 0) AS cached_tokens,
            COALESCE(total_tokens, 0) AS total_tokens,
            COALESCE(credits, 0.0) AS credits,
            model
        FROM usage_records
        WHERE local_date >= ?
          AND local_date <= ?
          AND cached_input_tokens > 0
        """,
        (start_date, end_date),
    ).fetchall()

    if not rows:
        return

    record_count = len(rows)
    cached_total = sum(int(r["cached_tokens"]) for r in rows)
    all_total = sum(int(r["total_tokens"]) for r in rows)
    credits = sum(float(r["credits"]) for r in rows)
    cost = _cost_for_rows(rows, "total_tokens", pricing, credits)
    cached_cost = cost * (cached_total / max(all_total, 1))

    items.append(
        WasteItem(
            label="缓存流失",
            description=f"重新发送的缓存 tokens（{format_int(cached_total)} tokens / {record_count} 次）",
            record_count=record_count,
            token_count=cached_total,
            cost_usd=cached_cost,
            suggestion="检查 Claude Code / Codex 的上下文管理设置，减少完整上下文刷新频率。",
        )
    )


def _append_session_fragmentation(
    conn: sqlite3.Connection,
    start_date: str,
    end_date: str,
    pricing,
    items: list[WasteItem],
) -> None:
    rows = conn.execute(
        """
        WITH workspace_sessions AS (
            SELECT
                json_extract(metadata_json, '$.cwd') AS cwd,
                json_extract(metadata_json, '$.session_id') AS session_id,
                app,
                COALESCE(total_tokens, 0) AS total_tokens,
                COALESCE(credits, 0.0) AS credits,
                local_date,
                model
            FROM usage_records
            WHERE local_date >= ?
              AND local_date <= ?
              AND json_extract(metadata_json, '$.cwd') IS NOT NULL
              AND json_extract(metadata_json, '$.cwd') != ''
        ),
        fragmented AS (
            SELECT
                cwd,
                app,
                local_date,
                MAX(model) AS model,
                COUNT(DISTINCT COALESCE(session_id, 'unknown')) AS session_count,
                SUM(total_tokens) AS day_tokens,
                SUM(credits) AS day_credits
            FROM workspace_sessions
            GROUP BY cwd, app, local_date
            HAVING session_count >= 3
        )
        SELECT
            cwd,
            app,
            model,
            SUM(day_tokens) AS total_tokens,
            SUM(day_credits) AS total_credits,
            SUM(session_count) AS total_sessions,
            COUNT(DISTINCT local_date) AS affected_days
        FROM fragmented
        GROUP BY cwd, app
        ORDER BY total_tokens DESC
        LIMIT 20
        """,
        (start_date, end_date),
    ).fetchall()

    if not rows:
        return

    record_count = sum(int(r["total_sessions"]) for r in rows)
    token_count = sum(int(r["total_tokens"]) for r in rows)
    credits = sum(float(r["total_credits"]) for r in rows)
    cost = _cost_for_rows(rows, "total_tokens", pricing, credits)

    wasted_cost = cost * 0.15

    items.append(
        WasteItem(
            label="会话碎片化",
            description=f"同一工作区/天内频繁开启新会话（{len(rows)} 个工作区，{record_count} 个会话）",
            record_count=record_count,
            token_count=token_count,
            cost_usd=wasted_cost,
            suggestion="对同一项目尽量在同一个会话中连续工作，每次新会话需要重新加载完整上下文。",
        )
    )


def _append_expensive_model_for_small_task(
    conn: sqlite3.Connection,
    start_date: str,
    end_date: str,
    pricing,
    items: list[WasteItem],
) -> None:
    not_like_clauses = " AND ".join(
        "LOWER(model) NOT LIKE '%' || ? || '%'"
        for _ in _CHEAP_MODEL_PATTERNS
    )
    rows = conn.execute(
        f"""
        SELECT
            app,
            model,
            COALESCE(total_tokens, 0) AS total_tokens,
            COALESCE(credits, 0.0) AS credits
        FROM usage_records
        WHERE local_date >= ?
          AND local_date <= ?
          AND model IS NOT NULL
          AND model != ''
          AND total_tokens > 0
          AND total_tokens < 500
          AND ({not_like_clauses})
        """,
        (start_date, end_date, *_CHEAP_MODEL_PATTERNS),
    ).fetchall()

    if not rows:
        return

    record_count = len(rows)
    token_count = sum(int(r["total_tokens"]) for r in rows)
    credits = sum(float(r["credits"]) for r in rows)
    cost = _cost_for_rows(rows, "total_tokens", pricing, credits)

    wasted_cost = cost * 0.5

    by_model: dict[str, int] = {}
    for r in rows:
        m = r["model"] or "unknown"
        by_model[m] = by_model.get(m, 0) + 1
    top_models = sorted(by_model.items(), key=lambda x: -x[1])[:3]
    model_detail = ", ".join(f"{m}({c})" for m, c in top_models)

    items.append(
        WasteItem(
            label="高价模型跑小任务",
            description=f"使用高价模型处理 <500 token 的轻量任务（{record_count} 次）",
            record_count=record_count,
            token_count=token_count,
            cost_usd=wasted_cost,
            suggestion=f"主要涉及的模型: {model_detail}。短编辑/简单问题可以考虑用 haiku/flash/mini 等轻量模型。",
        )
    )


def render_waste_report(report: WasteReport, *, json_mode: bool = False) -> str:
    if json_mode:
        import json as _json
        return _json.dumps(
            {
                "last_days": report.last_days,
                "total_cost_usd": round(report.total_cost_usd, 4),
                "total_records": report.total_records,
                "wasted_cost_usd": round(report.wasted_cost_usd, 4),
                "wasted_pct": round(report.wasted_pct * 100, 1),
                "items": [
                    {
                        "label": item.label,
                        "description": item.description,
                        "record_count": item.record_count,
                        "token_count": item.token_count,
                        "cost_usd": round(item.cost_usd, 4),
                        "suggestion": item.suggestion,
                    }
                    for item in report.items
                ],
            },
            ensure_ascii=False,
            indent=2,
        )

    lines: list[str] = []
    lines.append("")
    lines.append(f"  Token 浪费分析（过去 {report.last_days} 天）")
    lines.append("")
    lines.append(f"  总消耗: ${report.total_cost_usd:.2f}")
    lines.append(f"  总请求: {format_int(report.total_records)}")
    lines.append(f"  预估浪费: ${report.wasted_cost_usd:.2f} ({report.wasted_pct * 100:.1f}%)")
    lines.append("")

    if not report.items:
        lines.append("  ✓ 未发现明显的浪费模式")
        lines.append("")
        return "\n".join(lines)

    lines.append("  ──────────────────────────────────────────────")
    for item in report.items:
        lines.append(f"  {item.label}")
        lines.append(f"    {item.description}")
        lines.append(f"    token: {format_int(item.token_count)}  |  cost: ${item.cost_usd:.2f}")
        if item.suggestion:
            lines.append(f"    💡 {item.suggestion}")
        lines.append("")
    lines.append("  ──────────────────────────────────────────────")
    return "\n".join(lines)


def _estimated_total_cost(
    conn: sqlite3.Connection,
    start_date: str,
    end_date: str,
    pricing,
    total_credits: float,
) -> float:
    if total_credits > 0:
        return total_credits

    rows = conn.execute(
        """
        SELECT
            model,
            COALESCE(json_extract(metadata_json, '$.model_provider'), '') AS provider,
            measurement_method,
            COALESCE(input_tokens, 0) AS input_tokens,
            COALESCE(output_tokens, 0)  AS output_tokens,
            COALESCE(cached_input_tokens, 0) AS cached_tokens,
            COALESCE(total_tokens, 0) AS total_tokens
        FROM usage_records
        WHERE local_date >= ?
          AND local_date <= ?
        """,
        (start_date, end_date),
    ).fetchall()

    total_cost = 0.0
    for r in rows:
        if not r["model"]:
            continue
        cost = estimate_cost_usd(
            model=r["model"],
            provider=r["provider"] or None,
            measurement_method=r["measurement_method"],
            input_tokens=int(r["input_tokens"]),
            output_tokens=int(r["output_tokens"]),
            cached_input_tokens=int(r["cached_tokens"]) if r["cached_tokens"] else None,
            pricing_resolution=pricing,
        )
        if cost is not None:
            total_cost += cost

    return total_cost


def _cost_for_rows(
    rows: list[sqlite3.Row],
    token_field: str,
    pricing,
    credits_fallback: float,
) -> float:
    if credits_fallback > 0:
        return credits_fallback

    total = 0.0
    for r in rows:
        model = r["model"] if "model" in r.keys() else None
        if not model:
            continue
        tokens = int(r[token_field]) if r[token_field] else 0
        if tokens <= 0:
            continue
        cost = estimate_cost_usd(
            model=str(model),
            provider=None,
            measurement_method="exact",
            input_tokens=tokens,
            output_tokens=0,
            cached_input_tokens=None,
            pricing_resolution=pricing,
        )
        if cost is not None:
            total += cost
    return total


def _shift_date(raw_date: str, days: int) -> str:
    from datetime import datetime, timedelta

    dt = datetime.strptime(raw_date, "%Y-%m-%d")
    return (dt + timedelta(days=days)).strftime("%Y-%m-%d")
