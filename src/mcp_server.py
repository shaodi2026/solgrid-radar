#!/usr/bin/env python3
"""SolGrid Radar MCP server (stdio, JSON-RPC 2.0).

Exposes the paper-trading backtester and risk radar as MCP tools so AI
agents (Claude, Codex, etc.) can run grid/DCA/buy-hold comparisons and
token risk scoring without shelling out. Paper trading only: no orders,
no wallet, no transactions — ever.

Tools:
  backtest_token  — run grid (±40%/±20%), DCA and buy&hold on a token's
                    price history (live CoinGecko when COINGECKO_API_KEY
                    is set, labeled synthetic fixtures otherwise).
  risk_score      — five-factor risk score (0-100, higher = riskier).

Run:  python3 src/mcp_server.py

Requests are validated before any data loads: a non-object request, a
non-boolean ``live`` flag (the string "false" must never enable live
data), boolean/non-finite numbers, blank tokens, unknown tools and
misspelled argument names are rejected instead of being silently
coerced or ignored. Malformed JSON gets a JSON-RPC parse error and
never kills the server loop.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine import GridConfig, run_buy_hold, run_dca, run_grid  # noqa: E402
from risk import score_token  # noqa: E402

TOOLS = [
    {
        "name": "backtest_token",
        "description": (
            "Paper-trading backtest of grid (±40% and ±20%), daily DCA, and "
            "buy&hold on one token's hourly price history, with per-side fees "
            "and a -20% equity circuit breaker. Returns return %, max "
            "drawdown %, trade count, realized grid profit and fees per "
            "strategy. Simulation only; not investment advice."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "token": {"type": "string", "description": "Token symbol, e.g. SOL, JUP, BONK"},
                "capital_usd": {"type": "number", "default": 10000},
                "fee_rate": {"type": "number", "default": 0.0025, "description": "Per-side fee, e.g. 0.0025 = 0.25%"},
                "live": {"type": "boolean", "default": False, "description": "Use live CoinGecko data (needs COINGECKO_API_KEY); otherwise labeled synthetic fixtures"},
            },
            "required": ["token"],
        },
    },
    {
        "name": "risk_score",
        "description": (
            "Five-factor token risk score (0-100, higher = riskier): "
            "volatility, pool liquidity, market cap, window drawdown, "
            "top-10 holder concentration. Returns total, grade, and "
            "per-factor subscores with plain-language warnings."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "token": {"type": "string", "description": "Token symbol, e.g. SOL, JUP, BONK"},
                "live": {"type": "boolean", "default": False},
            },
            "required": ["token"],
        },
    },
]


def _load(token: str, live: bool):
    if live:
        from run_backtest import load_live
        data = load_live()
    else:
        from fixtures import build_fixtures
        data = build_fixtures()
    key = token.upper()
    if key not in data:
        raise ValueError(f"token {key} not available: {sorted(data)}")
    return data[key]


def _summarize(res) -> dict:
    return {
        "strategy": res.strategy,
        "return_pct": round(res.total_return_pct, 2),
        "max_drawdown_pct": round(res.max_drawdown_pct, 2),
        "sharpe_ratio": round(res.sharpe_ratio, 2),
        "calmar_ratio": round(res.calmar_ratio, 2),
        "sortino_ratio": round(res.sortino_ratio, 2),
        "annualized_volatility_pct": round(res.annualized_volatility_pct, 2),
        "omega_ratio": round(res.omega_ratio, 2),
        "ulcer_index_pct": round(res.ulcer_index_pct, 2),
        "martin_ratio": round(res.martin_ratio, 2),
        "pain_index_pct": round(res.pain_index_pct, 2),
        "pain_ratio": round(res.pain_ratio, 2),
        "underwater_time_pct": round(res.underwater_time_pct, 2),
        "max_drawdown_days": round(res.max_drawdown_days, 2),
        "trades": res.trades,
        "realized_grid_profit_usd": round(res.realized_grid_profit, 2),
        "fees_paid_usd": round(res.fees_paid, 2),
        "final_equity_usd": round(res.final_equity, 2),
        "breaker_events": res.breaker_events,
    }


_TOOL_ARGS = {
    "backtest_token": {"token", "capital_usd", "fee_rate", "live"},
    "risk_score": {"token", "live"},
}


def _validate_call(name, args) -> tuple[str, bool]:
    """Reject malformed tool calls before loading any (possibly live) data."""
    if name not in _TOOL_ARGS:
        raise ValueError(f"unknown tool: {name}")
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    unknown = sorted(set(args) - _TOOL_ARGS[name])
    if unknown:
        raise ValueError(f"unknown argument(s) for {name}: {unknown}")
    token = args.get("token")
    if not isinstance(token, str) or not token.strip():
        raise ValueError("token must be a non-empty string")
    live = args.get("live", False)
    if not isinstance(live, bool):
        raise ValueError("live must be a boolean")
    for key in ("capital_usd", "fee_rate"):
        if key in args:
            value = args[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
    return token.strip().upper(), live


def call_tool(name: str, args: dict) -> dict:
    token, live = _validate_call(name, args)
    entry = _load(token, live)
    candles = entry.candles
    if name == "backtest_token":
        capital = float(args.get("capital_usd", 10000))
        fee = float(args.get("fee_rate", 0.0025))
        results = [
            run_grid(candles, capital, GridConfig(band_pct=0.40, fee_rate=fee)),
            run_grid(candles, capital, GridConfig(band_pct=0.20, fee_rate=fee)),
            run_dca(candles, capital, fee_rate=fee),
            run_buy_hold(candles, capital, fee_rate=fee),
        ]
        return {
            "token": token,
            "mode": "live" if live else "synthetic-fixture",
            "capital_usd": capital,
            "fee_rate": fee,
            "results": [_summarize(r) for r in results],
            "note": "Paper trading only. Backtests do not predict future returns.",
        }
    if name == "risk_score":
        score = score_token(
            candles,
            market_cap_usd=entry.market_cap_usd,
            pool_liquidity_usd=entry.pool_liquidity_usd,
            top10_holder_share=entry.top10_holder_share,
        )
        return {"token": token, "mode": "live" if live else "synthetic-fixture", **score}
    raise AssertionError("unreachable: _validate_call rejects unknown tools")


def handle(req):
    if not isinstance(req, dict):
        return {"jsonrpc": "2.0", "id": None,
                "error": {"code": -32600, "message": "invalid request: not an object"}}
    method = req.get("method", "")
    rid = req.get("id")
    if method == "ping":
        return {"jsonrpc": "2.0", "id": rid, "result": {}}
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "solgrid-radar", "version": "0.1.0"},
        }}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = req.get("params", {})
        try:
            if not isinstance(params, dict):
                raise ValueError("params must be an object")
            out = call_tool(params.get("name", ""), params.get("arguments", {}))
            return {"jsonrpc": "2.0", "id": rid, "result": {
                "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
            }}
        except Exception as exc:  # surface as tool error, keep server alive
            return {"jsonrpc": "2.0", "id": rid, "result": {
                "content": [{"type": "text", "text": f"error: {exc}"}],
                "isError": True,
            }}
    if rid is None:
        return None  # notification, no reply
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"method not found: {method}"}}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None,
                    "error": {"code": -32700, "message": f"parse error: {exc.msg}"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        try:
            resp = handle(req)
        except Exception as exc:  # one bad request must not kill the server
            resp = {"jsonrpc": "2.0", "id": req.get("id") if isinstance(req, dict) else None,
                    "error": {"code": -32603, "message": f"internal error: {exc}"}}
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
