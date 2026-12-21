"""CLI: run grid A/B + DCA + buy&hold per token, score risk, emit results.

Usage:
  python3 src/run_backtest.py            # fixture mode (offline)
  COINGECKO_API_KEY=... python3 src/run_backtest.py --live
  python3 src/run_backtest.py --capital 5000 --grids 30 --fee-rate 0.001
  python3 src/run_backtest.py --token SOL --token RAY   # subset only

Strategy parameters are CLI options (see --help); defaults reproduce the
original fixed setup ($10,000 capital, 20 grids, $150/grid, $50/day DCA,
0.25% fee, breaker 80%/85%). Invalid combinations fail fast with a clear
error instead of producing meaningless curves.

Writes data/results.json and web/data.js (embedded copy so the dashboard
works from file:// without fetch). Prints a summary table.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(__file__))
from engine import GridConfig, run_buy_hold, run_dca, run_grid  # noqa: E402
from fixtures import Candle, load_fixtures, write_fixtures  # noqa: E402
from risk import score_token  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CAPITAL = 10000.0


def parse_args(argv=None):
    """Parse CLI options and validate them against engine constraints.

    Raises ValueError on out-of-range combinations so bad flags fail fast
    with a readable message rather than a mid-run crash.
    """
    p = argparse.ArgumentParser(
        description="SolGrid Radar backtest: grid A/B + DCA + buy&hold + risk score")
    p.add_argument("--live", action="store_true",
                   help="use live CoinGecko + Solana RPC data (needs COINGECKO_API_KEY)")
    p.add_argument("--token", action="append", default=None, metavar="SYMBOL",
                   help="only run this token symbol (repeatable, case-insensitive; "
                        "default: all tokens). In --live mode unselected tokens "
                        "are not fetched, saving API calls")
    p.add_argument("--capital", type=float, default=CAPITAL,
                   help="starting capital in USD (default %(default)s)")
    p.add_argument("--fee-rate", type=float, default=0.0025,
                   help="per-side fee rate, e.g. 0.0025 = 0.25%% (default %(default)s)")
    p.add_argument("--grids", type=int, default=20,
                   help="grid count for both grid runs (default %(default)s)")
    p.add_argument("--per-grid-usd", type=float, default=150.0,
                   help="USD per grid lot (default %(default)s)")
    p.add_argument("--dca-daily", type=float, default=50.0,
                   help="DCA amount per day in USD (default %(default)s)")
    p.add_argument("--breaker", type=float, default=0.80,
                   help="circuit-breaker trip ratio of capital (default %(default)s)")
    p.add_argument("--resume", type=float, default=0.85,
                   help="breaker resume ratio; must exceed --breaker (default %(default)s)")
    args = p.parse_args(argv)
    if args.token is not None:
        # Normalize once here so selection and live fetching see canonical
        # symbols; duplicates collapse, blanks fail fast instead of
        # silently matching nothing.
        seen = []
        for raw in args.token:
            sym = raw.strip().upper()
            if not sym:
                raise ValueError("--token must not be blank")
            if sym not in seen:
                seen.append(sym)
        args.token = seen
    if not math.isfinite(args.capital) or args.capital <= 0:
        raise ValueError(f"--capital must be > 0, got {args.capital}")
    if not math.isfinite(args.dca_daily) or args.dca_daily <= 0:
        raise ValueError(f"--dca-daily must be > 0, got {args.dca_daily}")
    # GridConfig validates band/grids/per-grid/fee ranges; constructing one
    # here surfaces those errors before any data loading happens.
    GridConfig(band_pct=0.40, grids=args.grids,
               per_grid_usd=args.per_grid_usd, fee_rate=args.fee_rate)
    if not 0 < args.breaker < 1:
        raise ValueError(f"--breaker must be in (0, 1), got {args.breaker}")
    if not math.isfinite(args.resume) or args.resume <= args.breaker:
        raise ValueError(
            f"--resume ({args.resume}) must exceed --breaker ({args.breaker})")
    return args


def select_tokens(tokens: dict, requested) -> dict:
    """Return the requested subset of `tokens`, in requested order.

    `requested=None` (no --token flag) returns everything unchanged.
    Unknown symbols raise with the available list, so a typo fails fast
    instead of producing an empty results file that looks like a
    successful run over zero tokens.
    """
    if not requested:
        return tokens
    unknown = [sym for sym in requested if sym not in tokens]
    if unknown:
        raise ValueError(
            f"unknown token(s) {', '.join(unknown)}; "
            f"available: {', '.join(sorted(tokens))}")
    return {sym: tokens[sym] for sym in requested}


def load_live(symbols=None) -> dict:
    """Replace fixtures with CoinGecko data. Requires COINGECKO_API_KEY.

    When `symbols` is given, only those tokens are fetched: the subset is
    resolved against the local fixture list before any API call, so a
    typo fails fast and unselected tokens cost no CoinGecko/RPC quota.
    """
    from coingecko_client import CoinGeckoClient
    from solana_rpc import SolanaRPC

    cg = CoinGeckoClient()
    if not cg.configured:
        raise SystemExit("COINGECKO_API_KEY not set; run without --live for fixtures")
    # Preflight: confirm the key/plan pair works before spending calls.
    # Prints plan metadata only; the key itself is never printed or logged.
    try:
        usage = cg.key_usage()
        plan = (usage.get("data", {}).get("plan") if isinstance(usage, dict) else None) or cg.plan
        print(f"[live] CoinGecko plan: {plan} via {cg.base}")
    except Exception as exc:
        print(f"[live] CoinGecko /key preflight unavailable ({exc}); "
              f"continuing with configured plan '{cg.plan}'", file=sys.stderr)
    rpc = SolanaRPC()
    fixtures = select_tokens(
        load_fixtures(os.path.join(ROOT, "data", "fixtures.json")), symbols)
    markets = {m["id"]: m for m in cg.markets([t.coingecko_id for t in fixtures.values()])}
    out = {}
    for sym, t in fixtures.items():
        chart = cg.market_chart(t.coingecko_id, days=90)
        prices = chart["prices"]
        vols = dict(chart.get("total_volumes", []))
        candles = []
        for i, (ts_ms, price) in enumerate(prices):
            prev = prices[i - 1][1] if i else price
            candles.append(Candle(int(ts_ms // 1000), prev, max(prev, price),
                                  min(prev, price), price, vols.get(ts_ms, 0.0)))
        m = markets.get(t.coingecko_id, {})
        top_pools = cg.token_top_pools(t.mint)
        pools = [x for x in top_pools.get("included", []) if x.get("type") == "pool"]
        liquidity = 0.0
        if pools:
            best = max(pools, key=lambda p: float(p["attributes"].get("reserve_in_usd") or 0))
            liquidity = float(best["attributes"].get("reserve_in_usd") or 0)
            t.pool_address = best["attributes"].get("address", t.pool_address)
            rows = cg.pool_ohlcv(t.pool_address, "hour", 1, 1000)
            # Only prefer onchain OHLCV when it has enough history;
            # otherwise keep the 90d market_chart series.
            if rows and len(rows) >= 100:
                candles = [Candle(int(r[0]), r[1], r[2], r[3], r[4], r[5])
                           for r in sorted(rows)]
                t.data_source = "CoinGecko onchain pool OHLCV (hourly)"
            else:
                t.data_source = "CoinGecko market_chart (90d)"
        if not pools:
            t.data_source = "CoinGecko market_chart (90d)"
        t.name = t.name.replace(" (fixture)", "")
        t.candles = candles
        t.market_cap_usd = float(m.get("market_cap") or t.market_cap_usd)
        t.pool_liquidity_usd = liquidity or t.pool_liquidity_usd
        try:
            t.top10_holder_share = rpc.top10_holder_share(t.mint)
        except Exception as exc:  # keep fixture share, surface the failure
            print(f"[warn] RPC holder share failed for {sym}: {exc}", file=sys.stderr)
        out[sym] = t
    return out


def summarize(res) -> dict:
    d = asdict(res)
    # downsample curve for the dashboard (every 6h)
    d["equity_curve"] = d["equity_curve"][::6]
    d["trade_log"] = d["trade_log"][:200]
    return d


def main(argv=None) -> None:
    args = parse_args(argv)
    fixture_path = os.path.join(ROOT, "data", "fixtures.json")
    if not os.path.exists(fixture_path):
        write_fixtures(fixture_path)
    tokens = (load_live(args.token) if args.live
              else select_tokens(load_fixtures(fixture_path), args.token))

    results = {"mode": "live" if args.live else "fixture (synthetic data)",
               "capital_usd": args.capital, "tokens": {}}
    for sym, t in tokens.items():
        runs = [
            run_grid(t.candles, args.capital,
                     GridConfig(band_pct=0.40, grids=args.grids,
                                per_grid_usd=args.per_grid_usd, fee_rate=args.fee_rate),
                     breaker_ratio=args.breaker, resume_ratio=args.resume),
            run_grid(t.candles, args.capital,
                     GridConfig(band_pct=0.20, grids=args.grids,
                                per_grid_usd=args.per_grid_usd, fee_rate=args.fee_rate),
                     breaker_ratio=args.breaker, resume_ratio=args.resume),
            run_dca(t.candles, args.capital, daily_usd=args.dca_daily,
                    fee_rate=args.fee_rate,
                    breaker_ratio=args.breaker, resume_ratio=args.resume),
            run_buy_hold(t.candles, args.capital, fee_rate=args.fee_rate),
        ]
        risk = score_token(t.candles, t.market_cap_usd, t.pool_liquidity_usd,
                           t.top10_holder_share)
        results["tokens"][sym] = {
            "name": t.name, "mint": t.mint, "pool_address": t.pool_address,
            "data_source": getattr(t, "data_source", "fixture (synthetic)"),
            "risk": risk, "strategies": [summarize(r) for r in runs],
            "price_series": [[c.ts, c.close] for c in t.candles[::6]],
        }
        print(f"\n== {sym}  risk {risk['score']} ({risk['grade']}) ==")
        for r in runs:
            print(f"  {r.strategy:24s} ret {r.total_return_pct:+7.2f}%  "
                  f"maxDD {r.max_drawdown_pct:7.2f}%  trades {r.trades:4d}  "
                  f"realized {r.realized_grid_profit:+8.2f}  fees {r.fees_paid:7.2f}  "
                  f"breaker {r.breaker_events}")

    with open(os.path.join(ROOT, "data", "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f)
    with open(os.path.join(ROOT, "web", "data.js"), "w", encoding="utf-8") as f:
        f.write("window.SOLGRID_DATA = " + json.dumps(results) + ";\n")
    print("\nwrote data/results.json and web/data.js")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(f"error: {exc}")
