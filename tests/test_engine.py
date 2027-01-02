"""Self-tests: run with `python3 -m pytest tests/` or `python3 tests/test_engine.py`."""
import copy
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from engine import GridConfig, run_buy_hold, run_dca, run_grid  # noqa: E402
from fixtures import Candle, build_fixtures, load_fixtures, write_fixtures  # noqa: E402
from coingecko_client import CoinGeckoClient, plan_config  # noqa: E402
from risk import annualized_volatility, score_token, window_drawdown  # noqa: E402
from run_backtest import parse_args, select_tokens  # noqa: E402
from solana_rpc import SolanaRPC  # noqa: E402
from mcp_server import call_tool as mcp_call_tool, handle as mcp_handle  # noqa: E402


def sawtooth(n=400, base=100.0, amp=0.15, period=40):
    out = []
    for i in range(n):
        p = base * (1 + amp * math.sin(2 * math.pi * i / period))
        out.append(Candle(1759276800 + i * 3600, p, p * 1.01, p * 0.99, p, 1.0))
    return out


def crash(n=400, start=100.0):
    out, p = [], start
    for i in range(n):
        p *= 0.995
        out.append(Candle(1759276800 + i * 3600, p, p * 1.005, p * 0.995, p, 1.0))
    return out


def test_grid_trades_on_sawtooth():
    r = run_grid(sawtooth(), 10000, GridConfig(band_pct=0.20, grids=20, per_grid_usd=150))
    assert r.buys > 0 and r.sells > 0, "grid should both buy and sell in a range"
    assert r.realized_grid_profit > 0, "completed grid round-trips should realize profit"
    assert r.fees_paid > 0


def test_grid_beats_hold_in_crash_with_breaker():
    c = crash()
    # per-grid 450 => up to 9000 of 10000 deployed, so total equity can breach -20%
    g = run_grid(c, 10000, GridConfig(band_pct=0.40, grids=20, per_grid_usd=450))
    h = run_buy_hold(c, 10000)
    assert g.final_equity > h.final_equity, "grid should lose less than buy&hold in a crash"
    assert g.breaker_events >= 1, "breaker should trip in a -86% crash"


def test_dca_buys_daily():
    r = run_dca(sawtooth(n=24 * 30), 10000, daily_usd=50)
    assert r.buys == 30, f"expected 30 daily buys, got {r.buys}"
    assert r.fees_paid > 0


def test_equity_curve_length_and_bounds():
    c = sawtooth()
    r = run_grid(c, 10000, GridConfig())
    assert len(r.equity_curve) == len(c)
    assert all(eq >= 0 for _, eq in r.equity_curve)
    assert -100 <= r.max_drawdown_pct <= 0


def test_risk_score_bounds_and_ordering():
    fx = build_fixtures()
    scores = {s: score_token(t.candles, t.market_cap_usd, t.pool_liquidity_usd,
                             t.top10_holder_share)["score"] for s, t in fx.items()}
    assert all(0 <= v <= 100 for v in scores.values())
    assert scores["BONK"] > scores["SOL"], "high-vol thin-liquidity fixture must score riskier"


def test_fixtures_deterministic():
    a, b = build_fixtures(), build_fixtures()
    assert a["SOL"].candles[100].close == b["SOL"].candles[100].close


def test_breaker_hysteresis_no_flapping():
    # Price falls through -20% equity, then hovers just above the trip line
    # but below the 85% resume line: breaker must stay on (one event, no buys
    # during the hover), instead of toggling every candle.
    out, p = [], 100.0
    for i in range(300):
        p *= 0.997  # steady fall to ~40
        out.append(Candle(1759276800 + i * 3600, p, p * 1.001, p * 0.999, p, 1.0))
    for i in range(300, 360):
        p = 44.0  # flat hover after the fall
        out.append(Candle(1759276800 + i * 3600, p, p * 1.001, p * 0.999, p, 1.0))
    r = run_grid(out, 10000, GridConfig(band_pct=0.40, grids=20, per_grid_usd=450))
    ons = [e for e in r.trade_log if e["type"] == "breaker_on"]
    offs = [e for e in r.trade_log if e["type"] == "breaker_off"]
    assert len(ons) == 1 and len(offs) == 0, (len(ons), len(offs))
    trip_ts = ons[0]["ts"]
    late_buys = [e for e in r.trade_log if e["type"] == "buy" and e["ts"] > trip_ts]
    assert not late_buys, "no buys while breaker is on"


def _expect_value_error(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"expected ValueError: {label}")


def test_invalid_inputs_raise_value_error():
    c = sawtooth(n=48)
    # empty series / bad capital must fail fast, not crash mid-run
    _expect_value_error(lambda: run_grid([], 10000, GridConfig()), "grid empty candles")
    _expect_value_error(lambda: run_dca([], 10000), "dca empty candles")
    _expect_value_error(lambda: run_buy_hold([], 10000), "hold empty candles")
    _expect_value_error(lambda: run_grid(c, 0, GridConfig()), "grid zero capital")
    _expect_value_error(lambda: run_buy_hold(c, -5), "hold negative capital")
    bad = [Candle(1759276800, 0.0, 0.0, 0.0, 0.0, 1.0)]
    _expect_value_error(lambda: run_buy_hold(bad, 10000), "non-positive close")
    # GridConfig parameter ranges
    _expect_value_error(lambda: GridConfig(grids=0), "grids=0")
    _expect_value_error(lambda: GridConfig(band_pct=1.5), "band_pct>=1")
    _expect_value_error(lambda: GridConfig(band_pct=0), "band_pct=0")
    _expect_value_error(lambda: GridConfig(per_grid_usd=0), "per_grid_usd=0")
    _expect_value_error(lambda: GridConfig(fee_rate=-0.01), "negative fee")
    # strategy-level parameters
    _expect_value_error(lambda: run_dca(c, 10000, daily_usd=0), "daily_usd=0")
    _expect_value_error(lambda: run_grid(c, 10000, GridConfig(),
                                         breaker_ratio=0.85, resume_ratio=0.85),
                        "resume<=breaker")
    _expect_value_error(lambda: run_dca(c, 10000, breaker_ratio=1.2), "breaker>=1")
    # valid edge values still run: 1 grid, zero fee
    r = run_grid(c, 10000, GridConfig(grids=1, fee_rate=0.0))
    assert r.fees_paid == 0 and len(r.equity_curve) == len(c)


def test_nonfinite_and_malformed_inputs_raise_value_error():
    c = sawtooth(n=48)
    nan, inf = float("nan"), float("inf")
    # NaN comparisons are all False, so plain <= 0 guards used to let these
    # through and emit NaN equity curves instead of failing fast.
    _expect_value_error(lambda: run_buy_hold(c, nan), "capital NaN")
    _expect_value_error(lambda: run_buy_hold(c, inf), "capital inf")
    _expect_value_error(lambda: GridConfig(per_grid_usd=nan), "per_grid NaN")
    _expect_value_error(lambda: run_dca(c, 10000, daily_usd=nan), "daily NaN")
    _expect_value_error(lambda: run_grid(c, 10000, GridConfig(), resume_ratio=nan),
                        "resume NaN")
    _expect_value_error(lambda: GridConfig(grids=True), "grids bool is not a count")
    nan_close = [Candle(1759276800, 100.0, 101.0, 99.0, nan, 1.0)]
    _expect_value_error(lambda: run_buy_hold(nan_close, 10000), "close NaN")
    inf_high = [Candle(1759276800, 100.0, inf, 99.0, 100.0, 1.0)]
    _expect_value_error(lambda: run_grid(inf_high, 10000, GridConfig()), "high inf")
    # Malformed OHLC would let the grid fill at impossible levels.
    inverted = [Candle(1759276800, 100.0, 90.0, 110.0, 100.0, 1.0)]
    _expect_value_error(lambda: run_grid(inverted, 10000, GridConfig()),
                        "high < low")
    # argparse float() happily parses 'nan'/'inf' from the command line.
    _expect_value_error(lambda: parse_args(["--capital", "nan"]), "CLI capital nan")
    _expect_value_error(lambda: parse_args(["--dca-daily", "inf"]), "CLI dca inf")
    _expect_value_error(lambda: parse_args(["--resume", "nan"]), "CLI resume nan")
    # Valid series still run and stay finite end to end.
    r = run_grid(c, 10000, GridConfig())
    assert math.isfinite(r.final_equity)
    assert all(math.isfinite(eq) for _, eq in r.equity_curve)


def test_cli_defaults_match_legacy_setup():
    a = parse_args([])
    assert a.live is False
    assert (a.capital, a.grids, a.per_grid_usd, a.dca_daily) == (10000.0, 20, 150.0, 50.0)
    assert (a.fee_rate, a.breaker, a.resume) == (0.0025, 0.80, 0.85)
    assert a.token is None  # no --token: run every token


def test_cli_overrides_and_validation():
    a = parse_args(["--live", "--capital", "5000", "--grids", "30",
                    "--fee-rate", "0.001", "--breaker", "0.7", "--resume", "0.9"])
    assert a.live and a.capital == 5000 and a.grids == 30 and a.fee_rate == 0.001
    # the parsed values must actually drive a run: zero fee => zero fees paid
    b = parse_args(["--fee-rate", "0", "--capital", "2000"])
    r = run_grid(sawtooth(n=96), b.capital,
                 GridConfig(grids=b.grids, per_grid_usd=b.per_grid_usd, fee_rate=b.fee_rate),
                 breaker_ratio=b.breaker, resume_ratio=b.resume)
    assert r.fees_paid == 0 and r.initial_usd == 2000
    # invalid combinations fail fast at parse time
    _expect_value_error(lambda: parse_args(["--capital", "0"]), "capital=0")
    _expect_value_error(lambda: parse_args(["--grids", "0"]), "grids=0")
    _expect_value_error(lambda: parse_args(["--dca-daily", "-1"]), "dca-daily<0")
    _expect_value_error(lambda: parse_args(["--fee-rate", "1.5"]), "fee-rate>=1")
    _expect_value_error(lambda: parse_args(["--breaker", "0.9", "--resume", "0.85"]),
                        "resume<=breaker")


def test_risk_input_validation():
    c = sawtooth(n=48)
    # empty series must fail fast, not score as zero vol / zero drawdown
    _expect_value_error(lambda: score_token([], 1e9, 1e7, 0.2), "risk empty candles")
    _expect_value_error(lambda: annualized_volatility([]), "vol empty candles")
    _expect_value_error(lambda: window_drawdown([]), "drawdown empty candles")
    # non-positive / non-finite closes and negative volume
    bad_close = [Candle(1759276800, 0.0, 0.0, 0.0, 0.0, 1.0)]
    _expect_value_error(lambda: score_token(bad_close, 1e9, 1e7, 0.2), "zero close")
    neg_close = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0,
                        -5.0 if i == 3 else 100.0, 1.0) for i in range(6)]
    _expect_value_error(lambda: annualized_volatility(neg_close), "negative close")
    bad_vol = [Candle(1759276800, 100.0, 100.0, 100.0, 100.0, -1.0)]
    _expect_value_error(lambda: score_token(bad_vol, 1e9, 1e7, 0.2), "negative volume")
    # market inputs: negatives and out-of-range shares are garbage, not data
    _expect_value_error(lambda: score_token(c, -1, 1e7, 0.2), "negative market cap")
    _expect_value_error(lambda: score_token(c, 1e9, -1, 0.2), "negative liquidity")
    _expect_value_error(lambda: score_token(c, 1e9, 1e7, 1.5), "top10 share > 1")
    _expect_value_error(lambda: score_token(c, 1e9, 1e7, -0.1), "top10 share < 0")
    _expect_value_error(lambda: score_token(c, float("nan"), 1e7, 0.2), "NaN market cap")
    # zero market cap / zero liquidity stay valid and score as max factor risk
    r = score_token(c, 0, 0, 0.2)
    assert r["factors"]["liquidity"]["subscore"] == 1.0
    assert r["factors"]["market_cap"]["subscore"] == 1.0
    assert r["factors"]["liquidity"]["turnover_24h"] == 0.0


def test_risk_factor_monotonicity_and_grades():
    flat = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(96)]
    safest = score_token(flat, 1e11, 1e8, 0.10)
    assert safest["score"] == 0.0 and safest["grade"] == "A"
    # thinner liquidity and higher concentration must each raise the score
    thin = score_token(flat, 1e11, 1e3, 0.10)
    concentrated = score_token(flat, 1e11, 1e8, 0.60)
    assert thin["score"] > safest["score"]
    assert concentrated["score"] > safest["score"]
    assert any("Thin pool liquidity" in n for n in thin["notes"])
    # violent two-way series: alternating 100/50 hourly is extreme vol + deep dd
    wild = [Candle(1759276800 + i * 3600, 100.0 if i % 2 == 0 else 50.0,
                   100.0, 50.0, 100.0 if i % 2 == 0 else 50.0, 1.0)
            for i in range(96)]
    worst = score_token(wild, 1e6, 1e3, 0.70)
    assert worst["score"] > 70 and worst["grade"] == "D"
    assert worst["factors"]["volatility"]["subscore"] == 1.0
    assert worst["factors"]["holder_concentration"]["subscore"] == 1.0


def test_ray_fixture_extends_coverage():
    fx = build_fixtures()
    assert set(fx) == {"SOL", "JUP", "BONK", "RAY"}
    ray = fx["RAY"]
    assert ray.coingecko_id == "raydium"
    assert ray.mint == "4k3Dyjzvzp8eMZWUXbBCjEvwSkkk59S5iCNLY3QrkX6R"
    assert len(ray.candles) == 24 * 90
    # OHLCV invariants must hold for every fixture series, not just RAY:
    # a generator bug (inverted high/low, gaps, negative volume) would
    # silently corrupt every backtest and risk score built on the data.
    for sym, tok in fx.items():
        prev_ts = None
        for c in tok.candles:
            assert c.high >= max(c.open, c.close) >= min(c.open, c.close) >= c.low, sym
            assert c.close > 0 and c.volume >= 0, sym
            if prev_ts is not None:
                assert c.ts - prev_ts == 3600, f"{sym}: hourly cadence broken"
            prev_ts = c.ts
    # RAY's profile (smallest cap, highest concentration) must score
    # riskier than SOL, and all four strategies must run on it end-to-end.
    ray_risk = score_token(ray.candles, ray.market_cap_usd,
                           ray.pool_liquidity_usd, ray.top10_holder_share)
    sol = fx["SOL"]
    sol_risk = score_token(sol.candles, sol.market_cap_usd,
                           sol.pool_liquidity_usd, sol.top10_holder_share)
    assert 0 <= ray_risk["score"] <= 100
    assert ray_risk["score"] > sol_risk["score"]
    assert ray_risk["factors"]["holder_concentration"]["subscore"] > \
        sol_risk["factors"]["holder_concentration"]["subscore"]
    for r in (run_grid(ray.candles, 10000, GridConfig()),
              run_dca(ray.candles, 10000), run_buy_hold(ray.candles, 10000)):
        assert len(r.equity_curve) == len(ray.candles)
        assert r.final_equity >= 0 and r.fees_paid > 0


def test_coingecko_plan_routing():
    assert plan_config("analyst") == ("https://pro-api.coingecko.com/api/v3", "x-cg-pro-api-key")
    assert plan_config("pro")[1] == "x-cg-pro-api-key"
    assert plan_config("demo") == ("https://api.coingecko.com/api/v3", "x-cg-demo-api-key")
    c = CoinGeckoClient(api_key="test-key", plan="analyst")
    assert c.base.endswith("pro-api.coingecko.com/api/v3") and c.header == "x-cg-pro-api-key"
    assert CoinGeckoClient(api_key="").configured is False


def test_solana_top10_holder_share_hardening():
    # Offline fake: overrides call() so no network is touched.
    class FakeRPC(SolanaRPC):
        def __init__(self, supply, largest):
            super().__init__(url="http://127.0.0.1.invalid")
            self._supply, self._largest, self.calls = supply, largest, 0

        def call(self, method, params):
            self.calls += 1
            if method == "getTokenSupply":
                return {"value": self._supply}
            assert method == "getTokenLargestAccounts"
            return {"value": self._largest}

    acct = lambda v: {"uiAmountString": str(v)}  # noqa: E731
    # Normal share, and only the first 10 accounts count.
    rpc = FakeRPC(acct(1000), [acct(50)] * 10 + [acct(900)])
    assert rpc.top10_holder_share("Mint111") == 0.5
    # Slot skew between the two calls can push the ratio above 1: clamp it
    # into risk.score_token's [0, 1] range instead of crashing the live run.
    rpc = FakeRPC(acct(100), [acct(60), acct(60)])
    assert rpc.top10_holder_share("Mint111") == 1.0
    # uiAmount fallback when uiAmountString is null.
    rpc = FakeRPC({"uiAmountString": None, "uiAmount": 200.0},
                  [{"uiAmountString": None, "uiAmount": 50.0}])
    assert rpc.top10_holder_share("Mint111") == 0.25
    # Zero supply must fail loudly, not report 0.0 (safest-looking score);
    # the live loader catches this and keeps the fixture share with a warning.
    for supply, largest, label in [
            (acct(0), [acct(1)], "zero supply"),
            ({"uiAmountString": None, "uiAmount": None}, [], "missing supply"),
            (acct(100), [{"uiAmountString": "-5"}], "negative account"),
            (acct(100), [{"amount": "5"}], "account without ui amount")]:
        try:
            FakeRPC(supply, largest).top10_holder_share("Mint111")
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {label}")
    # Empty mint is rejected before any RPC call is spent.
    rpc = FakeRPC(acct(100), [])
    try:
        rpc.top10_holder_share("  ")
    except ValueError:
        assert rpc.calls == 0
    else:
        raise AssertionError("expected ValueError for blank mint")


def test_coingecko_client_input_validation():
    # Offline fake: captures _get calls so no network is touched and we can
    # prove invalid inputs are rejected before any API credit is spent.
    class FakeClient(CoinGeckoClient):
        def __init__(self):
            super().__init__(api_key="test-key", plan="demo")
            self.calls = []

        def _get(self, path, params=None):
            self.calls.append((path, params))
            return {"data": {"attributes": {"ohlcv_list": [[1, 2, 3, 4, 5, 6]]}}}

    # Unknown plan must fail fast, not silently use the demo host (a typo
    # would otherwise look like a rejected paid key). Empty still = demo.
    _expect_value_error(lambda: plan_config("analyist"), "unknown plan typo")
    _expect_value_error(lambda: CoinGeckoClient(api_key="k", plan="gold"),
                        "unknown plan at construction")
    assert plan_config("")[0].endswith("api.coingecko.com/api/v3")
    assert plan_config(" Analyst ")[1] == "x-cg-pro-api-key"
    # Whitespace-only key is unconfigured; padded real key is trimmed.
    assert CoinGeckoClient(api_key="  \n ").configured is False
    assert CoinGeckoClient(api_key="  abc\n").api_key == "abc"

    c = FakeClient()
    for fn, label in [
            (lambda: c.market_chart("  "), "blank coin_id"),
            (lambda: c.market_chart("solana", days=0), "days=0"),
            (lambda: c.market_chart("solana", days=True), "days bool"),
            (lambda: c.markets([]), "empty coin_ids"),
            (lambda: c.markets(["solana", " "]), "blank id in coin_ids"),
            (lambda: c.search_pools(""), "blank pool query"),
            (lambda: c.token_top_pools(""), "blank mint"),
            (lambda: c.pool_ohlcv("Pool111", timeframe="week"), "bad timeframe"),
            (lambda: c.pool_ohlcv("Pool111", limit=1001), "limit over cap"),
            (lambda: c.pool_ohlcv("Pool111", aggregate=0), "aggregate=0")]:
        _expect_value_error(fn, label)
    assert c.calls == [], "invalid inputs must not reach the API"

    # Valid calls still work; ids are quoted into one path segment and
    # duplicate market ids are deduped in caller order.
    c.market_chart("solana", days=30)
    assert c.calls[-1][0] == "/coins/solana/market_chart"
    assert c.calls[-1][1]["days"] == 30
    c.markets(["solana", "jupiter", "solana"])
    assert c.calls[-1][1]["ids"] == "solana,jupiter"
    rows = c.pool_ohlcv("Pool/111", timeframe="hour", limit=10)
    assert rows == [[1, 2, 3, 4, 5, 6]]
    assert "Pool%2F111" in c.calls[-1][0]


def test_mcp_server_request_validation():
    # Protocol basics: ping answers, notifications stay silent, a
    # non-object request is an invalid-request error, not a crash.
    assert mcp_handle({"jsonrpc": "2.0", "id": 1, "method": "ping"})["result"] == {}
    assert mcp_handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    bad = mcp_handle(["not", "an", "object"])
    assert bad["error"]["code"] == -32600 and bad["id"] is None
    listed = mcp_handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert [t["name"] for t in listed["result"]["tools"]] == ["backtest_token", "risk_score"]

    # Unknown tools are rejected before any token data loads, so the
    # error names the tool even when the token is also bogus.
    try:
        mcp_call_tool("nope", {"token": "ZZZ"})
    except ValueError as exc:
        assert "unknown tool" in str(exc)
    else:
        raise AssertionError("expected ValueError for unknown tool")

    # Strict argument types: the string "false" must never enable live
    # data, booleans are not numbers, NaN/inf and misspelled argument
    # names are rejected instead of silently using defaults.
    for args, label in [
            ({"token": "SOL", "live": "false"}, "live as string"),
            ({"token": "SOL", "capital_usd": True}, "capital bool"),
            ({"token": "SOL", "capital_usd": "10000"}, "capital string"),
            ({"token": "SOL", "fee_rate": float("nan")}, "fee NaN"),
            ({"token": "SOL", "capital": 5000}, "misspelled capital_usd"),
            ({"token": "  "}, "blank token"),
            ({"token": 123}, "token not a string")]:
        _expect_value_error(lambda a=args: mcp_call_tool("backtest_token", a), label)
    _expect_value_error(lambda: mcp_call_tool("risk_score", None), "arguments not object")

    # tools/call with null arguments surfaces as a tool error reply.
    resp = mcp_handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                       "params": {"name": "risk_score", "arguments": None}})
    assert resp["result"]["isError"] is True

    # Valid fixture calls still work end to end through the handler.
    ok = mcp_handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                     "params": {"name": "risk_score", "arguments": {"token": " sol "}}})
    assert "isError" not in ok["result"]
    assert '"token": "SOL"' in ok["result"]["content"][0]["text"]

def test_fixture_file_validation():
    # Round-trip: what write_fixtures writes, load_fixtures reads back,
    # including a bare filename with no parent directory (previously a
    # FileNotFoundError from makedirs("")).
    with tempfile.TemporaryDirectory() as tmp:
        nested = os.path.join(tmp, "sub", "fixtures.json")
        write_fixtures(nested)
        loaded = load_fixtures(nested)
        assert sorted(loaded) == ["BONK", "JUP", "RAY", "SOL"]
        assert all(len(t.candles) == 2160 for t in loaded.values())
        cwd = os.getcwd()
        try:
            os.chdir(tmp)
            write_fixtures("bare.json")
            assert sorted(load_fixtures("bare.json")) == sorted(loaded)
        finally:
            os.chdir(cwd)

        with open(nested, encoding="utf-8") as f:
            good = json.load(f)

        def mutated(fn, label):
            payload = copy.deepcopy(good)
            fn(payload)
            bad = os.path.join(tmp, "bad.json")
            with open(bad, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            _expect_value_error(lambda: load_fixtures(bad), label)

        # Structural damage must fail at load with a named field, not deep
        # inside the engine or silently as plausible-looking garbage.
        mutated(lambda p: p.update(tokens={}), "empty tokens")
        mutated(lambda p: p["tokens"]["SOL"].update(symbol="XXX"),
                "symbol/key mismatch")
        mutated(lambda p: p["tokens"]["SOL"].update(market_cap_usd=-1),
                "negative market cap")
        mutated(lambda p: p["tokens"]["SOL"].update(top10_holder_share=1.5),
                "share over 1")
        mutated(lambda p: p["tokens"]["SOL"].update(candles=[]),
                "empty candles")
        mutated(lambda p: p["tokens"]["SOL"]["candles"][0].update(close=True),
                "bool close")
        mutated(lambda p: p["tokens"]["SOL"]["candles"][0].update(
            high=p["tokens"]["SOL"]["candles"][0]["low"]), "inverted high/low")
        mutated(lambda p: p["tokens"]["SOL"]["candles"][1].update(
            ts=p["tokens"]["SOL"]["candles"][0]["ts"]), "duplicate timestamp")
        mutated(lambda p: p["tokens"]["SOL"].update(surprise=1),
                "unknown token field")
        broken = os.path.join(tmp, "broken.json")
        with open(broken, "w", encoding="utf-8") as f:
            f.write("{not json")
        _expect_value_error(lambda: load_fixtures(broken), "invalid JSON")


def test_risk_timeframe_awareness():
    # Same closes on hourly vs daily timestamps: annualized volatility must
    # scale by sqrt(24), not report the hourly figure for both. The old
    # hard-coded sqrt(24*365) overstated daily-candle volatility ~4.9x.
    closes = [100.0, 104.0, 97.0, 103.0, 95.0, 102.0, 99.0, 106.0]
    hourly = [Candle(1759276800 + i * 3600, p, p, p, p, 10.0)
              for i, p in enumerate(closes)]
    daily = [Candle(1759276800 + i * 86400, p, p, p, p, 10.0)
             for i, p in enumerate(closes)]
    vol_h, vol_d = annualized_volatility(hourly), annualized_volatility(daily)
    assert vol_h > 0 and abs(vol_h / vol_d - math.sqrt(24)) < 1e-9, (vol_h, vol_d)
    # 24h turnover counts only the trailing day: 30 daily candles of volume
    # 10 against $1000 liquidity is 0.01, not 24 rows' worth (0.24).
    daily30 = [Candle(1759276800 + i * 86400, 100.0, 100.0, 100.0, 100.0, 10.0)
               for i in range(30)]
    r = score_token(daily30, 1e9, 1000.0, 0.2)
    assert r["factors"]["liquidity"]["turnover_24h"] == 0.01, r["factors"]
    # Hourly regression: last 24 hourly candles still sum to 24h turnover.
    hourly30 = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0, 100.0, 10.0)
                for i in range(30)]
    r = score_token(hourly30, 1e9, 1000.0, 0.2)
    assert r["factors"]["liquidity"]["turnover_24h"] == 0.24, r["factors"]
    # Out-of-order / duplicate / non-finite timestamps fail fast instead of
    # silently producing wrong returns and drawdowns.
    shuffled = hourly[:]
    shuffled[2], shuffled[3] = shuffled[3], shuffled[2]
    _expect_value_error(lambda: annualized_volatility(shuffled), "out-of-order ts")
    dup = hourly[:]
    dup[1] = Candle(dup[0].ts, 100.0, 100.0, 100.0, 100.0, 1.0)
    _expect_value_error(lambda: score_token(dup, 1e9, 1e7, 0.2), "duplicate ts")
    bad_ts = [Candle(float("nan"), 100.0, 100.0, 100.0, 100.0, 1.0)]
    _expect_value_error(lambda: window_drawdown(bad_ts), "NaN ts")



def test_cli_token_selection():
    # --token is repeatable, case-insensitive and de-duplicated, so
    # `--token sol --token SOL --token ray` runs exactly SOL then RAY.
    a = parse_args(["--token", "sol", "--token", "SOL", "--token", " ray "])
    assert a.token == ["SOL", "RAY"], a.token
    _expect_value_error(lambda: parse_args(["--token", "  "]), "blank token")
    tokens = {"SOL": 1, "RAY": 2, "BONK": 3}
    assert select_tokens(tokens, None) is tokens
    assert list(select_tokens(tokens, a.token)) == ["SOL", "RAY"]
    # A typo must fail fast naming what is available, not silently
    # produce an empty results file that looks like a successful run.
    try:
        select_tokens(tokens, ["SOL", "NOPE"])
    except ValueError as exc:
        assert "NOPE" in str(exc) and "BONK" in str(exc), exc
    else:
        raise AssertionError("unknown token was accepted")


def test_sharpe_ratio_sign_flat_and_timeframe():
    # Steady growth with small wobble: positive Sharpe on every strategy.
    up = [Candle(1759276800 + i * 3600, p, p * 1.001, p * 0.999, p, 1.0)
          for i, p in enumerate(100 * 1.002 ** i * (1 + 0.001 * math.sin(i))
                                for i in range(200))]
    assert run_buy_hold(up, 10000).sharpe_ratio > 0
    assert run_grid(sawtooth(), 10000, GridConfig()).sharpe_ratio != 0
    assert run_dca(up, 10000).sharpe_ratio > 0
    # A crash is negative, and a perfectly flat series reports 0.0 instead
    # of dividing by zero variance.
    assert run_buy_hold(crash(), 10000).sharpe_ratio < 0
    flat = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(50)]
    assert run_buy_hold(flat, 10000).sharpe_ratio == 0.0
    # Same return path on daily candles annualizes sqrt(24)x smaller than
    # hourly — the timeframe-aware convention, not a fixed hourly factor.
    daily = [Candle(c.ts // 86400 * 86400 + (c.ts - 1759276800) // 3600 * 86400,
                    c.open, c.high, c.low, c.close, c.volume) for c in up]
    hourly_sharpe = run_buy_hold(up, 10000).sharpe_ratio
    daily_sharpe = run_buy_hold(daily, 10000).sharpe_ratio
    assert abs(hourly_sharpe / daily_sharpe - math.sqrt(24)) < 0.05, \
        (hourly_sharpe, daily_sharpe)
    # The MCP summary surfaces the new metric.
    out = mcp_call_tool("backtest_token", {"token": "SOL"})
    assert all("sharpe_ratio" in s for s in out["results"])


def test_max_drawdown_days_duration_and_recovery():
    # Daily candles: peak on day 0, underwater days 1-9, recovered day 10.
    prices = [100.0] + [90.0] * 9 + [101.0, 102.0]
    dip = [Candle(1759276800 + i * 86400, p, p, p, p, 1.0)
           for i, p in enumerate(prices)]
    assert run_buy_hold(dip, 10000).max_drawdown_days == 10.0
    # Never recovering counts to the last candle: 400 hourly crash candles
    # span 399 hours = 16.625 days underwater.
    assert run_buy_hold(crash(), 10000).max_drawdown_days == 16.62
    # Flat and monotonically rising curves are never underwater.
    flat = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(50)]
    assert run_buy_hold(flat, 10000).max_drawdown_days == 0.0
    up = [Candle(1759276800 + i * 86400, p, p, p, p, 1.0)
          for i, p in enumerate(100.0 + i for i in range(30))]
    assert run_buy_hold(up, 10000).max_drawdown_days == 0.0
    # Grid and DCA report it too, and the MCP summary surfaces it.
    assert run_grid(sawtooth(), 10000, GridConfig()).max_drawdown_days > 0
    assert run_dca(crash(), 10000).max_drawdown_days > 0
    out = mcp_call_tool("backtest_token", {"token": "SOL"})
    assert all("max_drawdown_days" in s for s in out["results"])


def test_calmar_ratio_return_per_drawdown():
    # One year of daily candles ending +10% vs the first close: the
    # annualized return is ~10%, so Calmar is ~0.10 / drawdown depth.
    def year(dip_price, mid_price):
        prices = [100.0, dip_price] + [mid_price] * 362 + [110.0]
        return [Candle(1759276800 + i * 86400, p, p, p, p, 1.0)
                for i, p in enumerate(prices)]
    deep = run_buy_hold(year(50.0, 80.0), 10000)    # -50% max drawdown
    shallow = run_buy_hold(year(80.0, 90.0), 10000)  # -20% max drawdown
    assert deep.calmar_ratio == 0.2, deep.calmar_ratio
    assert shallow.calmar_ratio == 0.5, shallow.calmar_ratio
    # Same final return, deeper hole: strictly worse Calmar.
    assert shallow.calmar_ratio > deep.calmar_ratio
    # A losing series is negative; no drawdown at all reports 0.0
    # instead of dividing by zero.
    assert run_buy_hold(crash(), 10000).calmar_ratio < 0
    flat = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(50)]
    assert run_buy_hold(flat, 10000).calmar_ratio == 0.0
    # Grid and DCA report it too, and the MCP summary surfaces it.
    assert run_grid(sawtooth(), 10000, GridConfig()).calmar_ratio != 0
    assert run_dca(crash(), 10000).calmar_ratio < 0
    out = mcp_call_tool("backtest_token", {"token": "SOL"})
    assert all("calmar_ratio" in s for s in out["results"])


def test_sortino_ratio_downside_only():
    # Big up jumps with small dips: Sharpe penalizes the upside jumps,
    # Sortino does not, so Sortino reads far higher on the same curve.
    prices, price = [], 100.0
    for i in range(200):
        price *= 1.01 if i % 3 else 0.998
        prices.append(price)
    up = [Candle(1759276800 + i * 3600, x, x, x, x, 1.0)
          for i, x in enumerate(prices)]
    res = run_buy_hold(up, 10000)
    assert res.sortino_ratio > res.sharpe_ratio > 0, \
        (res.sortino_ratio, res.sharpe_ratio)
    # A crash is negative; flat and never-down curves report 0.0 instead
    # of dividing by zero downside deviation.
    assert run_buy_hold(crash(), 10000).sortino_ratio < 0
    flat = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(50)]
    assert run_buy_hold(flat, 10000).sortino_ratio == 0.0
    mono = [Candle(1759276800 + i * 86400, 100.0 + i, 100.0 + i,
                   100.0 + i, 100.0 + i, 1.0) for i in range(30)]
    assert run_buy_hold(mono, 10000).sortino_ratio == 0.0
    # Same path on daily candles annualizes sqrt(24)x smaller than hourly,
    # matching the Sharpe timeframe convention.
    daily = [Candle(1759276800 + i * 86400, x, x, x, x, 1.0)
             for i, x in enumerate(prices)]
    ratio = res.sortino_ratio / run_buy_hold(daily, 10000).sortino_ratio
    assert abs(ratio - math.sqrt(24)) < 0.05, ratio
    # Grid and DCA report it too, and the MCP summary surfaces it.
    assert run_grid(sawtooth(), 10000, GridConfig()).sortino_ratio != 0
    assert run_dca(crash(), 10000).sortino_ratio < 0
    out = mcp_call_tool("backtest_token", {"token": "SOL"})
    assert all("sortino_ratio" in s for s in out["results"])


def test_annualized_volatility_pct_raw_swing():
    # Alternating +10%/-10% daily steps: stdev is exactly 10%, so the
    # annualized figure is 10% * sqrt(365) regardless of direction.
    prices, price = [100.0], 100.0
    for i in range(60):
        price *= 1.1 if i % 2 == 0 else 0.9
        prices.append(price)
    daily = [Candle(1759276800 + i * 86400, x, x, x, x, 1.0)
             for i, x in enumerate(prices)]
    res = run_buy_hold(daily, 10000)
    assert abs(res.annualized_volatility_pct - 10 * math.sqrt(365)) < 0.1, \
        res.annualized_volatility_pct
    # Same path hourly annualizes sqrt(24)x larger, matching Sharpe.
    hourly = [Candle(1759276800 + i * 3600, x, x, x, x, 1.0)
              for i, x in enumerate(prices)]
    ratio = run_buy_hold(hourly, 10000).annualized_volatility_pct \
        / res.annualized_volatility_pct
    assert abs(ratio - math.sqrt(24)) < 0.05, ratio
    # Flat curve reports 0.0; grid and DCA report a positive swing,
    # and the MCP summary surfaces the field.
    flat = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(50)]
    assert run_buy_hold(flat, 10000).annualized_volatility_pct == 0.0
    assert run_grid(sawtooth(), 10000, GridConfig()).annualized_volatility_pct > 0
    assert run_dca(sawtooth(), 10000).annualized_volatility_pct > 0
    out = mcp_call_tool("backtest_token", {"token": "SOL"})
    assert all("annualized_volatility_pct" in s for s in out["results"])


def test_omega_ratio_upside_over_downside():
    # Steps of +20%/-10% repeated: total gains 40%, total losses 20%,
    # so Omega is exactly 2.0 regardless of compounding order.
    prices, price = [100.0], 100.0
    for i in range(4):
        price *= 1.2 if i % 2 == 0 else 0.9
        prices.append(price)
    candles = [Candle(1759276800 + i * 86400, x, x, x, x, 1.0)
               for i, x in enumerate(prices)]
    assert run_buy_hold(candles, 10000).omega_ratio == 2.0
    # Mirror image (+10%/-20%) flips it below break-even at 0.5, and a
    # crash sits between 0 and 1: losses outweigh gains step for step.
    prices, price = [100.0], 100.0
    for i in range(4):
        price *= 1.1 if i % 2 == 0 else 0.8
        prices.append(price)
    mirror = [Candle(1759276800 + i * 86400, x, x, x, x, 1.0)
              for i, x in enumerate(prices)]
    assert run_buy_hold(mirror, 10000).omega_ratio == 0.5
    assert 0 <= run_buy_hold(crash(), 10000).omega_ratio < 1
    # Flat and never-down curves report 0.0 instead of infinity,
    # matching the Sortino/Calmar convention.
    flat = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(50)]
    assert run_buy_hold(flat, 10000).omega_ratio == 0.0
    mono = [Candle(1759276800 + i * 86400, 100.0 + i, 100.0 + i,
                   100.0 + i, 100.0 + i, 1.0) for i in range(30)]
    assert run_buy_hold(mono, 10000).omega_ratio == 0.0
    # Grid and DCA report it too, and the MCP summary surfaces it.
    assert run_grid(sawtooth(), 10000, GridConfig()).omega_ratio > 0
    assert run_dca(sawtooth(), 10000).omega_ratio > 0
    out = mcp_call_tool("backtest_token", {"token": "SOL"})
    assert all("omega_ratio" in s for s in out["results"])


def test_ulcer_index_depth_and_duration():
    # Equity 100 -> 90 -> 100 (buy & hold, fee 0 via flat start check
    # below uses default fee, so compare shape not exact fee drag):
    # drawdowns are 0%, -10%, 0%, so Ulcer = sqrt(100/3) ~= 5.77.
    prices = [100.0, 90.0, 100.0]
    candles = [Candle(1759276800 + i * 86400, x, x, x, x, 1.0)
               for i, x in enumerate(prices)]
    res = run_buy_hold(candles, 10000, fee_rate=0.0)
    assert abs(res.ulcer_index_pct - math.sqrt(100 / 3)) < 0.01, \
        res.ulcer_index_pct
    assert res.max_drawdown_pct == -10.0
    # Same -10% depth held longer scores higher: duration matters,
    # which max drawdown alone cannot see.
    held = [100.0] + [90.0] * 9 + [100.0]
    held_candles = [Candle(1759276800 + i * 86400, x, x, x, x, 1.0)
                    for i, x in enumerate(held)]
    held_res = run_buy_hold(held_candles, 10000, fee_rate=0.0)
    assert held_res.max_drawdown_pct == -10.0
    assert held_res.ulcer_index_pct > res.ulcer_index_pct
    # Flat and never-down curves report 0.0.
    flat = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(50)]
    assert run_buy_hold(flat, 10000, fee_rate=0.0).ulcer_index_pct == 0.0
    mono = [Candle(1759276800 + i * 86400, 100.0 + i, 100.0 + i,
                   100.0 + i, 100.0 + i, 1.0) for i in range(30)]
    assert run_buy_hold(mono, 10000, fee_rate=0.0).ulcer_index_pct == 0.0
    # Grid and DCA report it too, and the MCP summary surfaces it.
    assert run_grid(sawtooth(), 10000, GridConfig()).ulcer_index_pct > 0
    assert run_dca(crash(), 10000).ulcer_index_pct > 0
    out = mcp_call_tool("backtest_token", {"token": "SOL"})
    assert all("ulcer_index_pct" in s for s in out["results"])



def test_martin_ratio_return_per_ulcer():
    # One year, 100 -> 90 -> 110 (fee 0): annualized return is exactly
    # +10%, Ulcer is sqrt(100/3) ~= 5.77%, so Martin = 0.10/0.0577
    # ~= 1.73. Same start/end over the same year but held at 90 for
    # most of it: max drawdown and return are unchanged, yet the
    # higher Ulcer must drag Martin down — the duration Calmar misses.
    base = 1759276800
    candles = [Candle(base, 100.0, 100.0, 100.0, 100.0, 1.0),
               Candle(base + 182 * 86400, 90.0, 90.0, 90.0, 90.0, 1.0),
               Candle(base + 365 * 86400, 110.0, 110.0, 110.0, 110.0, 1.0)]
    res = run_buy_hold(candles, 10000, fee_rate=0.0)
    assert abs(res.martin_ratio - 1.73) < 0.01, res.martin_ratio
    held_prices = [100.0] + [90.0] * 8 + [110.0]
    held = [Candle(base + round(i * 365 / 9) * 86400, x, x, x, x, 1.0)
            for i, x in enumerate(held_prices)]
    held_res = run_buy_hold(held, 10000, fee_rate=0.0)
    assert held_res.max_drawdown_pct == res.max_drawdown_pct == -10.0
    assert held_res.martin_ratio < res.martin_ratio
    # A losing path reports a negative Martin; flat and never-down
    # curves report 0.0 instead of infinity (Ulcer 0).
    assert run_buy_hold(crash(), 10000).martin_ratio < 0
    flat = [Candle(base + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(50)]
    assert run_buy_hold(flat, 10000, fee_rate=0.0).martin_ratio == 0.0
    mono = [Candle(base + i * 86400, 100.0 + i, 100.0 + i,
                   100.0 + i, 100.0 + i, 1.0) for i in range(30)]
    assert run_buy_hold(mono, 10000, fee_rate=0.0).martin_ratio == 0.0
    # Grid and DCA report it too, and the MCP summary surfaces it.
    assert run_grid(sawtooth(), 10000, GridConfig()).martin_ratio != 0
    assert run_dca(crash(), 10000).martin_ratio < 0
    out = mcp_call_tool("backtest_token", {"token": "SOL"})
    assert all("martin_ratio" in s for s in out["results"])


def test_pain_index_mean_drawdown_depth():
    # Equity 100 -> 90 -> 100 (fee 0): depths are 0%, 10%, 0%, so the
    # Pain Index (mean depth) is 10/3 ~= 3.33, below the Ulcer Index
    # sqrt(100/3) ~= 5.77 for the same curve: RMS penalizes the one
    # deep dip, the mean does not.
    prices = [100.0, 90.0, 100.0]
    candles = [Candle(1759276800 + i * 86400, x, x, x, x, 1.0)
               for i, x in enumerate(prices)]
    res = run_buy_hold(candles, 10000, fee_rate=0.0)
    assert abs(res.pain_index_pct - 10 / 3) < 0.01, res.pain_index_pct
    assert res.pain_index_pct < res.ulcer_index_pct
    # Same -10% depth held for most of the series: mean depth rises
    # toward 10 and the Pain/Ulcer gap narrows (long shallow bleed
    # vs one deep dip), while max drawdown cannot tell them apart.
    held = [100.0] + [90.0] * 9 + [100.0]
    held_candles = [Candle(1759276800 + i * 86400, x, x, x, x, 1.0)
                    for i, x in enumerate(held)]
    held_res = run_buy_hold(held_candles, 10000, fee_rate=0.0)
    assert held_res.max_drawdown_pct == res.max_drawdown_pct == -10.0
    assert abs(held_res.pain_index_pct - 90 / 11) < 0.01
    assert held_res.pain_index_pct <= held_res.ulcer_index_pct
    # Flat and never-down curves report 0.0.
    flat = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(50)]
    assert run_buy_hold(flat, 10000, fee_rate=0.0).pain_index_pct == 0.0
    mono = [Candle(1759276800 + i * 86400, 100.0 + i, 100.0 + i,
                   100.0 + i, 100.0 + i, 1.0) for i in range(30)]
    assert run_buy_hold(mono, 10000, fee_rate=0.0).pain_index_pct == 0.0
    # Grid and DCA report it too, and the MCP summary surfaces it.
    assert run_grid(sawtooth(), 10000, GridConfig()).pain_index_pct > 0
    assert run_dca(crash(), 10000).pain_index_pct > 0
    out = mcp_call_tool("backtest_token", {"token": "SOL"})
    assert all("pain_index_pct" in s for s in out["results"])



def test_pain_ratio_return_per_mean_depth():
    # One year, 100 -> 90 -> 110 (fee 0): annualized return is exactly
    # +10%, Pain Index is 10/3 ~= 3.33%, so Pain ratio = 0.10/0.0333
    # = 3.0. Since Pain <= Ulcer, it must sit above Martin (1.73) on
    # this winning path. Held at 90 most of the year (same return and
    # max drawdown): Pain rises to 8% and the ratio falls to 1.25 —
    # the long shallow bleed is charged candle by candle.
    base = 1759276800
    candles = [Candle(base, 100.0, 100.0, 100.0, 100.0, 1.0),
               Candle(base + 182 * 86400, 90.0, 90.0, 90.0, 90.0, 1.0),
               Candle(base + 365 * 86400, 110.0, 110.0, 110.0, 110.0, 1.0)]
    res = run_buy_hold(candles, 10000, fee_rate=0.0)
    assert abs(res.pain_ratio - 3.0) < 0.01, res.pain_ratio
    assert res.pain_ratio > res.martin_ratio > 0
    held_prices = [100.0] + [90.0] * 8 + [110.0]
    held = [Candle(base + round(i * 365 / 9) * 86400, x, x, x, x, 1.0)
            for i, x in enumerate(held_prices)]
    held_res = run_buy_hold(held, 10000, fee_rate=0.0)
    assert held_res.max_drawdown_pct == res.max_drawdown_pct == -10.0
    assert abs(held_res.pain_ratio - 1.25) < 0.01, held_res.pain_ratio
    assert held_res.pain_ratio < res.pain_ratio
    # A losing path reports a negative Pain ratio; flat and never-down
    # curves report 0.0 instead of infinity (Pain 0).
    assert run_buy_hold(crash(), 10000).pain_ratio < 0
    flat = [Candle(base + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(50)]
    assert run_buy_hold(flat, 10000, fee_rate=0.0).pain_ratio == 0.0
    mono = [Candle(base + i * 86400, 100.0 + i, 100.0 + i,
                   100.0 + i, 100.0 + i, 1.0) for i in range(30)]
    assert run_buy_hold(mono, 10000, fee_rate=0.0).pain_ratio == 0.0
    # Grid and DCA report it too, and the MCP summary surfaces it.
    assert run_grid(sawtooth(), 10000, GridConfig()).pain_ratio != 0
    assert run_dca(crash(), 10000).pain_ratio < 0
    out = mcp_call_tool("backtest_token", {"token": "SOL"})
    assert all("pain_ratio" in s for s in out["results"])


def test_underwater_time_pct_share_below_peak():
    # Equity 100 -> 90 -> 100 (fee 0): one of three candles sits below
    # the running peak, so underwater time is 100/3 ~= 33.33%, even
    # though the dip is -10% deep. Holding 90 for 9 of 11 candles keeps
    # the same max drawdown but raises the share to 9/11 ~= 81.82%:
    # frequency of being underwater is what depth metrics cannot see.
    prices = [100.0, 90.0, 100.0]
    candles = [Candle(1759276800 + i * 86400, x, x, x, x, 1.0)
               for i, x in enumerate(prices)]
    res = run_buy_hold(candles, 10000, fee_rate=0.0)
    assert abs(res.underwater_time_pct - 100 / 3) < 0.01, res.underwater_time_pct
    held = [100.0] + [90.0] * 9 + [100.0]
    held_candles = [Candle(1759276800 + i * 86400, x, x, x, x, 1.0)
                    for i, x in enumerate(held)]
    held_res = run_buy_hold(held_candles, 10000, fee_rate=0.0)
    assert held_res.max_drawdown_pct == res.max_drawdown_pct == -10.0
    assert abs(held_res.underwater_time_pct - 900 / 11) < 0.01
    assert held_res.underwater_time_pct > res.underwater_time_pct
    # Repeated brief dips: underwater share is high while the longest
    # single stretch stays two days peak-to-recovery, unlike held.
    saw = [100.0, 90.0] * 5 + [100.0]
    saw_candles = [Candle(1759276800 + i * 86400, x, x, x, x, 1.0)
                   for i, x in enumerate(saw)]
    saw_res = run_buy_hold(saw_candles, 10000, fee_rate=0.0)
    assert abs(saw_res.underwater_time_pct - 500 / 11) < 0.01
    assert saw_res.max_drawdown_days == 2.0
    assert held_res.max_drawdown_days > saw_res.max_drawdown_days
    # Flat and never-down curves report 0.0; points at the peak count
    # as recovered, not underwater.
    flat = [Candle(1759276800 + i * 3600, 100.0, 100.0, 100.0, 100.0, 1.0)
            for i in range(50)]
    assert run_buy_hold(flat, 10000, fee_rate=0.0).underwater_time_pct == 0.0
    mono = [Candle(1759276800 + i * 86400, 100.0 + i, 100.0 + i,
                   100.0 + i, 100.0 + i, 1.0) for i in range(30)]
    assert run_buy_hold(mono, 10000, fee_rate=0.0).underwater_time_pct == 0.0
    # Grid and DCA report it too, and the MCP summary surfaces it.
    assert 0 < run_grid(sawtooth(), 10000, GridConfig()).underwater_time_pct <= 100
    assert run_dca(crash(), 10000).underwater_time_pct > 0
    out = mcp_call_tool("backtest_token", {"token": "SOL"})
    assert all("underwater_time_pct" in s for s in out["results"])


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} tests passed")
