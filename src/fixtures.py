"""Deterministic synthetic fixture data for offline development.

These series are SYNTHETIC (seeded random walks with regime shifts). They exist
so the backtest engine, risk scorer and dashboard run end-to-end before a
CoinGecko API key is available. Real runs replace them via coingecko_client.
"""
from __future__ import annotations

import json
import math
import os
import random
from dataclasses import asdict, dataclass

HOUR = 3600
START_TS = 1759276800  # 2025-10-01T00:00:00Z, fixed for reproducibility


@dataclass
class Candle:
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class TokenFixture:
    symbol: str
    name: str
    coingecko_id: str
    mint: str
    pool_address: str
    market_cap_usd: float
    pool_liquidity_usd: float
    top10_holder_share: float
    candles: list
    data_source: str = "fixture (synthetic)"


def _series(seed: int, start: float, hours: int, drift: float, vol: float,
            regimes: list) -> list:
    """regimes: list of (hour_offset, drift_shift, vol_mult)."""
    rng = random.Random(seed)
    price = start
    out = []
    for h in range(hours):
        d, vm = drift, 1.0
        for off, ds, vmult in regimes:
            if h >= off:
                d, vm = drift + ds, vmult
        shock = rng.gauss(d, vol * vm)
        # occasional jumps, more likely in high-vol regimes
        if rng.random() < 0.004 * vm:
            shock += rng.gauss(0, vol * 6)
        open_ = price
        close = max(price * math.exp(shock), start * 0.02)
        hi = max(open_, close) * (1 + abs(rng.gauss(0, vol * 0.4)))
        lo = min(open_, close) * (1 - abs(rng.gauss(0, vol * 0.4)))
        volume = abs(rng.gauss(1.0, 0.5)) * (1 + abs(shock) * 40)
        out.append(Candle(START_TS + h * HOUR, round(open_, 6), round(hi, 6),
                          round(lo, 6), round(close, 6), round(volume, 3)))
        price = close
    return out


def build_fixtures() -> dict:
    hours = 24 * 90  # 90 days hourly
    tokens = {
        "SOL": TokenFixture(
            "SOL", "Solana (fixture)", "solana",
            "So11111111111111111111111111111111111111112",
            "FIXTURE_POOL_SOL_USDC",
            8.5e10, 4.2e8, 0.18,
            _series(11, 180.0, hours, 0.00005, 0.006,
                    [(24 * 40, -0.0006, 1.6), (24 * 65, 0.0004, 1.0)])),
        "JUP": TokenFixture(
            "JUP", "Jupiter (fixture)", "jupiter-exchange-solana",
            "JUPyiwrYJFskUPiHa7hkeR8VUtAeFoSYbKedZNsDvCN",
            "FIXTURE_POOL_JUP_USDC",
            1.6e9, 2.8e7, 0.34,
            _series(23, 0.85, hours, 0.0, 0.008,
                    [(24 * 30, 0.0008, 1.3), (24 * 55, -0.0009, 1.8)])),
        "BONK": TokenFixture(
            "BONK", "Bonk (fixture)", "bonk",
            "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263",
            "FIXTURE_POOL_BONK_USDC",
            2.1e9, 9.5e6, 0.41,
            _series(37, 0.000021, hours, 0.0001, 0.014,
                    [(24 * 20, 0.0022, 2.2), (24 * 28, -0.0026, 2.6),
                     (24 * 60, 0.0006, 1.4)])),
        # RAY adds a mid-cap DEX-governance profile the other three lack:
        # smaller market cap than JUP/BONK with the highest top-10 holder
        # concentration, so the concentration factor (not just volatility)
        # has a fixture where it visibly moves the risk score.
        "RAY": TokenFixture(
            "RAY", "Raydium (fixture)", "raydium",
            "4k3Dyjzvzp8eMZWUXbBCjEvwSkkk59S5iCNLY3QrkX6R",
            "FIXTURE_POOL_RAY_USDC",
            6.2e8, 1.8e7, 0.52,
            _series(41, 1.80, hours, -0.0001, 0.010,
                    [(24 * 25, 0.0012, 1.7), (24 * 45, -0.0014, 2.0),
                     (24 * 70, 0.0003, 1.1)])),
    }
    return tokens


def write_fixtures(path: str) -> str:
    tokens = build_fixtures()
    payload = {"synthetic": True, "generated_for": "offline development only",
               "tokens": {k: asdict(v) for k, v in tokens.items()}}
    parent = os.path.dirname(path)
    if parent:  # a bare filename has no parent directory to create
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return path


_TOKEN_FIELDS = {"symbol", "name", "coingecko_id", "mint", "pool_address",
                 "market_cap_usd", "pool_liquidity_usd", "top10_holder_share",
                 "candles", "data_source"}
_CANDLE_FIELDS = {"ts", "open", "high", "low", "close", "volume"}


def _finite_number(value, label: str) -> float:
    # bool is an int subclass; True must not pass as a price of 1.0.
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return float(value)


def _validate_candle(raw, sym: str, index: int) -> Candle:
    label = f"{sym} candle {index}"
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be an object, got {type(raw).__name__}")
    if set(raw) != _CANDLE_FIELDS:
        raise ValueError(
            f"{label} fields must be {sorted(_CANDLE_FIELDS)}, got {sorted(raw)}")
    ts = raw["ts"]
    if isinstance(ts, bool) or not isinstance(ts, int):
        raise ValueError(f"{label} ts must be an integer, got {ts!r}")
    o = _finite_number(raw["open"], f"{label} open")
    h = _finite_number(raw["high"], f"{label} high")
    lo = _finite_number(raw["low"], f"{label} low")
    c = _finite_number(raw["close"], f"{label} close")
    v = _finite_number(raw["volume"], f"{label} volume")
    if min(o, h, lo, c) <= 0:
        raise ValueError(f"{label} OHLC must all be > 0, got {o}/{h}/{lo}/{c}")
    if h < max(o, c) or lo > min(o, c):
        raise ValueError(
            f"{label} high/low must bracket open/close, got {o}/{h}/{lo}/{c}")
    if v < 0:
        raise ValueError(f"{label} volume must be >= 0, got {v}")
    return Candle(ts, o, h, lo, c, v)


def load_fixtures(path: str) -> dict:
    """Load and validate a fixture file.

    A hand-edited or truncated fixtures.json used to fail deep inside the
    engine/risk code (or worse, load silently with inverted high/low or
    out-of-order timestamps and produce plausible-looking garbage). Every
    structural problem now raises ValueError naming the token and field.
    """
    with open(path, encoding="utf-8") as f:
        try:
            raw = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("tokens"), dict) \
            or not raw["tokens"]:
        raise ValueError(f"{path} must contain a non-empty 'tokens' object")
    out = {}
    for sym, t in raw["tokens"].items():
        if not isinstance(t, dict):
            raise ValueError(f"{sym} must be an object, got {type(t).__name__}")
        unknown = set(t) - _TOKEN_FIELDS
        missing = (_TOKEN_FIELDS - {"data_source"}) - set(t)
        if unknown or missing:
            raise ValueError(
                f"{sym} fields wrong: missing={sorted(missing)} "
                f"unknown={sorted(unknown)}")
        if t["symbol"] != sym:
            raise ValueError(
                f"token key {sym!r} does not match symbol {t['symbol']!r}")
        for field in ("name", "coingecko_id", "mint", "pool_address"):
            if not isinstance(t[field], str) or not t[field].strip():
                raise ValueError(f"{sym} {field} must be a non-blank string")
        mcap = _finite_number(t["market_cap_usd"], f"{sym} market_cap_usd")
        liq = _finite_number(t["pool_liquidity_usd"], f"{sym} pool_liquidity_usd")
        share = _finite_number(t["top10_holder_share"], f"{sym} top10_holder_share")
        if mcap < 0 or liq < 0:
            raise ValueError(f"{sym} market cap / liquidity must be >= 0")
        if not 0 <= share <= 1:
            raise ValueError(f"{sym} top10_holder_share must be in [0, 1], got {share}")
        if not isinstance(t["candles"], list) or not t["candles"]:
            raise ValueError(f"{sym} candles must be a non-empty list")
        candles = [_validate_candle(c, sym, i) for i, c in enumerate(t["candles"])]
        for prev, cur in zip(candles, candles[1:]):
            if cur.ts <= prev.ts:
                raise ValueError(
                    f"{sym} candle timestamps must strictly increase, "
                    f"got {prev.ts} then {cur.ts}")
        out[sym] = TokenFixture(
            sym, t["name"], t["coingecko_id"], t["mint"], t["pool_address"],
            mcap, liq, share, candles,
            t.get("data_source", "fixture (synthetic)"))
    return out


if __name__ == "__main__":
    p = write_fixtures(os.path.join(os.path.dirname(__file__), "..", "data", "fixtures.json"))
    print("wrote", p)
