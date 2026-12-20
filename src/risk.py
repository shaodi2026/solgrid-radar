"""Token risk radar: 0-100 score (higher = riskier) with explainable factors.

Factors (weights): volatility 30, liquidity 25, market cap 15,
drawdown-from-window-high 15, holder concentration 15.
Liquidity uses pool reserve (CoinGecko onchain) and volume/liquidity turnover.
Holder concentration comes from Solana RPC getTokenLargestAccounts when live;
fixtures provide a stand-in share.

Input validation mirrors engine.py: empty candle series, non-positive or
non-finite closes, negative volumes, negative market cap / liquidity and a
top-10 share outside [0, 1] raise ValueError up front. Without it, an empty
series silently scored as zero volatility / zero drawdown, a negative close
crashed inside math.log, and garbage market inputs were clamped into a
plausible-looking score. Zero market cap or zero pool liquidity stay valid:
they mean "no measurable size/liquidity" and score as maximum risk for that
factor, which is the honest reading.

Timeframe awareness: volatility annualizes from the median candle interval
derived from timestamps, and 24h turnover sums only candles inside the last
24 hours. Both used to hard-code hourly candles (sqrt(24*365) and the last
24 rows), so feeding daily candles overstated annualized volatility by
sqrt(24) and reported 24 days of volume as one day's turnover. Timestamps
must be finite and strictly increasing; out-of-order rows previously
produced silently wrong returns and drawdowns. Hourly input is unchanged.
"""
from __future__ import annotations

import math
import statistics


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _validate_candles(candles) -> None:
    if not candles:
        raise ValueError("candles must not be empty")
    prev_ts = None
    for c in candles:
        if isinstance(c.ts, bool) or not isinstance(c.ts, (int, float)) \
                or not math.isfinite(c.ts):
            raise ValueError(f"candle ts must be a finite number, got {c.ts!r}")
        if prev_ts is not None and c.ts <= prev_ts:
            raise ValueError(
                f"candle timestamps must be strictly increasing, "
                f"got ts={c.ts} after ts={prev_ts}")
        prev_ts = c.ts
        if not math.isfinite(c.close) or c.close <= 0:
            raise ValueError(f"candle close must be > 0, got {c.close} at ts={c.ts}")
        if not math.isfinite(c.volume) or c.volume < 0:
            raise ValueError(f"candle volume must be >= 0, got {c.volume} at ts={c.ts}")


def _validate_market_inputs(market_cap_usd: float, pool_liquidity_usd: float,
                            top10_holder_share: float) -> None:
    if not math.isfinite(market_cap_usd) or market_cap_usd < 0:
        raise ValueError(f"market_cap_usd must be >= 0, got {market_cap_usd}")
    if not math.isfinite(pool_liquidity_usd) or pool_liquidity_usd < 0:
        raise ValueError(f"pool_liquidity_usd must be >= 0, got {pool_liquidity_usd}")
    if not math.isfinite(top10_holder_share) or not 0 <= top10_holder_share <= 1:
        raise ValueError(
            f"top10_holder_share must be in [0, 1], got {top10_holder_share}")


def annualized_volatility(candles) -> float:
    _validate_candles(candles)
    rets = [math.log(candles[i].close / candles[i - 1].close)
            for i in range(1, len(candles))]
    if len(rets) < 2:
        return 0.0
    # Annualize by the actual candle interval (median gap, so a few missing
    # candles do not skew it): hourly -> sqrt(8760), daily -> sqrt(365).
    gaps = [candles[i].ts - candles[i - 1].ts for i in range(1, len(candles))]
    periods_per_year = 365 * 24 * 3600 / statistics.median(gaps)
    return statistics.pstdev(rets) * math.sqrt(periods_per_year)


def window_drawdown(candles) -> float:
    _validate_candles(candles)
    peak, dd = -math.inf, 0.0
    for c in candles:
        peak = max(peak, c.close)
        dd = min(dd, c.close / peak - 1.0)
    return dd


def score_token(candles, market_cap_usd: float, pool_liquidity_usd: float,
                top10_holder_share: float) -> dict:
    _validate_market_inputs(market_cap_usd, pool_liquidity_usd, top10_holder_share)
    vol = annualized_volatility(candles)
    dd = window_drawdown(candles)
    # Volume inside the trailing 24 hours by timestamp, not the last 24
    # rows: on daily candles the old slice summed 24 days as "24h" turnover.
    last_ts = candles[-1].ts
    last24_vol = sum(c.volume for c in candles if c.ts > last_ts - 24 * 3600)
    turnover = last24_vol / pool_liquidity_usd if pool_liquidity_usd else 0.0

    f_vol = _clamp(vol / 2.5)                                   # 250% ann. vol -> max
    f_liq = _clamp(1 - math.log10(max(pool_liquidity_usd, 1)) / 8)  # $100M -> 0
    f_mcap = _clamp(1 - math.log10(max(market_cap_usd, 1)) / 11)    # $100B -> 0
    f_dd = _clamp(abs(dd) / 0.8)                                # -80% -> max
    f_conc = _clamp((top10_holder_share - 0.1) / 0.6)           # 70% top10 -> max

    score = round(30 * f_vol + 25 * f_liq + 15 * f_mcap + 15 * f_dd + 15 * f_conc, 1)
    grade = ("A" if score < 20 else "B" if score < 40 else "C" if score < 60
             else "D" if score < 80 else "E")
    notes = []
    if f_vol > 0.6:
        notes.append("Extreme volatility: grid bands will be crossed constantly; widen bands or cut size.")
    if f_liq > 0.5:
        notes.append("Thin pool liquidity: slippage will eat grid spacing; backtest fills are optimistic.")
    if f_conc > 0.5:
        notes.append("Top-10 holders control a large share: single-wallet dumps can gap through the grid.")
    if f_dd > 0.5:
        notes.append("Deep drawdown in window: capital deploys early and rides the fall; breaker matters.")
    if not notes:
        notes.append("No single dominant risk factor in this window.")
    return {
        "score": score, "grade": grade,
        "factors": {
            "volatility": {"value": round(vol, 3), "weight": 30, "subscore": round(f_vol, 3)},
            "liquidity": {"pool_usd": pool_liquidity_usd, "turnover_24h": round(turnover, 4),
                          "weight": 25, "subscore": round(f_liq, 3)},
            "market_cap": {"usd": market_cap_usd, "weight": 15, "subscore": round(f_mcap, 3)},
            "drawdown": {"value": round(dd, 4), "weight": 15, "subscore": round(f_dd, 3)},
            "holder_concentration": {"top10_share": top10_holder_share, "weight": 15,
                                     "subscore": round(f_conc, 3)},
        },
        "notes": notes,
    }
