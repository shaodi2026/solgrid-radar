"""Grid + DCA backtest engine with drawdown circuit breaker.

Strategy semantics (paper trading only, spot long, no leverage):
- Grid starts from cash. When price crosses down through a grid level, buy one
  lot sized `per_grid_usd` at that level. When price rises to the next level
  above a held lot's buy level, sell that lot. Fees are charged per side.
- DCA buys a fixed USD amount once per day at the day's first close.
- Circuit breaker: if total equity falls below `breaker_ratio` of initial
  capital, all new buys pause (sells of held lots still allowed) until equity
  recovers above `resume_ratio` (hysteresis: trip at 80%, resume at 85%, so
  equity hovering at the line cannot toggle buys on/off every candle).
  Mirrors the operator's -20% rule.
- Fill model: a level is filled if the candle range touches it. No slippage;
  results are therefore optimistic vs live DEX execution. Documented in README.
- Input validation: empty candle series, non-positive or non-finite
  (NaN/inf) capital/prices, malformed OHLC (high below the open/close range
  or low above it) and out-of-range strategy parameters raise ValueError up
  front instead of crashing mid-run (IndexError / ZeroDivisionError) or
  silently producing meaningless equity curves. NaN needs explicit checks:
  every NaN comparison is False, so plain `<= 0` guards let it through and
  the whole curve comes out NaN.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class GridConfig:
    band_pct: float = 0.40          # +/- band around anchor price
    grids: int = 20
    per_grid_usd: float = 150.0
    fee_rate: float = 0.0025        # 0.25% per side, typical DEX swap fee

    def __post_init__(self):
        if not 0 < self.band_pct < 1:
            raise ValueError(f"band_pct must be in (0, 1), got {self.band_pct}")
        if not isinstance(self.grids, int) or isinstance(self.grids, bool) or self.grids < 1:
            raise ValueError(f"grids must be a positive int, got {self.grids!r}")
        if not math.isfinite(self.per_grid_usd) or self.per_grid_usd <= 0:
            raise ValueError(f"per_grid_usd must be > 0, got {self.per_grid_usd}")
        _validate_fee_rate(self.fee_rate)


def _validate_fee_rate(fee_rate: float) -> None:
    if not 0 <= fee_rate < 1:
        raise ValueError(f"fee_rate must be in [0, 1), got {fee_rate}")


def _validate_candles_capital(candles, capital: float) -> None:
    if not candles:
        raise ValueError("candles must not be empty")
    if not math.isfinite(capital) or capital <= 0:
        raise ValueError(f"capital must be > 0, got {capital}")
    for c in candles:
        for name in ("open", "high", "low", "close"):
            v = getattr(c, name)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"candle {name} must be > 0, got {v} at ts={c.ts}")
        if c.high < max(c.open, c.close) or c.low > min(c.open, c.close):
            raise ValueError(
                f"candle OHLC inconsistent (o={c.open} h={c.high} l={c.low} "
                f"c={c.close}) at ts={c.ts}")


def _validate_breaker(breaker_ratio: float, resume_ratio: float) -> None:
    if not 0 < breaker_ratio < 1:
        raise ValueError(f"breaker_ratio must be in (0, 1), got {breaker_ratio}")
    if not math.isfinite(resume_ratio) or resume_ratio <= breaker_ratio:
        raise ValueError(
            f"resume_ratio ({resume_ratio}) must exceed breaker_ratio "
            f"({breaker_ratio}) or the breaker can never stay latched")


@dataclass
class BacktestResult:
    strategy: str
    initial_usd: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    trades: int
    buys: int
    sells: int
    realized_grid_profit: float
    fees_paid: float
    breaker_events: int
    sharpe_ratio: float = 0.0   # annualized, zero risk-free rate (see _sharpe)
    calmar_ratio: float = 0.0   # annualized return / |max drawdown| (see _calmar)
    sortino_ratio: float = 0.0  # annualized, downside deviation only (see _sortino)
    annualized_volatility_pct: float = 0.0  # stdev of step returns, annualized %
    omega_ratio: float = 0.0    # sum of gains / sum of losses, threshold 0 (see _omega)
    ulcer_index_pct: float = 0.0  # RMS drawdown depth % (see _ulcer_index)
    martin_ratio: float = 0.0   # annualized return / Ulcer Index (see _martin)
    pain_index_pct: float = 0.0  # mean drawdown depth % (see _pain_index)
    pain_ratio: float = 0.0     # annualized return / Pain Index (see _pain_ratio)
    underwater_time_pct: float = 0.0  # % of candles below peak (see _underwater_time_pct)
    max_drawdown_days: float = 0.0  # longest peak-to-recovery span (see below)
    equity_curve: list = field(default_factory=list)   # [[ts, equity], ...]
    trade_log: list = field(default_factory=list)


def _metrics(curve: list) -> float:
    peak, max_dd = -math.inf, 0.0
    for _, eq in curve:
        peak = max(peak, eq)
        if peak > 0:
            max_dd = min(max_dd, eq / peak - 1.0)
    return max_dd * 100.0


def _max_drawdown_days(curve: list) -> float:
    """Longest time equity spent below a prior peak, in days.

    Depth alone hides duration: a -10% dip that recovers in a day and one
    that stays underwater for a month are very different risks for capital
    locked in a grid. Measured peak-to-recovery; a drawdown still open at
    the end of the series counts up to the last candle. A curve that never
    dips below its running peak reports 0.0.
    """
    peak_eq, peak_ts, longest, underwater = -math.inf, None, 0.0, False
    for ts, eq in curve:
        if eq >= peak_eq:
            if underwater:
                longest = max(longest, (ts - peak_ts) / 86400)
                underwater = False
            peak_eq, peak_ts = eq, ts
        else:
            underwater = True
            longest = max(longest, (ts - peak_ts) / 86400)
    return longest


def _sharpe(curve: list) -> float:
    """Annualized Sharpe ratio of the equity curve (risk-free rate 0).

    Per-step simple returns are scaled by sqrt(periods per year), where the
    period length is the median candle interval — the same timeframe-aware
    convention as risk.annualized_volatility, so hourly and daily runs of
    the same path stay comparable instead of differing by sqrt(24).
    A flat curve (zero variance) or fewer than two steps has no meaningful
    ratio and reports 0.0 rather than dividing by zero.
    """
    rets = [curve[i][1] / curve[i - 1][1] - 1.0
            for i in range(1, len(curve)) if curve[i - 1][1] > 0]
    if len(rets) < 2:
        return 0.0
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    if var <= 0:
        return 0.0
    gaps = sorted(curve[i][0] - curve[i - 1][0] for i in range(1, len(curve)))
    median_gap = gaps[len(gaps) // 2]
    if median_gap <= 0:
        return 0.0
    periods_per_year = 365 * 86400 / median_gap
    return mean / math.sqrt(var) * math.sqrt(periods_per_year)


def _sortino(curve: list) -> float:
    """Annualized Sortino ratio of the equity curve (target return 0).

    Sharpe penalizes upside jumps the same as losses; a grid that earns
    in sharp up-moves looks as "risky" as one that bleeds. Sortino only
    counts downside deviation — the root-mean-square of negative per-step
    returns over all steps — so it answers how much return was earned per
    unit of harmful volatility. Annualization matches _sharpe (median
    candle interval), keeping hourly and daily runs comparable. A curve
    with no down step (or fewer than two steps) has no defined ratio and
    reports 0.0, matching the flat-curve Sharpe/Calmar convention,
    rather than infinity.
    """
    rets = [curve[i][1] / curve[i - 1][1] - 1.0
            for i in range(1, len(curve)) if curve[i - 1][1] > 0]
    if len(rets) < 2:
        return 0.0
    downside_var = sum(min(0.0, r) ** 2 for r in rets) / len(rets)
    if downside_var <= 0:
        return 0.0
    gaps = sorted(curve[i][0] - curve[i - 1][0] for i in range(1, len(curve)))
    median_gap = gaps[len(gaps) // 2]
    if median_gap <= 0:
        return 0.0
    periods_per_year = 365 * 86400 / median_gap
    mean = sum(rets) / len(rets)
    return mean / math.sqrt(downside_var) * math.sqrt(periods_per_year)


def _annualized_volatility_pct(curve: list) -> float:
    """Annualized volatility of the equity curve, in percent.

    Sharpe/Sortino fold volatility into a ratio, which hides the raw
    swing size: two strategies can share a Sharpe while one moves ten
    times as much. Reporting the annualized standard deviation of
    per-step returns on its own lets a grid operator size per-grid
    capital against the actual equity swing. Annualization matches
    _sharpe (median candle interval), so hourly and daily runs of the
    same path stay comparable. A flat curve or fewer than two steps
    reports 0.0, matching the other metric conventions.
    """
    rets = [curve[i][1] / curve[i - 1][1] - 1.0
            for i in range(1, len(curve)) if curve[i - 1][1] > 0]
    if len(rets) < 2:
        return 0.0
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    if var <= 0:
        return 0.0
    gaps = sorted(curve[i][0] - curve[i - 1][0] for i in range(1, len(curve)))
    median_gap = gaps[len(gaps) // 2]
    if median_gap <= 0:
        return 0.0
    periods_per_year = 365 * 86400 / median_gap
    return math.sqrt(var) * math.sqrt(periods_per_year) * 100.0

def _omega(curve: list) -> float:
    """Omega ratio of the equity curve at a 0% threshold.

    Sharpe and Sortino summarize returns by mean and dispersion, which
    hides asymmetry: a grid with many small wins and a few large losses
    can share a Sharpe with the mirror-image path. Omega compares the
    total upside to the total downside directly — sum of positive
    per-step returns over sum of absolute negative ones — so 1.0 is
    break-even, above 1.0 means gains outweigh losses step for step.
    A curve with no down step has no defined ratio and reports 0.0,
    matching the Sortino/Calmar convention, rather than infinity; a
    curve with losses but no gains naturally reports 0.0.
    """
    gains = losses = 0.0
    for i in range(1, len(curve)):
        if curve[i - 1][1] <= 0:
            continue
        r = curve[i][1] / curve[i - 1][1] - 1.0
        if r > 0:
            gains += r
        else:
            losses -= r
    if losses <= 0:
        return 0.0
    return gains / losses


def _ulcer_index(curve: list) -> float:
    """Ulcer Index of the equity curve, in percent.

    Max drawdown reports only the single worst trough and
    max_drawdown_days only the longest underwater span; neither says
    how deep equity typically sat below its peak. The Ulcer Index is
    the root-mean-square of the percentage drawdown at every point,
    so a brief deep dip scores lower than the same depth held for
    weeks, and squaring penalizes deep drawdowns more than shallow
    ones. A curve that never dips below its running peak reports 0.0.
    """
    if not curve:
        return 0.0
    peak, sq_sum = -math.inf, 0.0
    for _, eq in curve:
        peak = max(peak, eq)
        if peak > 0:
            dd_pct = (eq / peak - 1.0) * 100.0
            sq_sum += dd_pct ** 2
    return math.sqrt(sq_sum / len(curve))



def _underwater_time_pct(curve: list) -> float:
    """Share of candles spent below the running equity peak, in percent.

    Max drawdown says how deep, max_drawdown_days how long the single
    worst stretch lasted, and Pain/Ulcer how deep on a typical candle;
    none says how often equity was underwater at all. A grid can dip
    briefly many times (high underwater share, short longest stretch)
    or sink once and stay down (similar share, long stretch) — reading
    this beside max_drawdown_days separates chronic small dips from one
    long lock-up. Points exactly at the peak count as recovered, so a
    flat or never-down curve reports 0.0.
    """
    if not curve:
        return 0.0
    peak, underwater = -math.inf, 0
    for _, eq in curve:
        peak = max(peak, eq)
        if eq < peak:
            underwater += 1
    return underwater / len(curve) * 100.0


def _pain_index(curve: list) -> float:
    """Pain Index of the equity curve, in percent.

    The mean percentage drawdown at every point: how far below its
    running peak equity sat on a typical candle. It complements the
    Ulcer Index (the RMS of the same depths): Ulcer squares each depth
    so deep drawdowns dominate, while Pain weights every underwater
    candle equally, so the gap between the two exposes whether pain
    came from a few deep dips (Ulcer >> Pain) or a long shallow bleed
    (Ulcer ~= Pain). Pain can never exceed Ulcer for the same curve.
    A curve that never dips below its running peak reports 0.0.
    """
    if not curve:
        return 0.0
    peak, depth_sum = -math.inf, 0.0
    for _, eq in curve:
        peak = max(peak, eq)
        if peak > 0:
            depth_sum += (1.0 - eq / peak) * 100.0
    return depth_sum / len(curve)


def _pain_ratio(curve: list) -> float:
    """Pain ratio: annualized return divided by the Pain Index.

    Martin divides by the Ulcer Index (RMS depth), so a few deep dips
    dominate the denominator. The Pain ratio divides by the Pain Index
    (mean depth) instead, charging equally for every underwater candle:
    a long shallow bleed that Martin forgives still drags this ratio
    down. Because Pain <= Ulcer, Pain ratio >= Martin for a positive
    return (and more negative for a losing curve). Annualization
    matches _calmar/_martin (curve time span). A curve that never dips
    (Pain 0) or has no time span reports 0.0, matching the other
    conventions, rather than infinity.
    """
    if len(curve) < 2:
        return 0.0
    (t0, start), (t1, final) = curve[0], curve[-1]
    span_years = (t1 - t0) / (365 * 86400)
    pain = _pain_index(curve) / 100.0
    if span_years <= 0 or start <= 0 or pain <= 0:
        return 0.0
    annualized = (final / start) ** (1.0 / span_years) - 1.0 if final > 0 else -1.0
    return annualized / pain


def _martin(curve: list) -> float:
    """Martin ratio: annualized return divided by the Ulcer Index.

    Calmar divides by the single worst drawdown, so a brief spike down
    and a long shallow bleed with the same trough score alike. The
    Martin ratio divides by the Ulcer Index instead — the RMS drawdown
    depth over the whole curve — rewarding return earned without
    sitting underwater. Annualization matches _calmar (curve time
    span). A curve that never dips (Ulcer 0) or has no time span has
    no defined ratio and reports 0.0, matching the other conventions,
    rather than infinity.
    """
    if len(curve) < 2:
        return 0.0
    (t0, start), (t1, final) = curve[0], curve[-1]
    span_years = (t1 - t0) / (365 * 86400)
    ulcer = _ulcer_index(curve) / 100.0
    if span_years <= 0 or start <= 0 or ulcer <= 0:
        return 0.0
    annualized = (final / start) ** (1.0 / span_years) - 1.0 if final > 0 else -1.0
    return annualized / ulcer


def _calmar(curve: list) -> float:
    """Calmar ratio: annualized return divided by max drawdown depth.

    Sharpe penalizes upside volatility too; Calmar only asks how much
    return was earned per unit of worst peak-to-trough loss, which is
    the risk a grid operator actually feels. Annualization uses the
    curve's own time span, so hourly and daily runs of the same path
    agree. A curve with no drawdown (or no time span) has no defined
    ratio and reports 0.0, matching the flat-curve Sharpe convention,
    rather than infinity.
    """
    if len(curve) < 2:
        return 0.0
    (t0, start), (t1, final) = curve[0], curve[-1]
    span_years = (t1 - t0) / (365 * 86400)
    drawdown = abs(_metrics(curve)) / 100.0
    if span_years <= 0 or start <= 0 or drawdown <= 0:
        return 0.0
    annualized = (final / start) ** (1.0 / span_years) - 1.0 if final > 0 else -1.0
    return annualized / drawdown


def run_grid(candles, capital: float, cfg: GridConfig,
             breaker_ratio: float = 0.80, resume_ratio: float = 0.85) -> BacktestResult:
    _validate_candles_capital(candles, capital)
    _validate_breaker(breaker_ratio, resume_ratio)
    anchor = candles[0].close
    lo, hi = anchor * (1 - cfg.band_pct), anchor * (1 + cfg.band_pct)
    step = (hi - lo) / cfg.grids
    levels = [lo + step * i for i in range(cfg.grids + 1)]

    cash = capital
    lots = {}          # level index -> qty held (bought at that level)
    realized = 0.0
    fees = 0.0
    buys = sells = 0
    breaker_events = 0
    breaker_on = False
    curve, log = [], []
    prev_close = candles[0].close

    for c in candles:
        equity = cash + sum(q * c.close for q in lots.values())
        if not breaker_on and equity < capital * breaker_ratio:
            breaker_on = True
            breaker_events += 1
            log.append({"ts": c.ts, "type": "breaker_on", "equity": round(equity, 2)})
        elif breaker_on and equity >= capital * resume_ratio:
            breaker_on = False
            log.append({"ts": c.ts, "type": "breaker_off", "equity": round(equity, 2)})

        # sells first: lot bought at level i sells when price reaches level i+1
        for i in sorted(list(lots.keys())):
            if i + 1 <= cfg.grids and c.high >= levels[i + 1]:
                qty = lots.pop(i)
                proceeds = qty * levels[i + 1]
                fee = proceeds * cfg.fee_rate
                cash += proceeds - fee
                fees += fee
                realized += proceeds - fee - qty * levels[i]
                sells += 1
                log.append({"ts": c.ts, "type": "sell", "level": i + 1,
                            "price": round(levels[i + 1], 6), "qty": round(qty, 6)})
        # buys: price crosses down through level i (and candle low touches it)
        if not breaker_on:
            for i in range(cfg.grids + 1):
                if i in lots or i == cfg.grids:
                    continue
                if prev_close > levels[i] >= c.low and cash >= cfg.per_grid_usd:
                    spend = cfg.per_grid_usd
                    fee = spend * cfg.fee_rate
                    qty = (spend - fee) / levels[i]
                    cash -= spend
                    fees += fee
                    lots[i] = qty
                    buys += 1
                    log.append({"ts": c.ts, "type": "buy", "level": i,
                                "price": round(levels[i], 6), "qty": round(qty, 6)})
        prev_close = c.close
        curve.append([c.ts, round(cash + sum(q * c.close for q in lots.values()), 2)])

    final = curve[-1][1]
    return BacktestResult(
        strategy=f"grid ±{int(cfg.band_pct*100)}% / {cfg.grids} grids",
        initial_usd=capital, final_equity=final,
        total_return_pct=round((final / capital - 1) * 100, 2),
        max_drawdown_pct=round(_metrics(curve), 2),
        trades=buys + sells, buys=buys, sells=sells,
        realized_grid_profit=round(realized, 2), fees_paid=round(fees, 2),
        breaker_events=breaker_events, sharpe_ratio=round(_sharpe(curve), 2),
        calmar_ratio=round(_calmar(curve), 2),
        sortino_ratio=round(_sortino(curve), 2),
        annualized_volatility_pct=round(_annualized_volatility_pct(curve), 2),
        omega_ratio=round(_omega(curve), 2),
        ulcer_index_pct=round(_ulcer_index(curve), 2),
        martin_ratio=round(_martin(curve), 2),
        pain_index_pct=round(_pain_index(curve), 2),
        pain_ratio=round(_pain_ratio(curve), 2),
        underwater_time_pct=round(_underwater_time_pct(curve), 2),
        max_drawdown_days=round(_max_drawdown_days(curve), 2),
        equity_curve=curve, trade_log=log)


def run_dca(candles, capital: float, daily_usd: float = 50.0,
            fee_rate: float = 0.0025, breaker_ratio: float = 0.80,
            resume_ratio: float = 0.85) -> BacktestResult:
    _validate_candles_capital(candles, capital)
    _validate_fee_rate(fee_rate)
    _validate_breaker(breaker_ratio, resume_ratio)
    if not math.isfinite(daily_usd) or daily_usd <= 0:
        raise ValueError(f"daily_usd must be > 0, got {daily_usd}")
    cash, qty, fees, buys = capital, 0.0, 0.0, 0
    breaker_on, breaker_events = False, 0
    curve, log = [], []
    last_day = None
    for c in candles:
        day = c.ts // 86400
        equity = cash + qty * c.close
        if not breaker_on and equity < capital * breaker_ratio:
            breaker_on, breaker_events = True, breaker_events + 1
            log.append({"ts": c.ts, "type": "breaker_on", "equity": round(equity, 2)})
        elif breaker_on and equity >= capital * resume_ratio:
            breaker_on = False
            log.append({"ts": c.ts, "type": "breaker_off", "equity": round(equity, 2)})
        if day != last_day:
            last_day = day
            if not breaker_on and cash >= daily_usd:
                fee = daily_usd * fee_rate
                qty += (daily_usd - fee) / c.close
                cash -= daily_usd
                fees += fee
                buys += 1
                log.append({"ts": c.ts, "type": "buy", "price": c.close,
                            "qty": round((daily_usd - fee) / c.close, 6)})
        curve.append([c.ts, round(cash + qty * c.close, 2)])
    final = curve[-1][1]
    return BacktestResult(
        strategy=f"DCA ${daily_usd:g}/day", initial_usd=capital,
        final_equity=final, total_return_pct=round((final / capital - 1) * 100, 2),
        max_drawdown_pct=round(_metrics(curve), 2), trades=buys, buys=buys,
        sells=0, realized_grid_profit=0.0, fees_paid=round(fees, 2),
        breaker_events=breaker_events, sharpe_ratio=round(_sharpe(curve), 2),
        calmar_ratio=round(_calmar(curve), 2),
        sortino_ratio=round(_sortino(curve), 2),
        annualized_volatility_pct=round(_annualized_volatility_pct(curve), 2),
        omega_ratio=round(_omega(curve), 2),
        ulcer_index_pct=round(_ulcer_index(curve), 2),
        martin_ratio=round(_martin(curve), 2),
        pain_index_pct=round(_pain_index(curve), 2),
        pain_ratio=round(_pain_ratio(curve), 2),
        underwater_time_pct=round(_underwater_time_pct(curve), 2),
        max_drawdown_days=round(_max_drawdown_days(curve), 2),
        equity_curve=curve, trade_log=log)


def run_buy_hold(candles, capital: float, fee_rate: float = 0.0025) -> BacktestResult:
    _validate_candles_capital(candles, capital)
    _validate_fee_rate(fee_rate)
    fee = capital * fee_rate
    qty = (capital - fee) / candles[0].close
    curve = [[c.ts, round(qty * c.close, 2)] for c in candles]
    final = curve[-1][1]
    return BacktestResult(
        strategy="buy & hold", initial_usd=capital, final_equity=final,
        total_return_pct=round((final / capital - 1) * 100, 2),
        max_drawdown_pct=round(_metrics(curve), 2), trades=1, buys=1, sells=0,
        realized_grid_profit=0.0, fees_paid=round(fee, 2), breaker_events=0, sharpe_ratio=round(_sharpe(curve), 2),
        calmar_ratio=round(_calmar(curve), 2),
        sortino_ratio=round(_sortino(curve), 2),
        annualized_volatility_pct=round(_annualized_volatility_pct(curve), 2),
        omega_ratio=round(_omega(curve), 2),
        ulcer_index_pct=round(_ulcer_index(curve), 2),
        martin_ratio=round(_martin(curve), 2),
        pain_index_pct=round(_pain_index(curve), 2),
        pain_ratio=round(_pain_ratio(curve), 2),
        underwater_time_pct=round(_underwater_time_pct(curve), 2),
        max_drawdown_days=round(_max_drawdown_days(curve), 2),
        equity_curve=curve, trade_log=[])
