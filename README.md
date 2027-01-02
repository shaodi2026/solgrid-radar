# SolGrid Radar — Solana Grid Backtest & Risk Radar

A paper-trading lab for Solana tokens. Pick a token, read its risk radar, then
compare four disciplined strategies on the same price history: a wide grid
(±40%), an active grid (±20%), daily DCA, and buy & hold — all with fees and a
−20% equity circuit breaker. Built for the Superteam Earn **Long Tail: Trading
& Financial Markets** hackathon (CoinGecko data). This project was created
during the hackathon window; strategy ideas were informed by the author's
prior BTC grid/DCA simulation research, but all code here is new.

> Paper trading only. No orders are placed, no wallet is connected, and
> nothing here is investment advice. Backtests do not predict future returns.

## What it does

- **Grid backtest (A/B bands).** Starts from cash, buys one lot when price
  crosses down through a grid level, sells it one level up. 20 grids,
  configurable band (±40% / ±20%), per-grid size and fee (default 0.25%/side,
  a typical DEX swap fee). Reports return, max drawdown, longest drawdown
  duration in days (peak to recovery, or to the end of the series if equity
  never recovers — how long capital stayed underwater, not just how deep),
  annualized Sharpe ratio (zero risk-free rate, scaled by the median candle
  interval so hourly and daily runs stay comparable), Calmar ratio
  (annualized return per unit of max drawdown — return earned for the worst
  peak-to-trough loss actually endured; 0.0 when there was no drawdown),
  Sortino ratio (like Sharpe but only downside deviation counts, so sharp
  up-moves are not penalized as risk; 0.0 when there was no down step),
  annualized volatility in percent (the raw equity swing size the ratios
  fold away, so per-grid capital can be sized against it),
  Omega ratio (total upside over total downside across steps at a 0%
  threshold — 1.0 is break-even, above 1.0 gains outweigh losses; exposes
  the win/loss asymmetry Sharpe hides; 0.0 when there was no down step),
  Ulcer Index in percent (root-mean-square drawdown depth at every point,
  so a brief deep dip scores lower than the same depth held for weeks —
  the typical underwater depth max drawdown and duration each miss),
  Martin ratio (annualized return per unit of Ulcer Index — like Calmar
  but charging for typical underwater depth, not only the worst trough;
  0.0 when equity never dipped), Pain Index in percent (mean drawdown
  depth at every point — how far underwater equity sat on a typical
  candle; unlike the Ulcer Index it weights shallow and deep dips
  equally, so Ulcer well above Pain means a few deep dips while the two
  close together means a long shallow bleed), Pain ratio (annualized
  return per unit of Pain Index — like Martin but charging equally for
  every underwater candle, so a long shallow bleed is not forgiven;
  0.0 when equity never dipped), underwater time in percent (share of
  candles equity sat below its running peak — how often it was
  underwater at all, which depth and longest-stretch metrics miss;
  read beside max drawdown days to separate chronic small dips from
  one long lock-up), trade count, realized
  grid profit and fees paid. DCA and buy & hold report the same metrics.
- **Daily DCA** and **buy & hold** baselines on the identical series, so the
  grid has to earn its complexity.
- **Circuit breaker.** If total equity falls below 80% of starting capital,
  new buys pause (sells continue) until equity recovers to 85% — hysteresis
  so equity hovering at the line cannot toggle buys on and off. The same
  −20% rule the author runs on a live BTC simulation portfolio.
- **Risk radar (0–100, higher = riskier).** Five explainable factors:
  volatility (30), pool liquidity (25), market cap (15), window drawdown (15),
  top-10 holder concentration (15). Each factor shows its subscore and a plain
  -language warning when it dominates. Invalid inputs (empty price history,
  non-positive prices, negative market cap/liquidity, holder share outside
  0–100%, out-of-order timestamps) are rejected with a clear error instead of
  being clamped into a plausible-looking score. Volatility annualizes from
  the actual candle interval and 24h turnover sums only the trailing day, so
  daily candles score correctly instead of being read as hourly ones.

## Demo

- **Video walkthrough (2 min):** [demo/solgrid-demo.mp4](demo/solgrid-demo.mp4)
- **Online dashboard:** https://shaodi2026.github.io/solgrid-radar/ (static snapshot of the live backtest results; data attributed to CoinGecko)

## MCP server (for AI agents)

`src/mcp_server.py` exposes the backtester and risk radar as Model Context
Protocol tools over stdio, so agents can call them directly:

- `backtest_token` — grid (±40%/±20%), DCA and buy&hold comparison with fees
- `risk_score` — five-factor token risk score with subscores

```bash
python3 src/mcp_server.py   # stdio JSON-RPC; add to your MCP client config
```

Paper trading only — the server has no wallet, signing, or order code paths.
Requests are validated before any data loads: unknown tools, misspelled
argument names, a non-boolean `live` flag and boolean/non-finite numbers
are rejected instead of silently coerced, and malformed JSON returns a
JSON-RPC parse error without killing the server.

## How CoinGecko API is used

CoinGecko is the product's data core. The API key is read from the
`COINGECKO_API_KEY` environment variable only (never committed), and
`COINGECKO_PLAN` selects the matching host/header pair: Demo keys use
`https://api.coingecko.com/api/v3` + `x-cg-demo-api-key`; paid plans
(Analyst/Lite/Pro — the hackathon key is Analyst) use
`https://pro-api.coingecko.com/api/v3` + `x-cg-pro-api-key`. A `/key`
preflight verifies the key/plan pair before any data calls. An unknown
`COINGECKO_PLAN` value is rejected up front instead of silently falling
back to the demo host, where a paid key would fail with a misleading 401.

- `GET /coins/{id}/market_chart` — 90 days of hourly price history (backtest input)
- `GET /coins/markets` — market cap / volume snapshot (risk factor)
- `GET /onchain/networks/solana/tokens/{mint}?include=top_pools` — most liquid pool
- `GET /onchain/networks/solana/pools/{pool_address}/ohlcv/hour` — pool OHLCV
  used for backtests and the liquidity factor

All market data shown in the dashboard is attributed to CoinGecko in the UI.
Without an API key the project runs on deterministic **synthetic fixtures**
(clearly labeled in the UI) so the full pipeline works offline; `--live`
swaps in real CoinGecko data. Fixture coverage spans four risk profiles —
SOL (large cap), JUP (mid-cap aggregator), BONK (high-volatility memecoin)
and RAY (smaller DEX-governance token with the highest top-10 holder
concentration) — so each risk factor has a fixture where it visibly moves
the score. The live findings table below is the earlier three-token
snapshot and is kept as recorded. Fixture files are validated on load
(symbol/key match, finite non-negative market inputs, OHLC bracketing,
strictly increasing timestamps), so a hand-edited or truncated
`data/fixtures.json` fails immediately with the offending token and field
named instead of producing plausible-looking garbage downstream.

## How Solana is used

Solana integration is read-only JSON-RPC against a public endpoint by
default (`SOLANA_RPC_URL` can point elsewhere):

- `getTokenSupply` + `getTokenLargestAccounts` — top-10 holder share
  (the concentration factor of the risk radar). Zero/missing supply fails
  loudly instead of reporting a safest-looking 0.0 share, and slot skew
  between the two calls is clamped to a share of at most 1.0
- `getAccountInfo` — mint account sanity check

Pool discovery goes through CoinGecko's onchain endpoints for the Solana
network. No wallet connection, no signing, no transactions — ever. Paper
trading only.

## Run it

```bash
python3 src/run_backtest.py            # offline, synthetic fixtures
python3 tests/test_engine.py           # self-tests (32 checks)

export COINGECKO_API_KEY=your_key      # never commit this
export COINGECKO_PLAN=analyst          # hackathon key; use demo for Demo keys
python3 src/run_backtest.py --live     # real CoinGecko + Solana RPC data
```

Strategy parameters are CLI options — run `python3 src/run_backtest.py --help`
for the full list. Defaults reproduce the reference setup ($10,000 capital,
20 grids, $150/grid, $50/day DCA, 0.25% fee, breaker 80%/85%). Example:
`python3 src/run_backtest.py --capital 5000 --grids 30 --fee-rate 0.001`
runs the same A/B comparison at half capital with a denser grid and lower
fees. Out-of-range combinations (e.g. `--resume` not above `--breaker`) are
rejected up front with a clear error. `--token SYMBOL` (repeatable,
case-insensitive) restricts the run to a subset, e.g.
`python3 src/run_backtest.py --token SOL --token RAY`; unknown symbols fail
fast listing what is available, and in `--live` mode unselected tokens are
not fetched at all, saving CoinGecko/RPC quota.

Then open `web/index.html` in a browser (works from `file://`, no server or
CDN needed). Results are also written to `data/results.json`.

## Screenshots

Dashboard overview, risk radar, and strategy comparison (live CoinGecko data):

![Strategy returns](docs/strategy-returns.png)
![Risk scores](docs/risk-scores.png)
![Equity curves](docs/equity-curves.png)

## Findings from the live run (CoinGecko data, 90 days, $10,000 paper capital, 0.25%/side fees)

Live results (`data/results.json`, mode `live`) for SOL, JUP, and BONK:

| Token | Risk score | Grid ±40% | Grid ±20% | DCA $50/day | Buy & hold |
|---|---|---|---|---|---|
| SOL | 21.3 (B) | −6.75% | −10.94% | −15.20% | −40.41% |
| JUP | 36.3 (B) | +0.58% | −0.26% | −3.15% | −24.47% |
| BONK | 41.3 (C) | −2.31% | −5.31% | −4.36% | −36.13% |

- In a falling market the wide grid lost far less than buy & hold on all three tokens — but "lost less" is not "made money": only JUP's wide grid finished positive, by +0.58%. Completed grid round-trips realize profit; unsold inventory in a downtrend decides the total.
- The wide band (±40%) beat the active band (±20%) on every token: slower capital deployment, fewer trades, and roughly half the fees (e.g. SOL: 38 trades / $14.42 fees vs 90 trades / $33.97).
- Max drawdown tells the same story: SOL buy & hold −56.64% vs wide grid −9.02%.
- The −20% circuit breaker never fired in this window because grid equity stayed above the line; it remains a guardrail for deeper crashes, not a return source. DCA frequency barely mattered; entry cost and final price did.

## Limitations

- Fill model: touching a grid level fills the lot. No slippage, no partial
  fills, no MEV — live DEX results will be worse, especially in thin pools
  (the risk radar penalizes those).
- Public Solana RPC is rate-limited; set `SOLANA_RPC_URL` for heavier use.
- CoinGecko rate limits: Demo ~30 calls/min; Analyst 500 calls/min and
  500K monthly credits. Onchain OHLCV history is capped at 6 months per call.

## Layout

```
src/engine.py           grid / DCA / buy&hold backtests + circuit breaker
src/risk.py             risk radar scoring
src/coingecko_client.py CoinGecko API (env-key only)
src/solana_rpc.py       read-only Solana JSON-RPC
src/fixtures.py         deterministic synthetic data for offline runs
src/run_backtest.py     CLI: writes data/results.json + web/data.js
web/                    zero-dependency static dashboard
tests/                  self-tests
```
