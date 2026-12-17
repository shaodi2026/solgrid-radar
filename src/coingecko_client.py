"""CoinGecko API client (Demo and paid plans). Key is read from the
COINGECKO_API_KEY environment variable only; it is never written to code,
files or logs.

Plan handling (official docs): Demo keys use https://api.coingecko.com/api/v3
with header `x-cg-demo-api-key`; paid plans (Analyst, Lite, Pro, Enterprise)
use https://pro-api.coingecko.com/api/v3 with header `x-cg-pro-api-key`.
Set COINGECKO_PLAN=analyst for the hackathon Analyst key (or demo/lite/pro).
A key sent to the wrong host/header is rejected, so the plan must match.

Endpoints used:
- GET /coins/{id}/market_chart            historical price/mcap/volume
- GET /coins/markets                      market cap / volume snapshot
- GET /onchain/search/pools               find pools by token
- GET /onchain/networks/{network}/tokens/{address}   token + top pools
- GET /onchain/networks/{network}/pools/{pool_address}/ohlcv/{timeframe}
- GET /key                                plan/usage preflight (paid plans)

Without a key, callers fall back to local fixtures.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

DEMO_BASE = "https://api.coingecko.com/api/v3"
PRO_BASE = "https://pro-api.coingecko.com/api/v3"
PAID_PLANS = {"analyst", "lite", "pro", "enterprise", "basic", "paid"}
KNOWN_PLANS = PAID_PLANS | {"demo"}
OHLCV_TIMEFRAMES = {"minute", "hour", "day"}


def plan_config(plan: str) -> tuple[str, str]:
    """Return (base_url, auth_header_name) for a plan name.

    An empty plan means demo (the no-key default). Any other unknown name
    raises instead of silently falling back to the demo host: a typo such
    as COINGECKO_PLAN=analyist would otherwise send a paid key to the demo
    host and surface as a misleading HTTP 401 about the key itself.
    """
    name = (plan or "").strip().lower()
    if name in PAID_PLANS:
        return PRO_BASE, "x-cg-pro-api-key"
    if name in ("", "demo"):
        return DEMO_BASE, "x-cg-demo-api-key"
    raise ValueError(
        f"unknown CoinGecko plan {name!r}; expected one of "
        f"{', '.join(sorted(KNOWN_PLANS))}")


def _path_segment(value: str, label: str) -> str:
    """Validate an id/address for use as one URL path segment."""
    text = (value or "").strip() if isinstance(value, str) else ""
    if not text:
        raise ValueError(f"{label} must be a non-empty string")
    # Quote so an id containing '/' or '?' cannot rewrite the endpoint.
    return urllib.parse.quote(text, safe="")


def _positive_int(value, label: str, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be at most {maximum}")
    return value


class CoinGeckoClient:
    def __init__(self, api_key: str | None = None, plan: str | None = None):
        # Strip stray whitespace/newlines from env or shell exports; a
        # whitespace-only key counts as unconfigured, not as a credential.
        self.api_key = (api_key or os.environ.get("COINGECKO_API_KEY", "")).strip()
        self.plan = (plan or os.environ.get("COINGECKO_PLAN", "demo")).strip().lower()
        self.base, self.header = plan_config(self.plan)

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _get(self, path: str, params: dict | None = None) -> dict:
        if not self.configured:
            raise RuntimeError("COINGECKO_API_KEY not set; use fixture fallback")
        url = self.base + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={
            self.header: self.api_key, "accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise RuntimeError(
                    f"CoinGecko rejected the key (HTTP {exc.code}) on plan "
                    f"'{self.plan}' via {self.base}. Check COINGECKO_PLAN matches "
                    "the key: hackathon Analyst keys need COINGECKO_PLAN=analyst "
                    "(pro host + x-cg-pro-api-key); Demo keys need demo."
                ) from exc
            raise

    def key_usage(self) -> dict:
        """Plan/usage preflight (paid plans). Returns plan metadata, never the key."""
        return self._get("/key")

    def market_chart(self, coin_id: str, days: int = 90) -> dict:
        """Hourly granularity for 1-90 days; returns prices/market_caps/total_volumes."""
        coin = _path_segment(coin_id, "coin_id")
        return self._get(f"/coins/{coin}/market_chart",
                         {"vs_currency": "usd",
                          "days": _positive_int(days, "days", 3650)})

    def markets(self, coin_ids: list) -> list:
        if not isinstance(coin_ids, (list, tuple)) or not coin_ids:
            raise ValueError("coin_ids must be a non-empty list")
        ids = []
        for coin_id in coin_ids:
            text = coin_id.strip() if isinstance(coin_id, str) else ""
            if not text:
                raise ValueError("coin_ids must contain only non-empty strings")
            if text not in ids:  # dedupe, keep caller order
                ids.append(text)
        return self._get("/coins/markets", {
            "vs_currency": "usd", "ids": ",".join(ids),
            "price_change_percentage": "24h,7d"})

    def search_pools(self, query: str) -> dict:
        text = query.strip() if isinstance(query, str) else ""
        if not text:
            raise ValueError("query must be a non-empty string")
        return self._get("/onchain/search/pools", {"query": text})

    def token_top_pools(self, mint: str, network: str = "solana") -> dict:
        net = _path_segment(network, "network")
        token = _path_segment(mint, "mint")
        return self._get(f"/onchain/networks/{net}/tokens/{token}",
                         {"include": "top_pools"})

    def pool_ohlcv(self, pool_address: str, timeframe: str = "hour",
                   aggregate: int = 1, limit: int = 1000,
                   network: str = "solana") -> list:
        """Returns ohlcv_list rows: [ts, open, high, low, close, volume]."""
        if timeframe not in OHLCV_TIMEFRAMES:
            raise ValueError(
                f"timeframe must be one of {', '.join(sorted(OHLCV_TIMEFRAMES))}")
        net = _path_segment(network, "network")
        pool = _path_segment(pool_address, "pool_address")
        data = self._get(
            f"/onchain/networks/{net}/pools/{pool}/ohlcv/{timeframe}",
            {"aggregate": _positive_int(aggregate, "aggregate"),
             "limit": _positive_int(limit, "limit", 1000),
             "currency": "usd", "include_empty_intervals": "true"})
        return data.get("data", {}).get("attributes", {}).get("ohlcv_list", [])
