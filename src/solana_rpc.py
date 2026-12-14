"""Read-only Solana JSON-RPC helpers. No signing, no transactions, ever.

Public endpoint default: https://api.mainnet-beta.solana.com (rate-limited;
set SOLANA_RPC_URL to a private provider for heavier use).
Method reference: https://solana.com/docs/rpc/http.md
Methods used: getTokenSupply, getTokenLargestAccounts, getAccountInfo.

Holder-share hardening: supply and largest accounts come from two separate
RPC calls, so they can observe different slots. A zero/missing supply used
to return a 0.0 share -- the safest-looking concentration score -- instead
of failing; it now raises, and the live loader keeps its fixture share and
warns. A share marginally above 1.0 from slot skew is clamped to 1.0 so it
stays inside the [0, 1] range risk.score_token validates, instead of
crashing the whole live run. Amounts prefer uiAmountString (exact decimal)
and fall back to uiAmount; missing, negative or non-finite amounts raise
with context rather than a bare KeyError/TypeError.
"""
from __future__ import annotations

import json
import math
import os
import urllib.request

DEFAULT_RPC = "https://api.mainnet-beta.solana.com"


def _ui_amount(entry: dict, context: str) -> float:
    raw = entry.get("uiAmountString")
    if raw is None:
        raw = entry.get("uiAmount")
    if raw is None:
        raise ValueError(f"{context}: RPC entry has no uiAmountString/uiAmount: {entry!r}")
    try:
        amount = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: unparseable ui amount {raw!r}") from exc
    if not math.isfinite(amount) or amount < 0:
        raise ValueError(f"{context}: ui amount must be finite and >= 0, got {amount}")
    return amount


class SolanaRPC:
    def __init__(self, url: str | None = None):
        self.url = url or os.environ.get("SOLANA_RPC_URL", DEFAULT_RPC)

    def call(self, method: str, params: list) -> dict:
        if not method or not isinstance(method, str):
            raise ValueError(f"RPC method must be a non-empty string, got {method!r}")
        payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method,
                              "params": params}).encode("utf-8")
        req = urllib.request.Request(self.url, data=payload, headers={
            "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if not isinstance(body, dict):
            raise RuntimeError(f"RPC {method}: malformed response {body!r}")
        if "error" in body:
            raise RuntimeError(f"RPC error in {method}: {body['error']}")
        if "result" not in body:
            raise RuntimeError(f"RPC {method}: response has no result: {body!r}")
        return body["result"]

    def token_supply(self, mint: str) -> dict:
        return self.call("getTokenSupply", [mint])["value"]

    def top10_holder_share(self, mint: str) -> float:
        if not mint or not isinstance(mint, str) or not mint.strip():
            raise ValueError(f"mint must be a non-empty string, got {mint!r}")
        supply = _ui_amount(self.token_supply(mint), f"token supply for {mint}")
        if supply <= 0:
            raise ValueError(
                f"token supply for {mint} is {supply}; holder share is "
                "undefined, refusing to report 0.0 (safest-looking score)")
        largest = self.call("getTokenLargestAccounts", [mint])["value"]
        if not isinstance(largest, list):
            raise ValueError(
                f"getTokenLargestAccounts for {mint} returned "
                f"{type(largest).__name__}, expected a list")
        top10 = sum(_ui_amount(a, f"largest account for {mint}")
                    for a in largest[:10])
        # Clamp slot-skew overshoot: supply and largest accounts are read in
        # separate calls, so their ratio can land marginally above 1.0.
        return min(top10 / supply, 1.0)

    def mint_account(self, mint: str) -> dict:
        return self.call("getAccountInfo", [mint, {"encoding": "jsonParsed"}])["value"]
