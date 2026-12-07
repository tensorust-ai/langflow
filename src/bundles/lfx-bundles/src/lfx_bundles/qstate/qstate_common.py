"""Shared HTTP plumbing for the qstate components.

qstate is a swap quote and post-quantum notary API for AI agents, run by Tensorust.
These components call only its free endpoints on the fixed host
``https://qstate.tensorust.com``: swap quotes, swap receipts and receipt
verification. None of them needs an API key, holds a wallet, or signs or sends
anything. A swap quote returns an unsigned transaction for the user's own wallet,
and nothing moves until that wallet signs and sends it.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Context, Decimal, localcontext
from typing import Any

import httpx

API_BASE_URL = "https://qstate.tensorust.com"
DOCUMENTATION_URL = "https://qstate.tensorust.com/"
USER_AGENT = "langflow-qstate"
DEFAULT_TIMEOUT_SECONDS = 60.0

# Chains a quote can sell on. Bitcoin is sold through a THORChain deposit address.
QUOTE_CHAINS = [
    "ethereum",
    "base",
    "arbitrum",
    "optimism",
    "polygon",
    "bsc",
    "avalanche",
    "linea",
    "solana",
    "bitcoin",
]
# Chains a swap receipt can be read from (EVM transactions and CoW orders, Solana signatures).
RECEIPT_CHAINS = QUOTE_CHAINS[:-1]
SWAP_SOURCES = ["best", "0x", "kyberswap", "velora", "cow", "jupiter", "relay", "lifi", "debridge", "thorchain"]

# Upper bound on the response text echoed into an error message.
_ERROR_DETAIL_LIMIT = 300
# A receipt with its two signatures is about 75 KB of JSON.
MAX_JSON_INPUT_CHARS = 400_000
_MAX_DECIMALS = 255
_AMOUNT_PRECISION = 400
# JavaScript prints integral numbers below 1e21 without a fraction.
_JS_INTEGER_LIMIT = 1e21
_STATUS_LABELS = {
    429: "qstate rate limit exceeded (429); try again shortly",
    451: "qstate refused the request because an address in it is on the OFAC SDN list (451)",
}


class QstateAPIError(Exception):
    """A qstate request failed; the message is safe to show in the component output."""


def _error_message(response: httpx.Response) -> str:
    detail = ""
    try:
        body = response.json()
    except ValueError:
        detail = response.text.strip()
    else:
        if isinstance(body, dict):
            detail = str(body.get("error") or body.get("message") or "")
    detail = detail[:_ERROR_DETAIL_LIMIT]
    label = _STATUS_LABELS.get(response.status_code, f"qstate API error ({response.status_code})")
    return f"{label}: {detail}" if detail else label


def qstate_post(
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    params: dict[str, str] | None = None,
    result_on_error_key: str | None = None,
) -> dict[str, Any]:
    """POST ``payload`` to a qstate endpoint and return the JSON body.

    Args:
        path: Endpoint path on the fixed qstate host.
        payload: The JSON body.
        timeout: Seconds to wait for an answer.
        params: Optional query parameters.
        result_on_error_key: When an error status carries a JSON object with this key,
            return the object as a result instead of raising (``valid`` for verification).

    Raises:
        QstateAPIError: On a transport error, a non-2xx status, or a body that is not a JSON object.
    """
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.request("POST", f"{API_BASE_URL}{path}", params=params, json=payload, headers=headers)
    except httpx.TimeoutException as exc:
        msg = f"qstate request timed out after {timeout:g} seconds."
        raise QstateAPIError(msg) from exc
    except httpx.RequestError as exc:
        msg = f"Could not reach the qstate API: {type(exc).__name__}: {exc}"
        raise QstateAPIError(msg) from exc
    try:
        body = response.json()
    except ValueError:
        body = None
    if not response.is_success:
        if result_on_error_key and isinstance(body, dict) and result_on_error_key in body:
            return body
        raise QstateAPIError(_error_message(response))
    if body is None:
        msg = "qstate API returned a response that is not JSON."
        raise QstateAPIError(msg)
    if not isinstance(body, dict):
        msg = "qstate API returned an unexpected response shape."
        raise QstateAPIError(msg)
    return body


def parse_json_object(value: Any, label: str) -> dict[str, Any]:
    """Parse a JSON object from text (or accept a dict), or raise a readable error."""
    if isinstance(value, dict):
        return value
    text = str(value or "").strip()
    if not text:
        msg = f"Enter the {label} as JSON."
        raise QstateAPIError(msg)
    if len(text) > MAX_JSON_INPUT_CHARS:
        msg = f"The {label} is too large ({len(text)} characters; the limit is {MAX_JSON_INPUT_CHARS})."
        raise QstateAPIError(msg)
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        msg = f"The {label} is not valid JSON: {exc}"
        raise QstateAPIError(msg) from exc
    if not isinstance(parsed, dict):
        msg = f"The {label} must be a JSON object."
        raise QstateAPIError(msg)
    return parsed


def format_amount(side: Any) -> str:
    """Render ``{"amount", "decimals", "symbol"}`` in whole units, such as ``0.01 ETH``.

    Without ``decimals`` the amount is left in base units and labelled as such.
    """
    if not isinstance(side, dict):
        return "?"
    amount = str(side.get("amount") or "?")
    symbol = str(side.get("symbol") or side.get("token") or "")
    decimals = side.get("decimals")
    if isinstance(decimals, int) and 0 <= decimals <= _MAX_DECIMALS and amount.isascii() and amount.isdigit():
        # Token amounts run to 78 digits; the default 28-digit context would round them.
        with localcontext(Context(prec=_AMOUNT_PRECISION)):
            whole = format(Decimal(amount).scaleb(-decimals).normalize(), "f")
        return f"{whole} {symbol}".strip()
    return f"{amount} base units of {symbol}" if symbol else f"{amount} base units"


def canonical_json(value: Any) -> str:
    """Serialize like the qstate service's ``canonicalJson``: sorted keys, no whitespace, raw non-ASCII."""
    if isinstance(value, dict):
        items = (f"{json.dumps(str(key), ensure_ascii=False)}:{canonical_json(value[key])}" for key in sorted(value))
        return "{" + ",".join(items) + "}"
    if isinstance(value, list):
        return "[" + ",".join(canonical_json(item) for item in value) + "]"
    if isinstance(value, float) and value.is_integer() and abs(value) < _JS_INTEGER_LIMIT:
        return str(int(value))
    return json.dumps(value, ensure_ascii=False)


def record_sha256(record: dict[str, Any]) -> str:
    """The SHA-256 a qstate swap receipt signs: the hex digest of the record's canonical JSON."""
    return hashlib.sha256(canonical_json(record).encode("utf-8")).hexdigest()
