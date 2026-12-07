# Webull Malaysia OpenAPI notes

From documentation and support answers, November 2026. Not yet measured with real keys.

| Area | Finding |
|---|---|
| Instruments | US stocks and ETFs; no Bursa |
| SDK | Official Python SDK |
| Orders | Market, limit, stop, stop-limit; whole shares |
| Account | Balances, buying power, positions |
| Market data | Historical and real-time; real-time needs a separate entitlement |
| History | About 1,200 bars per request |
| Environments | No test environment, no read-only keys |

- The adapter uses `api.webull.com.my` (to be confirmed before the first call).
- Rate limits differ between sources; `brokers/limiter.py` uses the strictest.
- Fees and FX are inputs to the simulator, never constants.
