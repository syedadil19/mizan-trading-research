"""P0 smoke test: read-only account query against Webull Malaysia (UAT or production read-only).

Places NO orders and never imports the Webull SDK directly: it goes through WebullAdapter, which is
the only module allowed to touch the SDK. Refuses unless WEBULL_ENV is 'uat' or 'prod_readonly'.
Credentials come from the environment or a git-ignored .env file (see .env.example).

    python scripts/smoke_test.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mizan.brokers.sdk_logging import LOG_FILE, log_directory  # noqa: E402
from mizan.brokers.webull_adapter import BrokerRequestError, WebullAdapter  # noqa: E402


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def mask(s: str) -> str:
    return s[:2] + "***" + s[-2:] if len(s) > 6 else "***"


def main() -> int:
    load_dotenv(ROOT / ".env")
    env = os.environ.get("WEBULL_ENV", "")
    if env not in ("uat", "prod_readonly"):
        print("Refusing: set WEBULL_ENV to 'uat' or 'prod_readonly' (no default; no trading env before P5).")
        return 2
    key, secret = os.environ.get("WEBULL_APP_KEY"), os.environ.get("WEBULL_APP_SECRET")
    if not key or not secret:
        print("Missing WEBULL_APP_KEY / WEBULL_APP_SECRET. Copy .env.example to .env and fill them in.")
        return 2

    cfg = yaml.safe_load((ROOT / "config" / "paper.yaml").read_text(encoding="utf-8"))
    api_host = cfg["hosts"]["uat" if env == "uat" else "prod"]["api"]
    try:
        broker = WebullAdapter(env, api_host, key, secret)
    except RuntimeError as e:
        print(f"Refusing: {e}")
        return 2
    print(f"env: {env}  host: {api_host}  key: {mask(key)}  (this script only reads; it never places orders)")
    print("If it pauses here, approve the sign-in request in the Webull app. SDK log (credentials masked): "
          f"{log_directory() / LOG_FILE}")

    try:
        resp = broker.list_accounts()  # first call may need one-time 2FA approval in the Webull app
    except BrokerRequestError as e:
        print(f"\nServer rejected the request: {e}")
        if e.status == 401:
            print("401 = key/secret not accepted on this host. Check the key belongs to this environment.")
        return 1
    print("HTTP status:", resp.status_code)
    data = resp.json()
    accounts = data if isinstance(data, list) else data.get("accounts", data)
    print("Accounts returned:", len(accounts) if hasattr(accounts, "__len__") else accounts)
    return 0 if resp.status_code == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
