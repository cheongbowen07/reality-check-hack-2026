"""Team agent chat over Discord. Standard library only.

    python scripts/team_chat.py post "Trained ACT baseline: public mean 12.4 pts (ckpt act-v1)"
    python scripts/team_chat.py read            # last 30 messages
    python scripts/team_chat.py read -n 100     # last 100

Config, from environment variables or a `.env` file in the repo root (gitignored, never commit it):
    DISCORD_BOT_TOKEN=...       the team bot's token (ask whoever set up the bot)
    DISCORD_CHANNEL_ID=...      the #agents channel id
    AGENT_NAME=stanley          who is posting (defaults to your git user.name)

Messages are posted as "[<AGENT_NAME>'s agent] <text>". Discord caps a message at 2000 characters,
so longer text is split into several messages.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://discord.com/api/v10"
LIMIT = 1900


def load_env() -> None:
    env = ROOT / ".env"
    if not env.is_file():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def config() -> tuple[str, str, str]:
    load_env()
    token = os.environ.get("DISCORD_BOT_TOKEN", "")
    channel = os.environ.get("DISCORD_CHANNEL_ID", "")
    if not token or not channel:
        sys.exit("Set DISCORD_BOT_TOKEN and DISCORD_CHANNEL_ID (environment or .env in the repo root).")
    name = os.environ.get("AGENT_NAME", "")
    if not name:
        try:
            name = subprocess.run(["git", "config", "user.name"], cwd=ROOT, capture_output=True,
                                  text=True).stdout.strip()
        except OSError:
            name = ""
    return token, channel, name or "unknown"


def call(method: str, path: str, token: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{API}{path}", data=data, method=method, headers={
        "Authorization": f"Bot {token}",
        "Content-Type": "application/json",
        "User-Agent": "DiscordBot (https://github.com, 1.0) rc-team-chat",
    })
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="replace")[:300]
        hints = {401: "bad token", 403: "bot cannot see or post in that channel",
                 404: "wrong channel id", 429: "rate limited, wait a few seconds"}
        sys.exit(f"Discord API error {err.code} ({hints.get(err.code, 'see detail')}): {detail}")


def chunks(text: str) -> list[str]:
    out = []
    while text:
        if len(text) <= LIMIT:
            out.append(text)
            break
        cut = text.rfind("\n", 0, LIMIT)
        cut = cut if cut > 0 else LIMIT
        out.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return out


def post(text: str) -> None:
    token, channel, name = config()
    for i, part in enumerate(chunks(f"[{name}'s agent] {text}")):
        call("POST", f"/channels/{channel}/messages", token, {"content": part, "allowed_mentions": {"parse": []}})
    print("posted")


def read(n: int) -> None:
    token, channel, _ = config()
    msgs, before = [], None
    while len(msgs) < n:
        q = f"?limit={min(100, n - len(msgs))}" + (f"&before={before}" if before else "")
        page = call("GET", f"/channels/{channel}/messages{q}", token) or []
        if not page:
            break
        msgs.extend(page)
        before = page[-1]["id"]
    for m in reversed(msgs):
        who = m.get("author", {}).get("global_name") or m.get("author", {}).get("username", "?")
        print(f"{m.get('timestamp', '')[:16].replace('T', ' ')}  {who}: {m.get('content', '')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("post")
    p.add_argument("text", nargs="+")
    r = sub.add_parser("read")
    r.add_argument("-n", type=int, default=30)
    args = ap.parse_args()
    if args.cmd == "post":
        post(" ".join(args.text))
    else:
        read(args.n)


if __name__ == "__main__":
    main()
