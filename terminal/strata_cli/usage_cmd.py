"""Usage queries, streaming exports and local WAL maintenance."""

import re
import sys
from urllib.parse import urlencode

from strata_cli.keys_cmd import flags, local, remote


def register(sp):
    parser = sp.add_parser("usage", help="inspect or maintain usage data")
    flags(parser)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("summary", "requests", "export", "verify", "prune", "vacuum"):
        p = commands.add_parser(action)
        flags(p, True)
        if action in ("summary", "requests", "export"):
            p.add_argument("--key-id")
            p.add_argument("--model")
            p.add_argument("--from", type=int)
            p.add_argument("--to", type=int)
        if action == "requests":
            p.add_argument("--limit", type=int)
            p.add_argument("--cursor", type=int)
            p.add_argument("--request-id")
        if action == "summary":
            p.add_argument("--interval", choices=("hour", "day"), default="hour")
        if action == "export":
            p.add_argument("--format", choices=("csv", "jsonl"), default="jsonl")
        if action == "prune":
            p.add_argument("--days", type=int, default=30)
            p.add_argument("--hourly-days", type=int, default=400)


def usage(a):
    params = {
        k: getattr(a, k)
        for k in ("key_id", "model", "from", "to", "limit", "cursor", "request_id", "format", "interval")
        if getattr(a, k, None) is not None
    }
    if a.url is not None:
        if a.action not in ("summary", "requests", "export"):
            raise ValueError("maintenance commands require local access")
        if a.action == "requests" and params.keys() == {"request_id"}:
            if not re.fullmatch("[0-9a-f]{32}", a.request_id):
                raise ValueError("invalid request ID")
            row = remote(a, "GET", "usage/requests/" + a.request_id)
            return {"requests": [row], "next_cursor": None}
        path = "summary" if a.action == "summary" else "usage/" + a.action
        return remote(a, "GET", path + "?" + urlencode(params), stream=a.action == "export")
    from serve.metering import UsageStore

    auth, _ = local(a)
    store = UsageStore(auth, initialize=False)
    if a.action == "summary":
        return store.summary(params)
    if a.action == "requests":
        return store.page(params)
    if a.action == "verify":
        return store.verify()
    if a.action == "prune":
        if a.days < 0 or a.hourly_days < a.days:
            raise ValueError("hourly retention must cover raw retention")
        return store.prune(days=a.days, hourly_days=a.hourly_days)
    if a.action == "vacuum":
        return store.vacuum()
    if store.incomplete(params):
        print("Warning: incomplete export", file=sys.stderr)
    for line in store.export(params):
        sys.stdout.write(line)
