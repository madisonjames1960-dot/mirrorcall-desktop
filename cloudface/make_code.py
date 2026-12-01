"""Make an access code for a paying customer (run this on your own computer or the GPU server).

  python -m cloudface.make_code --server https://YOUR-POD-8000.proxy.runpod.net --customer "Acme Ltd" --hours 10 --days 30

Needs the same secret as the server:  set CLOUDFACE_SECRET=...   (keep it private)
"""
import argparse
import os
import sys

from .codes import make_code


def main():
    ap = argparse.ArgumentParser(description="Make a MirrorCall Cloud Face access code")
    ap.add_argument("--server", required=True, help="your Cloud Face server address (https://...)")
    ap.add_argument("--customer", required=True, help="customer name (for your records)")
    ap.add_argument("--hours", type=float, required=True, help="hours of use they paid for")
    ap.add_argument("--days", type=int, default=30, help="code expires after this many days")
    a = ap.parse_args()
    secret = os.environ.get("CLOUDFACE_SECRET", "")
    if len(secret) < 16:
        sys.exit("Set CLOUDFACE_SECRET first (the same secret your Cloud Face server uses).")
    code = make_code(secret, a.server, a.customer, a.hours, a.days)
    print(f"\nAccess code for {a.customer} ({a.hours:g} hours, {a.days} days):\n\n{code}\n")
    print("Send this code to the customer. They paste it in MirrorCall > Upgrades > Cloud Face.")


if __name__ == "__main__":
    main()
