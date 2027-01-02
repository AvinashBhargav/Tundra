"""Managed key flags shared by the terminal and the standalone server."""

import argparse


def add_options(parser):
    parser.add_argument("--auth", action="store_true", help="require managed API keys")
    parser.add_argument("--auth-dir", help="enable managed keys in this private directory")
    parser.add_argument("--admin-ui", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--admin-remote", action="store_true", help="allow remote administration over plain HTTP")
    parser.add_argument("--no-metering", action="store_true")
