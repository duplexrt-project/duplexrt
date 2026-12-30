"""Module entrypoint for launching the DuplexRT OpenAI-compatible HTTP/SSE server."""

from __future__ import annotations

import argparse

from .server import add_serve_arguments, run_serve_from_args


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m duplexrt.launch_server",
        description="Launch DuplexRT's OpenAI-compatible & stateful full-duplex HTTP/SSE server",
    )
    add_serve_arguments(parser)
    args = parser.parse_args()
    run_serve_from_args(args)


if __name__ == "__main__":
    main()
