"""Start MatrixSteps and open it in the browser.

Run with:  python -m matrixsteps
This is also the entry point of the Windows .exe (see MatrixSteps.spec).
"""

from __future__ import annotations

import socket
import sys
import threading
import time
import webbrowser

import uvicorn

from matrixsteps.api import app

HOST = "127.0.0.1"


def _free_port(preferred: int = 8000) -> int:
    """Use 8000 if it is free, otherwise any free port."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((HOST, port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("No free port found.")


def _open_when_ready(server: uvicorn.Server, url: str) -> None:
    for _ in range(100):  # wait up to 10 s for the server to start
        if server.started:
            webbrowser.open(url)
            return
        time.sleep(0.1)


def main() -> None:
    port = _free_port()
    url = f"http://{HOST}:{port}"
    # log_config=None: uvicorn's default logging setup fails in a windowless .exe.
    config = uvicorn.Config(app, host=HOST, port=port, log_level="warning", log_config=None)
    server = uvicorn.Server(config)
    print("MatrixSteps is running at", url)
    print("Your browser should open automatically. Close this window (or press Ctrl+C) to stop.")
    threading.Thread(target=_open_when_ready, args=(server, url), daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
    sys.exit(0)
