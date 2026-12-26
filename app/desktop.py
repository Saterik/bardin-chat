"""Desktop entry point: runs the local server and opens the native window.

On Windows ``pywebview`` uses the built-in WebView2 runtime. If it is not
available (or ``--no-window`` is passed), the default browser is opened.
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

import uvicorn


def _wait_for_server(url: str, timeout: float = 25.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.25)
    return False


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex((host, port)) != 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bardin Chat desktop app")
    parser.add_argument("--no-window", action="store_true", help="не открывать окно (только сервер)")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)

    from .config import load_settings

    settings = load_settings()
    host = args.host or settings.host or "127.0.0.1"
    if host in {"0.0.0.0", "::"}:
        host = "127.0.0.1"
    port = args.port or settings.port
    url = f"http://{host}:{port}"

    if not _port_free(host, port):
        # The server may already be running (e.g. started by Docker).
        if _wait_for_server(url, timeout=2):
            if not args.no_window:
                webbrowser.open(url)
            return 0
        print(f"Порт {port} занят другим приложением. Укажите другой PORT в .env или закройте программу.")
        return 1

    config = uvicorn.Config("app.api:app", host=host, port=port, log_level="info", access_log=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="uvicorn-server", daemon=True)
    thread.start()

    if not _wait_for_server(url):
        print("Сервер не запустился за отведённое время. Проверьте лог выше.")
        return 1

    if args.no_window:
        try:
            while thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        server.should_exit = True
        thread.join(timeout=5)
        return 0

    try:
        import webview  # type: ignore

        webview.create_window(
            "Bardin Chat — AI-агент поиска экспертов",
            url,
            width=1440,
            height=920,
            min_size=(1024, 700),
            background_color="#f2f0ea",
        )
        webview.start()
    except Exception as exc:  # noqa: BLE001
        print(f"Нативное окно недоступно ({type(exc).__name__}: {exc}); открываю в браузере.")
        webbrowser.open(url)
        try:
            while thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
