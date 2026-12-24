"""Search questions answered by a model that runs elsewhere, through an address on this computer.

`repoctx embed-server` listens there; every other repoctx process (such as the MCP servers of
several agents) sends its questions to it, so they share one model that stays loaded.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

MAX_BYTES = 200_000
TIMEOUT_S = 300  # long enough for the model to start again


class QueryServer(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, two servers could otherwise share a port
    daemon_threads = True

    def __init__(self, url: str, model: str, encode: Callable[[str], bytes]):
        super().__init__(("127.0.0.1", urlsplit(url).port or 0), _Handler)
        self.model = model
        self.encode = encode
        self.answered = 0
        self._count = threading.Lock()

    def count(self) -> None:
        with self._count:
            self.answered += 1

    def run(self, seconds: float) -> None:
        """Answer questions until the time is up, or until `stop` or Ctrl+C."""
        timer = threading.Timer(seconds, self.shutdown)
        timer.daemon = True
        timer.start()
        try:
            self.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            timer.cancel()


class _Handler(BaseHTTPRequestHandler):
    server: QueryServer

    def log_message(self, *args: object) -> None:
        pass  # never print questions

    def _reply(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        size = int(self.headers.get("Content-Length") or 0)
        # Asking for JSON keeps web pages out: a browser won't send that to another address.
        if self.headers.get("Content-Type") != "application/json" or size > MAX_BYTES:
            return self._reply(400, b"expected a small JSON request")
        request = json.loads(self.rfile.read(size) or b"{}")
        if self.path == "/stop":
            self._reply(200, b"stopping")
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return None
        if request.get("model") != self.server.model:
            return self._reply(409, f"this server runs {self.server.model}".encode())
        try:
            vector = self.server.encode(request["prompt"])
        except Exception as e:
            return self._reply(502, f"the model failed ({type(e).__name__})".encode())
        self.server.count()
        return self._reply(200, vector)


class QueryServerError(RuntimeError):
    pass


def _post(url: str, body: dict[str, str]) -> bytes:
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # it's on this computer
    try:
        with opener.open(request, timeout=TIMEOUT_S) as response:
            return response.read()
    except urllib.error.HTTPError as e:
        detail = e.read(500).decode(errors="replace")
        raise QueryServerError(f"the embedding server at {url} answered: {detail}") from None
    except OSError:
        raise QueryServerError(
            f"no embedding server answers at {url}; start it with `repoctx embed-server`"
        ) from None


def ask(url: str, model: str, prompt: str) -> bytes:
    return _post(f"{url}/embed", {"model": model, "prompt": prompt})


def stop(url: str) -> None:
    _post(f"{url}/stop", {})
