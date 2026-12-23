"""Localhost-only HTTP/JSON server bridging external agents to `AgentController`."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from pysioviz.agent.controller import AgentController


def default_discovery_path() -> Path:
    """Return the per-user runtime discovery file path for auto-locating a live PysioViz server."""
    return Path.home() / '.pysioviz' / 'agent_server.json'


# Explicit route table: (METHOD, PATH) -> AgentController action name
ROUTES: Dict[Tuple[str, str], str] = {
    ('GET', '/status'): 'status',
    ('POST', '/play'): 'play',
    ('POST', '/play-to'): 'play_to',
    ('POST', '/pause'): 'pause',
    ('POST', '/toggle-play'): 'toggle_play',
    ('POST', '/speed'): 'speed',
    ('POST', '/seek'): 'seek',
    ('POST', '/step'): 'step',
    ('POST', '/overlays'): 'overlays',
    ('POST', '/snapshot'): 'snapshot',
    ('POST', '/anomalies'): 'anomalies',
    ('GET', '/notes'): 'notes_list',
    ('POST', '/notes'): 'notes_add',
    ('POST', '/notes/delete'): 'notes_delete',
    ('POST', '/notes/export'): 'notes_export',
    ('POST', '/notes/load'): 'notes_load',
    ('GET', '/transitions'): 'transitions_list',
    ('POST', '/transitions'): 'transitions_add',
    ('POST', '/transitions/delete'): 'transitions_delete',
    ('POST', '/transitions/clear'): 'transitions_clear',
    ('POST', '/transitions/save'): 'transitions_save',
    ('POST', '/transitions/load'): 'transitions_load',
    ('GET', '/aois'): 'aois_list',
    ('POST', '/aois/jump'): 'aois_jump',
    ('POST', '/aois'): 'aois_add',
    ('POST', '/aois/delete'): 'aois_delete',
    ('POST', '/aois/clear'): 'aois_clear',
    ('POST', '/aois/load'): 'aois_load',
    ('POST', '/aois/export'): 'aois_export',
}


class _AgentHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: Tuple[str, int], controller: AgentController):
        self.controller = controller
        super().__init__(server_address, _AgentRequestHandler)


class _AgentRequestHandler(BaseHTTPRequestHandler):
    server: _AgentHTTPServer  # type: ignore[assignment]

    def log_message(self, _format: str, *_args: Any) -> None:
        # Suppress noisy per-request stderr logging in desktop GUI mode
        return

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode('utf-8')
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get('Content-Length', '0') or '0')
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw.strip():
            return {}
        parsed = json.loads(raw.decode('utf-8'))
        if not isinstance(parsed, dict):
            raise ValueError('JSON request body must be an object.')
        return parsed

    def _handle(self, method: str) -> None:
        path = urlparse(self.path).path.rstrip('/') or '/'
        if method == 'GET' and path == '/health':
            self._send_json(200, {'ok': True, 'pid': os.getpid()})
            return

        action = ROUTES.get((method, path))
        if action is None:
            self._send_json(404, {'ok': False, 'error': f'Unknown route: {method} {path}'})
            return

        try:
            params = self._read_json_body() if method == 'POST' else {}
        except Exception as exc:
            self._send_json(400, {'ok': False, 'error': f'Invalid JSON body: {exc}'})
            return

        try:
            result = self.server.controller.dispatch(action, params)
            self._send_json(200, {'ok': True, 'data': result})
        except (ValueError, KeyError, FileNotFoundError) as exc:
            self._send_json(400, {'ok': False, 'error': str(exc)})
        except Exception as exc:
            self._send_json(500, {'ok': False, 'error': f'{type(exc).__name__}: {exc}'})

    def do_GET(self) -> None:
        self._handle('GET')

    def do_POST(self) -> None:
        self._handle('POST')


class AgentBridgeServer:
    """Manages a background `127.0.0.1` HTTP server and runtime discovery file."""

    def __init__(
        self,
        controller: AgentController,
        host: str = '127.0.0.1',
        port: int = 0,
        discovery_path: Optional[Path] = None,
        write_discovery: bool = True,
    ):
        if host not in ('127.0.0.1', 'localhost'):
            raise ValueError(f'AgentBridgeServer only binds to loopback (127.0.0.1), got {host!r}')
        self.controller = controller
        self.host = host
        self._requested_port = int(port)
        self.discovery_path = discovery_path or default_discovery_path()
        self._write_discovery = bool(write_discovery)
        self._httpd: Optional[_AgentHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        if self._httpd is None:
            return self._requested_port
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f'http://{self.host}:{self.port}'

    def start(self) -> str:
        """Start the daemon HTTP server and write the discovery file."""
        if self._httpd is not None:
            return self.url

        self._httpd = _AgentHTTPServer((self.host, self._requested_port), self.controller)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={'poll_interval': 0.2},
            daemon=True,
            name='PysioVizAgentBridgeServer',
        )
        self._thread.start()

        if self._write_discovery:
            try:
                self.discovery_path.parent.mkdir(parents=True, exist_ok=True)
                is_headless = bool(getattr(self.controller.window, '_is_headless', False))
                info = {
                    'url': self.url,
                    'host': self.host,
                    'port': self.port,
                    'pid': os.getpid(),
                    'mode': 'headless' if is_headless else 'live',
                    'session_path': getattr(self.controller.window, 'session_path', None),
                }
                self.discovery_path.write_text(json.dumps(info, indent=2), encoding='utf-8')
            except OSError:
                pass
        return self.url

    def stop(self) -> None:
        """Shut down the HTTP server and remove the discovery file if owned by this process."""
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

        if self._write_discovery and self.discovery_path.exists():
            try:
                data = json.loads(self.discovery_path.read_text(encoding='utf-8'))
                if data.get('pid') == os.getpid():
                    self.discovery_path.unlink(missing_ok=True)
            except Exception:
                pass
