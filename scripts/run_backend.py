"""Start the FastAPI backend locally. It also serves the built React dashboard on the same port.

    python scripts/run_backend.py                       # API + dashboard at http://localhost:8000
    python scripts/run_backend.py --agent-only          # only the missing-data agent page and its API
    python scripts/run_backend.py --reload              # auto-reload while editing code

    # live-reloading dashboard instead of the built one (second terminal):
    cd frontend && npm install && npm run dev           # → http://localhost:5173 (proxies /api to port 8000)

The server listens on 127.0.0.1 only, so it is not reachable from other machines. ``--host`` can widen that;
if you do, set ``--token`` (or $QADT_API_TOKEN) so every API call needs the token. Ctrl+C stops the server.
An optional local LLM for agent narratives: install Ollama yourself (https://ollama.com), run ``ollama serve``,
``ollama pull llama3.1``, and choose the model in System Settings. Without one, agents write deterministic text.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.request

from _cli import ROOT, configure, log, parser

ap = parser(__doc__)
ap.add_argument("--host", default="127.0.0.1", help="interface to listen on (default: this machine only)")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--token", default=None, help="require this API token on every /api call")
ap.add_argument("--reload", action="store_true", help="auto-reload on code changes (development)")
ap.add_argument("--agent-only", action="store_true",
                help="serve only the missing-data agent page, and only its API endpoints")
a = ap.parse_args()


def wait_for(url: str, seconds: int = 120) -> bool:
    for _ in range(seconds):
        try:
            urllib.request.urlopen(url, timeout=1)
            return True
        except Exception:
            time.sleep(1)
    return False


def _sigterm(*_):
    raise KeyboardInterrupt      # run the cleanup in main()'s finally block, so no child process is orphaned


def _port_in_use(host: str, port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex((host if host not in ("localhost",) else "127.0.0.1", port)) == 0


def main() -> int:
    signal.signal(signal.SIGTERM, _sigterm)
    signal.signal(signal.SIGHUP, _sigterm)       # terminal window closed → still stop the server (no orphan)
    configure(a, "run_backend")
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    token = a.token or os.environ.get("QADT_API_TOKEN")
    if token:
        env["QADT_API_TOKEN"] = token
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        log.warning("listening on %s makes the API reachable from other machines on your network%s", a.host,
                    "" if token else " WITHOUT a token — consider --token")
    if a.agent_only:
        env["QADT_UI_MODE"] = "agent"
    if not (ROOT / "frontend" / "dist" / "index.html").exists():
        log.warning("dashboard not built (frontend/dist missing): run `cd frontend && npm install && npm run build`, "
                    "or use `npm run dev` on port 5173. The API itself runs either way.")
    cmd = [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", a.host, "--port", str(a.port)]
    if a.reload:
        cmd.append("--reload")
    if _port_in_use(a.host, a.port):
        # otherwise the health check below would be answered by the OLD server and report success
        log.error("port %d is already in use — probably an earlier backend that is still running (it serves the code it "
                  "was started with). Stop it (`lsof -nP -iTCP:%d -sTCP:LISTEN` shows its PID; `kill <PID>`), or use "
                  "`--port %d`.", a.port, a.port, a.port + 1)
        return 1
    api = subprocess.Popen(cmd, cwd=ROOT, env=env)
    try:
        if not wait_for(f"http://127.0.0.1:{a.port}/api/health") or api.poll() is not None:
            log.error("API did not start; see the output above (is port %d already in use?)", a.port)
            return 1
        local = f"http://localhost:{a.port}/" + (f"?token={token}" if token else "")
        log.info("%s running at %s — press Ctrl+C to stop", "Agent-only page" if a.agent_only else "API and dashboard",
                 local)
        return api.wait()
    except KeyboardInterrupt:
        log.info("stopping …")
        return 0
    finally:
        if api.poll() is None:
            api.terminate()
            try:
                api.wait(timeout=10)
            except subprocess.TimeoutExpired:
                api.kill()


if __name__ == "__main__":
    sys.exit(main())
