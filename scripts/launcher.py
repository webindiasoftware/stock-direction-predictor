"""Silent Windows launcher for the Share Market UP/DOWN Direction Predictor."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

PORT = 8501
HEALTH_URL = f"http://127.0.0.1:{PORT}/_stcore/health"
APP_URL = f"http://localhost:{PORT}"


def is_server_running(timeout: float = 1.5) -> bool:
    """Return True if the Streamlit dashboard is already responding on port 8501."""
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_streamlit_background(project_dir: Path) -> None:
    """Launch Streamlit as a detached windowless background process."""
    venv_scripts = project_dir / ".venv" / "Scripts"
    python_exe = venv_scripts / "pythonw.exe"
    if not python_exe.exists():
        python_exe = venv_scripts / "python.exe"

    app_py = project_dir / "app.py"
    log_dir = project_dir / ".logs"
    log_dir.mkdir(exist_ok=True)
    log_file = open(log_dir / "streamlit.log", "a", encoding="utf-8")

    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW

    subprocess.Popen(
        [
            str(python_exe),
            "-m",
            "streamlit",
            "run",
            str(app_py),
            "--server.port",
            str(PORT),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(project_dir),
        stdout=log_file,
        stderr=log_file,
        stdin=subprocess.DEVNULL,
        creationflags=creationflags,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Share Market Direction Predictor")
    parser.add_argument(
        "--background",
        action="store_true",
        help="Start server silently without opening a browser tab (used on Windows login).",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent
    if not is_server_running():
        start_streamlit_background(project_dir)
        for _ in range(30):
            if is_server_running(timeout=1.0):
                break
            time.sleep(1.0)

    if not args.background:
        webbrowser.open(APP_URL)


if __name__ == "__main__":
    main()
