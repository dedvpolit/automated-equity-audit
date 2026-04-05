"""
Minimal launcher for inVision U.
Starts the web portal without trying to install heavy AI packages on launch.
"""

import sys
import os
import subprocess
import time
import webbrowser
import threading
from pathlib import Path

CORE_PACKAGES = [
    ("fastapi",        "fastapi>=0.111.0"),
    ("uvicorn",        "uvicorn[standard]>=0.29.0"),
    ("pydantic",       "pydantic>=2.6.0"),
    ("httpx",          "httpx>=0.27.0"),
    ("multipart",      "python-multipart>=0.0.9"),
]


def log(symbol, text):
    print(f"  {symbol}  {text}")


def is_installed(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


def pip_install(*args) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"] + list(args)
    result = subprocess.run(cmd)
    return result.returncode == 0


def install_core():
    log("...", "Checking required packages...")
    ok = True
    for module, spec in CORE_PACKAGES:
        if is_installed(module):
            log("OK", module)
        else:
            log("...", f"Installing {spec}")
            if pip_install(spec):
                log("OK", f"Installed {module}")
            else:
                log("FAIL", f"Could not install {spec}")
                ok = False
    if not ok:
        raise SystemExit(1)


def find_port(preferred=8000):
    import socket
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                pass
    return preferred


def open_browser(port: int):
    time.sleep(2)
    webbrowser.open(f"http://localhost:{port}")


def start_server(port: int):
    project_root = Path(__file__).parent
    os.chdir(project_root)
    sys.path.insert(0, str(project_root))

    threading.Thread(target=open_browser, args=(port,), daemon=True).start()

    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info",
    )


def main():
    print()
    print("  inVision U portal launcher")
    print()
    if sys.version_info < (3, 9):
        log("ERROR", "Python 3.9+ required")
        raise SystemExit(1)

    install_core()
    port = find_port(8000)
    log("OK", f"Starting portal at http://localhost:{port}")
    log("OK", "Heavy AI packages are skipped during launch. AI pipeline can be connected separately.")
    start_server(port)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
        print("  Server stopped.")
        print()
