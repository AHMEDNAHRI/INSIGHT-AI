"""Run INSIGHT AI locally from its project folder."""
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

def main():
    os.chdir(Path(__file__).resolve().parent)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("INSIGHT_API", "http://127.0.0.1:8000")
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api.main:app",
                            "--host", "127.0.0.1", "--port", "8000"])
    try:
        for _ in range(90):
            if api.poll() is not None:
                raise SystemExit("API failed to start. Check the log and whether port 8000 is busy.")
            try:
                with local.open("http://127.0.0.1:8000/health", timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            time.sleep(0.5)
        else:
            raise SystemExit("API startup timed out.")
        print("Open http://127.0.0.1:8501  |  Ctrl+C stops both services.", flush=True)
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py",
                        "--server.address", "127.0.0.1", "--server.port", "8501",
                        "--browser.gatherUsageStats", "false"], check=True)
    except KeyboardInterrupt:
        pass
    finally:
        if api.poll() is None:
            api.terminate()
            try:
                api.wait(timeout=8)
            except subprocess.TimeoutExpired:
                api.kill()
                api.wait()

if __name__ == "__main__":
    main()
