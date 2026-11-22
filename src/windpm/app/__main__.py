"""Run the WindPM web app:  python -m windpm.app [--reports reports] [--care data/raw/care] [--port 8000]"""
import argparse
import threading
import webbrowser

import uvicorn

from windpm.app.server import create_app


def main():
    ap = argparse.ArgumentParser(description="WindPM predictive maintenance web app")
    ap.add_argument("--reports", default="reports", help="folder with the model outputs (notebooks 01-03)")
    ap.add_argument("--care", default="data/raw/care", help="CARE SCADA data folder (for live inference)")
    ap.add_argument("--farm", default="A")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    app = create_app(a.reports, a.care, a.farm)
    url = f"http://{a.host}:{a.port}"
    print(f"WindPM running at {url}  (API docs: {url}/api/docs)")
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
