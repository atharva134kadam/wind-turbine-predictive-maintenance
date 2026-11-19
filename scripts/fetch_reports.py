"""Download the notebook results from Google Drive into ./reports (for the dashboard).

    python scripts/fetch_reports.py                 # default: the team's shared reports folder
    python scripts/fetch_reports.py <folder-link>   # any Drive folder shared as "anyone with the link"

The folder must be shared via link. Large files the notebooks write (models, scores) are included.
"""
import shutil
import sys
from pathlib import Path

import gdown

DEFAULT = "https://drive.google.com/drive/folders/13t55SF2ZovqAOpH2lhhiT9E0P9ePHp3a"
ROOT = Path(__file__).resolve().parents[1]


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    out = ROOT / "reports"
    tmp = ROOT / "reports_download"
    shutil.rmtree(tmp, ignore_errors=True)
    files = gdown.download_folder(url, output=str(tmp), quiet=False)
    if not files:
        sys.exit("Nothing downloaded. Is the folder shared as 'anyone with the link'?")
    out.mkdir(exist_ok=True)
    for f in tmp.rglob("*"):
        if f.is_file():
            dest = out / f.relative_to(tmp)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), dest)
    shutil.rmtree(tmp)
    print(f"{len(files)} files in {out}. Start the dashboard with:\n"
          f"  streamlit run src/windpm/dashboard/app.py -- --reports reports")


if __name__ == "__main__":
    main()
