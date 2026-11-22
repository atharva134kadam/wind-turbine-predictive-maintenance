"""Download the notebook results from Google Drive into ./reports (for the WindPM web app).

    python scripts/fetch_reports.py                 # default: the team's shared reports folder
    python scripts/fetch_reports.py <folder-link>   # any Drive folder shared as "anyone with the link"
    python scripts/fetch_reports.py results.zip     # a zip downloaded at the end of a notebook (Drive not connected)

The folder must be shared via link. Large files the notebooks write (models, scores) are included.
"""
import shutil
import sys
from pathlib import Path

import gdown

DEFAULT = "https://drive.google.com/drive/folders/13t55SF2ZovqAOpH2lhhiT9E0P9ePHp3a"
ROOT = Path(__file__).resolve().parents[1]


def from_zip(path: Path, out: Path):
    """Unpack a results zip into ./reports (existing files with the same name are replaced)."""
    import zipfile
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        z.extractall(out)
    print(f"{len(names)} files from {path.name} in {out}. Start the web app with:\n"
          f"  python -m windpm.app --reports {out}")


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    out = ROOT / "reports"
    if url.lower().endswith(".zip") and Path(url).exists():
        out.mkdir(exist_ok=True)
        return from_zip(Path(url), out)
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
    print(f"{len(files)} files in {out}. Start the web app with:\n"
          f"  python -m windpm.app --reports {out}")


if __name__ == "__main__":
    main()
