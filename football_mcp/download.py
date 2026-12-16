"""Downloads Metrica Sports' open sample matches (tracking + events) into ./data."""
import sys
import urllib.request

from .data import DATA_DIR

BASE = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data"
FILES = ["RawEventsData", "RawTrackingData_Home_Team", "RawTrackingData_Away_Team"]


def main(games=(1, 2)):
    for g in games:
        d = DATA_DIR / f"Sample_Game_{g}"
        d.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            out = d / f"Sample_Game_{g}_{f}.csv"
            if out.exists():
                continue
            url = f"{BASE}/Sample_Game_{g}/Sample_Game_{g}_{f}.csv"
            print(f"downloading {url}", file=sys.stderr)
            urllib.request.urlretrieve(url, out)
    print(f"data ready in {DATA_DIR}", file=sys.stderr)


if __name__ == "__main__":
    main()
