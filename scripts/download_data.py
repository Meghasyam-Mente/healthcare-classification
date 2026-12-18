"""Download the Framingham Heart Study CSV into data/raw/.

Source: Framingham Heart Study (NHLBI), as published on Kaggle for a machine-learning
competition ("Heart Disease Prediction"). This copy is hosted in a public GitHub repo:
https://github.com/GauravPadawe/Framingham-Heart-Study
"""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/GauravPadawe/Framingham-Heart-Study/master/framingham.csv"
DEST = Path(__file__).resolve().parent.parent / "data" / "raw" / "framingham.csv"


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, DEST)
    print(f"Saved to {DEST} ({DEST.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
