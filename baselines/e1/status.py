import sys
from pathlib import Path

print(
    (
        Path(__file__).resolve().parents[2] / "runs/e1-search" / sys.argv[1] / "status.json"
    ).read_text()
)
