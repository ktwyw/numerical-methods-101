"""Extract the first rendered PNG figure from each of the 15 executed lesson notebooks into `docs/images/gallery_00.png`..`gallery_14.png`."""

from __future__ import annotations

import base64
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "docs" / "images"


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    notebooks = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))
    if len(notebooks) != 15:
        raise SystemExit(f"Expected 15 lesson notebooks in notebooks/, found {len(notebooks)}")

    for idx, nb_path in enumerate(notebooks):
        nb = nbformat.read(nb_path, as_version=4)
        png_bytes = None
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            for out in cell.get("outputs", []):
                data = out.get("data", {})
                if "image/png" in data:
                    png_bytes = base64.b64decode(data["image/png"])
                    break
            if png_bytes is not None:
                break
        if png_bytes is None:
            raise SystemExit(f"No embedded PNG found in {nb_path.name}")
        target = IMG_DIR / f"gallery_{idx:02d}.png"
        target.write_bytes(png_bytes)
    print(f"Extracted 15 gallery panels to {IMG_DIR}")


if __name__ == "__main__":
    main()
