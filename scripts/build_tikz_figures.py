"""Build the TikZ figures and attach them to the notebooks that show them.

Each ``docs/source/images/tikz/<name>.tex`` is compiled with pdflatex and
converted to SVG with pdftocairo. The SVG gets a white background, so it stays
legible in the dark theme, and is scaled so that 10 pt text displays at the
body-text size. Every notebook markdown cell with an attachment called
``<name>.svg`` then receives the new figure.

Usage::

    python scripts/build_tikz_figures.py [name ...]

Needs pdflatex, pdftocairo and the stanli package (https://ctan.org/pkg/stanli).
"""

import argparse
import base64
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
TIKZ = ROOT / "docs" / "source" / "images" / "tikz"
NOTEBOOKS = ROOT / "docs" / "source" / "notebooks"
SCALE = 1.6  # pdftocairo maps 1 pt to 1 px; 10 pt text then shows at 16 px


def build_svg(tex: Path) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(tex, tmp)
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
            cwd=tmp,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        pdf = Path(tmp) / tex.with_suffix(".pdf").name
        svg = pdf.with_suffix(".svg")
        subprocess.run(["pdftocairo", "-svg", str(pdf), str(svg)], check=True)
        text = svg.read_text()

    opening = re.search(r"<svg[^>]*>", text)
    tag = opening.group(0)
    for attribute in ("width", "height"):
        tag = re.sub(
            rf'\b{attribute}="([\d.]+)(pt)?"',
            lambda m: f'{attribute}="{float(m.group(1)) * SCALE:.3f}"',
            tag,
            count=1,
        )
    background = '\n<rect width="100%" height="100%" fill="white"/>'
    text = text[: opening.start()] + tag + background + text[opening.end() :]
    return text.encode()


def attach(name: str, svg: bytes) -> list[str]:
    encoded = base64.b64encode(svg).decode()
    updated = []
    for path in sorted(NOTEBOOKS.glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        changed = False
        for cell in notebook.cells:
            attachments = cell.get("attachments", {})
            if name in attachments:
                attachments[name] = {"image/svg+xml": encoded}
                changed = True
        if changed:
            nbformat.write(notebook, path)
            updated.append(path.name)
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="figures to build (default: all)")
    args = parser.parse_args()
    sources = (
        [TIKZ / f"{name}.tex" for name in args.names]
        if args.names
        else sorted(TIKZ.glob("*.tex"))
    )
    for tex in sources:
        updated = attach(f"{tex.stem}.svg", build_svg(tex))
        print(f"{tex.stem}: {', '.join(updated) or 'not attached to any notebook'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
