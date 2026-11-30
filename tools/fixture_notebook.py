#!/usr/bin/env python3
"""Generate the Colab fixture notebook (docs/plan Task 4).

Cells, exactly:
  1. pinned header (markdown)
  2. %pip install onnxruntime==V vieneu==3.7.1 numpy
  3. fixture battery generation — embedded verbatim from tools/fixture_cells.py
     (placeholder cell until that file lands in Task 7)
  4. sha256 manifest + shutil.make_archive("fixtures")

Run:  python3 tools/fixture_notebook.py   (writes tools/fixtures_colab.ipynb)
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
INV = ROOT / "INVENTORY.md"
CELLS = ROOT / "tools" / "fixture_cells.py"
OUT = ROOT / "tools" / "fixtures_colab.ipynb"

SKU = "vieneu"  # pypi package; keep ASCII in pip, the SDK's display name has diacritics


def read_v() -> str:
    text = INV.read_text(encoding="utf-8")
    m = re.search(r"ONNX Runtime version `V` = \*\*(\d+\.\d+\.\d+)\*\*", text)
    if not m:
        sys.exit("INVENTORY.md is missing §Pinning 'ONNX Runtime version `V` = **x.y.z**' (Task 3 must run first)")
    return m.group(1)


def cell(kind, src):
    return {
        "cell_type": kind,
        "metadata": {},
        "source": src if isinstance(src, list) else src.splitlines(keepends=True),
        **({"outputs": [], "execution_count": None} if kind == "code" else {}),
    }


def main():
    v = read_v()
    if CELLS.exists():
        battery = (CELLS.read_text(encoding="utf-8")).strip()
        pre = [f"# Fixture battery generation — embedded verbatim from tools/fixture_cells.py (Task 7).\n"]
        battery_cell = cell("code", "".join(pre) + battery)
        battery_name = "fixture_cells.py"
    else:
        battery_cell = cell(
            "code",
            'raise NotImplementedError(\n'
            '    "fixture battery not landed yet: tools/fixture_cells.py ships in Task 7; "\n'
            '    "regenerate this notebook after it exists"\n'
            ')\n',
        )
        battery_name = "(placeholder — regenerate after Task 7 lands tools/fixture_cells.py)"

    tail = (
        "# Manifest + archive: every produced file gets a sha256; the on-device\n"
        "# tools/import_fixtures.sh refuses the ZIP if any mismatch or missing file.\n"
        "import glob, hashlib, os, shutil\n\n"
        "def sha256(path):\n"
        "    h = hashlib.sha256()\n"
        "    with open(path, 'rb') as f:\n"
        "        for chunk in iter(lambda: f.read(1 << 20), b''):\n"
        "            h.update(chunk)\n"
        "    return h.hexdigest()\n\n"
        "files = sorted(glob.glob('fixtures/**/*', recursive=True))\n"
        "files = [f for f in files if os.path.isfile(f) and f != 'fixtures.sha256']\n"
        "assert files, 'no fixture files produced'\n"
        "with open('fixtures.sha256', 'w') as f:\n"
        "    for path in files:\n"
        "        f.write(f'{sha256(path)}  {path}\\n')\n"
        "archive = shutil.make_archive('fixtures', 'zip')\n"
        "print('wrote', archive, 'with', len(files), 'files + fixtures.sha256 in the archive root')\n"
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            cell("markdown", f"# Vieneu-rs fixture battery (pinned)\n\n- `onnxruntime=={v}` (pinned `V`, INVENTORY.md §Pinning)\n- `{SKU}==3.7.1`\n- battery source: {battery_name}\n\nRun all cells top to bottom, then download **fixtures.zip** (plus `fixtures.sha256` is written inside the archive) to the phone's Downloads."),
            cell("code", f"%pip install -q onnxruntime=={v} {SKU}==3.7.1 numpy\n"),
            battery_cell,
            cell("code", tail),
        ],
    }
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print("usage: open https://colab.research.google.com/ — File ▸ Upload notebook ▸ "
          f"{OUT.name}; Runtime ▸ Run all; download fixtures.zip to Downloads")


if __name__ == "__main__":
    main()
