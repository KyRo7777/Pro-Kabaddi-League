"""Makes kaggle/pkl_eda_kaggle.ipynb: pkl_eda.ipynb without outputs plus a first cell that restores data/ from an embedded archive."""
import base64
import io
import tarfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for f in sorted((ROOT / "data").glob("*.csv")):
        tar.add(f, arcname="data/" + f.name)
blob = base64.b64encode(buf.getvalue()).decode()
nb = nbf.read(ROOT / "pkl_eda.ipynb", as_version=4)
for c in nb.cells:
    if c.cell_type == "code":
        c.outputs, c.execution_count = [], None
head = nbf.v4.new_code_cell(
    "# Restore the eight data files (embedded in this notebook so it runs on its own)\n"
    "import base64, hashlib, io, tarfile\nfrom pathlib import Path\n"
    f"BLOB = '{blob}'\n"
    "tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode='r:gz').extractall('.')\n"
    "for f in sorted(Path('data').glob('*.csv')):\n    print(hashlib.sha256(f.read_bytes()).hexdigest()[:16], f.name)")
nb.cells.insert(0, head)
out = ROOT / "kaggle" / "pkl_eda_kaggle.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, str(out))
print("blob chars:", len(blob), "cells:", len(nb.cells))
