"""Regenerate the article's numbers and figures from the ARCHIVED results and compare them with the committed versions.

Used identically by the local repository, the notebooks (notebooks/Scientific_Figures.ipynb, notebooks/Statistical_Analysis.ipynb) and CI.
No experiment is run: only scripts/verify_claims.py and scripts/make_figures.py are executed.

Comparison:
  - claims (results/claim_verification.json): every 'computed' value must match the committed one (rel. tol 1e-9) and
    every claim must still be 'OK' against the printed manuscript value;
  - plotted data (figures/figure_data.json): every number must match (rel. tol 1e-9; values stored with 10
    significant digits);
  - figure PDFs: SHA-256 compared and REPORTED (byte identity is expected only with the same matplotlib version and
    fonts; numerical identity of the plotted data is the criterion).
Exit code 0 if claims and plotted data match, 1 otherwise. Writes results/reproduction_report.json.
"""
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "results" / "claim_verification.json"
FIGDATA = ROOT / "figures" / "figure_data.json"
FIGDIR = ROOT / "figures"
TOL = 1e-9


def pdf_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(FIGDIR.glob("*.pdf"))}


def png_arrays():
    from matplotlib.image import imread
    return {p.name: imread(p) for p in sorted((FIGDIR / "png").glob("*.png"))}


def flatten(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flatten(v, f"{prefix}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, x


def close(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=TOL, abs_tol=1e-12)
    return a == b


def main():
    ref_claims = json.loads(CLAIMS.read_text())
    ref_fig = json.loads(FIGDATA.read_text())
    ref_pdf = pdf_hashes()
    ref_png = png_arrays()
    for script in ("verify_claims.py", "make_figures.py"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, capture_output=True, text=True)
        print(f"$ python scripts/{script}  (exit {r.returncode})")
        print("  " + "\n  ".join(r.stdout.strip().splitlines()[-3:]))
        if r.returncode != 0:
            print(r.stderr[-2000:])
    new_claims = json.loads(CLAIMS.read_text())
    new_fig = json.loads(FIGDATA.read_text())
    new_pdf = pdf_hashes()
    new_png = png_arrays()
    import numpy as np
    png_diff = {}
    for k, v in new_png.items():
        r = ref_png.get(k)
        png_diff[k] = None if r is None or r.shape != v.shape else round(100 * float((np.abs(r - v).max(axis=-1) > 0.1).mean()), 4)

    ref_c = {c["id"]: c for c in ref_claims["claims"]}
    claim_diff = [(c["id"], ref_c.get(c["id"], {}).get("computed"), c["computed"]) for c in new_claims["claims"]
                  if c["id"] not in ref_c or not close(ref_c[c["id"]]["computed"], c["computed"])]
    claim_bad = [c["id"] for c in new_claims["claims"] if c["status"] != "OK"]
    a, b = dict(flatten(ref_fig)), dict(flatten(new_fig))
    fig_diff = [(k, a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if not close(a.get(k), b.get(k))]
    pdf_same = {k: ref_pdf.get(k) == v for k, v in new_pdf.items()}

    rep = {"python": platform.python_version(), "platform": platform.platform(),
           "numpy": __import__("numpy").__version__, "matplotlib": __import__("matplotlib").__version__,
           "n_claims": len(new_claims["claims"]), "claims_not_ok": claim_bad, "claims_changed": claim_diff[:50],
           "n_plotted_numbers": len(b), "plotted_numbers_changed": fig_diff[:50],
           "pdf_byte_identical": pdf_same, "png_pct_pixels_differing_gt_0.1": png_diff}
    (ROOT / "results" / "reproduction_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"\nclaims: {len(new_claims['claims'])} re-computed, {len(claim_bad)} not OK, {len(claim_diff)} differ from committed")
    print(f"plotted numbers: {len(b)} compared, {len(fig_diff)} differ (rel. tol {TOL})")
    print("figure PDFs byte-identical:", sum(pdf_same.values()), "/", len(pdf_same),
          "(informative; depends on the FreeType build of the platform)")
    print("figure rasters (150 dpi): % pixels differing > 0.1 per figure:", png_diff)
    ok = not claim_bad and not claim_diff and not fig_diff
    print("REPRODUCTION:", "IDENTICAL NUMBERS AND PLOTTED DATA" if ok else "DIFFERENCES FOUND (see results/reproduction_report.json)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
