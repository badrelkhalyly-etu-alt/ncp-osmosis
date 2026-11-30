"""Verify every DOI / arXiv id in literature/references.bib against Crossref / arXiv metadata.
Output: literature/bibliography_verification.csv (+ summary to stdout). Network access required.
A DOI is VERIFIED when it resolves in Crossref and the Crossref title matches the BibTeX title (token Jaccard >= 0.6)."""
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIB = ROOT / "literature" / "references.bib"
OUT = ROOT / "literature" / "bibliography_verification.csv"
UA = {"User-Agent": "bib-verifier/1.0 (research reproducibility script)"}


def entries(text):
    for m in re.finditer(r"^@(\w+)\{([^,]+),(.*?)^\}", text, re.M | re.S):
        body = m.group(3)
        f = {k.lower(): v.strip() for k, v in re.findall(r"(\w+)\s*=\s*[{\"](.*?)[}\"]\s*,?\s*$", body, re.M)}
        yield m.group(2).strip(), m.group(1).lower(), f


def toks(s):
    return set(re.findall(r"[a-z0-9]+", re.sub(r"[{}\\]", "", s.lower()))) - {"a", "an", "the", "of", "and", "for", "in", "on", "to", "with"}


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def main():
    rows = []
    seen = set()
    for key, typ, f in entries(BIB.read_text(encoding="utf-8")):
        if key in seen:
            continue
        seen.add(key)
        title = f.get("title", "")
        doi = f.get("doi", "").strip()
        arx = f.get("eprint", "") or (re.search(r"arXiv[:\s]*(\d{4}\.\d{4,5})", " ".join(f.values())) or [None, ""])[1]
        if not arx:
            m = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", f.get("url", "") + f.get("howpublished", "") + f.get("note", ""))
            arx = m.group(1) if m else ""
        row = {"key": key, "type": typ, "title": title[:120], "year": f.get("year", ""), "doi": doi, "arxiv": arx,
               "status": "NO_IDENTIFIER", "remote_title": "", "title_jaccard": "", "remote_year": ""}
        try:
            if doi:
                j = json.loads(get("https://api.crossref.org/works/" + urllib.parse.quote(doi)))["message"]
                rt = (j.get("title") or [""])[0]
                yr = (j.get("issued", {}).get("date-parts") or [[None]])[0][0]
                jac = len(toks(rt) & toks(title)) / max(1, len(toks(rt) | toks(title)))
                row.update(remote_title=rt[:120], title_jaccard=f"{jac:.2f}", remote_year=yr,
                           status="VERIFIED" if jac >= 0.6 else "DOI_RESOLVES_TITLE_MISMATCH")
            elif arx:
                x = get(f"http://export.arxiv.org/api/query?id_list={arx}")
                m = re.search(r"<entry>.*?<title>(.*?)</title>", x, re.S)
                rt = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
                jac = len(toks(rt) & toks(title)) / max(1, len(toks(rt) | toks(title)))
                row.update(remote_title=rt[:120], title_jaccard=f"{jac:.2f}", status="VERIFIED_ARXIV" if jac >= 0.6 else "ARXIV_TITLE_MISMATCH")
                time.sleep(3)
        except Exception as e:  # noqa: BLE001
            row["status"] = f"LOOKUP_FAILED:{type(e).__name__}:{getattr(e, 'code', '')}"
        rows.append(row)
        time.sleep(0.2)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(Counter(r["status"].split(":")[0] for r in rows))
    for r in rows:
        if not r["status"].startswith("VERIFIED") and r["status"] != "NO_IDENTIFIER":
            print(r["key"], r["status"], "|", r["title"][:60], "|", r["remote_title"][:60])


if __name__ == "__main__":
    sys.exit(main())
