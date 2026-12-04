"""Fetch citation counts from Crossref for papers.tsv -> citations.tsv.

Crossref 'is-referenced-by-count' is lower than Google Scholar but consistent
across papers, which is what matters for ranking within a category.
Papers without a DOI are looked up by title (+ first author) and accepted only
if the returned title matches closely.
"""
import csv, json, sys, time, difflib, urllib.parse, urllib.request
from pathlib import Path

HERE = Path(__file__).parent
UA = {"User-Agent": "lit-timeline/0.1 (literature review script)"}

def get(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 ** i)
        except Exception:
            time.sleep(2 ** i)
    return None

def norm(s):
    return "".join(c for c in s.lower() if c.isalnum() or c == " ")

def by_doi(doi):
    js = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))
    return (js["message"].get("is-referenced-by-count"), doi) if js else (None, "")

def by_title(title, author):
    q = urllib.parse.urlencode({"query.bibliographic": title, "query.author": author, "rows": 3})
    js = get("https://api.crossref.org/works?" + q)
    for it in (js or {}).get("message", {}).get("items", []):
        t = (it.get("title") or [""])[0]
        if difflib.SequenceMatcher(None, norm(t), norm(title)).ratio() > 0.9:
            return it.get("is-referenced-by-count"), it.get("DOI", "")
    return None, ""

rows = list(csv.DictReader(open(HERE / "papers.tsv"), delimiter="\t"))
out = []
for r in rows:
    if r["doi"]:
        n, doi = by_doi(r["doi"])
        src = "doi"
    else:
        n, doi = by_title(r["title"], r["first_author"])
        src = "title"
    out.append({**r, "citations": "" if n is None else n, "doi_found": doi, "source": src})
    print(f"{str(n):>6}  {src:5}  {r['first_author']:15} {r['title'][:60]}", file=sys.stderr)

with open(HERE / "citations.tsv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), delimiter="\t")
    w.writeheader(); w.writerows(out)
