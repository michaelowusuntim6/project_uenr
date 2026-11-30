#!/usr/bin/env python3
"""Build corpus/manifest.json — provenance for every cleaned source file.

Reads the download index (final_index.json) from the scrape workspace and the
cleaned corpus tree, emitting one record per kept file with class, subject,
title, source URL and byte count. Run: python3 corpus/tools/manifest.py
"""
import json, os, sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (corpus/tools/.. /..)
INDEX = os.path.expanduser("~/ghana_books/final_index.json")
CLEAN = os.path.join(REPO, "corpus", "data", "clean")
OUT = os.path.join(REPO, "corpus", "manifest.json")

def main():
    try:
        idx = json.load(open(INDEX))
    except Exception as e:
        print(f"cannot read index {INDEX}: {e}", file=sys.stderr)
        idx = []
    # map cleaned rel path -> index record (match on cleaned title stem)
    by_stem = {}
    for r in idx:
        title = (r.get("fname") or "")
        stem = title.rsplit(".", 1)[0].lower().replace(" ", "-")
        cls, subj = r.get("cls", "General"), r.get("subject", "General")
        by_stem.setdefault((cls, subj, stem), r)
    records = []
    for root, _dirs, files in os.walk(CLEAN):
        for f in sorted(files):
            if not f.endswith(".txt") or f.endswith(".meta"):
                continue
            path = os.path.join(root, f)
            rel = os.path.relpath(path, CLEAN)
            parts = rel.split(os.sep)
            cls = parts[0] if len(parts) > 2 else "General"
            subj = parts[1] if len(parts) > 2 else "General"
            stem = f[:-4].lower().replace(" ", "-")
            src = by_stem.get((cls, subj, stem)) or by_stem.get((cls, "General", stem))
            records.append({
                "path": rel,
                "class": cls,
                "subject": subj,
                "title": src.get("fname") if src else f,
                "source": src.get("url") if src else None,
                "bytes": os.path.getsize(path),
                "license": "Ministry of Education / NaCCA (Ghana) published material"
                           if src else "freely distributed past-question compilation",
            })
    meta = {
        "name": "UENR Ghana Education Corpus",
        "language": "en",
        "built": __import__("time").strftime("%Y-%m-%d"),
        "provenance": "Scraped from nacca.gov.gh and curriculumresources.edu.gh "
                      "(official Ghana MoE/NaCCA publications) plus freely "
                      "distributed BECE/WASSCE past-question compilations "
                      "(ghanaeducation.org, ghstudents.com, LarnEdu, "
                      "myschoolgist). English-only per project decision.",
        "files": len(records),
        "total_bytes": sum(r["bytes"] for r in records),
        "records": records,
    }
    json.dump(meta, open(OUT, "w"), indent=1)
    print(f"manifest: {len(records)} files, {meta['total_bytes']/1e6:.1f} MB -> {OUT}")

if __name__ == "__main__":
    main()
