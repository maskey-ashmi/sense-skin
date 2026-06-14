#!/usr/bin/env python3
"""Check which large artifact files are referenced anywhere in the codebase.

Usage: python scripts/check_artifact_references.py

Outputs a human-readable report to stdout and JSON to
`scripts/artifact_reference_report.json`.
"""
import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Extensions considered as artifacts (models, weights, DBs, large csvs)
ART_EXTS = {'.pt', '.pth', '.keras', '.h5', '.ckpt', '.pkl', '.db', '.db-journal', '.csv'}

# Files to search for references (text-based)
SEARCH_FILE_EXTS = {'.py', '.ipynb', '.md', '.txt', '.yaml', '.yml', '.json', '.html', '.cfg'}

def find_artifacts(root: Path):
    artifacts = []
    for p in root.rglob('*'):
        if not p.is_file():
            continue
        if p.suffix.lower() in ART_EXTS:
            artifacts.append(p.relative_to(root))
    return sorted(artifacts)

def search_references(root: Path, artifacts):
    results = {}
    # Build list of searchable files
    search_files = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in SEARCH_FILE_EXTS]
    # Also include files without extension (e.g., some scripts)
    search_files += [p for p in root.rglob('*') if p.is_file() and p.suffix == '']

    for art in artifacts:
        art_name = str(art)
        art_basename = art.name
        results[art_name] = []
        for sf in search_files:
            try:
                text = sf.read_text(encoding='utf-8', errors='ignore')
            except Exception:
                continue
            if art_name in text or art_basename in text:
                results[art_name].append(str(sf.relative_to(root)))
    return results

def main():
    print(f"Scanning repository root: {ROOT}")
    artifacts = find_artifacts(ROOT)
    if not artifacts:
        print("No artifact files found with configured extensions.")
        return

    print(f"Found {len(artifacts)} artifact files. Searching references...")
    refs = search_references(ROOT, artifacts)

    report = {
        'root': str(ROOT),
        'artifact_count': len(artifacts),
        'artifacts': [],
    }

    for a in artifacts:
        key = str(a)
        entry = {'path': key, 'referenced_in': refs.get(key, [])}
        report['artifacts'].append(entry)

    out_json = Path(__file__).resolve().parent / 'artifact_reference_report.json'
    out_json.write_text(json.dumps(report, indent=2))

    # Print concise summary
    for ent in report['artifacts']:
        if ent['referenced_in']:
            print(f"KEEP: {ent['path']} — referenced in {len(ent['referenced_in'])} files")
            for r in ent['referenced_in'][:10]:
                print(f"  - {r}")
        else:
            print(f"UNREFERENCED: {ent['path']}")

    print(f"\nFull JSON report written to: {out_json}")

if __name__ == '__main__':
    main()
