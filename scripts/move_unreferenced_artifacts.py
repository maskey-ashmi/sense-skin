#!/usr/bin/env python3
"""Move unreferenced artifact files listed in the artifact_reference_report.json
to an `archive/` folder, preserving relative paths.

Criteria: an artifact is considered unreferenced if all entries in its
`referenced_in` list start with `.git` or `.gitignore` (these are likely
index or stray files), or the list is empty.
"""
import json
import shutil
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path(__file__).resolve().parent / 'artifact_reference_report.json'
ARCHIVE = ROOT / 'archive'

def is_unreferenced(refs):
    if not refs:
        return True
    for r in refs:
        if not (r.startswith('.git') or r.startswith('.gitignore')):
            return False
    return True

def main():
    if not REPORT.exists():
        print(f"Report not found: {REPORT}")
        return

    data = json.loads(REPORT.read_text(encoding='utf-8'))
    artifacts = data.get('artifacts', [])
    to_move = [a['path'] for a in artifacts if is_unreferenced(a.get('referenced_in', []))]

    if not to_move:
        print("No unreferenced artifacts found to move.")
        return

    timestamp = datetime.utcnow().strftime('%Y%m%d%H%M%S')
    dest_root = ARCHIVE / timestamp
    dest_root.mkdir(parents=True, exist_ok=True)

    moved = []
    for rel in to_move:
        src = ROOT / Path(rel)
        if not src.exists():
            print(f"Skipping missing file: {src}")
            continue
        dest = dest_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(src), str(dest))
            moved.append((str(src.relative_to(ROOT)), str(dest.relative_to(ROOT))))
            print(f"Moved: {src} -> {dest}")
        except Exception as e:
            print(f"Failed to move {src}: {e}")

    # Update report with moved marker
    for a in artifacts:
        if a['path'] in to_move:
            a['moved_to'] = str(dest_root / a['path'])

    REPORT.write_text(json.dumps(data, indent=2))

    print('\nSummary:')
    for s,d in moved:
        print(f"  {s} -> {d}")
    print(f"\nArchive root: {dest_root}")

if __name__ == '__main__':
    main()
