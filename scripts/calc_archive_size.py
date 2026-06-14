#!/usr/bin/env python3
import os
from pathlib import Path
root = Path(__file__).resolve().parents[1] / 'archive'
if not root.exists():
    print('Archive folder not found:', root)
    raise SystemExit(1)

total = 0
files = []
for dirpath, dirnames, filenames in os.walk(root):
    for f in filenames:
        p = Path(dirpath) / f
        try:
            s = p.stat().st_size
        except Exception:
            s = 0
        total += s
        files.append((str(p.relative_to(root)), s))

out = root / 'archive_size_report.txt'
with out.open('w', encoding='utf-8') as fh:
    fh.write(f"Archive root: {root}\n")
    fh.write(f"Files counted: {len(files)}\n")
    fh.write(f"Total size (bytes): {total}\n")
    fh.write(f"Total size (MiB): {total/1024/1024:.2f}\n\n")
    for rel, s in files:
        fh.write(f"{rel}\t{s}\n")

print(f"Wrote report: {out}")
print(f"Total size (MiB): {total/1024/1024:.2f}")
