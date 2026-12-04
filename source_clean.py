from __future__ import annotations
import sys
from pathlib import Path
from docx import Document

doc = Document(sys.argv[1])
out = Path(sys.argv[2])
lines = []
for i, p in enumerate(doc.paragraphs):
    t = p.text.strip()
    if not t:
        continue
    lines.append(f"[P{i:03d}][{p.style.name}] {t}")
lines.append("")
lines.append("=== TABLES ===")
for ti, table in enumerate(doc.tables):
    lines.append(f"=== TABLE {ti} ({len(table.rows)}x{len(table.columns)}) ===")
    for row in table.rows:
        cells = []
        for c in row.cells:
            txt = " / ".join(x.strip() for x in c.text.splitlines() if x.strip())
            cells.append(txt)
        lines.append(" | ".join(cells))
out.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {out}: {out.stat().st_size} bytes")
