from __future__ import annotations
import sys
from pathlib import Path
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn

path = Path(sys.argv[1])
out = Path(sys.argv[2])
doc = Document(path)
lines = []
lines.append(f"FILE: {path}")
lines.append(f"paragraphs={len(doc.paragraphs)} tables={len(doc.tables)} sections={len(doc.sections)} inline_shapes={len(doc.inline_shapes)}")
for i, s in enumerate(doc.sections):
    lines.append(f"SECTION {i}: start={s.start_type} size={s.page_width.cm:.2f}x{s.page_height.cm:.2f} margins={s.left_margin.cm:.2f}/{s.right_margin.cm:.2f}/{s.top_margin.cm:.2f}/{s.bottom_margin.cm:.2f} header={s.header_distance.cm:.2f} footer={s.footer_distance.cm:.2f}")
lines.append("=== PARAGRAPHS ===")
for i, p in enumerate(doc.paragraphs):
    txt = p.text.replace("\n", "\\n")
    pf = p.paragraph_format
    lines.append(f"P{i:04d}|{p.style.name}|align={p.alignment}|before={pf.space_before}|after={pf.space_after}|line={pf.line_spacing}|first={pf.first_line_indent}|{txt}")
    for ri, r in enumerate(p.runs):
        if r.text:
            rpr = r._element.rPr
            east = None
            if rpr is not None and rpr.rFonts is not None:
                east = rpr.rFonts.get(qn("w:eastAsia"))
            lines.append(f"   R{ri}|{r.text!r}|b={r.bold}|i={r.italic}|sz={r.font.size.pt if r.font.size else None}|name={r.font.name}|east={east}|color={r.font.color.rgb if r.font.color and r.font.color.rgb else None}")
lines.append("=== TABLES ===")
for ti, t in enumerate(doc.tables):
    lines.append(f"TABLE {ti} rows={len(t.rows)} cols={len(t.columns)} style={t.style.name if t.style else None}")
    for ri, row in enumerate(t.rows):
        lines.append(f"  R{ri}: " + " || ".join(c.text.replace("\n", " / ") for c in row.cells))
lines.append("=== SHAPES ===")
for i, sh in enumerate(doc.inline_shapes):
    lines.append(f"SHAPE {i}: w={sh.width.cm:.2f} h={sh.height.cm:.2f} type={sh.type} name={sh._inline.graphic.graphicData.pic.cNvPr.get('name') if sh.type == 3 else ''}")
out.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {out} lines={len(lines)} chars={sum(len(x) for x in lines)}")
