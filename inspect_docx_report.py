from __future__ import annotations
import sys
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn
from docx.shared import Emu

path = sys.argv[1]
doc = Document(path)
print(f"FILE: {path}")
print(f"paragraphs={len(doc.paragraphs)} tables={len(doc.tables)} sections={len(doc.sections)} inline_shapes={len(doc.inline_shapes)}")
print("=== SECTIONS ===")
for i, s in enumerate(doc.sections):
    print(
        f"[{i}] start={s.start_type} size={s.page_width.cm:.2f}x{s.page_height.cm:.2f}cm "
        f"margins L/R/T/B={s.left_margin.cm:.2f}/{s.right_margin.cm:.2f}/{s.top_margin.cm:.2f}/{s.bottom_margin.cm:.2f} "
        f"header={s.header_distance.cm:.2f} footer={s.footer_distance.cm:.2f} different_first={s.different_first_page_header_footer}"
    )
    try:
        ht = " | ".join(p.text.replace("\n", "/") for p in s.header.paragraphs if p.text.strip())
        ft = " | ".join(p.text.replace("\n", "/") for p in s.footer.paragraphs if p.text.strip())
        print(f"    header: {ht!r}; footer: {ft!r}")
    except Exception as e:
        print("    header/footer err", e)

print("=== BODY ORDER ===")
body = doc.element.body
pi = 0
ti = 0
ii = 0
for child in body.iterchildren():
    if child.tag == qn("w:p"):
        p = Paragraph(child, doc)
        text = p.text.replace("\n", "\\n")
        print(f"P{pi:04d} style={p.style.name!r} align={p.alignment} before={p.paragraph_format.space_before} after={p.paragraph_format.space_after} line={p.paragraph_format.line_spacing} first={p.paragraph_format.first_line_indent} | {text}")
        for ri, r in enumerate(p.runs):
            if r.text and (r.bold or r.italic or r.underline or r.font.name or (r.font.size and r.font.size.pt != 10.5)):
                print(f"     R{ri}: text={r.text!r} bold={r.bold} italic={r.italic} size={r.font.size.pt if r.font.size else None} name={r.font.name} east={r._element.rPr.rFonts.get(qn('w:eastAsia')) if r._element.rPr is not None and r._element.rPr.rFonts is not None else None}")
        for j, sh in enumerate(p._element.findall(".//" + qn("w:drawing"))):
            pass
        pi += 1
    elif child.tag == qn("w:tbl"):
        t = Table(child, doc)
        print(f"T{ti:04d} rows={len(t.rows)} cols={len(t.columns)} style={t.style.name if t.style else None}")
        for ri, row in enumerate(t.rows[:8]):
            vals = []
            for cell in row.cells:
                vals.append(cell.text.replace("\n", " / ")[:120])
            print(f"     r{ri}: " + " || ".join(vals))
        if len(t.rows) > 8:
            print(f"     ... {len(t.rows)-8} more rows")
        ti += 1
    elif child.tag == qn("w:sectPr"):
        print("SECTPR")
    else:
        print("OTHER", child.tag)

print("=== INLINE SHAPES ===")
for i, sh in enumerate(doc.inline_shapes):
    print(i, "type", sh.type, "w", round(sh.width.cm, 2), "h", round(sh.height.cm, 2), "name", sh._inline.graphic.graphicData.pic.cNvPr.get("name"))

print("=== TABLES FULL ===")
for ti, t in enumerate(doc.tables):
    print(f"-- TABLE {ti} style={t.style.name if t.style else None} rows={len(t.rows)} cols={len(t.columns)}")
    for ri, row in enumerate(t.rows):
        print(f"  R{ri}: " + " || ".join(c.text.replace("\n", " / ") for c in row.cells))
