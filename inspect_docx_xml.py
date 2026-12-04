from __future__ import annotations
import sys
from pathlib import Path
from docx import Document
from docx.oxml.ns import qn
from lxml import etree

path = Path(sys.argv[1])
out = Path(sys.argv[2])
doc = Document(path)
lines = []

def fmt(el):
    return etree.tostring(el, pretty_print=True, encoding="unicode")

lines.append("=== STYLES ===")
for s in doc.styles:
    if s.type is not None and (s.name in {"Normal", "Heading 1", "Heading 2", "Heading 3", "Heading 4", "Title", "题注1", "TOC 1", "TOC 2", "TOC 3"} or s.style_id in {"a3", "1", "2", "3"}):
        el = s.element
        lines.append(f"STYLE name={s.name!r} id={s.style_id!r} type={s.type}")
        lines.append(fmt(el))

lines.append("=== SECTPR ===")
for i, s in enumerate(doc.sections):
    lines.append(f"SECTION {i}")
    lines.append(fmt(s._sectPr))

lines.append("=== HEADERS/FOOTERS ===")
for i, s in enumerate(doc.sections):
    for kind, part in [("header", s.header), ("footer", s.footer), ("first_header", s.first_page_header), ("first_footer", s.first_page_footer), ("even_header", s.even_page_header), ("even_footer", s.even_page_footer)]:
        lines.append(f"S{i} {kind} linked={part.is_linked_to_previous} text={[p.text for p in part.paragraphs]}")
        try:
            lines.append(fmt(part._element))
        except Exception as e:
            lines.append(str(e))

lines.append("=== FIRST 25 BODY ELEMENTS ===")
for i, child in enumerate(doc.element.body.iterchildren()):
    if i < 30:
        lines.append(f"ELEMENT {i} tag={child.tag}")
        lines.append(fmt(child))

out.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {out}: {out.stat().st_size} bytes, lines={len(lines)}")
