from __future__ import annotations
import sys
from pathlib import Path
from docx import Document
from docx.oxml.ns import qn
from lxml import etree

doc = Document(sys.argv[1])
print("=== BODY ELEMENTS ===")
for i, child in enumerate(doc.element.body.iterchildren()):
    tag = etree.QName(child).localname
    text = "".join(child.itertext()).replace("\n", " ")[:120]
    sect = child.find(".//" + qn("w:sectPr"))
    print(f"{i:03d} {tag:4} sect={sect is not None} text={text!r}")
print("=== FOOTER FIELD CONTENT ===")
for i, s in enumerate(doc.sections):
    for kind in ["footer", "first_page_footer", "even_page_footer"]:
        part = getattr(s, kind)
        if part.is_linked_to_previous:
            print(i, kind, "LINKED")
            continue
        texts = []
        for p in part.paragraphs:
            texts.append(p.text)
        print(i, kind, texts)
        for fld in part._element.findall(".//" + qn("w:fldSimple")):
            print("  fldSimple", fld.get(qn("w:instr")))
        for fld in part._element.findall(".//" + qn("w:instrText")):
            print("  instr", repr(fld.text))
