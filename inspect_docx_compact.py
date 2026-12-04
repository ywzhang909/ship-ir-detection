from __future__ import annotations
import sys
from pathlib import Path
from docx import Document
from docx.oxml.ns import qn
from lxml import etree

path = Path(sys.argv[1])
doc = Document(path)
print("=== STYLE SUMMARY ===")
for s in doc.styles:
    if s.name in {"Normal", "heading 1", "heading 2", "heading 3", "heading 4", "caption", "toc 1", "toc 2", "toc 3", "TOC 1", "TOC 2", "TOC 3", "题注", "页眉", "页脚"} or s.style_id in {"a3","a4","1","2","3","a9","a10","a11"}:
        ppr = s.element.pPr
        rpr = s.element.rPr
        east = ascii_ = sz = bold = None
        if rpr is not None:
            if rpr.rFonts is not None:
                east = rpr.rFonts.get(qn("w:eastAsia")); ascii_ = rpr.rFonts.get(qn("w:ascii"))
            if rpr.sz is not None: sz = rpr.sz.val/2
            if rpr.b is not None: bold = rpr.b.val
        num = None
        if ppr is not None and ppr.numPr is not None:
            num = (ppr.numPr.numId.val if ppr.numPr.numId is not None else None,
                   ppr.numPr.ilvl.val if ppr.numPr.ilvl is not None else None)
        spacing = None
        if ppr is not None and ppr.spacing is not None:
            spacing = (ppr.spacing.line, ppr.spacing.lineRule, ppr.spacing.before, ppr.spacing.after)
        print(f"{s.name!r:16} id={s.style_id!r:6} type={s.type} base={s.base_style.name if s.base_style else None!r} east={east} ascii={ascii_} sz={sz} b={bold} num={num} spacing={spacing}")

print("=== BODY ELEMENT SUMMARY ===")
for i, child in enumerate(doc.element.body.iterchildren()):
    tag = etree.QName(child).localname
    if tag == "p":
        texts = "".join(child.itertext())
        pstyle = child.find(".//" + qn("w:pStyle"))
        numpr = child.find(".//" + qn("w:numPr"))
        print(f"{i:03d} P style={pstyle.get(qn('w:val')) if pstyle is not None else None} num={etree.tostring(numpr, encoding='unicode').strip() if numpr is not None else None} text={texts!r}")
    elif tag == "tbl":
        print(f"{i:03d} TABLE")
    elif tag == "sdt":
        print(f"{i:03d} SDT")
        print(etree.tostring(child, pretty_print=True, encoding="unicode")[:20000])
    else:
        print(f"{i:03d} {tag}")

print("=== APP PROPERTIES ===")
print("title", doc.core_properties.title, "subject", doc.core_properties.subject, "author", doc.core_properties.author)
