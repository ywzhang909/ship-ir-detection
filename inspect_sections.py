from __future__ import annotations
import sys
from pathlib import Path
from docx import Document
from docx.oxml.ns import qn
from lxml import etree

doc = Document(sys.argv[1])
body = doc.element.body
print("sectPr elements in body:", len(body.findall('.//' + qn('w:sectPr'))))
for i, child in enumerate(body.iterchildren()):
    tag = etree.QName(child).localname
    if tag == "p":
        ppr = child.find(qn("w:pPr"))
        sect = ppr.find(qn("w:sectPr")) if ppr is not None else None
        if sect is not None:
            print(f"section break at body element {i}: text={''.join(child.itertext())!r}")
            print("  type:", sect.find(qn('w:type')).get(qn('w:val')) if sect.find(qn('w:type')) is not None else None)
            print("  pgNumType:", etree.tostring(sect.find(qn('w:pgNumType')), encoding='unicode') if sect.find(qn('w:pgNumType')) is not None else None)
            print("  footerReference:", [f.get(qn('w:type'))+':'+f.get(qn('r:id')) for f in sect.findall(qn('w:footerReference'))])
            print("  headerReference:", [f.get(qn('w:type'))+':'+f.get(qn('r:id')) for f in sect.findall(qn('w:headerReference'))])
    elif tag == "sectPr":
        print(f"final body sectPr at {i}; pgNumType:", etree.tostring(child.find(qn('w:pgNumType')), encoding='unicode') if child.find(qn('w:pgNumType')) is not None else None)
        print("  footerReference:", [f.get(qn('w:type'))+':'+f.get(qn('r:id')) for f in child.findall(qn('w:footerReference'))])
        print("  headerReference:", [f.get(qn('w:type'))+':'+f.get(qn('r:id')) for f in child.findall(qn('w:headerReference'))])

print("=== FOOTER PARTS ===")
for i, s in enumerate(doc.sections):
    print("SECTION", i, "footer linked", s.footer.is_linked_to_previous)
    print(etree.tostring(s.footer._element, pretty_print=True, encoding="unicode")[:8000])
print("=== NUMBERING ===")
for num in doc.part.numbering_part.element.findall(qn('w:num')):
    numId = num.get(qn('w:numId'))
    if numId == "11":
        abstract = num.find(qn('w:abstractNumId')).get(qn('w:val'))
        print("numId 11 abstract", abstract)
        for an in doc.part.numbering_part.element.findall(qn('w:abstractNum')):
            if an.get(qn('w:abstractNumId')) == abstract:
                for lvl in an.findall(qn('w:lvl')):
                    print("LEVEL", lvl.get(qn('w:ilvl')), etree.tostring(lvl, encoding='unicode')[:2000])
