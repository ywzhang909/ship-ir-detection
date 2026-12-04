from pathlib import Path
from docx import Document
from docx.oxml.ns import qn

p = Path(r"D:\Projects\ship\docs\templates\研究报告模板-公开.docx")
doc = Document(str(p))
out = []
for i, para in enumerate(doc.paragraphs):
    sect = para._p.find(qn('w:pPr') + '/' + qn('w:sectPr'))
    has_sect = para._p.pPr is not None and para._p.pPr.sectPr is not None
    runs = []
    for r in para.runs:
        runs.append(f"[{r.text!r} b={r.bold} i={r.italic} sz={r.font.size.pt if r.font.size else None} ea={r._element.rPr.rFonts.get(qn('w:eastAsia')) if r._element.rPr is not None and r._element.rPr.rFonts is not None else None}]")
    pf = para.paragraph_format
    out.append(f"{i:03d} style={para.style.name}/{para.style.style_id} align={para.alignment} first={pf.first_line_indent} left={pf.left_indent} before={pf.space_before} after={pf.space_after} line={pf.line_spacing} sect={has_sect} text={para.text!r}")
    if runs:
        out.append('    ' + ' '.join(runs))
Path(r'D:\Projects\ship\template_paragraphs_detailed.txt').write_text('\n'.join(out), encoding='utf-8')
print('paragraphs', len(doc.paragraphs), 'lines', len(out))
