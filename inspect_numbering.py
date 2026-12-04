from pathlib import Path
from docx import Document
from lxml import etree

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
p = Path(r"D:\Projects\ship\docs\templates\研究报告模板-公开.docx")
doc = Document(str(p))
numbering = doc.part.numbering_part.element
out = []
for num in numbering.findall(W + 'num'):
    num_id = num.get(W + 'numId')
    refs = []
    for ch in num:
        if ch.tag.endswith('abstractNumId'):
            refs.append(ch.get(W + 'val'))
    out.append(f"numId={num_id} abstract={refs}")
    if num_id == '11':
        out.append(etree.tostring(num, pretty_print=True).decode())
        absid = refs[0]
        absn = numbering.find(f"{W}abstractNum[@{W}abstractNumId='{absid}']")
        out.append(etree.tostring(absn, pretty_print=True).decode())

for name in ['Heading 1', 'Heading 2', 'Heading 3', 'Normal', '题注1', '标准文件_章标题']:
    for s in doc.styles:
        if s.name == name:
            out.append(f'STYLE {name} id={s.style_id}')
            out.append(etree.tostring(s.element, pretty_print=True).decode())
Path(r'D:\Projects\ship\numbering_report.txt').write_text('\n'.join(out), encoding='utf-8')
print('lines', len(out))
