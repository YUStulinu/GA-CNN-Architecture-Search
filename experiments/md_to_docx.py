"""Convert the report (a simple Markdown subset) to Word.

    python experiments/md_to_docx.py RAPORT.md RAPORT.docx

Supported: # / ## / ### headings, paragraphs, **bold**, *italic*, `code`, bullet and
numbered lists, pipe tables, images on their own line (![caption](path)), "> " notes,
"---" rules and $$...$$ display formulas (written as plain centred text).
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)")


def add_inline(par, text, size=None):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            run = par.add_run(part[2:-2]); run.bold = True
        elif part.startswith("`"):
            run = par.add_run(part[1:-1]); run.font.name = "Consolas"
        elif part.startswith("*"):
            run = par.add_run(part[1:-1]); run.italic = True
        else:
            run = par.add_run(part)
        if size:
            run.font.size = Pt(size)


def shade(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def add_table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    header, body = cells[0], [r for r in cells[2:]]
    table = doc.add_table(rows=1 + len(body), cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    size = 8 if len(header) > 5 else 9
    for i, row in enumerate([header] + body):
        for j, text in enumerate(row[:len(header)]):
            cell = table.cell(i, j)
            cell.paragraphs[0].text = ""
            for k, line in enumerate(text.split("<br>")):
                par = cell.paragraphs[0] if k == 0 else cell.add_paragraph()
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.keep_with_next = i < len(body)  # small tables: keep each on one page
                add_inline(par, line if i else f"**{line}**" if line and not line.startswith("**") else line, size)
            if i == 0:
                shade(cell, "D9E2F3")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_rule(doc):
    par = doc.add_paragraph()
    p_pr = par._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", "6"), ("space", "1"), ("color", "999999")):
        bottom.set(qn(f"w:{k}"), v)
    bdr.append(bottom); p_pr.append(bdr)


def convert(src, dst):
    base = src.parent
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.2))
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"; normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    for lvl, size in ((1, 15), (2, 13), (3, 11.5)):
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = "Calibri"; st.font.size = Pt(size); st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.space_before = Pt(12 if lvl == 1 else 8)
        st.paragraph_format.space_after = Pt(4)
    width = sec.page_width - sec.left_margin - sec.right_margin

    lines = src.read_text(encoding="utf-8").splitlines()
    i = 0
    first_h1 = True
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1; continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i]); i += 1
            add_table(doc, rows); continue
        if line.startswith("$$"):
            formula = line.strip("$ ")
            par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = par.add_run(formula); run.italic = True; run.font.name = "Cambria Math"
            i += 1; continue
        m = re.match(r"!\[(.*)\]\((.+)\)", line)
        if m:
            par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.keep_with_next = True
            par.add_run().add_picture(str(base / m.group(2)), width=width)
            i += 1; continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = line[level:].strip()
            if level == 1 and first_h1:
                par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = par.add_run(text); run.bold = True; run.font.size = Pt(20); run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)
                first_h1 = False
            elif level == 3 and first_h1 is False and len(doc.paragraphs) < 3:
                par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_inline(par, text, 13)
            else:
                h = doc.add_heading(level=min(level - 1, 3) if level > 1 else 1)
                add_inline(h, text)
            i += 1; continue
        if line.strip() == "---":
            add_rule(doc); i += 1; continue
        if line.startswith("> "):
            par = doc.add_paragraph(); par.paragraph_format.left_indent = Cm(0.8)
            add_inline(par, line[2:]); par.runs and setattr(par.runs[0].font, "italic", True)
            i += 1; continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", line)
        if m:
            indent, mark, text = m.groups()
            if mark in "-*":
                par = doc.add_paragraph(style="List Bullet 2" if len(indent) >= 2 else "List Bullet")
            else:  # literal number: Word's List Number would continue counting across separate lists
                par = doc.add_paragraph()
                par.paragraph_format.left_indent = Cm(0.63 + (0.63 if len(indent) >= 2 else 0))
                par.paragraph_format.first_line_indent = Cm(-0.63)
                text = f"{mark}\t{text}"
            add_inline(par, text)
            i += 1; continue
        # paragraph: join following non-empty, non-special lines
        text = line
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|>|---|\$\$|\s*([-*]|\d+\.)\s)", lines[i]):
            text += " " + lines[i].strip(); i += 1
        par = doc.add_paragraph()
        if text.startswith(("*Figura", "*Tabelul", "*Figure", "*Table")):
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(par, text, 9.5)
            par.paragraph_format.keep_with_next = text.startswith(("*Tabelul", "*Table"))
        else:
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_inline(par, text)
            par.paragraph_format.keep_with_next = text.endswith(":")  # an intro line stays with its table or list
    doc.core_properties.title = re.sub(r"[*_`]", "", next(l[2:] for l in lines if l.startswith("# ")))
    doc.core_properties.author = ""
    doc.save(dst)


if __name__ == "__main__":
    convert(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
    print("written", sys.argv[2])
