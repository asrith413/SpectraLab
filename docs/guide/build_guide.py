"""Build docs/SpectraLab_Project_Guide.pdf. Usage, from the repository root: python docs/guide/build_guide.py"""
import json
import re
from pathlib import Path

import matplotlib
from reportlab import rl_config
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, NextPageTemplate, PageBreak, PageTemplate,
                                Paragraph, Preformatted, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from guide_text import GLOSSARY, write

HERE = Path(__file__).parent
rl_config.invariant = 1  # The same input always gives the same file.
pdfmetrics.registerFont(TTFont("Symbols", Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf"))
NAVY, TEAL, INK, MUTED, LINE, PALE, WARM = (HexColor(c) for c in ("#12243a", "#08717c", "#20262e", "#5c6670", "#d5dbe1", "#eef4f8", "#fdf3e7"))
WIDTH = A4[0]-4*cm


def style(name, **kw):
    return ParagraphStyle(name, **{"fontName": "Helvetica", "fontSize": 10, "leading": 14.6, "textColor": INK, **kw})


BODY = style("body", spaceAfter=7)
BULLET = style("bullet", leftIndent=14, bulletIndent=3, spaceAfter=3.5)
CELL = style("cell", fontSize=8.7, leading=11.6)
HEAD = style("head", fontName="Helvetica-Bold", fontSize=8.7, leading=11.6, textColor=white)
CAPTION = style("caption", fontSize=8.6, leading=11.6, textColor=MUTED, spaceBefore=4, spaceAfter=12)
H1 = style("h1", fontName="Helvetica-Bold", fontSize=20, leading=25, textColor=NAVY, spaceBefore=22, spaceAfter=10)
H2 = style("h2", fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=TEAL, spaceBefore=11, spaceAfter=5)
H3 = style("h3", fontName="Helvetica-Bold", fontSize=10.4, leading=14, textColor=NAVY, spaceBefore=6, spaceAfter=3)
CODE = style("code", fontName="Courier", fontSize=8.2, leading=11.4)
FORMULA = style("formula", leftIndent=16, spaceBefore=1, spaceAfter=8, fontSize=10.4)


def markup(text):
    """**bold**, *italic*, `code`, and a wider font for symbols that Helvetica lacks."""
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"`(.+?)`", r'<font face="Courier" size="-0.4">\1</font>', text)
    return re.sub(r"([\u2190-\u22ff\u0391-\u03c9]+)", r'<font face="Symbols">\1</font>', text)


class Guide:
    """The small set of building blocks that guide_text.write uses."""

    def __init__(self):
        self.story, self.chapter, self.section, self.figure, self.table_number = [], 0, 0, 0, 0
        self.example = json.loads((HERE/"worked-example.json").read_text(encoding="utf-8"))

    def h1(self, text):
        self.chapter, self.section = self.chapter+1, 0
        self.story += [CondPageBreak(11*cm), Paragraph(f"{self.chapter}. {text}", H1)]

    def h2(self, text):
        self.section += 1
        self.story += [CondPageBreak(4.5*cm), Paragraph(f"{self.chapter}.{self.section} {text}", H2)]

    def h3(self, text):
        self.story += [CondPageBreak(2.6*cm), Paragraph(markup(text), H3)]

    def keep(self, *blocks):
        """Hold blocks together, along with a heading directly above them."""
        blocks = list(blocks)
        while self.story and isinstance(self.story[-1], Paragraph) and self.story[-1].style.name in ("h2", "h3"):
            blocks.insert(0, self.story.pop())
        self.story.append(KeepTogether(blocks))

    def p(self, *paragraphs):
        self.story += [Paragraph(markup(text), BODY) for text in paragraphs]

    def bullets(self, *items):
        self.story += [Paragraph(markup(text), BULLET, bulletText="\u2022") for text in items]+[Spacer(1, 4)]

    def steps(self, *items):
        self.story += [Paragraph(markup(text), style("step", leftIndent=18, bulletIndent=2, spaceAfter=4.5), bulletText=f"{i}.") for i, text in enumerate(items, 1)]
        self.story.append(Spacer(1, 4))

    def formula(self, text):
        self.keep(self.story.pop(), Paragraph(markup(text), FORMULA))

    def code(self, text):
        block = Table([[Preformatted(text.strip("\n"), CODE)]], colWidths=[WIDTH])
        block.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PALE), ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
        self.story += [block, Spacer(1, 9)]

    def note(self, title, text, warm=False):
        block = Table([[Paragraph(markup(f"**{title}** {text}"), style("note", fontSize=9.5, leading=13.6))]], colWidths=[WIDTH])
        block.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), WARM if warm else PALE), ("LINEBEFORE", (0, 0), (0, -1), 3, HexColor("#e08a2e") if warm else TEAL),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 11), ("RIGHTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
        self.story += [Spacer(1, 3), block, Spacer(1, 10)]

    def table(self, header, rows, widths, caption=None):
        total = sum(widths)
        block = Table([[Paragraph(markup(c), HEAD) for c in header]]+[[Paragraph(markup(str(c)), CELL) for c in row] for row in rows],
                      colWidths=[WIDTH*w/total for w in widths], repeatRows=1)
        block.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 1), (-1, -1), .5, LINE),
                                   ("TOPPADDING", (0, 0), (-1, -1), 4.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]))
        if caption:
            self.table_number += 1
            title = Paragraph(markup(f"**Table {self.table_number}.** {caption}"), style("title", fontSize=8.6, leading=11.6, textColor=MUTED, spaceBefore=4, spaceAfter=4))
        parts = [title, block] if caption else [block]
        if len(rows) < 14:
            self.keep(*parts)
        else:
            self.story += parts
        self.story.append(Spacer(1, 11))

    def picture(self, name, width, framed=None):
        path = HERE/"images"/name
        w, h = ImageReader(str(path)).getSize()
        image = Image(str(path), width, width*h/w)
        framed = name.startswith("screen-") if framed is None else framed
        block = Table([[image]], colWidths=[width], hAlign="CENTER")
        block.setStyle(TableStyle([(side, (0, 0), (-1, -1), 0) for side in ("LEFTPADDING", "RIGHTPADDING", "TOPPADDING", "BOTTOMPADDING")]+([("BOX", (0, 0), (-1, -1), .7, LINE)] if framed else [])))
        return block

    def figure_of(self, names, caption, share=1.0):
        """One picture, or two side by side."""
        self.figure += 1
        names = [names] if isinstance(names, str) else names
        if len(names) == 1:
            block = self.picture(names[0], WIDTH*share)
        else:
            each = (WIDTH-10)/2
            block = Table([[self.picture(n, each) for n in names]], colWidths=[each+5]*2)
            block.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        self.keep(Spacer(1, 3), block, Paragraph(markup(f"**Figure {self.figure}.** {caption}"), CAPTION))

    def glossary(self):
        rows = sorted(GLOSSARY.items(), key=lambda item: re.sub(r"[^a-z0-9]", "", item[0].lower()))
        self.table(("Term", "Meaning"), [(f"**{term}**", meaning) for term, meaning in rows], (27, 73))
        self.story.pop()  # A trailing gap could push out an empty last page.


class Document(BaseDocTemplate):
    def afterFlowable(self, flowable):
        name = getattr(getattr(flowable, "style", None), "name", "")
        if name in ("h1", "h2") and flowable.getPlainText() != "Contents":
            text, level = flowable.getPlainText(), int(name[1])-1
            key = f"section-{text.split(' ')[0].rstrip('.')}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level, closed=level == 0)
            self.notify("TOCEntry", (level, text, self.page, key))


def cover(canvas, doc):
    canvas.setFillColor(NAVY); canvas.rect(0, A4[1]*.42, A4[0], A4[1]*.58, stroke=0, fill=1)
    canvas.setFillColor(HexColor("#58d0c4")); canvas.rect(2*cm, A4[1]-6.2*cm, 1.6*cm, .13*cm, stroke=0, fill=1)
    canvas.setFillColor(white); canvas.setFont("Helvetica-Bold", 40); canvas.drawString(2*cm, A4[1]-8.4*cm, "SpectraLab")
    canvas.setFont("Helvetica", 19); canvas.drawString(2*cm, A4[1]-9.7*cm, "Complete project guide")
    canvas.setFont("Helvetica", 12); canvas.setFillColor(HexColor("#c9d6e2"))
    for i, line in enumerate(("Detecting unfamiliar radio signal types when the signal is noisy:", "how it works, every feature of the website, what the results show,", "and a plain definition of every term.")):
        canvas.drawString(2*cm, A4[1]-(11.4+.68*i)*cm, line)
    image = ImageReader(str(HERE/"images"/"constellations.png")); w, h = image.getSize()
    canvas.drawImage(image, 2*cm, 3.1*cm, WIDTH, WIDTH*h/w)
    canvas.setFillColor(MUTED); canvas.setFont("Helvetica", 9)
    canvas.drawString(2*cm, 2*cm, "The nine signal types in the project: known types in blue, unknown types in orange, training extras in grey.")


def page(canvas, doc):
    canvas.setStrokeColor(LINE); canvas.setLineWidth(.6); canvas.line(2*cm, 1.55*cm, A4[0]-2*cm, 1.55*cm)
    canvas.setFillColor(MUTED); canvas.setFont("Helvetica", 8.2)
    canvas.drawString(2*cm, 1.1*cm, "SpectraLab: complete project guide"); canvas.drawRightString(A4[0]-2*cm, 1.1*cm, str(doc.page))


def main():
    guide = Guide()
    write(guide)
    contents = TableOfContents(dotsMinLevel=0)
    contents.levelStyles = [style("toc1", fontName="Helvetica-Bold", fontSize=9.3, spaceBefore=1, leading=11.2), style("toc2", fontSize=8.5, leading=9.2, leftIndent=14, textColor=MUTED)]
    document = Document(str(HERE.parent/"SpectraLab_Project_Guide.pdf"), pagesize=A4, title="SpectraLab: complete project guide", author="SpectraLab project",
                        subject="How the project works, its features, results and definitions")
    frame = Frame(2*cm, 1.9*cm, WIDTH, A4[1]-3.7*cm, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    document.addPageTemplates([PageTemplate("cover", [frame], onPage=cover), PageTemplate("page", [frame], onPage=page)])
    document.multiBuild([NextPageTemplate("page"), PageBreak(), Paragraph("Contents", H1), contents, PageBreak(), *guide.story])


if __name__ == "__main__":
    main()
