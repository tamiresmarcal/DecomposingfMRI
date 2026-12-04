"""Build one timeline slide per Notion Tag -> timelines.pptx (native, editable shapes).

Per tag: the TOP_N most-cited non-review papers + every review in that tag.
Input: citations.tsv (fetch_citations.py). Optional column 'quote' is shown on the card.
"""
import csv, sys, textwrap
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = Path(__file__).parent
TOP_N = 6
TAGS = {"MW": "Movie-Watching", "BI": "Brain Inference", "BM": "Brain Mapping", "DS": "Dataset",
        "MC": "Mathematics and Computation", "NE": "Neuroesthetic", "ML": "Multi-level analyses",
        "PM": "Precision Medicine", "BF": "Brain Forecasting"}
ORIG, REV = RGBColor(0x25, 0x7D, 0xE0), RGBColor(0xF4, 0x72, 0x30)   # blue / orange
INK, INK2, RULE = RGBColor(0x1F, 0x1F, 0x1F), RGBColor(0x6B, 0x6B, 0x6B), RGBColor(0xBF, 0xBF, 0xBF)
W, H = Inches(13.333), Inches(7.5)

def load():
    rows = list(csv.DictReader(open(HERE / "citations.tsv"), delimiter="\t"))
    seen, out = set(), []
    for r in rows:                                   # drop Notion duplicates (same DOI)
        key = (r.get("doi_found") or r["title"]).lower()
        if key in seen: continue
        seen.add(key)
        r["tags"] = r["tags"].split(",")
        r["c"] = int(r["citations"]) if r["citations"] else -1
        out.append(r)
    return out

def select(rows, tag):
    inn = [r for r in rows if tag in r["tags"]]
    rev = [r for r in inn if "RV" in r["tags"]]
    top = sorted([r for r in inn if "RV" not in r["tags"]], key=lambda r: -r["c"])[:TOP_N]
    return sorted(top + rev, key=lambda r: (int(r["year"]), r["first_author"]))

def text(slide, x, y, w, h, runs, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(x, y, w, h); tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"): setattr(tf, m, 0)
    for i, (s, size, bold, color, italic) in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = s
        r.font.size, r.font.bold, r.font.italic = Pt(size), bold, italic
        r.font.color.rgb = color; r.font.name = "Calibri"
    return tb

def slide_for(prs, tag, papers):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    nrev = sum("RV" in p["tags"] for p in papers)
    text(s, Inches(0.5), Inches(0.35), Inches(12), Inches(0.6), [(TAGS[tag], 30, True, INK, False)])
    text(s, Inches(0.5), Inches(0.95), Inches(12), Inches(0.4),
         [(f"{len(papers) - nrev} artigos mais citados + {nrev} review{'s' if nrev != 1 else ''}", 14, False, INK2, False)])
    # legend (identity never by color alone: circle vs diamond)
    lx = Inches(9.6)
    for i, (shape, col, lab) in enumerate([(MSO_SHAPE.OVAL, ORIG, "Artigo original"), (MSO_SHAPE.DIAMOND, REV, "Review")]):
        m = s.shapes.add_shape(shape, lx + Inches(1.7) * i, Inches(1.05), Inches(0.16), Inches(0.16))
        m.fill.solid(); m.fill.fore_color.rgb = col; m.line.fill.background()
        text(s, lx + Inches(1.7) * i + Inches(0.22), Inches(1.0), Inches(1.4), Inches(0.3), [(lab, 12, False, INK2, False)])

    axis_y, left, right = Inches(4.2), Inches(0.6), Inches(12.73)
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, left, axis_y, right, axis_y)
    ln.line.color.rgb = RULE; ln.line.width = Pt(2)

    n = len(papers); step = (right - left) / n
    card_w = min(Inches(2.9), int(step * 2) - Inches(0.35))      # cards alternate, so 2 slots wide
    for i, p in enumerate(papers):
        cx = int(left + step * (i + 0.5)); up = i % 2 == 0
        col = REV if "RV" in p["tags"] else ORIG
        stem_top, stem_bot = (Inches(3.35), axis_y) if up else (axis_y, Inches(5.05))
        st = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, cx, stem_top, cx, stem_bot)
        st.line.color.rgb = RULE; st.line.width = Pt(1)
        d = Inches(0.2)
        m = s.shapes.add_shape(MSO_SHAPE.DIAMOND if col is REV else MSO_SHAPE.OVAL, cx - d // 2, axis_y - d // 2, d, d)
        m.fill.solid(); m.fill.fore_color.rgb = col
        m.line.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); m.line.width = Pt(2)
        text(s, cx - Inches(0.4), axis_y + (Inches(0.15) if up else -Inches(0.42)), Inches(0.8), Inches(0.28),
             [(p["year"], 12, True, INK, False)], align=PP_ALIGN.CENTER)

        cit = f"{p['c']:,}".replace(",", ".") + " citações" if p["c"] >= 0 else "citações: n/d"
        title = textwrap.shorten(p["title"], 95, placeholder="…")
        quote = (p.get("quote") or "").strip()
        runs = [(f"{p['first_author']} et al., {p['year']}", 11, True, INK, False),
                (title, 10, False, INK, False),
                (cit, 9, False, INK2, False),
                (f"“{quote}”" if quote else "“quote…”", 9, False, INK2 if quote else RULE, True)]
        ch = Inches(1.9)
        cy = (Inches(3.35) - ch) if up else Inches(5.1)
        cx0 = min(max(cx - card_w // 2, Inches(0.3)), W - Inches(0.3) - card_w)
        text(s, cx0, cy, card_w, ch, runs, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.BOTTOM if up else MSO_ANCHOR.TOP)
    text(s, Inches(0.5), Inches(7.1), Inches(12.3), Inches(0.3),
         [("Citações: Crossref (is-referenced-by-count), dez/2026 — tende a ser menor que o Google Scholar.", 9, False, INK2, False)])

def main(tags=None):
    rows = load()
    prs = Presentation(); prs.slide_width, prs.slide_height = W, H
    for t in tags or TAGS:
        ps = select(rows, t)
        if ps: slide_for(prs, t, ps)
    prs.save(HERE / "timelines.pptx"); print("wrote", HERE / "timelines.pptx")

if __name__ == "__main__":
    main(sys.argv[1:] or None)
