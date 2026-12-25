# -*- coding: utf-8 -*-
"""Stack the four Fig. S6 v2 panels: b|c, d, e."""
import os
from PIL import Image
from pypdf import PdfReader, PdfWriter, PageObject, Transformation

import argparse as _ap
_parser = _ap.ArgumentParser(description=__doc__)
_parser.add_argument("--dir", default=".", help="directory for inputs/outputs")
D = _parser.parse_args().dir
NAMES = ["FigS6b", "FigS6c", "FigS6d", "FigS6e"]
GAP_TOP_MM, GAP_MM = 1.5, 3.0
mm = 72 / 25.4

b, c, d, e = [Image.open(os.path.join(D, n + ".png")).convert("RGB") for n in NAMES]
gap = int(round(GAP_MM * 400 / 25.4))
gap1 = int(round(GAP_TOP_MM * 400 / 25.4))

row = Image.new("RGB", (b.width + gap + c.width, max(b.height, c.height)), "white")
row.paste(b, (0, 0)); row.paste(c, (b.width + gap, 0))
H = row.height + gap1 + d.height + gap + e.height
W = max(row.width, d.width, e.width)
sheet = Image.new("RGB", (W, H), "white")
sheet.paste(row, ((W - row.width) // 2, 0))
sheet.paste(d, ((W - d.width) // 2, row.height + gap1))
sheet.paste(e, ((W - e.width) // 2, row.height + gap1 + d.height + gap))
sheet.save(os.path.join(D, "FigS6_contact.png"))

tmp = PdfWriter()
for n in NAMES:
    tmp.add_page(PdfReader(os.path.join(D, n + ".pdf")).pages[0])
P = {n: p for n, p in zip(NAMES, tmp.pages)}
g, g1 = GAP_MM * mm, GAP_TOP_MM * mm


def h(n):
    return float(P[n].mediabox.height)


def w(n):
    return float(P[n].mediabox.width)


rowh = max(h("FigS6b"), h("FigS6c"))
Hp = rowh + g1 + h("FigS6d") + g + h("FigS6e")
top_width = w("FigS6b") + g + w("FigS6c")
Wp = max(top_width, w("FigS6d"), w("FigS6e"))
left = (Wp - top_width) / 2
out = PageObject.create_blank_page(width=Wp, height=Hp)
y = Hp - rowh
out.merge_transformed_page(P["FigS6b"], Transformation().translate(left, y + rowh - h("FigS6b")))
out.merge_transformed_page(P["FigS6c"], Transformation().translate(left + w("FigS6b") + g, y + rowh - h("FigS6c")))
y -= g1 + h("FigS6d")
out.merge_transformed_page(P["FigS6d"], Transformation().translate((Wp - w("FigS6d")) / 2, y))
y -= g + h("FigS6e")
out.merge_transformed_page(P["FigS6e"], Transformation().translate((Wp - w("FigS6e")) / 2, y))
wr = PdfWriter(); wr.add_page(out)
with open(os.path.join(D, "FigS6.pdf"), "wb") as fh:
    wr.write(fh)
print("PNG %.1f x %.1f mm | PDF %.1f x %.1f mm"
      % (W / (400 / 25.4), H / (400 / 25.4), Wp / mm, Hp / mm))
