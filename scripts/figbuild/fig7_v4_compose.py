# -*- coding: utf-8 -*-
"""Stack the five panels of Fig. 7 v4; each is already saved with its own crop."""
import os
from PIL import Image
from pypdf import PdfReader, PdfWriter, PageObject, Transformation

import argparse as _ap
_parser = _ap.ArgumentParser(description=__doc__)
_parser.add_argument("--dir", default=".", help="directory for inputs/outputs")
D = _parser.parse_args().dir
NAMES = ["Fig7a_pipeline", "Fig7b_genotype", "Fig7c_phenotype",
         "Fig7_models", "Fig7d_cv_vs_test", "Fig7e_ceiling"]
GAP_MM = 3.0
GAP_TOP_MM = 1.5
mm = 72 / 25.4

a, b, c, models, d, e = [Image.open(os.path.join(D, n + ".png")).convert("RGB") for n in NAMES]
gap = int(round(GAP_MM * 400 / 25.4))


def row(x, y, g):
    out = Image.new("RGB", (x.width + g + y.width, max(x.height, y.height)), "white")
    out.paste(x, (0, 0)); out.paste(y, (x.width + g, 0))
    return out


r2, r3 = row(b, c, gap), row(d, e, gap)
g1 = int(round(GAP_TOP_MM * 400 / 25.4))
H = a.height + g1 + r2.height + gap + models.height + r3.height
sheet = Image.new("RGB", (a.width, H), "white")
sheet.paste(a, (0, 0)); sheet.paste(r2, (0, a.height + g1))
prediction_y = a.height + g1 + r2.height + gap
sheet.paste(r3, (0, prediction_y))
sheet.paste(models, (0, prediction_y + r3.height))
sheet.save(os.path.join(D, "Fig7_contact.png"))

tmp = PdfWriter()
for n in NAMES:
    tmp.add_page(PdfReader(os.path.join(D, n + ".pdf")).pages[0])
P = {n: p for n, p in zip(NAMES, tmp.pages)}
g = GAP_MM * mm
def h(n): return float(P[n].mediabox.height)
def w(n): return float(P[n].mediabox.width)

p2h, p3h = max(h("Fig7b_genotype"), h("Fig7c_phenotype")), max(h("Fig7d_cv_vs_test"), h("Fig7e_ceiling"))
W = w("Fig7a_pipeline")
g1 = GAP_TOP_MM * mm
Hp = h("Fig7a_pipeline") + g1 + p2h + g + h("Fig7_models") + p3h
out = PageObject.create_blank_page(width=W, height=Hp)
y = Hp - h("Fig7a_pipeline")
out.merge_transformed_page(P["Fig7a_pipeline"], Transformation().translate(0, y))
y -= g1 + p2h
for n, xo in (("Fig7b_genotype", 0.0), ("Fig7c_phenotype", w("Fig7b_genotype") + g)):
    out.merge_transformed_page(P[n], Transformation().translate(xo, y + p2h - h(n)))
y -= g + p3h
for n, xo in (("Fig7d_cv_vs_test", 0.0), ("Fig7e_ceiling", w("Fig7d_cv_vs_test") + g)):
    out.merge_transformed_page(P[n], Transformation().translate(xo, y + p3h - h(n)))
out.merge_transformed_page(P["Fig7_models"], Transformation().translate(0, 0))
wr = PdfWriter(); wr.add_page(out)
with open(os.path.join(D, "Fig7.pdf"), "wb") as fh:
    wr.write(fh)
print("PNG 180 x %.1f mm | PDF %.1f x %.1f mm" % (H / (a.width / 180.0), W / mm, Hp / mm))
