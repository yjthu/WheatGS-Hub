# -*- coding: utf-8 -*-
"""Fig. 7 composition, tightened: crop blank top/bottom bands of each panel row
(using the ink extent, identical crop for the two panels of a row) and use
small row gaps, so the five rows read as one compact block."""
import os
import numpy as np
from PIL import Image
import pymupdf as fitz

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)

ROW_A = ["Fig7a_pipeline"]
ROW_BC = ["Fig7b_genotype", "Fig7c_phenotype"]
ROW_M = ["Fig7_models"]
ROW_DE = ["Fig7d_cv_vs_test", "Fig7e_ceiling"]
ORDER = ROW_A + ROW_BC + ROW_M + ROW_DE
PAD_MM = 0.9          # breathing room kept around ink inside each panel strip
GAP_MM = 1.5          # vertical gap between strips (was 3.0 + panel blanks)
H_GAP_MM = 3.0        # horizontal gap between left/right panel within a row
DPI = 400.0

img = {n: Image.open(os.path.join(SRC, n + ".png")).convert("RGB") for n in ORDER}
ink = {}
for n, im in img.items():
    a = np.array(im.convert("L"))
    ys, xs = np.where(a < 245)
    h, w = a.shape
    ink[n] = (ys.min(), ys.max() + 1, w, h)   # top, bottom-excl, w, h

# --- row crop intervals in mm (top from page top)
pages_mm = {n: (img[n].width / DPI * 25.4, img[n].height / DPI * 25.4) for n in ORDER}
crop = {}
def group_crop(names):
    top = min(ink[n][0] / ink[n][3] * pages_mm[n][1] for n in names)
    bot = max(ink[n][1] / ink[n][3] * pages_mm[n][1] for n in names)
    return top, bot
for grp in (ROW_A, ROW_BC, ROW_M, ROW_DE):
    top, bot = group_crop(grp)
    page_h = pages_mm[grp[0]][1]
    t0 = max(0.0, top - PAD_MM); b0 = min(page_h, bot + PAD_MM)
    hh = b0 - t0
    for n in grp:
        crop[n] = (t0, hh)
        print("%-22s page %5.1f mm, ink %4.1f-%4.1f -> crop %4.1f-%4.1f (h %.1f)" %
              (n, page_h, top, bot, t0, b0, hh))

# --- geometry: rows and y positions (from top), total height
W_MM = pages_mm[ROW_A[0]][0]
H = crop[ROW_A[0]][1] + GAP_MM + crop[ROW_BC[0]][1] + GAP_MM + crop[ROW_M[0]][1] + GAP_MM + crop[ROW_DE[0]][1]
print("canvas %.1f x %.1f mm" % (W_MM, H))

# --- PNG
Wpx = img[ROW_A[0]].width
Hpx = int(round(H * DPI / 25.4))
canvas = Image.new("RGB", (Wpx, Hpx), "white")
y_mm = 0.0
for grp in (ROW_A, ROW_BC, ROW_M, ROW_DE):
    hh = crop[grp[0]][1]; top0 = crop[grp[0]][0]
    y0 = int(round(y_mm * DPI / 25.4)); hpx = int(round(hh * DPI / 25.4))
    if len(grp) == 1:
        n = grp[0]; im = img[n]; p0 = int(round(top0 / pages_mm[n][1] * im.height))
        strip = im.crop((0, p0, im.width, p0 + hpx))
        canvas.paste(strip, (0, y0))
    else:
        wgap = int(round(H_GAP_MM * DPI / 25.4)); x = 0
        for n in grp:
            im = img[n]; p0 = int(round(top0 / pages_mm[n][1] * im.height))
            strip = im.crop((0, p0, im.width, p0 + hpx))
            canvas.paste(strip, (x, y0)); x += im.width + wgap
    y_mm += hh + GAP_MM
canvas.save(os.path.join(OUT, "Fig7_external_panels.png"), dpi=(DPI, DPI))

# --- PDF (vector): clip each source page and place into a new page
MMPT = 72 / 25.4
doc = fitz.open()
pg = doc.new_page(width=W_MM * MMPT, height=H * MMPT)
y_mm = 0.0
for grp in (ROW_A, ROW_BC, ROW_M, ROW_DE):
    hh = crop[grp[0]][1]; top0 = crop[grp[0]][0]
    x_mm = 0.0
    for n in grp:
        sdoc = fitz.open(os.path.join(SRC, n + ".pdf")); sp = sdoc[0]
        pw, ph = sp.rect.width / MMPT, sp.rect.height / MMPT
        clip = fitz.Rect(0, top0 * MMPT, pw * MMPT, (top0 + hh) * MMPT)
        dst = fitz.Rect(x_mm * MMPT, y_mm * MMPT, (x_mm + pw) * MMPT, (y_mm + hh) * MMPT)
        pg.show_pdf_page(dst, sdoc, 0, clip=clip, keep_proportion=False)
        sdoc.close()
        x_mm += pw + H_GAP_MM
    y_mm += hh + GAP_MM
doc.set_metadata({"title": "", "creationDate": "", "modDate": ""})
doc.save(os.path.join(OUT, "Fig7_external_panels.pdf"), garbage=3, deflate=True)
print("wrote", os.path.join(OUT))
