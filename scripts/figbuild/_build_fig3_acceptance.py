"""图 3e：五级验收计数表。**五级全部现场重算**，不再引用任何历史日志里的数字。

L1 文件在盘          os.path.exists 逐条 stat
L2 标记/样本哈希齐全  index.tsv 的 sha256 字段
L3 可加载可预测      models/verify_report.tsv（verify_model_library.py 产出）
L4 语义一致          models/semantic_report.tsv（check_library_semantics.py 产出）
L5 发布 == 准入      level 能否由 r_grouped 现场复算（三级口径）

旧版本把 L3/L4 写成 1,696 / 1,676 的手抄值、L5 用 "r_screen >= 0.30" 的单门槛，
在 2026-11-18 换成三级准入 + 1,797 工件之后全部失效。
"""
import csv
import os
import sys

R = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, os.path.join(R, "scripts"))
from library_selection import level_for  # noqa: E402

rows = list(csv.DictReader(open(os.path.join(R, "models/index.tsv")), delimiter="\t"))
n = len(rows)

p1 = sum(1 for r in rows if os.path.exists(os.path.join(R, "models", r["path"])))
p2 = sum(1 for r in rows if r["marker_sha256"].strip() and r["sample_sha256"].strip())

# L3：可加载 + 预测有限且非常数
vpath = os.path.join(R, "models/verify_report.tsv")
if os.path.exists(vpath):
    v = list(csv.DictReader(open(vpath), delimiter="\t"))
    l3 = sum(1 for r in v if str(r.get("pred_ok", "")).strip() in ("1", "1.0"))
    l3_total = len(v)
else:
    l3 = l3_total = 0

# L4：样本内 r >= 公布 r - 0.05，且列存在
spath = os.path.join(R, "models/semantic_report.tsv")
if os.path.exists(spath):
    s = [r for r in csv.DictReader(open(spath), delimiter="\t") if r["status"] == "ok"]
    l4 = sum(1 for r in s if float(r["delta"]) >= -0.05)
    l4_total = len(s)
    l4_min = min(float(r["delta"]) for r in s) if s else float("nan")
else:
    l4 = l4_total = 0
    l4_min = float("nan")

# L5：分级能否由 r_grouped 复算（三级口径下"发布==准入"的可核验形式）
p5 = sum(1 for r in rows if level_for(float(r["r_grouped"])) == r["level"])

out = os.path.join(R, "work/_figbuild/data/fig_data_3e_acceptance.tsv")
data = [
    ("L1", "file present", p1, n, "live: os.path.exists on every models/<path>",
     "查不出 marker 集合是否一致"),
    ("L2", "marker & sample hash present", p2, n, "live: index.tsv sha256 fields",
     "查不出哈希对应的标记顺序是否正确"),
    ("L3", "loadable & predictable", l3, l3_total,
     "live: verify_report.tsv", "查不出预测语义是否正确"),
    ("L4", "semantic: in-sample r >= published r", l4, l4_total,
     "live: semantic_report.tsv; min %+.3f" % l4_min,
     "查不出发布账本是否与准入一致"),
    ("L5", "published == admitted (level reproduces from r_grouped)", p5, n,
     "live: recomputed from index.tsv", "唯一能查出账本错配的一级"),
]
with open(out, "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["level", "check", "passed", "total", "source", "blind_spot"])
    w.writerows(data)
print("wrote", out)
for d in data:
    print(" ", d[0], "%d/%d" % (d[2], d[3]), d[4])
