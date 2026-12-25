"""Fig 3｜Model evaluation: multiple metrics, rank behaviour, and measurement consistency."""
import argparse, csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap, LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S

W, H = 180.0, 210.0
CROP_Y0 = 3.0
INK, MUTE, FAINT = "#12283f", "#5a6672", "#9aa7b3"
EDGE, RULE = "#c5d0da", "#dfe4ea"
WARN, ACC = "#8a6d3b", "#1b3f66"
def F(v): return round(max(6.0, 6.0+(v-3.0)*0.60), 2)   # 2026-11-23 下限 5.0→6.0
CMAP_HEAT = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.16, 0.95, 256)))
FIG = None
ORDER = ("rrblup","rkhs","rf","lightgbm","menet","dnngp")
LABEL = {"rrblup":"RR-BLUP","rkhs":"RKHS","rf":"RF","lightgbm":"LightGBM","menet":"MLP","dnngp":"DNNGP"}
# 六类一律按学习范式命名，不混入模型名：RF 是 bagging（bootstrap 聚合 + 随机特征子空间），
# 与 LightGBM 的 boosting 成对；写成 "forest" 会与其余五类的粒度不一致。
TYPE = {"rrblup":"ridge / mixed","rkhs":"kernel","rf":"bagging","lightgbm":"boosting",
        "menet":"neural net","dnngp":"deep CNN"}
COLOR = {"rrblup":"#1b3f66","rkhs":"#5b87ab","rf":"#c8873f","lightgbm":"#d9c6a4","menet":"#9dc0b2","dnngp":"#5a6672"}

# 40 个面板的短名。机械截断（[:8]）会把 MERGED_WDP_plus_SpringAM_panel 和
# MERGED_WDP_plus_HWWAMP 都压成 "MERGED_W"，而 40 列只分到 1.8 mm/列，
# 竖排最多约 9 个字符 —— 所以必须人工命名，不能靠切片。图注给出全名对照。
SHORT = {
    "Brazil_Panel": "Brazil", "GABI_90K": "GABI90K",
    "MERGED_WDP_plus_SpringAM_panel": "mWDP+SP", "MERGED_WDP_plus_HWWAMP": "mWDP+HW",
    "T3_NSGCwheat9K_4X": "NSGC9K-4X", "T3_NSGCwheat9K_spring": "NSGC-SP",
    "T3_NSGCwheat9K_winter_fac": "NSGC-WF",
    "T3_TCAP90K_LeafRustPanel": "TCAP-Leaf", "T3_TCAP90K_SWWpanel": "TCAP-SWW",
    "T3_TCAP90K_YQV14": "TCAP-YQV", "T3_TCAP90K_SpringAM_panel": "TCAP-SP",
    "T3_TCAP90K_CSRVAL14": "TCAP-CSR", "T3_TCAP90K_HWWAMP": "TCAP-HW",
    "T3_WDP": "WDP", "EU_TG344": "EU-TG344", "GP503_4K": "GP503-4K",
    "GP502_90K": "GP502-90K", "GP502_4K": "GP502-4K", "GDP_Durum": "GDP-Durum",
    "SC2": "SC2", "SC224": "SC224", "Roseworthy_AGT": "Rosew-AGT",
    "Wheat599": "Wheat599", "USDA_WW264": "WW264",
    "Wheat_1": "Wheat1", "Wheat_2": "Wheat2", "Wheat_3": "Wheat3",
    "Wheat_4": "Wheat4", "Wheat_5": "Wheat5", "Wheat_6": "Wheat6",
    "GABI_35K": "GABI35K", "GABI_TROST_135K": "TROST135K",
    "CIMMYT_GBS24k": "GBS24k", "CIMMYT_GCA1205": "GCA1205", "CIMMYT_130K": "130K",
    "WW_AGRO_GWAS": "AGRO-GWAS", "CN_Landrace272": "CN-Land",
    "IARI_35K": "IARI35K", "OV-P1": "OV-P1", "OV-J1": "OV-J1",
}


def short_of(name):
    """缺键就报错 —— 新面板进来时宁可让它炸，也不要悄悄退回到截断。"""
    if name not in SHORT:
        raise KeyError("no short label for panel %r; add it to SHORT" % name)
    return SHORT[name]

def rd(p):
    with open(p, encoding="utf-8") as fh: return list(csv.DictReader(fh, delimiter="\t"))
def head(ax,x,y,letter,title,sub=None):
    S.remember(letter,title)
    letter = letter.upper()
    ax.text(x,y,letter,fontsize=8,fontweight="bold",color="black",va="top")
    if os.environ.get("FIG_TITLES", "1") != "0":
        ax.text(x+6.5,y-0.4,title,fontsize=F(5),color=INK,va="top",fontweight="bold")
    if sub: ax.text(178,y-0.6,sub,fontsize=F(3),color=MUTE,va="top",ha="right")
def sub(r): return FIG.add_axes(r)
def frame(ax, lw=0.7):
    """深色 X/Y 轴线。原来的四边框是 0.4 pt 的 #c5d0da，在 180 mm 版面里几乎看不见，
    读者判断不出数据区从哪开始；纸张惯例是只画左 + 下两条深线，顶与右去掉。"""
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(INK)
        ax.spines[sp].set_linewidth(lw)

def panel_a(ax,p2f):
    head(ax,2,208,"a","Fold-level distributions of four metrics, by model family")
    # 四列与 (g) 的四个评分规则一一对应：r / NRMSE / OV10 / SEL10。
    # r^2 已撤下：它是决定系数（1-SS_res/SS_tot），折级 37.3% 为负、p01=-35、极端值到 -2e25，
    # 用 -0.3 的下界会裁掉 14.7% 的折，画出来的分布是截断的。SEL10 只裁 4.2%，且上界恰为 1.0。
    specs=[("$r$","r",(-0.3,1.0)),("NRMSE","nrmse",(0,1)),("top-10 overlap","top10_overlap",(0,1)),
           ("top-10 selection efficiency","top10_sel_eff",(-0.3,1.0))]
    rng=np.random.default_rng(7)
    ax.text(3,185,"metric value",rotation=90,fontsize=F(2.9),color=INK,va="center",ha="center")
    for j,(title,col,ylim) in enumerate(specs):
        x=11+j*41
        a=sub([x/W,169/H,34/W,32/H])
        parts=[]
        for m in ORDER:
            v=np.array([float(r[col]) for r in p2f if r["model"]==m and r[col] not in ("","NA")])
            v=v[np.isfinite(v)&(v>=ylim[0])&(v<=ylim[1])]
            parts.append(v if v.size else np.array([np.nan]))
        vp=a.violinplot(parts,positions=range(6),widths=0.62,showextrema=False,bw_method=0.25)
        for k,b in enumerate(vp["bodies"]):
            b.set_facecolor(COLOR[ORDER[k]]); b.set_alpha(0.32); b.set_edgecolor("none")
        for i,v in enumerate(parts):
            s=rng.choice(v,size=min(90,len(v)),replace=False)
            a.scatter(np.full(s.size,i)+rng.uniform(-0.13,0.13,s.size),s,s=1.1,color=INK,alpha=0.22,linewidths=0,zorder=3)
            med=np.median(v); a.plot([i-0.18,i+0.18],[med,med],color=INK,lw=1.2,zorder=4)
        a.set_xlim(-0.7,5.7); a.set_ylim(*ylim); a.set_xticks(range(6))
        a.set_xticklabels([LABEL[m] for m in ORDER],fontsize=F(2.6),rotation=32,ha="right")
        a.set_yticks([ylim[0],(ylim[0]+ylim[1])/2,ylim[1]])
        a.tick_params(labelsize=F(2.7),length=1.4,pad=1.0)
        a.set_title(title,fontsize=F(3.4),color=INK,pad=2)
        a.grid(axis="y",color=RULE,lw=0.35,zorder=0)
        for sp in ("left","bottom"):
            a.spines[sp].set_visible(True); a.spines[sp].set_color(INK); a.spines[sp].set_linewidth(0.6)
        for sp in ("right","top"): a.spines[sp].set_visible(False)

def panel_b(ax,heat):
    head(ax,2,156,"b","Mean $r$ per panel, and rank-1 counts by model")
    vals={m:np.array([float(r[m]) for r in heat]) for m in ORDER}
    mat=np.vstack([vals[m] for m in ORDER])
    ranks=np.argsort(np.argsort(-mat,axis=0),axis=0)+1
    a=sub([16/W,128/H,72/W,23/H])
    im=a.imshow(mat,aspect="auto",cmap=CMAP_HEAT,vmin=0.05,vmax=0.66,interpolation="nearest")
    a.set_yticks(range(6)); a.set_yticklabels([LABEL[m] for m in ORDER],fontsize=F(3))
    labs=[short_of(r["panel"]) for r in heat]
    a.set_xticks(range(len(labs)))
    # 40 列只分到 1.8 mm；F() 的下限是 5 pt，压不动，这里直接给点数。
    a.set_xticklabels(labs,fontsize=4.6,rotation=90,ha="center",va="top")
    # pad=6 pt：标签从轴底 128 mm 下移到 ~125.9 mm，色带才能插在热图与标签之间
    a.tick_params(length=0,pad=8.5)
    cbax=FIG.add_axes([90/W,128/H,2.5/W,23/H])
    cb=FIG.colorbar(im,cax=cbax); cb.set_ticks([0.2,0.4,0.6]); cb.ax.tick_params(labelsize=F(2.6),length=1)
    cb.outline.set_linewidth(0.35)

    # 每列的赢家做成一条色带，紧贴热图底边：40 格与 40 列严格同宽同位，
    # 这才是唯一能"对齐"的写法 —— wins 是 6 个方法的汇总，6 和 40 数量不同，
    # 右侧那六根条形无论横排竖排都落不到列上。色带看逐列分布，条形看合计。
    _cw=(88.0-16.0)/mat.shape[1]
    for _j in range(mat.shape[1]):
        _w=ORDER[int(np.argmin(ranks[:,_j]))]
        ax.add_patch(Rectangle((16+_j*_cw,126.4),_cw-0.12,1.4,
                               facecolor=COLOR[_w],edgecolor="none",zorder=3))
    ax.text(3.5,126.0,"top-ranked\nmodel",fontsize=F(2.3),color=MUTE,va="center",linespacing=1.1)

    # rank-1 计数：横向条形 + chance 基线。模型名用 (d) 面板同一套短歌（RR/RK/RF/LGB/MLP/DN），
    # 全名放不下 —— colorbar 的刻度标签到 96.2，右侧只剩 26 mm。
    # 不加行背景：条形本身已经给出长度，底色只是多一层灰。
    NAME={"rrblup":"RR","rkhs":"RK","rf":"RF","lightgbm":"LGB","menet":"MLP","dnngp":"DN"}
    BARX0, BARW = 105.65, 13.85
    BX=lambda v: BARX0+v/40.0*BARW
    TY,TRH=141.5,4.7
    y_bot=TY-5*TRH-2.2
    # chance 线：六方法可互换时各赢 40/6 = 6.7 个面板；没有基线就无法判断 8 是高还是低
    ax.plot([BX(6.7),BX(6.7)],[y_bot,TY+TRH/2+0.4],color=WARN,lw=0.5,
            ls=(0,(1.6,1.4)),zorder=1)
    ax.plot([BARX0,BARX0+BARW],[y_bot,y_bot],color=INK,lw=0.5,solid_capstyle="butt")
    count_box = dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none")
    for i,m in enumerate(ORDER):
        n1=int((ranks[i]==1).sum())
        y2=TY-i*TRH
        ax.text(BARX0-1.4,y2,NAME[m],fontsize=F(2.9),color=INK,va="center",ha="right",
                fontweight="bold" if m=="rrblup" else "normal")
        if n1:
            ax.add_patch(Rectangle((BARX0,y2-1.2),BX(n1)-BARX0,2.4,
                                   facecolor=COLOR[m],edgecolor="none",zorder=2))
        # 数字紧贴条末端：不做右对齐的定宽列，因为条长差 20 倍时会离得很远
        ax.text(BX(n1)+1.3,y2,"%d"%n1,fontsize=F(2.9),color=INK,va="center",ha="left",
                bbox=count_box)
    ax.text(101.5,TY+7.6,"ranked first / 40",fontsize=F(2.8),color=INK,va="center",fontweight="bold")
    ax.text(101.5,TY+4.6,"chance 6.7 = 40/6",fontsize=F(2.5),color=WARN,va="center")

def panel_c(ax,idx,reg):
    # 左侧 131→134、宽 43→40（右边线仍落在 174）：b 的 rank-1 数值（最右 "21" 到 117.2）
    # 与 c 的 y 轴标题（122.8）原只隔 5.6 mm，收窄并右移后留出 8.6 mm；
    # 下面两行色块图例同步下移 2.2 mm，与 "r (screening half)" 拉开。
    head(ax,126,156,"c","Screening versus reported half, by tier")
    # 高 25 而不是 29：给两行色块图例腾出 xlabel 之下的空间（图例压住
    # "r (screening half)" 是排版事故，不是数值问题）
    a=sub([134/W,126/H,40/W,25/H])
    sh=np.array([float(r["r_screen"]) for r in idx]); rv=np.array([float(r["r_value"]) for r in idx])
    lv=np.array([r.get("level","") for r in idx])
    # 2026-11-18：0.30 不再是准入门槛（三级闸门按 grouped-fold r 定级），而这两根轴都
    # 不是定级依据。按 tier 着色才如实反映"谁被发布、发布成哪一档"；若仍按 0.30 分色，
    # 读者会把分色线当成准入门，正好讲反 —— archive 档的 r_value 最高 0.568，
    # 比 recommended 档的下限 0.232 还高，同一根轴上横跨三档。
    ex=[r for r in reg if str(r.get("ship","0")).strip() in ("0","0.0")
        and r.get("r_screen") and r.get("r_value")]
    exs=np.array([float(r["r_screen"]) for r in ex]); exv=np.array([float(r["r_value"]) for r in ex])
    # 四级必须靠亮度分层区分：未发布是背景雾（小、虚、中性灰），三档由浅到深。
    # #a9bfd0 与灰 #d6dce2 亮度只差 0.1，在 600 dpi 下也糊成一片，故各拉开一档。
    a.scatter(exs,exv,s=1.3,color="#d3dae0",alpha=0.45,linewidths=0,zorder=1)
    TIERS=(("archive","#9cb8ce",2.4,0.9),("usable","#4d7a9e",2.4,0.9),
           ("recommended",ACC,2.6,0.92))
    for name,col,sz,al in TIERS:
        k=(lv==name)
        a.scatter(sh[k],rv[k],s=sz,color=col,alpha=al,linewidths=0,zorder=2)
    a.plot([0,1],[0,1],color=MUTE,lw=0.5,ls=(0,(3,2)),zorder=1)
    a.set_xlim(0,1); a.set_ylim(0,1); a.set_xticks([0,0.5,1]); a.set_yticks([0,0.5,1])
    a.tick_params(labelsize=F(2.8),length=1.2,pad=1)
    a.set_xlabel("$r$ (screening half)",fontsize=F(3.0),labelpad=0.3)
    a.set_ylabel("$r$ (reported half)",fontsize=F(3.0),labelpad=1)
    a.grid(color=RULE,lw=0.3,zorder=0); frame(a)
    a.text(0.97,0.05,"Pearson $r$ = %.2f; half gap %.2f"%(np.corrcoef(sh,rv)[0,1],
           float(np.median(np.abs(rv-sh)))),transform=a.transAxes,
           fontsize=F(2.6),color=INK,ha="right",va="bottom",zorder=6,
           bbox=dict(facecolor="white",edgecolor="none",pad=1.2,alpha=0.82))
    # 文字图例读者对不上颜色，必须配真实色块；两行四组。
    # 下移后不再与 xlabel 相碰，字号引擎把第一行也放到 7.5 pt（此前被压到 6.86）——
    # 所以列宽必须按 7.5 pt 排：recommended 1,008 宽 24.3 mm，色块 1.6 + 间隔 0.6；
    # 第一列 x=121.6、第二列 x=149.6，最右 not published 1,593 落在 174.9（与原右缘一致）。
    n={k:int((lv==k).sum()) for k in ("recommended","usable","archive")}
    for lab,cnt,col,x,y in (("recommended",n["recommended"],ACC,121.6,116.5),
                            ("usable",n["usable"],"#4d7a9e",149.6,116.5),
                            ("archive",n["archive"],"#9cb8ce",121.6,113.6),
                            ("not published",len(ex),"#d3dae0",149.6,113.6)):
        ax.add_patch(Rectangle((x,y),1.6,1.6,facecolor=col,edgecolor="none"))
        ax.text(x+2.2,y+0.8,"%s %s"%(lab,format(cnt,",")),fontsize=F(2.5),color=MUTE,va="center")

def panel_d(ax,summ,med,sch):
    # 整块右移 3 mm（色块/模型名/点阵/r PUB 与 N 列）：d 的色标刻度（-0.4 右缘 78.7）
    # 与色块（79）原只隔 0.3 mm，右移后 3.3 mm；图例行距 5.4→5.6、色块到模型名 3.8→4.8 mm。
    head(ax,85,111,"e","Median $r$ by model and fold scheme")
    # 表格换成点阵：读者要看的是"六族之间挤不挤"和"三个折方案之间开不开"，
    # 这两件事在 24 个三位小数里看不出来，在一条横轴上却是显然的。
    ORD_S=sorted(ORDER,key=lambda m:-sch[(m,"fold_grouped")])
    # 收窄到 146：原来 160 让整块撑满右半页，视觉上比别的面板重
    x0,x1=100.0,152.0
    LO,HI=0.25,0.55
    def X(v): return x0+(float(v)-LO)/(HI-LO)*(x1-x0)
    # 5.6 而不是 6.0：六行之间本来没有额外信息，行距一松整块就散
    ytop,dy=99.5,5.6
    ybot=ytop-5*dy
    # 0.30 / 0.40 是 usable / recommended 的下界：画出来才看得出 grouped 中位数
    # 整段落在 0.30-0.40 之内，而 random / env 都在这条带之上。
    for v in (0.30,0.40):
        ax.plot([X(v),X(v)],[ybot-4.4,ytop+3.0],color=RULE,lw=0.5,ls=(0,(1.6,1.6)),zorder=0)
    ax.plot([82,173],[ybot-3.2,ybot-3.2],color=INK,lw=0.6,solid_capstyle="butt")
    for v in (0.30,0.40,0.50):
        # 只有数字没有 tick，读者看不出数字落在轴上哪一点；短线从轴线往下伸 1.2 mm
        ax.plot([X(v),X(v)],[ybot-3.2,ybot-3.95],color=INK,lw=0.6,solid_capstyle="butt")
        ax.text(X(v),ybot-5.7,"%.2f"%v,fontsize=F(2.7),color=MUTE,ha="center",va="center")
    ax.text(160,ytop+4.3,"$r$ PUB",fontsize=F(2.6),color=INK,ha="right",va="center",
            fontweight="bold")
    ax.text(172,ytop+4.3,"N",fontsize=F(2.6),color=INK,ha="right",va="center",
            fontweight="bold")
    # 行带 + 上下界：点阵图没有坐标轴框，六行会漂在空白里，读者看不出这是一张表
    for i in range(len(ORD_S)):
        if i%2==0:
            ax.add_patch(Rectangle((82,ytop-i*dy-dy/2),91,dy,facecolor="#f7f9fb",
                                   edgecolor="none",zorder=-2))
    ax.plot([82,173],[ytop+dy/2,ytop+dy/2],color=INK,lw=0.6,solid_capstyle="butt")
    for i,m in enumerate(ORD_S):
        y=ytop-i*dy
        ax.add_patch(Rectangle((82,y-1.1),2.2,2.2,facecolor=COLOR[m],edgecolor="none",
                               zorder=1))
        ax.text(89,y,LABEL[m],fontsize=F(3.1),color=INK,va="center",
                fontweight="bold" if m=="rrblup" else "normal")
        rnd,grp,env=sch[(m,"fold_random")],sch[(m,"fold_grouped")],sch[(m,"fold_env")]
        # 连线只连 random->grouped：同一批单元上换折结构，差值就是折结构本身的代价；
        # env 的单元集与另两者零重叠（图注已声明），所以不连线、只放点。
        ax.plot([X(rnd),X(grp)],[y,y],color=COLOR[m],lw=0.9,alpha=0.5,zorder=1)
        ax.plot([X(rnd)],[y],marker="o",ms=2.6,mfc="white",mew=0.7,mec=COLOR[m],zorder=3)
        ax.plot([X(grp)],[y],marker="o",ms=2.7,color=COLOR[m],zorder=4)
        # env 用竖线而不是方块：DNNGP 的 random(0.382) 与 env(0.391) 只差 2 mm，
        # 两个面状标记会叠成一个，竖线穿过圆点时两者都还看得见
        ax.plot([X(env)],[y],marker="|",ms=5.4,mew=1.1,color=COLOR[m],zorder=4)
        ax.text(160,y,"%.3f"%med[m],fontsize=F(3.0),color=INK,va="center",ha="right")
        ax.text(172,y,"%d"%summ["by_model"][m],fontsize=F(2.9),color=MUTE,va="center",ha="right")
    # 图例用真实标记画，不用 unicode 字符 —— 字重和大小才与图内点一致
    yl=ybot-9.2; lx=100.0
    for mk,fc,ec,lab in (("o","white",INK,"random"),("o",INK,INK,"grouped"),
                         ("|",INK,INK,"env")):
        ax.plot([lx],[yl],marker=mk,ms=2.2,mfc=fc,mec=ec,mew=0.6,zorder=5)
        ax.text(lx+2.4,yl,lab,fontsize=F(2.6),color=MUTE,va="center")
        lx+=5.2+len(lab)*1.15
    ax.text(lx+1.0,yl,"dashed = 0.30 / 0.40 tier cuts",fontsize=F(2.6),color=MUTE,va="center")

def _trait_rows(p2f):
    """按 (panel, trait) 汇总六模型的折级 mean r，只留有全部六模型且折数>=30 的配对。"""
    import collections
    cell=collections.defaultdict(lambda: collections.defaultdict(list))
    for r in p2f:
        if r["model"] not in ORDER: continue
        v=r.get("r","")
        if v in ("","NA"): continue
        try: v=float(v)
        except ValueError: continue
        if np.isfinite(v): cell[(r["panel"],r["trait_token"])][r["model"]].append(v)
    out=[]
    for k,d in cell.items():
        if len(d)!=6: continue
        n=sum(len(v) for v in d.values())
        if n<30: continue
        per={m:float(np.mean(v)) for m,v in d.items()}
        out.append((float(np.mean([x for v in d.values() for x in v])), n, k[0], k[1], per))
    out.sort(reverse=True)
    return out

_PANEL_SHORT={"GABI_35K":"GABI35K","T3_WDP":"WDP","GABI_TROST_135K":"TROST",
              "GABI_90K":"GABI90K","T3_NSGCwheat9K_winter_fac":"NSGC",
              "T3_TCAP90K_SpringAM_panel":"SpringAM","T3_TCAP90K_HWWAMP":"HWWAMP",
              "MERGED_WDP_plus_HWWAMP":"WDP+HW"}
# 键必须与 trait_token 逐字符一致（注意 "content -  %" 有两个空格、
# "reflectance ratio" 有后缀）；对不上会静默落到 fallback 并被截断。
_TRAIT_SHORT={"PH":"PH","HD":"HD",
              "Grain protein content -  %":"Protein",
              "Heading time - day":"Heading time",
              "Grain hardness - skcs index":"Grain hardness",
              "Anthesis time - Julian date (JD)":"Anthesis",
              "Canopy Height - UAS - m":"Canopy height",
              # 这两条曾落到 fallback 的 16 字符截断上，右对齐后首字母被画到画布外
              # （"Canopy Reflectan"/"anopy NIR"）。改成短名，宽度都短于能放下的
              # "Grain hardness · WDP"。
              "Canopy Reflectance - NIR - UAS - reflectance ratio":"NIR",
              "Canopy Reflectance - Red Edge - UAS - reflectance ratio":"Red edge",
              "Forage ash content - %":"Forage ash",
              "Forage NDF content - %":"Forage NDF",
              # 前 10 新进入的 2 行：GABI35K 的 SDS 为原始性状缩写（沉降值，mL），保留源码；
              # 茎秆实心度全名过长，用短名并免去 fallback 的截断告警。
              "SDS":"SDS",
              "Stem solidness - 5 Stem Adjusted 5-25 Solidness Rating":"Solidness"}
def _short(s, table):
    if s in table: return table[s]
    print("WARN unmapped label:", repr(s))   # 静默截断过一次，别再犯
    return s.split(" - ")[0][:16]

# 正负 r 用与全图一致的双向色阶：暖 = 不如随机，冷 = 高
CMAP_TRAIT=LinearSegmentedColormap.from_list("trait",["#c8873f","#f6f1ea","#1b3f66"])

def panel_e(ax,p2f):
    # 2026-12-18: 只展示 mean r 最高的 10 对（628 对里排名前 10；底 4 对为低 h2 小样本的负尾噪声，
    # 正文/图注不再引用该负尾；全 628 对的范围与低值来源写进图注 (d) 以保持透明）。
    head(ax,2,111,"d","Mean $r$ for the ten highest-ranked trait\u2013panel pairs")
    rows=_trait_rows(p2f)
    sel=rows[:10]
    x0,xlab,cw,rh=29.0,27.5,6.6,3.7
    ytop=101.0
    MCOL=("#1b3f66","#5b87ab","#c8873f","#d9c6a4","#9dc0b2","#5a6672")  # 与 b/g 一致的族色
    abbr=("RR","RK","RF","LGB","MLP","DN")
    # 列头
    for j,a in enumerate(abbr):
        ax.text(x0+j*cw+cw/2,ytop+rh/2+1.75,a,fontsize=F(2.5),color=INK,ha="center",va="center",
                fontweight="bold")
    ax.plot([xlab,x0+6*cw],[ytop+rh/2+0.35,ytop+rh/2+0.35],color=INK,lw=0.5,solid_capstyle="butt")
    # 全部为正（0.718-0.849）：改用与 (b) 同族的单色 Blues，范围 0.70-0.86；
    # 若沿用原双向着色（-0.40..0.85），十行会全部落在深蓝端，格间差异看不出来。
    norm=plt.Normalize(0.70,0.86)
    y=ytop
    for i,(mean_r,n,panel,trait,per) in enumerate(sel):
        lab="%s \u00b7 %s"%(_short(trait,_TRAIT_SHORT),_short(panel,_PANEL_SHORT))
        ax.text(xlab,y,lab,fontsize=F(2.5),color=INK,ha="right",va="center")
        best=max(ORDER,key=lambda m:per[m])
        for j,m in enumerate(ORDER):
            fc=CMAP_HEAT(norm(per[m]))
            ax.add_patch(Rectangle((x0+j*cw,y-rh/2+0.25),cw-0.35,rh-0.5,
                facecolor=fc,edgecolor="white",lw=0.4,zorder=1))
            # 深底写白字，浅底写黑字——否则深蓝格上的数值等于看不见
            lum=0.299*fc[0]+0.587*fc[1]+0.114*fc[2]
            ax.text(x0+j*cw+(cw-0.35)/2,y,"%.3f"%per[m],fontsize=F(2.4),
                    color="white" if lum<0.55 else INK,ha="center",va="center",zorder=4,
                    fontweight="bold" if m==best else "normal")
            if m==best:
                ax.add_patch(Rectangle((x0+j*cw,y-rh/2+0.25),cw-0.35,rh-0.5,
                    facecolor="none",edgecolor="#d64545",lw=1.4,zorder=3))
        y-=rh
    # 色标按十行首末行的实际中心算
    _ctop=ytop+rh/2
    _cbot=ytop-9*rh-rh/2
    _cax=FIG.add_axes([70.5/W,_cbot/H,2.4/W,(_ctop-_cbot)/H])
    _cb=FIG.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=CMAP_HEAT),cax=_cax,orientation="vertical")
    _cb.set_ticks([0.70,0.75,0.80,0.85])
    _cb.ax.tick_params(labelsize=F(2.4),length=0.8,pad=0.8,width=0.3)
    _cb.outline.set_linewidth(0.3)
    # 原来这里有两行小字（"numbers = mean r; boxed = best of six" 与合格对数）。
    # 两句话都已完整写进图注的 (d) 段，画在图上属于重复占版面，删掉。

def panel_f(ax,cov):
    head(ax,2,54,"f","Accuracy loss versus coverage, scattered and windowed")
    MSHORT={"rrblup":"RR","rkhs":"RK","rf":"RF","lightgbm":"LGB","menet":"MLP","dnngp":"DN"}

    def _med(kind,fill,c,m=None):
        # a blank delta means the scenario was not measured (e.g. kernel ridge on unfilled
        # missing values); skip it rather than letting float("") abort the figure
        v=[float(r["delta"]) for r in cov if r["kind"]==kind and r.get("fill")==fill
           and str(r.get("delta","")).strip() not in ("", "nan")
           and abs(float(r["cov"])-c)<1e-6 and (m is None or r["model"]==m)]
        return float(np.median(v)) if v else None

    # ---------- 左：随机缺失，按模型 ----------
    al=sub([14/W,13/H,34/W,34/H])
    levels=[1.0,0.95,0.90,0.85,0.80]
    for m in ORDER:
        # 只取 fill=zero。mode 与 zero 每档差 <=0.004，两条线会重合，交给图注交代。
        y=[_med("random","zero",c,m) for c in levels]
        al.plot(levels,y,marker="o",ms=2.3,lw=0.9,color=COLOR[m],label=MSHORT[m])
    al.axvline(0.90,color=WARN,lw=0.6,ls=(0,(2,1.4))); al.axhline(0,color=MUTE,lw=0.4)
    al.set_xlim(1.01,0.79); al.set_ylim(-0.0785,0.0060)
    al.set_xticks(levels); al.set_xticklabels(["1",".95",".90",".85",".80"],fontsize=F(2.7))
    al.set_yticks([0,-0.02,-0.04,-0.06])
    al.set_yticklabels(["0","\u22120.02","\u22120.04","\u22120.06"],fontsize=F(2.7))
    al.set_xlabel("marker coverage",fontsize=F(2.9),labelpad=1)
    al.set_ylabel("$\\Delta r$ (median)",fontsize=F(2.9),labelpad=1)
    al.grid(color=RULE,lw=0.35)
    # 右上角会压住 RF / LightGBM 靠零的曲线；左下在 0.85 之前一直是空的
    al.legend(loc="lower left",fontsize=F(2.1),frameon=True,ncol=3,
              facecolor="white",edgecolor="none",framealpha=1,
              handlelength=1.1,columnspacing=0.6,labelspacing=0.22,
              borderpad=0.08,handletextpad=0.3)
    frame(al)
    ax.text(10,48.4,"scattered masking",fontsize=F(3.4),color=INK,
            fontweight="bold",va="bottom")

    # ---------- 右：0.90 处 random vs block，同一量纲（哑铃图） ----------
    # 原先画的是 block ÷ random 比值，但"比值"这个量读者要额外转一道；
    # 换成哑铃图后 x 轴就是 Δr，与左格同单位，圆到方块的距离即多付的代价，
    # 而且 DNNGP 的方块落在圆的左侧（整块反而更好）会自己跳出来。
    ar=sub([55/W,13/H,24/W,34/H])
    rows=[]
    for m in ORDER:
        r0=_med("random","zero",0.90,m); b0=_med("block","zero",0.90,m)
        if r0 is not None and b0 is not None:
            rows.append((m,r0,b0))
    rows.sort(key=lambda z: z[1])           # 与左格末端的高低顺序一致
    for i,(m,r0,b0) in enumerate(rows):
        yv=i                              # 与左格同一上下顺序：损失最大的在最下面
        ar.plot([r0,b0],[yv,yv],color=COLOR[m],lw=1.6,solid_capstyle="round",zorder=3)
        ar.plot([r0],[yv],marker="o",ms=3.2,color=COLOR[m],zorder=4)
        ar.plot([b0],[yv],marker="s",ms=3.2,mfc="white",mec=COLOR[m],mew=0.95,zorder=5)
    ar.axvline(0,color=MUTE,lw=0.45)
    ar.set_xlim(0.0008,-0.0345)             # 0 在左、越往右损失越大
    ar.set_yticks(list(range(len(rows))))
    ar.set_yticklabels([MSHORT[m] for m,_,_ in rows],fontsize=F(2.4))
    ar.set_xticks([0,-0.01,-0.02,-0.03])
    ar.set_xticklabels(["0","\u22120.01","\u22120.02","\u22120.03"],fontsize=F(2.3))
    ar.tick_params(axis="both",length=1.2,pad=0.8)
    ar.set_xlabel("$\\Delta r$ at 90% coverage",fontsize=F(2.7),labelpad=1)
    ar.grid(axis="x",color=RULE,lw=0.35)
    frame(ar)
    ar.spines["left"].set_visible(False)
    ar.tick_params(axis="y",length=0)
    # 图例用图形而不是 "solid = random, open = block" 这句话：
    # 圆／方本身已经承载语义，读者不必再把词翻成符号。
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", ms=3.2, mfc=MUTE, mec=MUTE),
          Line2D([], [], marker="s", ls="", ms=3.2, mfc="white", mec=MUTE, mew=0.95)]
    ar.legend(hs, ["scattered", "one window"], loc="upper right", fontsize=F(2.6),
              frameon=False, handlelength=0.9, handletextpad=0.35,
              borderpad=0.10, borderaxespad=0.18, labelspacing=0.28)

METS=[("r","high","$r$"),("nrmse","low","NRMSE"),("top10_overlap","high","OV10"),("top10_sel_eff","high","SEL10")]

def _agreement(p2f):
    agg={}
    for r in p2f:
        m=r["model"]
        if m not in ORDER: continue
        k=(r["panel"],r["trait_token"],r["fold_scheme"])
        e=agg.setdefault(k,{}).setdefault(m,{})
        for c,_,_ in METS:
            v=r.get(c,"")
            if v in ("","NA"): continue
            try: e.setdefault(c,[]).append(float(v))
            except ValueError: pass
    cells=[k for k,d in agg.items() if len(d)==6 and all(all(d[m].get(c) for c,_,_ in METS) for m in ORDER)]
    win={}
    for c,dirn,_ in METS:
        sgn=-1 if dirn=="low" else 1
        win[c]={k:max(ORDER,key=lambda m:sgn*round(float(np.mean(agg[k][m][c])),12)) for k in cells}
    n=len(cells); names=[c for c,_,_ in METS]
    M=np.array([[sum(1 for k in cells if win[a][k]==win[b][k])/float(n) for b in names] for a in names])
    return M,n

def panel_g(ax,p2f):
    head(ax,84,54,"g","Winner agreement across metrics")
    M,_=_agreement(p2f)
    x0,y0,cw,ch=94.0,15.0,7.5,6.5
    for i in range(4):
        for j in range(4):
            v=M[i,j]
            if i==j:
                ax.add_patch(Rectangle((x0+j*cw,y0+(3-i)*ch),cw,ch,facecolor="#eef2f6",edgecolor="white",lw=0.5,zorder=1))
            else:
                ax.add_patch(Rectangle((x0+j*cw,y0+(3-i)*ch),cw,ch,facecolor=WARN,
                                       alpha=(1.0-v)*0.62,edgecolor="white",lw=0.5,zorder=1))
            ax.text(x0+j*cw+cw/2,y0+(3-i)*ch+ch/2,"%d"%(round(100*v)),fontsize=F(2.6),
                    color=INK,ha="center",va="center",zorder=3)
    ax.add_patch(Rectangle((x0,y0),4*cw,4*ch,facecolor="none",edgecolor=EDGE,lw=0.5,zorder=4))
    for i,(_,_,lab) in enumerate(METS):
        ax.text(x0-1.6,y0+(3-i)*ch+ch/2,lab,fontsize=F(2.7),color=INK,ha="right",va="center")
        ax.text(x0+i*cw+cw*0.75,y0+4*ch+0.4,lab,fontsize=F(2.7),color=INK,ha="right",va="bottom",rotation=45)
    # 原先这里有一行「$r$ vs overlap: same winner in 29%」——矩阵里就写着 29，属于替读者复述一格，删。

def panel_h(ax,p2f):
    head(ax,136,54,"h","Top-10 efficiency versus $r$")
    a=sub([136/W,13/H,38/W,34/H])
    # 两套数据：shows = 落在显示范围内的点；allv = 全部点。
    # rho 必须用 allv 算 —— 裁剪只影响能画出来的散点，不该改变统计量。
    allv=[]; shows=[]
    for r in p2f:
        try: x=float(r["r"]); y=float(r["top10_sel_eff"])
        except (ValueError,KeyError): continue
        if not (np.isfinite(x) and np.isfinite(y)): continue
        allv.append((x,y))
        if -0.2<=y<=1: shows.append((x,y))
    allv=np.array(allv); v=np.array(shows)
    a.scatter(v[:,0],v[:,1],s=1.0,color=ACC,alpha=0.18,linewidths=0)
    rho=np.corrcoef(allv[:,0],allv[:,1])[0,1]
    # 三位小数：(c) 是 0.680、(h) 是 0.676，两位会都显示 0.68，同图上看着像复制错了
    a.text(0.05,0.95,"Pearson $r$ = %.3f"%rho,transform=a.transAxes,fontsize=F(2.7),color=INK,va="top")
    a.set_xlim(-0.2,1); a.set_ylim(-0.2,1); a.set_xticks([0,0.5,1]); a.set_yticks([0,0.5,1])
    a.tick_params(labelsize=F(2.7),length=1.2,pad=1)
    a.set_xlabel("$r$ (fold level)",fontsize=F(2.9),labelpad=1)
    a.set_ylabel("top-10 selection efficiency",fontsize=F(2.9),labelpad=1)
    a.grid(color=RULE,lw=0.3); frame(a)

def save_cropped(fig, outdir, stem, png_dpi=400, y0_mm=13.0):
    """Write pdf/png cropped to [y0_mm, H] so the empty band under the bottom row is removed."""
    from matplotlib.transforms import Bbox
    os.makedirs(outdir, exist_ok=True)
    S.dump_titles(outdir, stem)
    bb = Bbox([(0.0, y0_mm / 25.4), (W / 25.4, H / 25.4)])
    pdf = os.path.join(outdir, stem + ".pdf")
    # metadata 必须传：否则 matplotlib 会写入 CreationDate，矢量件每次哈希都变。
    # 这一行曾在本地副本与服务器版本分叉时被覆盖掉，导致 PDF 又变回不可复现。
    assert getattr(S, "PDF_META", None), "figstyle.PDF_META missing - PDF will not be reproducible"
    from publication_typography import enlarge_labels

    enlarge_labels(fig, "Fig3_model_library", os.path.dirname(pdf))
    fig.savefig(pdf, format="pdf", facecolor="white", bbox_inches=bb, pad_inches=0,
                metadata=S.PDF_META)
    png = os.path.join(outdir, stem + ".png")
    fig.savefig(png, format="png", dpi=png_dpi, facecolor="white", bbox_inches=bb, pad_inches=0)
    return pdf, png

def main():
    global FIG
    ap=argparse.ArgumentParser(); ap.add_argument("--root",required=True); ap.add_argument("--out",default=None); ap.add_argument("--png-dpi",type=int,default=400)
    a=ap.parse_args(); root=a.root; out=a.out or os.path.join(a.root,"work/_figbuild/out")
    os.makedirs(out,exist_ok=True); S.apply_style()
    p2f=rd(os.path.join(root,"results/m2/m2_accuracy_analysis_%s.tsv"
                        % os.environ.get("WHEATGS_ACC_TAG","p2j")))
    # 2026-11-25: 论文描述的是候选库（240 件 DNNGP 用作者算法重训）。
    # 用环境变量指过去，缺省仍是线上库，两版都能重出。
    idx=rd(os.environ.get("WHEATGS_INDEX", os.path.join(root,"models/index.tsv")))
    heat=rd(os.path.join(root,"work/_figbuild/data/fig_data_4a.tsv"))
    cov=rd(os.environ.get("WHEATGS_COV",
             os.path.join(root,"results/m2/m2_coverage_sensitivity_release.tsv")))
    summ=json.load(open(os.environ.get(
        "WHEATGS_INDEX_SUMMARY",
        os.path.join(root,"models/index_summary.json"))))
    med={m:float(np.median([float(r["r_value"]) for r in idx if r["model"]==m and r["r_value"]])) for m in ORDER}
    sch={}
    for m in ORDER:
        for sc in ("fold_random","fold_grouped","fold_env"):
            v=[float(r["r"]) for r in p2f if r["model"]==m and r["fold_scheme"]==sc and r["r"]]
            sch[(m,sc)]=float(np.median(v))
    # (d) 全列用中位数：r2 的折级均值是 -3.1e21、nrmse 是 7.2e12，
    # 极少数测试方差近 0 的折会主导均值，任何"加一列均值"的写法都会输出垃圾。
    # SEL10 曾试作第八列，已撤下：它的方案间差异（0.080-0.131）与 r 相当，
    # 合并成一个中位数会掩盖 (d) 自己强调的"三方案不可平均"，且三方案单元集为 40/37/34 面板。

    # Intermediate per-panel values are written to disk so that they can be
    # checked directly against the plotted data.
    _dd=os.path.join(root,"work/_figbuild/data")
    os.makedirs(_dd,exist_ok=True)
    with open(os.path.join(_dd,"fig3e_panel.tsv"),"w",encoding="utf-8") as _fh:
        _fh.write("model\tn\tr_pub\tr_random\tr_grouped\tr_env\n")
        for _m in ORDER:
            _fh.write("%s\t%d\t%.6f\t%.6f\t%.6f\t%.6f\n"
                      %(_m,summ["by_model"][_m],med[_m],sch[(_m,"fold_random")],
                        sch[(_m,"fold_grouped")],sch[(_m,"fold_env")]))
    FIG=plt.figure(figsize=(W/25.4,H/25.4),facecolor="white")
    ax=FIG.add_axes([0,0,1,1],frameon=False); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis("off")
    panel_a(ax,p2f); panel_b(ax,heat); panel_c(ax,idx,rd(os.path.join(root,"results/m2/prebuilt_library_registry.tsv"))); panel_d(ax,summ,med,sch); panel_e(ax,p2f); panel_f(ax,cov); panel_g(ax,p2f); panel_h(ax,p2f)
    pdf,png=save_cropped(FIG,out,"Fig3_model_library",png_dpi=a.png_dpi,y0_mm=CROP_Y0)
    print("saved",png,"height_mm=%.1f"%(H-CROP_Y0))
if __name__=="__main__": main()
