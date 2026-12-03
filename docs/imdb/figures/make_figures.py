"""
================================================================================
make_figures.py - 6장의 그림을 만든다
================================================================================

만드는 그림:
    rung23_curves.svg   2걸음과 3걸음을 30 에포크까지 늘려 나란히 그린다.
                        이 장의 규약인 5 에포크가 어디쯤인지 세로선으로 둔다
    lstm_curves.svg     4걸음 LSTM을 30 에포크까지 늘려 씨 다섯 벌의 곡선을
                        따로 그린다. 3걸음과 5걸음의 값을 가로선으로 둔다

왜 띠가 아니라 낱낱의 곡선인가:
    [4.2절](../../ch04/02_depth.md)의 깊이 곡선은 씨 다섯의 최소~최대를 띠로
    둘렀다. 여기서는 그렇게 하면 안 된다. 이 그림의 핵심이 **한 씨가 갑자기
    무너지는 사건**인데, 띠로 그리면 그것이 그저 넓은 띠로 뭉개져 보이고
    무너짐과 "씨마다 높이가 다름"을 구별할 수 없다.

그림 규칙(CLAUDE.md):
    - SVG로 저장하고 svg.fonttype='path'로 글자를 외곽선으로 만든다
    - transparent=True
    - 그림 안의 글자는 모두 ASCII (기본 글꼴에 한글이 없다)

실행:
    python make_figures.py
    LOG=/path/to/imdb_step4_e30.log python make_figures.py
================================================================================
"""

import os
import re

# 곡선 원자료(.npy)가 있는 곳. 실험 스크립트가 남긴 자리를 가리킨다.
NPY_DIR = os.environ.get("NPY_DIR", ".")
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

matplotlib.rcParams["svg.fonttype"] = "path"

LOG = os.environ.get("LOG", "imdb_step4_e30.log")
LOG_R2 = os.environ.get("LOG_R2", "ch6_rung2_e30.log")
LOG_R3 = os.environ.get("LOG_R3", "ch6_rung3_e30.log")

# 같은 규약으로 잰 다른 걸음들 (본문 표와 같은 값)
RUNG3 = 87.03          # 임베딩 + 평균
RUNG5 = 86.11          # 셀프 어텐션
RUNG2 = 78.80          # 선형 학습
PROTOCOL_EPOCHS = 5    # 이 장이 표준으로 삼은 예산


def load_curves(path):
    """로그에서 씨앗별 {에포크: 정확도}를 읽는다."""
    curves = defaultdict(dict)
    pat = re.compile(r"씨앗 (\d+)\s+에포크\s+(\d+)/\d+\s+([\d.]+)%")
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = pat.search(line)
            if m:
                curves[int(m.group(1))][int(m.group(2))] = float(m.group(3))
    return curves


# === 그림: 씨 다섯 벌의 학습 곡선 ===========================================
def fig_lstm_curves():
    curves = load_curves(LOG)
    if not curves:
        raise SystemExit(f"no curve data in {LOG}")

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]

    fig, ax = plt.subplots(figsize=(9, 4.4))

    # 견줄 값을 먼저 깔아 둔다
    ax.axhline(RUNG3, color="#000000", lw=1.2, ls="-", zorder=1)
    ax.axhline(RUNG5, color="#666666", lw=1.0, ls="--", zorder=1)
    ax.axhline(RUNG2, color="#999999", lw=0.9, ls=":", zorder=1)
    ax.axvline(PROTOCOL_EPOCHS, color="#bbbbbb", lw=0.9, ls="-", zorder=1)

    for i, seed in enumerate(sorted(curves)):
        eps = sorted(curves[seed])
        ax.plot(eps, [curves[seed][e] for e in eps],
                color=colors[i % len(colors)], lw=1.4, marker="o", ms=2.5,
                label=f"seed {seed}", zorder=3)

    xmax = max(e for s in curves.values() for e in s)
    ax.set_xlim(0.5, xmax + 0.5)
    ax.set_ylim(60, 89)
    ax.set_xticks(range(5, xmax + 1, 5))          # 정수 에포크만
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy (%)")

    # 가로선 이름표. 3걸음과 5걸음은 0.9밖에 안 떨어져 있어 서로 겹치므로,
    # 하나는 선 위, 하나는 선 아래에 두고 좌우로도 갈라 놓는다
    ax.text(0.8, RUNG3 + 0.3, "rung 3: embedding + mean  87.03",
            ha="left", va="bottom", fontsize=8, color="#000000")
    ax.text(xmax + 0.3, RUNG5 - 0.3, "rung 5: self-attention  86.11",
            ha="right", va="top", fontsize=8, color="#666666")
    # 이 선 언저리는 곡선이 무너지며 오르내리는 자리다. 뒤쪽 아래가 비어 있다
    ax.text(xmax * 0.78, RUNG2 - 0.5, "rung 2: linear  78.80",
            ha="center", va="top", fontsize=8, color="#999999")
    ax.text(PROTOCOL_EPOCHS + 0.3, 61.0, "chapter budget: 5 epochs",
            ha="left", va="bottom", fontsize=8, color="#888888")

    ax.legend(loc="lower right", fontsize=8, framealpha=0.0, ncol=5,
              bbox_to_anchor=(1.0, -0.02))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", lw=0.4, color="#dddddd", zorder=0)

    fig.tight_layout()
    fig.savefig("lstm_curves.svg", transparent=True)
    plt.close(fig)
    print("  lstm_curves.svg")

    # 그림과 본문의 수가 어긋나지 않도록, 그림을 만든 값을 함께 찍는다
    print("\n  seed   peak (epoch)   last (epoch)   worst-after-peak")
    for seed in sorted(curves):
        eps = sorted(curves[seed])
        vals = [curves[seed][e] for e in eps]
        pk = max(vals); pe = eps[vals.index(pk)]
        after = vals[vals.index(pk):]
        print(f"   {seed}     {pk:6.2f} ({pe:2d})   {vals[-1]:6.2f} ({eps[-1]:2d})   {min(after):6.2f}")


# === 그림: 2걸음과 3걸음을 같은 예산에서 ====================================
def fig_rung23_curves():
    """규약이 걸음들 사이에서 중립인가를 보이는 그림.

    5 에포크는 3걸음의 꼭대기 언저리이고 2걸음은 아직 오르는 중이다.
    그래서 그 자리에서 잰 차이가 가장 크게 나온다.
    """
    r2, r3 = load_curves(LOG_R2), load_curves(LOG_R3)
    if not r2 or not r3:
        raise SystemExit("need both rung2 and rung3 logs")

    def band(c):
        eps = sorted(set.intersection(*[set(v) for v in c.values()]))
        lo = [min(c[s][e] for s in c) for e in eps]
        hi = [max(c[s][e] for s in c) for e in eps]
        mid = [sum(c[s][e] for s in c) / len(c) for e in eps]
        return eps, lo, mid, hi

    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.axvline(PROTOCOL_EPOCHS, color="#bbbbbb", lw=1.0, zorder=1)
    for c, col, lab in ((r2, "#1f77b4", "rung 2: linear"),
                        (r3, "#d62728", "rung 3: embedding + mean")):
        eps, lo, mid, hi = band(c)
        ax.fill_between(eps, lo, hi, color=col, alpha=0.18, lw=0, zorder=2)
        ax.plot(eps, mid, color=col, lw=1.8, marker="o", ms=2.5, label=lab, zorder=3)

    xmax = max(max(v) for v in r2.values())
    ax.set_xlim(0.5, xmax + 0.5)
    ax.set_ylim(72, 90)
    ax.set_xticks(range(5, xmax + 1, 5))
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy (%)")
    ax.text(PROTOCOL_EPOCHS + 0.4, 72.6, "chapter budget: 5 epochs",
            ha="left", va="bottom", fontsize=8, color="#888888")
    ax.annotate("rung 3 peaks here (~ep 9)", xy=(9, 88.0), xytext=(13.5, 89.0),
                fontsize=8, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8))
    ax.annotate("rung 2 still rising at 30", xy=(30, 83.5), xytext=(20.5, 78.5),
                fontsize=8, color="#1f77b4",
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8))
    ax.legend(loc="lower right", fontsize=8, framealpha=0.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", lw=0.4, color="#dddddd", zorder=0)
    fig.tight_layout()
    fig.savefig("rung23_curves.svg", transparent=True)
    plt.close(fig)
    print("  rung23_curves.svg")
    print("\n  epoch   rung2    rung3     gap")
    for e in (5, 10, 20, 30):
        a = [r2[s][e] for s in r2]; b = [r3[s][e] for s in r3]
        ma, mb = sum(a)/len(a), sum(b)/len(b)
        print(f"   {e:2d}    {ma:6.2f}   {mb:6.2f}   {mb-ma:+5.2f}")


def fig_stars_crossover():
    """여덟 갈래 별점에서 3걸음과 5걸음의 30에포크 곡선.

    이 장에서 가장 또렷한 예산 이야기다. 두 곡선이 **6에포크에서 교차**하고,
    이 장의 규약인 5에포크는 그 바로 한 에포크 앞이다. 어디서 멈추느냐에 따라
    같은 두 모델의 차이가 +7.75에서 -9.09까지 움직인다.
    """
    import numpy as np
    A = np.load(os.path.join(NPY_DIR, "curve_mean.npy"))   # (씨앗, 에포크)
    B = np.load(os.path.join(NPY_DIR, "curve_attn.npy"))
    ep = np.arange(1, A.shape[1] + 1)
    a, b = A.mean(0), B.mean(0)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.fill_between(ep, A.min(0), A.max(0), color="#1f77b4", alpha=0.15, lw=0)
    ax.fill_between(ep, B.min(0), B.max(0), color="#d62728", alpha=0.15, lw=0)
    ax.plot(ep, a, color="#1f77b4", lw=1.8, label="rung 3  average")
    ax.plot(ep, b, color="#d62728", lw=1.8, label="rung 5  attention")

    ax.axvline(5, color="#888888", lw=0.9, ls="--")
    ax.text(5.3, 25.4, "chapter budget: 5 epochs", fontsize=8, color="#888888")
    ax.axvline(6, color="#444444", lw=0.9, ls=":")
    ax.text(6.3, 44.2, "curves cross: ep 6", fontsize=8, color="#444444")

    ia, ib = int(a.argmax()), int(b.argmax())
    ax.plot([ep[ia]], [a[ia]], "o", color="#1f77b4", ms=5)
    ax.plot([ep[ib]], [b[ib]], "o", color="#d62728", ms=5)
    ax.annotate(f"peak {a[ia]:.2f} (ep {ep[ia]})", xy=(ep[ia], a[ia]),
                xytext=(ep[ia] + 2.5, a[ia] + 1.6), fontsize=8, color="#1f77b4",
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8))
    ax.annotate(f"peak {b[ib]:.2f} (ep {ep[ib]})", xy=(ep[ib], b[ib]),
                xytext=(ep[ib] + 3.0, b[ib] + 3.2), fontsize=8, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8))

    ax.axhline(20.09, color="#aaaaaa", lw=0.8, ls="-.")
    ax.text(21.0, 20.6, "majority class 20.09", fontsize=8, color="#888888")

    ax.set_xlabel("epoch"); ax.set_ylabel("test accuracy (%)")
    ax.set_title("IMDB, 8 star classes: attention is earlier, not better", fontsize=10)
    ax.set_xlim(1, 30); ax.set_ylim(19, 46)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="y", lw=0.4, color="#dddddd", zorder=0)
    fig.tight_layout()
    fig.savefig("stars_crossover.svg", transparent=True)
    plt.close(fig)
    print("  stars_crossover.svg")
    print("\n  epoch   rung3   rung5     gap")
    for e in (1, 3, 5, 6, 13, 20, 30):
        print(f"   {e:2d}    {a[e-1]:6.2f}  {b[e-1]:6.2f}   {b[e-1]-a[e-1]:+5.2f}")


# =========================================================================
#  들머리 그림 — 쪽의 물음을 세우는 자리. 그 쪽 수만 쓰고 다시 재지 않는다.
#  그림 안에는 설명 문장을 적지 않는다. 축 이름과 수까지다.
# =========================================================================

def fig_frozen_ladder():
    """7.3 5~6절 - 사다리가 어디서 뒤집히는지.

    표 둘을 선 셋으로 겹쳐 둔다. 수는 그 쪽의 6절 표 그대로다.
    임베딩을 배우면 스텝3 이 꼭대기이고 뒤가 모두 그 아래인데,
    얼리면 올라간다. 가르는 것이 벡터의 좋고 나쁨이 아니라
    「얼렸는가」라는 것이 가운데 회색 선으로 드러난다.
    """
    import matplotlib.pyplot as plt
    steps = ["3\naverage", "4\nLSTM", "5\nattention", "6\ntransformer"]
    series = [("learned, not frozen", [86.83, 81.58, 86.00, 85.95],
               "#b91c1c", "o-"),
              ("learned, then frozen", [86.91, 80.99, 87.54, 87.40],
               "#6b7280", "s--"),
              ("borrowed GloVe, frozen", [70.72, 68.26, 82.94, 83.86],
               "#15803d", "^-")]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    x = range(4)
    for name, v, c, mk in series:
        ax.plot(x, v, mk, color=c, lw=2.3, ms=9, label=name)
        for i, y in enumerate(v):
            dy = 11 if name.startswith("learned, then") else -17
            ax.annotate(f"{y:.2f}", (i, y), (0, dy),
                        textcoords="offset points", ha="center",
                        fontsize=9.5, color=c)
    ax.set_xticks(list(x)); ax.set_xticklabels(steps, fontsize=11)
    ax.set_xlim(-0.4, 3.6); ax.set_ylim(64, 92)
    ax.set_ylabel("accuracy (%), mean of five seeds", fontsize=11)
    ax.set_title("the ladder points down when the embedding learns, "
                 "up when it is frozen", fontsize=11.5)
    ax.legend(fontsize=10.5, frameon=False, loc="lower right")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("frozen_ladder.svg", transparent=True)
    plt.close(fig); print("wrote frozen_ladder.svg")


def fig_lstm_unstable():
    """7.3 8절 - LSTM 은 평균이 낮은 것이 아니라 값이 잡히지 않는다.

    네 설정의 시드 다섯 범위를 그린다. 수는 그 쪽 8절 표 그대로다.
    빌려 온 줄의 아래끝 51.93 은 두 클래스가 반반인 자료에서
    동전 던지기와 같다 - 그래서 50% 선을 함께 긋는다.
    """
    import matplotlib.pyplot as plt
    rows = [("learned, 64 dim", 78.76, 83.51, 81.51, 4.74, "#6b7280"),
            ("learned, 50 dim", 77.56, 84.72, 81.58, 7.16, "#6b7280"),
            ("learned 50, frozen", 69.48, 85.18, 80.99, 15.70, "#1d4ed8"),
            ("borrowed GloVe, frozen", 51.93, 80.13, 68.26, 28.20, "#b91c1c")]
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    for i, (name, lo, hi, mean, sp, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, hi - lo, 0.46, left=lo, color=c, alpha=0.38)
        ax.plot(mean, y, "o", ms=10, color=c, zorder=3)
        ax.text(hi + 0.9, y, f"spread {sp:.2f}", va="center", fontsize=10.5,
                color=c)
        ax.text(lo - 0.9, y, f"{lo:.2f}", va="center", ha="right",
                fontsize=10, color=c)
    ax.axvline(50, color="#b91c1c", ls=":", lw=1.6)
    ax.text(50.6, -0.62, "50% = coin flip", fontsize=10.5, color="#b91c1c")
    ax.set_ylim(-0.95, len(rows) - 0.35)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=11)
    ax.set_xlim(44, 100)
    ax.set_xlabel("accuracy (%) - bar is the range over five seeds, "
                  "dot is the mean", fontsize=10.5)
    ax.set_title("the LSTM row is not low, it is unrepeatable",
                 fontsize=11.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig("lstm_unstable.svg", transparent=True)
    plt.close(fig); print("wrote lstm_unstable.svg")


def fig_path_length():
    """7.5 5절 - 세 스텝을 가르는 것은 단어에서 출력까지의 거리다.

    표로는 「1 / 400 / 1」이라는 수일 뿐이다. 그려 두면 왜 스텝4 만
    흔들리는지가 보인다 - 첫 단어가 출력에 닿으려면 상태를 400번
    거쳐야 하고, 그래디언트는 그 길을 거꾸로 흐른다.

    400 과 스프레드 수는 이 쪽의 표 그대로다.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, FancyArrowPatch

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0))
    panels = [
        ("step 3  average", "distance 1", "spread 0.34", "#15803d", "direct"),
        ("step 4  LSTM", "distance up to 400", "spread 4.74", "#b91c1c",
         "chain"),
        ("step 5  attention", "distance 1", "spread 0.33", "#15803d",
         "weighted"),
    ]
    NW = 5
    for ax, (title, dist, spread, c, kind) in zip(axes, panels):
        ax.set_xlim(0, 10); ax.set_ylim(-0.6, 10); ax.axis("off")
        ax.set_title(title, fontsize=12)
        xs = [1.0 + i * 1.8 for i in range(NW)]
        for i, x in enumerate(xs):                       # 단어 상자
            ax.add_patch(Rectangle((x - 0.62, 1.2), 1.24, 1.0,
                                   facecolor="#e5e7eb", edgecolor="0.5",
                                   lw=0.9))
            ax.text(x, 1.7, f"w{i + 1}", ha="center", va="center",
                    fontsize=9.5)
        ox = sum(xs) / NW
        ax.add_patch(Rectangle((ox - 0.95, 7.6), 1.9, 1.1, facecolor=c,
                               alpha=0.2, edgecolor=c, lw=1.4))
        ax.text(ox, 8.15, "output", ha="center", va="center", fontsize=10.5,
                color=c)

        if kind in ("direct", "weighted"):
            for x in xs:
                ax.add_patch(FancyArrowPatch((x, 2.3), (ox, 7.5),
                             arrowstyle="-|>", color=c, lw=1.3, alpha=0.75,
                             mutation_scale=11,
                             connectionstyle="arc3,rad=0.05"))
            if kind == "weighted":
                # 글자는 화살표가 지나지 않는 자리에 둔다 - 웨이트는 단어 상자
                # 바로 아래, 설명은 출력 상자 위
                for x, w in zip(xs, [".05", ".41", ".09", ".38", ".07"]):
                    ax.text(x, 0.95, w, fontsize=9, color=c, ha="center",
                            va="center")
                ax.text(ox, 9.35, "a weighted average - still one hop",
                        ha="center", va="center", fontsize=10, color=c)
            else:
                for x in xs:
                    ax.text(x, 0.95, "1/5", fontsize=9, color=c, ha="center",
                            va="center")
                ax.text(ox, 9.35, "a plain average - one hop", ha="center",
                        va="center", fontsize=10, color=c)
        else:                                            # LSTM 사슬
            for i, x in enumerate(xs):
                ax.add_patch(Rectangle((x - 0.52, 4.0), 1.04, 0.9,
                                       facecolor=c, alpha=0.16,
                                       edgecolor=c, lw=1))
                ax.text(x, 4.45, f"s{i + 1}", ha="center", va="center",
                        fontsize=9, color=c)
                ax.annotate("", (x, 3.95), (x, 2.35),
                            arrowprops=dict(arrowstyle="-|>", color="0.6",
                                            lw=1))
                if i:
                    ax.annotate("", (x - 0.56, 4.45), (xs[i - 1] + 0.56, 4.45),
                                arrowprops=dict(arrowstyle="-|>", color=c,
                                                lw=1.5))
            ax.text(xs[-1] + 0.9, 4.45, "...", fontsize=14, color=c,
                    va="center")
            ax.add_patch(FancyArrowPatch((xs[-1] + 0.55, 4.9), (ox, 7.5),
                         arrowstyle="-|>", color=c, lw=1.6,
                         mutation_scale=12))
            ax.annotate("", (xs[0], 5.35), (xs[-2] + 0.9, 5.35),
                        arrowprops=dict(arrowstyle="<-", color=c, lw=1.2,
                                        ls=":"))
            ax.text(ox, 9.35, "w1 must pass through every state",
                    ha="center", va="center", fontsize=10, color=c)

        ax.text(ox, -0.1, f"{dist}        {spread}", ha="center",
                va="center", fontsize=11, color=c)
    fig.suptitle("what separates the three steps is how far a word is "
                 "from the output", fontsize=12.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.03,
                        wspace=0.06)
    fig.savefig("path_length.svg", transparent=True)
    plt.close(fig); print("wrote path_length.svg")


def fig_lead_two_ladders():
    """한 사다리는 끝까지 오르고, 한 사다리는 가운데서 꺾인다.

    MNIST 네 칸은 4.1절 표에서, IMDB 여섯 칸과 스프레드는 이 장 개요 표에서
    옮겼다. 여기서 다시 재지 않는다.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    mn = [82.03, 92.35, 97.90, 99.21]
    im = [65.16, 78.80, 87.03, 81.51, 86.11, 85.98]
    sp = [0.0, 0.23, 0.34, 4.74, 0.33, 0.17]      # 스텝1은 학습이 없어 스프레드가 없다

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    axL.plot(range(1, 5), mn, "o-", color="tab:green", lw=2.4, ms=9)
    for x, v, (dx, dy, ha) in zip(range(1, 5), mn,
                                  [(0, -21, "center"), (14, -16, "left"),
                                   (14, -16, "left"), (0, 14, "center")]):
        axL.annotate(f"{v:.2f}", xy=(x, v), xytext=(dx, dy),
                     textcoords="offset points", ha=ha, fontsize=10,
                     color="tab:green")
    axL.set_xticks(range(1, 5)); axL.set_xlim(0.5, 4.5)
    axL.set_ylim(78, 103)
    axL.set_title("MNIST", fontsize=13, color="0.25")

    axR.errorbar(range(1, 7), im, yerr=sp, fmt="o-", color="#c2410c", lw=2.4,
                 ms=9, capsize=5, ecolor="#c2410c", elinewidth=1.6)
    # 점마다 비어 있는 쪽으로 — 4걸음은 오차막대가 아래로 길어 오른쪽에 둔다
    off = [(0, -21, "center"), (13, -16, "left"), (0, 17, "center"),
           (15, 0, "left"), (0, -21, "center"), (0, -21, "center")]
    for x, v, (dx, dy, ha) in zip(range(1, 7), im, off):
        axR.annotate(f"{v:.2f}", xy=(x, v), xytext=(dx, dy),
                     textcoords="offset points", ha=ha, fontsize=10,
                     color="#c2410c")
    axR.plot([3], [im[2]], "o", ms=16, mfc="none", mec="#c2410c", mew=2.2)
    axR.set_xticks(range(1, 7)); axR.set_xlim(0.5, 6.8)
    axR.set_ylim(61, 93)
    axR.set_title("IMDB", fontsize=13, color="0.25")

    for ax in (axL, axR):
        ax.set_xlabel("step", fontsize=10.5)
        ax.spines[["top", "right"]].set_visible(False)
    axL.set_ylabel("accuracy  (%)", fontsize=10.5)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.89, bottom=0.14,
                        wspace=0.18)
    fig.savefig("lead_two_ladders.svg", transparent=True)
    plt.close(fig)
    print("wrote lead_two_ladders.svg")


def fig_lead_headroom():
    """같은 수법인데 남은 자리의 80% 를 먹고 30% 를 먹는다. 1걸음 쪽의 표."""
    import matplotlib.pyplot as plt
    rows = [("MNIST  (10 classes)", 10, 82.03, "tab:green"),
            ("IMDB  (2 classes)", 50, 65.16, "#c2410c")]
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    for y, (name, chance, got, col) in zip((1, 0), rows):
        ax.barh(y, 100 - chance, left=chance, height=0.46, color="0.88")
        ax.barh(y, got - chance, left=chance, height=0.46, color=col)
        ax.plot([chance, chance], [y - .3, y + .3], color="0.35", lw=1.6)
        ax.text(chance - 1.5, y, f"{chance}", ha="right", va="center",
                fontsize=10, color="0.35")
        ax.text(got + 1.5, y, f"{got:.2f}", ha="left", va="center",
                fontsize=11, color=col)
        pct = (got - chance) / (100 - chance) * 100
        ax.text(99, y + 0.34, f"{pct:.0f}%", ha="right", va="bottom",
                fontsize=13, color=col)
    ax.set_yticks([1, 0]); ax.set_yticklabels([r[0] for r in rows], fontsize=10.5)
    ax.set_xlim(0, 104); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("accuracy  (%)", fontsize=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.20, right=0.98, top=0.93, bottom=0.22)
    fig.savefig("lead_headroom.svg", transparent=True)
    plt.close(fig); print("wrote lead_headroom.svg")


def fig_lead_words():
    """피처는 그대로인데 위로 올라오는 단어가 통째로 바뀐다. 2걸음 쪽의 표."""
    import matplotlib.pyplot as plt
    avg = ["and", "is", "of", "great", "in", "as",
           "the", "his", "very", "a", "best", "love"]
    learned = ["great", "excellent", "wonderful", "best", "love", "perfect",
               "amazing", "well", "beautiful", "loved", "highly", "favorite"]
    stop = {"and", "is", "of", "in", "as", "the", "his", "a", "very"}
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.set_xlim(0, 2); ax.set_ylim(0.3, 13.5); ax.axis("off")
    ax.text(0.5, 13.0, "averaged", ha="center", fontsize=12, color="0.4")
    ax.text(1.5, 13.0, "learned", ha="center", fontsize=12, color="#c2410c")
    for i2, (a, b) in enumerate(zip(avg, learned)):
        y = 12 - i2
        ax.text(0.5, y, a, ha="center", fontsize=12,
                color="0.72" if a in stop else "0.2")
        ax.text(1.5, y, b, ha="center", fontsize=12, color="#c2410c")
    ax.plot([1.0, 1.0], [0.6, 12.6], color="0.85", lw=1.0)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.02)
    fig.savefig("lead_words.svg", transparent=True)
    plt.close(fig); print("wrote lead_words.svg")


def fig_lead_embed_dim():
    """임베딩을 넓혀도 금세 평평해진다. 3걸음 쪽의 표."""
    import matplotlib.pyplot as plt
    d = [1, 4, 16, 64]
    a = [71.16, 80.05, 84.56, 86.96]
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.plot(d, a, "o-", color="#c2410c", lw=2.4, ms=9)
    for x, v in zip(d, a):
        ax.annotate(f"{v:.2f}", xy=(x, v), xytext=(0, -21),
                    textcoords="offset points", ha="center", fontsize=10.5,
                    color="#c2410c")
    ax.set_xscale("log", base=2); ax.set_xticks(d); ax.set_xticklabels(d)
    ax.set_xlim(0.8, 90); ax.set_ylim(66, 91)
    ax.set_xlabel("numbers per word", fontsize=10.5)
    ax.set_ylabel("accuracy  (%)", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.95, bottom=0.15)
    fig.savefig("lead_embed_dim.svg", transparent=True)
    plt.close(fig); print("wrote lead_embed_dim.svg")


def fig_lead_frozen_flip():
    """임베딩을 어떻게 다루느냐에 따라 3걸음->5걸음의 부호가 바뀐다."""
    import numpy as np
    import matplotlib.pyplot as plt
    names = ["learned", "learned,\nthen frozen", "borrowed,\nfrozen"]
    vals = [-0.83, 0.63, 12.22]
    cols = ["#b91c1c", "0.72", "tab:green"]
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.bar(range(3), vals, color=cols, width=0.5)
    for i2, v in enumerate(vals):
        ax.text(i2, v + (0.5 if v > 0 else -1.1), f"{v:+.2f}", ha="center",
                fontsize=12.5, color=cols[i2])
    ax.axhline(0, color="0.35", lw=1.2)
    ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=10.5)
    ax.set_ylim(-3.2, 14.2)
    ax.set_ylabel("step 3  ->  step 5   (%p)", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.95, bottom=0.17)
    fig.savefig("lead_frozen_flip.svg", transparent=True)
    plt.close(fig); print("wrote lead_frozen_flip.svg")


def fig_lead_spread():
    """4걸음: 읽어야 할 것은 81.51 이 아니라 4.74 다."""
    import matplotlib.pyplot as plt
    rows = [("step 2   linear",    78.69, 78.92, 78.80, 0.23, "0.55"),
            ("step 3   average",   86.92, 87.26, 87.03, 0.34, "0.55"),
            ("step 4   LSTM",      78.76, 83.51, 81.51, 4.74, "#b91c1c")]
    fig, ax = plt.subplots(figsize=(9.0, 3.5))
    for i, (name, lo, hi, mu, sp, c) in enumerate(rows):
        y = 2 - i
        ax.plot([lo, hi], [y, y], lw=9, color=c, alpha=0.30,
                solid_capstyle="butt")
        ax.plot([mu], [y], "o", ms=10, color=c)
        ax.text(hi + 0.35, y, f"spread {sp:.2f}", va="center", fontsize=10.5,
                color=c)
    ax.axvline(78.80, color="0.55", ls=":", lw=1.3)
    ax.annotate("worst of five seeds: 78.76\nbelow step 2's average",
                xy=(78.76, 0), xytext=(79.6, -0.62), fontsize=10,
                color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2))
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels([r[0] for r in rows],
                                                 fontsize=10.5)
    ax.set_ylim(-0.95, 2.6); ax.set_xlim(78.0, 89.6)
    ax.set_xlabel("accuracy over five seeds, IMDB test set  (%)", fontsize=10.5)
    ax.set_title("the dot is the score; the bar is whether to believe it",
                 fontsize=11.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.86, bottom=0.26)
    fig.savefig("lead_spread.svg", transparent=True)
    plt.close(fig); print("wrote lead_spread.svg")


def fig_lead_path_vs_spread():
    """5걸음: 흔들린 하나만 경로가 길다."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    # 3걸음과 5걸음은 두 축 모두에서 사실상 같은 자리다. 겹쳐 그리는 것이
    # 이 그림의 요점이므로 하나를 테두리로 두어 둘 다 보이게 한다.
    ax.plot([1], [0.34], "o", ms=22, mfc="none", mec="0.45", mew=2.2)
    ax.plot([1], [0.33], "o", ms=12, color="#15803d")
    ax.annotate("step 3  average     spread 0.34\n"
                "step 5  attention   spread 0.33\n"
                "(the same place on both axes)",
                xy=(1, 0.33), xytext=(22, 6), textcoords="offset points",
                fontsize=10.5, color="0.25")
    ax.plot([400], [4.74], "o", ms=13, color="#b91c1c")
    ax.annotate("step 4  LSTM\nspread 4.74", xy=(400, 4.74), xytext=(-16, -4),
                textcoords="offset points", fontsize=10.5, color="#b91c1c",
                ha="right")
    ax.set_xscale("log"); ax.set_xticks([1, 10, 100, 400])
    ax.set_xticklabels(["1", "10", "100", "400"])
    ax.set_xlim(0.55, 1400); ax.set_ylim(-0.6, 6.0)
    ax.set_xlabel("steps a word must pass through to reach the output, "
                  "at most  (log)", fontsize=10.5)
    ax.set_ylabel("spread over five seeds\n(points)", fontsize=10.5)
    ax.set_title("the only model with a long path is the only unsteady one",
                 fontsize=11.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.87, bottom=0.17)
    fig.savefig("lead_path_vs_spread.svg", transparent=True)
    plt.close(fig); print("wrote lead_path_vs_spread.svg")


def fig_lead_steady_not_top():
    """6걸음: 가장 안 흔들리는데 가장 높지는 않다.

    흔들림이 0.17 에서 4.74 까지 28배 벌어져 있어 세로를 로그로 둔다.
    선형 눈금이면 LSTM 하나가 다 차지하고 나머지 넷이 바닥에 붙는다.
    """
    import matplotlib.pyplot as plt
    pts = [("step 2  linear",      78.80, 0.23, "0.55",   (0, 15), "center"),
           ("step 4  LSTM",        81.51, 4.74, "#b91c1c", (0, -24), "center"),
           ("step 6  transformer", 85.98, 0.17, "#1d4ed8", (0, -26), "center"),
           ("step 5  attention",   86.11, 0.33, "0.45",   (-8, 16), "center"),
           ("step 3  average",     87.03, 0.34, "#15803d", (13, -4), "left")]
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    for name, x, y, c, off, ha in pts:
        ax.plot([x], [y], "o", ms=12, color=c)
        ax.annotate(name, xy=(x, y), xytext=off, textcoords="offset points",
                    ha=ha, fontsize=10.5, color=c)
    ax.axvline(87.03, color="#15803d", ls=":", lw=1.3)
    ax.text(86.80, 3.4, "the ceiling is still step 3", ha="right",
            fontsize=10.5, color="#15803d")
    ax.axhline(0.17, color="#1d4ed8", ls=":", lw=1.3)
    ax.text(79.9, 0.185, "steadiest run of the chapter", fontsize=10.5,
            color="#1d4ed8")
    ax.set_yscale("log")
    ax.set_yticks([0.2, 0.5, 1, 2, 5])
    ax.set_yticklabels(["0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.set_xlim(77.7, 90.6); ax.set_ylim(0.11, 9.0)
    ax.set_xlabel("accuracy, IMDB test set  (%)", fontsize=10.5)
    ax.set_ylabel("spread over five seeds\n(points, log)", fontsize=10.5)
    ax.set_title("steadiest is not highest", fontsize=11.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.88, bottom=0.16)
    fig.savefig("lead_steady_not_top.svg", transparent=True)
    plt.close(fig); print("wrote lead_steady_not_top.svg")


def fig_lead_protocol_flip():
    """별점: 같은 두 모델인데 재는 자리를 옮기면 부호가 바뀐다."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    vals = [0.80, -1.46]
    cols = ["#15803d", "#b91c1c"]
    labs = ["measured at epoch 5\n(this chapter's protocol)",
            "measured at each model's\nown best epoch"]
    ax.bar([0, 1], vals, width=0.42, color=cols)
    for x, v in zip([0, 1], vals):
        ax.text(x, v + (0.13 if v > 0 else -0.21), f"{v:+.2f} points",
                ha="center", fontsize=12, color=cols[0 if v > 0 else 1])
    ax.axhline(0, color="0.3", lw=1.2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labs, fontsize=10.5)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(-2.2, 1.5)
    ax.set_ylabel("attention minus average\n(8-class accuracy, points)",
                  fontsize=10.5)
    ax.set_title("same two models, same data - the ruler moved, the sign flipped",
                 fontsize=11.5)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.87, bottom=0.19)
    fig.savefig("lead_protocol_flip.svg", transparent=True)
    plt.close(fig); print("wrote lead_protocol_flip.svg")


def fig_attention_flow():
    """7.5 1절 - 셀프 어텐션 분류기의 입력에서 출력까지.

    본문이 식과 표로 적은 것을 한 장에 흐름으로 그린다. 상자마다 오른쪽 아래에
    형태를 적는다. 수는 모두 이 쪽 코드의 상수다 - 어휘 20000, 길이 400,
    차원 64. 헤드는 하나로 그렸고 그림 안에 그렇게 적었다 (코드는 넷이다).
    """
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(9.6, 12.9))
    ax.set_xlim(0, 12); ax.set_ylim(-2.2, 14.2); ax.axis("off")
    GREY, BLUE, AMBER, GREEN = "#e5e7eb", "#dbeafe", "#fef3c7", "#dcfce7"

    def box(x, y, w, h, text, shape, color):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=color, edgecolor="0.35", lw=1.0))
        ax.text(x, y + (0.13 if shape else 0), text, ha="center", va="center",
                fontsize=10)
        if shape:
            ax.text(x, y - 0.27, shape, ha="center", va="center",
                    fontsize=8.5, color="0.3", family="monospace")

    def arrow(x0, y0, x1, y1, label=None, dx=0.12, ha="left"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=11, lw=1.0, color="0.3"))
        if label:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, label, ha=ha,
                    va="center", fontsize=8.5, color="0.25")

    H = 0.82
    # 입력
    box(6, 13.3, 6.4, H, "one review = word ids  (padded or cut to n = 400)",
        "n", GREY)
    # 두 표
    box(3.4, 11.9, 4.6, H, "word embedding table  (trainable)", "20000 x 64",
        AMBER)
    box(8.9, 11.9, 4.6, H, "position embedding table  (trainable)", "400 x 64",
        AMBER)
    arrow(4.6, 12.89, 3.6, 12.31, "look up each word", dx=-0.15, ha="right")
    arrow(7.4, 12.89, 8.7, 12.31, "one row per position")
    # X
    box(6, 10.5, 5.2, H, "X = word embedding + position embedding",
        "n x 64", BLUE)
    arrow(3.4, 11.49, 5.2, 10.91); arrow(8.9, 11.49, 6.8, 10.91)
    # Q K V
    box(2.3, 8.9, 3.0, H, "Q = X W_Q   (query)", "n x 64", BLUE)
    box(6.0, 8.9, 3.0, H, "K = X W_K   (key)", "n x 64", BLUE)
    box(9.7, 8.9, 3.0, H, "V = X W_V   (value)", "n x 64", BLUE)
    arrow(4.6, 10.09, 2.6, 9.31); arrow(6, 10.09, 6, 9.31)
    arrow(7.4, 10.09, 9.4, 9.31)
    ax.text(6, 9.68, "W_Q, W_K, W_V : 64 x 64 each, trainable",
            ha="center", va="center", fontsize=8.5, color="0.25",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    # 점수
    box(5.0, 7.3, 5.0, H, "scores = Q K^T / sqrt(d_k)", "n x n", GREEN)
    arrow(2.3, 8.49, 4.0, 7.71); arrow(6.0, 8.49, 5.6, 7.71)
    ax.text(0.1, 7.3, "row i = query word\ncol j = key word", ha="left",
            va="center", fontsize=8.5, color="0.25")
    # 웨이트
    box(5.0, 5.8, 5.0, H, "attention weights = softmax of each row", "n x n",
        GREEN)
    arrow(5.0, 6.89, 5.0, 6.21, "padding columns masked")
    # 섞기 - 어텐션의 출력 A
    box(6.6, 4.3, 5.6, H, "A = weights x V  (weighted average of values)",
        "n x 64", BLUE)
    arrow(5.4, 5.39, 6.2, 4.71)
    arrow(9.7, 8.49, 8.0, 4.71, "V", dx=0.2)
    # 잔차 연결
    box(6.6, 3.1, 5.6, H, "X + A  (residual connection: add the input back)",
        "n x 64", BLUE)
    arrow(6.6, 3.89, 6.6, 3.51)
    # X 가 어텐션을 건너뛰어 곧장 내려온다
    ax.plot([8.6, 11.75, 11.75], [10.5, 10.5, 3.1], color="0.3", lw=1.0,
            ls=(0, (4, 3)))
    arrow(11.75, 3.1, 9.4, 3.1)
    ax.text(11.6, 6.8, "X skips the attention", ha="right", va="center",
            fontsize=8.5, color="0.25", rotation=90)
    # 레이어 정규화
    box(6.6, 1.9, 5.6, H, "LayerNorm(X + A)  (each row on its own)",
        "n x 64", BLUE)
    arrow(6.6, 2.69, 6.6, 2.31)
    # 패딩 줄 가리기
    box(6.6, 0.7, 5.6, H, "multiply the padding rows by 0  (mask m)",
        "n x 64", GREY)
    arrow(6.6, 1.49, 6.6, 1.11, "padding rows are not zero yet")
    # 평균
    box(6.6, -0.5, 5.6, H, "average the rows of real words", "64", GREY)
    arrow(6.6, 0.29, 6.6, -0.09, "sum, then divide by the number of real words")
    # 출력
    box(6.6, -1.65, 5.6, 0.6, "Linear 64 -> 2 :  scores (negative, positive)",
        None, GREY)
    arrow(6.6, -0.91, 6.6, -1.35)
    ax.text(0.2, -1.4, "drawn with one head.\nthe code uses 4 heads of 16 dims\n"
            "and one more 64 x 64 output projection.", ha="left", va="center",
            fontsize=8, color="0.35")

    fig.tight_layout()
    fig.savefig("attention_flow.svg", transparent=True)
    plt.close(fig)


def fig_attention_block():
    """7.5 1절 - 헤드 넷, 잔차 연결, 레이어 정규화를 한 장에.

    fig_attention_flow 가 헤드 하나로 줄여 그린 가운데 토막을 펼친 것이다.
    위 절반은 64칸을 16칸씩 넷으로 나누어 헤드마다 따로 어텐션하고 다시 이어
    붙여 출력 투영을 거는 데까지다. 아래 절반은 앞 그림에 없는 것, 곧 줄 하나를
    수로 따라간다 - X 의 줄 (1,5,4,9) 에 A 의 줄 (1,-1,2,-1) 을 더해 (2,4,6,8),
    거기서 평균 5 를 빼고 표준편차 2.236 으로 나눈다. 수는 그림용 보기이고
    잰 값이 아니다. (2,4,6,8) 부터는 본문 표의 첫 줄과 같다.
    """
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(9.6, 13.1))
    ax.set_xlim(0, 12); ax.set_ylim(-2.3, 14.0); ax.axis("off")
    GREY, BLUE, AMBER, GREEN = "#e5e7eb", "#dbeafe", "#fef3c7", "#dcfce7"
    ROSE = "#fce7f3"

    def box(x, y, w, h, text, shape, color, fs=10):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=color, edgecolor="0.35", lw=1.0))
        ax.text(x, y + (0.13 if shape else 0), text, ha="center", va="center",
                fontsize=fs)
        if shape:
            ax.text(x, y - 0.27, shape, ha="center", va="center",
                    fontsize=8.5, color="0.3", family="monospace")

    def arrow(x0, y0, x1, y1, label=None, dx=0.12, ha="left"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=11, lw=1.0, color="0.3"))
        if label:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, label, ha=ha,
                    va="center", fontsize=8.5, color="0.25")

    def note(x, y, s, fs=8.5):
        ax.text(x, y, s, ha="center", va="center", fontsize=fs, color="0.3")

    H = 0.82
    XS = [2.0, 4.7, 7.4, 10.1]
    # --- 위 절반: 헤드 넷 ---------------------------------------------------
    box(6, 13.3, 5.2, H, "X = word embedding + position embedding",
        "n x 64", BLUE)
    box(6, 11.9, 7.4, H, "Q = X W_Q ,   K = X W_K ,   V = X W_V",
        "n x 64 each", BLUE)
    arrow(6, 12.89, 6, 12.31)
    for i, x in enumerate(XS):
        k = i + 1
        arrow(6 + (x - 6) * 0.45, 11.49, x, 10.71)
        box(x, 10.3, 2.5, H, f"head {k}:  Q{k}, K{k}, V{k}", "n x 16 each",
            BLUE, fs=9.5)
        arrow(x, 9.89, x, 9.31)
        box(x, 8.9, 2.5, H, f"weights {k}", "n x n", GREEN, fs=9.5)
        arrow(x, 8.49, x, 7.91)
        box(x, 7.5, 2.5, H, f"weights {k} x V{k}", "n x 16", BLUE, fs=9.5)
        arrow(x, 7.09, 6 + (x - 6) * 0.45, 6.31)
    ax.text(6, 11.07, "split the 64 columns into 4 groups of 16  (4 heads).  "
            "in head k:  weights k = softmax( Qk Kk^T / sqrt(16) )",
            ha="center", va="center", fontsize=8.5, color="0.25",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    box(6, 5.9, 7.4, H, "put the 4 outputs side by side  (4 x 16 = 64)",
        "n x 64", BLUE)
    box(6, 4.6, 7.4, H, "A = (the joined outputs) x W_O", "n x 64", BLUE)
    arrow(6, 5.49, 6, 5.01, "W_O : 64 x 64, trainable")

    # --- 아래 절반: 줄 하나를 수로 따라간다 --------------------------------
    note(9.0, 3.72, "from here, follow ONE row = one word\n"
         "(4 numbers shown instead of 64; made-up numbers)", fs=8.5)
    # 잔차 연결
    box(2.3, 2.8, 2.6, 0.9, "1    5    4    9", None, BLUE)
    note(2.3, 2.05, "row of X\nthe word itself")
    ax.text(3.95, 2.8, "+", ha="center", va="center", fontsize=15)
    box(5.6, 2.8, 2.6, 0.9, "1   -1    2   -1", None, BLUE)
    note(5.6, 2.05, "row of A\nwhat attention added")
    ax.text(7.25, 2.8, "=", ha="center", va="center", fontsize=15)
    box(9.2, 2.8, 2.9, 0.9, "2    4    6    8", None, ROSE)
    note(9.2, 2.05, "row of X + A\nresidual connection")
    arrow(5.9, 4.19, 5.65, 3.27)
    # X 가 어텐션을 건너뛰어 곧장 내려온다
    ax.plot([3.4, 0.3, 0.3], [13.3, 13.3, 2.8], color="0.3", lw=1.0,
            ls=(0, (4, 3)))
    arrow(0.3, 2.8, 1.0, 2.8)
    ax.text(0.55, 5.3, "X skips the attention", ha="center", va="center",
            fontsize=8.5, color="0.25", rotation=90)
    # 레이어 정규화 - 같은 줄을 왼쪽에서 다시 시작해 오른쪽으로 간다
    note(6, 1.35, "LayerNorm on that row", fs=9)
    box(1.6, 0.5, 2.4, 0.9, "2    4    6    8", None, ROSE)
    note(1.6, -0.25, "the same row of X + A")
    arrow(2.82, 0.5, 3.38, 0.5)
    box(4.6, 0.5, 2.4, 0.9, "-3   -1    1    3", None, ROSE)
    note(4.6, -0.25, "subtract its mean 5")
    arrow(5.82, 0.5, 6.38, 0.5)
    box(7.9, 0.5, 3.0, 0.9, "-1.34  -0.45  0.45  1.34", None, ROSE)
    note(7.9, -0.25, "divide by its std 2.236")
    arrow(9.42, 0.5, 9.88, 0.5)
    box(10.9, 0.5, 2.0, 0.9, "x gamma + beta", None, AMBER)
    note(10.9, -0.25, "trainable, per column")
    note(6, -1.1, "LayerNorm removes the size and the offset of the row; "
         "the pattern across the columns stays", fs=9)
    note(6, -1.75, "4 heads change only how A is made.  from X + A on, the "
         "steps are the same as with one head:\n"
         "LayerNorm  ->  mask the padding rows  ->  average  ->  Linear",
         fs=9)

    fig.tight_layout()
    fig.savefig("attention_block.svg", transparent=True)
    plt.close(fig)


def fig_transformer_block():
    """7.6 - 트랜스포머 분류기 전체를 한 장에. 7.5 의 두 그림을 잇고 넓힌 것이다.

    점선 네모가 트랜스포머 인코더 블록 하나다. 블록의 위 절반(X + A 와 첫
    LayerNorm 까지)은 7.5 가 이미 지은 것이고, 아래 절반(FFN, 둘째 덧셈, 둘째
    LayerNorm)이 7.6 이 더하는 것이라 색을 달리했다. 수는 모두 이 쪽 코드의
    상수다 - 어휘 20000, 길이 400, 차원 64, 헤드 4, FFN 은닉 256.

    오른쪽 위의 상자는 위치를 다루는 방식이 논문과 다르다는 점을 짚는다 -
    이 쪽 코드는 트레인되는 표(nn.Parameter)이고 논문은 고정된 사인.코사인이다.
    """
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

    fig, ax = plt.subplots(figsize=(9.6, 16.4))
    ax.set_xlim(0, 12); ax.set_ylim(-1.7, 17.2); ax.axis("off")
    GREY, BLUE, AMBER, GREEN = "#e5e7eb", "#dbeafe", "#fef3c7", "#dcfce7"
    ROSE = "#fce7f3"

    def box(x, y, w, h, text, shape, color, fs=10):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=color, edgecolor="0.35", lw=1.0))
        ax.text(x, y + (0.13 if shape else 0), text, ha="center", va="center",
                fontsize=fs)
        if shape:
            ax.text(x, y - 0.27, shape, ha="center", va="center",
                    fontsize=8.5, color="0.3", family="monospace")

    def arrow(x0, y0, x1, y1, label=None, dx=0.12, ha="left"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=11, lw=1.0, color="0.3"))
        if label:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, label, ha=ha,
                    va="center", fontsize=8.5, color="0.25")

    def note(x, y, s, fs=8.5, ha="center", color="0.3"):
        ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color)

    H = 0.82
    CX, W = 5.4, 6.0                       # 블록 안 상자의 가운데와 너비
    # --- 입력 ---------------------------------------------------------------
    box(4.9, 16.5, 6.4, H, "one review = word ids  (padded or cut to n = 400)",
        "n", GREY)
    box(2.6, 15.1, 4.0, H, "word embedding table  (trainable)", "20000 x 64",
        AMBER, fs=9.5)
    box(6.9, 15.1, 4.0, H, "position embedding table  (trainable)",
        "400 x 64", AMBER, fs=9.5)
    arrow(3.9, 16.09, 2.9, 15.51); arrow(5.9, 16.09, 6.7, 15.51)
    # 위치를 다루는 방식 - 논문과 다른 점
    ax.add_patch(FancyBboxPatch((9.25, 14.2), 2.6, 1.9,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=ROSE, edgecolor="#be185d", lw=1.2))
    note(10.55, 15.15, "in the paper this part is\nFIXED, NOT trainable:\n"
         "sin / cos positional\nencoding, computed by a\nformula - no table,\n"
         "any length", fs=8.2, color="#831843")
    arrow(9.25, 15.1, 8.92, 15.1)
    box(CX, 13.7, 5.2, H, "X = word embedding + position embedding",
        "n x 64", BLUE)
    arrow(2.6, 14.69, 4.4, 14.11); arrow(6.9, 14.69, 6.2, 14.11)

    # --- 블록 ---------------------------------------------------------------
    ax.add_patch(Rectangle((0.75, 0.75), 10.35, 12.25, fill=False,
                           edgecolor="0.4", lw=1.3, ls=(0, (6, 4))))
    note(0.95, 12.75, "one transformer encoder block", fs=9.5, ha="left",
         color="0.2")
    box(CX, 12.1, W, H, "Q = X W_Q ,   K = X W_K ,   V = X W_V",
        "n x 64 each", BLUE)
    arrow(CX, 13.29, CX, 12.51)
    note(8.6, 12.1, "W_Q, W_K, W_V :\n64 x 64, trainable", ha="left")
    XS = [2.55, 4.45, 6.35, 8.25]
    for i, x in enumerate(XS):
        k = i + 1
        arrow(CX + (x - CX) * 0.5, 11.69, x, 11.16)
        box(x, 10.7, 1.75, 0.9, f"head {k}", "n x 16", BLUE, fs=9.5)
        arrow(x, 10.25, x, 9.86)
        box(x, 9.4, 1.75, 0.9, f"weights {k}", "n x n", GREEN, fs=9.5)
        arrow(x, 8.95, x, 8.56)
        box(x, 8.1, 1.75, 0.9, f"out {k}", "n x 16", BLUE, fs=9.5)
        arrow(x, 7.65, CX + (x - CX) * 0.5, 7.21)
    note(9.3, 9.4, "weights k = softmax of\nQk Kk^T / sqrt(16)\n"
         "(padding columns\nmasked)", ha="left", fs=8)
    note(9.3, 8.1, "out k =\nweights k x Vk", ha="left", fs=8)
    box(CX, 6.8, W, H, "A = (4 outputs side by side) x W_O", "n x 64", BLUE)
    note(8.6, 6.8, "W_O : 64 x 64,\ntrainable", ha="left")
    box(CX, 5.7, W, H, "X + A   (residual connection)", "n x 64", BLUE)
    arrow(CX, 6.39, CX, 6.11)
    ax.plot([2.8, 1.25, 1.25], [13.7, 13.7, 5.7], color="0.3", lw=1.0,
            ls=(0, (4, 3)))
    arrow(1.25, 5.7, 2.4, 5.7)
    box(CX, 4.6, W, H, "H1 = LayerNorm(X + A)", "n x 64", BLUE)
    arrow(CX, 5.29, CX, 5.01)
    note(8.6, 5.15, "up to here:\nstep 5 (page 7.5)", ha="left",
         color="0.2", fs=9)
    # FFN - 6단계가 더하는 것
    box(CX, 3.5, W, H, "FFN(H1) = Linear 64->256,  ReLU,  Linear 256->64",
        "n x 64 -> n x 256 -> n x 64", ROSE, fs=9.5)
    arrow(CX, 4.19, CX, 3.91)
    note(8.6, 3.5, "NEW in step 6.\neach row on its own,\n"
         "33,088 trainable", ha="left", color="#831843", fs=8.5)
    box(CX, 2.4, W, H, "H1 + FFN(H1)   (second residual connection)",
        "n x 64", ROSE, fs=9.5)
    arrow(CX, 3.09, CX, 2.81)
    ax.plot([2.4, 1.75, 1.75], [4.6, 4.6, 2.4], color="0.3", lw=1.0,
            ls=(0, (4, 3)))
    arrow(1.75, 2.4, 2.4, 2.4)
    box(CX, 1.3, W, H, "H2 = LayerNorm(H1 + FFN(H1))", "n x 64", ROSE, fs=9.5)
    arrow(CX, 1.99, CX, 1.71)
    note(8.6, 1.85, "H2 is n x 64, like X:\nanother block can be\n"
         "stacked on top", ha="left", fs=8.5)

    # --- 블록 뒤 ------------------------------------------------------------
    box(CX, -0.1, W, 0.7, "mask the padding rows,  then average the real rows",
        None, GREY, fs=9.5)
    arrow(CX, 0.89, CX, 0.25)
    note(8.6, -0.1, "n x 64  ->  64", ha="left")
    box(CX, -1.15, W, 0.6, "Linear 64 -> 2 :  scores (negative, positive)",
        None, GREY, fs=9.5)
    arrow(CX, -0.45, CX, -0.85)

    fig.tight_layout()
    fig.savefig("transformer_block.svg", transparent=True)
    plt.close(fig)


def fig_embed_pipeline():
    """7.3 들머리 - 영화평 하나가 상대 빈도 벡터를 거쳐 두 점수가 되기까지.

    본문의 세 걸음(단어 임베딩 표 · 상대 빈도로 가중한 합 · 출력 레이어)을
    한 장에 흐름으로 그린다. 수는 이 쪽 코드의 상수(어휘 20000, 차원 64)와
    본문의 보기(토큰 100개에 great 두 번 -> 0.02)뿐이다.
    """
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    ax.set_xlim(0, 14); ax.set_ylim(0, 7.6); ax.axis("off")
    GREY, BLUE, AMBER = "#e5e7eb", "#dbeafe", "#fef3c7"

    def box(x, y, w, h, text, shape, color, fs=10):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=color, edgecolor="0.35", lw=1.0))
        ax.text(x, y + (0.16 if shape else 0), text, ha="center", va="center",
                fontsize=fs)
        if shape:
            ax.text(x, y - 0.3, shape, ha="center", va="center",
                    fontsize=8.5, color="0.3", family="monospace")

    def arrow(x0, y0, x1, y1, label=None, dy=0.22):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=11, lw=1.0, color="0.3"))
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center",
                    va="bottom", fontsize=8.5, color="0.25")

    # 1. 영화평
    box(1.5, 5.6, 2.6, 1.0, "one review", "tokens", GREY)

    # 2. 상대 빈도 표 x : 행 = 어휘의 단어, 값 = 그 평에서 차지하는 비율
    tx, ty, tw = 3.9, 3.0, 2.6
    rows = [("1", "x_1"), ("2", "x_2"), ("...", "..."),
            ("great", "2/100 = 0.02"), ("...", "..."), ("19999", "0")]
    rh = 0.52
    for k, (a, b) in enumerate(rows):
        yy = ty + (len(rows) - 1 - k) * rh
        ax.add_patch(Rectangle((tx, yy), 0.9, rh, facecolor=GREY,
                               edgecolor="0.45", lw=0.8))
        ax.add_patch(Rectangle((tx + 0.9, yy), tw - 0.9, rh, facecolor="white",
                               edgecolor="0.45", lw=0.8))
        ax.text(tx + 0.45, yy + rh / 2, a, ha="center", va="center", fontsize=8.5)
        ax.text(tx + 0.9 + (tw - 0.9) / 2, yy + rh / 2, b, ha="center",
                va="center", fontsize=8.5, family="monospace")
    top = ty + len(rows) * rh
    ax.text(tx + 0.45, top + 0.18, "word j", ha="center", va="bottom", fontsize=8.5)
    ax.text(tx + 0.9 + (tw - 0.9) / 2, top + 0.18, "x_j", ha="center",
            va="bottom", fontsize=8.5)
    ax.text(tx + tw / 2, ty - 0.25, "relative frequency x  (20000)\n"
            "x_j = count of j / n,  sum = 1", ha="center", va="top",
            fontsize=8.5, color="0.25")
    arrow(2.8, 5.45, tx - 0.05, 5.0)
    ax.text(1.5, 4.9, "count each word,\ndivide by n", ha="center", va="top",
            fontsize=8.5, color="0.25")

    # 3. 단어 임베딩 표 E
    box(9.3, 6.5, 3.6, 0.9, "word embedding table E  (trainable)",
        "20000 x 64,  row j = e_j", AMBER, fs=9.5)

    # 4. 가중합
    box(9.3, 4.4, 3.9, 1.2, "weighted sum of word embeddings",
        "sum_j x_j e_j = E^T x   (64)", BLUE, fs=9.5)
    arrow(tx + tw + 0.05, 4.4, 7.33, 4.4, "weights x_j")
    arrow(9.3, 6.04, 9.3, 5.02, None)
    ax.text(9.45, 5.55, "rows e_j", ha="left", va="center", fontsize=8.5,
            color="0.25")

    # 5. 출력 레이어
    box(9.3, 2.5, 3.9, 0.9, "Linear 64 -> 2", "scores (negative, positive)",
        GREY, fs=9.5)
    arrow(9.3, 3.79, 9.3, 2.97)
    box(9.3, 0.95, 2.6, 0.75, "argmax -> 0 or 1", None, GREY, fs=9.5)
    arrow(9.3, 2.04, 9.3, 1.34)

    ax.text(11.85, 4.4, "code: masked mean of\nthe token embeddings\n"
            "(same vector)", ha="left", va="center", fontsize=8, color="0.35")
    ax.text(0.2, 0.9, "x is also the input of rungs 1 and 2.\n"
            "rung 3 multiplies it by the trainable table E.", ha="left", va="center",
            fontsize=8, color="0.35")

    fig.tight_layout()
    fig.savefig("embed_pipeline.svg", transparent=True)
    plt.close(fig)


def fig_attention_columns():
    """7.5 1절 - 어텐션 웨이트의 행은 확률 분포이고, V 의 열은 '질문' 하나다.

    A = P V 를 성분 하나 A[7, k] = sum_i p_7i V[i, k] 로 그린다. 수는 넣지 않고
    모양만 그린다(그림 안에 schematic 이라 적는다). n 과 64 는 이 쪽 코드의 값이다.
    """
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    ax.set_xlim(0, 15); ax.set_ylim(0, 7); ax.axis("off")
    HL, COL = "#fde68a", "#bfdbfe"

    def mat(x, y, w, h, label, shape):
        ax.add_patch(Rectangle((x, y), w, h, facecolor="white",
                               edgecolor="0.35", lw=1.0))
        ax.text(x + w / 2, y + h + 0.45, label, ha="center", va="bottom",
                fontsize=10)
        ax.text(x + w / 2, y - 0.25, shape, ha="center", va="top",
                fontsize=8.5, color="0.3", family="monospace")

    # P : n x n, 7번째 행을 칠한다
    px, py, ps = 0.6, 1.2, 4.0
    mat(px, py, ps, ps, "P = softmax(Q K^T / sqrt(d_k))", "n x n")
    r7 = py + ps - 1.3
    ax.add_patch(Rectangle((px, r7), ps, 0.35, facecolor=HL, edgecolor="0.35",
                           lw=0.8))
    ax.text(px - 0.12, r7 + 0.17, "7", ha="right", va="center", fontsize=9)
    ax.text(px + ps / 2, r7 + 0.17, "p_71  p_72  ...  p_7n", ha="center",
            va="center", fontsize=8, family="monospace")
    ax.text(px + ps / 2, py + 0.55, "row 7: p_7i >= 0, sum = 1\n"
            "how much word 7 looks at word i", ha="center", va="center",
            fontsize=8, color="0.25")

    ax.text(5.05, py + ps / 2, "x", ha="center", va="center", fontsize=14)

    # V : n x 64, 열 k 를 칠한다
    vx, vy, vw = 5.6, 1.2, 4.6
    mat(vx, vy, vw, ps, "V  (64 columns = 64 'questions')", "n x 64")
    ck = vx + 2.6
    ax.add_patch(Rectangle((ck, vy), 0.6, ps, facecolor=COL, edgecolor="0.35",
                           lw=0.8))
    for k, xx in (("1", vx + 0.25), ("2", vx + 0.65), ("k", ck + 0.3),
                  ("64", vx + vw - 0.3)):
        ax.text(xx, vy + ps + 0.12, k, ha="center", va="bottom", fontsize=8.5)
    ax.text(vx + 1.6, vy + ps + 0.12, "...", ha="center", va="bottom", fontsize=8.5)
    ax.text(vx + 3.6, vy + ps + 0.12, "...", ha="center", va="bottom", fontsize=8.5)
    ax.text(vx - 0.12, vy + ps - 0.4, "word 1", ha="right", va="center",
            fontsize=7.5, color="0.3")
    ax.text(vx - 0.12, vy + 0.3, "word n", ha="right", va="center",
            fontsize=7.5, color="0.3")
    ax.text(ck + 0.3, vy + ps / 2, "V_1k\n\nV_2k\n\n...\n\nV_nk", ha="center",
            va="center", fontsize=7, family="monospace")
    ax.text(vx + 1.2, vy + ps / 2, "word i's\nanswer to\nquestion k", ha="center",
            va="center", fontsize=8, color="0.25")

    ax.text(10.65, py + ps / 2, "=", ha="center", va="center", fontsize=14)

    # A 의 성분 하나
    ax.add_patch(Rectangle((11.1, r7), 0.5, 0.35, facecolor="#fca5a5",
                           edgecolor="0.35", lw=0.8))
    ax.text(11.35, r7 + 0.6, "A[7, k]", ha="center", va="bottom", fontsize=10)
    ax.text(11.9, r7 + 0.17, "= sum_i p_7i V_ik", ha="left", va="center",
            fontsize=9, family="monospace")
    ax.text(11.1, r7 - 0.75, "word 7's answer to question k:\n"
            "the others' answers, averaged\nwith word 7's attention", ha="left",
            va="top", fontsize=8, color="0.25")

    ax.text(14.9, 0.15, "schematic - no measured values", ha="right",
            va="bottom", fontsize=7.5, color="0.45")
    fig.tight_layout()
    fig.savefig("attention_columns.svg", transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    fig_attention_columns()
    fig_embed_pipeline()
    fig_lstm_curves()
    fig_rung23_curves()
    fig_stars_crossover()
    fig_lead_two_ladders()
    fig_lead_headroom()
    fig_lead_words()
    fig_lead_embed_dim()
    fig_lead_frozen_flip()
    fig_lead_spread()
    fig_lead_path_vs_spread()
    fig_lead_steady_not_top()
    fig_lead_protocol_flip()
    fig_attention_flow()
    fig_attention_block()
    fig_transformer_block()
