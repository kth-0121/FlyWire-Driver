"""폼보드 9장(60×90, 3×3 = 270×180 cm) 일방통행 코스 도안 — 길만 (주차·경사로·중앙선 없음).

python course9.py → blueprint/코스9_도안.png · .pdf.  단위 cm, 기준 = 전체 왼쪽 아래 모서리.
길 = 폭 32cm 1차로, 양쪽 가장자리에 흰 테이프 2cm. 테이프는 길 안쪽에 붙임 (선의 바깥 변이 아래 치수).
ponytail: 도안만. sim.py 코스·뇌 학습은 아직 옛 양방향 코스 — 이 치수로 확정되면 옮김.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.family"] = ["Malgun Gothic", "sans-serif"]
OUT = Path(__file__).parent / "blueprint"
W, H, BW, BH = 270, 180, 90, 60          # 전체, 폼보드 한 장
MARGIN, LANE, R = 5, 32, 30              # 바깥 여유, 차로 폭, 모퉁이 중심선 반경
XS = [MARGIN + LANE / 2, W / 2, W - MARGIN - LANE / 2]      # 세로길 중심 x: 21, 135, 249
YS = [MARGIN + LANE / 2, H / 2, H - MARGIN - LANE / 2]      # 가로길 중심 y: 21, 90, 159
RO, RB = R + LANE / 2, R - LANE / 2      # 바깥 테두리 모퉁이 반경 46, 섬 모퉁이 반경 14
BLOCKS = [(XS[i] + LANE / 2, YS[j] + LANE / 2, XS[i + 1] - LANE / 2, YS[j + 1] - LANE / 2) for j in (0, 1) for i in (0, 1)]


def rrect(ax, x0, y0, x1, y1, r, **kw):
    ax.add_patch(FancyBboxPatch((x0 + r, y0 + r), x1 - x0 - 2 * r, y1 - y0 - 2 * r, boxstyle=f"round,pad={r}", **kw))


def main():
    assert all(x1 - x0 >= 2 * RB and y1 - y0 >= 2 * RB for x0, y0, x1, y1 in BLOCKS), "섬이 모퉁이 반경보다 작음"
    fig, ax = plt.subplots(figsize=(16, 11))
    ax.add_patch(plt.Rectangle((0, 0), W, H, fc="#1b1b1b", ec="k"))
    rrect(ax, MARGIN, MARGIN, W - MARGIN, H - MARGIN, RO, fc="#3a3a3a", ec="white", lw=3)           # 길 + 바깥 흰 선
    for k, (x0, y0, x1, y1) in enumerate(BLOCKS):
        rrect(ax, x0, y0, x1, y1, RB, fc="#1b1b1b", ec="white", lw=3)                               # 섬 + 흰 선
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"섬 {x1 - x0:g} × {y1 - y0:g}\nx {x0:g}~{x1:g}\ny {y0:g}~{y1:g}\n모퉁이 R{RB:g}",
                color="#ddd", fontsize=9, ha="center", va="center")
    for i in (1, 2):                                                                                 # 폼보드 이음매
        ax.plot([i * BW, i * BW], [0, H], color="#35c2ff", lw=1, ls="--")
        ax.plot([0, W], [i * BH, i * BH], color="#35c2ff", lw=1, ls="--")
    for j in range(3):
        for i in range(3):
            ax.text(i * BW + 4, j * BH + BH - 4, f"{j * 3 + i + 1}", color="#35c2ff", fontsize=15, weight="bold", va="top")
    ar = dict(arrowstyle="-|>", color="#ffd54a", lw=2.5, mutation_scale=22)                          # 진행 방향 (제안)
    for (xa, ya), (xb, yb) in (((70, YS[0]), (105, YS[0])), ((165, YS[0]), (200, YS[0])), ((XS[2], 45), (XS[2], 70)), ((XS[2], 110), (XS[2], 135)),
                               ((200, YS[2]), (165, YS[2])), ((105, YS[2]), (70, YS[2])), ((XS[0], 135), (XS[0], 110)), ((XS[0], 70), (XS[0], 45)),
                               ((XS[1], 45), (XS[1], 70)), ((XS[1], 110), (XS[1], 135)), ((70, YS[1]), (105, YS[1])), ((165, YS[1]), (200, YS[1]))):
        ax.annotate("", (xb, yb), (xa, ya), arrowprops=ar)
    ax.plot([60, 60], [MARGIN, MARGIN + LANE], color="white", lw=5)                                  # 출발선
    ax.text(60, MARGIN + LANE + 2, "출발·도착선 x = 60", color="white", fontsize=9, ha="center")
    for x in XS:
        ax.text(x, -4, f"길 중심 x = {x:g}", fontsize=9, ha="center", va="top")
    for y in YS:
        ax.text(-3, y, f"y = {y:g}", fontsize=9, ha="right", va="center")
    ax.text(W / 2, H + 12, f"일방통행 코스 (길만) — 폼보드 60×90 9장 = {W} × {H} cm", fontsize=16, weight="bold", ha="center")
    ax.text(W / 2, H + 4, f"길 폭 {LANE} cm (차 폭 19) · 흰 테이프 2 cm 를 길 가장자리 안쪽에 · 바깥 테두리 = 가장자리에서 {MARGIN} cm, 모퉁이 R{RO:g} · "
            "하늘색 점선 = 폼보드 이음매, 숫자 = 판 번호 · 노란 화살표 = 진행 방향(제안)", fontsize=9.5, ha="center")
    ax.set(xlim=(-25, W + 8), ylim=(-12, H + 18), aspect="equal")
    ax.set_xticks(range(0, W + 1, 30))
    ax.set_yticks(range(0, H + 1, 30))
    ax.tick_params(labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(OUT / "코스9_도안.png", dpi=110, bbox_inches="tight")
    fig.savefig(OUT / "코스9_도안.pdf", bbox_inches="tight")
    print(OUT / "코스9_도안.png", "XS", XS, "YS", YS, "섬", BLOCKS[0])


if __name__ == "__main__":
    main()
