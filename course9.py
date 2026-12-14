"""폼보드 9장(60×90, 3×3 = 270×180 cm) 1차로 코스 도안 — sim.py 치수 그대로 그림 (과제·주행 순서는 원래 코스와 같음).

python course9.py → blueprint/코스9_도안.png · .pdf.  단위 cm, 기준 = 전체 왼쪽 아래 모서리.
빨간 + 옆 숫자 = 그 점의 (x, y). 선·점 전체 목록은 3D 설명서 코스 탭 (course3d.py), 1:1 출력은 course_print.py.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import course3d
import sim
from sim import PARK_ALLEY, PARK_BAY, RAMP, RH, XS, YS

plt.rcParams["font.family"] = ["Malgun Gothic", "sans-serif"]
OUT = Path(__file__).parent / "blueprint"
W, H, BW, BH = 270, 180, 90, 60


def main():
    d = course3d.export()
    assert d["gx"] == [0, BW, 2 * BW, W] and d["gy"] == [0, BH, 2 * BH, H], "코스가 폼보드 9장 크기와 안 맞음"
    fig, ax = plt.subplots(figsize=(17, 11.8))
    ax.add_patch(plt.Rectangle((0, 0), W, H, fc="#1b1b1b", ec="k"))
    road = dict(fc="#3a3a3a", ec="none")
    c = lambda v: v * 100
    for y in YS:
        ax.add_patch(plt.Rectangle((c(XS[0] - RH), c(y - RH)), c(XS[2] - XS[0] + 2 * RH), c(2 * RH), **road))
    for x in XS:
        ax.add_patch(plt.Rectangle((c(x - RH), c(YS[0] - RH)), c(2 * RH), c(YS[2] - YS[0] + 2 * RH), **road))
    (ax0, ax1, alen), (by0, by1, bd) = PARK_ALLEY, PARK_BAY
    ax.add_patch(plt.Rectangle((c(ax0), c(YS[2] - RH - alen)), c(ax1 - ax0), c(alen), **road))
    ax.add_patch(plt.Rectangle((c(ax1), c(by0)), c(bd), c(by1 - by0), **road))
    x0, up, flat, hgt = RAMP
    ax.add_patch(plt.Rectangle((c(x0), c(YS[0] - RH)), c(2 * up + flat), c(2 * RH), fc="#b97a2b", alpha=.5, ec="#ffcf8a", ls="--"))
    for pts, width, color in sim.markings():
        p = np.asarray(pts) * 100
        ax.plot(p[:, 0], p[:, 1], color="#f2b800" if color == sim.YELLOW else "white", lw=max(width * 60, 1), solid_capstyle="butt")
    for i in (1, 2):                                                    # 폼보드 이음매
        ax.plot([i * BW] * 2, [0, H], color="#35c2ff", lw=.8, ls=":")
        ax.plot([0, W], [i * BH] * 2, color="#35c2ff", lw=.8, ls=":")
    for j in range(3):
        for i in range(3):
            ax.text(i * BW + BW - 3, j * BH + 3, f"판 {j * 3 + i + 1}", color="#35c2ff", fontsize=9, ha="right")
    for name, x, y, _ in d["pts"]:
        ax.plot(x, y, "+", color="#ff5252", ms=9, mew=1.5)
        ax.text(x + 2, y + 2, f"{name.split(' (')[0]}\n({x:g}, {y:g})", color="#ffb3b3", fontsize=6.5, va="bottom", linespacing=1.2)
    for x in XS:
        ax.text(c(x), -4, f"길 중심 x = {c(x):g}", fontsize=9, ha="center", va="top")
    for y in YS:
        ax.text(-3, c(y), f"y = {c(y):g}", fontsize=9, ha="right", va="center")
    ax.text(W / 2, H + 17, f"1차로 코스 — 폼보드 60×90 9장 = {W} × {H} cm (원래 과제·주행 순서 유지)", fontsize=16, weight="bold", ha="center")
    ax.text(W / 2, H + 4, f"길 폭 {c(2 * RH):g} (차 폭 19) · 흰 테이프 2 cm · 모퉁이 반경: 바깥 테두리 {c(sim.CORNER_R + RH):g}, 섬 {c(sim.CORNER_R - RH):g} · 점선 = 폼보드 이음매 · 갈색 = 경사로 (높이 {hgt * 100:g})\n"
            "주행 순서: 출발 → ①경사로 → 좌회전 → ②오른쪽 길 → 좌회전 → ④교차로 직진(동쪽 신호등) → 우회전 → 우회전 → ③직각주차(위 길에서 통로로, 후진 주차·출차)\n"
            "→ 위 길 동쪽으로 → 우회전(가운데 세로길) → ④교차로 좌회전(북쪽 신호등) → 좌회전 → 좌회전 → ⑤위 길 가속 → 좌회전(왼쪽 길) → 도착", fontsize=9.5, ha="center", linespacing=1.5)
    ax.set(xlim=(-22, W + 6), ylim=(-11, H + 24), aspect="equal")
    ax.set_xticks(range(0, W + 1, 30))
    ax.set_yticks(range(0, H + 1, 30))
    ax.tick_params(labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(OUT / "코스9_도안.png", dpi=110, bbox_inches="tight")
    fig.savefig(OUT / "코스9_도안.pdf", bbox_inches="tight")
    print(OUT / "코스9_도안.png")


if __name__ == "__main__":
    main()
