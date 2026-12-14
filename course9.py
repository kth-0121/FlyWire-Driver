"""폼보드 9장(60×90, 3×3 = 270×180 cm) 코스 도안 — 원래 코스 형식(출발·①경사로·②직선·③직각주차·④신호 교차로·⑤가속·도착) 그대로, 길만 일방통행 1차로.

python course9.py → blueprint/코스9_도안.png · .pdf.  단위 cm, 기준 = 전체 왼쪽 아래 모서리.
길 = 폭 32cm 1차로 (차 폭 19), 양쪽 가장자리 흰 테이프 2cm, 중앙선 없음.
ponytail: 도안만. sim.py 코스·경로·뇌 학습은 아직 옛 양방향 코스 — 이 안이 확정되면 옮김.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams["font.family"] = ["Malgun Gothic", "sans-serif"]
OUT = Path(__file__).parent / "blueprint"
W, H, BW, BH = 270, 180, 90, 60          # 전체, 폼보드 한 장
M, LANE, R = 4, 32, 28                   # 바깥 여유, 차로 폭, 모퉁이 중심선 반경
HL, RO, RB = LANE / 2, R + LANE / 2, R - LANE / 2           # 반폭 16, 바깥 모퉁이 44, 섬 모퉁이 12
XS, YS = (20, 124, 250), (20, 76, 160)   # 길 중심: 왼쪽·가운데·오른쪽 / 아래·가운데·위 (원래처럼 왼쪽·아래 칸이 더 작음)
BLOCKS = [(XS[i] + HL, YS[j] + HL, XS[i + 1] - HL, YS[j + 1] - HL) for j in (0, 1) for i in (0, 1)]
XWALK = 25                               # 교차로 앞 정지선 + 횡단보도 구간
RAMP = (143, 24, 28, 3.6)                # 시작 x, 오르막 길이, 평지 길이, 높이 (경사 15%) — 아래 길 오른쪽 구간
ALLEY = (92, 122, 64)                    # 주차 통로: 아래 y, 위 y, 길이 (왼쪽 길에서 동쪽으로)
BAY = (61, 91, 22)                       # 주차칸: 왼쪽 x, 오른쪽 x, 깊이 (통로 북쪽)
START_X, FINISH_Y, ACCEL = 60, 54, (222, 150)
# 주행 순서 (길 중심선 꼭짓점). 모든 길은 한 방향: 바깥 순환 반시계, 가운데 가로길 → 동쪽, 가운데 세로길 ↓ 남쪽
ROUTE = [(START_X, 20), (250, 20), (250, 160), (20, 160), (20, 107), (76, 107), (20, 107), (20, 76), (250, 76), (250, 160),
         (124, 160), (124, 76), (250, 76), (250, 160), (20, 160), (20, FINISH_Y)]


def rrect(ax, x0, y0, x1, y1, r, **kw):
    ax.add_patch(FancyBboxPatch((x0 + r, y0 + r), x1 - x0 - 2 * r, y1 - y0 - 2 * r, boxstyle=f"round,pad={r}", **kw))


def main():
    assert XS[0] - HL == M and W - XS[2] - HL == M and YS[0] - HL == M and H - YS[2] - HL == M, "바깥 여유가 안 맞음"
    assert all(x1 - x0 >= 2 * RB and y1 - y0 >= 2 * RB for x0, y0, x1, y1 in BLOCKS), "섬이 모퉁이 반경보다 작음"
    assert ALLEY[1] + BAY[2] <= BLOCKS[2][3] and RAMP[0] + 2 * RAMP[1] + RAMP[2] <= XS[2] - R, "주차장·경사로가 칸을 넘음"
    road, land, lw = "#3a3a3a", "#1b1b1b", 2.5
    fig, ax = plt.subplots(figsize=(17, 11.6))
    ax.add_patch(Rectangle((0, 0), W, H, fc=land, ec="k"))
    rrect(ax, M, M, W - M, H - M, RO, fc=road, ec="white", lw=lw)
    for x0, y0, x1, y1 in BLOCKS:
        rrect(ax, x0, y0, x1, y1, RB, fc=land, ec="white", lw=lw)
        ax.text(x1 - 3, y0 + 3, f"섬 x {x0:g}~{x1:g}, y {y0:g}~{y1:g}", color="#999", fontsize=7.5, ha="right")
    # ③ 직각주차: 통로 + 주차칸 (노랑 테두리)
    ax0, ay0, ay1, al = XS[0] + HL, *ALLEY
    ax.add_patch(Rectangle((ax0 - 1, ay0), al + 1, ay1 - ay0, fc=road, ec="none"))
    ax.add_patch(Rectangle((BAY[0], ay1 - 1), BAY[1] - BAY[0], BAY[2] + 1, fc=road, ec="none"))
    ax.plot([ax0, BAY[0], BAY[0], BAY[1], BAY[1], ax0 + al, ax0 + al, ax0], [ay1, ay1, ay1 + BAY[2], ay1 + BAY[2], ay1, ay1, ay0, ay0], color="#f2b800", lw=lw)
    ax.plot([BAY[0], BAY[1]], [ay1 + BAY[2] * .7] * 2, color="white", lw=2)
    ax.text((BAY[0] + BAY[1]) / 2, ay1 + 3, f"주차칸 {BAY[1] - BAY[0]}×{BAY[2]}", color="#f2b800", fontsize=8, ha="center")
    ax.text(ax0 + al / 2, ay0 + 4, f"③ 직각주차 통로 {al}×{ay1 - ay0} (y {ay0}~{ay1})", color="#f2b800", fontsize=8.5, ha="center")
    # ① 경사로
    rx, up, flat, hgt = RAMP
    ax.add_patch(Rectangle((rx, M), 2 * up + flat, LANE, fc="#b97a2b", alpha=.55, ec="#ffcf8a", ls="--"))
    for x in (rx + up, rx + up + flat):
        ax.plot([x, x], [M, M + LANE], color="#ffcf8a", lw=1, ls="--")
    ax.plot([rx + up + flat / 2] * 2, [M, M + LANE], color="white", lw=4)
    ax.text(rx + up + flat / 2, M + LANE + 2, f"① 경사로 x {rx}~{rx + 2 * up + flat}: 오르막 {up} · 평지 {flat} (정지선) · 내리막 {up}, 높이 {hgt}", color="#ffcf8a", fontsize=8.5, ha="center")
    # ④ 교차로: 서쪽에서 들어옴(1회차 직진), 북쪽에서 들어옴(2회차 좌회전) → 정지선·횡단보도는 그 두 곳만
    cx, cy = XS[1], YS[1]
    ax.add_patch(Rectangle((cx - 11, cy - 11), 22, 22, fc="none", ec="#f2b800", lw=1.5))
    ax.plot([cx - HL - XWALK + 2] * 2, [cy - HL, cy + HL], color="white", lw=4)
    ax.plot([cx - HL, cx + HL], [cy + HL + XWALK - 2] * 2, color="white", lw=4)
    for o in (-12, -6, 0, 6, 12):
        ax.plot([cx - HL - 16, cx - HL - 3], [cy + o] * 2, color="white", lw=3)
        ax.plot([cx + o] * 2, [cy + HL + 3, cy + HL + 16], color="white", lw=3)
    for (px, py), t in (((cx + HL + 7, cy - HL - 7), "신호등 A\n(동쪽으로 가는 차)"), ((cx - HL - 7, cy - HL - 7), "신호등 B\n(남쪽으로 가는 차)")):
        ax.plot(px, py, "s", color="#ff5252", ms=9)
        ax.text(px, py - 5, t, color="#ff9c9c", fontsize=7.5, ha="center", va="top")
    ax.text(cx + HL + 3, cy + HL + 3, f"④ 교차로 ({cx}, {cy})\n정지선 x = {cx - HL - XWALK + 2:g}, y = {cy + HL + XWALK - 2:g}", color="white", fontsize=8.5)
    # 출발선 · 도착선 · ⑤ 가속
    ax.plot([START_X] * 2, [M, M + LANE], color="white", lw=4)
    ax.text(START_X, M + LANE + 2, f"출발선 x = {START_X}", color="white", fontsize=8.5, ha="center")
    ax.plot([M, M + LANE], [FINISH_Y] * 2, color="white", lw=4)
    ax.text(M + LANE + 2, FINISH_Y, f"도착선 y = {FINISH_Y}", color="white", fontsize=8.5, va="center")
    ax.add_patch(Rectangle((ACCEL[1], H - M - LANE), ACCEL[0] - ACCEL[1], LANE, fc="#35c2ff", alpha=.25, ec="none"))
    ax.text(sum(ACCEL) / 2, YS[2] + 8, f"⑤ 가속 x {ACCEL[0]} → {ACCEL[1]}", color="#9fe3ff", fontsize=8.5, ha="center")
    ax.text(XS[2] - 3, 105, "② 직선", color="white", fontsize=8.5, ha="right")
    # 진행 방향 (구간마다 화살표 하나)
    ar = dict(arrowstyle="-|>", color="#ffd54a", lw=2, mutation_scale=18)
    for (xa, ya), (xb, yb) in (((84, 20), (104, 20)), ((226, 20), (236, 20)), ((250, 40), (250, 58)), ((250, 110), (250, 130)), ((200, 160), (180, 160)),
                               ((84, 160), (64, 160)), ((20, 140), (20, 126)), ((20, 70), (20, 60)), ((50, 76), (70, 76)), ((180, 76), (200, 76)),
                               ((124, 140), (124, 124)), ((124, 56), (124, 42)), ((42, 107), (56, 107))):
        ax.annotate("", (xb, yb), (xa, ya), arrowprops=ar)
    for i in (1, 2):                                                                                 # 폼보드 이음매
        ax.plot([i * BW] * 2, [0, H], color="#35c2ff", lw=.8, ls=":")
        ax.plot([0, W], [i * BH] * 2, color="#35c2ff", lw=.8, ls=":")
    for j in range(3):
        for i in range(3):
            ax.text(i * BW + BW - 3, j * BH + BH - 2, f"판 {j * 3 + i + 1}", color="#35c2ff", fontsize=9, ha="right", va="top")
    for x in XS:
        ax.text(x, -4, f"길 중심 x = {x}", fontsize=9, ha="center", va="top")
    for y in YS:
        ax.text(-3, y, f"y = {y}", fontsize=9, ha="right", va="center")
    ax.text(W / 2, H + 17, f"일방통행 코스 — 폼보드 60×90 9장 = {W} × {H} cm (원래 과제 ①~⑤ 유지)", fontsize=16, weight="bold", ha="center")
    ax.text(W / 2, H + 4, f"길 폭 {LANE} (차 폭 19) · 흰 테이프 2 cm · 바깥 테두리 = 가장자리에서 {M}, 모퉁이 R{RO:g} · 섬 모퉁이 R{RB:g} · 점선 = 폼보드 이음매\n"
            "주행 순서: 출발 → ①경사로 → ②오른쪽 길 북쪽으로 → ⑤위 길 가속 → 왼쪽 길 남쪽으로 → ③직각주차(후진) → 가운데 길 동쪽으로 → ④교차로 직진(신호 A)\n"
            "→ 오른쪽 길 → 위 길 → 가운데 세로길 남쪽으로 → ④교차로 좌회전(신호 B) → 오른쪽 길 → 위 길 → 왼쪽 길 → 도착", fontsize=9.5, ha="center", linespacing=1.5)
    ax.set(xlim=(-22, W + 6), ylim=(-11, H + 24), aspect="equal")
    ax.set_xticks(range(0, W + 1, 30))
    ax.set_yticks(range(0, H + 1, 30))
    ax.tick_params(labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(OUT / "코스9_도안.png", dpi=110, bbox_inches="tight")
    fig.savefig(OUT / "코스9_도안.pdf", bbox_inches="tight")
    length = sum(abs(xb - xa) + abs(yb - ya) for (xa, ya), (xb, yb) in zip(ROUTE, ROUTE[1:]))
    print("route cm (corners not rounded):", length, "blocks:", BLOCKS)


if __name__ == "__main__":
    main()
