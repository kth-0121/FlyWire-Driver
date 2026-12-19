"""폼보드 9장 1차로 코스 제작표: 테이프 한 줄마다 좌표·폭·길이 + 경사로 치수와 만드는 법 (sim.py 치수 그대로).

python course9_sheet.py → blueprint/코스9_제작표.pdf
좌표 = cm, 기준 = 판 1 (왼쪽 아래 판) 의 왼쪽 아래 모서리. x → 오른쪽 (긴 변 270), y → 위 (짧은 변 180).
테이프는 좌표 선이 테이프 폭의 가운데에 오게 붙임.
"""
from math import atan2, cos, degrees, hypot, pi, radians, sin
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Arc, Polygon, Rectangle

import sim

plt.rcParams["font.family"] = ["Malgun Gothic", "sans-serif"]
OUT = Path(__file__).parent / "blueprint" / "코스9_제작표.pdf"
A4L = (11.69, 8.27)
cm = lambda v: round(v * 100, 2)
XS, YS = [cm(v) for v in sim.XS], [cm(v) for v in sim.YS]
RH, XW = cm(sim.RH), cm(sim.XWALK)
R_OUT, R_ISL = cm(sim.OUTER_R), cm(sim.ISLAND_R)
COL = {"w": "white", "y": "#f2b800"}
NAME = {"w": "흰", "y": "노랑"}
f = lambda v: f"{v:g}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"
P = lambda p: f"({f(p[0])}, {f(p[1])})"


def board(x, y):
    """그 점이 놓인 판 번호 (1~9, 왼쪽 아래 1 → 오른쪽 위 9)."""
    return min(int(y // 60), 2) * 3 + min(int(x // 90), 2) + 1


E = []                                        # 테이프 조각: dict(id, c, w, kind, ...)


def line(i, c, w, a, b, note=""):
    E.append(dict(id=i, c=c, w=w, kind="line", a=a, b=b, L=hypot(b[0] - a[0], b[1] - a[1]), note=note))


def arc(i, c, w, ctr, r, t0, t1, note=""):
    E.append(dict(id=i, c=c, w=w, kind="arc", ctr=ctr, r=r, t0=t0, t1=t1, L=radians(t1 - t0) * r, note=note))


def poly(i, c, w, pts, note=""):
    E.append(dict(id=i, c=c, w=w, kind="poly", pts=pts, L=sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])), note=note))


def rounded(prefix, x0, y0, x1, y1, r, note, skip_top=None):
    """둥근 직사각형 테두리 → 직선 4 + 1/4 원 4 (길이 0 인 직선은 뺌). skip_top = 위 변에서 끊는 x 구간."""
    k = 1
    def nid():
        nonlocal k
        k += 1
        return f"{prefix}{k - 1}"
    if x1 - x0 > 2 * r:
        line(nid(), "w", 2, (x0 + r, y0), (x1 - r, y0), note + " 아래 변")
        if skip_top:
            if not r:
                line(nid(), "w", 2, (x0, y1), (skip_top[0], y1), note + " 위 변 (주차 통로 입구 왼쪽)")
            line(nid(), "w", 2, (skip_top[1], y1), (x1 - r, y1), note + " 위 변 (주차 통로 입구 오른쪽)")
        else:
            line(nid(), "w", 2, (x0 + r, y1), (x1 - r, y1), note + " 위 변")
    if y1 - y0 > 2 * r:
        line(nid(), "w", 2, (x0, y0 + r), (x0, y1 - r), note + " 왼쪽 변")
        line(nid(), "w", 2, (x1, y0 + r), (x1, y1 - r), note + " 오른쪽 변")
    for (cx, cy), t0 in (((x1 - r, y0 + r), -90), ((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90), ((x0 + r, y0 + r), 180)) if r else ():
        t1 = t0 + 90
        if skip_top and t0 == 90:                                   # 왼쪽 위 모서리: 주차 통로 노란 선(x = skip_top[0]) 까지만
            t0 = degrees(np.arccos((skip_top[0] - cx) / r))
            arc(nid(), "w", 2, (cx, cy), r, t0, t1, note + " 왼쪽 위 모서리 (노란 통로 선까지)")
            continue
        arc(nid(), "w", 2, (cx, cy), r, t0, t1, note + " 모서리")


def build():
    # 바깥 테두리
    rounded("A", XS[0] - RH, YS[0] - RH, XS[2] + RH, YS[2] + RH, R_OUT, "바깥 테두리")
    # 섬 4개 (B 왼쪽 아래, C 오른쪽 아래, D 왼쪽 위 = 주차장, F 오른쪽 위)
    ax0, ax1, alen = (cm(v) for v in sim.PARK_ALLEY)
    by0, by1, bd = (cm(v) for v in sim.PARK_BAY)
    for pre, i, j in (("B", 0, 0), ("C", 1, 0), ("D", 0, 1), ("F", 1, 1)):
        rounded(pre, XS[i] + RH, YS[j] + RH, XS[i + 1] - RH, YS[j + 1] - RH, R_ISL, f"섬 {pre}",
                skip_top=(ax0, ax1) if pre == "D" else None)
    # 주차장
    yt = YS[2] - RH
    poly("P1", "y", 2, [(ax1, yt), (ax1, by1), (ax1 + bd, by1), (ax1 + bd, by0), (ax1, by0), (ax1, yt - alen), (ax0, yt - alen), (ax0, yt)],
         "주차 통로 + 주차칸 테두리 (검지선)")
    xc = ax1 + bd * .7
    line("P2", "w", 3, (xc, by0), (xc, by1), "주차 확인선 (후진할 때 차 뒤끝이 넘어야 함)")
    # 교차로 (들어오는 두 방향만)
    c = np.array((XS[1], YS[1]))
    for k, tag, frm in ((sim.SIG_DIRS[0], "X", "동쪽"), (sim.SIG_DIRS[1], "Y", "북쪽")):
        a = np.array(sim.DIRS[k])
        n = np.array((a[1], -a[0]))
        s = c - a * (RH + XW - 2)
        line(f"{tag}1", "w", 4, tuple(s - n * RH), tuple(s + n * RH), f"정지선 ({frm}에서 오는 차)")
        for m, o in enumerate(np.arange(-RH + 3.5, RH, 7)):
            line(f"{tag}{m + 2}", "w", 3.5, tuple(c - a * (RH + 2) + n * o), tuple(c - a * (RH + 17) + n * o), f"횡단보도 {m + 1}번째 줄 ({frm})")
        dc = c - a * (RH + XW + 10)
        poly(f"{tag}7", "w", 1.2, [tuple(dc + a * 5), tuple(dc + n * 3), tuple(dc - a * 5), tuple(dc - n * 3), tuple(dc + a * 5)],
             f"마름모 (횡단보도 예고, {frm}) 10 × 6")
    h = 11
    poly("Z1", "y", 1.5, [tuple(c + v) for v in ((-h, -h), (h, -h), (h, h), (-h, h), (-h, -h))], "교차로 정차금지 네모 22 × 22")
    for m, o in enumerate(np.arange(-2 * h + 5.5, 2 * h, 5.5)):
        line(f"Z{m + 2}", "y", 1.5, tuple(c + (max(-h, o - h), max(-h, -o - h))), tuple(c + (min(h, o + h), min(h, h - o))), "정차금지 빗금")
    # 출발·경사로·도착
    y0, y1 = YS[0] - RH, YS[0] + RH
    sx = cm(sim.START_X)
    line("S1", "w", 4, (sx, y0), (sx, y1), "출발선")
    line("S2", "w", 2.5, (72, YS[0]), (92, YS[0]), "직진 화살표 몸통")
    line("S3", "w", 2.5, (92, YS[0]), (86, YS[0] + 4), "화살표 머리 위")
    line("S4", "w", 2.5, (92, YS[0]), (86, YS[0] - 4), "화살표 머리 아래")
    x0, up, flat, _ = (cm(v) for v in sim.RAMP)
    xr = x0 + up + flat / 2
    line("S5", "w", 4, (xr, y0), (xr, y1), "경사로 정지선 (경사로 평지 위에 붙임)")
    fy = cm(sim.FINISH_Y)
    line("S6", "w", 4, (XS[0] - RH, fy), (XS[0] + RH, fy), "도착선")


def where(e):
    if e["kind"] == "line":
        return P(e["a"]), P(e["b"]), [e["a"], e["b"]]
    if e["kind"] == "arc":
        (cx, cy), r = e["ctr"], e["r"]
        pa = (cx + r * cos(radians(e["t0"])), cy + r * sin(radians(e["t0"])))
        pb = (cx + r * cos(radians(e["t1"])), cy + r * sin(radians(e["t1"])))
        return P(pa), P(pb), [pa, pb]
    return P(e["pts"][0]), " → ".join(P(p) for p in e["pts"][1:]), e["pts"]


def overview(pdf):
    fig, ax = plt.subplots(figsize=A4L)
    fig.subplots_adjust(.04, .05, .99, .9)
    ax.add_patch(Rectangle((0, 0), 270, 180, fc="#1b1b1b", ec="k"))
    x0, up, flat, hgt = (cm(v) for v in sim.RAMP)
    ax.add_patch(Rectangle((x0, YS[0] - RH - 2), 2 * up + flat, 2 * RH + 4, fc="#8a5a2b", alpha=.6, ec="#ffcf8a", ls="--"))
    for i in (1, 2):
        ax.plot([90 * i] * 2, [0, 180], color="#35c2ff", lw=.7, ls=":")
        ax.plot([0, 270], [60 * i] * 2, color="#35c2ff", lw=.7, ls=":")
    for j in range(3):
        for i in range(3):
            ax.text(90 * i + 87, 60 * j + 3, f"판 {j * 3 + i + 1}", color="#35c2ff", fontsize=7, ha="right")
    for e in E:
        lw = max(e["w"] * 1.1, .8)
        if e["kind"] == "arc":
            (cx, cy), r = e["ctr"], e["r"]
            ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, theta1=e["t0"], theta2=e["t1"], color=COL[e["c"]], lw=lw))
            m = radians((e["t0"] + e["t1"]) / 2)
            lx, ly = cx + r * cos(m), cy + r * sin(m)
        else:
            pts = np.array(where(e)[2])
            ax.plot(pts[:, 0], pts[:, 1], color=COL[e["c"]], lw=lw, solid_capstyle="butt")
            lx, ly = pts.mean(axis=0)
        if not e["id"][0] in "XYZ" or e["id"] in ("X1", "Y1", "X7", "Y7", "Z1"):
            ax.text(lx, ly, e["id"], color="#ff7b7b", fontsize=6.5, ha="center", va="center", weight="bold")
    for k, (px, py) in enumerate(((98, 50), (150, 50))):
        ax.plot(px, py, "o", color="#ff5252", ms=6)
        ax.text(px, py - 4, f"신호등 기둥 {'AB'[k]}\n{P((px, py))}", color="#ff9c9c", fontsize=6.5, ha="center", va="top")
    ax.set(xlim=(-3, 273), ylim=(-3, 183), aspect="equal")
    ax.set_xticks(range(0, 271, 30))
    ax.set_yticks(range(0, 181, 30))
    ax.tick_params(labelsize=7)
    fig.suptitle("코스 제작표 ① 전체 배치 — 폼보드 60×90 9장 = 270 × 180 cm", fontsize=14, weight="bold", y=.975)
    fig.text(.5, .925, "좌표 기준 = 판 1 왼쪽 아래 모서리 (0, 0), 단위 cm · 빨간 글자 = 아래 표의 테이프 번호 · 갈색 = 경사로 판 · 점선 = 판 이음매\n"
             "A 바깥 테두리 · B~F 섬 테두리 · P 주차장 · X·Y 교차로 (동쪽·북쪽 진입) · Z 정차금지 · S 출발·경사로·도착", ha="center", fontsize=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def table_rows():
    rows = []
    for e in E:
        s, t, pts = where(e)
        if e["kind"] == "arc":
            how = f"원 중심 {P(e['ctr'])}, 반지름 {f(e['r'])}, {f(e['t0'])}°→{f(e['t1'])}°"
        else:
            how = "끝 " + t if e["kind"] == "line" else "→ " + t
        bd = sorted({board(*p) for p in pts} | ({board(*e["ctr"])} if e["kind"] == "arc" and False else set()))
        rows.append((e["id"], f"{NAME[e['c']]} 선 너비 {f(e['w'])}cm", {"line": "직선", "arc": "곡선", "poly": "꺾은선"}[e["kind"]],
                     "시작 " + s, how, f"{e['L']:.1f}", ",".join(map(str, bd)), e["note"]))
    return rows


def totals():
    tot = {}
    for e in E:
        tot[(e["c"], e["w"])] = tot.get((e["c"], e["w"]), 0) + e["L"]
    return [(f"{NAME[c]} 선 너비 {f(w)} cm", f"{L / 100:.2f} m → {L * 1.2 / 100:.1f} m") for (c, w), L in sorted(tot.items(), key=lambda t: (t[0][0], -t[0][1]))]


def tables(pdf):
    rows = table_rows()
    per = 24
    pages = [rows[i:i + per] for i in range(0, len(rows), per)]
    head = ("번호", "테이프", "모양", "시작점", "끝점 / 원", "길이", "판", "설명")
    xs = (.01, .055, .115, .16, .29, .62, .67, .71)
    for n, pg in enumerate(pages):
        fig = plt.figure(figsize=A4L)
        fig.text(.5, .965, f"코스 제작표 ② 테이프 목록 ({n + 1}/{len(pages)}) — 좌표 (x, y) cm, 좌표 = 선 너비의 가운데", ha="center", fontsize=12, weight="bold")
        y = .92
        for x, h in zip(xs, head):
            fig.text(x, y, h, fontsize=8.5, weight="bold")
        for r in pg:
            y -= .036
            fig.add_artist(plt.Line2D([.01, .99], [y - .011, y - .011], color="#ddd", lw=.5))
            for x, v in zip(xs, r):
                fig.text(x, y, v, fontsize=7.6 if x != .29 else 7.2)
        pdf.savefig(fig)
        plt.close(fig)
    fig = plt.figure(figsize=A4L)
    fig.text(.5, .95, "코스 제작표 ③ 테이프 합계와 붙이는 요령", ha="center", fontsize=13, weight="bold")
    y = .88
    fig.text(.06, y, "테이프 종류", weight="bold", fontsize=10)
    fig.text(.3, y, "필요 길이 (여유 20% 포함)", weight="bold", fontsize=10)
    for a, b in totals():
        y -= .045
        fig.text(.06, y, a, fontsize=10)
        fig.text(.3, y, b, fontsize=10)
    y -= .07
    for t in TIPS:
        fig.text(.06, y, t, fontsize=8.8)
        y -= .036
    pdf.savefig(fig)
    plt.close(fig)


TIPS = (
        "1. 보드롱 (BO-060 60×90cm 3T) 9장을 자르지 않고 판 번호대로 놓음 (판 1 = 왼쪽 아래, 긴 변 90 이 가로). 뒷면 이음매를 박스테이프로 붙이고 틈 없이 밀착.",
        "2. 판 1 왼쪽 아래 모서리가 (0, 0). 줄자는 판 가장자리를 따라 대고, 직각자로 수직선을 내려 점을 찍음.",
        "3. 직선: 시작점·끝점에 연필로 점 → 실을 팽팽하게 대거나 긴 자로 선을 긋고, 테이프 가운데를 선에 맞춰 붙임.",
        "4. 곡선 없음: 모든 모서리는 두 직선이 직각으로 만남. 한 변을 모서리 끝까지 붙이고, 다른 변을 그 위에 겹쳐 붙임.",
        "   직각은 직각자 (또는 A4 종이 모서리) 로 확인. 모서리가 어긋나거나 틈이 있으면 차 카메라가 선이 끊긴 것으로 봄.",
        "5. 꺾은선 (주차장·마름모·네모): 꼭짓점을 모두 찍고 점끼리 직선으로 이음. 꼭짓점에서 테이프를 끊고 새로 붙이면 모서리가 깔끔.",
        "6. 횡단보도·빗금·정지선은 굵은 테이프 (3.5·4 cm) 가 없으면 2 cm 를 두 줄 나란히 붙여도 됨 (차 카메라는 흰 면적으로 봄).",
        "7. 섬 D 위 변: x 45~85 는 주차 통로 입구라 흰 선을 붙이지 않음. 노란 통로 선 P1 이 여기서 위 길과 이어짐.",
        "   주차칸 오른쪽 노란 선 (x 107) 과 섬 D 오른쪽 흰 선 (x 108) 은 거의 겹침 → 노랑을 먼저, 흰색을 바로 옆에 붙임.",
        "8. 경사로 (갈색) 자리의 선 (A1 바깥 아래 변, C1 섬 C 아래 변과 C6 모서리 끝부분, S5 정지선) 은 경사로를 놓은 뒤 경사로 윗면 위에 붙임.",
        "9. 신호등 기둥 A (98, 50) · B (150, 50) 은 섬 위. 팔 26 cm 가 교차로 쪽 길 가운데 위로 오게 돌림.",
    "10. 바닥에 흰 종이·반사되는 물건이 남지 않게 (차 카메라가 흰 선으로 봄). 형광등 반사가 심하면 판을 살짝 무광으로 (검정 무광 스프레이).",
)


def ramp(pdf, t=0.3):                                          # t = 보드롱 두께 (주문: 3T = 0.3 cm)
    x0, up, flat, hgt = (cm(v) for v in sim.RAMP)
    W = 2 * RH + 4
    slope, ang = hgt / up, degrees(atan2(hgt, up))
    sl = hypot(up, hgt)
    d0 = (t / cos(radians(ang))) / slope                       # 갈빗대가 시작하는 곳 (판 아랫면이 바닥에서 t 만큼 뜨는 지점)
    rib = [(d0, 0), (up, hgt - t), (up + flat, hgt - t), (2 * up + flat - d0, 0)]
    fig = plt.figure(figsize=A4L)
    fig.text(.5, .965, f"코스 제작표 ④ 경사로 — 길이 {f(2 * up + flat)} × 폭 {f(W)} cm, 높이 {f(hgt)} cm (경사 {slope * 100:.0f}% = {ang:.1f}°)",
             ha="center", fontsize=13, weight="bold")
    a1 = fig.add_axes([.05, .58, .9, .32])                    # 옆에서 본 모습
    L = 2 * up + flat
    a1.add_patch(Polygon([(0, 0), (up, hgt), (up + flat, hgt), (L, 0)], fc="#c8a27a", ec="k", lw=1))
    a1.add_patch(Polygon(rib, fc="#6b4a2b", ec="k", lw=.8, alpha=.8))
    a1.plot([0, L + 6], [0, 0], color="k", lw=1.5)
    for xa, xb, yy, s in ((0, up, -1.6, f"오르막 {f(up)}"), (up, up + flat, -1.6, f"평지 {f(flat)}"), (up + flat, L, -1.6, f"내리막 {f(up)}"), (0, L, -3.6, f"전체 {f(L)}")):
        a1.annotate("", (xb, yy), (xa, yy), arrowprops=dict(arrowstyle="<->", lw=.8))
        a1.text((xa + xb) / 2, yy - .4, s, ha="center", va="top", fontsize=8)
    a1.annotate("", (L + 3, hgt), (L + 3, 0), arrowprops=dict(arrowstyle="<->", lw=.8))
    a1.text(L + 3.6, hgt / 2, f"높이 {f(hgt)}", va="center", fontsize=8)
    a1.plot([up + flat / 2] * 2, [hgt, hgt + .5], color="white", lw=4)
    a1.text(up + flat / 2, hgt + .8, "정지선 S5 (평지 가운데)", ha="center", fontsize=8)
    a1.text(up / 2, hgt * .8, "← 차는 이쪽에서 올라옴\n(코스 x 143 쪽)", fontsize=8, ha="center")
    a1.text(L / 2, 1.0, f"갈빗대 (진한 갈색, 보드롱 {f(t * 10)}T 기준)", ha="center", fontsize=8, color="white")
    a1.set(xlim=(-4, L + 12), ylim=(-5.5, hgt + 2.5), aspect=4)
    a1.axis("off")
    a1.text(-4, hgt + 2.2, "옆에서 본 모습 (높이 방향 4배 과장)", fontsize=9, weight="bold")
    a2 = fig.add_axes([.05, .07, .42, .45])                   # 위에서 본 모습
    for k, (xa, xb, name) in enumerate(((0, up, f"오르막 판\n{sl:.1f} × {f(W)}"), (up, up + flat, f"평지 판\n{f(flat)} × {f(W)}"), (up + flat, L, f"내리막 판\n{sl:.1f} × {f(W)}"))):
        a2.add_patch(Rectangle((xa, 0), xb - xa, W, fc="#2b2b2b", ec="k"))
        a2.text((xa + xb) / 2, W / 2, name, color="white", ha="center", va="center", fontsize=8)
    for yy in np.linspace(.25, W - .25, 4):
        a2.plot([d0, L - d0], [yy] * 2, color="#c8a27a", lw=2.5, ls="--")
    for yy, s in ((2, "A 테두리 흰 선 (y 4)"), (W - 2, "섬 C 아래 선 C1 (y 36)")):
        a2.plot([0, L], [yy, yy], color="white", lw=2)
        a2.text(L + 1, yy, s, fontsize=7, va="center")
    a2.plot([up + flat / 2] * 2, [2, W - 2], color="white", lw=4)
    a2.set(xlim=(-2, L + 26), ylim=(-6, W + 4), aspect="equal")
    a2.axis("off")
    a2.text(-2, W + 2.5, "위에서 본 모습 (점선 = 아래 갈빗대 4개 자리)", fontsize=9, weight="bold")
    a2.text(-2, -3, f"코스 위 자리: 왼쪽 아래 모서리 ({f(x0)}, {f(YS[0] - RH - 2)}) → 오른쪽 위 ({f(x0 + L)}, {f(YS[0] + RH + 2)})", fontsize=8)
    steps = (
        "재료: 검정 보드롱 3T 1장 (윗판 3장 + 갈빗대 4개가 60×90 한 장에서 나옴), 우드락 본드 또는 저온 글루건, 커터칼, 쇠자, 양면테이프",
        f"주문한 보드롱 BO-060 은 두께 {f(t * 10)} mm (3T). 아래 치수는 이 두께 기준 — 다른 두께면 갈빗대 높이 = {f(hgt)} − 두께.",
        "",
        "1. 윗판 3장 (폭은 모두 36 cm):",
        f"   오르막 {sl:.1f} cm · 평지 {f(flat)} cm · 내리막 {sl:.1f} cm (경사면은 밑변 {f(up)} 보다 조금 김)",
        f"2. 갈빗대 4개 (사다리꼴, 폼보드를 세워 씀): 밑변 {f(L - 2 * d0)} · 윗변 {f(flat)} · 높이 {f(hgt - t)}",
        f"   밑변 양 끝에서 {f(up - d0)} cm 안쪽부터 높이 {f(hgt - t)} — 꼭짓점 4개: "
        + ", ".join(f"({f(x - d0)}, {f(y)})" for x, y in rib),
        f"3. 갈빗대를 폭 36 cm 안에 4개 세움: 양 끝 2개는 가장자리에, 가운데 2개는 약 11 cm 간격.",
        f"   갈빗대 밑변 끝은 경사로 양 끝에서 {f(d0)} cm 안쪽 (그 앞은 윗판이 바닥에 바로 닿음).",
        "4. 평지 판을 갈빗대 윗변에 본드로 붙이고, 오르막·내리막 판을 비스듬히 붙임. 판끼리 만나는 모서리는 칼로 살짝 비스듬히 깎아 틈 없이.",
        "5. 경사로 양 끝 (바닥에 닿는 끝) 은 칼·사포로 얇게 깎아 턱을 없앰 — 뒤 볼캐스터 (지름 2.4 cm) 가 걸리지 않게.",
        "6. 이음매 위를 검정 테이프로 덮고, 경사로를 코스 자리에 놓아 바닥에 양면테이프로 고정 (차가 밀면 미끄러짐).",
        "7. 경사로 위에 흰 선 3개: 바깥 테두리 (y 4) · 섬 아래 선 (y 36) 을 경사로 위로 이어 붙이고, 정지선 S5 를 평지 가운데 (x 181) 에.",
        "",
        "확인: 차를 올려 평지에서 3초 멈췄다가 출발 — 뒤로 5 cm 넘게 밀리면 감점. 바퀴가 미끄러지면 윗판에 무광 스프레이.",
        f"이 경사로는 코스 판 2·3 경계 (x 180) 를 걸쳐 놓임 — 판 이음매가 벌어지지 않게 밑판끼리 먼저 단단히 붙일 것.",
    )
    pdf.savefig(fig)
    plt.close(fig)
    fig = plt.figure(figsize=A4L)                              # 만드는 법은 따로 한 쪽
    fig.text(.5, .955, "코스 제작표 ⑤ 경사로 만드는 법", ha="center", fontsize=13, weight="bold")
    y = .89
    for s in steps:
        fig.text(.06, y, s, fontsize=9.2)
        y -= .046
    pdf.savefig(fig)
    plt.close(fig)


def drawing_shapes():
    """도형 목록 [이름, 종류, x0, y0, x1, y1, 설명] (cm) + 네 변의 치수 사슬. 종류: rect · line(가는 사각형) · dia(마름모) · pole · arrow."""
    r1 = lambda v: round(float(v), 2)
    x0b, x1b, y0b, y1b = XS[0] - RH, XS[2] + RH, YS[0] - RH, YS[2] + RH
    isl = {n: (XS[i] + RH, YS[j] + RH, XS[i + 1] - RH, YS[j + 1] - RH) for n, i, j in (("B", 0, 0), ("C", 1, 0), ("D", 0, 1), ("F", 1, 1))}
    ax0, ax1, alen = (cm(v) for v in sim.PARK_ALLEY)
    by0, by1, bd = (cm(v) for v in sim.PARK_BAY)
    yt = YS[2] - RH
    x0, up, flat, hgt = (cm(v) for v in sim.RAMP)
    cx, cy = XS[1], YS[1]
    S = [["바깥 테두리", "rect", x0b, y0b, x1b, y1b, "흰 선 (선 너비 2cm), 길은 이 안쪽"]]
    S += [[f"섬 {n}", "rect", *b, "흰 선 사각형 (선 너비 2cm, 안쪽은 길 아님)"] for n, b in isl.items()]
    S += [["주차 통로", "rect", ax0, yt - alen, ax1, yt, "노랑 선 (선 너비 2cm), 위쪽은 열림"],
          ["주차칸", "rect", ax1, by0, ax1 + bd, by1, "노랑 선 (선 너비 2cm), 왼쪽은 열림"],
          ["주차 확인선", "line", ax1 + bd * .7 - 1.5, by0, ax1 + bd * .7 + 1.5, by1, "흰 선 너비 3cm"],
          ["경사로", "rect", x0, YS[0] - RH - 2, x0 + 2 * up + flat, YS[0] + RH + 2, f"높이 {f(hgt)}: 오르막 {f(up)} · 평지 {f(flat)} · 내리막 {f(up)}"],
          ["경사로 정지선", "line", x0 + up + flat / 2 - 2, y0b, x0 + up + flat / 2 + 2, YS[0] + RH, "흰 선 너비 4cm (경사로 평지 위)"],
          ["정차금지", "rect", cx - 11, cy - 11, cx + 11, cy + 11, "노랑 선 너비 1.5cm 사각형 + 빗금 7줄 (5.5 간격)"]]
    stripes = np.arange(-RH + 3.5, RH, 7)
    S += [["횡단보도 (동)", "rect", cx + RH + 2, cy + stripes[0] - 1.75, cx + RH + 17, cy + stripes[-1] + 1.75, "흰 줄 5개: 길이 15 · 선 너비 3.5cm · 간격 7"],
          ["횡단보도 (북)", "rect", cx - stripes[-1] - 1.75, cy + RH + 2, cx - stripes[0] + 1.75, cy + RH + 17, "흰 줄 5개: 길이 15 · 선 너비 3.5cm · 간격 7"],
          ["정지선 (동)", "line", cx + RH + XW - 4, cy - RH, cx + RH + XW, cy + RH, "흰 선 너비 4cm"],
          ["정지선 (북)", "line", cx - RH, cy + RH + XW - 4, cx + RH, cy + RH + XW, "흰 선 너비 4cm"],
          ["마름모 (동)", "dia", cx + RH + XW + 5, cy - 3, cx + RH + XW + 15, cy + 3, "흰 선 너비 1.2cm"],
          ["마름모 (북)", "dia", cx - 3, cy + RH + XW + 5, cx + 3, cy + RH + XW + 15, "흰 선 너비 1.2cm"],
          ["출발선", "line", cm(sim.START_X) - 2, y0b, cm(sim.START_X) + 2, YS[0] + RH, "흰 선 너비 4cm"],
          ["도착선", "line", x0b, cm(sim.FINISH_Y) - 2, XS[0] + RH, cm(sim.FINISH_Y) + 2, "흰 선 너비 4cm"],
          ["직진 화살표", "arrow", 72, YS[0] - 4, 92, YS[0] + 4, "흰 선 너비 2.5cm, 길이 20, 머리 6 × 8"],
          ["신호등 기둥 A", "pole", 97, 49, 99, 51, "동쪽에서 오는 차가 봄, 높이 33"],
          ["신호등 기둥 B", "pole", 149, 49, 151, 51, "북쪽에서 오는 차가 봄, 높이 33"]]
    S = [[n, k, *(r1(v) for v in (a, b, c, d)), memo] for n, k, a, b, c, d, memo in S]
    xs_k = sorted({0, x0b, *(v for b in isl.values() for v in (b[0], b[2])), x1b, 270})
    ys_k = sorted({0, y0b, *(v for b in isl.values() for v in (b[1], b[3])), y1b, 180})
    xs_f = [ax0, ax1, ax1 + bd, cx - 11, cx + 11, x0, x0 + up, x0 + up + flat, x0 + 2 * up + flat]
    ys_f = [YS[0] - RH - 2, YS[0] + RH + 2, cm(sim.FINISH_Y), cy - 11, cy + 11, yt - alen, by0, by1]
    chains = dict(bottom=[r1(v) for v in xs_k], left=[r1(v) for v in ys_k], top=sorted({r1(v) for v in xs_f}), right=sorted({r1(v) for v in ys_f}))
    return S, chains


def board_pages():
    """판 9장 각각에 붙일 테이프 조각: [번호, 색, 너비, ax, ay, bx, by (판 왼쪽 아래 기준 cm), 길이, 메모].
    판 경계에서 자름. 판 이음매 위에 놓인 선은 아래·왼쪽 판에 넣음 (테이프 반은 이웃 판에 걸침)."""
    def clip(a, b, x0, y0, x1, y1):                                   # Liang–Barsky
        (ax, ay), (bx, by) = a, b
        dx, dy, t0, t1 = bx - ax, by - ay, 0.0, 1.0
        for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
            if abs(p) < 1e-9:
                if q < -1e-9:
                    return None
            else:
                r = q / p
                if p < 0:
                    t0 = max(t0, r)
                else:
                    t1 = min(t1, r)
        return None if t0 > t1 - 1e-9 else ((ax + t0 * dx, ay + t0 * dy), (ax + t1 * dx, ay + t1 * dy))
    x0r, up, flat, _ = (cm(v) for v in sim.RAMP)
    ramp_box = (x0r, YS[0] - RH - 2, x0r + 2 * up + flat, YS[0] + RH + 2)
    pages = []
    for j in range(3):
        for i in range(3):
            bx0, by0, bx1, by1 = 90 * i, 60 * j, 90 * i + 90, 60 * j + 60
            pcs = []
            for e in E:
                segs = [(e["a"], e["b"])] if e["kind"] == "line" else list(zip(e["pts"], e["pts"][1:]))
                for a, b in segs:
                    c = clip(a, b, bx0, by0, bx1, by1)
                    if not c:
                        continue
                    (ax, ay), (bx, by) = c
                    L = hypot(bx - ax, by - ay)
                    if L < .5:
                        continue
                    on_low = (abs(ay - by0) < 1e-6 and abs(by - by0) < 1e-6 and by0 > 0) or (abs(ax - bx0) < 1e-6 and abs(bx - bx0) < 1e-6 and bx0 > 0)
                    if on_low:                                         # 아래·왼쪽 이음매 위 선 → 아래·왼쪽 판 몫
                        continue
                    seam = (abs(ay - by1) < 1e-6 and abs(by - by1) < 1e-6 and by1 < 180) or (abs(ax - bx1) < 1e-6 and abs(bx - bx1) < 1e-6 and bx1 < 270)
                    rx0, ry0, rx1, ry1 = ramp_box
                    on_ramp = min(ax, bx) < rx1 and max(ax, bx) > rx0 and min(ay, by) < ry1 and max(ay, by) > ry0
                    memo = "이음매 위 (반은 이웃 판)" if seam else ""
                    if on_ramp:                                        # 경사로에 걸친 구간만 알려 줌 (그 부분은 경사로 윗면에 붙임)
                        lo, hi = max(min(ax, bx), rx0) - bx0, min(max(ax, bx), rx1) - bx0
                        full = lo <= min(ax, bx) - bx0 + .01 and hi >= max(ax, bx) - bx0 - .01
                        memo = (memo + " · " if memo else "") + ("경사로 위에 붙임" if full else f"왼쪽에서 {f(round(lo, 1))}~{f(round(hi, 1))} cm 는 경사로 위")
                    pcs.append([e["id"], e["c"], e["w"], round(ax - bx0, 2), round(ay - by0, 2), round(bx - bx0, 2), round(by - by0, 2), round(L, 1), memo])
            pages.append(dict(k=j * 3 + i + 1, x0=bx0, y0=by0, pieces=pcs))
    return pages


def export_html(t=0.3):
    """docs/index.html 의 /*SHEET*/ … /*ENDSHEET*/ 사이를 제작표 JSON 으로 바꿈 (3D 설명서 코스 탭 '제작표')."""
    import json
    import re
    x0, up, flat, hgt = (cm(v) for v in sim.RAMP)
    slope, ang = hgt / up, degrees(atan2(hgt, up))
    d0 = (t / cos(radians(ang))) / slope
    L = 2 * up + flat
    ramp = [("전체", f"길이 {f(L)} × 폭 {f(2 * RH + 4)} cm, 높이 {f(hgt)} cm (경사 {slope * 100:.0f}% = {ang:.1f}°)"),
            ("구성", f"오르막 {f(up)} · 평지 {f(flat)} (가운데 정지선 S5) · 내리막 {f(up)}"),
            ("놓는 자리", f"왼쪽 아래 ({f(x0)}, {f(YS[0] - RH - 2)}) → 오른쪽 위 ({f(x0 + L)}, {f(YS[0] + RH + 2)})"),
            ("윗판 3장 (폭 36)", f"오르막 {hypot(up, hgt):.1f} · 평지 {f(flat)} · 내리막 {hypot(up, hgt):.1f} cm"),
            ("갈빗대 4개", f"사다리꼴 밑변 {f(L - 2 * d0)} · 윗변 {f(flat)} · 높이 {f(hgt - t)} — 꼭짓점 (0, 0), ({f(up - d0)}, {f(hgt - t)}), "
                          f"({f(up + flat - d0)}, {f(hgt - t)}), ({f(L - 2 * d0)}, 0)"),
            ("갈빗대 자리", f"폭 36 안에 4개 (양 끝 + 가운데 약 11 cm 간격), 경사로 양 끝에서 {f(d0)} cm 안쪽부터"),
            ("보드롱 두께", f"주문한 BO-060 3T = {f(t * 10)} mm 기준. 다르면 갈빗대 높이 = {f(hgt)} − 두께")]
    steps = ["1. 윗판 3장과 갈빗대 4개를 위 치수로 자름 (칼은 새 날, 쇠자).",
             "2. 갈빗대를 세워 놓고 평지 판을 윗변에 본드로 붙인 뒤, 오르막·내리막 판을 비스듬히 붙임. 판이 만나는 모서리는 칼로 살짝 비스듬히 깎아 틈 없이.",
             "3. 바닥에 닿는 양 끝을 칼·사포로 얇게 깎아 턱을 없앰 (뒤 볼캐스터 지름 2.4 cm 가 걸리지 않게).",
             "4. 이음매를 검정 테이프로 덮고, 코스 자리에 놓아 양면테이프로 고정 (판 2·3 이음매 x 180 을 걸침).",
             "5. 경사로 윗면에 흰 선 3개: 바깥 테두리 A1 (y 4) · 섬 C 아래 선 C1 (y 36) 을 이어 붙이고, 정지선 S5 를 평지 가운데 (x 181) 에.",
             "확인: 평지에서 3초 멈췄다가 출발 — 뒤로 5 cm 넘게 밀리면 감점. 바퀴가 미끄러지면 윗판에 무광 스프레이."]
    r2 = lambda v: round(float(v), 2)
    els = []
    for e in E:
        g = dict(id=e["id"], c=e["c"], w=e["w"], k=e["kind"], L=r2(e["L"]), n=e["note"])
        if e["kind"] == "line":
            g["p"] = [[r2(v) for v in e["a"]], [r2(v) for v in e["b"]]]
        elif e["kind"] == "arc":
            g.update(o=[r2(v) for v in e["ctr"]], r=r2(e["r"]), t=[r2(e["t0"]), r2(e["t1"])])
        else:
            g["p"] = [[r2(v) for v in q] for q in e["pts"]]
        els.append(g)
    rnum = dict(x0=x0, y0=YS[0] - RH - 2, up=up, flat=flat, h=hgt, W=2 * RH + 4, t=t, d0=r2(d0), sl=r2(hypot(up, hgt)))
    shapes, chains = drawing_shapes()
    data = dict(rows=table_rows(), totals=totals(), tips=list(TIPS), ramp=ramp, steps=steps, els=els, rnum=rnum, shapes=shapes, chains=chains, pages=board_pages())
    html = Path(__file__).parent / "docs" / "index.html"
    s = html.read_text(encoding="utf-8")
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    s, n = re.subn(r"/\*SHEET\*/.*?/\*ENDSHEET\*/", lambda _: f"/*SHEET*/{js}/*ENDSHEET*/", s, flags=re.S)
    assert n == 1, "docs/index.html 에 /*SHEET*/…/*ENDSHEET*/ 표시가 없음"
    html.write_text(s, encoding="utf-8", newline="\n")


def main():
    build()
    assert len({e["id"] for e in E}) == len(E), "번호 중복"
    with PdfPages(OUT) as pdf:
        overview(pdf)
        tables(pdf)
        ramp(pdf)
    export_html()
    print(OUT, len(E), "pieces")


if __name__ == "__main__":
    main()
