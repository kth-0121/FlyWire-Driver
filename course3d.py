"""코스(폼보드 9장 1차로) 노면 표시를 3D 조립 모형(docs/index.html)의 '코스' 탭 데이터로 내보냄 (sim.py 치수 그대로).

python course3d.py → docs/index.html 의 /*COURSE*/ … /*END*/ 사이를 새 JSON 으로 바꿈.
단위 cm, 기준 = 전체 도안 왼쪽 아래 모서리 (blueprint.py 와 같음).
"""
import json
import re
from pathlib import Path

import numpy as np

import blueprint as bp
import sim
from sim import ACCEL_X, DIRS, ISLAND_R, OUTER_R, FINISH_Y, PARK_ALLEY, PARK_BAY, RAMP, RH, SIG_DIRS, START_X, XS, XWALK, YS

HTML = Path(__file__).parent / "docs" / "index.html"
O = np.array((bp.X0, bp.Y0))
cm = lambda v: round(float(v) * 100, 2)


def rdp(p, eps):
    """Ramer–Douglas–Peucker: 직선 구간은 양 끝점만 남김."""
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    d = b - a
    L = np.linalg.norm(d)
    dist = np.linalg.norm(p - a, axis=1) if L < 1e-9 else np.abs(d[0] * (p[:, 1] - a[1]) - d[1] * (p[:, 0] - a[0])) / L
    i = int(dist.argmax())
    if dist[i] <= eps:
        return np.array([a, b])
    return np.vstack([rdp(p[:i + 1], eps)[:-1], rdp(p[i:], eps)])


def corners(x0, y0, x1, y1, r, c):
    return [[cm(x - O[0]), cm(y - O[1]), cm(r), c] for x, y in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x1 - r, y1 - r), (x0 + r, y1 - r))]


def export():
    lines = [{"c": "w" if color == sim.WHITE else "y", "w": cm(width),
              "p": [[cm(x), cm(y)] for x, y in rdp(np.asarray(pts, float) - O, 0.0005)]}
             for pts, width, color in sim.markings()]
    arcs = corners(XS[0] - RH, YS[0] - RH, XS[2] + RH, YS[2] + RH, OUTER_R, "w") if OUTER_R else []
    for i in (0, 1):
        for j in (0, 1):
            arcs += corners(XS[i] + RH, YS[j] + RH, XS[i + 1] - RH, YS[j + 1] - RH, ISLAND_R, "w") if ISLAND_R else []
    c = np.array((XS[1], YS[1]))
    ax0, ax1, alen = PARK_ALLEY
    by0, by1, bd = PARK_BAY
    yt = YS[2] - RH
    x0, up, flat, hgt = RAMP
    pts = [("교차로 중심", *c, "노란 정차금지 22×22 (노랑 1.5cm), 빗금 5.5cm 간격")]
    for k, frm, horiz in ((SIG_DIRS[0], "동", False), (SIG_DIRS[1], "북", True)):       # 교차로에 들어오는 두 방향만
        a = np.array(DIRS[k])
        n = np.array((a[1], -a[0]))
        pts += [(f"정지선 가운데 ({frm}쪽에서 진입)", *(c - a * (RH + XWALK - .02)), f"흰 4cm × {cm(2 * RH):g}, {'가로' if horiz else '세로'}"),
                (f"횡단보도 {frm}쪽 첫 줄 (교차로 쪽 끝)", *(c - a * (RH + .02) + n * (-RH + .035)), "흰 3.5cm × 15, 7cm 간격 5줄 (교차로 반대쪽으로 15cm)"),
                (f"마름모 중심 ({frm}쪽)", *(c - a * (RH + XWALK + .10)), "10 × 6 마름모, 흰 1.2cm"),
                (f"신호등 기둥 ({frm}쪽에서 오는 차가 봄)", *(c + a * (RH + .1) - n * (RH + .1)), "높이 33, 받침 10×10, 팔 26 이 길 가운데 위로")]
    pts += [("주차 통로 왼쪽 아래", ax0, yt - alen, f"통로 {cm(ax1 - ax0):g}×{cm(alen):g} (위 길에서 남쪽으로), 노랑 2cm"),
            ("주차칸 왼쪽 아래", ax1, by0, f"칸 깊이 {cm(bd):g} × 폭 {cm(by1 - by0):g} (통로 동쪽), 노랑 2cm"),
            ("주차 확인선 아래 끝", ax1 + bd * .7, by0, f"흰 3cm × {cm(by1 - by0):g}, 세로"),
            ("경사로 판 왼쪽 아래 모서리", x0, YS[0] - RH - .02, f"판 {cm(2 * up + flat):g}×{cm(2 * RH + .04):g}, 높이 {hgt * 100:g}"),
            ("경사로 정지선 아래 끝", x0 + up + flat / 2, YS[0] - RH, f"흰 4cm × {cm(2 * RH):g}, 세로 (경사로 평지 위)"),
            ("출발선 아래 끝", START_X, YS[0] - RH, f"흰 4cm × {cm(2 * RH):g}, 세로"),
            ("직진 화살표 꼬리", 0.72, YS[0], "흰 2.5cm, 길이 20 (오른쪽으로), 머리 6×4"),
            ("도착선 왼쪽 끝", XS[0] - RH, FINISH_Y, f"흰 4cm × {cm(2 * RH):g}, 가로"),
            ("⑤ 가속 구간 시작 (서쪽으로 달림)", ACCEL_X[1], YS[2], "구간 표시만 (테이프 없음)"),
            ("⑤ 가속 구간 끝", ACCEL_X[0], YS[2], "테이프 없음")]
    return {"gx": [cm(v - O[0]) for v in bp.GX], "gy": [cm(v - O[1]) for v in bp.GY], "lines": lines, "arcs": arcs,
            "pts": [[n, cm(x - O[0]), cm(y - O[1]), memo] for n, x, y, memo in pts],
            "ramp": [cm(x0 - O[0]), cm(YS[0] - RH - .02 - O[1]), cm(up), cm(flat), cm(hgt), cm(2 * RH + .04)]}


if __name__ == "__main__":
    data = json.dumps(export(), ensure_ascii=False, separators=(",", ":"))
    s = HTML.read_text(encoding="utf-8")
    s, n = re.subn(r"/\*COURSE\*/.*?/\*END\*/", lambda _: f"/*COURSE*/{data}/*END*/", s, flags=re.S)
    assert n == 1, "docs/index.html 에 /*COURSE*/…/*END*/ 표시가 없음"
    HTML.write_text(s, encoding="utf-8", newline="\n")
    print(f"코스 데이터 {len(data) / 1000:.0f} kB → {HTML}")
