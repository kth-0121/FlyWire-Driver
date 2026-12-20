"""키보드 + 간단한 자동 차선 주행 (뇌 없음): 휴대폰 카메라로 길 양쪽 흰 선을 찾아 그 가운데로 달림.

휴대폰(안드로이드): 'IP Webcam' 앱 → 맨 아래 '서버 시작' → 화면에 뜨는 주소 (예: http://192.168.0.23:8080)
차: arduino/car/car.ino 올린 Uno. USB(COM5) 또는 블루투스 HC-06(COM9)

python phone_drive.py http://192.168.0.23:8080 COM9     카메라 화면 + 블루투스
python phone_drive.py none COM9                          카메라 없이 키보드로만
키 (창을 한 번 클릭한 뒤):
  스페이스 = 자동 주행 켜기/끄기 (끄면 정지)
  w 앞 · s 뒤 · a 왼쪽 · d 오른쪽 = 누르고 있는 동안 직접 조종 (자동 중이어도 우선). 떼면 다시 자동
  c = 보정 (차를 길 한가운데에 똑바로 놓고 누름 → 그 화면의 선 위치를 기준으로 저장)
  q = 끝
자동 주행: 앞에 가로선(모퉁이·정지선)이 가까이 보이면 멈추고 기다림 → w(지나가기) · a/d(돌기) 를 누르고 있다가 떼면 다시 자동.
화면 왼쪽 = 카메라, 오른쪽 = 흰 선으로 본 것 (노랑 = 왼쪽 선, 하늘 = 오른쪽 선, 빨강 점 = 따라갈 가운데).
창은 tkinter (설치된 OpenCV 가 창 없는 headless 판이라 cv2.imshow 를 못 씀).
"""
import json
import sys
import threading
from pathlib import Path
import time
import tkinter as tk

import cv2
import numpy as np
import serial
from PIL import Image, ImageTk

SPEED, TURN = 150, 110                     # 직접 조종 세기 (-255~255)
AUTO_SPEED, GAIN, MAX_TURN = 125, 0.9, 0.55   # 자동: 기본 세기, 조향 비례 이득, 최대 조향 (실물 보고 조정)
KEYS = {"w": (1, 1), "s": (-1, -1), "a": (-1, 1), "d": (1, -1)}
ROI_TOP = .3                               # 화면 위 30% 아래만 봄 (먼 곳일수록 양쪽 선이 함께 보임). 가로 카메라 기준


def command(key):
    """키 → Uno 명령 줄. 모르는 키·스페이스는 정지."""
    l, r = KEYS.get(key, (0, 0))
    k = SPEED if l == r else TURN
    return f"{l * k} {r * k} 0\n".encode()


def steer_cmd(turn, base=AUTO_SPEED):
    """조향 -1(왼쪽)~1(오른쪽) → 명령. 오른쪽으로 가려면 왼쪽 바퀴를 빠르게."""
    t = float(np.clip(turn, -MAX_TURN, MAX_TURN))
    return f"{round(base * (1 + t))} {round(base * (1 - t))} 0\n".encode()


REF = Path(__file__).parent / "lane_ref.json"   # 보정 결과 (띠마다 왼쪽·오른쪽 선의 기준 x)


class Lane:
    """화면 아래쪽에서 흰 선을 찾아 차로 가운데 오차(-1 왼쪽 ~ 1 오른쪽)와 '앞에 가로선' 여부를 냄.
    보정(lane_ref.json) 이 있으면 보이는 선이 기준 위치에서 벗어난 만큼으로 오차를 냄 (렌즈 치우침·한쪽 선만 보여도 됨)."""

    def __init__(self):
        self.ref = json.loads(REF.read_text()) if REF.exists() else None
        self.width = None                  # 두 선 사이 너비 (픽셀, 띠마다), 한쪽만 보일 때 씀
        self.off = False                   # 코스(검은 판) 가 화면 아래쪽에 거의 없음 = 코스 밖

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        roi = bgr[int(h * ROI_TOP):]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        v, s = hsv[..., 2], hsv[..., 1]
        # 바닥(밝은 회색 타일)도 꽤 밝아서 밝기만으로는 테이프와 헷갈림 → 검은 판 위·가장자리의 밝은 것만 테이프로 봄
        dark = (v < 150).astype(np.uint8)
        board = cv2.dilate(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8)), np.ones((9, 9), np.uint8)) > 0
        near = slice(int(board.shape[0] * .6), None)
        self.off = ((v[near] >= 150) & (v[near] <= 203)).mean() > .75   # 가까운 쪽 60% 넘게가 바닥 밝기(검은 판·흰 테이프 사이) = 코스 밖
        if self.off:
            return None, False, np.zeros_like(board), []
        otsu, _ = cv2.threshold(v[board].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        white = ((v > np.clip(otsu, 180, 225)) & board | (v > 203)) & (s < 60)   # 판 위의 밝은 것 + 아주 밝은 것(가까이 굵게 보이는 정지선) = 흰 테이프
        # ponytail: 바닥 타일(밝기 ~180~200) 과 테이프(~215~235) 를 밝기로 가름 — 조명이 바뀌면 203 을 조정
        white = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0   # 판 표면 반짝임 점 제거
        bands = np.array_split(white, 6)                      # 위(먼 곳) → 아래(가까운 곳)
        if self.width is None:
            self.width = [w * .8] * len(bands)
        errs, wts, pts, self.last = [], [], [], []
        blocked = any(((b_.mean(axis=0) > .12).mean() > .45) for b_ in bands[3:])   # 가장 가까운 띠 둘 중 하나라도 흰 것이 화면 너비 60% 넘게 = 앞에 가로선
        y0 = 0
        for i, b in enumerate(bands):
            cols = np.flatnonzero(b.mean(axis=0) > .15)
            mid = w / 2
            if len(cols) > w * .5:                            # 이 띠는 가로선(정지선·모퉁이)이 가로지름 → 선 위치로 안 씀
                cols = cols[:0]
            left = cols[cols < mid - w * .25]                 # 가운데 50% 는 무시 (직진 화살표 같은 노면 표시)
            right = cols[cols > mid + w * .25]
            lx = left.max() if len(left) else None
            rx = right.min() if len(right) else None
            if lx is not None and rx is not None:
                self.width[i] = .8 * self.width[i] + .2 * (rx - lx)
                c = (lx + rx) / 2
            elif lx is not None:
                c = lx + self.width[i] / 2
            elif rx is not None:
                c = rx - self.width[i] / 2
            else:
                c = None
            yc = y0 + b.shape[0] / 2
            y0 += b.shape[0]
            self.last.append((lx, rx))
            if self.ref is not None:                          # 보정 기준: 선이 오른쪽으로 밀려 보이면 차가 왼쪽에 있음 → 오른쪽으로
                d = [(x - r) / mid for x, r in ((lx, self.ref[i][0]), (rx, self.ref[i][1])) if x is not None and r is not None]
                c = mid * (1 + float(np.mean(d))) if d else None
            if c is not None:
                errs.append((c - mid) / mid)
                wts.append(1 + i)                            # 가까운 띠일수록 무겁게
                pts.append((c, yc, lx, rx))
        err = float(np.average(errs, weights=wts)) if errs else None
        return err, blocked, white, pts


def main(url, port="COM5"):
    cam = url != "none"
    cap = cv2.VideoCapture(url.rstrip("/") + "/video") if cam else None
    assert not cam or cap.isOpened(), f"영상을 못 엶: {url} — 휴대폰 앱에서 '서버 시작' 을 눌렀는지, 같은 와이파이인지 확인"
    uno = serial.Serial(port, 9600, timeout=0, write_timeout=1)
    time.sleep(2.5 if port != "COM9" else .5)     # USB 는 포트를 열면 Uno 가 다시 시작함
    held, frame, st = {}, {"img": None}, {"auto": False, "manual_t": 0.0}
    lane = Lane()

    def grab():                                   # 카메라는 따로 읽음 (창이 멈추지 않게)
        while cam:
            ok, bgr = cap.read()
            if ok:
                frame["img"] = bgr

    if cam:
        threading.Thread(target=grab, daemon=True).start()
    root = tk.Tk()
    root.title(f"FlyDrive 주행 — {port}  (스페이스 자동 켜기/끄기 · w a s d 직접 · q 끝)")
    view = tk.Label(root, bg="#222")
    view.pack()
    status = tk.Label(root, text="", font=("Malgun Gothic", 12))
    status.pack(fill="x")

    def down(e):
        k = e.keysym.lower()
        if k == "q":
            root.destroy()
        elif k == "space":
            st["auto"] = not st["auto"] and cam
        elif k == "c" and frame["img"] is not None:          # 보정: 지금 화면의 선 위치를 기준으로 저장
            lane.ref = None
            lane(frame["img"])
            REF.write_text(json.dumps([[None if x is None else int(x) for x in p] for p in lane.last]))
            lane.ref = json.loads(REF.read_text())
            status.config(text=f"보정 저장: {lane.ref}")
        else:
            held[k] = time.time()

    def up(e):
        held.pop(e.keysym.lower(), None)

    root.bind("<KeyPress>", down)
    root.bind("<KeyRelease>", up)

    def tick():                                   # 초당 20번: 명령 보내기 + 화면 갱신
        now = time.time()
        keys = [k for k, t in held.items() if now - t < 0.6 and k in KEYS]
        bgr = frame["img"] if cam else None
        err, blocked, white, pts = (None, False, None, []) if bgr is None else lane(bgr)
        if keys:                                  # 직접 조종이 항상 우선
            cmd, msg = command(keys[-1]), "직접 조종"
            st["manual_t"] = now
        elif st["auto"]:
            if now - st["manual_t"] < 1.0:        # 방금 직접 조종했으면 1초 동안은 가로선 무시 (지나가거나 돈 직후)
                blocked = False
            if blocked:
                cmd, msg = command(" "), "앞에 가로선 → w 지나가기 · a/d 돌기 (누르고 있다가 떼면 다시 자동)"
            elif lane.off:
                cmd, msg = command(" "), "코스 밖 (검은 판이 안 보임) → 멈춤. w a s d 로 코스 안으로 옮겨 주세요"
            elif err is None:
                cmd, msg = command(" "), "선이 안 보여서 멈춤 — w a s d 로 선이 보이게 옮겨 주세요"
            else:
                cmd, msg = steer_cmd(GAIN * err), f"자동 주행 · 오차 {err:+.2f}"
        else:
            cmd, msg = command(" "), "정지 — 스페이스로 자동 주행 시작"
        try:
            uno.write(cmd)
        except serial.SerialTimeoutException:
            pass
        status.config(text=f"{msg}   [{cmd.decode().strip()}]", fg="#c0392b" if blocked and st["auto"] else "#111")
        if bgr is None:
            bgr = np.full((640, 480, 3), 40, np.uint8)
            cv2.putText(bgr, "no camera" if not cam else "waiting...", (150, 320), cv2.FONT_HERSHEY_SIMPLEX, .9, (230, 230, 230), 2)
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        side = np.zeros_like(rgb)
        if white is not None:
            y0 = int(h * ROI_TOP)
            side[y0:][white] = (230, 230, 230)
            for c, yc, lx, rx in pts:
                yy = int(y0 + yc)
                if lx is not None:
                    cv2.circle(side, (int(lx), yy), 6, (255, 200, 0), -1)
                if rx is not None:
                    cv2.circle(side, (int(rx), yy), 6, (80, 200, 255), -1)
                cv2.circle(side, (int(c), yy), 7, (255, 40, 40), -1)
            cv2.line(side, (w // 2, y0), (w // 2, h), (90, 90, 90), 1)
        both = np.hstack([rgb, side])
        img = ImageTk.PhotoImage(Image.fromarray(both).resize((both.shape[1] * 11 // 10, both.shape[0] * 11 // 10)))
        view.config(image=img)
        view.image = img
        root.after(50, tick)

    tick()
    root.focus_force()
    root.mainloop()
    uno.write(command(" "))
    uno.close()


if __name__ == "__main__":
    assert command("w") == b"150 150 0\n" and command("a") == b"-110 110 0\n" and command(" ") == command("x") == b"0 0 0\n"
    assert steer_cmd(0) == b"125 125 0\n" and steer_cmd(1) == steer_cmd(.55)
    test = np.full((640, 480, 3), 60, np.uint8)       # 검은 판 (밝기 60)
    test[400:, 40:60] = 255
    test[400:, 420:440] = 255                     # 왼쪽·오른쪽 선이 가운데에 대칭 → 오차 ≈ 0
    lt = Lane(); lt.ref = None                       # 자체 점검은 보정 없이
    e, blk, _, _ = lt(test)
    assert e is not None and abs(e) < .05 and not blk, e
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
