"""Claude 가 직접 몰아 보는 자동 주행 (뇌 없음): phone_drive.Lane 으로 차선 가운데를 따라가고,
앞에 가로선이 나오면 정해 둔 순서(PLAN)대로 지나가거나 돈다. 화면 없이 돌고, 사건마다 기록·바닥 사진을 남김.

python auto_run.py http://172.21.63.72:8080 COM9 [초]
안전: 전체 시간 제한, 선을 2초 넘게 못 찾으면 멈춤, 끝나면 정지 명령. (Uno 도 0.5초 명령 없으면 스스로 멈춤)
"""
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import serial

from phone_drive import Lane, command, steer_cmd, GAIN

# 출발선에서 코스 순서대로 만나는 가로선: ① 경사로 정지선 (3초 서고 지나감) ② 오른쪽 아래 모퉁이 좌회전
# ③ 오른쪽 가운데 삼거리 좌회전 ④ 교차로 정지선 (지나감) — 여기까지 해 보고 멈춤
PLAN = ["stop3", "left", "left", "straight"]
# 왼쪽 위 모퉁이(북쪽 보고, 앞머리가 테두리 선 10cm 앞)에서 직각주차 후 세로길 북쪽 정지선까지 — 실물에서 맞춘 값
PARK = "!right0,@2.3:right~,fwd2.7,@0:right~,rev1.2,wait2,fwd1.2,@0:right~,fwd2.3,@0:right,@2.2:right"   # ~ = 주차장 안 회전은 화면으로 안 맞춤. 실물 조정: 통로 입구 2.7 늦음 → 2.3 (영상 확인), 후진 1.5 너무 깊음 → 1.2, 세로길 우회전 3.5·2.9 늦음 → 2.2
TURN_POWER, TURN_90 = 170, {"right": 0.59, "left": 0.55}   # 제자리 회전 세기, 90° 시간 [초] — 실물: 오른쪽 0.6초 = 92°, 왼쪽 0.59초 = 97°
YAW_OK, YAW_PULSE = .12, .11     # 회전 뒤 방향 맞춤: 이만큼 안이면 됨, 한 번에 조금 돌리는 시간 [초] (≈10°)
CROSS_GO = 1.8          # 교차로: 정지선에서 건너편 차로까지 곧게 갈 시간 [초] (실물 보고 조정)
JUNCTION_GO = 0.9        # 삼거리: 왼쪽 선이 사라진 걸 본 뒤 더 들어갈 시간 [초] (실물 보고 조정)
LOG = Path(__file__).parent / "auto_run"


def main(url, port="COM9", limit=120, plan=None):
    global PLAN
    if plan == "park":
        plan = PARK
    if plan is not None:
        PLAN = [x for x in plan.split(",") if x and x != "none"]
    LOG.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(url.rstrip("/") + "/video")
    assert cap.isOpened(), "카메라 영상을 못 엶"
    frame = {"img": None, "t": 0}

    def grab():
        while True:
            ok, f = cap.read()
            if ok:
                frame["img"], frame["t"] = f, time.time()
    threading.Thread(target=grab, daemon=True).start()
    uno = serial.Serial(port, 9600, timeout=0, write_timeout=1)
    time.sleep(.5)
    lane, step, lost, t0, log = Lane(), 0, 0.0, time.time(), open(LOG / "log.txt", "w", encoding="utf-8")

    def say(msg):
        line = f"{time.time() - t0:6.1f}s  {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    def snap(tag):
        f = frame["img"]
        if f is not None:
            cv2.imwrite(str(LOG / f"{time.time() - t0:05.1f}_{tag}.jpg"), f[int(f.shape[0] * .55):])   # 바닥 부분만

    def send(cmd, dur=0.05):
        end = time.time() + dur
        while time.time() < end:
            uno.write(cmd)
            time.sleep(.05)

    def yaw():
        """차가 길 방향에서 틀어진 정도: 왼쪽 선의 먼 띠 어긋남 (보정 사진 기준, 화면 반폭 단위).
        + = 차가 왼쪽으로 틀어짐 (선의 먼 쪽이 오른쪽으로 밀려 보임) → 오른쪽으로 더 돌아야 함. 선이 모자라면 None."""
        if lane.ref is None or frame["img"] is None:
            return None
        lane(frame["img"])
        mid = frame["img"].shape[1] / 2
        d = [(i, (lx - lane.ref[i][0]) / mid) for i, (lx, _) in enumerate(lane.last) if lx is not None and lane.ref[i][0] is not None]
        far = [v for i, v in d if i <= 1]                  # 먼 띠 = 소실점 쪽 → 방향(yaw) 만 반영 (가까운 띠는 좌우 위치에 더 민감)
        return float(np.mean(far)) if far else None

    def turn(side, fix=True):
        """제자리 90° 회전: 잰 시간만큼 돈 뒤, 화면에 선이 보이면 방향을 보고 조금씩 더/덜 돌려 맞춤 (최대 4번)."""
        start = time.time()
        p = TURN_POWER
        cmd = f"{-p} {p} 0\n" if side == "left" else f"{p} {-p} 0\n"
        send(cmd.encode(), TURN_90[side])
        send(command(" "), .25)
        for k in range(4 if fix else 0):                  # fix=False: 주차장 안처럼 보정 사진과 다른 곳은 화면으로 안 맞춤
            y = yaw()
            if y is None or abs(y) < YAW_OK:
                break
            fix = "right" if y > 0 else "left"            # 왼쪽으로 틀어졌으면 오른쪽으로
            say(f"방향 맞춤 {k + 1}: 틀어짐 {y:+.2f} → {'오른쪽' if fix == 'right' else '왼쪽'}으로 조금")
            send((f"{p} {-p} 0\n" if fix == "right" else f"{-p} {p} 0\n").encode(), YAW_PULSE)
            send(command(" "), .25)
        say(f"{'왼쪽' if side == 'left' else '오른쪽'} 회전 끝 ({time.time() - start:.1f}s)")

    while frame["img"] is None and time.time() - t0 < 10:
        time.sleep(.1)
    say("출발")
    snap("start")
    ignore_until = time.time() + 1.5           # 출발선 위에서 시작하므로 처음 1.5초는 가로선 무시
    if PLAN and PLAN[0].startswith("!"):        # "!left" = 지금 이미 가로선(모퉁이) 앞이니 출발하자마자 그 동작부터
        act = PLAN.pop(0)[1:]
        say(f"지금 자리에서: {act}")
        if act.rstrip("0") in ("left", "right"):   # "!right0" = 이미 모퉁이 선 바로 앞이니 더 들어가지 않고 바로 회전
            if not act.endswith("0"):
                send(command("w"), .35)
            turn(act.rstrip("0"))
        elif act == "straight":
            send(steer_cmd(0, 125), .9)
        elif act == "stop3":                    # 정지선 앞: 3초 서고, 선이 없는 교차로를 곧게 건넘
            send(command(" "), 3.0)
            send(steer_cmd(0, 125), CROSS_GO)
        ignore_until = time.time() + 1.2
    seen_left, gone, mark, offs = 0.0, 0, time.time(), 0   # mark = 시간으로 정한 동작의 기준 시각                     # 왼쪽 선을 최근에 본 시각, 가까운 띠에서 왼쪽 선이 사라진 프레임 수
    try:
        while time.time() - t0 < limit:
            err, blocked, _, pts = lane(frame["img"])
            if time.time() < ignore_until:
                blocked = False
            if step < len(PLAN) and PLAN[step][:3] in ("fwd", "rev", "wai"):   # 선 없이 시간으로 움직이기 (주차장 안): fwd2.7 · rev1.5 · wait2
                tok = PLAN[step]
                step += 1
                sec = float(tok.lstrip("fwdrevait"))
                say(f"{tok}: {'앞으로' if tok.startswith('fwd') else '뒤로' if tok.startswith('rev') else '정지'} {sec:g}초")
                snap(f"move{step}_{tok}")
                send(steer_cmd(0, 125) if tok.startswith("fwd") else steer_cmd(0, -125) if tok.startswith("rev") else command(" "), sec)
                send(command(" "), .2)
                ignore_until, mark = time.time() + 1.2, time.time()
                continue
            if step < len(PLAN) and PLAN[step].startswith("@"):            # "@2.8:right" = 출발(또는 앞 동작) 뒤 2.8초 달린 자리에서 회전 (옆으로 열린 길을 카메라가 못 볼 때)
                when, act = PLAN[step][1:].split(":")
                fix = not act.endswith("~")                    # "right~" = 화면으로 방향 맞추지 않음
                act = act.rstrip("~")
                if time.time() - mark >= float(when):
                    step += 1
                    say(f"{float(when):g}초 달린 자리 → {act}")
                    snap(f"timed{step}_{act}")
                    turn(act, fix)
                    ignore_until, mark = time.time() + 1.2, time.time()
                    continue
            near_left = any(lx is not None for lx, _ in lane.last[2:5])     # 가운데~가까운 띠의 왼쪽 선
            if near_left:
                seen_left, gone = time.time(), 0
            elif time.time() - seen_left < 1.5:
                gone += 1
            if gone >= 4 and step < len(PLAN) and PLAN[step] == "left" and time.time() > ignore_until:
                step += 1
                say(f"왼쪽으로 길이 열림 (삼거리) → 왼쪽 회전 ({step}번째 동작)")
                snap(f"junction{step}_left")
                send(steer_cmd(0, 125), JUNCTION_GO)     # 열린 길 가운데까지 더 들어감 (카메라는 차보다 앞을 봄)
                turn("left")
                ignore_until, gone, seen_left = time.time() + 1.2, 0, 0.0
                continue
            if blocked:
                send(command(" "), .3)
                if step >= len(PLAN):
                    say("계획한 가로선을 다 지남 → 멈춤")
                    snap("end")
                    break
                act = PLAN[step]
                step += 1
                say(f"가로선 {step}: {act}")
                snap(f"line{step}_{act}")
                if act == "stop3":
                    send(command(" "), 3.0)
                    send(steer_cmd(0, 110), 1.0)
                elif act == "straight":
                    send(command(" "), 1.0)
                    send(steer_cmd(0, 105), .9)
                else:
                    send(command("w"), .35)        # 모퉁이 가운데까지 조금 더 들어간 뒤 회전
                    turn(act)
                ignore_until = time.time() + 1.2
                continue
            offs = offs + 1 if lane.off else 0
            if lane.off and (offs < 4 or time.time() < ignore_until + 1.5):   # 돈 직후엔 카메라가 테두리 밖을 잠깐 볼 수 있음 → 곧게 조금 더 가 보고, 4번 연속일 때만 멈춤
                send(steer_cmd(0, 115))
                continue
            if lane.off:
                say("코스 밖 (검은 판이 안 보임) → 멈춤")
                snap("off")
                break
            if err is None and time.time() < ignore_until + 1.0:   # 돈 직후·출발 직후엔 선이 카메라 옆이라 안 보일 수 있음 → 곧게 조금 나감
                send(steer_cmd(0, 115))
                continue
            if err is None:
                lost += .05
                send(command(" "))
                if lost > 2.0:
                    say("선을 2초 넘게 못 찾음 → 멈춤")
                    snap("lost")
                    break
                continue
            lost = 0.0
            send(steer_cmd(GAIN * err))
        else:
            say("시간 제한 → 멈춤")
    finally:
        send(command(" "), .3)
        uno.close()
        log.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], (sys.argv[2:3] or ["COM9"])[0], float((sys.argv[3:4] or [120])[0]), sys.argv[4] if len(sys.argv) > 4 else None)   # 4번째: 계획 (예: stop3,left 또는 none)
