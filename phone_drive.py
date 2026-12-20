"""휴대폰 카메라 → 노트북 → Uno 연결 시험: 영상을 보면서 키보드로 차를 몰아 봄 (뇌 없음).

휴대폰(안드로이드): 'IP Webcam' 앱 → 맨 아래 '서버 시작' → 화면에 뜨는 주소 (예: http://192.168.0.23:8080)
노트북: 휴대폰과 같은 와이파이, Uno 는 USB (arduino/car/car.ino 올린 상태)

python phone_drive.py http://192.168.0.23:8080          (Uno 포트가 COM5 가 아니면 뒤에 COM7 처럼 붙임 · 블루투스 HC-06 = COM9)
python phone_drive.py none COM9                          (카메라 없이 키보드로만)
키: w 앞 · s 뒤 · a 왼쪽 · d 오른쪽 · 스페이스 정지 · q 끝.  키를 떼면 0.3초 뒤 멈춤.
왼쪽 창 = 뇌에 들어가는 크기(320×240)로 줄인 영상, 오른쪽 창 = 뇌가 차선으로 보는 칸 (흰·노랑 비율).
"""
import sys
import time

import cv2
import numpy as np
import serial

import sim
import train

SPEED, TURN = 150, 110                     # 직진·회전 세기 (-255~255). 차가 너무 빠르면 줄임
KEYS = {"w": (1, 1), "s": (-1, -1), "a": (-1, 1), "d": (1, -1)}


def command(key):
    """키 → Uno 명령 줄. 모르는 키·스페이스는 정지."""
    l, r = KEYS.get(key, (0, 0))
    k = SPEED if l == r else TURN
    return f"{l * k} {r * k} 0\n".encode()


def main(url, port="COM5"):
    cam = url != "none"                    # "none" = 카메라 없이 키보드로만 (빈 창에 키 입력)
    cap = cv2.VideoCapture(url.rstrip("/") + "/video") if cam else None
    assert not cam or cap.isOpened(), f"영상을 못 엶: {url} — 휴대폰 앱에서 '서버 시작' 을 눌렀는지, 같은 와이파이인지 확인"
    uno = serial.Serial(port, 9600, timeout=0)
    time.sleep(2.5)                        # 포트를 열면 Uno 가 다시 시작함
    key, t_key = " ", 0.0
    while True:
        ok, bgr = cap.read() if cam else (True, np.full((480, 640, 3), 40, np.uint8))
        if not ok:
            print("영상 끊김")
            break
        if not cam:
            cv2.putText(bgr, "no camera - w a s d / space / q", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
        rgb = cv2.cvtColor(cv2.resize(bgr, (sim.CAM_W, sim.CAM_H)), cv2.COLOR_BGR2RGB)
        grid = cv2.resize((train.lane_marks(rgb) * 255).astype(np.uint8), (sim.CAM_W, sim.CAM_H), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("phone 320x240 | lane grid", np.hstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cv2.cvtColor(grid, cv2.COLOR_GRAY2BGR)]))
        k = cv2.waitKey(1 if cam else 50) & 0xFF          # 카메라 없으면 초당 20번만 명령 (블루투스 9600 이 넘치지 않게)
        if k == ord("q"):
            break
        if k != 255:
            key, t_key = chr(k), time.time()
        uno.write(command(key if time.time() - t_key < 0.3 else " "))
    uno.write(command(" "))
    uno.close()


if __name__ == "__main__":
    assert command("w") == b"150 150 0\n" and command("a") == b"-110 110 0\n" and command(" ") == command("x") == b"0 0 0\n"
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
