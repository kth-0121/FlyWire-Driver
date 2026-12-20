"""키보드로 차를 몰며 휴대폰 카메라 화면을 봄 (뇌 없음). 연결 시험·코스 시험용.

휴대폰(안드로이드): 'IP Webcam' 앱 → 맨 아래 '서버 시작' → 화면에 뜨는 주소 (예: http://192.168.0.23:8080)
차: arduino/car/car.ino 올린 Uno. USB(COM5) 또는 블루투스 HC-06(COM9)

python phone_drive.py http://192.168.0.23:8080 COM9     카메라 화면 + 블루투스
python phone_drive.py none COM9                          카메라 없이 키보드로만
키 (창을 한 번 클릭한 뒤): w 앞 · s 뒤 · a 왼쪽 · d 오른쪽 · 스페이스 정지 · q 끝.  키를 떼면 멈춤.
화면 왼쪽 = 뇌에 들어가는 크기(320×240)로 줄인 영상, 오른쪽 = 뇌가 차선으로 보는 칸 (흰·노랑 비율).
창은 tkinter (설치된 OpenCV 가 창 없는 headless 판이라 cv2.imshow 를 못 씀).
"""
import sys
import threading
import time
import tkinter as tk

import cv2
import numpy as np
import serial
from PIL import Image, ImageTk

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
    cam = url != "none"
    cap = cv2.VideoCapture(url.rstrip("/") + "/video") if cam else None
    assert not cam or cap.isOpened(), f"영상을 못 엶: {url} — 휴대폰 앱에서 '서버 시작' 을 눌렀는지, 같은 와이파이인지 확인"
    uno = serial.Serial(port, 9600, timeout=0, write_timeout=1)
    time.sleep(2.5 if port != "COM9" else .5)     # USB 는 포트를 열면 Uno 가 다시 시작함
    held = {}                                     # 눌린 키 → 마지막으로 눌림이 들어온 시각
    frame = {"img": None}

    def grab():                                   # 카메라는 따로 읽음 (창이 멈추지 않게)
        while cam:
            ok, bgr = cap.read()
            if ok:
                frame["img"] = bgr

    if cam:
        threading.Thread(target=grab, daemon=True).start()
    root = tk.Tk()
    root.title(f"FlyDrive 키보드 주행 — {port}  (w a s d · 스페이스 정지 · q 끝)")
    view = tk.Label(root, bg="#222")
    view.pack()
    status = tk.Label(root, text="창을 클릭한 뒤 w a s d 를 누르고 있으면 움직임", font=("Malgun Gothic", 12))
    status.pack(fill="x")

    def down(e):
        k = e.keysym.lower()
        if k == "q":
            root.destroy()
            return
        held[k] = time.time()

    def up(e):
        held.pop(e.keysym.lower(), None)

    root.bind("<KeyPress>", down)
    root.bind("<KeyRelease>", up)

    def tick():                                   # 초당 20번: 명령 보내기 + 화면 갱신
        now = time.time()
        keys = [k for k, t in held.items() if now - t < 0.6 and k in KEYS]
        key = keys[-1] if keys else " "
        try:
            uno.write(command(key))
        except serial.SerialTimeoutException:
            pass
        status.config(text=f"보내는 명령: {command(key).decode().strip()}   ({'앞' if key == 'w' else '뒤' if key == 's' else '왼쪽' if key == 'a' else '오른쪽' if key == 'd' else '정지'})")
        bgr = frame["img"] if cam else None
        if bgr is None:
            bgr = np.full((240, 320, 3), 40, np.uint8)
            cv2.putText(bgr, "no camera" if not cam else "waiting...", (90, 125), cv2.FONT_HERSHEY_SIMPLEX, .8, (230, 230, 230), 2)
        rgb = cv2.cvtColor(cv2.resize(bgr, (sim.CAM_W, sim.CAM_H)), cv2.COLOR_BGR2RGB)
        grid = cv2.resize((train.lane_marks(rgb) * 255).astype(np.uint8), (sim.CAM_W, sim.CAM_H), interpolation=cv2.INTER_NEAREST)
        both = np.hstack([rgb, np.repeat(grid[..., None], 3, axis=2)])
        img = ImageTk.PhotoImage(Image.fromarray(both).resize((both.shape[1] * 2, both.shape[0] * 2)))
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
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
