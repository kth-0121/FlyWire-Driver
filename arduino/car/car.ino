// FlyDrive 자동차 Uno: 명령을 받아 바퀴 2개와 방향지시등을 움직임. 판단(뇌)은 노트북, 이 보드는 손발.
//
// 명령 = 글자 한 줄 "왼쪽 오른쪽 램프\n"   예) "150 150 0" 직진 · "-120 120 1" 제자리 좌회전 + 왼쪽 깜빡이 · "0 0 3" 정지 + 비상등
//   왼쪽·오른쪽: -255 ~ 255 (음수 = 뒤로)     램프: 0 끔, 1 왼쪽, 2 오른쪽, 3 비상등 (생략하면 그대로)
//   "t" 한 글자 = 자체 시험 (바퀴·깜빡이를 차례로 움직임)
// 명령은 두 곳에서 받음 (둘 다 9600):
//   ① ESP32-CAM: D12 ← GPIO14, D11 → 분압 저항 → GPIO15
//   ② USB: Arduino IDE 시리얼 모니터 (9600, "새 줄") — ESP32 없이 시험할 때
// 0.5초 동안 명령이 없으면 바퀴를 세움 (통신이 끊겨도 차가 혼자 달려가지 않게).
#include <SoftwareSerial.h>

const int ENA = 5, INA = 7, INB = 8;      // 왼쪽 모터 (L298N OUTA·OUTB)
const int ENB = 6, INC = 9, IND = 10;     // 오른쪽 모터 (L298N OUTC·OUTD)
const int LAMP_L = 2, LAMP_R = 3;         // 방향지시등 (각 핀에 앞·뒤 LED 2개)
SoftwareSerial cam(12, 11);               // 받는 핀 D12, 보내는 핀 D11

// ── 실물에 맞춰 고치는 값
const int DIR_L = -1, DIR_R = -1;         // "앞으로" 인데 거꾸로 도는 바퀴는 -1 (선을 바꿔 꽂는 대신). 실물 시험: 둘 다 반대였음
const float TRIM_L = 0.95, TRIM_R = 1.0;  // 직진이 한쪽으로 휘면 빠른 쪽을 0.9 처럼 줄임. 실물: TRIM_R 을 줄였더니 더 휨 → 반대로 왼쪽을 줄임
const int MIN_PWM = 60;                   // 이보다 약하면 모터가 소리만 나고 안 돎 → 0 이 아닌 명령은 최소 이만큼
const unsigned long TIMEOUT_MS = 500, BLINK_MS = 350;

int lamps = 0;
unsigned long lastCmd = 0;
char bufCam[24], bufUsb[24];
byte lenCam = 0, lenUsb = 0;

void motor(int en, int a, int b, int v) {
  v = constrain(v, -255, 255);
  digitalWrite(a, v > 0);
  digitalWrite(b, v < 0);
  analogWrite(en, v == 0 ? 0 : max(abs(v), MIN_PWM));
}

void drive(int l, int r) {
  motor(ENA, INA, INB, DIR_L * l * TRIM_L);
  motor(ENB, INC, IND, DIR_R * r * TRIM_R);
}

void selfTest() {                         // 바퀴를 바닥에서 띄우고 실행
  const char *name[] = {"왼쪽 바퀴 앞으로", "오른쪽 바퀴 앞으로", "둘 다 뒤로"};
  const int cmd[][2] = {{150, 0}, {0, 150}, {-150, -150}};
  for (int i = 0; i < 3; i++) {
    Serial.println(name[i]);
    drive(cmd[i][0], cmd[i][1]);
    delay(1000);
    drive(0, 0);
    delay(500);
  }
  Serial.println("왼쪽 깜빡이 → 오른쪽 깜빡이");
  digitalWrite(LAMP_L, HIGH); delay(700); digitalWrite(LAMP_L, LOW);
  digitalWrite(LAMP_R, HIGH); delay(700); digitalWrite(LAMP_R, LOW);
  Serial.println("시험 끝");
}

void handle(char *s) {
  if (s[0] == 't' || s[0] == 'T') { selfTest(); return; }
  int l, r, b = lamps;
  if (sscanf(s, "%d %d %d", &l, &r, &b) >= 2) {
    drive(l, r);
    lamps = b & 3;
    lastCmd = millis();
  }
}

void readLines(Stream &in, char *buf, byte &len) {
  while (in.available()) {
    char c = in.read();
    if (c == '\n' || c == '\r') {
      if (len) { buf[len] = 0; handle(buf); len = 0; }
    } else if (len < sizeof(bufCam) - 1) buf[len++] = c;
    else len = 0;                         // 너무 긴 줄(잡음)은 버림
  }
}

void setup() {
  const int outs[] = {ENA, INA, INB, ENB, INC, IND, LAMP_L, LAMP_R};
  for (int p : outs) pinMode(p, OUTPUT);
  drive(0, 0);
  Serial.begin(9600);
  cam.begin(9600);
  Serial.println("FlyDrive car: \"왼쪽 오른쪽 램프\" (-255~255, 램프 0~3) 또는 t");
}

void loop() {
  readLines(cam, bufCam, lenCam);
  readLines(Serial, bufUsb, lenUsb);
  if (millis() - lastCmd > TIMEOUT_MS) drive(0, 0);
  bool on = millis() / BLINK_MS % 2 == 0;
  digitalWrite(LAMP_L, on && (lamps & 1));
  digitalWrite(LAMP_R, on && (lamps & 2));
}
