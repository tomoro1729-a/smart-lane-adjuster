#include <Wire.h>
#include <Arduino_LED_Matrix.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// UNO R4 WiFi 内蔵 12x8 LEDマトリクス
ArduinoLEDMatrix matrix;

// LEDマトリクス表示パターン (左矢印 / 右矢印 / OKマーク)
const uint32_t ICON_LEFT[]  = { 0x01003007, 0xFFF7FF03, 0x00100000 };
const uint32_t ICON_RIGHT[] = { 0x00800C0F, 0xFFEFFE00, 0xC0080000 };
const uint32_t ICON_OK[]    = { 0x00001802, 0x40420420, 0x24018000 };

// OLED設定 (128x64, I2C)
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
Adafruit_MPU6050 mpu;

// ピン定義
const int PIN_BTN_THROW = 2;  // 投球計測・確定ボタン
const int PIN_BTN_MODE  = 3;  // リアクティブ / ウレタン切替
const int PIN_VIB       = 5;  // 振動モーター

// レーン・ボール定数 (Pythonモデルと共通)
const float LANE_WIDTH  = 1.05f;    // [m] (板目39枚)
const float LANE_LENGTH = 18.288f;  // [m] (60 ft)
const float BOARD_WIDTH = LANE_WIDTH / 39.0f;
const float POCKET_X    = 0.585f;   // 右投げポケット目標位置 [m]
const float MU_OIL      = 0.04f;
const float MU_DRY      = 0.22f;
const float BALL_MASS   = 6.8f;
const float BALL_R      = 0.108f;
const float BALL_I      = 0.4f * BALL_MASS * BALL_R * BALL_R;
const float G_ACC       = 9.81f;

// オイル配列 (UNO R4 WiFiは32KB SRAM搭載のため余裕をもって20分割)
const int NY_COARSE = 20;
float oilProfile[NY_COARSE];

bool isReactive = true;
int throwCount  = 0;

void initOilProfile() {
  for (int i = 0; i < NY_COARSE; i++) {
    float y = (i + 0.5f) * (LANE_LENGTH / NY_COARSE);
    oilProfile[i] = 1.0f / (1.0f + expf((y - 12.2f) / 0.45f));
  }
}

float sampleOilCoarse(float y) {
  int idx = (int)(y / LANE_LENGTH * NY_COARSE);
  if (idx < 0) idx = 0;
  if (idx >= NY_COARSE) idx = NY_COARSE - 1;
  return oilProfile[idx];
}

// 1投シミュレーション (UNO R4 WiFiのFPUにより dt=0.01s でも高速実行可能)
float predictPinX(float x0, float v0, float angleDeg, float revRpm, bool updateOil) {
  float rad = angleDeg * DEG_TO_RAD;
  float x = x0, y = 0.0f;
  float vx = v0 * sinf(rad);
  float vy = v0 * cosf(rad);

  float omega = revRpm * 2.0f * PI / 60.0f;
  float wx = -omega * cosf(45.0f * DEG_TO_RAD);
  float wy = -omega * sinf(45.0f * DEG_TO_RAD);
  float B  = 0.0f;

  float alphaAbs = isReactive ? 1.5f : 0.8f;
  float alphaDep = isReactive ? 0.15f : 1.8f;
  const float dt = 0.01f;

  for (int step = 0; step < 600; step++) {
    float oil = sampleOilCoarse(y);
    float mu  = MU_DRY - (MU_DRY - MU_OIL) * oil;

    float vsx = vx - BALL_R * wy;
    float vsy = vy + BALL_R * wx;
    float vsNorm = sqrtf(vsx * vsx + vsy * vsy + 1e-6f);

    float fx = -mu * BALL_MASS * G_ACC * (vsx / vsNorm);
    float fy = -mu * BALL_MASS * G_ACC * (vsy / vsNorm);

    vx += (fx / BALL_MASS) * dt;
    vy += (fy / BALL_MASS) * dt;
    wx += (BALL_R * fy / BALL_I) * dt;
    wy += -(BALL_R * fx / BALL_I) * dt;
    x  += vx * dt;
    y  += vy * dt;

    float dB = alphaAbs * max(oil - B, 0.0f) - alphaDep * max(B - oil, 0.0f);
    B = constrain(B + dB * dt, 0.0f, 1.0f);

    if (updateOil) {
      int idx = constrain((int)(y / LANE_LENGTH * NY_COARSE), 0, NY_COARSE - 1);
      oilProfile[idx] = constrain(oilProfile[idx] - 0.015f * dB * dt, 0.0f, 1.0f);
    }

    if (y >= LANE_LENGTH || x <= 0.0f || x >= LANE_WIDTH) break;
  }
  return x;
}

void updateDisplay(float v0, float revRpm, float xPin, float boardsShift) {
  // 1. UNO R4 WiFi 内蔵LEDマトリクス更新
  if (fabsf(boardsShift) < 0.8f) {
    matrix.loadFrame(ICON_OK);
  } else if (boardsShift > 0) {
    matrix.loadFrame(ICON_LEFT);
  } else {
    matrix.loadFrame(ICON_RIGHT);
  }

  // 2. 外部OLED更新
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);

  display.print("Throw #"); display.print(throwCount);
  display.println(isReactive ? " [REACTIVE]" : " [URETHANE]");
  display.print("v0: "); display.print(v0, 1); display.print("m/s ");
  display.print("RPM: "); display.println((int)revRpm);
  display.print("PinX: "); display.print(xPin, 2); display.println(" m");

  display.println("----------------");
  display.setTextSize(2);
  if (fabsf(boardsShift) < 0.8f) {
    display.println("STAY OK!");
  } else if (boardsShift > 0) {
    display.print("LEFT +"); display.println(boardsShift, 1);
  } else {
    display.print("RIGHT "); display.println(-boardsShift, 1);
  }
  display.display();
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_BTN_THROW, INPUT_PULLUP);
  pinMode(PIN_BTN_MODE, INPUT_PULLUP);
  pinMode(PIN_VIB, OUTPUT);

  matrix.begin();
  initOilProfile();

  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println("SSD1306 init failed (LED matrix only mode)");
  }
  if (!mpu.begin()) {
    Serial.println("MPU6050 init failed");
  }

  updateDisplay(7.8f, 300.0f, POCKET_X, 0.0f);
}

void loop() {
  if (digitalRead(PIN_BTN_MODE) == LOW) {
    isReactive = !isReactive;
    delay(250);
    updateDisplay(7.8f, 300.0f, POCKET_X, 0.0f);
  }

  if (digitalRead(PIN_BTN_THROW) == LOW) {
    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    float accelMag = sqrtf(a.acceleration.x * a.acceleration.x + a.acceleration.y * a.acceleration.y);
    float v0     = constrain(6.5f + 0.12f * accelMag, 6.0f, 9.5f);
    float revRpm = constrain(220.0f + fabsf(g.gyro.x) * 40.0f, 150.0f, 500.0f);

    throwCount++;
    float xPin = predictPinX(0.72f, v0, 1.2f, revRpm, true);

    float errorX = POCKET_X - xPin;
    float boardsShift = errorX / BOARD_WIDTH;

    if (fabsf(boardsShift) >= 1.5f) {
      digitalWrite(PIN_VIB, HIGH);
      delay(150);
      digitalWrite(PIN_VIB, LOW);
    }

    updateDisplay(v0, revRpm, xPin, boardsShift);
    delay(400);
  }
}