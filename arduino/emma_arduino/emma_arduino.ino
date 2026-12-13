/*
 * EMMA AI Humanoid Robot - Arduino Uno R3 Firmware (Phase 8)
 *
 * Features:
 *   - Phase 6: Two-way USB serial at 115200 baud (PING, LED_ON, LED_OFF, STOP)
 *   - Phase 7: Validated multi-slot MG995 servo control with STOP detach override
 *   - Phase 8A: Configurable HC-SR04 ultrasonic distance sensor (cm, 25ms timeout)
 *   - Phase 8B: 0.96-inch 128x64 I2C OLED (SSD1306 on SDA=A4, SCL=A5) using
 *               zero-framebuffer page addressing (avoids 1KB RAM allocation on
 *               Uno R3 and updates only the changed row page)
 *
 * REQUIRED ARDUINO LIBRARIES:
 *   - Servo (built-in)
 *   - Wire (built-in)
 *
 * CRITICAL SAFETY RULES:
 *   - NEVER power MG995 servos from the Arduino 5V pin.
 *   - Use an external regulated 5-6V servo supply with common GND (SEL jumper OFF).
 *   - Verify your 0.96" SSD1306 OLED VCC voltage rating (3.3V vs 5V tolerant)
 *     and HC-SR04 5V compatibility before wiring.
 *   - Pins 0 and 1 are reserved for USB serial; A4 (18) and A5 (19) are used
 *     by I2C when the OLED is initialized.
 *
 * SENSOR SHIELD V5.0 PIN REFERENCE (configured dynamically via Python/.env):
 *   - SVG 09 : Head MG995 servo
 *   - SVG 10 : Left-hand MG995 servo
 *   - SVG 11 : Right-hand MG995 servo
 *   - D6 (S) : HC-SR04 TRIG
 *   - D7 (S) : HC-SR04 ECHO
 *   - IIC    : 0.96" I2C OLED (SDA=A4, SCL=A5, 0x3C)
 */

#include <avr/pgmspace.h>
#include <Servo.h>
#include <Wire.h>

const unsigned long SERIAL_BAUD_RATE = 115200;
const size_t EMMA_MAX_CMD_LENGTH = 80;
const size_t EMMA_MAX_SERVOS = 6;
const size_t EMMA_MAX_SERVO_ID_LEN = 16;

const unsigned long ULTRASONIC_TIMEOUT_US = 25000UL;  // 25 ms max so STOP stays responsive

const uint8_t OLED_WIDTH = 128;
const uint8_t OLED_PAGES = 8;
const uint8_t OLED_FACE_PAGES = 6; // Pages 0..5 = 128x48 animated eyes; Pages 6..7 = 128x16 status strip

enum FaceExpr : uint8_t {
  FACE_NORMAL = 0,
  FACE_HAPPY = 1,
  FACE_CURIOUS = 2,
  FACE_LISTENING = 3,
  FACE_THINKING = 4,
  FACE_ALERT = 5,
  FACE_CONFUSED = 6,
  FACE_SLEEP = 7,
  FACE_HANDS_UP = 8,
  FACE_BULLET = 9,
  FACE_CRACK = 10,
  FACE_RPS_ROCK = 11,
  FACE_RPS_PAPER = 12,
  FACE_RPS_SCISSORS = 13,
  FACE_EXERCISE = 14,
  FACE_TEA = 15,
  FACE_READING = 16,
  FACE_EATING = 17,
  FACE_PAINTING = 18,
  FACE_TV = 19,
  FACE_MUSIC = 20
};

// Compact 5x7 ASCII font (0x20..0x7E) stored in Flash (PROGMEM) so OLED text uses 0 bytes SRAM.
const uint8_t OLED_FONT_5X7[95][5] PROGMEM = {
  {0x00, 0x00, 0x00, 0x00, 0x00}, // ' '
  {0x00, 0x00, 0x5F, 0x00, 0x00}, // '!'
  {0x00, 0x07, 0x00, 0x07, 0x00}, // '"'
  {0x14, 0x7F, 0x14, 0x7F, 0x14}, // '#'
  {0x24, 0x2A, 0x7F, 0x2A, 0x12}, // '$'
  {0x23, 0x13, 0x08, 0x64, 0x62}, // '%'
  {0x36, 0x49, 0x55, 0x22, 0x50}, // '&'
  {0x00, 0x05, 0x03, 0x00, 0x00}, // '''
  {0x00, 0x1C, 0x22, 0x41, 0x00}, // '('
  {0x00, 0x41, 0x22, 0x1C, 0x00}, // ')'
  {0x08, 0x2A, 0x1C, 0x2A, 0x08}, // '*'
  {0x08, 0x08, 0x3E, 0x08, 0x08}, // '+'
  {0x00, 0x50, 0x30, 0x00, 0x00}, // ','
  {0x08, 0x08, 0x08, 0x08, 0x08}, // '-'
  {0x00, 0x60, 0x60, 0x00, 0x00}, // '.'
  {0x20, 0x10, 0x08, 0x04, 0x02}, // '/'
  {0x3E, 0x51, 0x49, 0x45, 0x3E}, // '0'
  {0x00, 0x42, 0x7F, 0x40, 0x00}, // '1'
  {0x42, 0x61, 0x51, 0x49, 0x46}, // '2'
  {0x21, 0x41, 0x45, 0x4B, 0x31}, // '3'
  {0x18, 0x14, 0x12, 0x7F, 0x10}, // '4'
  {0x27, 0x45, 0x45, 0x45, 0x39}, // '5'
  {0x3C, 0x4A, 0x49, 0x49, 0x30}, // '6'
  {0x01, 0x71, 0x09, 0x05, 0x03}, // '7'
  {0x36, 0x49, 0x49, 0x49, 0x36}, // '8'
  {0x06, 0x49, 0x49, 0x29, 0x1E}, // '9'
  {0x00, 0x36, 0x36, 0x00, 0x00}, // ':'
  {0x00, 0x56, 0x36, 0x00, 0x00}, // ';'
  {0x00, 0x08, 0x14, 0x22, 0x41}, // '<'
  {0x14, 0x14, 0x14, 0x14, 0x14}, // '='
  {0x41, 0x22, 0x14, 0x08, 0x00}, // '>'
  {0x02, 0x01, 0x51, 0x09, 0x06}, // '?'
  {0x32, 0x49, 0x79, 0x41, 0x3E}, // '@'
  {0x7E, 0x11, 0x11, 0x11, 0x7E}, // 'A'
  {0x7F, 0x49, 0x49, 0x49, 0x36}, // 'B'
  {0x3E, 0x41, 0x41, 0x41, 0x22}, // 'C'
  {0x7F, 0x41, 0x41, 0x22, 0x1C}, // 'D'
  {0x7F, 0x49, 0x49, 0x49, 0x41}, // 'E'
  {0x7F, 0x09, 0x09, 0x01, 0x01}, // 'F'
  {0x3E, 0x41, 0x41, 0x51, 0x32}, // 'G'
  {0x7F, 0x08, 0x08, 0x08, 0x7F}, // 'H'
  {0x00, 0x41, 0x7F, 0x41, 0x00}, // 'I'
  {0x20, 0x40, 0x41, 0x3F, 0x01}, // 'J'
  {0x7F, 0x08, 0x14, 0x22, 0x41}, // 'K'
  {0x7F, 0x40, 0x40, 0x40, 0x40}, // 'L'
  {0x7F, 0x02, 0x04, 0x02, 0x7F}, // 'M'
  {0x7F, 0x04, 0x08, 0x10, 0x7F}, // 'N'
  {0x3E, 0x41, 0x41, 0x41, 0x3E}, // 'O'
  {0x7F, 0x09, 0x09, 0x09, 0x06}, // 'P'
  {0x3E, 0x41, 0x51, 0x21, 0x5E}, // 'Q'
  {0x7F, 0x09, 0x19, 0x29, 0x46}, // 'R'
  {0x46, 0x49, 0x49, 0x49, 0x31}, // 'S'
  {0x01, 0x01, 0x7F, 0x01, 0x01}, // 'T'
  {0x3F, 0x40, 0x40, 0x40, 0x3F}, // 'U'
  {0x1F, 0x20, 0x40, 0x20, 0x1F}, // 'V'
  {0x7F, 0x20, 0x18, 0x20, 0x7F}, // 'W'
  {0x63, 0x14, 0x08, 0x14, 0x63}, // 'X'
  {0x03, 0x04, 0x78, 0x04, 0x03}, // 'Y'
  {0x61, 0x51, 0x49, 0x45, 0x43}, // 'Z'
  {0x00, 0x00, 0x7F, 0x41, 0x41}, // '['
  {0x02, 0x04, 0x08, 0x10, 0x20}, // '\'
  {0x41, 0x41, 0x7F, 0x00, 0x00}, // ']'
  {0x04, 0x02, 0x01, 0x02, 0x04}, // '^'
  {0x40, 0x40, 0x40, 0x40, 0x40}, // '_'
  {0x00, 0x01, 0x02, 0x04, 0x00}, // '`'
  {0x20, 0x54, 0x54, 0x54, 0x78}, // 'a'
  {0x7F, 0x48, 0x44, 0x44, 0x38}, // 'b'
  {0x38, 0x44, 0x44, 0x44, 0x20}, // 'c'
  {0x38, 0x44, 0x44, 0x48, 0x7F}, // 'd'
  {0x38, 0x54, 0x54, 0x54, 0x18}, // 'e'
  {0x08, 0x7E, 0x09, 0x01, 0x02}, // 'f'
  {0x08, 0x14, 0x54, 0x54, 0x3C}, // 'g'
  {0x7F, 0x08, 0x04, 0x04, 0x78}, // 'h'
  {0x00, 0x44, 0x7D, 0x40, 0x00}, // 'i'
  {0x20, 0x40, 0x44, 0x3D, 0x00}, // 'j'
  {0x00, 0x7F, 0x10, 0x28, 0x44}, // 'k'
  {0x00, 0x41, 0x7F, 0x40, 0x00}, // 'l'
  {0x7C, 0x04, 0x18, 0x04, 0x78}, // 'm'
  {0x7C, 0x08, 0x04, 0x04, 0x78}, // 'n'
  {0x38, 0x44, 0x44, 0x44, 0x38}, // 'o'
  {0x7C, 0x14, 0x14, 0x14, 0x08}, // 'p'
  {0x08, 0x14, 0x14, 0x18, 0x7C}, // 'q'
  {0x7C, 0x08, 0x04, 0x04, 0x08}, // 'r'
  {0x48, 0x54, 0x54, 0x54, 0x20}, // 's'
  {0x04, 0x3F, 0x44, 0x40, 0x20}, // 't'
  {0x3C, 0x40, 0x40, 0x20, 0x7C}, // 'u'
  {0x1C, 0x20, 0x40, 0x20, 0x1C}, // 'v'
  {0x3C, 0x40, 0x30, 0x40, 0x3C}, // 'w'
  {0x44, 0x28, 0x10, 0x28, 0x44}, // 'x'
  {0x0C, 0x50, 0x50, 0x50, 0x3C}, // 'y'
  {0x44, 0x64, 0x54, 0x4C, 0x44}, // 'z'
  {0x00, 0x08, 0x36, 0x41, 0x00}, // '{'
  {0x00, 0x00, 0x7F, 0x00, 0x00}, // '|'
  {0x00, 0x41, 0x36, 0x08, 0x00}, // '}'
  {0x08, 0x08, 0x2A, 0x1C, 0x08}  // '~'
};

const uint8_t SSD1306_INIT_CMDS[] PROGMEM = {
  0xAE,       // Display OFF
  0xD5, 0x80, // Display clock divide ratio
  0xA8, 0x3F, // Multiplex ratio (128x64)
  0xD3, 0x00, // Display offset = 0
  0x40,       // Start line = 0
  0x8D, 0x14, // Enable charge pump (internal VCC)
  0x20, 0x02, // Page Addressing Mode
  0xA1,       // Segment remap (standard orientation, flipped 180 deg from 0xA0/0xC0)
  0xC8,       // COM output scan remapped (standard orientation)
  0xDA, 0x12, // COM pins hardware configuration (128x64)
  0x81, 0xCF, // Contrast control
  0xD9, 0xF1, // Pre-charge period
  0xDB, 0x40, // VCOMH deselect level
  0xA4,       // Resume display from GDDRAM
  0xA6,       // Normal (non-inverted) display
  0x2E        // Deactivate scroll
};

struct ServoSlot {
  bool configured;
  bool attached;
  char id[EMMA_MAX_SERVO_ID_LEN];
  int8_t pin;
  uint8_t minAngle;
  uint8_t maxAngle;
  uint8_t currentAngle;
  Servo servo;
};

ServoSlot servoSlots[EMMA_MAX_SERVOS];

char cmdBuffer[EMMA_MAX_CMD_LENGTH];
size_t cmdIndex = 0;
bool cmdOverflow = false;
bool safeIdleState = false;

bool ultrasonicConfigured = false;
int8_t ultrasonicTrigPin = -1;
int8_t ultrasonicEchoPin = -1;

bool oledInitialized = false;
uint8_t oledI2cAddr = 0x3C;

FaceExpr currentFaceExpr = FACE_NORMAL;
int8_t faceGazeX = 0;       // -4..+4 horizontal look offset
int8_t faceGazeY = 0;       // -2..+2 vertical look offset
int8_t targetGazeX = 0;
uint8_t blinkStage = 0;     // 0=open, 1=half-closed, 2=closed
uint8_t animStep = 0;
bool faceDirty = false;
bool statusDirty = false;

unsigned long nextBlinkMs = 3200UL;
unsigned long blinkStepMs = 0UL;
unsigned long nextAnimMs = 600UL;

char oledConn[16] = "ONLINE";
char oledDist[12] = "--";
char oledWarn[18] = "CLEAR";
char oledServo[14] = "IDLE";
char oledMode[14] = "READY";

void initServoSlots() {
  for (size_t i = 0; i < EMMA_MAX_SERVOS; i++) {
    servoSlots[i].configured = false;
    servoSlots[i].attached = false;
    servoSlots[i].id[0] = '\0';
    servoSlots[i].pin = -1;
    servoSlots[i].minAngle = 45;
    servoSlots[i].maxAngle = 135;
    servoSlots[i].currentAngle = 90;
  }
}

void detachServoSlot(ServoSlot &slot) {
  if (slot.attached) {
    slot.servo.detach();
    slot.attached = false;
  }
  if (slot.pin >= 0) {
    pinMode(slot.pin, OUTPUT);
    digitalWrite(slot.pin, LOW);
  }
}

void detachAllServos() {
  for (size_t i = 0; i < EMMA_MAX_SERVOS; i++) {
    detachServoSlot(servoSlots[i]);
  }
}

bool oledSendCommands(const uint8_t *progmemCmds, uint8_t len) {
  while (len > 0) {
    uint8_t chunk = (len > 16) ? 16 : len;
    Wire.beginTransmission(oledI2cAddr);
    Wire.write((uint8_t)0x00);
    for (uint8_t i = 0; i < chunk; i++) {
      Wire.write(pgm_read_byte(progmemCmds++));
    }
    if (Wire.endTransmission() != 0) {
      return false;
    }
    len -= chunk;
  }
  return true;
}

bool oledSendSingleCommand(uint8_t cmd) {
  Wire.beginTransmission(oledI2cAddr);
  Wire.write((uint8_t)0x00);
  Wire.write(cmd);
  return (Wire.endTransmission() == 0);
}

bool oledSetPageCursor(uint8_t page, uint8_t col) {
  Wire.beginTransmission(oledI2cAddr);
  Wire.write((uint8_t)0x00);
  Wire.write((uint8_t)(0xB0 | (page & 0x07)));
  Wire.write((uint8_t)(col & 0x0F));
  Wire.write((uint8_t)(0x10 | ((col >> 4) & 0x0F)));
  return (Wire.endTransmission() == 0);
}

bool oledFillPage(uint8_t page, uint8_t fillByte) {
  if (!oledSetPageCursor(page, 0)) {
    return false;
  }
  for (uint8_t col = 0; col < OLED_WIDTH; col += 16) {
    Wire.beginTransmission(oledI2cAddr);
    Wire.write((uint8_t)0x40);
    for (uint8_t i = 0; i < 16; i++) {
      Wire.write(fillByte);
    }
    if (Wire.endTransmission() != 0) {
      return false;
    }
  }
  return true;
}

uint8_t oledNextGlyphColumn(const char *&ptr, bool inProgmem, uint8_t &colIdx, char &activeChar) {
  if (colIdx == 0) {
    activeChar = inProgmem ? (char)pgm_read_byte(ptr) : *ptr;
    if (activeChar == '\0') {
      return 0x00;
    }
    ptr++;
  }
  if (colIdx < 5) {
    uint8_t glyphIdx = (activeChar >= 0x20 && activeChar <= 0x7E)
                           ? (uint8_t)(activeChar - 0x20)
                           : (uint8_t)('?' - 0x20);
    uint8_t colByte = pgm_read_byte(&OLED_FONT_5X7[glyphIdx][colIdx]);
    colIdx++;
    return colByte;
  }
  colIdx = 0;
  return 0x00;
}

void drawOledPageRow(uint8_t page, PGM_P prefix_P, const char *valueText, bool valueInProgmem) {
  if (!oledInitialized || page >= OLED_PAGES) {
    return;
  }
  if (!oledSetPageCursor(page, 0)) {
    return;
  }

  uint8_t stage = 0; // 0 = prefix_P, 1 = valueText, 2 = zero-pad remaining cols
  const char *ptr = prefix_P;
  bool inProgmem = true;
  uint8_t charColIdx = 0;
  char activeChar = '\0';

  for (uint8_t col = 0; col < OLED_WIDTH; col += 16) {
    Wire.beginTransmission(oledI2cAddr);
    Wire.write((uint8_t)0x40);
    for (uint8_t i = 0; i < 16; i++) {
      if (stage == 0 && charColIdx == 0 && (char)pgm_read_byte(ptr) == '\0') {
        stage = 1;
        ptr = valueText;
        inProgmem = valueInProgmem;
      }
      if (stage == 1 && charColIdx == 0) {
        char nextCh = inProgmem ? (char)pgm_read_byte(ptr) : *ptr;
        if (nextCh == '\0') {
          stage = 2;
        }
      }

      uint8_t outByte = (stage < 2)
                            ? oledNextGlyphColumn(ptr, inProgmem, charColIdx, activeChar)
                            : 0x00;
      Wire.write(outByte);
    }
    if (Wire.endTransmission() != 0) {
      return;
    }
  }
}

bool isInsideRoundedBox(int16_t dx, int16_t dy, int16_t hw, int16_t hh, int16_t r) {
  int16_t adx = (dx < 0) ? -dx : dx;
  int16_t ady = (dy < 0) ? -dy : dy;
  if (adx > hw || ady > hh) {
    return false;
  }
  int16_t ix = hw - r;
  int16_t iy = hh - r;
  if (adx <= ix || ady <= iy) {
    return true;
  }
  int16_t cx = adx - ix;
  int16_t cy = ady - iy;
  return (cx * cx + cy * cy) <= (r * r);
}

bool renderSingleEyePixel(int16_t x, int16_t y, bool isLeft) {
  int16_t cx = (isLeft ? 38 : 90) + faceGazeX;
  int16_t cy = 22 + faceGazeY;
  int16_t dx = x - cx;
  int16_t dy = y - cy;

  // Non-blocking blink override (except SLEEP which already renders closed lids)
  if (currentFaceExpr != FACE_SLEEP && blinkStage > 0) {
    int16_t blinkH = (blinkStage == 1) ? 5 : 1;
    int16_t adx = (dx < 0) ? -dx : dx;
    int16_t ady = (dy < 0) ? -dy : dy;
    return (adx <= 16 && ady <= blinkH);
  }

  switch (currentFaceExpr) {
    case FACE_HAPPY: {
      int16_t bounce = (animStep & 1) ? -1 : 0;
      int16_t hdy = dy - bounce;
      if (!isInsideRoundedBox(dx, hdy, 17, 13, 8)) {
        return false;
      }
      // Carve upward smiling crescent from the bottom
      int16_t cutY = hdy - 11;
      if (cutY * cutY + dx * dx <= 16 * 16) {
        return false;
      }
      return (hdy <= 4);
    }

    case FACE_CURIOUS: {
      int16_t hw = isLeft ? 18 : 16;
      int16_t hh = isLeft ? 16 : 13;
      int16_t cdy = isLeft ? (dy + 1) : (dy - 1);
      if (!isInsideRoundedBox(dx, cdy, hw, hh, 7)) {
        return false;
      }
      // Subtle attentive inner highlight dot
      int16_t pdx = dx - (faceGazeX / 2);
      int16_t pdy = cdy + 3;
      return (pdx * pdx + pdy * pdy) > 9;
    }

    case FACE_LISTENING: {
      int16_t pulse = (animStep & 1) ? 1 : 0;
      if (!isInsideRoundedBox(dx, dy, 17, 14 + pulse, 7)) {
        return false;
      }
      int16_t ringR = 4 + pulse;
      return (dx * dx + dy * dy) > (ringR * ringR);
    }

    case FACE_THINKING: {
      if (!isInsideRoundedBox(dx, dy, 17, 10, 5)) {
        return false;
      }
      // Side glance pupil dark dot
      int16_t pdx = dx - faceGazeX;
      return (pdx * pdx + dy * dy) > 12;
    }

    case FACE_ALERT: {
      int16_t pulse = (animStep & 1) ? 1 : 0;
      if (!isInsideRoundedBox(dx, dy, 18, 16 + pulse, 5)) {
        return false;
      }
      // Angled inner brow cut for focused alert look
      int16_t innerDx = isLeft ? dx : -dx;
      if (dy < -8 && innerDx > 3 && dy < (innerDx - 14)) {
        return false;
      }
      return (dx * dx + dy * dy) > 16;
    }

    case FACE_CONFUSED: {
      int16_t hw = 16;
      int16_t hh = isLeft ? 8 : 15;
      int16_t cdy = isLeft ? (dy - 2) : (dy + 2);
      if (!isInsideRoundedBox(dx, cdy, hw, hh, 5)) {
        return false;
      }
      if (isLeft && cdy < (dx / 4 - 4)) {
        return false;
      }
      if (!isLeft && (dx * dx + cdy * cdy) <= 9) {
        return false;
      }
      return true;
    }

    case FACE_SLEEP: {
      // Gently curved resting closed eye arcs
      int16_t adx = (dx < 0) ? -dx : dx;
      if (adx <= 15) {
        int16_t curveY = 3 - (adx * adx) / 64;
        if (dy >= curveY - 1 && dy <= curveY + 2) {
          return true;
        }
      }
      // Tiny animated 'Z' in upper-right corner during sleep
      if (!isLeft) {
        int16_t zx = x - ((animStep & 1) ? 115 : 113);
        int16_t zy = y - ((animStep & 1) ? 5 : 8);
        if (zx >= 0 && zx <= 6 && zy >= 0 && zy <= 6) {
          if (zy == 0 || zy == 6 || (zx + zy == 6)) {
            return true;
          }
        }
      }
      return false;
    }

    case FACE_HANDS_UP: {
      // Surprised / squinted eyes positioned high so raised hands sit underneath (EMO style)
      int16_t hdx = x - (isLeft ? 40 : 88) - (faceGazeX / 2);
      int16_t hdy = y - 12;
      if (!isInsideRoundedBox(hdx, hdy, 15, 7, 3)) {
        return false;
      }
      int16_t slant = isLeft ? (hdx / 5) : -(hdx / 5);
      return hdy >= (-4 + slant);
    }

    case FACE_RPS_ROCK:
    case FACE_RPS_PAPER:
    case FACE_RPS_SCISSORS: {
      // Focused half-lidded upper eyes above the RPS hand icon at bottom (EMO style)
      int16_t rdx = x - (isLeft ? 40 : 88) - (faceGazeX / 2);
      int16_t rdy = y - 12;
      return isInsideRoundedBox(rdx, rdy, 16, 6, 4) && rdy >= -3;
    }

    case FACE_EXERCISE:
    case FACE_READING:
    case FACE_PAINTING:
    case FACE_TV: {
      // Upper half eyes above bottom activity prop
      int16_t lookShift = (currentFaceExpr == FACE_READING) ? ((animStep & 1) ? -3 : 3) : (faceGazeX / 2);
      int16_t adx = x - (isLeft ? 40 : 88) - lookShift;
      int16_t ady = y - 11;
      int16_t hh = (currentFaceExpr == FACE_EXERCISE) ? 5 : 6;
      return isInsideRoundedBox(adx, ady, 16, hh, 3) && ady >= -3;
    }

    case FACE_TEA:
    case FACE_EATING: {
      // Relaxed happy curved/squinted eyes above cup or bowl
      int16_t tdx = x - (isLeft ? 40 : 88);
      int16_t tdy = y - 12;
      if (currentFaceExpr == FACE_EATING) {
        return isInsideRoundedBox(tdx, tdy, 15, 2, 1);
      }
      if (!isInsideRoundedBox(tdx, tdy, 16, 6, 4)) {
        return false;
      }
      int16_t cut = tdy - 6;
      return (cut * cut + tdx * tdx) > 12 * 12 && tdy <= 2;
    }

    case FACE_MUSIC: {
      // Bouncing happy arched eyes while singing and dancing
      int16_t bobY = (animStep & 1) ? -1 : 0;
      int16_t mdx = x - (isLeft ? 40 : 88) - (faceGazeX / 2);
      int16_t mdy = y - (13 + bobY);
      if (!isInsideRoundedBox(mdx, mdy, 15, 7, 5)) {
        return false;
      }
      int16_t mcut = mdy - 6;
      return (mcut * mcut + mdx * mdx) > 11 * 11 && mdy <= 3;
    }

    case FACE_BULLET: {
      // Shocked eyes darting outward and squinting back in 3D depth as bullet zooms in
      int16_t step = (int16_t)(animStep % 6);
      int16_t dodgeOut = isLeft ? -(step * 2) : (step * 2);
      int16_t bdx = x - (isLeft ? 36 : 92) - dodgeOut;
      int16_t bdy = y - 16 + (step / 2);
      if (!isInsideRoundedBox(bdx, bdy, 13, 10, 4)) {
        return false;
      }
      return (bdx * bdx + bdy * bdy) > 9;
    }

    case FACE_CRACK: {
      // Dizzy 'X' eyes for dramatic impact gag
      int16_t adx = (dx < 0) ? -dx : dx;
      int16_t ady = (dy < 0) ? -dy : dy;
      if (adx <= 11 && ady <= 11) {
        int16_t diff = adx - ady;
        if (diff < 0) diff = -diff;
        return diff <= 2;
      }
      return false;
    }

    case FACE_NORMAL:
    default:
      return isInsideRoundedBox(dx, dy, 17, 14, 7);
  }
}

bool isBoxBorder(int16_t dx, int16_t dy, int16_t hw, int16_t hh, int16_t r) {
  return isInsideRoundedBox(dx, dy, hw, hh, r) &&
         !isInsideRoundedBox(dx, dy, hw - 1, hh - 1, (r > 1) ? (r - 1) : 0);
}

bool drawCuteHandShape(int16_t x, int16_t y, int16_t cx, int16_t baseY, uint8_t kind) {
  int16_t dx = x - cx;
  int16_t dy = y - baseY;

  if (kind == 0) {
    // HANDS_UP / PAPER open hand: outlined palm + thumb + upright oval fingers
    if (isBoxBorder(dx, dy - 7, 7, 5, 2)) {
      return true; // palm
    }
    // Thumb on inner side
    if (isBoxBorder(dx + 8, dy - 5, 2, 4, 1)) {
      return true;
    }
    // Three/four raised oval fingers above palm
    for (int8_t f = -1; f <= 1; f++) {
      int16_t fx = dx - (f * 4);
      if (isBoxBorder(fx, dy + 2, 2, 4, 1)) {
        return true;
      }
    }
    return false;
  }

  if (kind == 1) {
    // STONE / ROCK closed fist outline with folded knuckles
    if (isBoxBorder(dx, dy - 3, 9, 7, 3)) {
      return true;
    }
    // Horizontal knuckle ridge & curled thumb line inside fist
    if (dy == -4 && dx >= -7 && dx <= 7) {
      return true;
    }
    if (isBoxBorder(dx + 5, dy - 1, 3, 2, 1)) {
      return true;
    }
    return false;
  }

  // SCISSORS / PEACE V-sign: compact fist base + 2 tall oval fingers (Image 2 style)
  if (isBoxBorder(dx, dy - 5, 7, 5, 2)) {
    return true;
  }
  // Curled thumb across palm
  if (isBoxBorder(dx + 3, dy - 3, 3, 2, 1)) {
    return true;
  }
  // Two tall oval scissor fingers tilted slightly apart
  if (isBoxBorder(dx + 3, dy + 4, 2, 5, 1)) {
    return true;
  }
  if (isBoxBorder(dx - 3, dy + 4, 2, 5, 1)) {
    return true;
  }
  return false;
}

bool renderFullFaceEffectPixel(int16_t x, int16_t y) {
  if (currentFaceExpr == FACE_HANDS_UP) {
    // Two cute outlined EMO hands positioned below left & right eyes (y ~ 22..45)
    int16_t bounce = (animStep & 1) ? -1 : 0;
    return drawCuteHandShape(x, y, 39, 32 + bounce, 0) ||
           drawCuteHandShape(x, y, 89, 32 + bounce, 0);
  }

  if (currentFaceExpr == FACE_RPS_ROCK ||
      currentFaceExpr == FACE_RPS_PAPER ||
      currentFaceExpr == FACE_RPS_SCISSORS) {
    int16_t bounce = (animStep & 1) ? -2 : 0;
    uint8_t kind = (currentFaceExpr == FACE_RPS_ROCK)
                       ? 1
                       : ((currentFaceExpr == FACE_RPS_PAPER) ? 0 : 2);
    return drawCuteHandShape(x, y, 64, 33 + bounce, kind);
  }

  if (currentFaceExpr == FACE_EXERCISE) {
    // Lifting dumbbell bar gripped in hand below eyes
    int16_t liftY = (animStep & 1) ? 28 : 34;
    int16_t dx = x - 64;
    int16_t dy = y - liftY;
    // Left & right weight plates
    if (isBoxBorder(dx + 16, dy, 4, 8, 1) || isBoxBorder(dx - 16, dy, 4, 8, 1)) {
      return true;
    }
    if (isBoxBorder(dx + 11, dy, 2, 6, 1) || isBoxBorder(dx - 11, dy, 2, 6, 1)) {
      return true;
    }
    // Horizontal bar + little gripped knuckles
    if (dy >= -1 && dy <= 1 && dx >= -10 && dx <= 10) {
      return true;
    }
    if (isBoxBorder(dx, dy - 4, 5, 4, 1)) {
      return true;
    }
    return false;
  }

  if (currentFaceExpr == FACE_TEA) {
    // Steaming teacup + saucer + rising animated steam wisps
    int16_t dx = x - 64;
    int16_t dy = y - 34;
    if (isBoxBorder(dx, dy, 10, 7, 3)) {
      return true; // mug body
    }
    if (isBoxBorder(dx - 12, dy, 3, 4, 2)) {
      return true; // handle
    }
    if (dy == 8 && dx >= -14 && dx <= 14) {
      return true; // saucer
    }
    // Rising steam wisps (~) above cup
    int16_t phase = (animStep & 1) ? 1 : -1;
    if (y >= 20 && y <= 26) {
      int16_t sway = ((y / 2) & 1) ? phase : -phase;
      if (dx == (-4 + sway) || dx == (4 - sway)) {
        return true;
      }
    }
    return false;
  }

  if (currentFaceExpr == FACE_READING) {
    // Open folded newspaper/book with tiny horizontal text lines
    int16_t bob = (animStep & 1) ? -1 : 0;
    int16_t rx = x - 64;
    int16_t ry = y - (33 + bob);
    if (isBoxBorder(rx, ry, 20, 10, 1)) {
      return true;
    }
    if (rx == 0 && ry >= -9 && ry <= 9) {
      return true; // center spine fold
    }
    // Text lines inside left and right pages
    if ((ry == -5 || ry == -1 || ry == 3) &&
        ((rx >= -16 && rx <= -4) || (rx >= 4 && rx <= 16))) {
      return true;
    }
    return false;
  }

  if (currentFaceExpr == FACE_EATING) {
    // Chewing mouth curve + noodle/food bowl with steam/chopsticks
    int16_t dx = x - 64;
    int16_t chewY = (animStep & 1) ? 19 : 20;
    if (y == chewY && dx >= -7 && dx <= 7) {
      return true;
    }
    int16_t dy = y - 34;
    // Semi-rounded bowl outline
    if (dy >= -3 && dy <= 8 && isBoxBorder(dx, dy - 1, 13, 7, 5)) {
      return true;
    }
    // Chopsticks sticking up at an angle
    if (dy >= -10 && dy <= -3 && (dx == (dy + 6) || dx == (dy + 10))) {
      return true;
    }
    return false;
  }

  if (currentFaceExpr == FACE_PAINTING) {
    // Mini easel canvas on legs + bobbing paintbrush on right
    int16_t cx = x - 56;
    int16_t cy = y - 30;
    if (isBoxBorder(cx, cy, 11, 8, 1)) {
      return true; // canvas frame
    }
    if (cy >= 8 && cy <= 14 && (cx == -6 || cx == 6 || cx == 0)) {
      return true; // easel stand legs
    }
    // Animated paintbrush on the right side
    int16_t bOff = (animStep & 1) ? -2 : 1;
    int16_t bx = x - 78;
    int16_t by = y - (32 + bOff);
    if (bx >= -3 && bx <= 7 && (by == -bx || by == -bx + 1)) {
      return true;
    }
    return false;
  }

  if (currentFaceExpr == FACE_TV) {
    // Retro mini TV box with V-antenna and animated screen bars
    int16_t dx = x - 64;
    int16_t dy = y - 35;
    if (isBoxBorder(dx, dy, 14, 9, 2)) {
      return true;
    }
    // Antenna V above TV
    if (dy >= -14 && dy <= -9) {
      int16_t ady = -9 - dy;
      if (dx == -ady || dx == ady) {
        return true;
      }
    }
    // Flickering TV screen activity bars inside
    if (dy >= -4 && dy <= 4 && dx >= -9 && dx <= 9) {
      if ((animStep & 1) ? (dy == -2 || dy == 2) : (dx == -4 || dx == 4)) {
        return true;
      }
    }
    return false;
  }

  if (currentFaceExpr == FACE_BULLET) {
    // True 3D Z-depth perspective projectile zooming toward screen center (64, 23)
    static const uint8_t BULLET_RADII[6] = {2, 4, 7, 10, 14, 19};
    uint8_t step = (uint8_t)(animStep % 6);
    int16_t r = (int16_t)BULLET_RADII[step];
    int16_t rdx = x - 64;
    int16_t rdy = y - 23;
    int16_t distSq = rdx * rdx + rdy * rdy;

    // Outer 3D cylindrical bullet casing rim
    int16_t innerRim = (r > 3) ? (r - 2) : 0;
    if (distSq <= (r * r) && distSq >= (innerRim * innerRim)) {
      return true;
    }

    // 3D tapered bullet nose ring + off-center metallic highlight
    if (r >= 4) {
      int16_t noseR = r / 2;
      int16_t noseIn = (noseR > 2) ? (noseR - 2) : 0;
      if (distSq <= (noseR * noseR) && distSq >= (noseIn * noseIn)) {
        return true;
      }
      // 3D specular highlight dot offset toward upper-left of bullet tip
      int16_t hx = rdx + (r / 4);
      int16_t hy = rdy + (r / 4);
      if ((hx * hx + hy * hy) <= ((r >= 10) ? 4 : 1)) {
        return true;
      }
    }

    // Perspective warp speed rays converging toward vanishing point (64, 23)
    if (distSq > (r + 1) * (r + 1) && distSq <= (r + 14) * (r + 14)) {
      int16_t adx = (rdx < 0) ? -rdx : rdx;
      int16_t ady = (rdy < 0) ? -rdy : rdy;
      if (adx == ady * 2 || adx == ady || (step == 0 && (adx <= 1 || ady <= 1))) {
        return true;
      }
    }
    return false;
  }

  if (currentFaceExpr == FACE_MUSIC) {
    // Animated singing mouth + bouncing left/right musical eighth-notes
    uint8_t beat = animStep & 1;
    int16_t mdx = x - 64;
    int16_t mdy = y - 32;
    if (beat == 0) {
      // Open singing 'O' mouth
      int16_t rx = mdx * 10 / 7;
      int16_t dist = rx * rx + mdy * mdy;
      if (dist >= 16 && dist <= 49) {
        return true;
      }
    } else {
      // Wide happy singing D-mouth
      if (mdy >= -2 && mdy <= 5 && isInsideRoundedBox(mdx, mdy - 1, 9, 4, 3)) {
        return true;
      }
    }
    // Left eighth note bouncing around (20, 34 +/- 2)
    int16_t lny = y - (beat ? 32 : 35);
    int16_t lnx = x - 20;
    if ((lnx * lnx + (lny - 5) * (lny - 5) <= 9) ||
        (lnx >= 1 && lnx <= 2 && lny >= -6 && lny <= 5) ||
        (lny >= -6 && lny <= -5 && lnx >= 2 && lnx <= 6) ||
        (lny == -4 && lnx >= 4 && lnx <= 7)) {
      return true;
    }
    // Right double-note bouncing counter-phase around (106, 34 +/- 2)
    int16_t rny = y - (beat ? 35 : 32);
    int16_t rnx = x - 104;
    if (((rnx + 4) * (rnx + 4) + (rny - 5) * (rny - 5) <= 7) ||
        ((rnx - 4) * (rnx - 4) + (rny - 4) * (rny - 4) <= 7) ||
        (rnx >= -2 && rnx <= -1 && rny >= -5 && rny <= 5) ||
        (rnx >= 6 && rnx <= 7 && rny >= -6 && rny <= 4) ||
        (rnx >= -2 && rnx <= 7 && (rny == -6 || rny == -5))) {
      return true;
    }
    return false;
  }

  if (currentFaceExpr == FACE_CRACK) {
    // Radiating jagged glass-crack lines originating around screen center (64, 23)
    int16_t rdx = x - 64;
    int16_t rdy = y - 23;
    int16_t adx = (rdx < 0) ? -rdx : rdx;
    int16_t ady = (rdy < 0) ? -rdy : rdy;
    int16_t distSq = rdx * rdx + rdy * rdy;

    // Impact star core
    if (distSq >= 9 && distSq <= 25 && (adx == ady || adx <= 1 || ady <= 1)) {
      return true;
    }
    // Jagged fracture branches across the glass (0..127 x 0..45)
    int16_t zig = ((x / 7) & 1) ? 1 : -1;
    if (rdx != 0) {
      // Main diagonal cracks X-pattern with zigzag shatter offsets
      int16_t diag1 = (rdx * 3) / 8 + zig;
      int16_t diag2 = -(rdx * 3) / 8 - zig;
      if (rdy == diag1 || rdy == diag2) {
        return true;
      }
      // Secondary steeper crack rays near center
      if (adx >= 6 && adx <= 42) {
        int16_t ray1 = (rdx * 2) / 3 + ((x / 5) & 1);
        int16_t ray2 = -(rdx * 2) / 3 - ((x / 5) & 1);
        if (rdy == ray1 || rdy == ray2) {
          return true;
        }
      }
    }
    // Vertical upper fracture + tiny sparkle near impact
    if (rdx == zig && y <= 23) {
      return true;
    }
    if ((animStep & 1) && distSq >= 36 && distSq <= 64 && adx == 6) {
      return true;
    }
  }
  return false;
}

void drawOledFacePages() {
  if (!oledInitialized) {
    return;
  }
  bool hasFullOverlay = (currentFaceExpr == FACE_HANDS_UP ||
                         currentFaceExpr == FACE_BULLET ||
                         currentFaceExpr == FACE_CRACK ||
                         currentFaceExpr == FACE_RPS_ROCK ||
                         currentFaceExpr == FACE_RPS_PAPER ||
                         currentFaceExpr == FACE_RPS_SCISSORS ||
                         currentFaceExpr == FACE_EXERCISE ||
                         currentFaceExpr == FACE_TEA ||
                         currentFaceExpr == FACE_READING ||
                         currentFaceExpr == FACE_EATING ||
                         currentFaceExpr == FACE_PAINTING ||
                         currentFaceExpr == FACE_TV ||
                         currentFaceExpr == FACE_MUSIC);
  for (uint8_t page = 0; page < OLED_FACE_PAGES; page++) {
    if (!oledSetPageCursor(page, 0)) {
      return;
    }
    uint8_t baseY = (uint8_t)(page * 8);
    for (uint8_t col = 0; col < OLED_WIDTH; col += 16) {
      Wire.beginTransmission(oledI2cAddr);
      Wire.write((uint8_t)0x40);
      for (uint8_t i = 0; i < 16; i++) {
        uint8_t x = (uint8_t)(col + i);
        uint8_t slice = 0x00;
        bool inLeftZone = (x >= 16 && x <= 60);
        bool inRightZone = (x >= 68 && x <= 122);
        if (hasFullOverlay || inLeftZone || inRightZone) {
          for (uint8_t bit = 0; bit < 8; bit++) {
            uint8_t y = (uint8_t)(baseY + bit);
            if (y < 46) {
              bool px = false;
              if (inLeftZone) {
                px = renderSingleEyePixel((int16_t)x, (int16_t)y, true);
              } else if (inRightZone) {
                px = renderSingleEyePixel((int16_t)x, (int16_t)y, false);
              }
              if (hasFullOverlay && renderFullFaceEffectPixel((int16_t)x, (int16_t)y)) {
                px = (currentFaceExpr == FACE_CRACK) ? !px : true;
              }
              if (px) {
                slice |= (uint8_t)(1U << bit);
              }
            }
          }
        }
        Wire.write(slice);
      }
      if (Wire.endTransmission() != 0) {
        return;
      }
    }
  }
  faceDirty = false;
}

void drawCompactStatusLine(uint8_t page, const char *text) {
  drawOledPageRow(page, PSTR(""), text, false);
}

void formatCompactStatusStrip() {
  if (!oledInitialized) {
    return;
  }
  char line1[22];
  char line2[22];

  if (strcmp_P(oledConn, PSTR("OFFLINE")) == 0 || strcmp_P(oledConn, PSTR("DISCONNECTED")) == 0) {
    snprintf_P(line1, sizeof(line1), PSTR("ARDUINO OFFLINE"));
    snprintf_P(line2, sizeof(line2), PSTR("MODE:%-8.8s"), oledMode);
  } else {
    // Strip space from e.g. "32.0 cm" -> "32.0cm" so status fits 21 chars cleanly
    char compactDist[10];
    size_t dIdx = 0;
    for (size_t i = 0; oledDist[i] != '\0' && dIdx < sizeof(compactDist) - 1; i++) {
      if (oledDist[i] != ' ') {
        compactDist[dIdx++] = oledDist[i];
      }
    }
    compactDist[dIdx] = '\0';
    snprintf_P(line1, sizeof(line1), PSTR("COM:OK  DIST:%s"), compactDist);

    if (strncmp_P(oledWarn, PSTR("SENSOR"), 6) == 0 || strcmp_P(oledMode, PSTR("SENSOR_ERR")) == 0) {
      snprintf_P(line2, sizeof(line2), PSTR("DIST:-- SENSOR ERR"));
    } else if (strncmp_P(oledWarn, PSTR("OBSTACLE"), 8) == 0 ||
               strncmp_P(oledWarn, PSTR("CRITICAL"), 8) == 0 ||
               strncmp_P(oledWarn, PSTR("VERY"), 4) == 0) {
      snprintf_P(line2, sizeof(line2), PSTR("WARN: OBSTACLE"));
    } else if (safeIdleState || strcmp_P(oledServo, PSTR("STOPPED")) == 0) {
      snprintf_P(line2, sizeof(line2), PSTR("MODE:%-8.8s STOP"), oledMode);
    } else if (strcmp_P(oledWarn, PSTR("CLEAR")) != 0) {
      snprintf_P(line2, sizeof(line2), PSTR("M:%-7.7s %s"), oledMode, oledWarn);
    } else {
      snprintf_P(line2, sizeof(line2), PSTR("MODE:%-14.14s"), oledMode);
    }
  }

  drawCompactStatusLine(6, line1);
  drawCompactStatusLine(7, line2);
  statusDirty = false;
}

void drawOledStaticHeader() {
  drawOledFacePages();
  formatCompactStatusStrip();
}

void enterSafeIdle() {
  detachAllServos();
  digitalWrite(LED_BUILTIN, LOW);
  safeIdleState = true;
  strncpy_P(oledServo, PSTR("STOPPED"), sizeof(oledServo) - 1);
  oledServo[sizeof(oledServo) - 1] = '\0';
  strncpy_P(oledMode, PSTR("SAFE_STOP"), sizeof(oledMode) - 1);
  oledMode[sizeof(oledMode) - 1] = '\0';
  if (oledInitialized) {
    formatCompactStatusStrip();
  }
}

bool isValidDigitalOrAnalogPin(int pin) {
  // Reject pins 0 and 1 (USB serial RX/TX). Allow Uno digital 2..13 and A0..A5 (14..19).
  return (pin >= 2 && pin <= 19);
}

bool isPinUsedByServo(int pin, int ignoreSlotIdx = -1) {
  for (size_t i = 0; i < EMMA_MAX_SERVOS; i++) {
    if ((int)i != ignoreSlotIdx && servoSlots[i].configured && servoSlots[i].pin == pin) {
      return true;
    }
  }
  return false;
}

bool isPinUsedByUltrasonic(int pin) {
  return ultrasonicConfigured && (ultrasonicTrigPin == pin || ultrasonicEchoPin == pin);
}

bool isPinReservedForI2C(int pin) {
  // On Arduino Uno R3, hardware I2C SDA is A4 (18) and SCL is A5 (19).
  return oledInitialized && (pin == 18 || pin == 19);
}

int findServoSlotById(const char *id) {
  for (size_t i = 0; i < EMMA_MAX_SERVOS; i++) {
    if (servoSlots[i].configured && strcmp(servoSlots[i].id, id) == 0) {
      return (int)i;
    }
  }
  return -1;
}

int findFreeServoSlot() {
  for (size_t i = 0; i < EMMA_MAX_SERVOS; i++) {
    if (!servoSlots[i].configured) {
      return (int)i;
    }
  }
  return -1;
}

void toUppercaseInPlace(char *text) {
  for (size_t i = 0; text[i] != '\0'; i++) {
    if (text[i] >= 'a' && text[i] <= 'z') {
      text[i] = text[i] - ('a' - 'A');
    }
  }
}

bool parseStrictInt(const char *token, int *outVal) {
  if (token == NULL || *token == '\0') {
    return false;
  }
  char *endPtr = NULL;
  long val = strtol(token, &endPtr, 10);
  if (*endPtr != '\0') {
    return false;
  }
  if (val < -32768 || val > 32767) {
    return false;
  }
  *outVal = (int)val;
  return true;
}

bool parseI2CAddress(const char *token, uint8_t *outAddr) {
  if (token == NULL || *token == '\0') {
    return false;
  }
  char *endPtr = NULL;
  long val = strtol(token, &endPtr, 0);
  if (*endPtr != '\0' || (val != 0x3C && val != 0x3D)) {
    return false;
  }
  *outAddr = (uint8_t)val;
  return true;
}

void handleServoInit(char *args) {
  char *idTok = strtok(args, " \t");
  char *pinTok = strtok(NULL, " \t");
  char *minTok = strtok(NULL, " \t");
  char *maxTok = strtok(NULL, " \t");
  char *startTok = strtok(NULL, " \t");
  char *extraTok = strtok(NULL, " \t");

  if (!idTok || !pinTok || !minTok || !maxTok || !startTok || extraTok != NULL) {
    Serial.println(F("ERR:INVALID_SERVO_INIT_ARGS"));
    return;
  }

  toUppercaseInPlace(idTok);
  if (strlen(idTok) >= EMMA_MAX_SERVO_ID_LEN) {
    Serial.println(F("ERR:SERVO_ID_TOO_LONG"));
    return;
  }

  int pin = 0, minA = 0, maxA = 0, startA = 0;
  if (!parseStrictInt(pinTok, &pin) ||
      !parseStrictInt(minTok, &minA) ||
      !parseStrictInt(maxTok, &maxA) ||
      !parseStrictInt(startTok, &startA)) {
    Serial.println(F("ERR:INVALID_SERVO_NUM"));
    return;
  }

  if (!isValidDigitalOrAnalogPin(pin)) {
    Serial.println(F("ERR:INVALID_SERVO_PIN"));
    return;
  }
  if (isPinReservedForI2C(pin)) {
    Serial.println(F("ERR:PIN_RESERVED_I2C"));
    return;
  }

  if (minA < 0 || maxA > 180 || minA > maxA || startA < minA || startA > maxA) {
    Serial.println(F("ERR:ANGLE_OUT_OF_RANGE"));
    return;
  }

  int slotIdx = findServoSlotById(idTok);
  if (isPinUsedByServo(pin, slotIdx) || isPinUsedByUltrasonic(pin)) {
    Serial.println(F("ERR:PIN_ALREADY_IN_USE"));
    return;
  }

  if (slotIdx < 0) {
    slotIdx = findFreeServoSlot();
    if (slotIdx < 0) {
      Serial.println(F("ERR:MAX_SERVOS_REACHED"));
      return;
    }
  }

  ServoSlot &slot = servoSlots[slotIdx];
  if (slot.attached) {
    slot.servo.detach();
    slot.attached = false;
  }

  strncpy(slot.id, idTok, EMMA_MAX_SERVO_ID_LEN - 1);
  slot.id[EMMA_MAX_SERVO_ID_LEN - 1] = '\0';
  slot.pin = pin;
  slot.minAngle = minA;
  slot.maxAngle = maxA;
  slot.currentAngle = startA;
  slot.configured = true;

  safeIdleState = false;
  slot.servo.write(startA);
  slot.servo.attach(pin);
  slot.attached = true;

  Serial.print(F("OK:SERVO_INIT:"));
  Serial.print(slot.id);
  Serial.print(F(":"));
  Serial.print(slot.pin);
  Serial.print(F(":"));
  Serial.println(slot.currentAngle);
}

void handleServoMove(char *args) {
  if (safeIdleState) {
    Serial.println(F("ERR:STOPPED"));
    return;
  }

  char *idTok = strtok(args, " \t");
  char *angleTok = strtok(NULL, " \t");
  char *extraTok = strtok(NULL, " \t");

  if (!idTok || !angleTok || extraTok != NULL) {
    Serial.println(F("ERR:INVALID_SERVO_MOVE_ARGS"));
    return;
  }
  toUppercaseInPlace(idTok);

  int slotIdx = findServoSlotById(idTok);
  if (slotIdx < 0) {
    Serial.println(F("ERR:UNKNOWN_SERVO"));
    return;
  }

  ServoSlot &slot = servoSlots[slotIdx];
  if (!slot.attached) {
    Serial.println(F("ERR:SERVO_NOT_ATTACHED"));
    return;
  }

  int targetAngle = 0;
  if (!parseStrictInt(angleTok, &targetAngle)) {
    Serial.println(F("ERR:INVALID_ANGLE"));
    return;
  }

  if (targetAngle < slot.minAngle || targetAngle > slot.maxAngle) {
    Serial.println(F("ERR:ANGLE_OUT_OF_RANGE"));
    return;
  }

  slot.servo.write(targetAngle);
  slot.currentAngle = targetAngle;

  Serial.print(F("OK:SERVO_MOVE:"));
  Serial.print(slot.id);
  Serial.print(F(":"));
  Serial.println(slot.currentAngle);
}

void handleServoStop(char *args) {
  char *idTok = strtok(args, " \t");
  char *extraTok = strtok(NULL, " \t");

  if (!idTok || extraTok != NULL) {
    Serial.println(F("ERR:INVALID_SERVO_STOP_ARGS"));
    return;
  }
  toUppercaseInPlace(idTok);

  int slotIdx = findServoSlotById(idTok);
  if (slotIdx < 0) {
    Serial.println(F("ERR:UNKNOWN_SERVO"));
    return;
  }

  ServoSlot &slot = servoSlots[slotIdx];
  detachServoSlot(slot);

  Serial.print(F("OK:SERVO_STOP:"));
  Serial.println(slot.id);
}

void handleServoStatus() {
  int activeCount = 0;
  for (size_t i = 0; i < EMMA_MAX_SERVOS; i++) {
    if (servoSlots[i].configured && servoSlots[i].attached) {
      activeCount++;
    }
  }
  Serial.print(F("OK:SERVO_STATUS:"));
  Serial.print(safeIdleState ? 1 : 0);
  Serial.print(F(":"));
  Serial.println(activeCount);
}

void handleUltrasonicInit(char *args) {
  char *trigTok = strtok(args, " \t");
  char *echoTok = strtok(NULL, " \t");
  char *extraTok = strtok(NULL, " \t");

  if (!trigTok || !echoTok || extraTok != NULL) {
    Serial.println(F("ERR:INVALID_ULTRASONIC_ARGS"));
    return;
  }

  int trig = 0, echo = 0;
  if (!parseStrictInt(trigTok, &trig) || !parseStrictInt(echoTok, &echo)) {
    Serial.println(F("ERR:INVALID_ULTRASONIC_PIN"));
    return;
  }

  if (!isValidDigitalOrAnalogPin(trig) || !isValidDigitalOrAnalogPin(echo) || trig == echo) {
    Serial.println(F("ERR:INVALID_ULTRASONIC_PIN"));
    return;
  }
  if (isPinReservedForI2C(trig) || isPinReservedForI2C(echo)) {
    Serial.println(F("ERR:PIN_RESERVED_I2C"));
    return;
  }
  if (isPinUsedByServo(trig) || isPinUsedByServo(echo)) {
    Serial.println(F("ERR:PIN_ALREADY_IN_USE"));
    return;
  }

  ultrasonicTrigPin = trig;
  ultrasonicEchoPin = echo;
  pinMode(ultrasonicTrigPin, OUTPUT);
  digitalWrite(ultrasonicTrigPin, LOW);
  pinMode(ultrasonicEchoPin, INPUT);
  ultrasonicConfigured = true;

  Serial.print(F("OK:ULTRASONIC_INIT:"));
  Serial.print(ultrasonicTrigPin);
  Serial.print(F(":"));
  Serial.println(ultrasonicEchoPin);
}

void handleReadDistance() {
  if (!ultrasonicConfigured) {
    Serial.println(F("ERR:ULTRASONIC_NOT_INIT"));
    return;
  }

  digitalWrite(ultrasonicTrigPin, LOW);
  delayMicroseconds(2);
  digitalWrite(ultrasonicTrigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(ultrasonicTrigPin, LOW);

  unsigned long duration = pulseIn(ultrasonicEchoPin, HIGH, ULTRASONIC_TIMEOUT_US);
  if (duration == 0) {
    Serial.println(F("ERR:SENSOR_TIMEOUT"));
    return;
  }

  float distanceCm = ((float)duration * 0.0343f) / 2.0f;
  if (distanceCm < 2.0f || distanceCm > 400.0f) {
    Serial.println(F("ERR:OUT_OF_RANGE"));
    return;
  }

  Serial.print(F("OK:DISTANCE:"));
  Serial.println(distanceCm, 1);
}

void handleSensorStatus() {
  Serial.print(F("OK:SENSOR_STATUS:"));
  Serial.print(ultrasonicConfigured ? 1 : 0);
  Serial.print(F(":"));
  Serial.print(ultrasonicTrigPin);
  Serial.print(F(":"));
  Serial.println(ultrasonicEchoPin);
}

void handleI2CScan() {
  if (isPinUsedByServo(18) || isPinUsedByServo(19) || isPinUsedByUltrasonic(18) || isPinUsedByUltrasonic(19)) {
    Serial.println(F("ERR:I2C_PINS_IN_USE"));
    return;
  }

  Wire.begin();
#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(25000, true);
#endif

  bool foundAny = false;
  Serial.print(F("OK:I2C_SCAN:"));
  for (uint8_t addr = 0x03; addr <= 0x77; addr++) {
    Wire.beginTransmission(addr);
    uint8_t err = Wire.endTransmission();
    if (err == 0) {
      if (foundAny) {
        Serial.print(F(","));
      }
      Serial.print(F("0X"));
      if (addr < 16) {
        Serial.print(F("0"));
      }
      Serial.print(addr, HEX);
      foundAny = true;
    }
  }
  if (!foundAny) {
    Serial.print(F("NONE"));
  }
  Serial.println();
}

void handleDisplayInit(char *args) {
  char *addrTok = strtok(args, " \t");
  char *extraTok = strtok(NULL, " \t");
  if (!addrTok || extraTok != NULL) {
    Serial.println(F("ERR:INVALID_DISPLAY_INIT_ARGS"));
    return;
  }

  uint8_t i2cAddr = 0x3C;
  if (!parseI2CAddress(addrTok, &i2cAddr)) {
    Serial.println(F("ERR:INVALID_DISPLAY_ADDR"));
    return;
  }

  if (isPinUsedByServo(18) || isPinUsedByServo(19) || isPinUsedByUltrasonic(18) || isPinUsedByUltrasonic(19)) {
    Serial.println(F("ERR:I2C_PINS_IN_USE"));
    return;
  }

  oledI2cAddr = i2cAddr;
  Wire.begin();
#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(25000, true);
#endif

  if (!oledSendCommands(SSD1306_INIT_CMDS, sizeof(SSD1306_INIT_CMDS))) {
    oledInitialized = false;
    Serial.println(F("ERR:DISPLAY_INIT_FAILED"));
    return;
  }

  for (uint8_t page = 0; page < OLED_PAGES; page++) {
    if (!oledFillPage(page, 0x00)) {
      oledInitialized = false;
      Serial.println(F("ERR:DISPLAY_INIT_FAILED"));
      return;
    }
  }

  if (!oledSendSingleCommand(0xAF)) {
    oledInitialized = false;
    Serial.println(F("ERR:DISPLAY_INIT_FAILED"));
    return;
  }

  oledInitialized = true;
  currentFaceExpr = FACE_NORMAL;
  faceGazeX = 0;
  faceGazeY = 0;
  targetGazeX = 0;
  blinkStage = 0;
  animStep = 0;
  nextBlinkMs = millis() + 3000UL;
  nextAnimMs = millis() + 900UL;
  strncpy_P(oledConn, PSTR("ONLINE"), sizeof(oledConn) - 1);
  strncpy_P(oledDist, PSTR("--"), sizeof(oledDist) - 1);
  strncpy_P(oledWarn, PSTR("CLEAR"), sizeof(oledWarn) - 1);
  strncpy_P(oledServo, PSTR("IDLE"), sizeof(oledServo) - 1);
  strncpy_P(oledMode, PSTR("READY"), sizeof(oledMode) - 1);

  drawOledStaticHeader();

  Serial.print(F("OK:DISPLAY_INIT:0X"));
  Serial.println(i2cAddr, HEX);
}

void handleDisplayField(char *args) {
  if (!oledInitialized) {
    Serial.println(F("ERR:DISPLAY_NOT_INIT"));
    return;
  }

  while (*args == ' ' || *args == '\t') {
    args++;
  }
  char *spacePos = strpbrk(args, " \t");
  if (!spacePos) {
    Serial.println(F("ERR:INVALID_DISPLAY_ARGS"));
    return;
  }
  *spacePos = '\0';
  char *keyTok = args;
  char *valText = spacePos + 1;
  while (*valText == ' ' || *valText == '\t') {
    valText++;
  }

  toUppercaseInPlace(keyTok);
  if (*valText == '\0') {
    Serial.println(F("ERR:INVALID_DISPLAY_ARGS"));
    return;
  }

  if (strcmp_P(keyTok, PSTR("CONN")) == 0) {
    strncpy(oledConn, valText, sizeof(oledConn) - 1);
    oledConn[sizeof(oledConn) - 1] = '\0';
  } else if (strcmp_P(keyTok, PSTR("DIST")) == 0) {
    strncpy(oledDist, valText, sizeof(oledDist) - 1);
    oledDist[sizeof(oledDist) - 1] = '\0';
  } else if (strcmp_P(keyTok, PSTR("WARN")) == 0) {
    strncpy(oledWarn, valText, sizeof(oledWarn) - 1);
    oledWarn[sizeof(oledWarn) - 1] = '\0';
  } else if (strcmp_P(keyTok, PSTR("SERVO")) == 0) {
    strncpy(oledServo, valText, sizeof(oledServo) - 1);
    oledServo[sizeof(oledServo) - 1] = '\0';
  } else if (strcmp_P(keyTok, PSTR("MODE")) == 0) {
    strncpy(oledMode, valText, sizeof(oledMode) - 1);
    oledMode[sizeof(oledMode) - 1] = '\0';
  } else {
    Serial.println(F("ERR:UNKNOWN_DISPLAY_FIELD"));
    return;
  }

  formatCompactStatusStrip();
  Serial.print(F("OK:DISPLAY_FIELD:"));
  Serial.println(keyTok);
}

void handleDisplayFace(char *args) {
  if (!oledInitialized) {
    Serial.println(F("ERR:DISPLAY_NOT_INIT"));
    return;
  }

  char *exprTok = strtok(args, " \t");
  char *gazeTok = strtok(NULL, " \t");
  char *extraTok = strtok(NULL, " \t");
  if (!exprTok || extraTok != NULL) {
    Serial.println(F("ERR:INVALID_DISPLAY_FACE_ARGS"));
    return;
  }
  toUppercaseInPlace(exprTok);

  FaceExpr nextExpr = currentFaceExpr;
  if (strcmp_P(exprTok, PSTR("NORMAL")) == 0) {
    nextExpr = FACE_NORMAL;
  } else if (strcmp_P(exprTok, PSTR("HAPPY")) == 0) {
    nextExpr = FACE_HAPPY;
  } else if (strcmp_P(exprTok, PSTR("CURIOUS")) == 0) {
    nextExpr = FACE_CURIOUS;
  } else if (strcmp_P(exprTok, PSTR("LISTENING")) == 0) {
    nextExpr = FACE_LISTENING;
  } else if (strcmp_P(exprTok, PSTR("THINKING")) == 0) {
    nextExpr = FACE_THINKING;
  } else if (strcmp_P(exprTok, PSTR("ALERT")) == 0) {
    nextExpr = FACE_ALERT;
  } else if (strcmp_P(exprTok, PSTR("CONFUSED")) == 0) {
    nextExpr = FACE_CONFUSED;
  } else if (strcmp_P(exprTok, PSTR("SLEEP")) == 0) {
    nextExpr = FACE_SLEEP;
  } else if (strcmp_P(exprTok, PSTR("HANDS_UP")) == 0) {
    nextExpr = FACE_HANDS_UP;
  } else if (strcmp_P(exprTok, PSTR("BULLET")) == 0) {
    nextExpr = FACE_BULLET;
  } else if (strcmp_P(exprTok, PSTR("CRACK")) == 0) {
    nextExpr = FACE_CRACK;
  } else if (strcmp_P(exprTok, PSTR("RPS_ROCK")) == 0) {
    nextExpr = FACE_RPS_ROCK;
  } else if (strcmp_P(exprTok, PSTR("RPS_PAPER")) == 0) {
    nextExpr = FACE_RPS_PAPER;
  } else if (strcmp_P(exprTok, PSTR("RPS_SCISSORS")) == 0) {
    nextExpr = FACE_RPS_SCISSORS;
  } else if (strcmp_P(exprTok, PSTR("EXERCISE")) == 0) {
    nextExpr = FACE_EXERCISE;
  } else if (strcmp_P(exprTok, PSTR("TEA_TIME")) == 0) {
    nextExpr = FACE_TEA;
  } else if (strcmp_P(exprTok, PSTR("READING")) == 0) {
    nextExpr = FACE_READING;
  } else if (strcmp_P(exprTok, PSTR("EATING")) == 0) {
    nextExpr = FACE_EATING;
  } else if (strcmp_P(exprTok, PSTR("PAINTING")) == 0) {
    nextExpr = FACE_PAINTING;
  } else if (strcmp_P(exprTok, PSTR("WATCH_TV")) == 0) {
    nextExpr = FACE_TV;
  } else if (strcmp_P(exprTok, PSTR("MUSIC")) == 0) {
    nextExpr = FACE_MUSIC;
  } else {
    Serial.println(F("ERR:UNKNOWN_FACE_EXPR"));
    return;
  }

  if (gazeTok != NULL) {
    toUppercaseInPlace(gazeTok);
    if (strcmp_P(gazeTok, PSTR("LEFT")) == 0) {
      faceGazeX = -4;
      targetGazeX = -4;
    } else if (strcmp_P(gazeTok, PSTR("RIGHT")) == 0) {
      faceGazeX = 4;
      targetGazeX = 4;
    } else if (strcmp_P(gazeTok, PSTR("CENTER")) == 0) {
      faceGazeX = 0;
      targetGazeX = 0;
    } else {
      Serial.println(F("ERR:INVALID_FACE_GAZE"));
      return;
    }
  } else if (nextExpr != currentFaceExpr) {
    faceGazeX = 0;
    targetGazeX = 0;
  }

  currentFaceExpr = nextExpr;
  blinkStage = 0;
  animStep = 0;
  faceGazeY = 0;
  nextAnimMs = millis() + 450UL;
  drawOledFacePages();

  Serial.print(F("OK:DISPLAY_FACE:"));
  Serial.println(exprTok);
}

void handleDisplayBlink() {
  if (!oledInitialized) {
    Serial.println(F("ERR:DISPLAY_NOT_INIT"));
    return;
  }
  if (currentFaceExpr != FACE_SLEEP) {
    blinkStage = 1;
    blinkStepMs = millis() + 55UL;
    faceDirty = true;
    drawOledFacePages();
  }
  Serial.println(F("OK:DISPLAY_BLINK"));
}

void updateFaceAnimation() {
  if (!oledInitialized) {
    return;
  }
  unsigned long now = millis();

  // 1. Non-blocking blink state machine
  if (blinkStage > 0) {
    if ((long)(now - blinkStepMs) >= 0) {
      if (blinkStage == 1) {
        blinkStage = 2;
        blinkStepMs = now + 70UL;
      } else if (blinkStage == 2) {
        blinkStage = 3; // pseudo-half reopen stage handled below
        blinkStepMs = now + 50UL;
      } else {
        blinkStage = 0;
        nextBlinkMs = now + 3000UL + (unsigned long)((now * 7UL) % 2500UL);
      }
      faceDirty = true;
    }
  } else if ((currentFaceExpr == FACE_NORMAL || currentFaceExpr == FACE_CURIOUS ||
              currentFaceExpr == FACE_LISTENING || currentFaceExpr == FACE_CONFUSED) &&
             (long)(now - nextBlinkMs) >= 0) {
    blinkStage = 1;
    blinkStepMs = now + 50UL;
    faceDirty = true;
  }

  // 2. Non-blocking expression / gaze micro-animation
  if ((long)(now - nextAnimMs) >= 0) {
    animStep++;
    if (currentFaceExpr == FACE_NORMAL) {
      uint8_t slot = animStep % 4;
      int8_t nextGx = (slot == 1) ? -3 : ((slot == 3) ? 3 : 0);
      if (nextGx != faceGazeX) {
        faceGazeX = nextGx;
        faceDirty = true;
      }
      nextAnimMs = now + 1600UL;
    } else if (currentFaceExpr == FACE_THINKING) {
      faceGazeX = (animStep & 1) ? -4 : 4;
      faceDirty = true;
      nextAnimMs = now + 550UL;
    } else if (currentFaceExpr == FACE_LISTENING || currentFaceExpr == FACE_HAPPY ||
               currentFaceExpr == FACE_ALERT) {
      faceDirty = true;
      nextAnimMs = now + 450UL;
    } else if (currentFaceExpr == FACE_BULLET) {
      faceDirty = true;
      nextAnimMs = now + 70UL;
    } else if (currentFaceExpr == FACE_HANDS_UP || currentFaceExpr == FACE_CRACK ||
               currentFaceExpr == FACE_RPS_ROCK || currentFaceExpr == FACE_RPS_PAPER ||
               currentFaceExpr == FACE_RPS_SCISSORS || currentFaceExpr == FACE_EXERCISE ||
               currentFaceExpr == FACE_TEA || currentFaceExpr == FACE_READING ||
               currentFaceExpr == FACE_EATING || currentFaceExpr == FACE_PAINTING ||
               currentFaceExpr == FACE_TV || currentFaceExpr == FACE_MUSIC) {
      faceDirty = true;
      nextAnimMs = now + 240UL;
    } else if (currentFaceExpr == FACE_SLEEP) {
      faceDirty = true;
      nextAnimMs = now + 950UL;
    } else {
      nextAnimMs = now + 1100UL;
    }
  }

  if (faceDirty && Serial.available() == 0) {
    // Map stage 3 temporarily to stage 1 look on draw, without recursive state corruption
    uint8_t saved = blinkStage;
    if (blinkStage == 3) {
      blinkStage = 1;
    }
    drawOledFacePages();
    blinkStage = saved;
    faceDirty = false;
  }
}

void handleDisplayClear() {
  if (!oledInitialized) {
    Serial.println(F("ERR:DISPLAY_NOT_INIT"));
    return;
  }
  for (uint8_t page = 0; page < OLED_PAGES; page++) {
    oledFillPage(page, 0x00);
  }
  Serial.println(F("OK:DISPLAY_CLEAR"));
}

void processCommand(char *rawCmd) {
  while (*rawCmd == ' ' || *rawCmd == '\t' || *rawCmd == '\r') {
    rawCmd++;
  }

  size_t len = strlen(rawCmd);
  while (len > 0 && (rawCmd[len - 1] == ' ' || rawCmd[len - 1] == '\t' || rawCmd[len - 1] == '\r')) {
    rawCmd[len - 1] = '\0';
    len--;
  }

  if (len == 0) {
    Serial.println(F("ERR:EMPTY_CMD"));
    return;
  }

  // Extract verb safely without clobbering case of DISPLAY_FIELD value text.
  char *firstSpace = strpbrk(rawCmd, " \t");
  char verb[24];
  size_t verbLen = firstSpace ? (size_t)(firstSpace - rawCmd) : len;
  if (verbLen >= sizeof(verb)) {
    Serial.println(F("ERR:UNKNOWN_CMD"));
    return;
  }
  memcpy(verb, rawCmd, verbLen);
  verb[verbLen] = '\0';
  toUppercaseInPlace(verb);

  char *args = firstSpace ? (firstSpace + 1) : (rawCmd + len);

  if (strcmp_P(verb, PSTR("PING")) == 0 && !firstSpace) {
    Serial.println(F("PONG"));
  } else if (strcmp_P(verb, PSTR("LED_ON")) == 0 && !firstSpace) {
    safeIdleState = false;
    digitalWrite(LED_BUILTIN, HIGH);
    Serial.println(F("OK:LED_ON"));
  } else if (strcmp_P(verb, PSTR("LED_OFF")) == 0 && !firstSpace) {
    digitalWrite(LED_BUILTIN, LOW);
    Serial.println(F("OK:LED_OFF"));
  } else if (strcmp_P(verb, PSTR("STOP")) == 0 && !firstSpace) {
    enterSafeIdle();
    Serial.println(F("OK:STOP"));
  } else if (strcmp_P(verb, PSTR("SERVO_INIT")) == 0 && firstSpace) {
    handleServoInit(args);
  } else if (strcmp_P(verb, PSTR("SERVO_MOVE")) == 0 && firstSpace) {
    handleServoMove(args);
  } else if (strcmp_P(verb, PSTR("SERVO_STOP")) == 0 && firstSpace) {
    handleServoStop(args);
  } else if (strcmp_P(verb, PSTR("SERVO_STATUS")) == 0 && !firstSpace) {
    handleServoStatus();
  } else if (strcmp_P(verb, PSTR("ULTRASONIC_INIT")) == 0 && firstSpace) {
    handleUltrasonicInit(args);
  } else if (strcmp_P(verb, PSTR("READ_DISTANCE")) == 0 && !firstSpace) {
    handleReadDistance();
  } else if (strcmp_P(verb, PSTR("SENSOR_STATUS")) == 0 && !firstSpace) {
    handleSensorStatus();
  } else if (strcmp_P(verb, PSTR("I2C_SCAN")) == 0 && !firstSpace) {
    handleI2CScan();
  } else if (strcmp_P(verb, PSTR("DISPLAY_INIT")) == 0 && firstSpace) {
    handleDisplayInit(args);
  } else if (strcmp_P(verb, PSTR("DISPLAY_FIELD")) == 0 && firstSpace) {
    handleDisplayField(args);
  } else if (strcmp_P(verb, PSTR("DISPLAY_FACE")) == 0 && firstSpace) {
    handleDisplayFace(args);
  } else if (strcmp_P(verb, PSTR("DISPLAY_BLINK")) == 0 && !firstSpace) {
    handleDisplayBlink();
  } else if (strcmp_P(verb, PSTR("DISPLAY_CLEAR")) == 0 && !firstSpace) {
    handleDisplayClear();
  } else {
    Serial.print(F("ERR:UNKNOWN_CMD:"));
    Serial.println(verb);
  }
}

void setup() {
  initServoSlots();
  pinMode(LED_BUILTIN, OUTPUT);
  enterSafeIdle();
  safeIdleState = false;

  Serial.begin(SERIAL_BAUD_RATE);
  Serial.println(F("READY:EMMA_ARDUINO_V1"));
}

void loop() {
  while (Serial.available() > 0) {
    char incoming = (char)Serial.read();

    if (incoming == '\n') {
      if (cmdOverflow) {
        cmdIndex = 0;
        cmdOverflow = false;
        Serial.println(F("ERR:CMD_TOO_LONG"));
      } else {
        cmdBuffer[cmdIndex] = '\0';
        cmdIndex = 0;
        processCommand(cmdBuffer);
      }
    } else if (incoming != '\r') {
      if (cmdIndex < EMMA_MAX_CMD_LENGTH - 1) {
        cmdBuffer[cmdIndex++] = incoming;
      } else {
        cmdOverflow = true;
      }
    }
  }

  updateFaceAnimation();
}
