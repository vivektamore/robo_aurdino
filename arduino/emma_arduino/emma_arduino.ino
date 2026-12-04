/*
 * EMMA AI Humanoid Robot - Arduino Uno R3 Firmware (Phase 7)
 *
 * Purpose:
 *   Reliable two-way USB serial communication with Python on Windows PC,
 *   including validated, configurable MG995 servo control with STOP override.
 *
 * Supported Commands (newline-terminated ASCII at 115200 baud):
 *   PING
 *     -> replies "PONG"
 *   LED_ON
 *     -> turns on LED_BUILTIN, replies "OK:LED_ON"
 *   LED_OFF
 *     -> turns off LED_BUILTIN, replies "OK:LED_OFF"
 *   STOP
 *     -> detaches ALL servos, turns off LED_BUILTIN, enters safe idle state,
 *        replies "OK:STOP" (blocks SERVO_MOVE until SERVO_INIT re-initializes)
 *   SERVO_INIT <id> <pin> <min_angle> <max_angle> <start_angle>
 *     -> validates pin and bounds, attaches servo, moves to start_angle,
 *        replies "OK:SERVO_INIT:<id>:<pin>:<start_angle>"
 *   SERVO_MOVE <id> <angle>
 *     -> validates limits and active state, moves servo,
 *        replies "OK:SERVO_MOVE:<id>:<angle>"
 *   SERVO_STOP <id>
 *     -> detaches one servo safely, replies "OK:SERVO_STOP:<id>"
 *   SERVO_STATUS
 *     -> replies "OK:SERVO_STATUS:<stopped_0_or_1>:<active_count>"
 *
 * CRITICAL SAFETY RULES:
 *   - NEVER power MG995 servos from the Arduino 5V pin.
 *   - Use an external regulated 5-6V power supply and connect common GND.
 *   - Do NOT attach or drive servos until pins and power wiring are verified.
 *   - Pins 0 and 1 (hardware UART RX/TX) are rejected for servos.
 */

#include <Servo.h>

const unsigned long SERIAL_BAUD_RATE = 115200;
const size_t EMMA_MAX_CMD_LENGTH = 96;
const size_t EMMA_MAX_SERVOS = 6;
const size_t EMMA_MAX_SERVO_ID_LEN = 16;

struct ServoSlot {
  bool configured;
  bool attached;
  char id[EMMA_MAX_SERVO_ID_LEN];
  int pin;
  int minAngle;
  int maxAngle;
  int currentAngle;
  Servo servo;
};

ServoSlot servoSlots[EMMA_MAX_SERVOS];
char cmdBuffer[EMMA_MAX_CMD_LENGTH];
size_t cmdIndex = 0;
bool cmdOverflow = false;
bool safeIdleState = false;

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

void detachAllServos() {
  for (size_t i = 0; i < EMMA_MAX_SERVOS; i++) {
    if (servoSlots[i].attached) {
      servoSlots[i].servo.detach();
      servoSlots[i].attached = false;
    }
  }
}

void enterSafeIdle() {
  detachAllServos();
  digitalWrite(LED_BUILTIN, LOW);
  safeIdleState = true;
}

bool isValidServoPin(int pin) {
  // Reject pins 0 and 1 (USB serial RX/TX). Allow Uno digital 2..13 and A0..A5 (14..19).
  return (pin >= 2 && pin <= 19);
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

void handleServoInit(char *args) {
  char *idTok = strtok(args, " \t");
  char *pinTok = strtok(NULL, " \t");
  char *minTok = strtok(NULL, " \t");
  char *maxTok = strtok(NULL, " \t");
  char *startTok = strtok(NULL, " \t");
  char *extraTok = strtok(NULL, " \t");

  if (!idTok || !pinTok || !minTok || !maxTok || !startTok || extraTok != NULL) {
    Serial.println("ERR:INVALID_SERVO_INIT_ARGS");
    return;
  }

  if (strlen(idTok) >= EMMA_MAX_SERVO_ID_LEN) {
    Serial.println("ERR:SERVO_ID_TOO_LONG");
    return;
  }

  int pin = 0, minA = 0, maxA = 0, startA = 0;
  if (!parseStrictInt(pinTok, &pin) ||
      !parseStrictInt(minTok, &minA) ||
      !parseStrictInt(maxTok, &maxA) ||
      !parseStrictInt(startTok, &startA)) {
    Serial.println("ERR:INVALID_SERVO_NUM");
    return;
  }

  if (!isValidServoPin(pin)) {
    Serial.println("ERR:INVALID_SERVO_PIN");
    return;
  }

  if (minA < 0 || maxA > 180 || minA > maxA || startA < minA || startA > maxA) {
    Serial.println("ERR:ANGLE_OUT_OF_RANGE");
    return;
  }

  int slotIdx = findServoSlotById(idTok);
  // Prevent two different servo IDs from claiming the same physical pin.
  for (size_t i = 0; i < EMMA_MAX_SERVOS; i++) {
    if ((int)i != slotIdx && servoSlots[i].configured && servoSlots[i].pin == pin) {
      Serial.println("ERR:PIN_ALREADY_IN_USE");
      return;
    }
  }

  if (slotIdx < 0) {
    slotIdx = findFreeServoSlot();
    if (slotIdx < 0) {
      Serial.println("ERR:EMMA_MAX_SERVOS_REACHED");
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

  Serial.print("OK:SERVO_INIT:");
  Serial.print(slot.id);
  Serial.print(":");
  Serial.print(slot.pin);
  Serial.print(":");
  Serial.println(slot.currentAngle);
}

void handleServoMove(char *args) {
  if (safeIdleState) {
    Serial.println("ERR:STOPPED");
    return;
  }

  char *idTok = strtok(args, " \t");
  char *angleTok = strtok(NULL, " \t");
  char *extraTok = strtok(NULL, " \t");

  if (!idTok || !angleTok || extraTok != NULL) {
    Serial.println("ERR:INVALID_SERVO_MOVE_ARGS");
    return;
  }

  int slotIdx = findServoSlotById(idTok);
  if (slotIdx < 0) {
    Serial.println("ERR:UNKNOWN_SERVO");
    return;
  }

  ServoSlot &slot = servoSlots[slotIdx];
  if (!slot.attached) {
    Serial.println("ERR:SERVO_NOT_ATTACHED");
    return;
  }

  int targetAngle = 0;
  if (!parseStrictInt(angleTok, &targetAngle)) {
    Serial.println("ERR:INVALID_ANGLE");
    return;
  }

  if (targetAngle < slot.minAngle || targetAngle > slot.maxAngle) {
    Serial.println("ERR:ANGLE_OUT_OF_RANGE");
    return;
  }

  slot.servo.write(targetAngle);
  slot.currentAngle = targetAngle;

  Serial.print("OK:SERVO_MOVE:");
  Serial.print(slot.id);
  Serial.print(":");
  Serial.println(slot.currentAngle);
}

void handleServoStop(char *args) {
  char *idTok = strtok(args, " \t");
  char *extraTok = strtok(NULL, " \t");

  if (!idTok || extraTok != NULL) {
    Serial.println("ERR:INVALID_SERVO_STOP_ARGS");
    return;
  }

  int slotIdx = findServoSlotById(idTok);
  if (slotIdx < 0) {
    Serial.println("ERR:UNKNOWN_SERVO");
    return;
  }

  ServoSlot &slot = servoSlots[slotIdx];
  if (slot.attached) {
    slot.servo.detach();
    slot.attached = false;
  }

  Serial.print("OK:SERVO_STOP:");
  Serial.println(slot.id);
}

void handleServoStatus() {
  int activeCount = 0;
  for (size_t i = 0; i < EMMA_MAX_SERVOS; i++) {
    if (servoSlots[i].configured && servoSlots[i].attached) {
      activeCount++;
    }
  }
  Serial.print("OK:SERVO_STATUS:");
  Serial.print(safeIdleState ? 1 : 0);
  Serial.print(":");
  Serial.println(activeCount);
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
    Serial.println("ERR:EMPTY_CMD");
    return;
  }

  for (size_t i = 0; i < len; i++) {
    if (rawCmd[i] >= 'a' && rawCmd[i] <= 'z') {
      rawCmd[i] = rawCmd[i] - ('a' - 'A');
    }
  }

  if (strcmp(rawCmd, "PING") == 0) {
    Serial.println("PONG");
  } else if (strcmp(rawCmd, "LED_ON") == 0) {
    safeIdleState = false;
    digitalWrite(LED_BUILTIN, HIGH);
    Serial.println("OK:LED_ON");
  } else if (strcmp(rawCmd, "LED_OFF") == 0) {
    digitalWrite(LED_BUILTIN, LOW);
    Serial.println("OK:LED_OFF");
  } else if (strcmp(rawCmd, "STOP") == 0) {
    enterSafeIdle();
    Serial.println("OK:STOP");
  } else if (strncmp(rawCmd, "SERVO_INIT ", 11) == 0) {
    handleServoInit(rawCmd + 11);
  } else if (strncmp(rawCmd, "SERVO_MOVE ", 11) == 0) {
    handleServoMove(rawCmd + 11);
  } else if (strncmp(rawCmd, "SERVO_STOP ", 11) == 0) {
    handleServoStop(rawCmd + 11);
  } else if (strcmp(rawCmd, "SERVO_STATUS") == 0) {
    handleServoStatus();
  } else {
    Serial.print("ERR:UNKNOWN_CMD:");
    Serial.println(rawCmd);
  }
}

void setup() {
  initServoSlots();
  pinMode(LED_BUILTIN, OUTPUT);
  enterSafeIdle();
  // Start in non-stopped idle state so initial PING/SERVO_INIT work immediately;
  // explicit STOP sets safeIdleState = true until re-initialized.
  safeIdleState = false;

  Serial.begin(SERIAL_BAUD_RATE);
  Serial.println("READY:EMMA_ARDUINO_V1");
}

void loop() {
  while (Serial.available() > 0) {
    char incoming = (char)Serial.read();

    if (incoming == '\n') {
      if (cmdOverflow) {
        cmdIndex = 0;
        cmdOverflow = false;
        Serial.println("ERR:CMD_TOO_LONG");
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
}
