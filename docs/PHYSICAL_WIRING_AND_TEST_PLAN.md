# EMMA AI Humanoid Robot — Physical Wiring & Test Plan (Phase 10A Audit)

> **Audit Scope & Status:** Created strictly from inspecting the existing project files without modifying any source code, firmware, or `.env` secrets.  
> **Phase 6 USB Serial Verified:** `COM5` at `115200` baud (`PING` → `PONG`, `LED_ON` → `OK:LED_ON`, `LED_OFF` → `OK:LED_OFF`, `STOP` → `OK:STOP`).

---

## 1. Hardware Pin & Power Mapping Table

| Component | Signal | Arduino Pin | Power | Verified from code? |
| :--- | :--- | :--- | :--- | :--- |
| Arduino Uno R3 (USB Serial) | `RX` / `TX` | Pins `0` / `1` *(Reserved — blocked for servos/sensors)* | Laptop USB (`5V` logic) | Yes (`emma_arduino.ino` L120–123, `emma_hardware.py` L101–104, L140–143) |
| Arduino Uno R3 (Built-in LED) | `LED_BUILTIN` | Onboard Uno LED (`D13`) | Arduino `5V` logic | Yes (`emma_arduino.ino` L112, L613, L616, L651) |
| MG995 Servo — Left Hand (`LEFT_HAND`) | Signal (`PWM/Digital`) | **NOT CONFIGURED** (`left_hand_pin = None`; valid range when set: `2–17`) | **External regulated `5–6V` supply (`+`)** + common `GND` *(NEVER Arduino `5V`)* | Yes (`settings.py` L93, L212; `.env.example` L36; `movement_controller.py` L31, L83–93) |
| MG995 Servo — Right Hand (`RIGHT_HAND`) | Signal (`PWM/Digital`) | **NOT CONFIGURED** (`right_hand_pin = None`; valid range when set: `2–17`) | **External regulated `5–6V` supply (`+`)** + common `GND` *(NEVER Arduino `5V`)* | Yes (`settings.py` L98, L217; `.env.example` L42; `movement_controller.py` L32, L94–104) |
| MG995 Servo — Head (`HEAD`) | Signal (`PWM/Digital`) | **NOT CONFIGURED** (`head_pin = None`; valid range when set: `2–17`) | **External regulated `5–6V` supply (`+`)** + common `GND` *(NEVER Arduino `5V`)* | Yes (`settings.py` L103, L222; `.env.example` L48; `movement_controller.py` L33, L105–115) |
| Single-Servo Test Default (`SERVO_1`) | Signal | **NOT CONFIGURED** (`servo_default_pin = None`) | **External regulated `5–6V` supply (`+`)** + common `GND` | Yes (`settings.py` L86; `.env.example` L25; `servo_controller.py` L214–223) |
| HC-SR04 Ultrasonic Sensor | `TRIG` | **NOT CONFIGURED** (`ultrasonic_trig_pin = None`; valid range when set: `2–17`) | Arduino `5V` (`VCC`), Arduino `GND` (`GND`) *(verify module is 5V HC-SR04)* | Yes (`settings.py` L109, L158; `.env.example` L57; `sensor_controller.py` L51–63, L103–106) |
| HC-SR04 Ultrasonic Sensor | `ECHO` | **NOT CONFIGURED** (`ultrasonic_echo_pin = None`; valid range when set: `2–17`, `!= TRIG`) | `5V`-compatible `ECHO` logic to Uno input | Yes (`settings.py` L110, L159; `.env.example` L58; `sensor_controller.py` L51–63, L107–112) |
| 0.96" I2C OLED (`128×64`, SSD1306) | `SDA` | `A4` (Pin `18`, Hardware I2C) | `VCC` → verified compatible supply (`3.3V` or `5V` per PCB spec); `GND` → Arduino `GND` | Yes (`emma_arduino.ino` L8, L22–23, L138–141, L500–509; `display_controller.py` L7–9) |
| 0.96" I2C OLED (`128×64`, SSD1306) | `SCL` | `A5` (Pin `19`, Hardware I2C) | Same verified `VCC` / `GND` as above; I2C address **NOT CONFIGURED** (auto-scanned via `I2C_SCAN`, `0x3C` or `0x3D`) | Yes (`emma_arduino.ino` L138–141, L447–479; `settings.py` L113; `display_controller.py` L93–115) |
| IR Sensor *(in hardware inventory)* | — | **NOT SUPPORTED / NOT IMPLEMENTED IN CODE** | — | Yes (no IR controller or firmware command exists in `emma_arduino.ino` or `hardware/`) |
| Second Arduino Uno R3 | — | **NOT USED** *(reserved for future expansion)* | — | Yes (single COM port in `emma_hardware.py` & `settings.py`) |

---

## 2. Power & Common-Ground Connections

1. **Arduino Uno R3 Logic Power:** Supplied by the laptop USB cable (`COM5`, `115200` baud).
2. **External Regulated 5–6V Servo Power Supply (MG995 Servos):**
   - Connect external `5–6V` supply **`+`** ONLY to the MG995 servo power rail (`V+` on the sensor shield / servo red wires).
   - **Never** power MG995 servos from the Arduino Uno `5V` pin.
   - Check your Arduino Sensor Shield `SEL` / `VCC` power jumper and **remove/configure it** so the external servo `V+` rail does NOT short to or draw from Arduino `5V`.
   - Connect external supply **`-` (`GND`)** to **Arduino `GND`** (common ground) and to all MG995 brown/black ground wires.
3. **0.96-inch I2C OLED Power (`VCC` / `GND`):**
   - Connect OLED `GND` to Arduino `GND`.
   - **Verify the OLED PCB/datasheet voltage rating before connecting `VCC`:** connect to Arduino `5V` only if the module has an onboard 3.3V regulator rated for 5V; otherwise use `3.3V`.
4. **HC-SR04 Ultrasonic Power (`VCC` / `GND`):**
   - Connect `VCC` to Arduino `5V` and `GND` to Arduino `GND` (after confirming the module is a standard 5V HC-SR04).

---

## 3. Pin Conflicts, Reserved Pins & Unsupported Hardware Audit

- **USB Serial Pins `0` (RX) and `1` (TX):**
  - Verified blocked in both firmware (`isValidDigitalOrAnalogPin(pin)` requires `2 <= pin <= 19`) and Python (`emma_hardware.py`, `servo_controller.py`, `sensor_controller.py`). They cannot be assigned to servos or HC-SR04.
- **Uno Hardware I2C Pins `A4` (`18`, SDA) and `A5` (`19`, SCL):**
  - Used by `Wire` for the 0.96" I2C OLED (`I2C_SCAN`, `DISPLAY_INIT`).
  - Firmware prevents pin conflicts in both directions:
    - If OLED is initialized first, `SERVO_INIT` and `ULTRASONIC_INIT` reject pins `18` and `19` with `ERR:PIN_RESERVED_I2C`.
    - If a servo or ultrasonic sensor already uses pin `18` or `19`, `I2C_SCAN` and `DISPLAY_INIT` reject with `ERR:I2C_PINS_IN_USE`.
  - **Safe usable pool for servos + HC-SR04 on Uno R3 (when using I2C OLED):** Digital pins **`2–13`** and Analog pins **`A0–A3` (`14–17`)** — noting `D13` also drives `LED_BUILTIN` (`LED_ON`/`LED_OFF`/`STOP`).
- **Duplicate Pin Checks:**
  - Firmware enforces unique pins across up to `EMMA_MAX_SERVOS = 6` slots and between servos and HC-SR04 (`ERR:PIN_ALREADY_IN_USE`), and requires `TRIG != ECHO`.
- **OLED Controller & Address Constraints:**
  - `emma_arduino.ino` uses `Adafruit_SSD1306` (`128×64`) and `parseI2CAddress()` accepts only `0x3C` or `0x3D` (`ERR:INVALID_DISPLAY_ADDR`). If your 0.96" OLED uses a different controller (such as SH1106) or address, it is not supported by the current `Adafruit_SSD1306` driver.
- **Configured Angle Limits (Software Defaults, Not Verified Mechanical Calibration):**
  - Default limits in `config/settings.py` and `.env.example` are `min_angle=45`, `max_angle=135`, `neutral_angle=90`, `speed=30.0 deg/s`, `timeout=5.0s` (with `LEFT_HAND_ACTIVE_ANGLE=120`, `RIGHT_HAND_ACTIVE_ANGLE=60`, `HEAD_LEFT_ANGLE=120`, `HEAD_RIGHT_ANGLE=60`). Mechanical limits must still be verified unloaded per joint.

---

## 4. Existing Physical Test Commands & Expected Terminal Responses

> **Prerequisite for all commands below:** Close Arduino IDE Serial Monitor so `COM5` is free, and run from `c:\Users\vivek\OneDrive\Desktop\robo project\EMMA_AI_ROBOT`.

### Test A — USB Serial Communication (Phase 6 — *Already Passed*)
```powershell
.\.venv\Scripts\python.exe -m tests.test_arduino_connection --port COM5
```
Expected terminal response (from `tests/test_arduino_connection.py` L258–283):
```text
Connecting to Arduino on COM5 at 115200 baud...
1) Sending PING...
   Received: PONG
2) Sending LED_ON...
   Received: OK:LED_ON
3) Sending LED_OFF...
   Received: OK:LED_OFF
4) Sending STOP...
   Received: OK:STOP
Arduino Phase 6 serial communication test PASSED.
Disconnected from Arduino.
```

### Test B1 — I2C Bus Address Scan (Phase 8 OLED Pre-Check)
```powershell
.\.venv\Scripts\python.exe -m tests.test_display_controller --port COM5 --scan
```
Expected terminal response (from `tests/test_display_controller.py` L262–265):
```text
Detected I2C addresses: ['0x3C']
```
*(Or `['0x3D']` depending on your module, or `Detected I2C addresses: NONE` if no I2C device responds.)*

### Test B2 — 0.96" I2C OLED Display Test (Phase 8)
```powershell
.\.venv\Scripts\python.exe -m tests.test_display_controller --port COM5
```
*(Auto-scans if `--addr` is omitted; or pass `--addr 0x3C` / `--addr 0x3D`.)*  
Expected terminal response (from `tests/test_display_controller.py` L267–283):
```text
OLED initialized at 0x3C. Updating status fields...
Check the 0.96" OLED screen for 'EMMA AI ROBOT' and status rows.
```
*(Note: The physical OLED header renders `EMMA AI` as implemented in `emma_arduino.ino` L105.)*

### Test C — HC-SR04 Ultrasonic Sensor Test (Phase 8)
*(Replace `<TRIG_PIN>` and `<ECHO_PIN>` with your verified free pins in `2–17`, avoiding `0`, `1`, `18`/`A4`, `19`/`A5`, and servo pins.)*
```powershell
.\.venv\Scripts\python.exe -m tests.test_sensor_controller --port COM5 --trig <TRIG_PIN> --echo <ECHO_PIN>
```
Expected terminal response (from `tests/test_sensor_controller.py` L212–221):
```text
HC-SR04 initialized on TRIG=<TRIG_PIN>, ECHO=<ECHO_PIN>. Taking 5 readings:
  [1/5] Distance: <XX.X> cm (CLEAR)
  [2/5] Distance: <XX.X> cm (OBSTACLE!)
  ...
```
*(If out of `2–400 cm` range or disconnected, prints `Sensor timeout / out of range`.)*

### Test D — Single Unloaded MG995 Servo Test (Phase 7)
*(Only after external 5–6V supply, common `GND`, sensor shield jumper check, unloaded horn, and verified `<SERVO_PIN>`.)*
```powershell
.\.venv\Scripts\python.exe -m tests.test_servo_controller --port COM5 --pin <SERVO_PIN>
```
Expected terminal response (from `tests/test_servo_controller.py` L336–378):
```text
=== MG995 SINGLE-SERVO HARDWARE SAFETY CHECK ===
Verify BEFORE continuing:
  1) MG995 power is from an external regulated 5-6V supply (NOT Arduino 5V).
  2) External supply GND and Arduino GND are connected together.
  3) Only ONE unloaded MG995 servo is connected to pin <SERVO_PIN>
Type 'yes' to run the conservative test sweep: yes
Initialized SERVO_1 on pin <SERVO_PIN> at neutral 90°.
Conservative sweep completed and returned to neutral.
Servos stopped/detached and Arduino disconnected.
```

### Test E — Phase 10 System Health Check (Optional Hardware + Vision)
```powershell
.\.venv\Scripts\python.exe emma_main.py --check --enable-hardware
```
Expected terminal response (from `emma_main.py` L325–379):
```text
=== EMMA AI ROBOT — SYSTEM HEALTH CHECK (PHASE 10) ===
[1/6] Config & .env: PASS
[2/6] Local Memory: PASS (...)
[3/6] Emotion & Intents: PASS (emotion=calm, STOP intent=STOP)
[4/6] Voice Module: PASS (microphone detected=..., text fallback available)
[5/6] Vision Module: PASS (Haar detector=True, registered profiles=...)
[Hardware] Connected to Arduino on COM5 (PING -> PONG).
...
[6/6] Arduino Hardware: PASS (Arduino is connected, ..., mood is calm.)
=== SYSTEM CHECK COMPLETE ===
```

---

## 5. Safest Next Physical Test to Perform

After your successful Phase 6 serial test on `COM5`, the **safest next physical test** is **Test B1 (`--scan`) followed by Test B2 (0.96" I2C OLED display)** — **after** you check the back of the OLED PCB to confirm its `VCC` voltage rating (`3.3V` vs `5V` onboard regulator) and SSD1306 controller:

- **Why this is safest:**
  1. It uses **no moving parts** and draws minimal current (no external high-current 5–6V MG995 power supply needed yet).
  2. Its signal pins are already fixed on the Uno R3 (`SDA → A4`, `SCL → A5`), so there is no guesswork about pin assignments.
  3. Running `--scan` first safely checks whether the module responds at `0x3C` or `0x3D` without assuming the address.
- **Second safest test (before any MG995 servo):** **Test C (HC-SR04 Ultrasonic Sensor)** on two verified free digital pins (avoiding `0`, `1`, `A4`, `A5`, and `D13`), before connecting external 5–6V servo power for **Test D (one unloaded MG995 servo)**.
