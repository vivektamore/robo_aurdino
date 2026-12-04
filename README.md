# EMMA AI Humanoid Robot

A brand-new AI humanoid robot project built from scratch using Python (Windows PC) and Arduino Uno R3.

> **Current Status:** Phase 10 — Complete System Integration & Testing Ready (Mocked tests implemented; step-by-step physical hardware verification guide below)

## Hardware Inventory

- 2x Arduino Uno R3 boards *(only 1 used initially; second reserved for future expansion)*
- MG995 servo motors
- 0.96-inch I2C OLED display (128×64 pixels, controller/voltage verified before wiring)
- Microphone
- 3W speaker
- PAM8403 audio amplifier
- HC-SR04 ultrasonic sensor
- IR sensor
- Arduino sensor shield
- External regulated 5–6V servo power supply
- Laptop built-in camera

## Critical Safety & Engineering Rules

1. **Servo Power Safety:** Never power MG995 servo motors from the Arduino 5V pin. Always use an external regulated 5–6V power supply and connect a common ground (`GND`) between the external power supply and the Arduino.
2. **No Assumed Pinouts:** Do not assume or hardcode Arduino pin numbers until hardware wiring is planned and verified.
3. **Command Validation & Emergency STOP:** Every hardware command must be validated before execution, and an emergency `STOP` mechanism must be available at all times.
4. **API Key Security:** Never commit `.env` or real API keys. Store secrets only in a local `.env` file based on `.env.example`.
5. **Separation of Concerns:** Keep Arduino C++ firmware (`arduino/`) strictly separated from Python application code.
6. **Phased Testing:** Build and test each module individually before integrating.

## Project Structure

```text
EMMA_AI_ROBOT/
│
├── emma_main.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
│
├── ai/
│   └── emma_brain.py
│
├── voice/
│   └── emma_voice.py
│
├── memory/
│   └── emma_memory.py
│
├── vision/
│   ├── emma_vision.py
│   ├── face_detection.py
│   └── face_recognition.py
│
├── emotion/
│   └── emma_emotion.py
│
├── gestures/
│   └── emma_gestures.py
│
├── hardware/
│   ├── emma_hardware.py
│   ├── servo_controller.py
│   ├── movement_controller.py
│   ├── sensor_controller.py
│   └── display_controller.py
│
├── arduino/
│   └── emma_arduino/
│       └── emma_arduino.ino
│
├── config/
│   └── settings.py
│
└── tests/
```

## Development Phases

- **Phase 1:** Create project architecture and documentation *(Completed)*
- **Phase 2:** Configure Python environment and dependencies *(Completed)*
- **Phase 3:** Build AI conversation and voice system *(Implemented; run on PC to verify live mic/speaker hardware)*
- **Phase 4:** Build memory system *(Implemented & tested locally in `memory/emma_memory.json`)*
- **Phase 5:** Integrate laptop camera and face recognition *(Completed locally; physical camera verification pending user test)*
- **Phase 6:** Build Arduino firmware and USB serial communication *(Implemented; mocked serial tests pass, physical PING/PONG pending Arduino connection)*
- **Phase 7:** Integrate MG995 servo motors and movement commands *(Implemented; mocked servo tests pass, physical test pending external 5–6V wiring & pin verification)*
- **Phase 8:** Integrate HC-SR04 ultrasonic sensor and 0.96-inch I2C OLED display *(Implemented; mocked tests pass, physical hardware verification pending)*
- **Phase 9:** Connect voice commands to physical movements *(Implemented; mocked integration tests pass, physical multi-servo testing pending wiring & calibration)*
- **Phase 10:** Complete integration and testing *(Implemented with `--check`, `EmmaEmotion`, single-shot vision integration, and full test suite)*

## Vision: Face Registration & Recognition (Phase 5)

All face data is stored **strictly locally** inside `vision/known_faces/` (gitignored) and is never uploaded to external services. Always obtain explicit consent from any person before registering their face.

### Commands (Run from `EMMA_AI_ROBOT/`)

- **Register a person** (prompts for explicit consent, then captures multiple samples from the built-in camera):
  ```powershell
  .\.venv\Scripts\python.exe -m vision.face_recognition register "Your Name" --samples 5
  ```
- **List registered profiles:**
  ```powershell
  .\.venv\Scripts\python.exe -m vision.face_recognition list
  ```
- **Delete a registered profile (by name or profile ID):**
  ```powershell
  .\.venv\Scripts\python.exe -m vision.face_recognition delete "Your Name"
  ```
- **Run live camera detection & recognition** (shows registered name or `Unknown`; press **`Q`** to quit):
  ```powershell
  .\.venv\Scripts\python.exe -m vision.emma_vision
  ```
- **Run automated unit tests:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests -v
  ```

### Accuracy & Limitations

Local OpenCV Haar Cascade detection and lightweight grayscale embedding matching are **not guaranteed** to recognize every face reliably under all conditions:
- **Lighting:** Dim light, harsh shadows, or strong backlighting changes facial contrast and lowers match confidence.
- **Camera Angle & Distance:** Turning your head sideways, tilting up/down, or sitting too far from the webcam reduces similarity.
- **Threshold (`FACE_RECOGNITION_THRESHOLD`):** Controlled in `.env` (default `0.78`). Raising the threshold reduces false matches (more `"Unknown"` labels), while lowering it accepts more variation at a higher risk of misidentification.

## Arduino Firmware & USB Serial Setup (Phase 6)

> **Safety Note:** Connect **only one Arduino Uno R3** via USB for Phase 6. Do **not** connect or power MG995 servo motors yet, and never power MG995 servos from the Arduino `5V` pin.

### 1. Find Your Arduino COM Port in Windows Device Manager

1. Plug one Arduino Uno R3 into your Windows laptop using the USB cable.
2. Right-click the Windows **Start** button and select **Device Manager**.
3. Expand **Ports (COM & LPT)**.
4. Look for **Arduino Uno (COMx)** (or **USB-SERIAL CH340 (COMx)** on clone boards) and note the port number (for example, `COM3`).

### 2. Upload Firmware Using Arduino IDE

1. Open **Arduino IDE** on your Windows PC.
2. Click **File → Open...** and select `arduino/emma_arduino/emma_arduino.ino`.
3. Select **Tools → Board → Arduino AVR Boards → Arduino Uno**.
4. Select **Tools → Port → COMx** (matching the port from Device Manager).
5. Click **Upload** (the right-arrow button) and wait for **"Done uploading"**.
6. *(Optional check in Arduino IDE)*: Open **Tools → Serial Monitor**, set baud rate to **`115200`** and line ending to **Newline**, then send `PING` — the board should reply `PONG`. **Close Serial Monitor** before running Python (only one program can open a COM port at a time).

### 3. Configure `.env` and Test from Python

1. In your local `.env` file (copied from `.env.example`), set your port and baud rate:
   ```ini
   ARDUINO_PORT=COM3
   ARDUINO_BAUD_RATE=115200
   ```
2. Run the automated mocked unit tests (works without hardware connected):
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests\test_arduino_connection.py -v
   ```
3. Once your Arduino Uno R3 is connected and flashed, run the standalone physical connection test:
   ```powershell
   .\.venv\Scripts\python.exe -m tests.test_arduino_connection --port COM3
   ```
   *(Replace `COM3` with your actual port from Device Manager.)* This verifies `PING` → `PONG`, `LED_ON`, `LED_OFF`, and `STOP`.

## MG995 Servo Control & Safety Setup (Phase 7)

### 1. Wiring Prerequisites (READ BEFORE CONNECTING ANY SERVO)

1. **External Regulated 5–6V Power Supply Only:** Never power MG995 servos from the Arduino Uno's `5V` pin or laptop USB port—high current draw can reset or damage your Arduino/USB port.
2. **Common Ground (`GND`):** Connect the negative (`-` / `GND`) terminal of your external 5–6V power supply directly to an Arduino `GND` pin (and sensor shield `GND`).
3. **Sensor Shield Power Jumper Check:** Check your exact sensor shield model before powering on. If your shield has a `SEL` / `VCC` jumper connecting servo `V+` to Arduino `5V`, **remove that jumper** so the external 5–6V supply powers only the servo `V+` rail.
4. **Verify Pin Assignment:** Inspect your sensor shield silk-screen labels and choose a free digital/PWM signal pin (`2–13` or `A0–A5`; never pins `0` or `1`). Do not guess or assume pin numbers.
5. **Start Unloaded:** Remove any robot arm/head mechanical load from the MG995 horn for the very first test.

### 2. Configuration (`.env`)

Configure your verified pin and conservative limits in `.env` (copied from `.env.example`):

```ini
SERVO_DEFAULT_PIN=9
SERVO_MIN_ANGLE=45
SERVO_MAX_ANGLE=135
SERVO_NEUTRAL_ANGLE=90
SERVO_DEFAULT_SPEED=30.0
SERVO_MOVE_TIMEOUT_SECONDS=5.0
```

To expand to multiple servos later, set `SERVO_CONFIG_JSON` in `.env` with a JSON list of servo objects (`servo_id`, `pin`, `min_angle`, `max_angle`, `neutral_angle`).

### 3. Testing Commands

1. **Upload Updated Phase 7 Firmware:** Re-upload `arduino/emma_arduino/emma_arduino.ino` via Arduino IDE (`115200` baud) so the board supports `SERVO_INIT`, `SERVO_MOVE`, `SERVO_STOP`, `SERVO_STATUS`, and `STOP`.
2. **Run Automated Mocked Unit Tests** *(safe without hardware)*:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests\test_servo_controller.py -v
   ```
3. **Run Single Unloaded MG995 Hardware Test** *(only after verifying external 5–6V power, common GND, and pin number)*:
   ```powershell
   .\.venv\Scripts\python.exe -m tests.test_servo_controller --port COM3 --pin 9
   ```
   Replace `COM3` and `9` with your verified COM port and signal pin. The script asks for explicit `yes` confirmation, initializes at `90°`, performs a small `±15°` sweep, returns to `90°`, and sends `STOP` to detach on exit.

### 4. Troubleshooting

- **Servo jitters or Arduino disconnects/resets mid-move:** Your servo is drawing too much current or sharing the Arduino `5V` rail. Stop immediately, verify the external 5–6V supply current rating (≥2A for an unloaded/light MG995, higher under load), and confirm common `GND` is tight.
- **Servo does not move at all:** Confirm the external 5–6V power supply is switched on, the signal wire is on the exact configured pin, and `ARDUINO_PORT` matches Device Manager (with Arduino Serial Monitor closed).
- **`ERR:STOPPED` returned:** An emergency `STOP` was issued and servos were detached. Re-run `initialize_servos()` once safe to resume.
- **`ServoConfigError: No valid Arduino pin configured`:** `SERVO_DEFAULT_PIN` is blank by design until you specify your verified pin.

## Ultrasonic Sensor & 0.96" I2C OLED Setup (Phase 8)

### 1. Hardware Wiring & Voltage Safety

#### A. 0.96-inch 128×64 I2C OLED Display (Verify Specs First)
- **Verify Before Connecting:**
  1. Check your specific OLED module's PCB label/datasheet to confirm whether `VCC` accepts **5V** (onboard 3.3V regulator) or requires **3.3V only**. Do **not** assume 5V tolerance without checking.
  2. Confirm the controller IC is **SSD1306** (e.g. not SH1106) before using the `Adafruit SSD1306` library.
- **Wiring (Arduino Uno R3):**
  - `GND` → Arduino `GND`
  - `VCC` → Verified compatible supply (`5V` only if onboard regulator supports 5V, otherwise `3.3V`)
  - `SCL` → Arduino `A5` (pin `19` / Sensor Shield I2C `SCL`)
  - `SDA` → Arduino `A4` (pin `18` / Sensor Shield I2C `SDA`)
- **Pin note:** Do **not** assign pins `18` (`A4`) or `19` (`A5`) to servos or the ultrasonic sensor when using the I2C OLED.

#### B. HC-SR04 Ultrasonic Distance Sensor
- `VCC` → Arduino `5V`
- `GND` → Arduino `GND`
- `TRIG` → Configurable free digital pin (set `ULTRASONIC_TRIG_PIN` in `.env`; avoid `0`, `1`, `A4`, `A5`, and your servo pin)
- `ECHO` → Configurable free digital pin (confirm your module is standard 5V HC-SR04 so `ECHO` is compatible with Arduino Uno R3)

### 2. Required Arduino IDE Libraries & Firmware Upload

1. After confirming your OLED controller is **SSD1306**, open **Sketch → Include Library → Manage Libraries...** in Arduino IDE.
2. Install **`Adafruit SSD1306`** and **`Adafruit GFX Library`**.
3. Re-upload `arduino/emma_arduino/emma_arduino.ino` (`115200` baud) to your Arduino Uno R3 and close Serial Monitor afterward.

### 3. Configuration (`.env`) & Separate Testing Instructions

Optional `.env` settings (leave pins/address blank until verified):
```ini
ULTRASONIC_TRIG_PIN=
ULTRASONIC_ECHO_PIN=
ULTRASONIC_OBSTACLE_CM=25.0
OLED_I2C_ADDRESS=
```

1. **Run automated mocked tests (no hardware required):**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests\test_sensor_controller.py tests\test_display_controller.py -v
   ```
2. **Test the HC-SR04 Ultrasonic Sensor separately** *(replace `COM3`, `6`, `7` with your verified port and pins)*:
   ```powershell
   .\.venv\Scripts\python.exe -m tests.test_sensor_controller --port COM3 --trig 6 --echo 7
   ```
3. **Scan the I2C bus first to check the OLED's actual address (without assuming `0x3C`):**
   ```powershell
   .\.venv\Scripts\python.exe -m tests.test_display_controller --port COM3 --scan
   ```
4. **Test the 0.96" I2C OLED separately** *(auto-scans address if `--addr` is omitted, or pass `--addr 0x3C` / `0x3D`)*:
   ```powershell
   .\.venv\Scripts\python.exe -m tests.test_display_controller --port COM3
   ```

## Voice-Controlled Movements Setup & Calibration (Phase 9)

### 1. Supported Voice Commands

| Structured Intent | Example Spoken / Typed Phrases |
| :--- | :--- |
| `STOP` *(highest priority)* | `"stop"`, `"emergency stop"`, `"halt"`, `"freeze"`, `"stop moving"`, `"stop Emma"` |
| `MOVE_LEFT_HAND` | `"move left hand"`, `"raise your left hand"`, `"wave left arm"` |
| `MOVE_RIGHT_HAND` | `"move right hand"`, `"raise your right hand"`, `"wave right arm"` |
| `LOOK_LEFT` | `"look left"`, `"turn your head left"`, `"head left"` |
| `LOOK_RIGHT` | `"look right"`, `"turn your head right"`, `"head right"` |
| `RETURN_TO_NEUTRAL` | `"return to neutral"`, `"center yourself"`, `"reset position"` |
| `CHECK_DISTANCE` | `"check distance"`, `"what is the distance"`, `"check obstacle"` |
| `CHECK_STATUS` | `"check status"`, `"system status"`, `"robot status"` |

General questions still go to OpenAI (`EmmaBrain`), and AI-generated text is **never** executed as hardware commands.

### 2. Multi-Servo Hardware Configuration (`.env`)

All servo pins and neutral positions are **configurable** (left blank until verified):

```ini
LEFT_HAND_PIN=
LEFT_HAND_MIN_ANGLE=45
LEFT_HAND_MAX_ANGLE=135
LEFT_HAND_NEUTRAL_ANGLE=90
LEFT_HAND_ACTIVE_ANGLE=120

RIGHT_HAND_PIN=
RIGHT_HAND_MIN_ANGLE=45
RIGHT_HAND_MAX_ANGLE=135
RIGHT_HAND_NEUTRAL_ANGLE=90
RIGHT_HAND_ACTIVE_ANGLE=60

HEAD_PIN=
HEAD_MIN_ANGLE=45
HEAD_MAX_ANGLE=135
HEAD_NEUTRAL_ANGLE=90
HEAD_LEFT_ANGLE=120
HEAD_RIGHT_ANGLE=60
```

### 3. Servo Calibration Instructions (Before Attaching Limbs)

1. Verify your **external regulated 5–6V power supply** (capable of supplying all 3 MG995 servos simultaneously) and **common `GND`** to Arduino `GND`. Never power MG995 servos from Arduino `5V`.
2. Test **one servo at a time without mechanical load** using `tests.test_servo_controller` to find its exact safe `MIN_ANGLE`, `MAX_ANGLE`, `NEUTRAL_ANGLE`, and target angle.
3. Only after each joint moves smoothly without binding, attach the physical horns/arms/head and save those calibrated angles into `.env`.

### 4. Safe Operating & Testing Commands

- **Hardware is disabled by default:** Running `emma_main.py` normally does **not** connect to Arduino or move servos.
- **No automatic movement on startup or unknown faces:** Even with `--enable-hardware`, servos stay at neutral without automatic sweeps, and unknown faces never trigger movement.
- **Run Phase 9 unit & mocked integration tests (no hardware required):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_voice_movements.py tests\test_phase9_integration.py -v
  .\.venv\Scripts\python.exe -m tests.test_phase9_integration --mode mocked
  .\.venv\Scripts\python.exe -m tests.test_phase9_integration --mode disabled
  ```
- **Run EMMA with voice + hardware opt-in** *(only after wiring & calibration are verified)*:
  ```powershell
  .\.venv\Scripts\python.exe emma_main.py --mode auto --enable-hardware
  ```
  Say **`stop`** / **`emergency stop`** anytime to detach all servos immediately, or **`stop Emma`** / **`Ctrl+C`** to stop hardware and exit.

### 5. Troubleshooting

- **"Arduino is not connected" when giving a voice command:** Pass `--enable-hardware` when starting `emma_main.py`, verify `ARDUINO_PORT` in `.env`, and close Arduino Serial Monitor.
- **"Another movement is still running":** Wait for the current smooth movement to finish, or say **`stop`** to cancel immediately.
- **"Ultrasonic reading is invalid or timed out":** Check `ULTRASONIC_TRIG_PIN`, `ULTRASONIC_ECHO_PIN`, and wiring—EMMA will **not** assume the path is clear on invalid sensor data.
- **Servos reset or stutter when moving multiple joints:** Your external 5–6V supply current is too low for simultaneous MG995 loads, or common `GND` is loose.

## Complete System Check & Step-by-Step Verification (Phase 10)

1. **Run the complete automated test suite (no hardware needed):**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests -v
   ```
2. **Run EMMA's built-in 6-part system health check:**
   ```powershell
   .\.venv\Scripts\python.exe emma_main.py --check
   ```
   Add `--enable-vision` to include a single built-in camera snapshot check, and `--enable-hardware` (on the PC with your flashed Arduino connected) to verify `PING`/`PONG` and configured pins.
3. **Run the full integrated EMMA loop:**
   - Software-only (AI + Voice + Memory + Emotion):
     ```powershell
     .\.venv\Scripts\python.exe emma_main.py --mode auto
     ```
   - Full robot (after verifying all physical wiring, external 5–6V servo supply, common `GND`, OLED voltage/controller, and calibrated joint limits in `.env`):
     ```powershell
     .\.venv\Scripts\python.exe emma_main.py --mode auto --enable-hardware --enable-vision
     ```
