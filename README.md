# EMMA AI Humanoid Robot

A brand-new AI humanoid robot project built from scratch using Python (Windows PC) and Arduino Uno R3.

> **Current Status:** Phase 7 — MG995 Servo Control & Safety System (Mocked tests implemented; physical servo test pending verified power wiring and hardware)

## Hardware Inventory

- 2x Arduino Uno R3 boards *(only 1 used initially; second reserved for future expansion)*
- MG995 servo motors
- 2.8-inch TFT LCD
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
- **Phase 8:** Integrate ultrasonic sensor and TFT display
- **Phase 9:** Connect voice commands to physical movements
- **Phase 10:** Complete integration and testing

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
