# EMMA Robot — Current Setup & Practical Plan

A brief overview of **what is physically connected and active**, **what extra modules already exist in code**, and **what we can realistically enable next using only the current hardware**.

---

## 1. Physical Hardware We Have (`COM5`)

| Component | Pin / Port | Current Role |
|---|---|---|
| Arduino Uno R3 + Sensor Shield V5.0 | USB `COM5` (`115200` baud) | Main hardware controller |
| `HEAD` Servo (MG995 `180°`) | `SVG 09` (`pin 9`) | Positional left / right / straight (`70°`–`110°`, neutral `90°`) |
| `LEFT_HAND` Servo (MG995 `360°`) | `SVG 10` (`pin 10`) | Timed-pulse raise / wave (`0.12s`), detached when idle |
| `RIGHT_HAND` Servo (MG995 `360°`) | `SVG 11` (`pin 11`) | Timed-pulse raise / wave (`0.28s`), detached when idle |
| HC-SR04 Ultrasonic Sensor | `TRIG=D6`, `ECHO=D7` | Obstacle detection (`<10 cm` blocks moves, `<25 cm` warns) |
| 0.96" SSD1306 I2C OLED | `SDA=A4`, `SCL=A5` (`0x3C`) | Shows `CONN`, `DIST`, `WARN`, `SERVO`, `MODE` |
| Laptop Mic, Speaker & Webcam | PC (`en-IN`, `CAMERA_INDEX=0`) | Voice input (`SpeechRecognition`), TTS (`pyttsx3`), camera |

*(Servos use external `5–6V` power with common `GND` and Sensor Shield `SEL` jumper OFF.)*

---

## 2. Code Modules vs. What Is Actually Used Right Now

- **Active in normal voice/text run (`emma_main.py --enable-hardware --mode voice`):**
  - **Voice + AI + Memory:** `voice/emma_voice.py`, `ai/emma_brain.py`, `memory/emma_memory.py`
  - **Voice-to-Motion Allowlist:** `gestures/emma_gestures.py` (parses English & Hinglish spoken commands like `look left`, `wave hand both`, `left hath upar karo`, `stop`)
  - **Hardware / Display / Safety:** `hardware/servo_controller.py`, `hardware/movement_controller.py`, `hardware/sensor_controller.py`, `hardware/display_controller.py`
- **Built in repo, only partially used or separate right now:**
  - **`emotion/emma_emotion.py`:** Tracks `calm`, `happy`, `curious`, `alert`, `helpful` in Python memory only — **not yet displayed on the OLED** or expressed with head/hand gestures.
  - **`vision/emma_vision.py`, `vision/face_detection.py`, `vision/face_recognition.py`:** Uses the laptop webcam. With `--enable-vision`, it only runs **once at startup** (recognizes registered faces or stays calm on unknown faces) and does not run during voice commands.
  - **`vision/hand_gesture.py`:** Camera wave detection only runs in a separate mode (`--gesture-vision`), not together with `--mode voice`.

---

## 3. Practical Plan (Using Only Existing Hardware)

### Step 1 — Keep Core Voice + Motion + Obstacle + OLED Stable *(Ready Now)*
- Keep using:
  ```powershell
  .\.venv\Scripts\python.exe emma_main.py --enable-hardware --mode voice
  ```
- Optional improvement: run an automatic periodic `check distance` check before movements so obstacle blocking stays fresh without manually saying `"check distance"`.

### Step 2 — Show `emotion` on the Existing 0.96" OLED *(No New Hardware)*
- Currently the OLED displays `CONN`, `DIST`, `WARN`, `SERVO`, `MODE`.
- **Plan:** Add/replace a compact mood indicator (`MOOD: HAPPY / ALERT / CALM`) or simple OLED eyes on `0x3C` driven by `EmmaEmotion` (`emotion/emma_emotion.py`), plus optional subtle `HEAD` look-center/happy-wave reactions when triggered explicitly.

### Step 3 — Use Face Recognition Inside the Voice Loop *(Laptop Webcam)*
- Currently `--enable-vision` only checks your webcam once at startup.
- **Plan:**
  1. Register known user faces into `vision/known_faces/` using `vision/face_recognition.py` (with consent).
  2. Add voice intents in `gestures/emma_gestures.py` + `emma_main.py` such as `"who am I"` / `"check camera"` / `"register my face"` so EMMA takes a quick camera snapshot on command, greets the recognized person by name, and updates OLED/emotion without needing a separate script.

### Step 4 — Optional Unified Gesture + Voice Mode *(Laptop Webcam)*
- Right now `--gesture-vision` (camera wave → `wave_hello`) and `--mode voice` are separate modes.
- **Plan:** Keep them separate while testing stability, then optionally add a lightweight voice toggle (`"watch for wave"`) or background camera check if you want EMMA to wave back visually during voice chat.
