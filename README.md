# EMMA AI Humanoid Robot

A brand-new AI humanoid robot project built from scratch using Python (Windows PC) and Arduino Uno R3.

> **Current Status:** Phase 1 — Project Architecture & Documentation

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
- **Phase 2:** Configure Python environment and dependencies
- **Phase 3:** Build AI conversation and voice system
- **Phase 4:** Build memory system
- **Phase 5:** Integrate laptop camera and face recognition
- **Phase 6:** Build Arduino firmware and USB serial communication
- **Phase 7:** Integrate MG995 servo motors and movement commands
- **Phase 8:** Integrate ultrasonic sensor and TFT display
- **Phase 9:** Connect voice commands to physical movements
- **Phase 10:** Complete integration and testing
