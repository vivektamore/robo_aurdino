"""Main entry point for EMMA AI Humanoid Robot (Phases 3–10 Complete Integration).

Runs a safe modular loop:
1. Listen to the user (microphone speech-to-text, or typed text fallback).
2. Check STOP / exit commands first (priority over normal AI conversation).
3. Route allowlisted physical/sensor/status voice intents through validated
   MovementController / SensorController / DisplayController modules (when
   hardware is enabled and connected).
4. Update EMMA's local emotion state and optionally run a single-snapshot
   camera check when `--enable-vision` is requested (never moving servos
   automatically on startup or on unknown faces).
5. Route general conversation & memory requests to EmmaBrain (OpenAI replies
   are NEVER executed as hardware commands).
6. Support `--check` to run a full subsystem readiness diagnostic.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from ai.emma_brain import (
    EmmaBrain,
    EmmaBrainConfigError,
    EmmaBrainError,
)
from ai.weather import extract_weather_city, fetch_weather_report
from config.settings import EmmaSettings, load_settings
from emotion.emma_emotion import EmmaEmotion
from gestures.emma_gestures import (
    VoiceIntent,
    extract_registration_name,
    recognize_voice_intent,
    validate_voice_intent,
)
from hardware.display_controller import DisplayController, DisplayControllerError
from hardware.oled_face_engine import OledFaceEngine, resolve_distance_display_state
from hardware.emma_hardware import (
    ArduinoConnectionError,
    ArduinoHardwareError,
    EmmaHardware,
)
from hardware.movement_controller import (
    MovementConflictError,
    MovementController,
    build_joint_servo_configs,
)
from hardware.sensor_controller import (
    SensorController,
    SensorControllerError,
    classify_distance,
)
from hardware.servo_controller import (
    ServoController,
    ServoControllerError,
    ServoEmergencyStopError,
    ServoTimeoutError,
)
from games.emma_games import (
    play_reflex_duel,
    play_stone_paper_scissors,
    play_trivia_quiz,
)
from memory.emma_memory import EmmaMemory
from vision.emma_vision import EmmaVision, EmmaVisionError, load_face_detector
from vision.face_detection import recognize_single_snapshot
from vision.face_recognition import (
    ConsentRequiredError,
    DuplicateProfileError,
    FaceRecognitionError,
    list_registered_faces,
    register_face,
)
from voice.emma_voice import (
    EmmaVoice,
    EmmaVoiceError,
    is_exit_command,
    play_sound_effect,
)
from voice.music_player import (
    LocalAudioPlayer,
    find_matching_song,
)


class EmmaCommandDispatcher:
    """Safely routes allowlisted voice intents to EMMA's hardware controllers."""

    def __init__(
        self,
        hardware: Optional[EmmaHardware] = None,
        servo_controller: Optional[ServoController] = None,
        movement_controller: Optional[MovementController] = None,
        sensor_controller: Optional[SensorController] = None,
        display_controller: Optional[DisplayController] = None,
        emotion: Optional[EmmaEmotion] = None,
        face_engine: Optional[OledFaceEngine] = None,
        auto_ultrasonic: bool = False,
        camera_index: int = 0,
        snapshot_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        music_player: Optional[LocalAudioPlayer] = None,
        songs_dir: Optional[Path] = None,
        default_weather_city: Optional[str] = None,
    ) -> None:
        self.hardware = hardware
        self.servo_controller = servo_controller
        self.movement_controller = movement_controller
        self.sensor_controller = sensor_controller
        self.display_controller = display_controller
        self.emotion = emotion if emotion is not None else EmmaEmotion()
        self.face_engine = (
            face_engine
            if face_engine is not None
            else OledFaceEngine(display_controller=display_controller)
        )
        self.auto_ultrasonic: bool = bool(auto_ultrasonic)
        self.camera_index: int = max(0, int(camera_index))
        self._snapshot_fn = snapshot_fn
        self._sleep_fn: Callable[[float], None] = (
            sleep_fn
            if sleep_fn is not None
            else (getattr(servo_controller, "_sleep_fn", None) or time.sleep)
        )
        self.songs_dir: Optional[Path] = songs_dir
        self.music_player: LocalAudioPlayer = (
            music_player if music_player is not None else LocalAudioPlayer(songs_dir=songs_dir)
        )
        self.default_weather_city: Optional[str] = default_weather_city
        self.last_recognized_names: List[str] = []
        self._obstacle_blocked: bool = False
        self._obstacle_block_reason: str = ""
        self._awaiting_shoot_trigger: bool = False

    def _is_connected(self) -> bool:
        return bool(self.hardware is not None and self.hardware.is_connected)

    def _safe_update_display(
        self,
        warning_field: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Update OLED differentially when initialized; ignore display faults safely."""
        if self.display_controller is None:
            return
        if not self.display_controller.get_display_status().get("initialized"):
            return
        try:
            if kwargs:
                self.display_controller.update_status(**kwargs)
            if warning_field is not None:
                self.display_controller.update_field("WARN", warning_field)
            self.face_engine.sync()
        except (DisplayControllerError, ArduinoHardwareError):
            pass

    def emergency_stop(self) -> str:
        """Immediately halt all servos and any playing music."""
        self.music_player.stop()
        self.emotion.set_emotion("alert", "Emergency STOP triggered")
        self.face_engine.set_voice_state("STOP", emotion="alert", sync_now=False)
        if self.movement_controller is not None and self._is_connected():
            try:
                self.movement_controller.stop_all_movements()
                self._safe_update_display(
                    connection_status="ONLINE",
                    servo_status="STOPPED",
                    operating_mode="SAFE_STOP",
                )
                return "Emergency stop activated. All movements stopped."
            except ArduinoHardwareError as exc:
                self._safe_update_display(
                    connection_status="DISCONNECTED",
                    servo_status="STOPPED",
                    operating_mode="ERR_CONN",
                )
                return f"Emergency stop sent, but Arduino reported a connection error: {exc}"
        return "Emergency stop active. No hardware is currently connected."

    def handle_intent(self, intent: VoiceIntent) -> str:
        """Execute a validated VoiceIntent and return a spoken confirmation string."""
        intent_name = validate_voice_intent(intent)

        if intent_name == "STOP":
            return self.emergency_stop()

        if intent_name == "CHECK_STATUS":
            return self._handle_check_status()

        if intent_name == "CHECK_DISTANCE":
            return self._handle_check_distance()

        if intent_name == "CHECK_WEATHER":
            return self.perform_check_weather(user_text="")

        if intent_name == "CHECK_CAMERA":
            res = self.check_camera_and_greet(allow_head_greeting=True, force_greet=True)
            if res.get("greeting_message"):
                return str(res["greeting_message"])
            if res.get("unknown_count", 0) > 0:
                profiles = list_registered_faces()
                if not profiles:
                    return (
                        "I can see someone, but no faces are registered on this computer yet. "
                        "Say register my face to save your name."
                    )
                conf = res.get("best_confidence")
                print(f"[Vision] Unknown face match confidence={conf} (registered profiles={len(profiles)}).")
                return (
                    "I can see someone, but I do not recognize you yet. "
                    "Say register my face if you want me to remember you."
                )
            if res.get("error"):
                return f"I could not check the camera right now ({res['error']})."
            return "I checked the camera, but I do not see anyone in front of me right now."

        if intent_name == "OPEN_CAMERA":
            return self.open_camera_with_greetings(speak_fn=None)

        if intent_name == "TRACK_FACE":
            return self.track_face_copy_me(speak_fn=None)

        if intent_name == "INITIALIZE_SERVOS":
            return self.reinitialize_servos()

        if intent_name == "SCAN_ROOM":
            return self.run_scan_room()

        if intent_name == "MORNING_ROUTINE":
            return self.run_morning_routine()

        if intent_name == "HANDS_UP":
            return self.enter_hands_up_stance(speak_fn=None)

        if intent_name == "SHOOT_GAG":
            return self.fire_shoot_gag(speak_fn=None)

        if intent_name == "STOP_MUSIC":
            stopped = self.music_player.stop()
            self.face_engine.clear_activity(sync_now=False)
            self.face_engine.set_voice_state("WAITING", emotion=self.emotion.current_emotion, sync_now=False)
            self._safe_update_display(operating_mode="READY")
            return "Music stopped." if stopped else "No local music was playing right now."

        if intent_name == "SING_SONG":
            return self.perform_sing_and_dance(user_text="", speak_fn=None, brain=None)

        activity_specs = {
            "ACTIVITY_EXERCISE": ("EXERCISE", "EXERCISE", "curious", "Time for a quick workout! Lifting weights on screen!"),
            "ACTIVITY_TEA": ("TEA_TIME", "TEA_TIME", "happy", "Ah, enjoying a warm cup of tea!"),
            "ACTIVITY_READING": ("READING", "READING", "curious", "Catching up on the daily news!"),
            "ACTIVITY_EATING": ("EATING", "EATING", "happy", "Yum! Having a quick snack break!"),
            "ACTIVITY_PAINTING": ("PAINTING", "PAINTING", "happy", "Working on a masterpiece!"),
            "ACTIVITY_TV": ("WATCH_TV", "WATCH_TV", "curious", "Relaxing and watching my favorite show!"),
        }
        if intent_name in activity_specs:
            expr, mode_label, emo, reply = activity_specs[intent_name]
            self.emotion.set_emotion(emo, f"OLED animation {expr}")
            self.face_engine.set_activity(expr, duration_seconds=12.0, sync_now=False)
            self._safe_update_display(operating_mode=mode_label)
            return reply

        if intent_name == "NORMAL_FACE":
            had_hands_up = self._awaiting_shoot_trigger
            self._awaiting_shoot_trigger = False
            self.face_engine.clear_activity(sync_now=False)
            if (
                had_hands_up
                and self._is_connected()
                and self.movement_controller is not None
                and not self._obstacle_blocked
                and not (
                    self.servo_controller is not None
                    and self.servo_controller.emergency_stopped
                )
            ):
                try:
                    servos = self.movement_controller.get_movement_status().get("servos", {})
                    if any(sid in servos for sid in ("LEFT_HAND", "RIGHT_HAND")):
                        self.movement_controller.set_both_hands_pose(raised=False)
                except (
                    MovementConflictError,
                    ServoEmergencyStopError,
                    ServoTimeoutError,
                    ServoControllerError,
                    ArduinoHardwareError,
                ):
                    pass
            self.emotion.set_emotion("calm", "Returned to normal face")
            self.face_engine.set_voice_state("WAITING", emotion="calm", sync_now=False)
            self._safe_update_display(operating_mode="READY")
            return "Lowered hands and back to normal eyes." if had_hands_up else "Back to normal eyes."

        if intent_name in ("PLAY_RPS", "PLAY_REFLEX", "PLAY_QUIZ", "PLAY_GAME"):
            return (
                "Say play stone paper scissors, play reflex game, or play quiz inside "
                "interactive mode to start playing!"
            )

        if intent_name == "REGISTER_FACE":
            return (
                "Say register my face inside interactive mode so I can confirm consent "
                "and capture your face samples."
            )

        if not self._is_connected() or self.movement_controller is None:
            self._safe_update_display(connection_status="OFFLINE", operating_mode="NO_HW")
            return "Arduino is not connected. Movement commands cannot be executed."

        if (
            self.auto_ultrasonic
            and self.sensor_controller is not None
            and self.sensor_controller.get_sensor_status().get("initialized")
        ):
            self.refresh_ultrasonic_safety()

        if self._obstacle_blocked:
            self._safe_update_display(operating_mode="OBSTACLE")
            return (
                f"Movement blocked for safety ({self._obstacle_block_reason}). "
                "Clear the path and check distance first."
            )

        self._safe_update_display(operating_mode="MOVING")

        try:
            raw_lower = intent.raw_text.lower()
            servos_map = self.movement_controller.get_movement_status().get("servos", {})
            if intent_name == "MOVE_LEFT_HAND":
                if (
                    "wave" in raw_lower
                    and servos_map.get("LEFT_HAND", {}).get("continuous")
                ):
                    state = self.movement_controller.wave_hello(servo_id="LEFT_HAND")
                    self.face_engine.set_gaze("LEFT", sync_now=False)
                    msg = "Waved left hand!"
                else:
                    state = self.movement_controller.move_left_hand()
                    self.face_engine.set_gaze("LEFT", sync_now=False)
                    msg = f"Moved left hand to {state['current_angle']} degrees."
            elif intent_name == "MOVE_RIGHT_HAND":
                if (
                    "wave" in raw_lower
                    and servos_map.get("RIGHT_HAND", {}).get("continuous")
                ):
                    state = self.movement_controller.wave_hello(servo_id="RIGHT_HAND")
                    self.face_engine.set_gaze("RIGHT", sync_now=False)
                    msg = "Waved right hand!"
                else:
                    state = self.movement_controller.move_right_hand()
                    self.face_engine.set_gaze("RIGHT", sync_now=False)
                    msg = f"Moved right hand to {state['current_angle']} degrees."
            elif intent_name == "LOOK_LEFT":
                state = self.movement_controller.look_left()
                self.face_engine.set_gaze("LEFT", sync_now=False)
                msg = f"Turned head left to {state['current_angle']} degrees."
            elif intent_name == "LOOK_RIGHT":
                state = self.movement_controller.look_right()
                self.face_engine.set_gaze("RIGHT", sync_now=False)
                msg = f"Turned head right to {state['current_angle']} degrees."
            elif intent_name == "LOOK_STRAIGHT":
                state = self.movement_controller.look_straight()
                self.face_engine.set_gaze("CENTER", sync_now=False)
                msg = f"Looking straight ahead at {state['current_angle']} degrees."
            elif intent_name == "RETURN_TO_NEUTRAL":
                results = self.movement_controller.return_to_neutral()
                self.face_engine.set_gaze("CENTER", sync_now=False)
                count = len(results)
                msg = f"Returned {count} joint(s) to neutral position."
            elif intent_name == "WAVE_HELLO":
                state = self.movement_controller.wave_hello()
                servo_name = state.get("servo", {}).get("servo_id", "hand")
                self.emotion.set_emotion("happy", "Friendly hello wave")
                self.face_engine.set_voice_state("HELLO", emotion="happy", sync_now=False)
                msg = f"Hello! Nice to see you. Waved {servo_name.lower().replace('_', ' ')}."
            elif intent_name == "WAVE_BOTH_HANDS":
                self.movement_controller.wave_both_hands()
                self.emotion.set_emotion("happy", "Waved both hands")
                self.face_engine.set_voice_state("HELLO", emotion="happy", sync_now=False)
                msg = "Hello! I'm waving with both hands!"
            else:
                return f"Command '{intent_name}' is not supported."

            task_mode_map = {
                "MOVE_LEFT_HAND": "LEFT_HAND",
                "MOVE_RIGHT_HAND": "RIGHT_HAND",
                "LOOK_LEFT": "LOOK_LEFT",
                "LOOK_RIGHT": "LOOK_RIGHT",
                "LOOK_STRAIGHT": "LOOK_CENTER",
                "RETURN_TO_NEUTRAL": "NEUTRAL",
                "WAVE_HELLO": "WAVE_HELLO",
                "WAVE_BOTH_HANDS": "WAVE_BOTH",
            }
            mode_label = task_mode_map.get(intent_name, "VOICE_CTRL")
            self._safe_update_display(
                connection_status="ONLINE",
                servo_controller_status=self.movement_controller.get_movement_status(),
                operating_mode=mode_label,
            )
            return msg

        except ArduinoConnectionError as exc:
            self._safe_update_display(
                connection_status="OFFLINE",
                servo_status="DISCONNECTED",
                operating_mode="ERR_CONN",
            )
            return f"Arduino disconnected. Stopped movement commands: {exc}"
        except MovementConflictError:
            return "Another movement is still running. Please wait or say stop."
        except ServoEmergencyStopError:
            return "Movement is blocked because emergency stop is active."
        except ServoTimeoutError as exc:
            return f"Movement timed out safely: {exc}"
        except (ServoControllerError, ArduinoHardwareError) as exc:
            return f"Could not complete movement: {exc}"

    def refresh_ultrasonic_safety(self) -> Dict[str, Any]:
        """Read HC-SR04 distance, update obstacle block state, emotion, and OLED."""
        if not self._is_connected() or self.sensor_controller is None:
            return {
                "ok": False,
                "blocked": self._obstacle_blocked,
                "message": "Arduino or ultrasonic sensor is not connected. I cannot confirm the area is clear.",
            }

        try:
            dist_cm = self.sensor_controller.read_distance()
            zone = classify_distance(dist_cm)
            warning_cm = getattr(self.sensor_controller.settings, "ultrasonic_obstacle_cm", 25.0)
            dist_display = resolve_distance_display_state(
                dist_cm, valid_reading=True, warning_cm=warning_cm
            )
            obstacle = self.sensor_controller.is_obstacle_detected(distance_cm=dist_cm) or bool(
                zone["obstacle_detected"]
            )
            self._obstacle_blocked = bool(zone["movement_blocked"])
            self._obstacle_block_reason = zone["message"] if self._obstacle_blocked else ""
            self.emotion.update_from_sensor(
                obstacle_detected=bool(dist_display["obstacle_warning"]),
                valid_reading=True,
            )
            self.face_engine.update_safety_state(
                obstacle_alert=bool(dist_display["obstacle_warning"]),
                sensor_error=False,
                sync_now=False,
            )
            self.face_engine.set_emotion(self.emotion.current_emotion, sync_now=False)
            self._safe_update_display(
                connection_status="ONLINE",
                distance_cm=dist_cm,
                operating_mode=dist_display["mode_field"] or ("OBSTACLE" if obstacle else "SCAN_DIST"),
                warning_field=dist_display["warn_field"],
            )
            if self._obstacle_blocked:
                msg = f"Warning: {zone['message']}"
            elif obstacle:
                msg = f"Obstacle detected at {dist_cm:.1f} centimetres."
            elif zone["zone"] in ("DETECTED", "FAR"):
                msg = f"Distance is {dist_cm:.1f} centimetres. {zone['message']}"
            else:
                msg = f"Distance is {dist_cm:.1f} centimetres. No obstacle within warning range."
            return {
                "ok": True,
                "distance_cm": dist_cm,
                "blocked": self._obstacle_blocked,
                "obstacle": obstacle,
                "message": msg,
            }
        except (SensorControllerError, ArduinoHardwareError) as exc:
            self._obstacle_blocked = True
            self._obstacle_block_reason = "ultrasonic sensor timeout or error"
            self.emotion.update_from_sensor(obstacle_detected=True, valid_reading=False)
            self.face_engine.update_safety_state(
                obstacle_alert=True,
                sensor_error=True,
                sync_now=False,
            )
            self._safe_update_display(
                operating_mode="SENSOR_ERR",
                warning_field="SENSOR_ERR",
            )
            return {
                "ok": False,
                "distance_cm": None,
                "blocked": True,
                "obstacle": True,
                "message": (
                    f"Ultrasonic reading is invalid or timed out ({exc}). "
                    "I cannot confirm the area is clear."
                ),
            }

    def _handle_check_distance(self) -> str:
        """Read HC-SR04 distance without treating invalid readings as clear."""
        return str(self.refresh_ultrasonic_safety()["message"])

    def perform_check_weather(
        self,
        user_text: str = "",
        default_city: Optional[str] = None,
        fetcher_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    ) -> str:
        """Fetch live weather for the asked city or auto-location and update OLED."""
        self.face_engine.set_voice_state("THINKING", emotion="curious", sync_now=False)
        self._safe_update_display(operating_mode="WEATHER")

        city = extract_weather_city(user_text)
        fallback_city = default_city if default_city is not None else self.default_weather_city
        report = fetch_weather_report(
            city=city,
            default_city=fallback_city,
            fetcher_fn=fetcher_fn,
        )
        if report.get("ok"):
            cond = str(report.get("condition", "")).lower()
            if "thunderstorm" in cond:
                self.emotion.set_emotion("alert", "Stormy weather alert")
                self.face_engine.set_voice_state("SPEAKING", emotion="alert", sync_now=False)
            elif "clear" in cond or "sun" in cond:
                self.emotion.set_emotion("happy", "Nice clear weather")
                self.face_engine.set_voice_state("SPEAKING", emotion="happy", sync_now=False)
            else:
                self.emotion.set_emotion("curious", "Checked current weather")
                self.face_engine.set_voice_state("SPEAKING", emotion="curious", sync_now=False)
        else:
            self.face_engine.set_voice_state("CONFUSED", emotion="curious", sync_now=False)

        self._safe_update_display(operating_mode="WEATHER")
        return str(report.get("message") or "I could not check the weather right now.")

    def _handle_check_status(self) -> str:
        """Summarize current hardware, servo, and sensor state."""
        connected = self._is_connected()
        conn_text = "connected" if connected else "not connected"

        servo_summary = "servos not initialized"
        if self.movement_controller is not None:
            st = self.movement_controller.get_movement_status()
            if st.get("emergency_stopped"):
                servo_summary = "emergency stop active"
            elif st.get("servos"):
                servo_summary = f"{len(st['servos'])} servo(s) ready"

        dist_summary = "no distance reading yet"
        if self.sensor_controller is not None:
            sst = self.sensor_controller.get_sensor_status()
            if sst.get("last_distance_cm") is not None:
                dist_summary = f"last distance {sst['last_distance_cm']:.1f} centimetres"
            elif sst.get("last_error"):
                dist_summary = "last sensor reading invalid"

        self._safe_update_display(
            connection_status="ONLINE" if connected else "OFFLINE",
            operating_mode="STATUS",
        )
        return (
            f"Arduino is {conn_text}, {servo_summary}, {dist_summary}, "
            f"mood is {self.emotion.current_emotion}."
        )

    def react_to_hand_gesture(
        self,
        recognized_names: Optional[Sequence[str]] = None,
    ) -> str:
        """Respond to a detected camera hand wave with a greeting and safe hand wave."""
        greeting_target = ", ".join(recognized_names) if recognized_names else ""
        greeting_prefix = f"Hello, {greeting_target}! " if greeting_target else "Hello! "

        if (
            self.servo_controller is not None
            and self.servo_controller.emergency_stopped
        ):
            return f"{greeting_prefix}Emergency stop is active, keeping hands still."

        if (
            self.auto_ultrasonic
            and self._is_connected()
            and self.sensor_controller is not None
            and self.sensor_controller.get_sensor_status().get("initialized")
        ):
            self.refresh_ultrasonic_safety()

        if self._obstacle_blocked:
            self._safe_update_display(operating_mode="OBSTACLE")
            return f"{greeting_prefix}Movement blocked for safety ({self._obstacle_block_reason})."

        self.emotion.set_emotion("happy", "User waved at camera")
        self.face_engine.set_voice_state("HELLO", emotion="happy", sync_now=False)

        if not self._is_connected() or self.movement_controller is None:
            self._safe_update_display(connection_status="OFFLINE", operating_mode="WAVE_NOHW")
            return f"{greeting_prefix}I see your hand wave!"

        try:
            self.movement_controller.wave_hello()
            self._safe_update_display(
                connection_status="ONLINE",
                servo_controller_status=self.movement_controller.get_movement_status(),
                operating_mode="WAVE_HELLO",
            )
            return f"{greeting_prefix}Nice to see your wave!"
        except ServoEmergencyStopError:
            self.face_engine.set_voice_state("STOP", emotion="alert", sync_now=False)
            self._safe_update_display(operating_mode="SAFE_STOP")
            return f"{greeting_prefix}Movement stopped by emergency stop."
        except (MovementConflictError, ServoTimeoutError, ServoControllerError, ArduinoHardwareError) as exc:
            return f"{greeting_prefix}I saw your wave, but could not move my hand: {exc}"

    def maybe_wave_greeting(self) -> bool:
        """Perform a quick friendly hand wave during spoken greetings when safe."""
        if (
            not self._is_connected()
            or self.movement_controller is None
            or (self.servo_controller is not None and self.servo_controller.emergency_stopped)
        ):
            return False

        if (
            self.auto_ultrasonic
            and self.sensor_controller is not None
            and self.sensor_controller.get_sensor_status().get("initialized")
        ):
            self.refresh_ultrasonic_safety()

        if self._obstacle_blocked:
            return False

        try:
            servos = self.movement_controller.get_movement_status().get("servos", {})
            if not any(sid in servos for sid in ("LEFT_HAND", "RIGHT_HAND")):
                return False
            self.movement_controller.wave_hello()
            self._safe_update_display(
                connection_status="ONLINE",
                servo_controller_status=self.movement_controller.get_movement_status(),
                operating_mode="WAVE_HELLO",
            )
            return True
        except (
            MovementConflictError,
            ServoEmergencyStopError,
            ServoTimeoutError,
            ServoControllerError,
            ArduinoHardwareError,
        ):
            return False

    def greet_recognized_faces(
        self,
        recognized_names: Sequence[str],
        unknown_count: int = 0,
        allow_head_greeting: bool = False,
        primary_face_x_ratio: Optional[float] = None,
        force_greet: bool = False,
        allow_hand_greeting: bool = True,
    ) -> Optional[str]:
        """Update emotion/OLED on face detection and greet registered users with cooldown."""
        cleaned_names = [
            str(n).strip()
            for n in recognized_names
            if str(n).strip() and str(n).strip().lower() != "unknown"
        ]
        self.last_recognized_names = list(cleaned_names)
        self.face_engine.update_present_faces(cleaned_names)
        self.emotion.update_from_vision(
            recognized_names=cleaned_names,
            unknown_count=unknown_count,
        )
        self.face_engine.set_emotion(self.emotion.current_emotion, sync_now=False)

        gaze = "CENTER"
        if primary_face_x_ratio is not None:
            if primary_face_x_ratio < 0.38:
                gaze = "LEFT"
            elif primary_face_x_ratio > 0.62:
                gaze = "RIGHT"
        self.face_engine.set_gaze(gaze, sync_now=False)

        if not cleaned_names:
            self._safe_update_display(
                operating_mode="CURIOUS" if unknown_count > 0 else "READY"
            )
            return None

        due_names = (
            list(cleaned_names)
            if force_greet
            else [n for n in cleaned_names if self.face_engine.should_greet_person(n)]
        )
        if not due_names:
            return None

        self.face_engine.set_voice_state("HELLO", emotion="happy", gaze=gaze, sync_now=False)
        if (
            allow_head_greeting
            and self.auto_ultrasonic
            and self._is_connected()
            and self.sensor_controller is not None
            and self.sensor_controller.get_sensor_status().get("initialized")
        ):
            self.refresh_ultrasonic_safety()

        if (
            allow_head_greeting
            and self._is_connected()
            and self.movement_controller is not None
            and not self._obstacle_blocked
            and not (
                self.servo_controller is not None
                and self.servo_controller.emergency_stopped
            )
        ):
            try:
                st = self.movement_controller.get_movement_status()
                servos = st.get("servos", {})
                if "HEAD" in servos:
                    head_info = servos["HEAD"]
                    if head_info.get("continuous"):
                        if gaze == "RIGHT":
                            self.movement_controller.look_right()
                        elif gaze == "LEFT":
                            self.movement_controller.look_left()
                    else:
                        neutral = int(head_info.get("neutral_angle", 90))
                        min_a = int(head_info.get("min_angle", 70))
                        max_a = int(head_info.get("max_angle", 110))
                        if gaze == "RIGHT":
                            turn_target = max(min_a, neutral - 12)
                            if turn_target != neutral:
                                self.movement_controller.look_right(angle=turn_target)
                        else:
                            turn_target = min(max_a, neutral + 12)
                            if turn_target != neutral:
                                self.movement_controller.look_left(angle=turn_target)
                        self.movement_controller.look_straight()
                    self.face_engine.set_gaze("CENTER", sync_now=False)
            except (
                MovementConflictError,
                ServoEmergencyStopError,
                ServoTimeoutError,
                ServoControllerError,
                ArduinoHardwareError,
            ):
                pass

        self._safe_update_display(
            connection_status="ONLINE" if self._is_connected() else "OFFLINE",
            operating_mode="GREET",
        )
        if allow_hand_greeting:
            self.maybe_wave_greeting()
            self.face_engine.set_voice_state("HELLO", emotion="happy", gaze=gaze, sync_now=False)
            self._safe_update_display(
                connection_status="ONLINE" if self._is_connected() else "OFFLINE",
                operating_mode="GREET",
            )
        joined = " and ".join(due_names) if len(due_names) <= 2 else ", ".join(due_names)
        if force_greet:
            return f"Hi {joined}! I can see you."
        return f"Hi {joined}! Welcome back!"

    def check_camera_and_greet(
        self,
        allow_head_greeting: bool = True,
        force_greet: bool = False,
    ) -> Dict[str, Any]:
        """Take one webcam snapshot, recognize faces, and greet if newly/returning visible."""
        try:
            snap = (
                self._snapshot_fn()
                if callable(self._snapshot_fn)
                else recognize_single_snapshot(camera_index=self.camera_index)
            )
            msg = self.greet_recognized_faces(
                recognized_names=snap.get("recognized_names", []),
                unknown_count=int(snap.get("unknown_count", 0)),
                allow_head_greeting=allow_head_greeting,
                primary_face_x_ratio=snap.get("primary_face_x_ratio"),
                force_greet=force_greet,
            )
            return {
                "face_count": int(snap.get("face_count", 0)),
                "recognized_names": list(snap.get("recognized_names", [])),
                "unknown_count": int(snap.get("unknown_count", 0)),
                "best_confidence": snap.get("best_confidence", 0.0),
                "greeting_message": msg,
                "error": None,
            }
        except EmmaVisionError as exc:
            return {
                "face_count": 0,
                "recognized_names": [],
                "unknown_count": 0,
                "greeting_message": None,
                "error": str(exc),
            }

    def open_camera_with_greetings(
        self,
        speak_fn: Optional[Callable[[str], Any]] = None,
        brain: Optional[EmmaBrain] = None,
    ) -> str:
        """Open live camera window and speak + greet registered faces seen on screen."""
        def _on_faces(
            recognized_names: List[str],
            unknown_count: int,
            x_ratio: Optional[float],
        ) -> None:
            greeting = self.greet_recognized_faces(
                recognized_names=recognized_names,
                unknown_count=unknown_count,
                allow_head_greeting=True,
                primary_face_x_ratio=x_ratio,
                force_greet=False,
            )
            if recognized_names and brain is not None:
                set_user = getattr(brain, "set_active_user", None)
                if callable(set_user):
                    set_user(recognized_names[0])
            if greeting and callable(speak_fn):
                speak_fn(greeting)

        try:
            EmmaVision(
                camera_index=self.camera_index,
                enable_recognition=True,
                on_faces_detected=_on_faces,
            ).run()
            return "Closed the camera preview window."
        except EmmaVisionError as exc:
            return f"Could not open the camera window: {exc}"

    def track_face_copy_me(
        self,
        speak_fn: Optional[Callable[[str], Any]] = None,
        brain: Optional[EmmaBrain] = None,
        max_frames: Optional[int] = None,
    ) -> str:
        """Follow detected face + hand movement with OLED gaze, HEAD, and hand servos ('copy me')."""
        tracking_state = {
            "last_head_move": 0.0,
            "last_hand_move": 0.0,
            "last_sensor_check": 0.0,
            "last_oled_sync": 0.0,
            "last_gaze": "CENTER",
        }
        self.emotion.set_emotion("curious", "Copy-me face tracking active")
        self.face_engine.set_voice_state("LISTENING", emotion="curious", sync_now=False)
        self._safe_update_display(operating_mode="COPY_ME")

        def _on_faces(
            recognized_names: List[str],
            unknown_count: int,
            x_ratio: Optional[float],
        ) -> None:
            greeting = self.greet_recognized_faces(
                recognized_names=recognized_names,
                unknown_count=unknown_count,
                allow_head_greeting=False,
                primary_face_x_ratio=x_ratio,
                force_greet=False,
            )
            if recognized_names and brain is not None:
                set_user = getattr(brain, "set_active_user", None)
                if callable(set_user):
                    set_user(recognized_names[0])
            if greeting and callable(speak_fn):
                speak_fn(greeting)

            now = time.monotonic()
            gaze = "CENTER"
            if x_ratio is not None:
                if x_ratio < 0.38:
                    gaze = "LEFT"
                elif x_ratio > 0.62:
                    gaze = "RIGHT"
            self.face_engine.set_gaze(gaze, sync_now=False)
            if gaze != tracking_state["last_gaze"] or (now - tracking_state["last_oled_sync"]) >= 0.5:
                tracking_state["last_gaze"] = gaze
                tracking_state["last_oled_sync"] = now
                self._safe_update_display(operating_mode="COPY_ME")

            if (
                self.auto_ultrasonic
                and self._is_connected()
                and self.sensor_controller is not None
                and self.sensor_controller.get_sensor_status().get("initialized")
                and (now - tracking_state["last_sensor_check"]) >= 1.5
            ):
                tracking_state["last_sensor_check"] = now
                self.refresh_ultrasonic_safety()

            if (
                x_ratio is None
                or not self._is_connected()
                or self.movement_controller is None
                or self._obstacle_blocked
                or (
                    self.servo_controller is not None
                    and self.servo_controller.emergency_stopped
                )
            ):
                self._safe_update_display(operating_mode="COPY_ME")
                return

            if (now - tracking_state["last_head_move"]) < 0.45:
                return

            # Keep small deadzone around screen center so the servo stays quiet when centered.
            offset = 0.5 - float(x_ratio)
            if abs(offset) < 0.08:
                return

            try:
                status = self.movement_controller.get_movement_status()
                servos = status.get("servos", {})
                if "HEAD" not in servos:
                    return
                head_info = servos["HEAD"]
                if head_info.get("continuous"):
                    # Continuous 360 servos pulse briefly toward the face and immediately stop/detach.
                    if (now - tracking_state["last_head_move"]) < 0.65 or abs(offset) < 0.12:
                        return
                    tracking_state["last_head_move"] = now
                    if offset > 0:
                        self.movement_controller.look_left()
                    else:
                        self.movement_controller.look_right()
                else:
                    min_a = int(head_info.get("min_angle", 70))
                    max_a = int(head_info.get("max_angle", 110))
                    cur_a = int(head_info.get("current_angle", 90))

                    targets = self.movement_controller.targets
                    left_dir = 1 if targets.head_left_angle >= targets.head_right_angle else -1
                    step_deg = max(2, min(8, int(round(abs(offset) * 20))))
                    signed_step = step_deg * left_dir if offset > 0 else -step_deg * left_dir
                    next_angle = max(min_a, min(max_a, cur_a + signed_step))
                    if next_angle == cur_a:
                        return

                    tracking_state["last_head_move"] = now
                    if offset > 0:
                        self.movement_controller.look_left(angle=next_angle, speed_deg_per_sec=60.0)
                    else:
                        self.movement_controller.look_right(angle=next_angle, speed_deg_per_sec=60.0)
                self._safe_update_display(
                    connection_status="ONLINE",
                    servo_controller_status=self.movement_controller.get_movement_status(),
                    operating_mode="COPY_ME",
                )
            except (
                MovementConflictError,
                ServoEmergencyStopError,
                ServoTimeoutError,
                ServoControllerError,
                ArduinoHardwareError,
            ):
                pass

        def _on_hand_motion(hand_side: Optional[str]) -> None:
            if hand_side not in ("LEFT", "RIGHT", "BOTH"):
                return
            if (
                not self._is_connected()
                or self.movement_controller is None
                or self._obstacle_blocked
                or (
                    self.servo_controller is not None
                    and self.servo_controller.emergency_stopped
                )
            ):
                return

            now = time.monotonic()
            if (now - tracking_state["last_hand_move"]) < 1.1:
                return
            if (now - tracking_state["last_head_move"]) < 0.25:
                return

            try:
                servos = self.movement_controller.get_movement_status().get("servos", {})
                has_left = "LEFT_HAND" in servos
                has_right = "RIGHT_HAND" in servos
                mode_label = "COPY_ME"
                moved = False
                if hand_side == "BOTH":
                    if has_left and has_right:
                        self.movement_controller.wave_both_hands()
                        mode_label = "WAVE_BOTH"
                        moved = True
                    elif has_left:
                        self.movement_controller.move_left_hand()
                        mode_label = "LEFT_HAND"
                        moved = True
                    elif has_right:
                        self.movement_controller.move_right_hand()
                        mode_label = "RIGHT_HAND"
                        moved = True
                elif hand_side == "LEFT" and has_left:
                    self.movement_controller.move_left_hand()
                    mode_label = "LEFT_HAND"
                    moved = True
                elif hand_side == "RIGHT" and has_right:
                    self.movement_controller.move_right_hand()
                    mode_label = "RIGHT_HAND"
                    moved = True

                if moved:
                    tracking_state["last_hand_move"] = now
                    self._safe_update_display(
                        connection_status="ONLINE",
                        servo_controller_status=self.movement_controller.get_movement_status(),
                        operating_mode=mode_label,
                    )
            except (
                MovementConflictError,
                ServoEmergencyStopError,
                ServoTimeoutError,
                ServoControllerError,
                ArduinoHardwareError,
            ):
                pass

        try:
            vision = EmmaVision(
                camera_index=self.camera_index,
                enable_recognition=True,
                window_name="EMMA Copy Me - Head & Hand Tracking (Press Q to Quit)",
                on_faces_detected=_on_faces,
                track_hands=True,
                on_hand_motion=_on_hand_motion,
            )
            if max_frames is None:
                vision.run()
            else:
                vision.run(max_frames=max_frames)
            self.face_engine.set_gaze("CENTER", sync_now=False)
            self._safe_update_display(operating_mode="READY")
            return "Stopped copying your face movement."
        except EmmaVisionError as exc:
            return f"Could not start face tracking camera: {exc}"

    def run_scan_room(self) -> str:
        """Safely scan Left, Center, Right with HEAD servo + HC-SR04 and show on OLED."""
        self.emotion.set_emotion("curious", "Scanning surroundings")
        self.face_engine.set_voice_state("THINKING", emotion="curious", sync_now=False)
        self._safe_update_display(operating_mode="SCAN_ROOM")

        if not self._is_connected():
            self._safe_update_display(connection_status="OFFLINE", operating_mode="NO_HW")
            return "Arduino is not connected. I cannot scan the room right now."

        if (
            self.sensor_controller is not None
            and self.sensor_controller.get_sensor_status().get("initialized")
        ):
            safety = self.refresh_ultrasonic_safety()
            if safety.get("blocked"):
                self._safe_update_display(operating_mode="OBSTACLE")
                return f"Scan aborted for safety: {safety.get('message')}"

        readings: List[tuple[str, Optional[float]]] = []
        sensor_ready = (
            self.sensor_controller is not None
            and self.sensor_controller.get_sensor_status().get("initialized")
        )
        head_ready = (
            self.movement_controller is not None
            and "HEAD" in self.movement_controller.get_movement_status().get("servos", {})
            and not (self.servo_controller is not None and self.servo_controller.emergency_stopped)
        )

        def _sample_dir(label: str, gaze: str, move_fn: Optional[Callable[[], Any]]) -> None:
            if move_fn is not None and head_ready:
                move_fn()
            self.face_engine.set_gaze(gaze, sync_now=False)
            dist_val: Optional[float] = None
            if sensor_ready and self.sensor_controller is not None:
                try:
                    dist_val = float(self.sensor_controller.read_distance())
                    self._safe_update_display(
                        distance_cm=dist_val,
                        operating_mode="SCAN_ROOM",
                    )
                except (SensorControllerError, ArduinoHardwareError):
                    self._safe_update_display(operating_mode="SENSOR_ERR")
            else:
                self._safe_update_display(operating_mode="SCAN_ROOM")
            readings.append((label, dist_val))

        try:
            if head_ready and self.movement_controller is not None:
                _sample_dir("Left", "LEFT", self.movement_controller.look_left)
                _sample_dir("Center", "CENTER", self.movement_controller.look_straight)
                _sample_dir("Right", "RIGHT", self.movement_controller.look_right)
                self.movement_controller.look_straight()
                self.face_engine.set_gaze("CENTER", sync_now=False)
            else:
                _sample_dir("Center", "CENTER", None)
        except (
            MovementConflictError,
            ServoEmergencyStopError,
            ServoTimeoutError,
            ServoControllerError,
            ArduinoHardwareError,
        ) as exc:
            return f"Room scan interrupted safely: {exc}"

        valid = [(lbl, d) for (lbl, d) in readings if d is not None]
        self._safe_update_display(operating_mode="SCAN_DONE")
        if not valid:
            return "Room scan finished, but no valid ultrasonic readings were available."

        summary = ", ".join(f"{lbl} {d:.1f} cm" for lbl, d in valid)
        closest_lbl, closest_d = min(valid, key=lambda pair: pair[1])
        return (
            f"Room scan complete: {summary}. "
            f"Closest object is toward {closest_lbl.lower()} at {closest_d:.1f} centimetres."
        )

    def run_morning_routine(self, active_user_name: Optional[str] = None) -> str:
        """Greet the user warmly, wake OLED to HAPPY, wave safely, and report path."""
        self.face_engine.set_sleep(False, sync_now=False)
        self.emotion.set_emotion("happy", "Morning greeting routine")
        self.face_engine.set_voice_state("HELLO", emotion="happy", sync_now=False)
        self._safe_update_display(operating_mode="MORNING")

        user = active_user_name or (
            self.last_recognized_names[0] if self.last_recognized_names else None
        )
        greeting = f"Good morning, {user}!" if user else "Good morning!"
        dist_note = ""

        if self._is_connected():
            if (
                self.sensor_controller is not None
                and self.sensor_controller.get_sensor_status().get("initialized")
            ):
                safety = self.refresh_ultrasonic_safety()
                dist_val = safety.get("distance_cm")
                if safety.get("blocked"):
                    self._safe_update_display(operating_mode="OBSTACLE")
                    return f"{greeting} Warning: {safety.get('message')} Keeping servos still."
                if dist_val is not None:
                    dist_note = f" Path ahead is clear at {float(dist_val):.1f} centimetres."

            if (
                self.movement_controller is not None
                and not self._obstacle_blocked
                and not (self.servo_controller is not None and self.servo_controller.emergency_stopped)
            ):
                try:
                    if self.movement_controller.get_movement_status().get("servos"):
                        self.movement_controller.wave_hello()
                        self._safe_update_display(
                            connection_status="ONLINE",
                            servo_controller_status=self.movement_controller.get_movement_status(),
                            operating_mode="MORNING",
                        )
                except (
                    MovementConflictError,
                    ServoEmergencyStopError,
                    ServoTimeoutError,
                    ServoControllerError,
                    ArduinoHardwareError,
                ):
                    pass

        return f"{greeting}{dist_note} Ready to help you today!"

    def reinitialize_servos(self) -> str:
        """Explicitly reconnect/re-initialize configured servos on user request."""
        if self.hardware is None or self.servo_controller is None:
            return "Arduino hardware mode is not enabled. Start EMMA with --enable-hardware."

        try:
            if not self._is_connected():
                self.hardware.connect()
                for attempt in range(3):
                    try:
                        self.hardware.ping()
                        break
                    except ArduinoHardwareError:
                        if attempt >= 2:
                            raise
                        time.sleep(0.8)

            configs = build_joint_servo_configs(self.servo_controller.settings)
            if not configs:
                return "No servo pins are configured in .env."

            status = self.servo_controller.initialize_servos(configs, partial_ok=True)
            ready = sorted(status.get("servos", {}).keys())
            if not ready:
                return (
                    "Could not initialize any servos. Check external 5-6V servo power "
                    "and Sensor Shield wiring."
                )

            if self.movement_controller is not None:
                self._safe_update_display(
                    connection_status="ONLINE",
                    servo_controller_status=status,
                    operating_mode="READY",
                )
            return f"Initialized servos: {', '.join(ready)}."
        except ArduinoHardwareError as exc:
            self._safe_update_display(connection_status="OFFLINE", operating_mode="ERR_CONN")
            return f"Could not initialize servos: {exc}"

    def enter_hands_up_stance(
        self,
        speak_fn: Optional[Callable[[str], Any]] = None,
    ) -> str:
        """Raise both hands with HANDS_UP OLED and wait for 'bang' / 'shoot' confirmation."""
        if (
            self.servo_controller is not None
            and self.servo_controller.emergency_stopped
        ):
            self._safe_update_display(operating_mode="SAFE_STOP")
            return "Emergency stop is active. Keeping servos still."

        if (
            self.auto_ultrasonic
            and self._is_connected()
            and self.sensor_controller is not None
            and self.sensor_controller.get_sensor_status().get("initialized")
        ):
            self.refresh_ultrasonic_safety()

        servos: Dict[str, Any] = {}
        if (
            self._is_connected()
            and self.movement_controller is not None
            and not self._obstacle_blocked
        ):
            try:
                servos = self.movement_controller.get_movement_status().get("servos", {})
            except (ServoControllerError, ArduinoHardwareError):
                servos = {}

        has_hands = any(sid in servos for sid in ("LEFT_HAND", "RIGHT_HAND"))

        self.emotion.set_emotion("alert", "Hands up waiting for bang/shoot")
        self.face_engine.set_activity("HANDS_UP", duration_seconds=25.0, sync_now=False)
        self._safe_update_display(operating_mode="WAIT_BANG")
        play_sound_effect("hands_up")
        self._awaiting_shoot_trigger = True

        if callable(speak_fn):
            speak_fn("Whoa! Hands up! Say bang or shoot to fire, or say hands down!")

        if has_hands and self.movement_controller is not None and not self._obstacle_blocked:
            try:
                self.movement_controller.set_both_hands_pose(raised=True)
            except (
                MovementConflictError,
                ServoEmergencyStopError,
                ServoTimeoutError,
                ServoControllerError,
                ArduinoHardwareError,
            ):
                pass

        if self._obstacle_blocked:
            return (
                "Hands up on screen! Keeping my hands still because an obstacle is too close. "
                "Say bang or shoot to continue, or hands down."
            )
        return "Whoa! Hands up! Waiting for you to say bang or shoot — or say hands down!"

    def fire_shoot_gag(
        self,
        speak_fn: Optional[Callable[[str], Any]] = None,
    ) -> str:
        """Fire the 3D OLED bullet -> screen crack -> head recoil & lower-hands recovery."""
        was_hands_up = self._awaiting_shoot_trigger
        self._awaiting_shoot_trigger = False
        self.face_engine.clear_activity(sync_now=False)
        return self.perform_hands_up_gag(
            include_hands_up=False,
            lower_hands_after=was_hands_up,
            speak_fn=speak_fn,
        )

    def perform_hands_up_gag(
        self,
        include_hands_up: bool = True,
        lower_hands_after: Optional[bool] = None,
        speak_fn: Optional[Callable[[str], Any]] = None,
    ) -> str:
        """Execute EMO-style hands-up -> 3D OLED bullet -> screen crack -> recovery gag."""
        should_lower = include_hands_up if lower_hands_after is None else bool(lower_hands_after)
        if (
            self.servo_controller is not None
            and self.servo_controller.emergency_stopped
        ):
            self._safe_update_display(operating_mode="SAFE_STOP")
            return "Emergency stop is active. Keeping servos still."

        if (
            self.auto_ultrasonic
            and self._is_connected()
            and self.sensor_controller is not None
            and self.sensor_controller.get_sensor_status().get("initialized")
        ):
            self.refresh_ultrasonic_safety()

        servos: Dict[str, Any] = {}
        if (
            self._is_connected()
            and self.movement_controller is not None
            and not self._obstacle_blocked
        ):
            try:
                servos = self.movement_controller.get_movement_status().get("servos", {})
            except (ServoControllerError, ArduinoHardwareError):
                servos = {}

        has_hands = any(sid in servos for sid in ("LEFT_HAND", "RIGHT_HAND"))
        has_head = "HEAD" in servos and not servos["HEAD"].get("continuous")

        try:
            # Stage 1: Hands up!
            if include_hands_up:
                self.emotion.set_emotion("alert", "Hands up gag")
                self.face_engine.set_voice_state("HANDS_UP", emotion="alert", sync_now=False)
                self._safe_update_display(operating_mode="HANDS_UP")
                play_sound_effect("hands_up")
                if callable(speak_fn):
                    speak_fn("Whoa! Hands up! Don't shoot!")
                if has_hands and self.movement_controller is not None and not self._obstacle_blocked:
                    self.movement_controller.set_both_hands_pose(raised=True)
                self._sleep_fn(0.35)

            # Stage 2: 3D Z-depth incoming bullet animation on OLED
            self.emotion.set_emotion("alert", "Incoming 3D bullet animation")
            self.face_engine.set_voice_state("BULLET", emotion="alert", sync_now=False)
            self._safe_update_display(operating_mode="BULLET_3D")
            play_sound_effect("pew")
            self._sleep_fn(0.65)

            # Stage 3: Screen crack + head recoil
            self.face_engine.set_voice_state("CRACK", emotion="alert", sync_now=False)
            self._safe_update_display(operating_mode="CRACK!")
            play_sound_effect("crack")
            if has_head and self.movement_controller is not None and not self._obstacle_blocked:
                head_info = servos["HEAD"]
                neutral = int(head_info.get("neutral_angle", 90))
                min_a = int(head_info.get("min_angle", 70))
                self.movement_controller.look_right(
                    angle=max(min_a, neutral - 15),
                    speed_deg_per_sec=60.0,
                )
            self._sleep_fn(0.85)

            # Stage 4: Recover smoothly & lower hands
            self.emotion.set_emotion("happy", "Hands up gag recovery")
            self.face_engine.set_voice_state("HELLO", emotion="happy", sync_now=False)
            self.face_engine.trigger_blink()
            play_sound_effect("recover")
            if self.movement_controller is not None and not self._obstacle_blocked:
                if has_head:
                    self.movement_controller.look_straight(speed_deg_per_sec=60.0)
                if should_lower and has_hands:
                    self.movement_controller.set_both_hands_pose(raised=False)
            self._safe_update_display(
                connection_status="ONLINE" if self._is_connected() else "OFFLINE",
                servo_controller_status=(
                    self.movement_controller.get_movement_status()
                    if self.movement_controller is not None and self._is_connected()
                    else None
                ),
                operating_mode="RECOVERED",
            )
        except (
            MovementConflictError,
            ServoEmergencyStopError,
            ServoTimeoutError,
            ServoControllerError,
            ArduinoHardwareError,
        ):
            pass

        if self._obstacle_blocked:
            return "Whoa! My screen cracked! Keeping my hands still because an obstacle is too close."
        if should_lower:
            return "Hands up! Ouch, you cracked my screen! Just kidding, I dodged it!"
        return "Whoa! That bullet cracked my screen! Just kidding, I'm okay!"

    def perform_sing_and_dance(
        self,
        user_text: str = "",
        speak_fn: Optional[Callable[[str], Any]] = None,
        brain: Any = None,
        sing_fn: Optional[Callable[..., Any]] = None,
    ) -> str:
        """Play music chimes, show OLED MUSIC face, sing lyrics, and dance safely."""
        if (
            self.auto_ultrasonic
            and self._is_connected()
            and self.sensor_controller is not None
            and self.sensor_controller.get_sensor_status().get("initialized")
        ):
            self.refresh_ultrasonic_safety()

        emergency_active = (
            self.servo_controller is not None
            and self.servo_controller.emergency_stopped
        )
        can_dance = (
            not emergency_active
            and not self._obstacle_blocked
            and self._is_connected()
            and self.movement_controller is not None
        )
        if can_dance and self.movement_controller is not None:
            try:
                servos = self.movement_controller.get_movement_status().get("servos", {})
                if not any(sid in servos for sid in ("LEFT_HAND", "RIGHT_HAND", "HEAD")):
                    can_dance = False
            except (ServoControllerError, ArduinoHardwareError):
                can_dance = False

        def _run_dance_beats(beats: int = 1) -> None:
            if not can_dance or self.movement_controller is None:
                return
            try:
                self.movement_controller.dance_routine(beats=beats)
            except (
                MovementConflictError,
                ServoEmergencyStopError,
                ServoTimeoutError,
                ServoControllerError,
                ArduinoHardwareError,
            ):
                pass

        lowered = user_text.strip().lower()
        wants_play = (
            "play " in lowered
            or " local song" in lowered
            or " my song" in lowered
            or " bajao" in lowered
        )

        # Play matching local MP3/WAV from songs/ if available; otherwise sing in EMMA's robo voice.
        if not emergency_active and wants_play:
            matched_local = find_matching_song(user_text, songs_dir=self.songs_dir)
            if matched_local is not None:
                self.emotion.set_emotion("happy", f"Playing {matched_local.stem}")
                self.face_engine.set_activity("MUSIC", duration_seconds=30.0, sync_now=False)
                self._safe_update_display(operating_mode="MP3_PLAY")
                ok, play_msg = self.music_player.play_file(matched_local)
                if ok:
                    if callable(speak_fn):
                        speak_fn(f"Playing {matched_local.stem}! Let's dance!")
                    _run_dance_beats(beats=2)
                    if self._obstacle_blocked:
                        return f"{play_msg} (Keeping my hands still because an obstacle is too close.)"
                    return f"{play_msg} Say stop music anytime to stop!"

            if "local" in lowered:
                return (
                    "Your songs folder has no audio files yet! Add MP3 or WAV files "
                    "to EMMA_AI_ROBOT/songs, or say sing a song to hear my robot voice."
                )

        builtin_songs = (
            (
                ("birthday",),
                "birthday",
                "Happy birthday to you, happy birthday to you!",
                "Happy birthday dear friend, may all your wishes come true!",
            ),
            (
                ("twinkle", "star"),
                "twinkle",
                "Twinkle twinkle little star, how I wonder what you are!",
                "Up above the world so high, like a diamond in the sky!",
            ),
            (
                ("lullaby", "sleep"),
                "lullaby",
                "Hush little friend, close your eyes tonight!",
                "Dream of silver stars shining soft and bright!",
            ),
            (
                ("jingle", "christmas"),
                "jingle",
                "Jingle bells, jingle bells, jingle all the way!",
                "Oh what fun it is to dance and sing with EMMA today!",
            ),
            (
                ("rap", "hip hop", "beatbox"),
                "rap",
                "Yo beep boop, EMMA on the mic, spinning gears with delight!",
                "Hands go left, hands go right, dancing through the night!",
            ),
            (
                ("hindi", "bollywood", "gana", "gaana"),
                "bollywood",
                "Sa re ga ma pa dha ni sa, naach ke gaye EMMA yahan!",
                "Chhota sa robot pyara sa yaar, gaana sunaye baar baar!",
            ),
        )
        default_songs = (
            (
                "happy_pop",
                "La la la, beep boop bee, I am EMMA dancing happily!",
                "Do re mi fa so la ti, tiny robot singing just for thee!",
            ),
            (
                "twinkle",
                "Beep boop bop, tap my feet, EMMA loves a happy beat!",
                "Wave my hands left and right, singing songs with pure delight!",
            ),
            (
                "bollywood",
                "Sa re ga ma, la la la, spinning gears and smiling ah!",
                "Spin around and clap your hands, EMMA's favorite robot dance!",
            ),
        )

        melody_name, line1, line2 = default_songs[int(time.monotonic() * 10) % len(default_songs)]
        extra_lines: List[str] = []
        matched_builtin = False
        for keywords, k_melody, k_line1, k_line2 in builtin_songs:
            if any(kw in lowered for kw in keywords):
                melody_name = k_melody
                line1, line2 = k_line1, k_line2
                matched_builtin = True
                break

        generic_phrases = {
            "",
            "sing",
            "sing for me",
            "sing a song",
            "sing me a song",
            "sing any song",
            "sing any song for me",
            "any song can sing for me",
            "play a song",
            "play any song",
            "play the song",
            "play the any song",
            "i want to play a song",
            "i want to play any song",
            "i want to play the any song",
            "play music",
            "sing and dance",
            "dance",
            "dance for me",
            "dance and sing",
            "gana gao",
            "gana sunao",
            "koi bhi gana sunao",
            "another song",
            "one more song",
            "dance karo",
        }
        topic = ""
        if "about " in lowered:
            topic = user_text.strip()[lowered.index("about ") + len("about "):].strip(" ?!.")
        elif lowered not in generic_phrases:
            if not matched_builtin or any(
                prep in lowered for prep in (" to ", " for ", " in ", " style", " remix")
            ):
                topic = user_text.strip(" ?!.")

        if topic and brain is not None and callable(getattr(brain, "ask", None)):
            try:
                ai_song = str(
                    brain.ask(
                        "NEVER apologize, refuse, or mention copyright.\n"
                        "If a real song title is requested, write an original playful inspired verse instead.\n"
                        "Reply with ONLY 2 lines in this exact format (no extra words, no markdown):\n"
                        "MELODY: <one of HAPPY_POP, LULLABY, BOLLYWOOD, RAP, BIRTHDAY, TWINKLE, JINGLE>\n"
                        "LYRICS: <line 1> | <line 2> | <line 3> | <line 4>\n"
                        f"Song request: '{topic}'. Keep all 4 rhyming lines easy to sing aloud and under 34 words total."
                    )
                ).strip()
                ai_lower = ai_song.lower()
                is_refusal = any(
                    tok in ai_lower
                    for tok in (
                        "i'm sorry",
                        "i am sorry",
                        "copyright",
                        "cannot reproduce",
                        "can't provide",
                        "unable to",
                        "not able to",
                    )
                )
                if not is_refusal:
                    lyric_text = ai_song
                    for raw_line in ai_song.splitlines():
                        upper = raw_line.strip().upper()
                        if upper.startswith("MELODY:"):
                            chosen_m = upper.split(":", 1)[1].strip().lower()
                            if chosen_m in (
                                "happy_pop",
                                "lullaby",
                                "bollywood",
                                "rap",
                                "birthday",
                                "twinkle",
                                "jingle",
                            ):
                                melody_name = chosen_m
                        elif upper.startswith("LYRICS:"):
                            lyric_text = raw_line.split(":", 1)[1].strip()
                    if "|" in lyric_text:
                        parts = [
                            p.strip(" .!?")
                            for p in lyric_text.split("|")
                            if p.strip(" .!?")
                        ]
                    else:
                        parts = [
                            p.strip()
                            for p in lyric_text.replace("\n", ". ").split(".")
                            if p.strip()
                        ]
                    if len(parts) >= 2:
                        line1 = parts[0] + "!"
                        line2 = parts[1] + "!"
                        extra_lines = [p + "!" for p in parts[2:4]]
                    elif len(parts) == 1:
                        line1 = parts[0] + "!"
            except Exception:
                pass

        self.emotion.set_emotion("happy", "Singing and dancing")
        self.face_engine.set_activity("MUSIC", duration_seconds=22.0, sync_now=False)
        self._safe_update_display(operating_mode="SINGING!")

        def _deliver_verse(verse_text: str) -> None:
            if callable(sing_fn):
                sing_fn(verse_text, melody_name=melody_name)
            elif callable(speak_fn):
                speak_fn(verse_text)

        verse_one = f"{line1} {line2}".strip() if extra_lines else line1
        verse_two = " ".join(extra_lines).strip() if extra_lines else line2

        _deliver_verse(verse_one)
        _run_dance_beats(beats=1)

        _deliver_verse(verse_two)
        _run_dance_beats(beats=1)

        all_lyrics = " ".join([line1, line2, *extra_lines]).strip()
        self.face_engine.clear_activity(sync_now=False)
        self.face_engine.set_voice_state("HELLO", emotion="happy", sync_now=False)
        self._safe_update_display(operating_mode="READY")

        if self._obstacle_blocked:
            return f"{all_lyrics} (Keeping my hands still because an obstacle is too close.)"
        if emergency_active:
            return f"{all_lyrics} (Keeping my hands still because emergency stop is active.)"
        return all_lyrics

    def handle_user_input(self, user_text: str) -> Optional[str]:
        """Return a handled hardware/status response, or None for normal AI chat."""
        intent = recognize_voice_intent(user_text)
        if intent is None:
            return None
        return self.handle_intent(intent)


def setup_hardware_dispatcher(
    settings: EmmaSettings,
    enable_hardware: bool = False,
    auto_ultrasonic: Optional[bool] = None,
) -> EmmaCommandDispatcher:
    """Optionally initialize Arduino hardware without moving any servos on startup."""
    if not enable_hardware:
        return EmmaCommandDispatcher()

    auto_sensor_enabled = (
        bool(auto_ultrasonic)
        if auto_ultrasonic is not None
        else bool(getattr(settings, "auto_ultrasonic", False))
    )

    hw = EmmaHardware(settings=settings)
    servo_ctrl = ServoController(hardware=hw, settings=settings)
    mover = MovementController(servo_controller=servo_ctrl, settings=settings)
    sensor = SensorController(hardware=hw, settings=settings)
    display = DisplayController(hardware=hw, settings=settings)

    try:
        hw.connect()
        for attempt in range(3):
            try:
                hw.ping()
                break
            except ArduinoHardwareError:
                if attempt >= 2:
                    raise
                # CH340 clones can take up to ~3s after DTR reset; flush banner and retry.
                time.sleep(0.8)
        print(f"[Hardware] Connected to Arduino on {settings.arduino_port} (PING -> PONG).")
    except ArduinoHardwareError as exc:
        print(f"[Hardware Warning] Could not connect to Arduino: {exc}")
        hw.disconnect()
        return EmmaCommandDispatcher(
            hardware=hw,
            servo_controller=servo_ctrl,
            movement_controller=mover,
            sensor_controller=sensor,
            display_controller=display,
            auto_ultrasonic=auto_sensor_enabled,
            camera_index=settings.camera_index,
        )

    joint_configs = build_joint_servo_configs(settings)
    if joint_configs:
        try:
            servo_status = servo_ctrl.initialize_servos(joint_configs, partial_ok=True)
            initialized_ids = list(servo_status.get("servos", {}).keys())
            if initialized_ids:
                print(
                    "[Hardware] Initialized configured joints at neutral (no automatic sweep): "
                    + ", ".join(initialized_ids)
                )
            else:
                print(
                    "[Hardware Warning] No servos responded during initialization. "
                    "Check external 5-6V power and wiring, or say 'initialize servos'."
                )
        except ArduinoHardwareError as exc:
            print(f"[Hardware Warning] Servo initialization skipped: {exc}")
    else:
        print("[Hardware] No servo pins configured (LEFT_HAND_PIN/RIGHT_HAND_PIN/HEAD_PIN blank).")

    if settings.ultrasonic_trig_pin is not None and settings.ultrasonic_echo_pin is not None:
        try:
            sensor.initialize_ultrasonic()
            print(
                f"[Hardware] Ultrasonic initialized (TRIG={settings.ultrasonic_trig_pin}, "
                f"ECHO={settings.ultrasonic_echo_pin})."
            )
        except ArduinoHardwareError as exc:
            print(f"[Hardware Warning] Ultrasonic initialization skipped: {exc}")

    for oled_attempt in range(2):
        try:
            display.initialize_display()
            display.update_status(
                connection_status="ONLINE",
                servo_controller_status=mover.get_movement_status(),
                operating_mode="READY",
            )
            print("[Hardware] OLED display initialized.")
            break
        except (DisplayControllerError, ArduinoHardwareError) as exc:
            if oled_attempt == 0:
                time.sleep(0.35)
                try:
                    hw.ping()
                except ArduinoHardwareError:
                    pass
                continue
            print(f"[Hardware Warning] OLED initialization skipped: {exc}")

    dispatcher = EmmaCommandDispatcher(
        hardware=hw,
        servo_controller=servo_ctrl,
        movement_controller=mover,
        sensor_controller=sensor,
        display_controller=display,
        face_engine=OledFaceEngine(
            display_controller=display,
            idle_sleep_seconds=90.0,
        ),
        auto_ultrasonic=auto_sensor_enabled,
        camera_index=settings.camera_index,
        default_weather_city=settings.weather_city,
    )
    if auto_sensor_enabled and sensor.get_sensor_status().get("initialized"):
        dispatcher.refresh_ultrasonic_safety()
    return dispatcher


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line flags for selecting mode and hardware connection."""
    parser = argparse.ArgumentParser(
        description="Run EMMA AI conversational & voice-controlled assistant (Phase 9)."
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "voice", "text"),
        default=None,
        help=(
            "Input mode: 'auto' uses microphone and falls back to typing on errors, "
            "'voice' requires microphone, 'text' uses keyboard input only."
        ),
    )
    parser.add_argument(
        "--enable-hardware",
        action="store_true",
        help="Opt-in to connect to Arduino hardware (disabled by default for safety).",
    )
    parser.add_argument(
        "--enable-vision",
        action="store_true",
        help="Opt-in to run an initial built-in camera face check (never triggers movement).",
    )
    parser.add_argument(
        "--gesture-vision",
        action="store_true",
        help="Opt-in to run live camera hand-wave detection so EMMA waves back and says hello.",
    )
    parser.add_argument(
        "--auto-sensor",
        action="store_true",
        help="Automatically refresh ultrasonic distance and OLED safety status between turns and before movements.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run a step-by-step system health check across all modules and exit.",
    )
    return parser.parse_args(argv)


def run_system_check(
    settings: Optional[EmmaSettings] = None,
    enable_hardware: bool = False,
    enable_vision: bool = False,
) -> int:
    """Verify every EMMA subsystem and print a readable readiness summary."""
    cfg = settings if settings is not None else load_settings()
    print("=== EMMA AI ROBOT — SYSTEM HEALTH CHECK (PHASE 10) ===")

    # 1. Config & OpenAI key
    print(f"[1/6] Config & .env: {'PASS' if cfg.has_openai_api_key() else 'WARN (OPENAI_API_KEY not set)'}")

    # 2. Memory
    mem = EmmaMemory()
    memories = mem.retrieve_memories()
    print(f"[2/6] Local Memory: PASS ({len(memories)} saved memory item(s))")

    # 3. Emotion & Voice Intents
    emo = EmmaEmotion()
    sample_intent = recognize_voice_intent("emergency stop")
    print(
        f"[3/6] Emotion & Intents: PASS (emotion={emo.current_emotion}, "
        f"STOP intent={sample_intent.intent if sample_intent else 'NONE'})"
    )

    # 4. Voice (TTS / Mic)
    voice = EmmaVoice(settings=cfg)
    mic_ok = voice.is_microphone_available()
    print(f"[4/6] Voice Module: PASS (microphone detected={mic_ok}, text fallback available)")

    # 5. Vision
    try:
        detector = load_face_detector()
        profiles = list_registered_faces()
        vision_msg = (
            f"PASS (Haar detector={not detector.empty()}, "
            f"registered profiles={len(profiles)})"
        )
        if enable_vision:
            snap = recognize_single_snapshot(camera_index=cfg.camera_index)
            vision_msg += (
                f" | live snapshot faces={snap['face_count']}, "
                f"recognized={snap['recognized_names']}"
            )
    except EmmaVisionError as exc:
        vision_msg = f"WARN ({exc})"
    print(f"[5/6] Vision Module: {vision_msg}")

    # 6. Arduino Hardware (opt-in only)
    if not enable_hardware:
        print("[6/6] Arduino Hardware: SKIPPED (pass --enable-hardware to test live COM port)")
    else:
        dispatcher = setup_hardware_dispatcher(settings=cfg, enable_hardware=True)
        try:
            if dispatcher.hardware is not None and dispatcher.hardware.is_connected:
                print(f"[6/6] Arduino Hardware: PASS ({dispatcher.handle_user_input('check status')})")
            else:
                print("[6/6] Arduino Hardware: WARN (Could not connect to Arduino)")
        finally:
            dispatcher.emergency_stop()
            if dispatcher.hardware is not None:
                dispatcher.hardware.disconnect()

    print("=== SYSTEM CHECK COMPLETE ===")
    return 0


def _is_greeting_phrase(text: str) -> bool:
    cleaned = text.strip().lower().rstrip("?!., ")
    lowered = " ".join(cleaned.split())
    return any(
        lowered == kw or lowered.startswith(f"{kw} ")
        for kw in ("hello", "hi", "hey", "namaste", "good morning", "good evening")
    )


def _listen_once_with_fallback(voice: EmmaVoice, mode: str) -> Optional[str]:
    try:
        return voice.listen(mode=mode)
    except EmmaVoiceError as exc:
        print(f"[Voice Error] {exc}")
        return voice.listen_text()


def _handle_register_face_flow(
    brain: EmmaBrain,
    voice: EmmaVoice,
    mode: str,
    dispatcher: EmmaCommandDispatcher,
    user_text: str,
    register_fn: Callable[..., Dict[str, Any]] = register_face,
) -> None:
    """Guide consent + name + auto face capture inside voice/text mode."""
    name = extract_registration_name(user_text)
    if not name:
        dispatcher.face_engine.set_voice_state("CURIOUS", emotion="curious")
        voice.speak("Sure! What name should I save for your face?")
        spoken_name = _listen_once_with_fallback(voice, mode)
        if not spoken_name or is_exit_command(spoken_name):
            voice.speak("Okay, cancelled face registration.")
            return
        name = " ".join(spoken_name.strip().split()).title()

    dispatcher.face_engine.set_voice_state("CURIOUS", emotion="curious")
    voice.speak(
        f"Do you give permission to save {name}'s face locally on this computer? Say or type yes to confirm."
    )
    consent_reply = _listen_once_with_fallback(voice, mode)
    consent_norm = " ".join((consent_reply or "").strip().lower().split())
    if consent_norm not in {"yes", "y", "yeah", "haan", "ha", "ok", "okay", "sure", "confirm"}:
        voice.speak("Okay, face registration cancelled without saving.")
        dispatcher.face_engine.set_voice_state("WAITING", emotion="calm")
        return

    dispatcher.face_engine.set_voice_state("THINKING", emotion="curious")
    voice.speak(f"Looking at the camera now to capture {name}'s face automatically.")
    try:
        profile = register_fn(
            name=name,
            consent_given=True,
            camera_index=dispatcher.camera_index,
            auto_capture=True,
        )
        saved_name = str(profile.get("name", name))
        set_user = getattr(brain, "set_active_user", None)
        if callable(set_user):
            set_user(saved_name)
        dispatcher.greet_recognized_faces(
            recognized_names=[saved_name],
            unknown_count=0,
            allow_head_greeting=True,
            force_greet=True,
        )
        voice.speak(f"Hi {saved_name}! Your face is registered and I will greet you when you come back.")
    except DuplicateProfileError as exc:
        dispatcher.emotion.set_emotion("happy", "Already registered face")
        dispatcher.face_engine.set_voice_state("HELLO", emotion="happy")
        voice.speak(f"I already know you, {name}! ({exc})")
    except (ConsentRequiredError, FaceRecognitionError, EmmaVisionError) as exc:
        dispatcher.face_engine.set_voice_state("CONFUSED")
        voice.speak(f"Could not register face: {exc}")
    finally:
        dispatcher.face_engine.set_voice_state(
            "WAITING", emotion=dispatcher.emotion.current_emotion
        )


def run_conversation_loop(
    brain: EmmaBrain,
    voice: EmmaVoice,
    mode: str = "auto",
    dispatcher: Optional[EmmaCommandDispatcher] = None,
    enable_vision: bool = False,
    vision_poll_seconds: float = 8.0,
) -> int:
    """Run the interactive listen -> intent/brain -> speak loop until 'stop Emma'."""
    active_dispatcher = dispatcher if dispatcher is not None else EmmaCommandDispatcher()
    if hasattr(voice, "_on_state_change") and getattr(voice, "_on_state_change", None) is None:
        setattr(
            voice,
            "_on_state_change",
            lambda st: active_dispatcher.face_engine.set_voice_state(st, sync_now=True),
        )

    active_dispatcher.face_engine.set_voice_state(
        "SPEAKING", emotion=active_dispatcher.emotion.current_emotion
    )
    voice.speak("Hello! I am EMMA. Say or type 'stop Emma' whenever you want to exit.")
    active_dispatcher.face_engine.set_voice_state(
        "WAITING", emotion=active_dispatcher.emotion.current_emotion
    )
    last_vision_check = time.monotonic()
    last_obstacle_announced = bool(active_dispatcher._obstacle_blocked)

    while True:
        if (
            active_dispatcher.auto_ultrasonic
            and active_dispatcher.sensor_controller is not None
            and active_dispatcher.sensor_controller.get_sensor_status().get("initialized")
        ):
            safety_info = active_dispatcher.refresh_ultrasonic_safety()
            now_blocked = bool(safety_info.get("blocked"))
            if now_blocked and not last_obstacle_announced:
                voice.speak(
                    str(
                        safety_info.get("message")
                        or "Careful! Obstacle detected too close."
                    )
                )
            last_obstacle_announced = now_blocked

        if enable_vision and (time.monotonic() - last_vision_check) >= vision_poll_seconds:
            last_vision_check = time.monotonic()
            vis = active_dispatcher.check_camera_and_greet(
                allow_head_greeting=True,
                force_greet=False,
            )
            if vis.get("recognized_names"):
                set_user = getattr(brain, "set_active_user", None)
                if callable(set_user):
                    set_user(vis["recognized_names"][0])
            if vis.get("greeting_message"):
                active_dispatcher.face_engine.set_voice_state(
                    "HELLO", emotion="happy"
                )
                voice.speak(str(vis["greeting_message"]))
                active_dispatcher.face_engine.set_voice_state(
                    "WAITING", emotion=active_dispatcher.emotion.current_emotion
                )

        if not (
            active_dispatcher.servo_controller is not None
            and active_dispatcher.servo_controller.emergency_stopped
        ) and not active_dispatcher.face_engine.get_snapshot().safety_override and not active_dispatcher.face_engine.has_active_activity():
            active_dispatcher._safe_update_display(operating_mode="LISTENING")
        try:
            user_text = voice.listen(mode=mode)
        except EmmaVoiceError as exc:
            print(f"[Voice Error] {exc}")
            print("[Voice Error] Falling back to text input for this turn.")
            user_text = voice.listen_text()

        if user_text is None:
            tick_event = active_dispatcher.face_engine.tick(allow_blink=True)
            if tick_event == "SLEEP":
                active_dispatcher._safe_update_display(operating_mode="SLEEPING")
            continue

        if is_exit_command(user_text):
            active_dispatcher.emergency_stop()
            active_dispatcher.face_engine.set_sleep(True)
            save_summary = getattr(brain, "save_session_summary", None)
            if callable(save_summary):
                save_summary()
            voice.speak("Goodbye! Shutting down conversation mode.")
            return 0

        # Check interactive face registration or live camera greeting preview
        parsed_intent = recognize_voice_intent(user_text)
        if parsed_intent is not None and parsed_intent.intent == "REGISTER_FACE":
            _handle_register_face_flow(
                brain=brain,
                voice=voice,
                mode=mode,
                dispatcher=active_dispatcher,
                user_text=user_text,
            )
            continue

        if parsed_intent is not None and parsed_intent.intent == "OPEN_CAMERA":
            active_dispatcher.face_engine.set_voice_state(
                "LISTENING", emotion=active_dispatcher.emotion.current_emotion
            )
            cam_msg = active_dispatcher.open_camera_with_greetings(
                speak_fn=voice.speak,
                brain=brain,
            )
            voice.speak(cam_msg)
            active_dispatcher.face_engine.set_voice_state(
                "WAITING", emotion=active_dispatcher.emotion.current_emotion
            )
            continue

        if parsed_intent is not None and parsed_intent.intent == "TRACK_FACE":
            active_dispatcher.face_engine.set_voice_state(
                "CURIOUS", emotion="curious"
            )
            track_msg = active_dispatcher.track_face_copy_me(
                speak_fn=voice.speak,
                brain=brain,
            )
            voice.speak(track_msg)
            active_dispatcher.face_engine.set_voice_state(
                "WAITING", emotion=active_dispatcher.emotion.current_emotion
            )
            continue

        if parsed_intent is not None and parsed_intent.intent == "HANDS_UP":
            hands_msg = active_dispatcher.enter_hands_up_stance(speak_fn=voice.speak)
            if not active_dispatcher._awaiting_shoot_trigger:
                voice.speak(hands_msg)
            continue

        if parsed_intent is not None and parsed_intent.intent == "SHOOT_GAG":
            gag_msg = active_dispatcher.fire_shoot_gag(speak_fn=voice.speak)
            voice.speak(gag_msg)
            active_dispatcher.face_engine.set_voice_state(
                "WAITING", emotion=active_dispatcher.emotion.current_emotion
            )
            continue

        if parsed_intent is not None and parsed_intent.intent == "CHECK_WEATHER":
            weather_msg = active_dispatcher.perform_check_weather(
                user_text=user_text,
                default_city=getattr(getattr(voice, "settings", None), "weather_city", None),
            )
            voice.speak(weather_msg)
            active_dispatcher.face_engine.set_voice_state(
                "WAITING", emotion=active_dispatcher.emotion.current_emotion
            )
            continue

        if parsed_intent is not None and parsed_intent.intent == "SING_SONG":
            active_dispatcher.perform_sing_and_dance(
                user_text=user_text,
                speak_fn=voice.speak,
                brain=brain,
                sing_fn=getattr(voice, "sing", None),
            )
            active_dispatcher.face_engine.set_voice_state(
                "WAITING", emotion=active_dispatcher.emotion.current_emotion
            )
            continue

        if parsed_intent is not None and parsed_intent.intent in (
            "PLAY_RPS",
            "PLAY_REFLEX",
            "PLAY_QUIZ",
            "PLAY_GAME",
        ):
            chosen_game = parsed_intent.intent
            if chosen_game == "PLAY_GAME":
                voice.speak(
                    "Sure! What game should we play: Stone Paper Scissors, Reflex Duel, or Quiz?"
                )
                reply_choice = _listen_once_with_fallback(voice, mode)
                picked_intent = recognize_voice_intent(reply_choice or "")
                if picked_intent is not None and picked_intent.intent in (
                    "PLAY_RPS",
                    "PLAY_REFLEX",
                    "PLAY_QUIZ",
                ):
                    chosen_game = picked_intent.intent
                else:
                    lowered_choice = (reply_choice or "").lower()
                    if any(w in lowered_choice for w in ("stone", "rock", "paper", "scissor", "rps")):
                        chosen_game = "PLAY_RPS"
                    elif any(w in lowered_choice for w in ("reflex", "quick", "speed")):
                        chosen_game = "PLAY_REFLEX"
                    elif any(w in lowered_choice for w in ("quiz", "trivia")):
                        chosen_game = "PLAY_QUIZ"
                    else:
                        voice.speak("Okay, just say play stone paper scissors whenever you are ready!")
                        continue

            if chosen_game == "PLAY_RPS":
                play_stone_paper_scissors(
                    voice=voice,
                    dispatcher=active_dispatcher,
                    mode=mode,
                )
            elif chosen_game == "PLAY_REFLEX":
                play_reflex_duel(
                    voice=voice,
                    dispatcher=active_dispatcher,
                )
            elif chosen_game == "PLAY_QUIZ":
                active_name = getattr(brain, "_active_user_name", None) or (
                    active_dispatcher.last_recognized_names[0]
                    if active_dispatcher.last_recognized_names
                    else None
                )
                play_trivia_quiz(
                    voice=voice,
                    dispatcher=active_dispatcher,
                    mode=mode,
                    active_user_name=active_name,
                )
            active_dispatcher.face_engine.set_voice_state(
                "WAITING", emotion=active_dispatcher.emotion.current_emotion
            )
            continue

        # Check allowlisted voice intents (with STOP highest priority) BEFORE OpenAI.
        handled_reply = active_dispatcher.handle_user_input(user_text)
        if handled_reply is not None:
            if active_dispatcher.last_recognized_names:
                set_user = getattr(brain, "set_active_user", None)
                if callable(set_user):
                    set_user(active_dispatcher.last_recognized_names[0])
            active_dispatcher.face_engine.set_voice_state(
                "SPEAKING", emotion=active_dispatcher.emotion.current_emotion
            )
            voice.speak(handled_reply)
            active_dispatcher.face_engine.set_voice_state(
                "WAITING", emotion=active_dispatcher.emotion.current_emotion
            )
            continue

        active_dispatcher.emotion.update_from_text(user_text)
        if _is_greeting_phrase(user_text):
            active_dispatcher.emotion.set_emotion("happy", "Friendly spoken greeting")
        active_dispatcher.face_engine.set_voice_state(
            "THINKING", emotion=active_dispatcher.emotion.current_emotion
        )
        active_dispatcher._safe_update_display(operating_mode="THINKING")

        try:
            reply = brain.ask(user_text)
        except EmmaBrainError as exc:
            print(f"[AI Error] {exc}")
            active_dispatcher.face_engine.set_voice_state("CONFUSED")
            voice.speak("I had trouble reaching my AI service. Please check the error message.")
            continue

        is_greeting = _is_greeting_phrase(user_text)
        speak_state = "HELLO" if is_greeting else "SPEAKING"
        is_mem_reply = any(
            tok in reply.lower()
            for tok in ("i will remember", "saved memories", "here is what i remember")
        )
        active_dispatcher.face_engine.set_voice_state(
            speak_state, emotion=active_dispatcher.emotion.current_emotion
        )
        active_dispatcher._safe_update_display(
            operating_mode="MEMORY" if is_mem_reply else "SPEAKING"
        )
        if is_greeting:
            active_dispatcher.maybe_wave_greeting()
        voice.speak(reply)
        active_dispatcher.face_engine.set_voice_state(
            "WAITING", emotion=active_dispatcher.emotion.current_emotion
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Load configuration, initialize EMMA modules safely, and start loop."""
    args = parse_args(argv)
    settings: EmmaSettings = load_settings()

    if args.check:
        return run_system_check(
            settings=settings,
            enable_hardware=args.enable_hardware,
            enable_vision=args.enable_vision,
        )

    active_mode = args.mode if args.mode is not None else settings.voice_input_mode

    voice = EmmaVoice(settings=settings)
    dispatcher = setup_hardware_dispatcher(
        settings=settings,
        enable_hardware=args.enable_hardware,
        auto_ultrasonic=(True if args.auto_sensor else None),
    )

    if args.gesture_vision:
        from vision.hand_gesture import run_gesture_vision_loop

        voice.speak("Hello! Wave your hand at the camera and I will wave back.")
        try:
            run_gesture_vision_loop(
                dispatcher=dispatcher,
                voice=voice,
                settings=settings,
                enable_face_recognition=True,
            )
            return 0
        except EmmaVisionError as exc:
            print(f"[Gesture Vision Error] {exc}")
            return 1
        except KeyboardInterrupt:
            print("\nEMMA: Emergency stop triggered by user interrupt.")
            dispatcher.emergency_stop()
            return 0
        finally:
            if dispatcher.hardware is not None:
                dispatcher.emergency_stop()
                dispatcher.hardware.disconnect()

    memory = EmmaMemory()

    try:
        brain = EmmaBrain(settings=settings, memory=memory)
    except EmmaBrainConfigError as exc:
        print(f"[Configuration Error] {exc}")
        return 1

    if args.enable_vision:
        try:
            snap = recognize_single_snapshot(camera_index=settings.camera_index)
            greeting_msg = dispatcher.greet_recognized_faces(
                recognized_names=snap["recognized_names"],
                unknown_count=snap["unknown_count"],
                allow_head_greeting=False,
                primary_face_x_ratio=snap.get("primary_face_x_ratio"),
            )
            if snap.get("recognized_names"):
                brain.set_active_user(snap["recognized_names"][0])
            if greeting_msg:
                voice.speak(greeting_msg)
            elif snap["unknown_count"] > 0:
                print("[Vision] Unknown person observed. Staying calm with no automatic movement.")
        except EmmaVisionError as exc:
            print(f"[Vision Warning] Initial camera check skipped: {exc}")

    try:
        return run_conversation_loop(
            brain=brain,
            voice=voice,
            mode=active_mode,
            dispatcher=dispatcher,
            enable_vision=args.enable_vision,
        )
    except KeyboardInterrupt:
        print("\nEMMA: Emergency stop triggered by user interrupt.")
        dispatcher.emergency_stop()
        brain.save_session_summary()
        return 0
    finally:
        if dispatcher.hardware is not None:
            dispatcher.hardware.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
