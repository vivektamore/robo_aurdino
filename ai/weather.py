"""Live real-time weather lookup for EMMA AI Robot (no API key required).

Uses Open-Meteo's free public geocoding and current-weather JSON endpoints
plus optional IP city detection via ipwho.is, keeping offline fallback clean.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional

_WMO_WEATHER_CODES: Dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "icy fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "light rain showers",
    81: "moderate rain showers",
    82: "heavy rain showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "heavy thunderstorm with hail",
}

_NON_CITY_WORDS = {
    "now",
    "today",
    "right now",
    "outside",
    "here",
    "currently",
    "there",
    "the weather",
    "weather",
}


def wmo_weather_description(code: int) -> str:
    """Convert a WMO numeric weather code into a human-friendly description."""
    return _WMO_WEATHER_CODES.get(int(code), "changing weather")


def extract_weather_city(user_text: str) -> Optional[str]:
    """Extract an optional city name from a weather question, or None."""
    cleaned = " ".join(re.sub(r"[?!.,]+", " ", user_text).strip().split())
    if not cleaned:
        return None

    match = re.search(
        r"\b(?:in|at|for|of)\s+([a-zA-Z][a-zA-Z\s]{1,40})$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if not match:
        return None

    candidate = re.sub(
        r"\b(?:now|today|right\s+now|currently|outside|please|kaisa\s+hai|batao)\b",
        "",
        match.group(1),
        flags=re.IGNORECASE,
    ).strip()
    if not candidate or candidate.lower() in _NON_CITY_WORDS:
        return None
    return " ".join(word.capitalize() for word in candidate.split())


def _default_fetch_json(url: str, timeout: float = 4.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "EMMA-AI-Robot/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(200_000).decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else {}


def fetch_weather_report(
    city: Optional[str] = None,
    default_city: Optional[str] = None,
    fetcher_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Fetch current temperature, humidity, wind, and condition for a city or auto-location."""
    fetch = fetcher_fn if fetcher_fn is not None else _default_fetch_json
    target_city = (city or default_city or "").strip()

    try:
        lat: Optional[float] = None
        lon: Optional[float] = None
        location_label = ""

        if target_city:
            encoded = urllib.parse.quote(target_city)
            geo_url = (
                f"https://geocoding-api.open-meteo.com/v1/search"
                f"?name={encoded}&count=1&language=en&format=json"
            )
            geo = fetch(geo_url)
            results = geo.get("results") or []
            if not results:
                return {
                    "ok": False,
                    "location": target_city,
                    "message": f"I could not find weather coordinates for {target_city}.",
                }
            top = results[0]
            lat = float(top["latitude"])
            lon = float(top["longitude"])
            city_name = str(top.get("name") or target_city).strip()
            country = str(top.get("country") or "").strip()
            location_label = f"{city_name}, {country}" if country else city_name
        else:
            ip_info = fetch("https://ipwho.is/")
            if ip_info.get("latitude") is None or ip_info.get("longitude") is None:
                return {
                    "ok": False,
                    "location": "",
                    "message": (
                        "I could not auto-detect your city. Ask like: what is the weather in Pune, "
                        "or set WEATHER_CITY in your .env file."
                    ),
                }
            lat = float(ip_info["latitude"])
            lon = float(ip_info["longitude"])
            city_name = str(ip_info.get("city") or "your area").strip()
            country = str(ip_info.get("country") or "").strip()
            location_label = f"{city_name}, {country}" if country else city_name

        weather_url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat:.4f}&longitude={lon:.4f}"
            "&current=temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code"
            "&timezone=auto"
        )
        data = fetch(weather_url)
        current = data.get("current") or {}
        if "temperature_2m" not in current:
            return {
                "ok": False,
                "location": location_label,
                "message": f"Weather service returned incomplete data for {location_label}.",
            }

        temp_c = float(current["temperature_2m"])
        feels_c = float(current.get("apparent_temperature", temp_c))
        humidity = int(round(float(current.get("relative_humidity_2m", 0))))
        wind_kmh = float(current.get("wind_speed_10m", 0.0))
        code = int(current.get("weather_code", 0))
        condition = wmo_weather_description(code)

        msg = (
            f"Currently in {location_label}, it is {temp_c:.1f} degrees Celsius "
            f"with {condition}, feels like {feels_c:.1f} degrees, "
            f"{humidity} percent humidity, and wind at {wind_kmh:.0f} kilometres per hour."
        )
        return {
            "ok": True,
            "location": location_label,
            "temperature_c": temp_c,
            "feels_like_c": feels_c,
            "humidity": humidity,
            "wind_kmh": wind_kmh,
            "weather_code": code,
            "condition": condition,
            "message": msg,
        }
    except Exception as exc:
        return {
            "ok": False,
            "location": target_city,
            "message": f"I could not check the weather right now ({exc}).",
        }
