"""Wind forecast lookup: team-code normalization and Eastern-time alignment."""

from datetime import datetime

import fantasy_intel.data.weather as weather


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_forecast_requested_in_eastern_time_and_nflverse_codes_resolve(monkeypatch):
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params)
        # Hours come back in the requested time zone: 13:00 ET is the kickoff hour
        return _Resp({"hourly": {"time": ["2026-12-13T10:00", "2026-12-13T13:00"], "windspeed_10m": [3.0, 22.0]}})

    monkeypatch.setattr(weather.requests, "get", fake_get)
    # nflverse "WSH" is Sleeper "WAS" (outdoor): must not be treated as unknown
    wind = weather.get_game_wind_forecast("WSH", datetime(2026, 12, 13, 13, 0))
    assert wind == 22.0
    assert calls and calls[0]["timezone"] == "America/New_York"
