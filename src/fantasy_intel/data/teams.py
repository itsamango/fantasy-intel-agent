"""NFL team-code normalization between nflverse and Sleeper."""

from __future__ import annotations

from typing import Any, Optional

# nflverse (schedules, depth charts, injuries, PBP) team codes -> Sleeper team codes.
# Unmapped codes pass through. Without this every Rams player ("LA" vs "LAR")
# reads as on bye and drops out of nflverse depth-chart / injury joins.
TEAM_CODE_ALIASES = {"LA": "LAR", "WSH": "WAS", "JAC": "JAX", "OAK": "LV", "SD": "LAC", "STL": "LAR"}


def sleeper_team_code(code: Any) -> Optional[str]:
    if code is None:
        return None
    code = str(code).upper()
    return TEAM_CODE_ALIASES.get(code, code)
