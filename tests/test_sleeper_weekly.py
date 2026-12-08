"""Tests for the Sleeper per-week data path and its pbp enrichment."""

import pandas as pd
import pytest

import fantasy_intel.data.sleeper as sleeper_mod
from fantasy_intel.analytics.metrics import (
    RZ_IMPUTATION_DEFAULTS,
    attach_pbp_features,
    estimate_expected_fantasy_points,
)
from fantasy_intel.config import SCORING_HALF_PPR, SCORING_TEP
from fantasy_intel.data.loader import DataLoader


def _line(pid, team, pos, **stats):
    return {"player_id": pid, "team": team, "opponent": None, "game_id": None, "position": pos, "stats": stats}


class _WeeklySleeper:
    """SleeperClient stub serving two full weeks (2 teams) plus a partial week 3 (1 team)."""

    weeks = {
        1: [
            _line("1", "KC", "WR", off_snp=60, tm_off_snp=60, rec_tgt=9, rec_air_yd=60, pts_ppr=20, pts_half_ppr=16, rec=8),
            _line("2", "KC", "RB", off_snp=30, tm_off_snp=60, rec_tgt=3, rush_att=15, rush_rz_att=4, pts_ppr=12),
            _line("3", "BUF", "WR", off_snp=50, tm_off_snp=70, rec_tgt=10, rec_air_yd=100, pts_ppr=15),
            _line("4", "BUF", "TE", off_snp=0, tm_off_snp=70),  # inactive -> dropped
        ],
        2: [
            _line("1", "KC", "WR", off_snp=55, tm_off_snp=55, rec_tgt=6, pts_ppr=9),
            _line("3", "BUF", "WR", off_snp=60, tm_off_snp=60, rec_tgt=7, pts_ppr=11),
        ],
        3: [
            _line("1", "KC", "WR", off_snp=50, tm_off_snp=50, rec_tgt=5, pts_ppr=8),
        ],
    }

    def __init__(self, cache_dir=None):
        self.ttls = {}

    def get_nfl_state(self):
        return {"season": "2026", "week": 3, "season_type": "regular"}

    def get_all_players(self):
        return {
            "1": {"full_name": "Kc Wr", "position": "WR", "team": "KC"},
            "2": {"full_name": "Kc Rb", "position": "RB", "team": "KC"},
            "3": {"full_name": "Buf Wr", "position": "WR", "team": "BUF"},
            "4": {"full_name": "Buf Te", "position": "TE", "team": "BUF"},
        }

    def get_week_stats(self, season, week, ttl_hours=None, force_refresh=False):
        return self.weeks.get(week, [])


@pytest.fixture
def weekly_loader(monkeypatch, tmp_path):
    monkeypatch.setattr(sleeper_mod, "SleeperClient", _WeeklySleeper)
    loader = DataLoader(cache_dir=tmp_path)
    # 2 teams scheduled per week in this toy league
    monkeypatch.setattr(loader, "_expected_teams_by_week", lambda season: {1: 2, 2: 2, 3: 2})
    return loader


def test_sleeper_weekly_frame_shape_and_shares(weekly_loader):
    df = weekly_loader.get_sleeper_weekly_data(season=2026)

    # Partial week 3 (1 of 2 teams reported) is excluded; inactive TE dropped
    assert sorted(df["week"].unique()) == [1, 2]
    assert df.attrs["data_through_week"] == 2
    assert "4" not in set(df["player_id"])

    w1 = df[df["week"] == 1].set_index("player_id")
    assert w1.loc["2", "offense_pct"] == pytest.approx(0.5)  # real snaps / team snaps
    assert w1.loc["1", "target_share"] == pytest.approx(0.75)  # 9 of KC's 12 targets
    assert w1.loc["3", "target_share"] == pytest.approx(1.0)
    assert w1.loc["1", "wopr"] == pytest.approx(1.5 * 0.75 + 0.7 * 1.0)
    assert w1.loc["2", "rz_carries"] == 4
    assert w1.loc["1", "fantasy_points_half_ppr"] == 16


def test_sleeper_weekly_can_include_partial_week(weekly_loader):
    df = weekly_loader.get_sleeper_weekly_data(season=2026, include_partial_week=True)
    assert sorted(df["week"].unique()) == [1, 2, 3]


class _PbpLoader:
    def __init__(self, player_feats):
        self._feats = player_feats

    def get_pbp_opportunity_features(self, seasons=None):
        return {"player": self._feats}

    def get_player_ids(self):
        return pd.DataFrame([
            {"gsis_id": "00-0000001", "sleeper_id": "1"},
            {"gsis_id": "00-0000002", "sleeper_id": "2"},
            {"gsis_id": "00-0000009", "sleeper_id": "9"},
        ])


def _sleeper_rows():
    base = {"season": 2026, "season_type": "REG", "recent_team": "KC", "receptions": 0.0,
            "attempts": 0.0, "passing_yards": 0.0, "rz_targets": 0.0, "rz_pass_attempts": 0.0}
    return pd.DataFrame([
        # Week 1 matched in pbp; Sleeper air yards (completions only) = 20
        {**base, "player_id": "1", "player_display_name": "Kc Wr", "position": "WR", "week": 1,
         "targets": 8.0, "carries": 0.0, "receiving_air_yards": 20.0, "rz_carries": 0.0,
         "fantasy_points_ppr": 10.0},
        # Week 2 not yet in pbp: goal-line splits imputed from inside-20 carries
        {**base, "player_id": "2", "player_display_name": "Kc Rb", "position": "RB", "week": 2,
         "targets": 2.0, "carries": 18.0, "receiving_air_yards": 0.0, "rz_carries": 10.0,
         "fantasy_points_ppr": 14.0},
    ])


def test_attach_pbp_overrides_air_yards_and_imputes_red_zone():
    feats = pd.DataFrame([{
        "player_id": "00-0000001", "season": 2026, "week": 1,
        "carries_inside_10": 0, "carries_inside_5": 0, "targets_inside_10": 1, "end_zone_targets": 1,
        "high_value_touches": 8, "expected_receptions": 5.5, "pbp_rec_xfp_0ppr": 9.0,
        "pbp_rush_xfp": 0.0, "pass_attempts": 0, "pass_attempts_inside_10": 0, "pbp_pass_xfp": 0.0,
        "target_air_yards": 95.0, "pbp_schema_version": 2,
    }])
    out = attach_pbp_features(_sleeper_rows(), _PbpLoader(feats), seasons=[2026]).set_index("player_id")

    assert bool(out.loc["1", "pbp_matched"]) and not bool(out.loc["2", "pbp_matched"])
    # True target air yards replace completions-only Sleeper air yards on matched rows
    assert out.loc["1", "receiving_air_yards"] == 95.0
    # Unmatched row: too little matched volume to calibrate -> default ratios
    assert out.loc["2", "carries_inside_10"] == pytest.approx(10 * RZ_IMPUTATION_DEFAULTS["carries_inside_10"][1])
    assert out.loc["2", "carries_inside_5"] == pytest.approx(10 * RZ_IMPUTATION_DEFAULTS["carries_inside_5"][1])
    assert bool(out.loc["2", "pbp_imputed"])

    xfp = estimate_expected_fantasy_points(out.reset_index())
    assert (xfp["xfp_model"] == "situational").all()
    wr = xfp[xfp["player_id"] == "1"].iloc[0]
    # Matched receiving uses play-level xFP: 9.0 + 1.0 * 5.5 expected receptions
    assert wr["expected_fp_ppr"] == pytest.approx(14.5)


def test_qb_passing_xfp_is_per_row():
    rows = pd.DataFrame([
        {"player_id": "q", "position": "QB", "season": 2026, "week": 1, "targets": 0, "carries": 0,
         "attempts": 30, "passing_yards": 250, "pbp_pass_xfp": 15.0, "pbp_matched": True, "fantasy_points_ppr": 18.0},
        {"player_id": "q", "position": "QB", "season": 2026, "week": 2, "targets": 0, "carries": 0,
         "attempts": 30, "passing_yards": 250, "pbp_pass_xfp": 0.0, "pbp_matched": False, "fantasy_points_ppr": 18.0},
    ])
    out = estimate_expected_fantasy_points(rows).sort_values("week")
    assert out.iloc[0]["expected_fp_ppr"] == pytest.approx(15.0)
    # Unmatched week falls back to box score instead of collapsing to 0
    assert out.iloc[1]["expected_fp_ppr"] > 5.0


def test_fpoe_uses_league_scoring_points():
    rows = pd.DataFrame([
        {"player_id": "w", "position": "WR", "season": 2026, "week": 1, "targets": 8, "carries": 0,
         "receptions": 6, "fantasy_points_ppr": 16.0, "fantasy_points_half_ppr": 13.0},
    ])
    out = estimate_expected_fantasy_points(rows, scoring=SCORING_HALF_PPR).iloc[0]
    assert out["fantasy_points_league"] == 13.0
    assert out["fp_diff"] == pytest.approx(13.0 - out["expected_fp_ppr"], abs=0.01)


def test_tep_premium_applies_to_tight_ends_only():
    base = {"season": 2026, "week": 1, "targets": 8, "carries": 0, "receptions": 6,
            "fantasy_points_ppr": 12.0, "carries_inside_10": 0, "carries_inside_5": 0, "end_zone_targets": 0}
    rows = pd.DataFrame([{**base, "player_id": "te", "position": "TE"}, {**base, "player_id": "wr", "position": "WR"}])
    out = estimate_expected_fantasy_points(rows, scoring=SCORING_TEP).set_index("player_id")
    assert out.loc["te", "expected_fp_ppr"] > out.loc["wr", "expected_fp_ppr"]
    assert out.loc["te", "fantasy_points_league"] == pytest.approx(15.0)
    assert out.loc["wr", "fantasy_points_league"] == pytest.approx(12.0)


def test_unknown_schedule_drops_the_week_sleeper_still_calls_current(monkeypatch, tmp_path):
    """Schedule unavailable: a team count cannot tell a finished bye-heavy week from one
    waiting on Monday night, so the week Sleeper still calls current is dropped."""
    monkeypatch.setattr(sleeper_mod, "SleeperClient", _WeeklySleeper)
    loader = DataLoader(cache_dir=tmp_path)
    monkeypatch.setattr(loader, "_expected_teams_by_week", lambda season: {})
    df = loader.get_sleeper_weekly_data(season=2026)  # state week 3, data through week 3
    assert sorted(df["week"].unique()) == [1, 2]
    assert df.attrs["data_through_week"] == 2


def test_unknown_schedule_keeps_a_week_sleeper_has_moved_past(monkeypatch, tmp_path):
    class _Advanced(_WeeklySleeper):
        def get_nfl_state(self):
            return {"season": "2026", "week": 4, "season_type": "regular"}

    monkeypatch.setattr(sleeper_mod, "SleeperClient", _Advanced)
    loader = DataLoader(cache_dir=tmp_path)
    monkeypatch.setattr(loader, "_expected_teams_by_week", lambda season: {})
    df = loader.get_sleeper_weekly_data(season=2026)
    assert sorted(df["week"].unique()) == [1, 2, 3]


def test_unknown_schedule_drops_a_week_waiting_on_monday_night(monkeypatch, tmp_path):
    """26 of 28 scheduled teams have played (Sunday done, MNF pending) and the schedule
    is unavailable: a 26-team floor would accept the half-played week."""
    teams = [f"T{i:02d}" for i in range(32)]

    class _Sunday:
        def __init__(self, cache_dir=None):
            pass

        def get_nfl_state(self):
            return {"season": "2026", "week": 2, "season_type": "regular"}

        def get_all_players(self):
            return {f"{t}-wr": {"full_name": f"{t} WR", "position": "WR", "team": t} for t in teams}

        def get_week_stats(self, season, week, ttl_hours=None, force_refresh=False):
            reported = teams[:28] if week == 1 else teams[:26]
            return [_line(f"{t}-wr", t, "WR", off_snp=50, tm_off_snp=60, rec_tgt=5, pts_ppr=8) for t in reported]

    monkeypatch.setattr(sleeper_mod, "SleeperClient", _Sunday)
    loader = DataLoader(cache_dir=tmp_path)
    monkeypatch.setattr(loader, "_expected_teams_by_week", lambda season: {})
    df = loader.get_sleeper_weekly_data(season=2026)
    assert sorted(df["week"].unique()) == [1]
    assert df.attrs["data_through_week"] == 1


def test_schedule_fetch_failure_falls_back_to_stale_cache(monkeypatch, tmp_path):
    """nflverse 404s on a refresh: the expired cached schedule (byes!) must still be used."""
    import os

    import fantasy_intel.data.loader as loader_mod

    cached = pd.DataFrame([{"season": 2026, "week": 13, "home_team": "KC", "away_team": "DEN"}])
    cache_file = tmp_path / "schedules_2026.parquet"
    cached.to_parquet(cache_file, index=False)
    os.utime(cache_file, (0, 0))  # far past any TTL

    def boom(seasons):
        raise OSError("HTTP Error 404: Not Found")

    monkeypatch.setattr(loader_mod.nfl, "import_schedules", boom)
    out = DataLoader(cache_dir=tmp_path).get_schedules([2026])
    assert out[["week", "home_team", "away_team"]].to_dict("records") == [
        {"week": 13, "home_team": "KC", "away_team": "DEN"}
    ]


def _stale_cache(tmp_path, rows):
    import os

    cache_file = tmp_path / "schedules_2026.parquet"
    pd.DataFrame(rows).to_parquet(cache_file, index=False)
    os.utime(cache_file, (0, 0))  # far past any TTL
    return cache_file


def test_schedule_fallback_is_flagged_stale_and_fetched_once(monkeypatch, tmp_path):
    import fantasy_intel.data.loader as loader_mod
    from fantasy_intel.agent.advisor import stale_schedule_notes

    _stale_cache(tmp_path, [
        {"season": 2026, "week": 13, "game_type": "REG", "home_team": "KC", "away_team": "DEN",
         "total_line": None, "spread_line": None},
        {"season": 2026, "week": 19, "game_type": "WC", "home_team": "KC", "away_team": "BUF",
         "total_line": 48.0, "spread_line": 3.0},
    ])
    calls = []

    def boom(seasons):
        calls.append(seasons)
        raise OSError("HTTP Error 404: Not Found")

    monkeypatch.setattr(loader_mod.nfl, "import_schedules", boom)
    loader = DataLoader(cache_dir=tmp_path)
    out = loader.get_schedules([2026])
    loader.get_schedules([2026])
    assert len(calls) == 1                              # memoized: one failed fetch per loader
    assert out["game_type"].tolist() == ["REG"]         # REG filter applies to the cached copy
    assert list(out.attrs["stale_since"]) == [2026]
    notes = stale_schedule_notes(out, 2026, 13)
    assert any("cached copy" in n for n in notes)
    assert any("No Vegas lines for week 13" in n for n in notes)


def test_empty_schedule_fetch_does_not_overwrite_cache(monkeypatch, tmp_path):
    import fantasy_intel.data.loader as loader_mod

    cache_file = _stale_cache(tmp_path, [{"season": 2026, "week": 13, "game_type": "REG",
                                          "home_team": "KC", "away_team": "DEN"}])
    monkeypatch.setattr(loader_mod.nfl, "import_schedules", lambda seasons: pd.DataFrame())
    out = DataLoader(cache_dir=tmp_path).get_schedules([2026])
    assert len(pd.read_parquet(cache_file)) == 1        # cache kept
    assert out[["week", "home_team"]].to_dict("records") == [{"week": 13, "home_team": "KC"}]
