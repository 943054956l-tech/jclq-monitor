"""离线检查篮彩双源、伤停覆盖及 NBA 近期战绩，不访问源站和邮件服务。"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from jclq_model import cloud_monitor as monitor
from jclq_model import live_predict as live
from jclq_model import player_injury as injuries


def row(num, **extra):
    data = dict(mk=f"20261225-{num}", code=f"周五{num}", ended=False, away_cn="客队", home_cn="主队",
                tip_utc=pd.Timestamp("2026-12-26T01:00:00Z"), cutoff_cst="12-25 21:36",
                sf_home_sp=1.70, sf_away_sp=1.71)
    return {**data, **extra}


class DomesticCoverage(unittest.TestCase):
    def run_board(self, first, second):
        info = {}
        with patch.object(live, "fetch_cpbao_jclq_live", return_value=first), \
                patch.object(live, "fetch_500_jclq_live", return_value=second):
            rows, wl, _ = live.fetch_jclq_live_dual_source(
                {}, slate_html_path="fresh-download", cross_check=True, source_health=info)
        return rows, wl, info

    def test_supplement_missing_only(self):
        first = row(301)
        rows, wl, info = self.run_board([first], [
            row(301, sf_home_sp=1.9, single_allowed_markets=["SF"]),
            row(302, single_allowed_markets=["DXF"]),
        ])
        self.assertEqual([r["code"] for r in rows], ["周五301", "周五302"])
        self.assertEqual(rows[0]["sf_home_sp"], 1.70)
        self.assertFalse(wl["20261225-301"])
        self.assertEqual(wl["20261225-302"], {"DXF"})
        self.assertEqual((info["backup_added"], info["conflicts"]), (1, 1))

    def test_stopped_rows_cannot_reopen_or_hide_other_games(self):
        rows, _, info = self.run_board([row(301, ended=True)], [row(301), row(302), row(302)])
        self.assertEqual([r["code"] for r in rows if not r["ended"]], ["周五302"])
        self.assertEqual(info["backup_added"], 1)

    def test_offline_slate_never_imports_current_day(self):
        with patch.object(live, "fetch_cpbao_jclq_live", return_value=[row(301, ended=True)]), \
                patch.object(live, "fetch_500_jclq_live") as backup:
            rows, _, _ = live.fetch_jclq_live_dual_source({}, slate_html_path="offline", include_ended=False)
            self.assertEqual(rows, [])
            backup.assert_not_called()

    def test_incomplete_primary_does_not_hide_backup(self):
        rows, _, info = self.run_board([row(301, tip_utc=None)], [row(301)])
        self.assertEqual(info["cpbao"], "unrecognized")
        self.assertEqual(rows, [row(301)])

    def test_error_page_is_not_empty_slate(self):
        aliases = {"nba_teams": {}}
        with self.assertRaises(ValueError):
            live.fetch_500_jclq_live(aliases, html_text="<p>Access denied</p>")
        self.assertEqual(live.fetch_500_jclq_live(aliases, html_text="<p>暂无在售比赛</p>"), [])
        with patch.object(live, "fetch_cpbao_jclq_live", side_effect=ValueError), \
                patch.object(live, "fetch_500_jclq_live", side_effect=TimeoutError):
            with self.assertRaises(RuntimeError):
                live.fetch_jclq_live_dual_source(aliases)

    def test_backup_failure_preserves_primary(self):
        info = {}
        with patch.object(live, "fetch_cpbao_jclq_live", return_value=[row(301)]), \
                patch.object(live, "fetch_500_jclq_live", side_effect=TimeoutError):
            rows, _, _ = live.fetch_jclq_live_dual_source({}, source_health=info)
        self.assertEqual(rows, [row(301)])
        self.assertEqual(info["wubai"], "unavailable")


class InjuryHealth(unittest.TestCase):
    def setUp(self):
        self.profiles = {"GS": {"one": object()}, "TOR": {"two": object()}}
        self.audits = [injuries.TeamInjuryAudit(team=t) for t in self.profiles]
        self.info = {"rotowire": "ok", "injury_teams": list(self.profiles)}

    def summary(self, feed):
        return injuries.summarize_injury_coverage(self.info, self.profiles, feed, "GS", "TOR", self.audits)

    def test_failure_is_not_clearance(self):
        with patch.object(injuries, "_get_http_session") as session:
            session.return_value.get.side_effect = TimeoutError
            feed = injuries.fetch_live_nba_injuries(source_health=self.info)
        self.assertEqual(self.info["espn_injuries"], "unavailable")
        self.assertEqual(self.info["rotowire"], "unavailable")
        state, text = self.summary(feed)
        self.assertEqual(state, "unknown")
        self.assertNotIn("无核心新伤", text)
        good = {"league": "NBA", "core_injuries": {"name": "OUT"}}
        lost = {"league": "NBA", "core_injuries": {}, "injury_status": "unknown"}
        self.assertFalse(monitor._compute_player_injury_diffs(good, lost))
        self.assertFalse(monitor._compute_player_injury_diffs(lost, good))

    def test_empty_team_list_differs_from_missing_team(self):
        response = Mock()
        response.json.return_value = {"injuries": [
            {"displayName": "Golden State Warriors", "injuries": []},
            {"displayName": "Toronto Raptors", "injuries": []},
        ]}
        with patch.object(injuries, "_get_http_session") as session:
            session.return_value.get.return_value = response
            feed = injuries.fetch_live_nba_injuries(include_flash=False, source_health=self.info)
        self.assertEqual(self.info["injury_teams"], ["GS", "TOR"])
        self.info["rotowire"] = "ok"
        self.assertEqual(self.summary(feed), ("verified", "无核心新伤"))
        self.info["injury_teams"].remove("GS")
        self.assertEqual(self.summary(feed)[0], "unknown")

    def test_missing_profile_and_known_injury(self):
        self.audits[0].fresh_outs.append("已知缺阵")
        status, text = self.summary({"TOR": [{"name": "No profile"}]})
        self.assertEqual(status, "unknown")
        self.assertIn("已知缺阵", text)
        self.assertIn("档案", text)

    def test_zero_gp_season_long_out_does_not_degrade_synced_team(self):
        synced_tor = {f"rot_{i}": SimpleNamespace(team_games_total=28) for i in range(9)}
        synced_gs = {f"rot_{i}": SimpleNamespace(team_games_total=28) for i in range(9)}
        profs = {"GS": synced_gs, "TOR": synced_tor}
        # 本季0出场的全程报销老伤(Out)不应误判为缺球员档案
        st_ok, txt_ok = injuries.summarize_injury_coverage(
            self.info,
            profs,
            {"TOR": [{"name": "Preseason ACL Rookie", "status": "Out", "type_abbr": "O", "short_comment": ""}]},
            "GS",
            "TOR",
            self.audits,
        )
        self.assertEqual(st_ok, "verified")
        self.assertNotIn("伤停待核", txt_ok)
        # 若本季0出场球员突然挂 Questionable/Probable 迎来赛季首秀，仍须提示档案待核
        st_debut, txt_debut = injuries.summarize_injury_coverage(
            self.info,
            profs,
            {"TOR": [{"name": "Debut Star", "status": "Questionable", "type_abbr": "Q", "short_comment": ""}]},
            "GS",
            "TOR",
            self.audits,
        )
        self.assertEqual(st_debut, "unknown")
        self.assertIn("主队球员档案", txt_debut)


class RecentForm(unittest.TestCase):
    def test_home_and_away_results_only_current_season(self):
        df = pd.DataFrame([
            (2027, "2026-12-03", "GS", "TOR", 103, 87),
            (2026, "2026-05-15", "GS", "TOR", 100, 83),
            (2027, "2026-12-02", "TOR", "GS", 80, 90),
            (2027, "2026-12-01", "TOR", "GS", 97, 80),
        ], columns=["season_end_year", "tipoff_utc", "home_team", "away_team", "home_pts", "away_pts"])
        df["h_ortg"] = df.home_pts
        df["a_ortg"] = df.away_pts
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "master.csv"
            df.to_csv(path, index=False)
            teams = live._build_nba_team_fundamentals(path)
        ctx = SimpleNamespace()
        live._apply_nba_recent_form(ctx, teams["TOR"], teams["GS"])
        self.assertEqual((ctx.away_recent_streak, ctx.home_recent_streak), (-2, 2))
        self.assertEqual(ctx.home_l10_win_rate, 2 / 3)


if __name__ == "__main__":
    unittest.main()
