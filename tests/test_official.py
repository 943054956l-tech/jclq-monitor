import copy
from datetime import datetime
import unittest
from jclq_model.official import CST, confirm_markets, read_board, read_finals

NOW = datetime(2026, 12, 22, 19, tzinfo=CST)
GAME = {"matchDate": "2026-12-22", "matchTime": "20:00:00", "matchNumStr": "周二303",
        "matchId": 456, "homeTeam": "甲", "awayTeam": "乙"}
POOL = {"poolCode": "HDC", "poolStatus": "Selling", "poolOddsType": "F",
        "single": 1, "bettingSingle": 1, "cbtSingle": 1, "bettingAllup": 1, "cbtAllUp": 1, "allUp": 1}
ROW = {**GAME, "matchStatus": "Selling", "poolStatus": "Selling", "isHide": 0,
       "sellStatus": 1, "businessDate": "2026-12-22", "poolList": [POOL],
       "hdc": {"h": "1.7", "a": "1.7", "goalLine": "-1.5", "updateDate": "2026-12-22", "updateTime": "11:42:00"}}
SOURCE = {"code": "周二303", "tip_utc": datetime.fromisoformat("2026-12-22T12:00:00+00:00"),
          "rfsf_home_sp": 1.7, "rfsf_away_sp": 1.7, "spread_home": -1.5, "single_allowed_markets": ["RFSF", "SFC"]}


def board(row):
    return read_board({"vtoolsConfig": {"offLineSaleStatus": 1},
                       "matchInfoList": [{"businessDate": "2026-12-22", "subMatchList": [row]}]}, NOW)


class Official(unittest.TestCase):
    def test_two_sources(self):
        game = copy.deepcopy(SOURCE)
        self.assertTrue(confirm_markets(game, board(ROW)))
        self.assertEqual(game["single_allowed_markets"], ["RFSF"])
        self.assertEqual(game["official_id"], "456")
        self.assertFalse(confirm_markets({**game, "code": "周五303"}, board(ROW)))
        self.assertFalse(confirm_markets({**game, "tip_utc": NOW}, board(ROW)))

    def test_closed_channel(self):
        for flag in ("single", "bettingSingle", "cbtSingle", "allUp", "cbtAllUp", "bettingAllup", "cbtValue"):
            game = copy.deepcopy(SOURCE)
            confirm_markets(game, board({**ROW, "poolList": [{**POOL, flag: 0}]}))
            self.assertEqual(game["single_allowed_markets"], [])

    def test_stale_or_unavailable(self):
        game = {**SOURCE, "rfsf_home_sp": 1.85}
        confirm_markets(game, board(ROW))
        self.assertIsNone(game["spread_home"])
        self.assertFalse(game["single_allowed_markets"])
        offline = copy.deepcopy(SOURCE)
        confirm_markets(offline, None)
        self.assertFalse(offline["single_allowed_markets"])
        self.assertEqual(offline["rfsf_home_sp"], 1.7)

    def test_only_completed_consistent_results(self):
        final = {**GAME, "status": 2, "finalScore": "79-95", "mnl": {"combination": "H"}}
        out = read_finals({"matchResult": [final, {**final, "status": 1},
                           {**final, "finalScore": "95-79"}]}, NOW.replace(hour=23))
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]["id"], out[0]["home_pts"], out[0]["away_pts"]), ("456", 95, 79))


if __name__ == "__main__":
    unittest.main()
