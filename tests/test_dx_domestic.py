"""大象比分第三方竞彩对照。全部使用离线样例。"""
from copy import deepcopy
from unittest import TestCase, main

from jclq_model.dx_domestic import compare_markets


def quote(key, name, line, single, options):
    return dict(key=key, name=name, line=line, single=single,
                options=[dict(key=k, label=label, value=value) for k, label, value in options])


class DomesticCheck(TestCase):
    def setUp(self):
        labels = ["客胜 " + s for s in ("1-5", "6-10", "11-15", "16-20", "21-25", "26+")]
        labels += [s.replace("客", "主") for s in labels]
        prices = {s.replace(" ", ""): i + 2.6 for i, s in enumerate(labels)}
        self.row = dict(sf_away_sp=1.70, sf_home_sp=1.75, rfsf_away_sp=1.61, rfsf_home_sp=1.82,
                        spread_home=-4.5, total_line=178.5, dxf_over_sp=1.87, dxf_under_sp=1.58,
                        sfc_sp_map=prices, ended=False, single_allowed_markets=["SFC", "DXF"])
        self.markets = [
            quote("had", "胜负", "", False, [("a", "客胜", "1.70"), ("h", "主胜", "1.75")]),
            quote("hhad", "让分胜负", "-4.5", True, [("a", "客胜", "1.61"), ("h", "主胜", "1.82")]),
            quote("ttg", "大小分", "178.5", False, [("h", "大分", "1.87"), ("l", "小分", "1.58")]),
            quote("crs", "胜分差", "", True, [
                (("l" if i < 6 else "w") + str(i % 6 + 1), s, str(i + 2.6)) for i, s in enumerate(labels)
            ]),
        ]

    def test_four_markets_independent_flags_and_no_mutation(self):
        for game in self.markets:
            game["options"].reverse()
        before = deepcopy((self.row, self.markets))
        self.assertEqual(compare_markets(self.row, self.markets), {
            "matched": ["SF", "RFSF", "DXF", "SFC"], "conflicts": [],
            "single_agree": ["SFC"], "single_disagree": ["RFSF", "DXF"]})
        self.assertEqual((self.row, self.markets), before)

    def test_unknown_single_never_implies_permission_or_refusal(self):
        del self.row["single_allowed_markets"]
        for row in (self.row, dict(self.row, single_allowed_markets="SFC")):
            result = compare_markets(row, self.markets)
            self.assertEqual(len(result["matched"]), 4)
            self.assertFalse(result["single_agree"] or result["single_disagree"])

    def test_wrong_side_sign_partial_bands_and_invalid_total(self):
        self.markets[0]["options"][0]["label"] = "主胜"
        self.markets[1]["line"] = "+4.5"
        self.markets[2]["options"][1]["value"] = "NaN"
        self.markets[3]["options"].pop()
        result = compare_markets(self.row, self.markets)
        self.assertEqual(result["conflicts"], ["SF", "RFSF", "DXF", "SFC"])
        self.assertFalse(result["matched"] or result["single_agree"] or result["single_disagree"])

    def test_duplicate_rows_or_options_and_wrong_prices(self):
        self.markets.append(deepcopy(self.markets[0]))
        self.markets[2]["options"][1]["key"] = "h"
        self.markets[3]["options"][-1]["value"] = "15.20"
        result = compare_markets(self.row, self.markets)
        self.assertEqual(result["matched"], ["RFSF"])
        self.assertEqual(result["conflicts"], ["SF", "DXF", "SFC"])

    def test_inactive_or_unusable_never_matches(self):
        self.assertFalse(compare_markets(dict(self.row, ended=True), self.markets)["matched"])
        source = self.markets[-1]
        for change in (dict(stale=True), dict(single="1"), dict(single=1), dict(single=None),
                       dict(line="-4.5"), dict(options=None), dict(key="unrecognized")):
            result = compare_markets(self.row, [dict(source, **change)])
            self.assertFalse(result["matched"] or result["single_agree"])
        source["options"][0]["expired"] = True
        self.assertFalse(compare_markets(self.row, [source])["matched"])


if __name__ == "__main__":
    main()
