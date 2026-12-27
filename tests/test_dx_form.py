"""大象比分近况解析的离线回归。"""
from datetime import datetime, timezone
from unittest import TestCase, main

from bs4 import BeautifulSoup
from jclq_model import dx_form as dx


META = {"tip_utc": datetime(2026, 12, 27, 17, tzinfo=timezone.utc), "league": "BBL", "league_cn": "德篮甲"}


def side(role, label, tid, name):
    return (f'<div class="versus-team-copy"><strong><a href="/team/basketball/10/{tid}">{name}</a></strong>'
            f'<em class="team-role {role}-role">{label}</em></div>')


def history(team, offset, won):
    rows = []
    for i in range(5):
        if i % 2:
            away, home = "对手", team
        else:
            away, home = team, "对手"
        score = "85 : 80" if (away == team) == won else "80 : 85"
        comp = "欧洲杯" if offset == 10 and i == 0 else "德篮甲"
        day = (27 if offset == 10 else 26) - i * 3
        rows.append(f'<tr><td>{comp}</td><td>2026-12-{day:02}</td>'
                    f'<td><span title="{away}"></span>'
                    f'<a class="history-score" href="/basketball/match/{offset+i}?tab=analysis">{score}</a>'
                    f'<span title="{home}"></span></td><td>{"胜" if won else "负"}</td></tr>')
    return (f'<section class="bk-recent-team"><div class="bk-recent-team-tools">'
            f'<strong title="{team}">{team}</strong></div><table class="bk-recent-table">'
            '<thead><tr><th class="bk-compact-matchup">客队 比分 主队</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></section>')


PAGE = ('<section class="bk-scoreboard"><time class="detail-kickoff">2026/12/28 01:00</time>'
        + side("away", "客队", 1, "甲队") + side("home", "主队", 2, "乙队")
        + '</section><section class="bk-ranking-card"><table><tr>'
          '<td class="focused team" title="甲队"><a href="/team/basketball/10/1">甲</a></td>'
          '<td class="focused team" title="乙队"><a href="/team/basketball/10/2">乙</a></td>'
          '</tr></table></section>' + history("乙队", 20, False) + history("甲队", 10, True))


def parse(html, **updates):
    return dx.parse_form(BeautifulSoup(html, "html.parser"), {**META, **updates})


class ReadForm(TestCase):
    def test_roles_and_date_basis(self):
        f = parse(PAGE)
        self.assertEqual((f["away"]["streak"], f["home"]["streak"]), (5, -5))
        self.assertEqual((f["away"]["days_rest"], f["home"]["days_rest"]), (1, 2))
        self.assertEqual(f["b2b_tag"], "客跨赛B2B")
        self.assertEqual(f["mu_margin_blind"], -0.4)
        self.assertEqual(f["mu_total_blind"], 165.0)
        self.assertIn("日期估算", f["fund_summary"])

    def test_reject_missing_or_unrelated_history(self):
        for original, bad in [('title="乙队"><a href="/team/basketball/10/2"', 'title="乙队"><a href="/team/basketball/10/3"'),
                              ('class="bk-recent-table"', 'class="wrong"'),
                              ('title="乙队">乙队', 'title="丙队">乙队'),
                              ('<span title="乙队">', '<span title="丙队">'),
                              ('客队 比分 主队', '主队 比分 客队'),
                              ('2026/12/28 01:00', '2026/12/28 02:00')]:
            with self.subTest(original=original):
                self.assertIsNone(parse(PAGE.replace(original, bad, 1)))
        self.assertIsNone(parse(PAGE, tip_utc="2026-12-28 01:00"))

    def test_reject_inconsistent_score_duplicate_or_future(self):
        for original, bad in [("80 : 85", "85 : 80"), ("80 : 85", "85 : 85"),
                              ("<td>负</td>", "<td>胜</td>"), ("2026-12-26", "2026-12-28"),
                              ("match/21?", "match/20?"), ("80 : 85", "-")]:
            with self.subTest(original=original, bad=bad):
                self.assertIsNone(parse(PAGE.replace(original, bad, 1)))


if __name__ == "__main__":
    main()
