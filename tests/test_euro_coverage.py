"""500 页面的摘要、时间和场次归属测试。"""
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from jclq_model import market_monitor as mm


def reply(text, status=200):
    return SimpleNamespace(content=text.encode("gb18030"), headers={}, status_code=status)


def row(*fields):
    return "<tr>" + "".join(f"<td>{v}</td>" for v in fields) + "</tr>"


INDEX = ('<tr data-matchnum="周二302" data-matchdate="2026-12-23" data-matchtime="01:00"></tr>'
         '<tr><td><a href="https://odds.500.com/lq/rangfen.php?id=245488"></a></td></tr>'
         '<tr data-matchnum="周二303"><td>odds.500.com/lq/rangfen.php?id=245420</td></tr>')


class Coverage(TestCase):
    def test_hidden_rows(self):
        self.assertEqual(mm._index_500(INDEX, {"周二302"}, {"周二302": {"tip_cst": "12-23 01:00"}}),
                         {"周二302": "245488"})
        self.assertFalse(mm._index_500(INDEX, {"周二302"}, {"周二302": {"tip_cst": "12-23 01:05"}}))
        self.assertEqual(mm._html_500(reply(INDEX)), INDEX)
        self.assertEqual(mm._html_500(SimpleNamespace(content=INDEX.encode(), status_code=200, headers={})), INDEX)

    def test_current_away_home(self):
        opening = row('<input type="checkbox" value="33">', "易**", 1.1, 4.7, "", "", "", "", "")
        cur = row(2.40, 1.50, "", "", "")
        self.assertGreater(mm.parse_500_ouzhi_html(opening + cur), .5)

    def test_id_dedup(self):
        quote = row("", "伟*", .90, "+4.5", .90, "2021-05-01 12:00:00",
                    "-", "-", "-", "-", "pop(event,42,'44',245488,2)")
        result = mm.parse_500_rangfen_or_zongfen_html(quote + quote)
        self.assertEqual((result["n_books"], result["fair_now"], result["open"]), (1, 4.5, None))
        self.assertFalse(mm.parse_500_rangfen_or_zongfen_html(quote, True))

    @patch.object(mm.requests, "Session")
    def test_no_price_on_denial(self, session):
        session.return_value.get.side_effect = [reply(INDEX), reply("", 567)]
        with patch("builtins.print"):
            self.assertFalse(mm.fetch_500_euro_asian_consensus({"周二302", "周二303"}, polite_delay_sec=0))
        self.assertEqual(session.return_value.get.call_count, 2)

    def test_stale(self):
        response = reply(INDEX)
        response.headers["Age"] = "301"
        with self.assertRaises(ValueError):
            mm._html_500(response)

    @patch.object(mm, "_odds_transport")
    @patch.object(mm.requests, "Session")
    def test_transport_only_for_connection_failure(self, session, transport):
        session.return_value.get.side_effect = [reply(INDEX), mm.requests.ConnectionError()]
        transport.return_value = reply("", 403)
        with patch("builtins.print"):
            self.assertFalse(mm.fetch_500_euro_asian_consensus({"周二302"}, polite_delay_sec=0))
        transport.assert_called_once_with("https://odds.500.com/lq/rangfen.php?id=245488&r=1")


if __name__ == "__main__":
    main()
