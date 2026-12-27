"""读取大象比分赛前页，复用既有战绩模型，不推算上一场开球时刻。"""
from datetime import date, datetime
import re

from jclq_model import market_monitor as mm


def _identity(soup, role):
    # 该站左侧的布局 class 是 versus-home，实际是客队，以明示角色为准。
    markers = soup.select(f".bk-scoreboard .team-role.{role}-role")
    if len(markers) != 1 or markers[0].get_text(strip=True) != {"away": "客队", "home": "主队"}[role]:
        return None
    side = markers[0].find_parent(class_="versus-team-copy")
    anchor = side.select_one("strong a[href]") if side else None
    if not anchor or not re.fullmatch(r"/team/basketball/[1-9]\d*/[1-9]\d*", anchor["href"]):
        return None
    name = anchor.get_text(strip=True)
    # 积分榜可能使用简称。用完整队名和同联赛的球队链接交叉核对。
    ranking = [a for a in soup.select(".bk-ranking-card td.focused.team a[href]")
               if a["href"] == anchor["href"]]
    if not name or len(ranking) != 1 or ranking[0].parent.get("title") != name:
        return None
    return name, anchor["href"]


def _history(table, team, tip, league_cn):
    header = table.select_one("thead .bk-compact-matchup")
    if not header or header.get_text(" ", strip=True) != "客队 比分 主队":
        return None
    games = []
    seen = set()
    for row in table.select("tbody tr"):
        cells = row.find_all("td", recursive=False)
        if len(cells) < 4:
            return None
        comp = cells[0].get_text(strip=True)
        day = date.fromisoformat(cells[1].get_text(strip=True))
        names = [s.get("title") for s in cells[2].select("span[title]")]
        score = cells[2].select_one("a.history-score[href]")
        if not comp or not score or len(names) != 2 or not all(names) or names.count(team) != 1:
            return None
        ident = re.fullmatch(r"/basketball/match/([1-9]\d*)\?tab=analysis", score["href"])
        points = re.fullmatch(r"(\d{1,3})\s*:\s*(\d{1,3})", score.get_text(strip=True))
        if not ident or not points or ident[1] in seen or day >= tip.date():
            return None
        seen.add(ident[1])
        a, h = map(int, points.groups())
        own, opp = (a, h) if names[0] == team else (h, a)
        if not min(a, h) or a == h or cells[3].get_text(strip=True) != ("胜" if own > opp else "负"):
            return None
        games.append(dict(comp=comp, date=day, won=own > opp, team_pts=own, opp_pts=opp,
                          total=own + opp, margin=own - opp))
    if len(games) > 10:
        return None
    return mm._summarize_team_history(games, tip.date(), league_cn)


def parse_form(soup, meta):
    """传入已匹配场次的分析页。两队身份、历史或比分有矛盾时不提供基本面。"""
    try:
        raw_tip = meta["tip_utc"]
        tip = raw_tip if isinstance(raw_tip, datetime) else datetime.fromisoformat(str(raw_tip))
        if tip.tzinfo is None:
            return None
        tip = tip.astimezone(mm.CST)
        stamp = soup.select_one(".bk-scoreboard .detail-kickoff")
        if not stamp or stamp.get_text(strip=True) != tip.strftime("%Y/%m/%d %H:%M"):
            return None
        away = _identity(soup, "away")
        home = _identity(soup, "home")
        if not away or not home or away[0] == home[0] or away[1] == home[1]:
            return None
        tables = {}
        for section in soup.select(".bk-recent-team"):
            label = section.select_one(".bk-recent-team-tools strong[title]")
            tb = section.select("table.bk-recent-table")
            if not label or len(tb) != 1 or label["title"] in tables:
                return None
            tables[label["title"]] = tb[0]
        if set(tables) != {away[0], home[0]}:
            return None
        # 赛史日期与页首赛程统一使用北京时间。跨零点欧洲比赛也不额外扣一天。
        forms = [_history(tables[team], team, tip, meta.get("league_cn") or "") for team in (away[0], home[0])]
        result = mm._combine_team_form(*forms)
        if result:
            result["fund_summary"] += "（大象比分，休息间隔按北京时间日期估算）"
        return result
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return None
