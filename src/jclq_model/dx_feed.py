"""大象比分公开赛程和赛前页。独立核对赛程，分市场补缺，不签发单关许可。"""
from collections import Counter
from datetime import datetime
from email.utils import parsedate_to_datetime
import json
import math
import re
from statistics import median, pstdev
from threading import Event
import time

from bs4 import BeautifulSoup
import requests

from jclq_model.dx_form import parse_form
from jclq_model.dx_domestic import compare_markets
from jclq_model.market_monitor import merge_non_nba_fundamentals_conservative
from jclq_model.odds_math import devig_two_way, odds_to_fair_spread_home, odds_to_fair_total
from jclq_model.official import CST

ROOT = "https://www.dxvs.com"
# 仅在对应联赛内认定确定的译名。严禁按球队名子串或赔率相似程度配对。
ALIASES = {
    "BBL": {"布伦瑞克": "不伦瑞克", "乌尔姆兰蒂奥帕姆": "乌尔姆", "路德维希堡": "路德维希",
            "特力康": "波恩", "维切塔": "费希塔", "中央德国": "中部德国", "ALBA柏林": "阿尔巴",
            "维尔茨堡奥利弗": "维尔茨堡", "保罗沙": "班堡"},
    "NBL": {"凯恩斯太攀蛇": "凯恩斯", "布里斯班子弹": "布里斯班", "新西兰破坏者": "新西兰",
            "伊拉瓦拉老鹰": "伊拉瓦拉", "东南墨尔本凤凰": "东南墨尔本", "塔斯马尼亚跳伞蚁": "塔斯马尼亚"},
    "ACB": {"尤文图特": "约文图特", "巴斯克尼亚": "巴斯克", "拉科鲁尼亚": "拉科",
            "圣帕罗布哥斯": "布尔戈斯", "莱里达": "列伊达", "穆尔西亚": "穆尔天主",
            "瓦伦西亚": "巴伦西亚", "吉罗纳": "赫罗纳", "巴塞罗那": "巴萨", "皇家马德里": "皇马"},
    "EuroLeague": {"巴塞罗那": "巴萨", "皇家马德里": "皇马", "巴斯克尼亚": "巴斯克",
                   "瓦伦西亚": "巴伦西亚"},
}
LEAGUES = {"德篮甲": "BBL", "德篮联": "BBL", "西篮甲": "ACB", "西篮联": "ACB",
           "澳篮甲": "NBL", "澳篮联": "NBL", "欧篮联": "EuroLeague", "欧篮冠": "EuroLeague",
           "美职篮": "NBA", "美职女篮": "WNBA"}
MARKETS = {"handicap": "fair_sp_now", "europe": "ext_h_wp", "goals": "fair_tot_now", "analysis": "fundamentals"}
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": ROOT + "/preview/basketball",
}
_FORM_CACHE = {}


def page_data(soup, keys):
    """仅解码公开 HTML 自带的展示数据，不运行脚本或请求站内私有接口。"""
    node = soup.select_one("script#__NUXT_DATA__[type='application/json']")
    data = json.loads(node.string) if node else []
    if not isinstance(data, list) or len(data) > 50000:
        raise ValueError("page format")
    roots = [v for v in data if isinstance(v, dict) and keys <= v.keys()]
    if len(roots) != 1:
        raise ValueError("ambiguous page")
    def unpack(i, depth=0):
        if type(i) is not int or not 0 <= i < len(data) or depth > 9:
            raise ValueError("bad reference")
        v = data[i]
        if isinstance(v, list):
            return [unpack(j, depth+1) for j in v]
        if isinstance(v, dict):
            return {k: unpack(j, depth+1) for k, j in v.items()}
        return v
    return {k: unpack(roots[0][k]) for k in keys}


def index_page(soup, now):
    feed = page_data(soup, {"matches", "updatedAt", "sport"})
    if feed["sport"] != "basketball" or abs(now.timestamp() - feed["updatedAt"]/1000) > 180:
        raise ValueError("stale index")
    numbers = Counter(r.get("number") for r in feed["matches"])
    ids = Counter(str(r.get("id")) for r in feed["matches"])
    return {r["number"]: r for r in feed["matches"]
            if numbers[r["number"]] == ids[str(r["id"])] == 1
            and re.fullmatch(r"[1-9]\d{0,11}", str(r["id"])) and str(r["sellStatus"]) == "1"
            and r["time"]/1000 > now.timestamp()}


def same_game(r, game):
    try:
        if not game or game["number"] != r["code"]:
            return False
        tip = r["tip_utc"]
        league = r["league"]
        if not tip.tzinfo or int(tip.timestamp()*1000) != game["time"]:
            return False
        if LEAGUES.get(game["league"], game["league"]) != league:
            return False
        if not league:
            return False
        if re.fullmatch(r"\d{8}-\d+", r.get("mk", "")) and game["date"].replace("-", "") != r["mk"][:8]:
            return False
        names = ALIASES.get(league, {})
        def normal(s):
            return names.get(s, s)
        return (normal(game["home"]) != normal(game["away"]) and
                all(game[side] and normal(game[side]) == normal(r[side + "_cn"]) for side in ("away", "home"))
                and game["homeId"] != game["awayId"])
    except (TypeError, KeyError, AttributeError, ValueError, OverflowError):
        return False


def _fair(values, tab):
    if len(values) != 3:
        raise ValueError("line")
    left, line, right = map(float, values)
    if not (0.55 <= left <= 1.35 and 0.55 <= right <= 1.35 and math.isfinite(line)):
        raise ValueError("price")
    if tab == "handicap":
        # 页面顺序为客水、带符号的主队让分、主水。香港水位转十进制。
        return odds_to_fair_spread_home(line, 1 + right, 1 + left)
    if tab != "goals" or line <= 0:
        raise ValueError("total")
    return odds_to_fair_total(line, 1 + left, 1 + right)


def consensus(companies, tab):
    """每家只计一次，排除体彩转录、摘要和不成对的价格。只保存聚合值。"""
    values, opening = [], []
    ids = Counter(str(c.get("id")) for c in companies)
    names = Counter(str(c.get("name")).strip().casefold() for c in companies)
    for c in companies:
        name, cid = (c.get("name") or "").strip().casefold(), str(c.get("id"))
        if (not name or c.get("summary") is not False or not re.fullmatch(r"[1-9]\d*", cid)
                or cid == "16" or re.search("官|竞彩|体彩|平均|最大|最小|最高|最低", name)
                or ids[cid] != 1 or names[name] != 1):
            continue
        try:
            if tab == "europe":
                away, home = map(float, c["current"])
                if all(math.isfinite(x) and x > 1.02 for x in (home, away)):
                    values.append(devig_two_way(home, away, method="power").prob_a)
            else:
                values.append(float(_fair(c["current"], tab)))
                opening.append(float(_fair(c["opening"], tab)))
        except (TypeError, KeyError, ValueError, ArithmeticError):
            continue
    if not values:
        return {}
    if tab == "europe":
        return dict(ext_h_wp=round(median(values), 4), n_wp_books=len(values), wp_source="dxvs")
    kind = "sp" if tab == "handicap" else "tot"
    first = round(median(opening), 2) if len(values) == len(opening) else None
    current = round(median(values), 2)
    return {f"open_{kind}": first, f"fair_{kind}_now": current,
            f"{kind}_move": round(current-first, 2) if first is not None else None,
            f"n_{kind}_books": len(values), f"{kind}_book_std": round(pstdev(values), 2),
            f"{kind}_source": "dxvs", f"{kind}_books_detail": f"大象比分 {len(values)} 家"}


def parse_detail(soup, game, tab, meta, now):
    keys = {"id", "tab", "time", "homeId", "awayId", "home", "away", "leagueId", "status"}
    if tab != "analysis":
        keys.add("companies")
    item = page_data(soup, keys)
    if (item["tab"] != tab or item["status"] != "未开赛" or item["time"] <= now.timestamp()*1000
            or any(str(item[k]) != str(game[k]) for k in keys - {"tab", "companies", "status"})):
        raise ValueError("fixture identity")
    if tab == "analysis":
        form = parse_form(soup, meta)
        return {"fundamentals": form, "form_source": "dxvs"} if form else {}
    expected = {"handicap": ["客队", "让分", "主队"], "goals": ["大分", "总分", "小分"],
                "europe": ["客胜", "主胜"]}[tab]
    header = soup.select("table.bk-odds-table thead tr")
    if not header or [x.get_text(strip=True) for x in header[-1].find_all("th")][:len(expected)] != expected:
        raise ValueError("column order")
    return consensus(item["companies"], tab)


def read_page(session, path, stop):
    response = session.get(ROOT + path, timeout=(3, 6), allow_redirects=False)
    if response.status_code in (401, 403, 429, 567):
        stop.set()
    if response.status_code != 200:
        raise ValueError(f"HTTP_{response.status_code}")
    stamp = parsedate_to_datetime(response.headers["Date"])
    if abs(time.time() - stamp.timestamp()) > 180 or int(response.headers.get("Age", 0)) > 180:
        raise ValueError("stale response")
    if len(response.content) > 2_000_000:
        raise ValueError("oversized response")
    return BeautifulSoup(response.content.decode("utf-8-sig"), "html.parser")


def supplement(rows, primary, targets, health, *, budget=125, cross_check_form=False):
    """只请求缺少的市场（开启 cross_check_form 时对非 NBA 战绩执行 500+大象双源交叉防漏场取严）。"""
    result = {code: dict(item) for code, item in primary.items()}
    report = health["dxvs"] = dict(index=0, quoted=0, conflicts=0, single_agree=0, single_disagree=0,
                                   handicap=0, goals=0, europe=0, analysis=0)
    checks, issues = {}, Counter()
    stop = Event()
    start = time.monotonic()
    next_request = start + 2.5
    def record(exc):
        reason = str(exc) if re.fullmatch(r"HTTP_\d+|stale (?:response|index)|fixture identity|column order", str(exc)) else type(exc).__name__
        issues[reason] += 1

    try:
        with requests.Session() as session:
            session.headers.update(HEADERS)
            index = index_page(read_page(session, "/preview/basketball", stop), datetime.now(CST))
    except Exception as exc:
        record(exc)
        report["issues"] = dict(issues)
        print(f"::notice title=JCLQ DX::index unavailable {dict(issues)}")
        return result, checks
    plans = []
    for row in rows:
        code = row["code"]
        game = index.get(code)
        if not same_game(row, game):
            continue
        report["index"] += 1
        try:
            detail = compare_markets(row, game["markets"])
            checks[code] = detail
            report["quoted"] += int(bool(detail["matched"]))
            for key in ("conflicts", "single_agree", "single_disagree"):
                report[key] += len(detail[key])
        except Exception as exc:
            record(exc)
        if code not in targets:
            continue
        cur_item = result.get(code, {})
        needed = [
            tab
            for tab, field in MARKETS.items()
            if (
                (
                    tab == "analysis"
                    and row["league"] != "NBA"
                    and (
                        cur_item.get(field) is None
                        or (cross_check_form and cur_item.get("form_source") not in ("dxvs", "500+dxvs"))
                    )
                )
                or (tab != "analysis" and cur_item.get(field) is None)
            )
        ]
        if needed:
            plans.append((code, game, row, needed))

    for key, (ts, _) in list(_FORM_CACHE.items()):
        if start - ts >= 1800:
            del _FORM_CACHE[key]
    # 同站串行访问。先覆盖所有让分与欧指独赢，再分批补总分和低频战绩。
    with requests.Session() as session:
        session.headers.update(HEADERS)
        for tab in MARKETS:
            for code, game, row, needed in plans:
                if tab not in needed:
                    continue
                key = tuple(game[k] for k in ("id", "homeId", "awayId", "time"))
                if tab == "analysis" and key in _FORM_CACHE:
                    update = _FORM_CACHE[key][1]
                else:
                    if stop.is_set() or max(next_request, time.monotonic()) - start >= budget:
                        break
                    pause = next_request - time.monotonic()
                    if pause > 0:
                        time.sleep(pause)
                    next_request = time.monotonic() + 2.5
                    try:
                        soup = read_page(session, f"/basketball/match/{game['id']}?tab={tab}", stop)
                        update = parse_detail(soup, game, tab, row, datetime.now(CST))
                    except Exception as exc:
                        record(exc)
                        continue
                    if not update:
                        issues[tab+"_empty"] += 1
                        continue
                    if tab == "analysis":
                        _FORM_CACHE[key] = (start, update)
                existing = result.setdefault(code, {})
                if tab == "analysis" and existing.get("fundamentals") and existing.get("form_source") != "dxvs":
                    existing["fundamentals"] = merge_non_nba_fundamentals_conservative(
                        existing.get("fundamentals"), update.get("fundamentals")
                    )
                    existing["form_source"] = "500+dxvs"
                else:
                    existing.update(update)
                if tab != "analysis":
                    mixed = any(existing.get(k) is not None and existing.get(s) != "dxvs"
                                for k, s in (("fair_sp_now", "sp_source"), ("fair_tot_now", "tot_source"),
                                             ("ext_h_wp", "wp_source")))
                    existing["provider"] = "500 + 大象比分" if mixed else "大象比分"
                report[tab] += 1
    if sum(report[t] for t in MARKETS) < sum(len(plan[3]) for plan in plans) and next_request-start >= budget:
        issues["budget"] += 1
    report["issues"] = dict(issues)
    print(f"::notice title=JCLQ DX::{report}")
    return result, checks
