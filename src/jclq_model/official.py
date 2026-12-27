"""中国竞彩网公开篮球开售表与完赛表。场次编号可能重复，必须同时核对开赛时间。"""
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
import json
import re
from urllib.parse import urlencode

import requests

CST = timezone(timedelta(hours=8))
BASE = "https://webapi.sporttery.cn/gateway/"
POOLS = {"SF": "mnl", "RFSF": "hdc", "DXF": "hilo", "SFC": "wnm"}


def _request(path, params):
    # 与公开计算器的参数格式一致，玩法列表保留逗号。
    response = requests.get(BASE + path, params=urlencode(params, safe=","), timeout=(3, 6), allow_redirects=False,
                            headers={"Accept": "application/json", "Cache-Control": "no-cache"})
    response.raise_for_status()
    if "Date" in response.headers:
        age = (datetime.now(CST) - parsedate_to_datetime(response.headers["Date"])).total_seconds()
        if abs(age) > 180 or int(response.headers.get("Age", 0)) > 180:
            raise ValueError("响应过期")
    payload = response.json()
    if str(payload.get("errorCode")) != "0" or payload.get("success") is False:
        raise ValueError("未取得官方记录")
    return payload["value"]


def _time(row, prefix="match"):
    stamp = f"{row[prefix+'Date']}T{row[prefix+'Time']}"
    return datetime.fromisoformat(stamp).replace(tzinfo=CST)


def _valid_id(row):
    return re.fullmatch(r"[1-9]\d{0,14}", str(row.get("matchId", "")))


def read_board(data, now):
    sale = str(data["vtoolsConfig"]["offLineSaleStatus"])
    if sale not in ("0", "1"):
        raise ValueError("未知官方销售状态")
    if sale == "0":
        return {}
    board = {}
    for group in data["matchInfoList"]:
        for row in group["subMatchList"]:
            if (not _valid_id(row) or row.get("businessDate") != group.get("businessDate")
                    or str(row.get("sellStatus")) != "1" or str(row.get("isHide")) != "0"
                    or row.get("matchStatus") != "Selling" or row.get("poolStatus") != "Selling"):
                continue
            tip = _time(row)
            if tip <= now:
                continue
            key = (row["matchNumStr"], tip)
            if key in board:
                raise ValueError("场次编号和时间重复")
            item = {"id": str(row["matchId"]), "single": set(), "parlay": set(), "quotes": {}}
            for market, code in POOLS.items():
                pools = [p for p in row["poolList"] if p.get("poolCode") == code.upper()]
                quote = row.get(code)
                if len(pools) != 1 or not quote:
                    continue
                p = pools[0]
                if (p.get("poolOddsType") != "F" or p.get("poolStatus") not in (None, "", "Selling")
                        or str(p.get("cbtValue")) == "0"):
                    continue
                if (p.get("poolCloseDate") or p.get("poolCloseTime")) and now >= _time(p, "poolClose"):
                    continue
                if (p.get("sellInitialDate") or p.get("sellInitialTime")) and now < _time(p, "sellInitial"):
                    continue
                if _time(quote, "update") > now + timedelta(seconds=30):
                    continue
                if p.get("fixedOddsgoalLine") and float(p["fixedOddsgoalLine"]) != float(quote["goalLine"]):
                    continue
                if all(str(p.get(k)) == "1" for k in ("single", "bettingSingle", "cbtSingle")):
                    item["single"].add(market)
                if all(str(p.get(k)) == "1" for k in ("allUp", "bettingAllup", "cbtAllUp")):
                    item["parlay"].add(market)
                item["quotes"][market] = quote
            board[key] = item
    return board


def fetch_board(now, *, health=None):
    """两份官方计算器入口使用相同校验。有效的空表或停售信号具有最终效力。"""
    errors = []
    if health is not None:
        health["official_requests"] = {}
    for channel in ("jc", "uniform"):
        try:
            # 统一入口使用官网混合计算器请求所有玩法的参数。
            params = {"channel": "c"}
            if channel == "jc":
                params["poolCode"] = "mnl,hdc,hilo,wnm"
            data = _request(f"{channel}/basketball/getMatchCalculatorV1.qry",
                            params)
            table = read_board(data, now)
        except (requests.RequestException, KeyError, ValueError, TypeError, AttributeError, OverflowError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if health is not None:
                health["official_requests"][channel] = status or type(exc).__name__
            errors.append(f"{channel}={status or type(exc).__name__}")
            if status in (401, 403, 429):
                break
        else:
            if health is not None:
                health["official_requests"][channel] = "matched" if table else "empty"
            if errors:
                print(f"::notice title=JCLQ official::官方备用表已响应 {' '.join(errors)}")
            return table
    print(f"::notice title=JCLQ official::官方开售表不可用，暂停单关 {' '.join(errors)}")
    return None


def confirm_markets(row, board):
    """单关同时要求官网和本轮第三方白名单。缺官方表时保留第三方过关报价供监控。"""
    item = (board or {}).get((row["code"], row.get("tip_utc")))
    row["official_id"] = item["id"] if item else None
    row["official_status"] = "unknown" if board is None else ("matched" if item else "unmatched")
    row["single_allowed_markets"] = sorted(set(row.get("single_allowed_markets") or []) &
                                           (item["single"] if item else set()))
    if board is None:
        return True
    if item is None:
        return False
    # 仅使用与官方同一盘口、同一赔率的玩法，不用混合时刻的报价计算奖金。
    fields = {"SF": {"h": "sf_home_sp", "a": "sf_away_sp"},
              "RFSF": {"h": "rfsf_home_sp", "a": "rfsf_away_sp", "goalLine": "spread_home"},
              "DXF": {"h": "dxf_over_sp", "l": "dxf_under_sp", "goalLine": "total_line"}}
    disabled = []
    for market, keys in fields.items():
        q = item["quotes"].get(market, {})
        try:
            ok = market in item["parlay"] and all(float(q[k]) == float(row[f]) for k, f in keys.items())
        except (KeyError, TypeError, ValueError):
            ok = False
        if not ok:
            for f in keys.values():
                row[f] = None
            disabled.append(market)
    q = item["quotes"].get("SFC", {})
    try:
        prices = {side + band: float(q[prefix+str(i)]) for side, prefix in (("客胜", "l"), ("主胜", "w"))
                  for i, band in enumerate(("1-5", "6-10", "11-15", "16-20", "21-25", "26+"), 1)}
    except (KeyError, ValueError, TypeError):
        prices = {}
    if not prices or prices != row.get("sfc_sp_map"):
        row["sfc_sp_map"] = {}
        disabled.append("SFC")
    row["official_blocked"] = disabled
    row["single_allowed_markets"] = sorted(set(row["single_allowed_markets"]) - set(disabled))
    return True


def read_finals(data, now):
    out = []
    for row in data["matchResult"]:
        if not _valid_id(row) or str(row.get("status")) != "2":
            continue
        score = str(row.get("finalScore", ""))
        if not re.fullmatch(r"\d{1,3}-\d{1,3}", score):
            continue
        away, home = map(int, score.split("-"))
        tip = _time(row)
        if (tip >= now or away == home or min(away, home) <= 0
                or not row.get("homeTeam") or not row.get("awayTeam") or row["awayTeam"] == row["homeTeam"]):
            continue
        verdict = (row.get("mnl") or {}).get("combination")
        if verdict and verdict != ("A" if away > home else "H"):
            continue
        out.append({"id": str(row["matchId"]), "code": row["matchNumStr"],
                    "tipoff_utc": tip.astimezone(timezone.utc).isoformat(), "away_pts": away, "home_pts": home})
    return out


def fetch_pending_finals(path: Path, now: datetime):
    if not path.exists():
        return []
    pending = [a for a in json.loads(path.read_text(encoding="utf-8"))["alerts"] if a.get("result") == "待核"
               and a["sent_cst"][:10] < now.date().isoformat()]
    if not pending:
        return []
    try:
        out = []
        pages = 1
        for page in range(1, 9):
            if page > pages:
                break
            data = _request("uniform/basketball/getUniformMatchResultV2.qry",
                            {"matchBeginDate": (now - timedelta(days=4)).date().isoformat(),
                             "matchEndDate": now.date().isoformat(), "leagueId": "", "pageSize": 100,
                             "isFix": 0, "pageNo": page})
            out.extend(read_finals(data, now))
            pages = int(data.get("pages") or 1)
        return out
    except (requests.RequestException, KeyError, ValueError, TypeError, AttributeError) as exc:
        print(f"[monitor] 官方赛果未完成核对 {type(exc).__name__}")
        return []
