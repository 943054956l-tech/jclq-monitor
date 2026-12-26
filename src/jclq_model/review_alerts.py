"""只复盘确已通知的方案。按完整场次核对完赛库，不能核实的保留待核。"""

import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from jclq_model.odds_math import SFC_RANGES

CST = timezone(timedelta(hours=8))


def _utc(value):
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo:
            return dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        pass
    return None


def _snapshot(state, leg):
    matches = [m for m in state["matches"].values() if m["code"] == leg["code"]
               and (not leg.get("matchup") or m["matchup"] == leg["matchup"])]
    match = matches[0] if len(matches) == 1 else {}
    data = {key: match.get(key) for key in
            ("mk", "league", "away_abbr", "home_abbr", "tipoff_utc", "event_id", "matchup")}
    if match.get("official_id"):
        data["official_id"] = match["official_id"]
    data.update({k: leg[k] for k in ("code", "matchup", "market", "pick_code", "line", "sp", "selections")
                 if k in leg})
    return data


def _pair_leg(candidates, pair, prefix):
    """按通知对应的方向和场次取快照，旧记录有歧义时不猜。"""
    pick = pair.get(prefix + "pick_code")
    matches = [leg for leg in candidates if leg["code"] == pair.get(prefix + "code")
               and leg["matchup"] == pair.get(prefix + "matchup")
               and (not pick or leg.get("pick_code") == pick)]
    return matches[0] if len(matches) == 1 else None


def _tickets(state):
    strict = state.get("strict") or {}
    signature = strict.get("signature", "PASS")
    if signature != "PASS":
        legs = strict["legs"]
        if signature.startswith("SFC:"):
            _, code, labels = signature.split(":", 2)
            # “26+” 档本身带加号。
            legs = [dict(code=code, market="SFC", selections=re.split(r"\+(?=[主客]胜)", labels))]
        if legs:
            yield "正式", legs
        return
    watch = state.get("buy_watchlist") or {}
    ready = watch.get("ready_single_legs") or []
    for leg in ready:
        if not leg.get("single_allowed"):
            yield "一缺一", [leg]
    b_pairs = watch.get("plan_b_anchor_pairs") or []
    pairs = b_pairs or watch.get("rush_pair_suggestions") or []
    if not ready or not pairs:
        return
    pair = pairs[0]
    primary = _pair_leg(ready, pair, "leg1_")
    if not primary or pair.get("leg1_code") == pair.get("leg2_code"):
        return
    if b_pairs:
        second = _pair_leg(watch.get("safe_ml_anchors") or [], pair, "leg2_")
        if second and second["market"] == "SF":
            yield "B首选", [primary, second]
    else:
        # 抢盘第二腿可能不在展示的前五名中，按通知时的原始结构化字段冻结。
        fields = ("code", "matchup", "market", "pick_code", "line", "sp")
        if all("leg2_" + k in pair for k in fields):
            second = {k: pair["leg2_" + k] for k in fields}
        else:
            second = _pair_leg(watch.get("sniper_watchlist") or [], pair, "leg2_")
        if second:
            yield "抢盘参考（第二腿未达标）", [primary, second]


def _identity(legs):
    """复盘补入比分后，仍按首次通知的赛程、盘口及报价去重。"""
    fields = ("mk", "league", "tipoff_utc", "code", "matchup", "market", "pick_code",
              "line", "sp", "selections")
    return [[leg.get(k) for k in fields] for leg in legs]


def _grade(leg, away, home):
    market = leg.get("market")
    if market == "SFC":
        picks = leg["selections"]
        if picks and all(p in SFC_RANGES for p in picks):
            return any(SFC_RANGES[p][0] <= home - away <= SFC_RANGES[p][1] for p in picks)
        return None
    pick = leg.get("pick_code")
    if market == "SF" and pick in ("SF_AWAY", "SF_HOME"):
        return (home > away) == (pick == "SF_HOME")
    line = leg.get("line")
    if not isinstance(line, (float, int)) or not math.isfinite(line):
        return None
    if market == "RFSF" and pick in ("RFSF_AWAY", "RFSF_HOME"):
        # 优化器对两边都存主队视角让分。
        diff = home - away + line
        return (diff > 0) == (pick == "RFSF_HOME") if diff else None
    if market == "DXF" and pick in ("DXF_OVER", "DXF_UNDER"):
        diff = home + away - line
        return (diff > 0) == (pick == "DXF_OVER") if diff else None
    return None


def _official_score(leg, tip, official_results):
    """返回 (是否有相关记录, 可信比分或 None)。冲突、缺字段或无效比分不允许回退。"""
    match_id, code = leg.get("official_id"), leg["code"]
    scores = set()
    for row in official_results or ():
        same_id = bool(match_id) and row.get("id") == match_id
        same_slot = row.get("code") == code and _utc(row.get("tipoff_utc")) == tip
        if not (same_id or same_slot):
            continue
        if not (same_id and same_slot and isinstance(match_id, str) and match_id.strip() and code):
            return True, None
        away, home = row.get("away_pts"), row.get("home_pts")
        if type(away) is not int or type(home) is not int or min(away, home) <= 0 or away == home:
            return True, None
        scores.add((away, home))
    return bool(scores), next(iter(scores)) if len(scores) == 1 else None


def _settle(leg, source, event_id, away, home):
    won = _grade(leg, away, home)
    if won is not None:
        leg.update(final_source=source, final_event_id=event_id, away_pts=away, home_pts=home,
                   result="红" if won else "黑")


def _review(pending, master_csv, now, official_results):
    # NBA 完赛主库由 fetch_data 两次检查 completed。不同联赛不拼接同名队。
    targets = defaultdict(list)
    for ticket in pending:
        sent = datetime.strptime(ticket["sent_cst"], "%Y-%m-%d %H:%M:%S CST").replace(tzinfo=CST)
        for leg in ticket["legs"]:
            tip = _utc(leg["tipoff_utc"])
            if not tip or not sent < tip < now or "result" in leg:
                continue
            related, score = _official_score(leg, tip, official_results)
            if related:
                if score is not None:
                    _settle(leg, "official", leg["official_id"], *score)
                continue
            if leg["league"] == "NBA" and leg["away_abbr"] and leg["home_abbr"]:
                targets[leg["away_abbr"], leg["home_abbr"], tip].append(leg)
    if not targets or not master_csv.exists():
        return
    games = defaultdict(list)
    with master_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row.get("away_team"), row.get("home_team"), _utc(row.get("tipoff_utc"))
            if key in targets:
                games[key].append(row)
    for key, rows in games.items():
        if len(rows) != 1 or not rows[0].get("event_id"):
            continue
        game = rows[0]
        try:
            away, home = int(game["away_pts"]), int(game["home_pts"])
        except (ValueError, KeyError, TypeError):
            continue
        if min(away, home) <= 0 or away == home:
            continue
        for leg in targets[key]:
            if leg["event_id"] and str(leg["event_id"]) != game["event_id"]:
                continue
            _settle(leg, "nba_master", game["event_id"], away, home)


def record_and_review(state: dict, notified: bool, state_dir: Path, master_csv: Path,
                      official_results: list[dict] | None = None) -> str | None:
    """同一场次、选项、盘口及赔率只记首次通知。只记录推送，不能视为实际出票。"""
    path = state_dir / "alert_results.json"
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    book = json.loads(old) if old else {"version": 1, "alerts": []}
    alerts = book["alerts"]
    if not state.get("scan_time_cst") or (not alerts and not notified):
        return None
    stamp = state["scan_time_cst"]
    now = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S CST").replace(tzinfo=CST)
    if notified:
        for kind, legs in _tickets(state):
            snapshot = [_snapshot(state, leg) for leg in legs]
            snapshot.sort(key=lambda leg: leg["code"])
            if not any(a["kind"] == kind and _identity(a["legs"]) == _identity(snapshot) for a in alerts):
                alerts.append(dict(kind=kind, sent_cst=stamp, legs=snapshot, result="待核"))
    pending = [a for a in alerts if a["result"] == "待核" and a["sent_cst"][:10] < stamp[:10]]
    _review(pending, master_csv, now, official_results)
    notes = []
    for ticket in pending:
        legs = ticket["legs"]
        if all("result" in l for l in legs):
            result = "红" if all(l["result"] == "红" for l in legs) else "黑"
            ticket.update(result=result, checked_cst=stamp)
            scores = "、".join(f"{l['code']} {l['matchup']} {l['away_pts']}-{l['home_pts']}" for l in legs)
            notes.append(f"{ticket['sent_cst'][:10]} {ticket['kind']} {scores} {result}")
    content = json.dumps(book, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if alerts and content != old:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
    return "推送复盘（客队在前） " + " ｜ ".join(notes) if notes else None
