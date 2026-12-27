"""已按比赛、主客、开赛时刻及抓取时间核验的两份第三方报价，只用于监测。"""
from decimal import Decimal, InvalidOperation
import re


_BANDS = ("1-5", "6-10", "11-15", "16-20", "21-25", "26+")
_SFC = {prefix + str(i): (side + " " + band, side + band)
        for prefix, side in (("l", "客胜"), ("w", "主胜"))
        for i, band in enumerate(_BANDS, 1)}
_MARKETS = {
    "SF": ("had", "胜负", None, {"a": ("客胜", "sf_away_sp"), "h": ("主胜", "sf_home_sp")}),
    "RFSF": ("hhad", "让分胜负", "spread_home",
             {"a": ("客胜", "rfsf_away_sp"), "h": ("主胜", "rfsf_home_sp")}),
    "DXF": ("ttg", "大小分", "total_line",
            {"h": ("大分", "dxf_over_sp"), "l": ("小分", "dxf_under_sp")}),
    "SFC": ("crs", "胜分差", None, _SFC),
}


def _unavailable(obj):
    return any(obj.get(key) for key in ("ended", "expired", "stale", "closed", "suspended"))


def _number(value):
    text = str(value).strip()
    if not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", text):
        raise ValueError("无效数值")
    return Decimal(text)


def _same_quote(row, quote, market):
    _, name, line, fields = _MARKETS[market]
    if quote.get("name") != name or type(quote.get("single")) is not bool or _unavailable(quote):
        return False
    if line:
        point = _number(quote.get("line"))
        if point != _number(row.get(line)) or (market == "DXF" and point <= 0):
            return False
    elif quote.get("line") not in (None, ""):
        return False
    values = row.get("sfc_sp_map") if market == "SFC" else row
    options = quote.get("options")
    if not isinstance(values, dict) or not isinstance(options, list) or len(options) != len(fields):
        return False
    if market == "SFC" and set(values) != {field for _, field in fields.values()}:
        return False
    seen = set()
    for option in options:
        if not isinstance(option, dict) or _unavailable(option):
            return False
        key = option.get("key")
        if key not in fields or key in seen:
            return False
        seen.add(key)
        label, field = fields[key]
        price = _number(option.get("value"))
        if option.get("label") != label or price <= 1 or price != _number(values.get(field)):
            return False
    return True


def compare_markets(row, markets):
    """每项玩法独立核对。缺少第三方单关标记时只比较报价，结果不授权开售。"""
    result = {"matched": [], "conflicts": [], "single_agree": [], "single_disagree": []}
    if not isinstance(row, dict) or _unavailable(row) or not isinstance(markets, list):
        return result
    allowed = row.get("single_allowed_markets")
    known = (isinstance(allowed, (list, tuple, set, frozenset))
             and all(isinstance(k, str) and k in _MARKETS for k in allowed))
    for market, (key, name, _, _) in _MARKETS.items():
        rows = [m for m in markets if isinstance(m, dict) and (m.get("key") == key or m.get("name") == name)]
        if not rows:
            continue
        try:
            valid = len(rows) == 1 and rows[0].get("key") == key and _same_quote(row, rows[0], market)
        except (InvalidOperation, TypeError, ValueError):
            valid = False
        if not valid:
            result["conflicts"].append(market)
            continue
        result["matched"].append(market)
        if known:
            if (market in allowed) != rows[0]["single"]:
                result["single_disagree"].append(market)
            elif rows[0]["single"]:
                result["single_agree"].append(market)
    return result
