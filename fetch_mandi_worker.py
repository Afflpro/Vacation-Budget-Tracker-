import re
import os
import json
from datetime import datetime, timedelta, timezone
IST = timezone(timedelta(hours=5, minutes=30))
import requests

CACHE_FILE = "mandi_cache.json"
AGMARKNET_BASE = "https://api.agmarknet.gov.in/v1"
DATA_GOV_KEY = "579b464db66ec23bdd0000017410a5eb1b9242687e2edc925b16d7ff"
DATA_GOV_RESOURCE = "9ef84268-d588-465a-a308-a864a43d0070"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Origin": "https://agmarknet.gov.in",
    "Referer": "https://agmarknet.gov.in/",
    "Accept": "application/json",
    "Content-Type": "application/json",
}

# Exact mapping from official Agmarknet commodity names -> app crop keys
AGMARKNET_MAP = {
    "maize": ["maize"],
    "wheat": ["wheat"],
    "rice": ["paddy(common)", "paddy(dhan)(common)", "paddy", "rice"],
    "cotton": ["cotton"],
    "chickpea": ["gram", "bengal gram", "chana"],
    "pigeonpeas": ["arhar", "tur", "red gram"],
    "blackgram": ["urad", "black gram", "urd"],
    "mungbean": ["moong", "green gram", "mung"],
    "lentil": ["lentil", "masur", "masoor", "lentil (masur)"],
    "jute": ["jute"],
    "coconut": ["copra", "coconut"],
    "mothbeans": ["moth"],
    "kidneybeans": ["rajma", "kidney"],
    "banana": ["banana"],
    "grapes": ["grapes"],
    "apple": ["apple"],
    "mango": ["mango"],
    "orange": ["orange"],
    "papaya": ["papaya"],
    "pomegranate": ["pomegranate"],
    "watermelon": ["water melon", "watermelon"],
    "muskmelon": ["musk melon", "muskmelon", "kharbuja"],
    "coffee": ["coffee"],
    "sugarcane": ["sugarcane"],
}

YIELD_KG_HA = {
    "rice": 3600, "wheat": 3500, "cotton": 1800, "maize": 3200,
    "chickpea": 1200, "pigeonpeas": 1100, "blackgram": 900, "mungbean": 850,
    "mothbeans": 700, "lentil": 950, "kidneybeans": 1000, "banana": 35000,
    "grapes": 20000, "apple": 12000, "mango": 8000, "orange": 14000,
    "papaya": 40000, "pomegranate": 10000, "watermelon": 25000,
    "muskmelon": 18000, "jute": 2800, "coffee": 1500, "coconut": 8000,
    "sugarcane": 75000,
}



# --- PAN-INDIA 12-CROP AGMARKNET EXTENSION ---
AGMARKNET_MAP.update({
    "mustard":   ["mustard", "rapeseed", "sarson", "raya", "toria"],
    "potato":    ["potato"],
    "barley":    ["barley (jau)", "barley(jau)", "barley"],
    "bajra":     ["bajra(pearl millet/cumbu)", "bajra (pearl millet/cumbu)", "bajra", "pearl millet"],
    "jowar":     ["jowar(sorghum)", "jowar (sorghum)", "jowar", "sorghum"],
    "ragi":      ["ragi (finger millet)", "ragi(finger millet)", "ragi", "finger millet"],
    "soybean":   ["soyabean", "soybean"],
    "groundnut": ["groundnut", "ground nut", "groundnut pods (raw)", "groundnut (split)"],
    "onion":     ["onion"],
    "tomato":    ["tomato"],
    "turmeric":  ["turmeric"],
    "tea":       ["tea", "tea(leaf)", "tea (leaf)", "green tea"],
})

YIELD_KG_HA.update({
    "wheat": 4200, "mustard": 1550, "potato": 23000, "barley": 3100,
    "bajra": 1850, "jowar": 1650, "ragi": 1750, "soybean": 1450,
    "groundnut": 1950, "sugarcane": 74000, "tea": 9200,
    "onion": 18500, "tomato": 24000, "turmeric": 4600,
})

def _to_float(val):
    if val is None or val == "" or str(val).strip() in ("-", "NA", "N/A", "null"):
        return None
    try:
        return float(str(val).replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def _fmt_date(d_str: str) -> str:
    """Converts '21-11-2026' or '2026-11-21' into '21 Nov 2026'."""
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%d %b %Y"):
        try:
            return datetime.strptime(d_str.strip(), fmt).strftime("%d %b %Y")
        except Exception:
            continue
    return d_str.strip()


def _match_crop_key(cmdt_name: str):
    low = (cmdt_name or "").lower().strip()
    if not low:
        return None

    # Ignore processed oils/cakes/seeds/greens that distort primary crop mandi prices
    if any(bad in low for bad in (" oil", "cake", "flour", "powder", "chips")):
        return None

    # 1. Exact alias match first
    for crop_key, aliases in AGMARKNET_MAP.items():
        if low in aliases:
            return crop_key

    # 2. Guarded substring / token match
    for crop_key, aliases in AGMARKNET_MAP.items():
        if crop_key == "tea":
            # Prevent 'teasel gourd' or other substrings from matching 'tea'
            if re.search(r"\btea\b", low):
                return "tea"
            continue
        for al in aliases:
            if al in low:
                if crop_key == "rice" and ("fine" in low or "basmati" in low):
                    continue
                if crop_key == "potato" and "sweet" in low:
                    continue
                if crop_key == "onion" and ("green" in low or "leaf" in low or "seed" in low):
                    continue
                if crop_key == "mustard" and ("leaf" in low or "saag" in low):
                    continue
                if crop_key == "turmeric" and "raw" in low:
                    continue
                return crop_key
    return None


def _fetch_agmarknet_day(date_iso: str) -> list[dict]:
    """Fetches all paginated cumm_data_sp records for a specific date from official Agmarknet."""
    all_recs = []
    seen_names = set()

    # 1. Try POST dashboard-data with pagination
    for page in range(1, 6):
        try:
            r = requests.post(
                f"{AGMARKNET_BASE}/dashboard-data/",
                json={"dashboard": "cumm_data_sp", "date": date_iso, "page": page, "itemsPerPage": 50},
                headers=HEADERS,
                timeout=12,
            )
            if r.status_code != 200:
                break
            payload = r.json()
            if payload.get("status") not in ("success", True):
                break
            recs = (payload.get("data") or {}).get("records") or []
            if not recs:
                break
            for rec in recs:
                nm = rec.get("cmdt_name", "")
                if nm and nm not in seen_names:
                    seen_names.add(nm)
                    all_recs.append(rec)
            pag = payload.get("pagination") or {}
            total_pages = int(pag.get("total_pages") or 1)
            if page >= total_pages:
                break
        except Exception:
            break

    # 2. Fallback to GET dashboard-default-data if POST returned nothing
    if not all_recs:
        try:
            r = requests.get(
                f"{AGMARKNET_BASE}/dashboard-default-data/",
                params={"dashboard": "cumm_data_sp", "date": date_iso},
                headers=HEADERS,
                timeout=12,
            )
            if r.status_code == 200:
                payload = r.json()
                recs = (payload.get("data") or {}).get("records") or []
                all_recs.extend(recs)
        except Exception:
            pass

    return all_recs


def update_cache_from_agmarknet():
    existing = {}
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}

    commodities = existing.get("commodities", {})
    # Clean any legacy fake 120.0 arrival artifacts before syncing real data
    for k, entry in commodities.items():
        if isinstance(entry, dict) and isinstance(entry.get("history"), list):
            entry["history"] = [
                h for h in entry["history"]
                if not (h.get("arrival") == 120.0 and entry.get("source_api") != "agmarknet_v1")
            ]

    print(f"[{datetime.now(IST).strftime('%H:%M:%S IST')}] Syncing REAL daily prices from official api.agmarknet.gov.in ...")

    # Pull up to 7 real reporting days from the last 10 calendar days
    daily_series = {}   # crop_key -> { "21 Nov 2026": {"date": ..., "price": ..., "arrival": ...} }
    latest_meta = {}    # crop_key -> latest full record

    today = datetime.now()
    collected_dates = set()

    for offset in range(0, 10):
        d_iso = (today - timedelta(days=offset)).strftime("%Y-%m-%d")
        recs = _fetch_agmarknet_day(d_iso)
        if not recs:
            continue

        for rec in recs:
            crop_key = _match_crop_key(rec.get("cmdt_name", ""))
            if not crop_key:
                continue
            price = _to_float(rec.get("as_on"))
            if not price or price <= 0:
                continue

            rep_raw = rec.get("reported_date") or d_iso
            rep_fmt = _fmt_date(rep_raw)
            arr_mt = _to_float(rec.get("cumm_arr"))
            collected_dates.add(rep_fmt)

            daily_series.setdefault(crop_key, {})
            if rep_fmt not in daily_series[crop_key]:
                daily_series[crop_key][rep_fmt] = {
                    "date": rep_fmt,
                    "price": round(price, 2),
                    "arrival": round(arr_mt, 2) if arr_mt is not None else None,
                }

            # Keep the newest reported_date record as the headline official snapshot
            prev_latest = latest_meta.get(crop_key)
            if prev_latest is None:
                latest_meta[crop_key] = (rep_fmt, rec)
            else:
                try:
                    d_new = datetime.strptime(rep_fmt, "%d %b %Y")
                    d_old = datetime.strptime(prev_latest[0], "%d %b %Y")
                    if d_new > d_old:
                        latest_meta[crop_key] = (rep_fmt, rec)
                except Exception:
                    pass

        if len(collected_dates) >= 7:
            break

    updated_official = 0
    for crop_key, (rep_fmt, rec) in latest_meta.items():
        as_on = _to_float(rec.get("as_on"))
        msp = _to_float(rec.get("msp_price"))
        dev_rs = _to_float(rec.get("deviation_from_msp"))
        dev_pct = _to_float(rec.get("deviation_percent"))
        arr_mt = _to_float(rec.get("cumm_arr"))
        last_5d = _to_float(rec.get("last_five_day"))
        week_ago = _to_float(rec.get("one_week_ago"))
        month_ago = _to_float(rec.get("one_month_ago"))
        yr_ago = _to_float(rec.get("one_yr_ago"))

        hist_list = list(daily_series.get(crop_key, {}).values())
        hist_list.sort(key=lambda h: datetime.strptime(h["date"], "%d %b %Y"))
        hist_list = hist_list[-7:]

        # Real observed price range from official Agmarknet daily + benchmark values (NO fake multipliers)
        real_vals = [h["price"] for h in hist_list]
        for b in (as_on, last_5d, week_ago, month_ago):
            if b and b > 0:
                real_vals.append(b)
        min_p = round(min(real_vals), 2)
        max_p = round(max(real_vals), 2)

        commodities[crop_key] = {
            "commodity_name": rec.get("cmdt_name", crop_key.capitalize()),
            "reported_date": rep_fmt,
            "source_api": "agmarknet_v1",
            "msp_2026_27": round(msp, 2) if msp else None,
            "deviation_from_msp": round(dev_rs, 2) if dev_rs is not None else None,
            "deviation_percent": round(dev_pct, 1) if dev_pct is not None else None,
            "official_trend": rec.get("trend") or "stable",
            "current_price": round(as_on, 2),
            "min_price": min_p,
            "max_price": max_p,
            "arrival_mt": round(arr_mt, 2) if arr_mt is not None else None,
            "arrival_unit": "MT",
            "last_five_day": round(last_5d, 2) if last_5d else None,
            "one_week_ago": round(week_ago, 2) if week_ago else None,
            "one_month_ago": round(month_ago, 2) if month_ago else None,
            "one_yr_ago": round(yr_ago, 2) if yr_ago else None,
            "yield_kg_ha": YIELD_KG_HA.get(crop_key, 2500),
            "history": hist_list,
        }
        updated_official += 1

    # Secondary sync from data.gov.in ONLY for non-MSP horticulture crops (never overwrites official Agmarknet v1!)
    try:
        r_gov = requests.get(
            f"https://api.data.gov.in/resource/{DATA_GOV_RESOURCE}",
            params={"api-key": DATA_GOV_KEY, "format": "json", "limit": 200},
            headers={"User-Agent": HEADERS["User-Agent"]},
            timeout=10,
        )
        if r_gov.status_code == 200:
            gov_recs = r_gov.json().get("records") or []
            grouped = {}
            for gr in gov_recs:
                ck = _match_crop_key(gr.get("commodity", ""))
                if not ck or ck in latest_meta:
                    continue
                mp = _to_float(gr.get("modal_price"))
                if not mp or mp <= 0:
                    continue
                grouped.setdefault(ck, []).append({
                    "modal": mp,
                    "min": _to_float(gr.get("min_price")) or mp,
                    "max": _to_float(gr.get("max_price")) or mp,
                    "date": _fmt_date(gr.get("arrival_date") or today.strftime("%d/%m/%Y")),
                    "market": gr.get("market", ""),
                })
            for ck, rows in grouped.items():
                avg_modal = round(sum(x["modal"] for x in rows) / len(rows), 2)
                min_p = round(min(x["min"] for x in rows), 2)
                max_p = round(max(x["max"] for x in rows), 2)
                rep_d = rows[0]["date"]
                prev_hist = commodities.get(ck, {}).get("history", [])
                prev_hist = [h for h in prev_hist if h.get("date") != rep_d and h.get("arrival") != 120.0]
                prev_hist.append({"date": rep_d, "price": avg_modal, "arrival": None})
                commodities[ck] = {
                    "commodity_name": ck.capitalize(),
                    "reported_date": rep_d,
                    "source_api": "data_gov_apmc",
                    "mandis_reported": len({x["market"] for x in rows if x["market"]}),
                    "msp_2026_27": None,
                    "current_price": avg_modal,
                    "min_price": min_p,
                    "max_price": max_p,
                    "arrival_mt": None,
                    "arrival_unit": "MT",
                    "yield_kg_ha": YIELD_KG_HA.get(ck, 2500),
                    "history": prev_hist[-7:],
                }
    except Exception:
        pass

    out = {
        "updated_at": datetime.now(IST).strftime("%d %b %Y %H:%M IST"),
        "source": "Official Agmarknet DMI Gateway (api.agmarknet.gov.in)",
        "commodities": commodities,
    }
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"[+] Synced {updated_official} official Agmarknet commodities across {len(collected_dates)} real reporting dates: {sorted(collected_dates)}")
    return updated_official > 0


if __name__ == "__main__":
    update_cache_from_agmarknet()
