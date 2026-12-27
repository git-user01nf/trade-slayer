#!/usr/bin/env python3
"""
Trade Slayer AI Brain v2.1
- Syncs Forex Factory weekly calendar -> economic_calendar
- Computes 30-bar USD proxy correlation from market_snapshot
- Auto-verifies LLM model against provider /models endpoint
- Supports: python ai_brain.py [--once]
"""
import json
import os
import sys
import time
import math
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, Optional, List
import requests

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
LLM_API_URL = os.getenv("LLM_API_URL", "").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip().strip('"').strip("'")
SYMBOL = os.getenv("SYMBOL", "GOLD").strip()
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "300"))
NEWS_BLACKOUT_MIN = int(os.getenv("NEWS_BLACKOUT_MIN", "5"))
POST_NEWS_WAIT_MIN = int(os.getenv("POST_NEWS_WAIT_MIN", "15"))
MAX_SPREAD_ATR_RATIO = float(os.getenv("MAX_SPREAD_ATR_RATIO", "0.45"))
FF_CAL_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
}

_RESOLVED_MODEL = None

def models_base_url() -> str:
    if "/chat/completions" in LLM_API_URL:
        return LLM_API_URL.replace("/chat/completions", "/models")
    return LLM_API_URL.rstrip("/") + "/models"

def list_provider_models() -> List[str]:
    if not LLM_API_URL or not LLM_API_KEY or "PASTE_" in LLM_API_KEY:
        return []
    try:
        r = requests.get(
            models_base_url(),
            headers={"Authorization": f"Bearer {LLM_API_KEY}"},
            timeout=20,
        )
        if r.status_code >= 400:
            print(f"[LLM models] HTTP {r.status_code}: {r.text[:200]}")
            return []
        data = r.json()
        return [m.get("id") for m in data.get("data", []) if m.get("id")]
    except Exception as e:
        print(f"[LLM models] error: {e}")
        return []

def resolve_model() -> Optional[str]:
    global _RESOLVED_MODEL
    if _RESOLVED_MODEL:
        return _RESOLVED_MODEL
    if not LLM_API_URL or not LLM_API_KEY or "PASTE_" in LLM_API_KEY:
        return None

    available = list_provider_models()

    # 1) If configured model exists in list, use it
    if LLM_MODEL and (not available or LLM_MODEL in available):
        _RESOLVED_MODEL = LLM_MODEL
        print(f"[LLM] using configured model: {_RESOLVED_MODEL}")
        return _RESOLVED_MODEL

    # 2) Otherwise auto-pick from preferred list, then any non-whisper model
    preferred = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "qwen/qwen3-32b",
        "deepseek-chat",
        "gpt-4o-mini",
    ]
    for p in preferred:
        if p in available:
            _RESOLVED_MODEL = p
            print(f"[LLM] auto-selected available model: {_RESOLVED_MODEL}")
            return _RESOLVED_MODEL

    for m in available:
        low = m.lower()
        if "whisper" not in low and "tts" not in low and "guard" not in low:
            _RESOLVED_MODEL = m
            print(f"[LLM] auto-selected fallback model: {_RESOLVED_MODEL}")
            return _RESOLVED_MODEL

    if available:
        _RESOLVED_MODEL = available[0]
        print(f"[LLM] auto-selected first model: {_RESOLVED_MODEL}")
        return _RESOLVED_MODEL

    print("[LLM] could not list models; keeping configured LLM_MODEL:", LLM_MODEL)
    _RESOLVED_MODEL = LLM_MODEL or None
    return _RESOLVED_MODEL

def sb_get(path: str, params: Optional[Dict[str, str]] = None) -> Any:
    r = requests.get(f"{SUPABASE_URL}/rest/v1/{path}", headers=HEADERS, params=params, timeout=20)
    r.raise_for_status()
    return r.json()

def sb_upsert(path: str, payload: List[Dict[str, Any]], on_conflict: str) -> None:
    h = dict(HEADERS)
    h["Prefer"] = "resolution=merge-duplicates,return=minimal"
    r = requests.post(
        f"{SUPABASE_URL}/rest/v1/{path}?on_conflict={on_conflict}",
        headers=h, data=json.dumps(payload), timeout=20,
    )
    if r.status_code >= 400:
        print(f"[sb_upsert {path}] HTTP {r.status_code}: {r.text[:300]}")

def sb_post(path: str, payload: Dict[str, Any]) -> None:
    h = dict(HEADERS)
    h["Prefer"] = "return=minimal"
    r = requests.post(f"{SUPABASE_URL}/rest/v1/{path}", headers=h, data=json.dumps(payload), timeout=20)
    r.raise_for_status()

def parse_iso(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    return datetime.fromisoformat(ts).astimezone(timezone.utc)

def session_from_utc(now: datetime) -> str:
    h = now.hour
    if 0 <= h < 7: return "Asian"
    if 7 <= h < 11: return "London"
    if 12 <= h < 17: return "NY"
    if 17 <= h < 22: return "Post-NY"
    return "Closed"

def sync_calendar() -> None:
    """Pull this week's Forex Factory calendar -> upsert all relevant currencies & impacts."""
    try:
        r = requests.get(FF_CAL_URL, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            print(f"[calendar] fetch failed {r.status_code}")
            return
        events = r.json()
        allowed_currencies = {"USD", "EUR", "GBP", "JPY", "CNY", "AUD", "CAD", "CHF", "NZD"}
        impact_map = {"high": "High", "medium": "Medium", "low": "Low", "holiday": "Holiday"}
        rows = []
        for ev in events:
            cur = str(ev.get("country", "")).upper()
            if cur not in allowed_currencies:
                continue
            imp_raw = str(ev.get("impact", "")).lower()
            if imp_raw not in impact_map:
                continue
            date_str = ev.get("date", "")
            if not date_str:
                continue
            try:
                dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                dt_utc = dt.astimezone(timezone.utc)
            except Exception:
                continue
            eid = f"ff_{cur}_{ev.get('title','')}_{dt_utc.strftime('%Y%m%d%H%M')}"
            eid = eid.replace(" ", "_")[:120]
            rows.append({
                "event_id": eid,
                "time_utc": dt_utc.isoformat(),
                "currency": cur,
                "impact": impact_map[imp_raw],
                "event_name": ev.get("title", "Unknown"),
                "forecast": str(ev.get("forecast", "")) or None,
                "previous": str(ev.get("previous", "")) or None,
                "actual": str(ev.get("actual", "")) or None,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
        if rows:
            sb_upsert("economic_calendar", rows, "event_id")
            print(f"[calendar] synced {len(rows)} events across currencies")
    except Exception as e:
        print(f"[calendar] error: {e}")

def compute_corr(snapshots: List[Dict[str, Any]]) -> Optional[float]:
    xs, ys = [], []
    snaps = list(reversed(snapshots))
    for i in range(1, len(snaps)):
        c0 = snaps[i-1].get("close"); c1 = snaps[i].get("close")
        u0 = snaps[i-1].get("usd_proxy_close"); u1 = snaps[i].get("usd_proxy_close")
        if None in (c0, c1, u0, u1): continue
        if c0 <= 0 or c1 <= 0 or u0 <= 0 or u1 <= 0: continue
        xs.append(math.log(float(c1) / float(c0)))
        ys.append(math.log(float(u1) / float(u0)))
    if len(xs) < 6: return None
    mx = sum(xs)/len(xs); my = sum(ys)/len(ys)
    num = sum((a-mx)*(b-my) for a,b in zip(xs,ys))
    dx = sum((a-mx)**2 for a in xs); dy = sum((b-my)**2 for b in ys)
    if dx <= 0 or dy <= 0: return None
    return round(num / math.sqrt(dx*dy), 3)

def fetch_context() -> Dict[str, Any]:
    now = datetime.now(timezone.utc)
    snaps = sb_get("market_snapshot", {
        "select": "*", "symbol": f"eq.{SYMBOL}", "order": "created_at.desc", "limit": "40"
    })
    snap = snaps[0] if snaps else None
    corr = compute_corr(snaps)

    status_rows = sb_get("bot_status", {"select": "*", "id": "eq.1", "limit": "1"})
    status = status_rows[0] if status_rows else {}

    t_from = (now - timedelta(minutes=30)).isoformat()
    events = sb_get("economic_calendar", {
        "select": "event_id,time_utc,currency,impact,event_name,actual,forecast,previous",
        "impact": "eq.High", "currency": "eq.USD",
        "time_utc": f"gte.{t_from}", "order": "time_utc.asc", "limit": "10",
    })
    return {"now": now, "snapshot": snap, "corr": corr, "status": status, "events": events}

def compute_features(ctx: Dict[str, Any]) -> Dict[str, Any]:
    now = ctx["now"]; snap = ctx["snapshot"]; events = ctx["events"]
    out = {
        "now_utc": now.isoformat(),
        "session": session_from_utc(now),
        "snapshot_fresh": False,
        "spread_price": None, "atr14": None, "spread_atr_ratio": None,
        "regime": "unknown", "usd_corr_30m": ctx["corr"],
        "next_high_impact_min": None, "next_event_name": None,
        "next_event_surprise": None, "news_risk": "none",
        "equity": ctx["status"].get("equity"),
        "open_positions": ctx["status"].get("open_positions", 0),
        "day_pnl": ctx["status"].get("day_pnl", 0.0),
    }
    if snap:
        try:
            age = (now - parse_iso(snap["created_at"])).total_seconds() / 60.0
            out["snapshot_age_min"] = round(age, 1)
            out["snapshot_fresh"] = age <= 15
        except Exception: pass
        out["spread_price"] = snap.get("spread_price")
        out["atr14"] = snap.get("atr14")
        out["regime"] = snap.get("regime") or "unknown"
        if snap.get("spread_price") and snap.get("atr14"):
            out["spread_atr_ratio"] = round(float(snap["spread_price"]) / float(snap["atr14"]), 3)

    nearest = None; nearest_delta = None
    for ev in events:
        try:
            d = (parse_iso(ev["time_utc"]) - now).total_seconds() / 60.0
        except Exception:
            continue
        if nearest_delta is None or abs(d) < abs(nearest_delta):
            nearest_delta = d; nearest = ev
    if nearest:
        out["next_high_impact_min"] = round(nearest_delta, 1)
        out["next_event_name"] = nearest.get("event_name")
        try:
            a = nearest.get("actual"); f = nearest.get("forecast")
            if a not in (None, "") and f not in (None, ""):
                out["next_event_surprise"] = round(float(a) - float(f), 4)
        except Exception: pass
        if -POST_NEWS_WAIT_MIN <= nearest_delta <= -NEWS_BLACKOUT_MIN:
            out["news_risk"] = "post_news"
        elif -NEWS_BLACKOUT_MIN < nearest_delta <= NEWS_BLACKOUT_MIN:
            out["news_risk"] = "blackout"
        elif NEWS_BLACKOUT_MIN < nearest_delta <= 60:
            out["news_risk"] = "upcoming"
    return out

SYSTEM_PROMPT = """You are Trade Slayer's AI market analyst for XAUUSD (GOLD) on M5.
You receive deterministic features: session, ATR/spread regime, USD correlation (EURUSD proxy), and upcoming high-impact USD news.
Output ONLY valid JSON with keys:
{
  "regime": "comp|mid|exp|unknown",
  "news_risk": "none|upcoming|blackout|post_news",
  "spike_bias": "long|short|neutral|whipsaw_risk",
  "spike_confidence": 0.0-1.0,
  "recommended_action": "stand_aside|observe|wait_post_news|fade|breakout_wait",
  "reason": "concise natural-language explanation (<45 words)"
}
Rules:
- If news_risk=blackout -> spike_bias=whipsaw_risk, recommended_action=stand_aside.
- Never claim certainty about direction without numeric surprise + context.
- Mention session, regime, correlation, and next event in reason if present.
"""

def call_llm(features: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not LLM_API_URL or not LLM_API_KEY or "PASTE_" in LLM_API_KEY:
        return None
    model = resolve_model()
    if not model:
        return None
    body = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(features)},
        ],
    }
    try:
        r = requests.post(
            LLM_API_URL,
            headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
            data=json.dumps(body),
            timeout=30,
        )
        if r.status_code >= 400:
            print(f"[LLM] HTTP {r.status_code}: {r.text[:300]}")
            # If model_not_found, clear cached model and retry auto-resolve once
            if r.status_code == 404:
                global _RESOLVED_MODEL
                _RESOLVED_MODEL = None
                alt = resolve_model()
                if alt and alt != model:
                    body["model"] = alt
                    r2 = requests.post(
                        LLM_API_URL,
                        headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
                        data=json.dumps(body),
                        timeout=30,
                    )
                    if r2.status_code < 400:
                        content = r2.json()["choices"][0]["message"]["content"]
                        parsed = json.loads(content)
                        return parsed if isinstance(parsed, dict) else None
            return None
        content = r.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else None
    except Exception as e:
        print(f"[LLM] error: {e}")
        return None

def rule_fallback(f: Dict[str, Any]) -> Dict[str, Any]:
    if not f.get("snapshot_fresh"):
        return {"regime": f.get("regime","unknown"), "news_risk": f["news_risk"], "spike_bias": "neutral",
                "spike_confidence": 0.0, "recommended_action": "stand_aside",
                "reason": "Snapshot missing/stale (market closed or EA offline)."}
    if f["news_risk"] == "blackout":
        return {"regime": f.get("regime","unknown"), "news_risk": "blackout", "spike_bias": "whipsaw_risk",
                "spike_confidence": 0.85, "recommended_action": "stand_aside",
                "reason": "High-impact USD news blackout active."}
    if f["news_risk"] == "post_news":
        return {"regime": f.get("regime","unknown"), "news_risk": "post_news", "spike_bias": "whipsaw_risk",
                "spike_confidence": 0.65, "recommended_action": "wait_post_news",
                "reason": "Post-news settling; wait for structure."}
    ratio = f.get("spread_atr_ratio")
    if ratio is not None and ratio > MAX_SPREAD_ATR_RATIO:
        return {"regime": f.get("regime","unknown"), "news_risk": f["news_risk"], "spike_bias": "neutral",
                "spike_confidence": 0.5, "recommended_action": "stand_aside",
                "reason": f"Spread/ATR {ratio} above limit."}
    return {"regime": f.get("regime","unknown"), "news_risk": f["news_risk"], "spike_bias": "neutral",
            "spike_confidence": 0.3, "recommended_action": "observe",
            "reason": f"{f['session']} session, regime {f.get('regime')}, corr {f.get('usd_corr_30m')}."}

def run_once() -> None:
    if not SUPABASE_URL or not SUPABASE_KEY or "PASTE_" in SUPABASE_KEY:
        raise RuntimeError("SUPABASE_URL / SUPABASE_KEY missing")
    sync_calendar()
    ctx = fetch_context()
    features = compute_features(ctx)
    llm = call_llm(features)
    if llm:
        result = {
            "regime": llm.get("regime") or features.get("regime", "unknown"),
            "news_risk": features["news_risk"],
            "spike_bias": llm.get("spike_bias", "neutral"),
            "spike_confidence": float(llm.get("spike_confidence", 0.3)),
            "recommended_action": llm.get("recommended_action", "observe"),
            "reason": str(llm.get("reason", ""))[:300],
        }
        ver = f"llm:{_RESOLVED_MODEL or LLM_MODEL}"
    else:
        result = rule_fallback(features); ver = "rule_fallback:v2"
    if features["news_risk"] == "blackout":
        result["recommended_action"] = "stand_aside"; result["spike_bias"] = "whipsaw_risk"
    payload = {
        "symbol": SYMBOL, "regime": result["regime"], "news_risk": result["news_risk"],
        "spike_bias": result["spike_bias"], "spike_confidence": round(result["spike_confidence"], 3),
        "recommended_action": result["recommended_action"], "reason": result["reason"],
        "features": features, "model_version": ver,
    }
    sb_post("ai_analysis", payload)
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {SYMBOL} {result['regime']} {result['news_risk']} "
          f"bias={result['spike_bias']} act={result['recommended_action']} via {ver}")

def main() -> None:
    if "--once" in sys.argv:
        run_once(); return
    print("AI Brain v2.1 loop...")
    while True:
        try: run_once()
        except Exception as e: print(f"[worker] {e}")
        time.sleep(POLL_SECONDS)

if __name__ == "__main__":
    main()