#!/usr/bin/env python3
"""
Trade Slayer AI Brain Worker
Supports:
  python ai_brain.py         # continuous loop (VM / local)
  python ai_brain.py --once  # single run (GitHub Actions)
"""
import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, Optional

import requests

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
LLM_API_URL = os.getenv("LLM_API_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
SYMBOL = os.getenv("SYMBOL", "GOLD")
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "300"))
NEWS_BLACKOUT_MIN = int(os.getenv("NEWS_BLACKOUT_MIN", "5"))
POST_NEWS_WAIT_MIN = int(os.getenv("POST_NEWS_WAIT_MIN", "15"))
MAX_SPREAD_ATR_RATIO = float(os.getenv("MAX_SPREAD_ATR_RATIO", "0.45"))

HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
}


def sb_get(path: str, params: Optional[Dict[str, str]] = None) -> Any:
    url = f"{SUPABASE_URL}/rest/v1/{path}"
    r = requests.get(url, headers=HEADERS, params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def sb_post(path: str, payload: Dict[str, Any]) -> None:
    url = f"{SUPABASE_URL}/rest/v1/{path}"
    h = dict(HEADERS)
    h["Prefer"] = "return=minimal"
    r = requests.post(url, headers=h, data=json.dumps(payload), timeout=20)
    r.raise_for_status()


def parse_iso(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    return datetime.fromisoformat(ts).astimezone(timezone.utc)


def session_from_utc(now: datetime) -> str:
    h = now.hour
    if 0 <= h < 7:
        return "Asian"
    if 7 <= h < 11:
        return "London"
    if 12 <= h < 17:
        return "NY"
    if 17 <= h < 22:
        return "Post-NY"
    return "Closed"


def fetch_context() -> Dict[str, Any]:
    now = datetime.now(timezone.utc)

    snapshots = sb_get("market_snapshot", {
        "select": "*",
        "symbol": f"eq.{SYMBOL}",
        "order": "created_at.desc",
        "limit": "1",
    })
    snap = snapshots[0] if snapshots else None

    status_rows = sb_get("bot_status", {"select": "*", "id": "eq.1", "limit": "1"})
    status = status_rows[0] if status_rows else {}

    t_from = (now - timedelta(minutes=30)).isoformat()
    t_to = (now + timedelta(hours=4)).isoformat()

    events = sb_get("economic_calendar", {
        "select": "event_id,time_utc,currency,impact,event_name,actual,forecast,previous",
        "impact": "eq.High",
        "currency": "eq.USD",
        "time_utc": f"gte.{t_from}",
        "order": "time_utc.asc",
        "limit": "10",
    })
    upcoming = [ev for ev in events if parse_iso(ev["time_utc"]) <= parse_iso(t_to)]

    return {
        "now": now,
        "snapshot": snap,
        "status": status,
        "events": upcoming,
    }


def compute_features(ctx: Dict[str, Any]) -> Dict[str, Any]:
    now: datetime = ctx["now"]
    snap = ctx["snapshot"]
    events = ctx["events"]

    session = session_from_utc(now)
    out = {
        "now_utc": now.isoformat(),
        "session": session,
        "snapshot_fresh": False,
        "spread_price": None,
        "atr14": None,
        "spread_atr_ratio": None,
        "regime": "unknown",
        "next_high_impact_min": None,
        "next_event_name": None,
        "news_risk": "none",
        "equity": ctx["status"].get("equity"),
        "open_positions": ctx["status"].get("open_positions", 0),
        "day_pnl": ctx["status"].get("day_pnl", 0.0),
    }

    if snap:
        try:
            created = parse_iso(snap["created_at"])
            age_min = (now - created).total_seconds() / 60.0
            out["snapshot_age_min"] = round(age_min, 1)
            out["snapshot_fresh"] = age_min <= 15
        except Exception:
            pass
        out["spread_price"] = snap.get("spread_price")
        out["atr14"] = snap.get("atr14")
        out["regime"] = snap.get("regime") or "unknown"
        sp = snap.get("spread_price")
        atr = snap.get("atr14")
        if sp is not None and atr not in (None, 0):
            out["spread_atr_ratio"] = round(float(sp) / float(atr), 3)

    nearest = None
    nearest_delta_min = None
    for ev in events:
        ev_t = parse_iso(ev["time_utc"])
        delta_min = (ev_t - now).total_seconds() / 60.0
        if nearest_delta_min is None or abs(delta_min) < abs(nearest_delta_min):
            nearest_delta_min = delta_min
            nearest = ev

    if nearest is not None:
        out["next_high_impact_min"] = round(nearest_delta_min, 1)
        out["next_event_name"] = nearest.get("event_name")
        if -POST_NEWS_WAIT_MIN <= nearest_delta_min <= -NEWS_BLACKOUT_MIN:
            out["news_risk"] = "post_news"
        elif -NEWS_BLACKOUT_MIN < nearest_delta_min <= 0:
            out["news_risk"] = "blackout"
        elif 0 < nearest_delta_min <= NEWS_BLACKOUT_MIN:
            out["news_risk"] = "blackout"
        elif NEWS_BLACKOUT_MIN < nearest_delta_min <= 60:
            out["news_risk"] = "upcoming"

    return out


def rule_fallback(features: Dict[str, Any]) -> Dict[str, Any]:
    news_risk = features["news_risk"]
    ratio = features.get("spread_atr_ratio")

    if not features.get("snapshot_fresh"):
        return {
            "regime": features.get("regime", "unknown"),
            "news_risk": news_risk,
            "spike_bias": "neutral",
            "spike_confidence": 0.0,
            "recommended_action": "stand_aside",
            "reason": "Market snapshot missing or stale (market closed or EA offline).",
        }

    if news_risk == "blackout":
        return {
            "regime": features.get("regime", "unknown"),
            "news_risk": news_risk,
            "spike_bias": "whipsaw_risk",
            "spike_confidence": 0.85,
            "recommended_action": "stand_aside",
            "reason": "Inside high-impact news blackout window.",
        }

    if news_risk == "post_news":
        return {
            "regime": features.get("regime", "unknown"),
            "news_risk": news_risk,
            "spike_bias": "whipsaw_risk",
            "spike_confidence": 0.65,
            "recommended_action": "wait_post_news",
            "reason": "Post-news volatility settling; avoid chasing initial spike.",
        }

    if ratio is not None and ratio > MAX_SPREAD_ATR_RATIO:
        return {
            "regime": features.get("regime", "unknown"),
            "news_risk": news_risk,
            "spike_bias": "neutral",
            "spike_confidence": 0.5,
            "recommended_action": "stand_aside",
            "reason": f"Spread/ATR ratio {ratio} above threshold {MAX_SPREAD_ATR_RATIO}.",
        }

    return {
        "regime": features.get("regime", "unknown"),
        "news_risk": news_risk,
        "spike_bias": "neutral",
        "spike_confidence": 0.3,
        "recommended_action": "observe",
        "reason": f"{features['session']} session, regime={features['regime']}, no imminent high-impact event.",
    }


SYSTEM_PROMPT = """You are Trade Slayer's risk and market-context analyst for XAUUSD (GOLD) on M5.
You receive deterministic market features and upcoming high-impact USD events.
You NEVER place trades. You never invent prices or events not in the input.
You must output ONLY valid JSON with exactly these keys:
{
  "regime": "comp|mid|exp|unknown",
  "news_risk": "none|upcoming|blackout|post_news",
  "spike_bias": "long|short|neutral|whipsaw_risk",
  "spike_confidence": 0.0 to 1.0,
  "recommended_action": "stand_aside|observe|wait_post_news|fade|breakout_wait",
  "reason": "one concise sentence"
}
Rules:
- If news_risk is blackout, recommended_action must be stand_aside and spike_bias whipsaw_risk.
- Do not predict exact direction of a news spike unless numeric surprise is provided; otherwise use whipsaw_risk or neutral.
- Keep reason under 30 words.
"""


def call_llm(features: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not LLM_API_URL or not LLM_API_KEY or "PASTE_" in LLM_API_KEY:
        return None

    user_payload = json.dumps(features, ensure_ascii=False)
    body = {
        "model": LLM_MODEL,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Features:\n{user_payload}"},
        ],
    }
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    try:
        r = requests.post(LLM_API_URL, headers=headers, data=json.dumps(body), timeout=30)
        if r.status_code >= 400:
            print(f"[LLM] HTTP {r.status_code}: {r.text[:300]}")
            return None
        data = r.json()
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            return None
        return parsed
    except Exception as e:
        print(f"[LLM] error: {e}")
        return None


def normalize_llm_result(llm: Dict[str, Any], features: Dict[str, Any]) -> Dict[str, Any]:
    bias = str(llm.get("spike_bias", "neutral")).lower()
    if bias not in ("long", "short", "neutral", "whipsaw_risk"):
        bias = "neutral"

    action = str(llm.get("recommended_action", "observe")).lower()
    if action not in ("stand_aside", "observe", "wait_post_news", "fade", "breakout_wait"):
        action = "observe"

    try:
        conf = float(llm.get("spike_confidence", 0.3))
    except Exception:
        conf = 0.3
    conf = max(0.0, min(1.0, conf))

    if features["news_risk"] == "blackout":
        action = "stand_aside"
        bias = "whipsaw_risk"
        conf = max(conf, 0.85)

    return {
        "regime": llm.get("regime") or features.get("regime", "unknown"),
        "news_risk": features["news_risk"],
        "spike_bias": bias,
        "spike_confidence": round(conf, 3),
        "recommended_action": action,
        "reason": str(llm.get("reason", ""))[:240],
    }


def run_once() -> None:
    if not SUPABASE_URL or not SUPABASE_KEY or "PASTE_" in SUPABASE_KEY:
        raise RuntimeError("SUPABASE_URL / SUPABASE_KEY missing in environment")

    ctx = fetch_context()
    features = compute_features(ctx)

    llm_raw = call_llm(features)
    if llm_raw:
        result = normalize_llm_result(llm_raw, features)
        model_version = f"llm:{LLM_MODEL}"
    else:
        result = rule_fallback(features)
        model_version = "rule_fallback:v1"

    payload = {
        "symbol": SYMBOL,
        "regime": result.get("regime", "unknown"),
        "news_risk": result.get("news_risk", "none"),
        "spike_bias": result.get("spike_bias", "neutral"),
        "spike_confidence": result.get("spike_confidence", 0.0),
        "recommended_action": result.get("recommended_action", "observe"),
        "reason": result.get("reason", ""),
        "features": features,
        "model_version": model_version,
    }
    sb_post("ai_analysis", payload)
    print(
        f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] "
        f"{SYMBOL} regime={payload['regime']} news={payload['news_risk']} "
        f"bias={payload['spike_bias']} ({payload['spike_confidence']}) "
        f"action={payload['recommended_action']} via {model_version}"
    )


def main() -> None:
    if "--once" in sys.argv:
        run_once()
        return

    print("Trade Slayer AI Brain starting loop...")
    while True:
        try:
            run_once()
        except Exception as e:
            print(f"[worker] error: {e}")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()