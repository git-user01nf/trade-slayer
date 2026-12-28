#!/usr/bin/env python3
"""
Trade Slayer Entry Scanner (v2 - mode aware)
Reads live market_snapshot (candles + levels + news) and produces trade_signals.
Skips when bot_state.mode_type != 'ai_context' (i.e. EA quick-scalp engine handles trading).
Usage: python entry_scanner.py [--once]
"""
import json, os, sys, time, math, requests
from datetime import datetime, timezone

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
LLM_API_URL = os.getenv("LLM_API_URL", "").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip().strip('"').strip("'")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
SYMBOL = os.getenv("SYMBOL", "GOLD").strip()
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "60"))
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.7"))
MAX_SPREAD_ATR_RATIO = float(os.getenv("MAX_SPREAD_ATR_RATIO", "0.35"))

HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
}

def sb_get(path, params=None):
    r = requests.get(f"{SUPABASE_URL}/rest/v1/{path}", headers=HEADERS, params=params, timeout=25)
    r.raise_for_status()
    return r.json()

def sb_post(path, payload):
    h = dict(HEADERS); h["Prefer"] = "return=minimal"
    r = requests.post(f"{SUPABASE_URL}/rest/v1/{path}", headers=h, data=json.dumps(payload), timeout=25)
    if r.status_code >= 400:
        print(f"[post {path}] HTTP {r.status_code}: {r.text[:300]}")

def sb_patch(path, params, payload):
    h = dict(HEADERS); h["Prefer"] = "return=minimal"
    r = requests.patch(f"{SUPABASE_URL}/rest/v1/{path}", headers=h, params=params, data=json.dumps(payload), timeout=25)
    if r.status_code >= 400:
        print(f"[patch {path}] HTTP {r.status_code}: {r.text[:300]}")

def update_status(note, state="scanning"):
    """Write scanner heartbeat to bot_status; ignore if columns don't exist yet."""
    try:
        sb_patch("bot_status", {"id": "eq.1"}, {
            "scanner_state": state,
            "last_scan_note": str(note)[:250],
            "last_scan_at": datetime.now(timezone.utc).isoformat(),
        })
    except Exception as e:
        print("[status] update failed:", e)

def parse_iso(s):
    if s.endswith("Z"): s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s).astimezone(timezone.utc)

def clean_json(s):
    s = (s or "").strip()
    if s.startswith("```"):
        s = s.split("```")[1] if len(s.split("```")) > 1 else s
        if s.startswith("json"): s = s[4:]
    i = s.find("{"); j = s.rfind("}")
    if i >= 0 and j > i: s = s[i:j+1]
    return s

def ask_llm(system, user):
    if GEMINI_API_KEY:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
            body = {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "tools": [{"google_search": {}}],
                "generationConfig": {"temperature": 0.2},
            }
            r = requests.post(url, data=json.dumps(body), timeout=45)
            if r.status_code < 400:
                data = r.json()
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts)
                if text:
                    return json.loads(clean_json(text))
        except Exception as e:
            print("[gemini] error:", e)

    if not LLM_API_URL or not LLM_API_KEY or "PASTE_" in LLM_API_KEY:
        return None
    try:
        body = {
            "model": LLM_MODEL,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        r = requests.post(
            LLM_API_URL,
            headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
            data=json.dumps(body), timeout=35,
        )
        if r.status_code < 400:
            content = r.json()["choices"][0]["message"]["content"]
            return json.loads(clean_json(content))
        print(f"[groq] HTTP {r.status_code}: {r.text[:300]}")
    except Exception as e:
        print("[groq] error:", e)
    return None

def local_structure(candles_m5):
    if not candles_m5 or len(candles_m5) < 30:
        return {"ok": False, "note": "insufficient candles"}
    closes = [c["c"] for c in candles_m5]
    highs = [c["h"] for c in candles_m5]
    lows = [c["l"] for c in candles_m5]
    last = closes[-1]
    recent_high = max(highs[-24:-1])
    recent_low = min(lows[-24:-1])
    sweep_low = lows[-1] < recent_low and last > recent_low
    sweep_high = highs[-1] > recent_high and last < recent_high
    rng = max(highs[-12:]) - min(lows[-12:])
    avg_rng = sum([highs[i]-lows[i] for i in range(-12,0)]) / 12.0 if len(lows) >= 12 else 0
    compression = avg_rng > 0 and (max(highs[-12:]) - min(lows[-12:])) < 1.3 * avg_rng
    return {
        "ok": True,
        "sweep_low": sweep_low,
        "sweep_high": sweep_high,
        "compression": compression,
        "recent_high": recent_high,
        "recent_low": recent_low,
    }

def main_once():
    if not SUPABASE_URL or not SUPABASE_KEY or "PASTE_" in SUPABASE_KEY:
        raise RuntimeError("SUPABASE_URL / SUPABASE_KEY missing")

    # --- Read bot_state early and check mode ---
    bot_state_rows = sb_get("bot_state", {"select": "*", "id": "eq.1", "limit": "1"})
    bot_state = bot_state_rows[0] if bot_state_rows else {}

    mode_type = str(bot_state.get("mode_type") or "quick_scalp")
    if mode_type != "ai_context":
        update_status(f"Mode={mode_type}; EA quick scalp engine active", "quick_scalp_active")
        print(f"[scanner] mode_type={mode_type}, skipping AI scan")
        return

    if not bot_state.get("enabled"):
        update_status("Bot paused (enabled=false)", "paused")
        print("[scanner] bot paused; skipping")
        return

    snaps = sb_get("market_snapshot", {
        "select": "*",
        "symbol": f"eq.{SYMBOL}",
        "order": "created_at.desc",
        "limit": "1",
    })
    if not snaps:
        update_status("Waiting for MT5 market_snapshot", "waiting")
        print("[scanner] no snapshot"); return
    snap = snaps[0]

    if snap.get("session") == "Closed":
        update_status("Market closed; waiting for open", "closed")
        print("[scanner] market closed; skipping")
        return

    age_min = (datetime.now(timezone.utc) - parse_iso(snap["created_at"])).total_seconds() / 60.0
    if age_min > 20:
        update_status(f"Snapshot stale ({age_min:.1f}m); check EA", "stale")
        print(f"[scanner] snapshot stale ({age_min:.1f}m); skipping")
        return

    spread = float(snap.get("spread_price") or 0)
    atr = float(snap.get("atr14") or 0)
    if atr > 0 and spread / atr > MAX_SPREAD_ATR_RATIO:
        update_status(f"Spread/ATR too high ({spread/atr:.2f})", "waiting_spread")
        print(f"[scanner] spread/ATR too high: {spread/atr:.2f}")
        return

    pending = sb_get("trade_signals", {
        "select": "id",
        "status": "eq.pending",
        "order": "created_at.desc",
        "limit": "1",
    })
    if pending:
        update_status("Pending signal exists", "pending_exists")
        print("[scanner] pending signal exists; skipping")
        return

    candles_m5 = snap.get("candles_m5") or []
    candles_m15 = snap.get("candles_m15") or []
    structure = local_structure(candles_m5)

    lot_size = float(bot_state.get("lot_size") or 0.01)
    auto_execute = bool(bot_state.get("auto_execute") or False)

    events = sb_get("economic_calendar", {
        "select": "event_id,time_utc,currency,impact,event_name,actual,forecast,previous",
        "time_utc": f"gte.{(datetime.now(timezone.utc)).isoformat()}",
        "order": "time_utc.asc",
        "limit": "15",
    })

    context = {
        "symbol": SYMBOL,
        "spot": snap.get("close"),
        "bid": snap.get("bid"),
        "ask": snap.get("ask"),
        "spread_price": spread,
        "atr_m5": atr,
        "atr_h1": snap.get("atr_h1"),
        "atr_d1": snap.get("atr_d1"),
        "session": snap.get("session"),
        "regime": snap.get("regime"),
        "d1_high": snap.get("d1_high"),
        "d1_low": snap.get("d1_low"),
        "w1_high": snap.get("w1_high"),
        "w1_low": snap.get("w1_low"),
        "candles_m5": candles_m5[-60:],
        "candles_m15": candles_m15[-40:],
        "structure": structure,
        "upcoming_events": events,
    }

    sys_prompt = """You are Trade Slayer's execution setup scanner for XAUUSD (GOLD).
Use ONLY the provided candles, ATR, levels and structure. Do NOT invent prices far from spot.
Output STRICT JSON:
{
  "has_setup": true|false,
  "direction": "BUY|SELL",
  "entry": number,
  "sl_points": integer,
  "tp_points": integer,
  "confidence": 0.0-1.0,
  "reason": "concise reason referencing candles/structure/levels"
}
Rules:
- Only has_setup=true if structure shows a clear sweep-reclaim, compression breakout, CHoCH momentum, or support/resistance reaction.
- If spread/ATR too high or no clear setup, set has_setup=false.
- sl_points and tp_points are in points (for GOLD 1 point = 0.01). sl_points should be >= 10x spread points; tp_points should be >= 1.5x sl_points.
- No trade during imminent high-impact news blackout. If upcoming USD High event within 15 minutes, has_setup=false.
"""

    user_prompt = "Analyze this live context and decide:\n" + json.dumps(context)

    res = ask_llm(sys_prompt, user_prompt)
    if not res:
        update_status("No LLM response", "error")
        print("[scanner] no LLM response"); return

    if not res.get("has_setup"):
        update_status(f"No setup: {res.get('reason','')}", "no_setup")
        print(f"[scanner] no setup: {res.get('reason','')}")
        return

    conf = float(res.get("confidence", 0))
    if conf < MIN_CONFIDENCE:
        update_status(f"Confidence too low ({conf:.2f})", "low_confidence")
        print(f"[scanner] confidence too low ({conf:.2f})")
        return

    direction = str(res.get("direction", "")).upper()
    if direction not in ("BUY", "SELL"):
        update_status("Invalid direction from LLM", "error")
        print("[scanner] invalid direction"); return

    entry = float(res.get("entry") or snap.get("close") or 0)
    sl_pts = int(res.get("sl_points") or 0)
    tp_pts = int(res.get("tp_points") or 0)
    reason = str(res.get("reason") or "")[:300]

    if sl_pts <= 0 or tp_pts <= 0:
        update_status("Invalid SL/TP from LLM", "error")
        print("[scanner] invalid SL/TP"); return

    signal_payload = {
        "symbol": SYMBOL,
        "direction": direction,
        "lot": lot_size,
        "entry": entry,
        "sl_points": sl_pts,
        "tp_points": tp_pts,
        "confidence": conf,
        "reason": reason,
        "status": "pending",
        "source": "ai_scanner",
    }
    sb_post("trade_signals", signal_payload)
    print(f"[scanner] created pending {direction} signal conf={conf:.2f} sl={sl_pts} tp={tp_pts}")
    update_status(f"Created {direction} signal conf={conf:.2f}", "signal_created")

    if auto_execute:
        cmd_payload = {
            "cmd_action": direction,
            "cmd_lot": lot_size,
            "cmd_sl_points": sl_pts,
            "cmd_tp_points": tp_pts,
            "cmd_id": int(time.time() * 1000),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        sb_patch("bot_state", {"id": "eq.1"}, cmd_payload)
        print(f"[scanner] auto_execute=true -> cmd {direction} written")
        update_status(f"Auto-executed {direction} {lot_size:.2f} lots", "auto_executed")

def main():
    if "--once" in sys.argv:
        main_once()
        return
    print("Entry scanner loop...")
    while True:
        try:
            main_once()
        except Exception as e:
            print(f"[scanner] error: {e}")
        time.sleep(POLL_SECONDS)

if __name__ == "__main__":
    main()