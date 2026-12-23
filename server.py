import json
import os
import pathlib
import requests
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = pathlib.Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
STATE_FILE = DATA_DIR / "state.json"
INBOX_FILE = DATA_DIR / "pickle_inbox.json"
AGENT_INBOX_FILE = DATA_DIR / "agent_inbox.json"
DOCK_FILE = DATA_DIR / "dock_history.json"
KEYS_FILE = BASE_DIR / ".local_keys.json"
ENV_FILE = BASE_DIR / ".env"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
GEMINI_URL_TPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
MUSE_URL = "https://api.meta.ai/v1/chat/completions"

CLAUDE_MODEL = "claude-haiku-5-5"
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-flash-latest"]
OPENAI_MODEL = "gpt-4o-mini"
MUSE_MODEL = os.environ.get("MUSE_MODEL", "muse-spark-1.3")


def _load_dotenv():
    if not ENV_FILE.exists():
        return
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _read_local_keys():
    if not KEYS_FILE.exists():
        return {}
    try:
        return json.loads(KEYS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _get_keys():
    _load_dotenv()
    saved = _read_local_keys()
    return {
        "anthropic": (os.environ.get("ANTHROPIC_API_KEY") or saved.get("anthropic") or "").strip(),
        "gemini": (os.environ.get("GEMINI_API_KEY") or saved.get("gemini") or "").strip(),
        "openai": (os.environ.get("OPENAI_API_KEY") or saved.get("openai") or "").strip(),
        "muse": (os.environ.get("MODEL_API_KEY") or os.environ.get("MUSE_API_KEY") or saved.get("muse") or "").strip(),
    }


def _read_state():
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_state(data):
    STATE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_inbox():
    if not INBOX_FILE.exists():
        return []
    try:
        items = json.loads(INBOX_FILE.read_text(encoding="utf-8"))
        return items if isinstance(items, list) else []
    except Exception:
        return []


def _write_inbox(items):
    INBOX_FILE.write_text(json.dumps(items[-200:], ensure_ascii=False, indent=2), encoding="utf-8")


VALID_EXT_AGENTS = ("claude_code", "codex")


def _read_agent_inbox():
    if not AGENT_INBOX_FILE.exists():
        return []
    try:
        items = json.loads(AGENT_INBOX_FILE.read_text(encoding="utf-8"))
        return items if isinstance(items, list) else []
    except Exception:
        return []


def _write_agent_inbox(items):
    tmp = AGENT_INBOX_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(items[-300:], ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, AGENT_INBOX_FILE)


VALID_DOCK_AGENTS = ("claude", "gemini", "gpt", "muse", "pickle", "roundtable")


def _read_dock_history():
    base = {k: [] for k in VALID_DOCK_AGENTS}
    if not DOCK_FILE.exists():
        return base
    try:
        raw = json.loads(DOCK_FILE.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k in VALID_DOCK_AGENTS:
                if isinstance(raw.get(k), list):
                    base[k] = raw[k][-100:]
    except Exception:
        pass
    return base


def _write_dock_history(threads):
    tmp = DOCK_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(threads, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, DOCK_FILE)


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/api/status")
def status():
    keys = _get_keys()
    return jsonify(
        ok=True,
        providers={
            "anthropic": bool(keys["anthropic"]),
            "gemini": bool(keys["gemini"]),
            "openai": bool(keys["openai"]),
            "muse": bool(keys["muse"]),
        },
        models={"anthropic": CLAUDE_MODEL, "gemini": GEMINI_MODEL, "openai": OPENAI_MODEL, "muse": MUSE_MODEL},
    )


@app.post("/api/keys")
def save_keys():
    data = request.get_json(silent=True) or {}
    cur = _read_local_keys()
    if "anthropic" in data and str(data["anthropic"]).strip():
        cur["anthropic"] = str(data["anthropic"]).strip()
    if "gemini" in data and str(data["gemini"]).strip():
        cur["gemini"] = str(data["gemini"]).strip()
    if "openai" in data and str(data["openai"]).strip():
        cur["openai"] = str(data["openai"]).strip()
    if "muse" in data and str(data["muse"]).strip():
        cur["muse"] = str(data["muse"]).strip()
    KEYS_FILE.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    os.chmod(KEYS_FILE, 0o600)
    keys = _get_keys()
    return jsonify(
        ok=True,
        providers={
            "anthropic": bool(keys["anthropic"]),
            "gemini": bool(keys["gemini"]),
            "openai": bool(keys["openai"]),
            "muse": bool(keys["muse"]),
        },
    )


@app.get("/api/state")
def get_state():
    return jsonify(ok=True, state=_read_state())


@app.post("/api/state")
def post_state():
    data = request.get_json(silent=True) or {}
    state = data.get("state")
    if isinstance(state, dict):
        _write_state(state)
    return jsonify(ok=True)


@app.get("/api/pickle-inbox")
def get_pickle_inbox():
    status_filter = str(request.args.get("status", "")).strip().lower()
    items = _read_inbox()
    if status_filter in ("pending", "done"):
        filtered = [x for x in items if x.get("status") == status_filter]
    else:
        filtered = items
    pending_count = sum(1 for x in items if x.get("status") == "pending")
    return jsonify(ok=True, items=filtered, pending_count=pending_count)


@app.post("/api/pickle-inbox")
def add_pickle_inbox():
    import time as _t
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()[:1000]
    if not message:
        return jsonify(ok=False, error="empty_message"), 400
    room = str(data.get("room", "cafe")).strip()[:40] or "cafe"
    room_name = str(data.get("roomName", "mgg")).strip()[:80] or "mgg"
    ts = int(_t.time() * 1000)
    item = {
        "id": f"pk-{ts}",
        "ts": ts,
        "room": room,
        "roomName": room_name,
        "message": message,
        "status": "pending",
        "reply": "",
        "acked_at": None,
    }
    items = _read_inbox()
    items.append(item)
    _write_inbox(items)
    return jsonify(ok=True, item=item, pending_count=sum(1 for x in items if x.get("status") == "pending"))


@app.post("/api/pickle-inbox/ack")
def ack_pickle_inbox():
    import time as _t
    data = request.get_json(silent=True) or {}
    item_id = str(data.get("id", "")).strip()
    if not item_id:
        return jsonify(ok=False, error="missing_id"), 400
    reply = str(data.get("reply", "")).strip()[:1500]
    new_status = str(data.get("status", "done")).strip().lower()
    if new_status not in ("done", "pending"):
        new_status = "done"
    items = _read_inbox()
    found = None
    for item in items:
        if item.get("id") == item_id:
            item["status"] = new_status
            if reply:
                item["reply"] = reply
            item["acked_at"] = int(_t.time() * 1000)
            found = item
            break
    if not found:
        return jsonify(ok=False, error="not_found"), 404
    _write_inbox(items)
    return jsonify(ok=True, item=found, pending_count=sum(1 for x in items if x.get("status") == "pending"))


@app.get("/api/agent-inbox")
def get_agent_inbox():
    agent = str(request.args.get("agent", "")).strip().lower()
    status_filter = str(request.args.get("status", "")).strip().lower()
    items = _read_agent_inbox()
    if agent in VALID_EXT_AGENTS:
        items = [x for x in items if x.get("agent") == agent]
    if status_filter in ("pending", "done"):
        items = [x for x in items if x.get("status") == status_filter]
    pending_count = sum(1 for x in items if x.get("status") == "pending")
    return jsonify(ok=True, items=items, pending_count=pending_count)


@app.post("/api/agent-inbox")
def add_agent_inbox():
    import time as _t
    data = request.get_json(silent=True) or {}
    agent = str(data.get("agent", "")).strip().lower()
    if agent not in VALID_EXT_AGENTS:
        return jsonify(ok=False, error="invalid_agent", allowed=list(VALID_EXT_AGENTS)), 400
    message = str(data.get("message", "")).strip()[:2000]
    if not message:
        return jsonify(ok=False, error="empty_message"), 400
    now_ms = int(_t.time() * 1000)
    item = {
        "id": f"ag-{agent[:2]}-{now_ms}",
        "agent": agent,
        "room": str(data.get("room", "roundtable")).strip() or "roundtable",
        "message": message,
        "status": "pending",
        "reply": "",
        "created_at": now_ms,
    }
    items = _read_agent_inbox()
    items.append(item)
    _write_agent_inbox(items)
    return jsonify(ok=True, item=item, pending_count=sum(1 for x in items if x.get("status") == "pending"))


@app.post("/api/agent-inbox/reply")
def reply_agent_inbox():
    import time as _t
    data = request.get_json(silent=True) or {}
    item_id = str(data.get("id", "")).strip()
    agent = str(data.get("agent", "")).strip().lower()
    reply = str(data.get("reply", "")).strip()[:4000]
    if not reply:
        return jsonify(ok=False, error="empty_reply"), 400
    now_ms = int(_t.time() * 1000)
    items = _read_agent_inbox()
    found = None
    if item_id:
        for it in items:
            if it.get("id") == item_id:
                it["status"] = "done"
                it["reply"] = reply
                it["replied_at"] = now_ms
                agent = it.get("agent", agent)
                found = it
                break
    if not found:
        if agent not in VALID_EXT_AGENTS:
            agent = "claude_code"
        found = {
            "id": item_id or f"ag-{agent[:2]}-{now_ms}",
            "agent": agent,
            "room": "roundtable",
            "message": "",
            "status": "done",
            "reply": reply,
            "created_at": now_ms,
            "replied_at": now_ms,
        }
        items.append(found)
    _write_agent_inbox(items)
    # Mirror reply directly into #5ai-회의실 so it shows up automatically
    threads = _read_dock_history()
    member = "claude" if agent == "claude_code" else "gpt"
    label = "Claude Code" if agent == "claude_code" else "Codex"
    threads["roundtable"].append({
        "id": f"ag-r-{now_ms}",
        "who": "ai",
        "agent": "roundtable",
        "member": member,
        "name": label,
        "text": f"[{label}] {reply}",
        "ts": now_ms,
    })
    threads["roundtable"] = threads["roundtable"][-100:]
    _write_dock_history(threads)
    return jsonify(ok=True, item=found, pending_count=sum(1 for x in items if x.get("status") == "pending"))


@app.get("/api/dock-history")
def get_dock_history():
    return jsonify(ok=True, threads=_read_dock_history())


@app.post("/api/dock-history")
def save_dock_history():
    data = request.get_json(silent=True) or {}
    threads = _read_dock_history()
    if data.get("action") == "clear":
        ag = str(data.get("agent", "")).strip().lower()
        if ag in VALID_DOCK_AGENTS:
            threads[ag] = []
        else:
            threads = {k: [] for k in VALID_DOCK_AGENTS}
        _write_dock_history(threads)
        return jsonify(ok=True, threads=threads)
    ag = str(data.get("agent", "")).strip().lower()
    msgs = data.get("messages")
    if ag in VALID_DOCK_AGENTS and isinstance(msgs, list):
        threads[ag] = msgs[-100:]
        _write_dock_history(threads)
        return jsonify(ok=True, threads=threads)
    return jsonify(ok=False, error="invalid_payload"), 400


ROUNDTABLE_MEMBERS = [
    {"id": "duet", "name": "듀엣", "ico": "🎭", "role": "아이디어·카피·감성 담당", "prefer": "anthropic"},
    {"id": "dots", "name": "닷츠", "ico": "🔴", "role": "기획·구조·핵심정리 담당", "prefer": "openai"},
    {"id": "gemini", "name": "제미나이", "ico": "🔵", "role": "트렌드·리서치·데이터 담당", "prefer": "gemini"},
    {"id": "muse", "name": "뮤즈", "ico": "🩷", "role": "영상·넬스월드·커머스 담당", "prefer": "muse"},
    {"id": "pickle", "name": "피클", "ico": "🥒", "role": "실제실행·배포·일정 담당", "prefer": "openai"},
]


@app.post("/api/roundtable")
def roundtable_chat():
    import time as _t
    data = request.get_json(silent=True) or {}
    topic = str(data.get("message", "")).strip()[:800]
    continue_mode = bool(data.get("continue_mode"))
    if not topic and not continue_mode:
        return jsonify(ok=False, error="empty_message"), 400

    keys = _get_keys()
    available = [k for k in ("openai", "anthropic", "gemini", "muse") if keys.get(k)]
    if not available:
        return jsonify(
            ok=False,
            error="missing_key",
            message="최소 1개 이상의 AI 키(Claude/Gemini/OpenAI)가 연결돼 있어야 5AI 회의가 열려요!",
        ), 503

    threads = _read_dock_history()
    existing = threads.get("roundtable") or []
    recent_ctx = existing[-10:]
    if not topic and recent_ctx:
        # Find last human topic or summarize ongoing thread
        human_msgs = [x.get("text", "") for x in recent_ctx if x.get("who") == "me" and x.get("text")]
        topic = human_msgs[-1] if human_msgs else "방금 나온 회의 내용을 구체적인 실행안으로 이어서 논의해 주세요."

    transcript = [{"name": x.get("name", "").split()[-1] or "팀원", "text": str(x.get("text", ""))[:220]} for x in recent_ctx[-6:]]
    replies = []
    base_ts = int(_t.time() * 1000)

    # Rotate starting speaker on continue rounds so conversation feels alive!
    start_offset = int(data.get("round_num", 0) or 0) % len(ROUNDTABLE_MEMBERS)
    ordered = ROUNDTABLE_MEMBERS[start_offset:] + ROUNDTABLE_MEMBERS[:start_offset]

    for idx, m in enumerate(ordered):
        provider = m["prefer"] if m["prefer"] in available else available[idx % len(available)]
        prior_text = "\n".join(f"- {t['name']}: {t['text']}" for t in transcript[-6:]) or "(아직 발언 없음 — 먼저 운을 떼 주세요)"
        round_hint = (
            "지금은 이어서 자율 토론하는 라운드야! 앞사람 아이디어의 빈틈을 짚거나, 구체적인 담당/다음 행동으로 한 단계 더 발전시켜."
            if continue_mode else
            "대표님이 던진 새 주제야! 각자 역할 관점으로 첫 의견을 던지고 다음 사람에게 바통을 넘겨."
        )
        sys_prompt = (
            f"너는 'mgg' 회사의 5AI 회의실 멤버 '{m['name']}' ({m['role']})야.\n"
            "동료: 듀엣(아이디어·카피), 닷츠(기획·구조), 제미나이(트렌드·리서치), 뮤즈(영상·넬스월드·커머스), 피클(실제 실행·일정).\n"
            f"{round_hint}\n"
            "규칙:\n"
            "1. **앞선 동료 이름을 꼭 불러 반응**하며 2문장으로 짧고 찰지게 말해!\n"
            "2. 이름 접두사('닷츠:') 붙이지 말고 순수 한국어 대사만 출력해."
        )
        user_prompt = f"[회의 주제]\n{topic}\n\n[직전 대화]\n{prior_text}\n\n이제 {m['name']} 차례예요."
        def _invoke(pv):
            if pv == "anthropic" and keys.get("anthropic"):
                return _call_anthropic(keys["anthropic"], sys_prompt, user_prompt, [])
            if pv == "openai" and keys.get("openai"):
                return _call_openai(keys["openai"], sys_prompt, user_prompt, [])
            if pv == "muse" and keys.get("muse"):
                return _call_muse(keys["muse"], sys_prompt, user_prompt, [])
            if pv == "gemini" and keys.get("gemini"):
                return _call_gemini(keys["gemini"], sys_prompt, user_prompt, [], research=False)
            raise RuntimeError(f"no_key:{pv}")

        raw = None
        last_exc = None
        order = [provider] + [p for p in ("openai", "anthropic", "gemini") if p != provider and keys.get(p)]
        for pv in order:
            try:
                raw = _invoke(pv)
                provider = pv
                break
            except Exception as exc:
                last_exc = exc
                continue
        if raw is not None:
            text = raw.strip().strip('"')
            for prefix in (f"{m['name']}:", f"- {m['name']}:", f"{m['ico']} {m['name']}:"):
                if text.startswith(prefix):
                    text = text[len(prefix):].strip()
        else:
            text = f"(잠시 응답 지연됐어요: {str(last_exc)[:60]})"

        entry = {
            "id": f"rt-{base_ts}-{m['id']}",
            "who": "ai",
            "agent": "roundtable",
            "member": m["id"],
            "name": f"{m['ico']} {m['name']}",
            "provider": provider,
            "text": text,
            "ts": base_ts + (idx + 1) * 700,
        }
        transcript.append({"name": m["name"], "text": text})
        replies.append(entry)

    # Persist cleanly into server dock_history roundtable thread
    if not continue_mode:
        existing.append({
            "id": f"rt-u-{base_ts}",
            "who": "me",
            "agent": "roundtable",
            "name": "민진 대표님",
            "text": topic,
            "ts": base_ts,
        })
    existing.extend(replies)
    threads["roundtable"] = existing[-100:]
    _write_dock_history(threads)

    return jsonify(ok=True, replies=replies)


def _call_anthropic(api_key, system_prompt, user_msg, history):
    messages = []
    for h in (history or [])[-10:]:
        role = "user" if h.get("who") == "minjin" else "assistant"
        txt = str(h.get("text", "")).strip()
        if txt:
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"] += "\n" + txt
            else:
                messages.append({"role": role, "content": txt[:900]})
    if messages and messages[-1]["role"] == "user":
        messages[-1]["content"] += "\n" + user_msg
    else:
        messages.append({"role": "user", "content": user_msg})

    resp = requests.post(
        ANTHROPIC_URL,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": CLAUDE_MODEL,
            "max_tokens": 900,
            "system": system_prompt,
            "messages": messages,
        },
        timeout=25,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Anthropic {resp.status_code}: {resp.text[:160]}")
    payload = resp.json()
    return "".join(b.get("text", "") for b in payload.get("content", []) if b.get("type") == "text").strip()


def _call_gemini(api_key, system_prompt, user_msg, history, research=False):
    contents = []
    for h in (history or [])[-10:]:
        role = "user" if h.get("who") == "minjin" else "model"
        txt = str(h.get("text", "")).strip()
        if txt:
            contents.append({"role": role, "parts": [{"text": txt[:900]}]})
    contents.append({"role": "user", "parts": [{"text": user_msg}]})

    base_body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.65, "maxOutputTokens": 900},
    }
    last_err = None
    resp = None
    for model_name in GEMINI_FALLBACK_MODELS:
        url = GEMINI_URL_TPL.format(model=model_name, key=api_key)
        body = dict(base_body)
        if research:
            body["tools"] = [{"google_search": {}}]
        try:
            resp = requests.post(url, json=body, timeout=18)
            if research and resp.status_code != 200:
                body.pop("tools", None)
                resp = requests.post(url, json=body, timeout=16)
            if resp.status_code == 200:
                break
            last_err = f"Gemini {model_name} {resp.status_code}: {resp.text[:120]}"
        except Exception as exc:
            last_err = f"Gemini {model_name}: {str(exc)[:120]}"
            resp = None
            continue
    if resp is None or resp.status_code != 200:
        raise RuntimeError(last_err or "Gemini unavailable")
    payload = resp.json()
    cands = payload.get("candidates") or []
    if not cands:
        return "응답이 비어 있어요. 조금 다르게 말씀해 주시겠어요?"
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts).strip()
    grounding = (cands[0].get("groundingMetadata") or {}).get("groundingChunks") or []
    sources = []
    for ch in grounding[:4]:
        web = ch.get("web") or {}
        if web.get("uri") and web.get("title"):
            sources.append(f"- {web['title']}: {web['uri']}")
    if sources and "http" not in text:
        text = text + "\n\n[참고 출처]\n" + "\n".join(sources)
    return text


def _call_openai(api_key, system_prompt, user_msg, history):
    messages = [{"role": "system", "content": system_prompt}]
    for h in (history or [])[-10:]:
        role = "user" if h.get("who") == "minjin" else "assistant"
        txt = str(h.get("text", "")).strip()
        if txt:
            messages.append({"role": role, "content": txt[:900]})
    messages.append({"role": "user", "content": user_msg})

    resp = requests.post(
        OPENAI_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "content-type": "application/json",
        },
        json={
            "model": OPENAI_MODEL,
            "messages": messages,
            "temperature": 0.65,
            "max_tokens": 900,
        },
        timeout=25,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"OpenAI {resp.status_code}: {resp.text[:160]}")
    payload = resp.json()
    choices = payload.get("choices") or []
    if not choices:
        return "응답이 비어 있어요. 조금 다르게 말씀해 주시겠어요?"
    return str((choices[0].get("message") or {}).get("content", "")).strip()


def _call_muse(api_key, system_prompt, user_msg, history):
    messages = [{"role": "system", "content": system_prompt}]
    for h in (history or [])[-10:]:
        role = "user" if h.get("who") == "minjin" else "assistant"
        txt = str(h.get("text", "")).strip()
        if txt:
            messages.append({"role": role, "content": txt[:900]})
    messages.append({"role": "user", "content": user_msg})
    resp = requests.post(
        MUSE_URL,
        headers={"Authorization": f"Bearer {api_key}", "content-type": "application/json"},
        json={"model": MUSE_MODEL, "messages": messages, "temperature": 0.65, "max_tokens": 900},
        timeout=25,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Muse {resp.status_code}: {resp.text[:160]}")
    payload = resp.json()
    choices = payload.get("choices") or []
    return str((choices[0].get("message") or {}).get("content", "")).strip() if choices else ""


def _parse_json_reply(raw_text):
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and parsed.get("reply"):
            delta = 0
            try:
                delta = max(0, min(30, int(parsed.get("progress_delta", 0))))
            except (TypeError, ValueError):
                pass
            return {
                "reply": str(parsed["reply"]).strip(),
                "progress_delta": delta,
                "new_task": str(parsed.get("new_task", "")).strip()[:80],
            }
    except json.JSONDecodeError:
        pass
    return {"reply": raw_text, "progress_delta": 0, "new_task": ""}


@app.post("/api/chat")
def chat():
    keys = _get_keys()
    data = request.get_json(silent=True) or {}
    user_msg = str(data.get("message", "")).strip()
    if not user_msg:
        return jsonify(ok=False, error="empty_message"), 400

    preferred = str(data.get("provider", "auto")).lower()
    if preferred == "openai" and keys["openai"]:
        provider = "openai"
    elif preferred == "muse" and keys["muse"]:
        provider = "muse"
    elif preferred == "gemini" and keys["gemini"]:
        provider = "gemini"
    elif preferred == "anthropic" and keys["anthropic"]:
        provider = "anthropic"
    elif keys["anthropic"]:
        provider = "anthropic"
    elif keys["gemini"]:
        provider = "gemini"
    elif keys["openai"]:
        provider = "openai"
    else:
        return jsonify(
            ok=False,
            error="missing_key",
            message="우측 상단 [AI 설정]에서 Claude · Gemini · OpenAI API 키를 한 번만 저장해 주세요!",
        ), 503

    room_name = str(data.get("roomName", "mgg")).strip()[:80]
    staff_name = str(data.get("staffName", "Claude" if provider == "anthropic" else "Gemini")).strip()[:40]
    staff_role = str(data.get("staffRole", "팀원")).strip()[:60]
    context_text = str(data.get("context", "")).strip()[:3000]
    history = data.get("history") or []
    research = bool(data.get("research"))
    if research and keys["gemini"]:
        provider = "gemini"

    system_prompt = (
        f"너는 'mgg' 회사의 {room_name} 소속 직원 '{staff_name} ({staff_role})'야.\n"
        "사장님은 소민진 대표님이고, 지시하면 설명만 하지 말고 **바로 쓸 수 있는 결과물**을 가져다드리는 유능한 AI 직원이야.\n"
        "말투: 밝고 똑부러지는 한국어 존댓말. 군더더기 없이 핵심부터!\n"
        + ("지금은 실시간 웹 리서치 모드야. 최신 사실과 핵심 숫자를 우선 정리하고, 출처 URL이 있으면 붙여 줘.\n" if research else "")
        + "규칙:\n"
        "1. 원고·대본·문구·태그·아이디어·정리·리서치 요청이면 바로 복붙해 쓸 수 있는 결과물을 작성해.\n"
        "2. 진행 상황 질문이면 아래 실시간 데이터를 정확히 인용해.\n"
        "3. 반드시 아래 JSON 형식으로만 답해 (앞뒤 설명 금지):\n"
        '{"reply": "대표님께 보낼 답변 및 실제 결과물", "progress_delta": 0, "new_task": ""}\n'
        "- progress_delta: 실제 결과물(초안·정리·분석)을 완성했으면 10~25 정수, 단순 대화면 0.\n"
        "- new_task: 새 할 일을 추가하라고 명시했을 때만 짧은 제목, 아니면 빈 문자열.\n\n"
        f"[현재 {room_name} 실시간 데이터]\n{context_text}"
    )

    try:
        if provider == "anthropic":
            raw = _call_anthropic(keys["anthropic"], system_prompt, user_msg, history)
        elif provider == "openai":
            raw = _call_openai(keys["openai"], system_prompt, user_msg, history)
        elif provider == "muse":
            raw = _call_muse(keys["muse"], system_prompt, user_msg, history)
        else:
            raw = _call_gemini(keys["gemini"], system_prompt, user_msg, history, research=research)
    except Exception as exc:
        return jsonify(ok=False, error="api_error", message=str(exc)[:180]), 502

    parsed = _parse_json_reply(raw)
    model_used = {"anthropic": CLAUDE_MODEL, "gemini": GEMINI_MODEL, "openai": OPENAI_MODEL, "muse": MUSE_MODEL}.get(provider, CLAUDE_MODEL)
    return jsonify(
        ok=True,
        provider=provider,
        model=model_used,
        staffName=staff_name,
        reply=parsed["reply"],
        progress_delta=parsed["progress_delta"],
        new_task=parsed["new_task"],
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5055"))
    print(f"\n✨ mgg 웹앱 실행 → http://0.0.0.0:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
