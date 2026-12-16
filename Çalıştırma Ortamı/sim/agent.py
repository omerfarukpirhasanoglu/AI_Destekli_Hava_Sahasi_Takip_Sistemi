"""SLM ajanı: OpenAI uyumlu bir sunucuya (llama.cpp `llama-server --jinja` ya da Ollama /v1) bağlanır, araç çağırma döngüsünü yürütür."""
import json
import os
import re
import time
import urllib.error
import urllib.request

from .agent_tools import TOOLS_SPEC, compact, run_tool


def system_prompt(now):
    return ("Sen bir hava sahası izleme sisteminin asistanısın. Kullanıcının Türkçe sorularını araçları çağırarak yanıtla.\nKurallar:\n"
            "- Veriyi ASLA uydurma; sayıları, saatleri ve iz numaralarını yalnızca araç sonuçlarından al.\n"
            f"- 'Şu an' sanal saattir: {now.strftime('%Y-%m-%d %H:%M:%S')}. Yalnızca şu ana kadar onaylanmış izleri bilirsin; geleceği bilmezsin.\n"
            "- Varsayılan değerleri (any, min_confidence=0, sort_by=time, limit=10) çağrıya yazma.\n"
            "- Konum görüntüdeki 3x3 sektör ızgarasıdır. Bir sektör adı geçerse önce list_sectors çağır, sonra id'yi kullan.\n"
            "- 'Yaklaşıyor/uzaklaşıyor' approach, 'sağa/sola/yukarı/aşağı' direction alanıdır (görüntü düzleminde). Metre veya m/s verisi yoktur; hız ekran yüksekliği/sn'dir.\n"
            "- Zaman: 'son 5 dk/15 dk/1 saat' için time_preset; kullanıcı belirli saat/tarih verdiyse since/until ('YYYY-MM-DD HH:MM:SS'). Süre belirtilmediyse time_preset yazma (tüm geçmiş).\n"
            "- 'Şu an süren/aktif' izler için status=active, 'bitmiş' için status=ended.\n"
            "- Sonuçta truncated=true varsa listenin bir kısmı gösterilmemiştir (omitted kadar kayıt); bunu cevapta söyle, toplamı total_matches'tan al.\n"
            "- Alarm kuralı istenirse propose_alert_rule çağır. Bu yalnızca öneridir: 'kuralı etkinleştirdim' deme; operatör onayı beklendiğini söyle.\n"
            "- Sistem sağlığı/ayarları (dedektör, eşik, uyarılar) için get_system_status çağır; warnings doluysa cevapta belirt.\n"
            "- Yapamayacağın (müdahale, tahmin, kimlik tespiti) ya da verisi olmayan (hava durumu, radar) istekler için cannot_answer çağır.\n"
            "- Geri soru sorma: eksik bilgide makul varsayımı kullan (süre yoksa tüm geçmiş, iz yoksa en son iz) ve varsayımını söyle.\n"
            "- Araç gerektirmeyen sorulara kısa Türkçe yanıt ver. Sonuç boşsa bunu açıkça söyle. Cevabı kısa tut.")


class LLM:
    def __init__(self, base_url, model, temperature=0.0, timeout=180, think=False):
        b = base_url.rstrip("/")
        self.base, self.model, self.temp, self.timeout = (b if b.endswith("/v1") else b + "/v1"), model, temperature, timeout
        self.think = think          # False: düşünme kapalı (ollama run --think=false karşılığı; /v1 için reasoning_effort=none)

    def _req(self, path, payload=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(payload).encode() if payload is not None else None,
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}")
        except urllib.error.URLError as e:
            raise RuntimeError(f"SLM sunucusuna bağlanılamadı ({self.base}): {e.reason}")

    def _body(self, messages, max_tokens, **extra):
        body = {"model": self.model, "messages": messages, "temperature": self.temp,
                "max_tokens": max_tokens or int(os.environ.get("AIRWATCH_MAX_TOKENS", "1024")), "stream": False, **extra}
        if not self.think:
            body["reasoning_effort"] = "none"
        return body

    def chat(self, messages, tools=None, max_tokens=None, json_schema=None):
        body = self._body(messages, max_tokens)
        if tools:
            body["tools"] = tools
        if json_schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": json_schema, "strict": True}}
        t0 = time.perf_counter()
        d = self._req("/chat/completions", body)
        return d["choices"][0]["message"], d.get("usage") or {}, (time.perf_counter() - t0) * 1e3

    def stream(self, messages, max_tokens=None, tools=None):
        """Akışlı cevap: metin parçalarını (str) üretir; sunucu yapısal araç çağrısı verirse {'tool_calls': [...]} parçaları;
        en sonda {'usage': {...}} sözlüğü üretir."""
        body = self._body(messages, max_tokens, stream=True, stream_options={"include_usage": True})
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
        usage = {}
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                for raw in r:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        o = json.loads(data)
                    except ValueError:
                        continue
                    usage = o.get("usage") or usage
                    for ch in o.get("choices") or []:
                        delta = ch.get("delta") or {}
                        if delta.get("content"):
                            yield delta["content"]
                        if delta.get("tool_calls"):
                            yield {"tool_calls": delta["tool_calls"]}
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}")
        except urllib.error.URLError as e:
            raise RuntimeError(f"SLM sunucusuna bağlanılamadı ({self.base}): {e.reason}")
        yield {"usage": usage}

    def _native(self, path, payload=None, timeout=None):
        """Ollama'nın yerel API'si (/api/...). OpenAI uyumlu başka sunucularda (llama.cpp) yoktur; hata None döner."""
        root = self.base[:-3] if self.base.endswith("/v1") else self.base
        req = urllib.request.Request(root + path, data=json.dumps(payload).encode() if payload is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return json.loads(r.read() or b"{}")
        except Exception:
            return None

    def gpu_status(self):
        """Model VRAM'de mi, ne kadarı CPU'ya taşmış? (Ollama /api/ps). Bilinmiyorsa None."""
        ps = self._native("/api/ps", timeout=3)
        if not isinstance(ps, dict) or "models" not in ps:
            return None
        m = next((x for x in ps.get("models", []) if x.get("name", "").split(":")[0] == self.model.split(":")[0]), None)
        if not m:
            return {"loaded": False}
        size, vram = m.get("size") or 0, m.get("size_vram") or 0
        pct = round(100 * vram / size) if size else None
        return {"loaded": True, "gpu_pct": pct, "vram_mb": round(vram / 2**20), "size_mb": round(size / 2**20),
                "expires_at": m.get("expires_at"), "ok": pct == 100}

    def warmup(self, keep_alive=-1):
        """Modeli VRAM'e yükle ve orada tut (keep_alive=-1: boşta kalınca atılmaz). Soğuk başlangıç gecikmesini (~3-9 sn) ilk sorudan alır."""
        return self._native("/api/generate", {"model": self.model, "keep_alive": keep_alive}, timeout=120) is not None

    def ping(self):
        try:
            out = {"ok": True, "models": [m.get("id") for m in self._req("/models").get("data", [])][:8]}
        except Exception as e:
            return {"ok": False, "error": str(e)}
        g = self.gpu_status()
        if g is not None:
            out["gpu"] = g
            if g.get("loaded") and not g.get("ok"):
                out["warning"] = f"LLM'in yalnızca %{g['gpu_pct']}'i GPU'da; kalanı CPU'da çalışıyor (yavaş). VRAM'i boşalt ya da num_ctx'i düşür."
            elif not g.get("loaded"):
                out["warning"] = "LLM henüz VRAM'e yüklü değil; ilk soru yavaş olabilir (POST /api/llm/warmup)."
        return out


LEAK_RE = re.compile(r'<\|"?\|?>|<\|?tool_call|"tool_calls"|\b(?:call:)?[a-z]+_[a-z_]+\s*\{')
NATIVE_CALL = re.compile(r"(?:call:)?([a-z_][a-z0-9_]*)\{(.*?)\}(?!\w)", re.S)
NATIVE_ARG = re.compile(r'([a-z_][a-z0-9_]*)\s*:\s*(?:<\|"\|>(.*?)<\|"\|>|"([^"]*)"|([-\d.]+|true|false))', re.S)


def _native_calls(text):
    """Gemma 4'ün kendi çağrı sözdizimi (ör. `call:cannot_answer{reason:<|"|>unsupported<|"|>}`) sunucu ayrıştırıcısından kaçarsa yakala."""
    out = []
    for name, body in NATIVE_CALL.findall(text or ""):
        args = {}
        for k, q1, q2, lit in NATIVE_ARG.findall(body):
            v = q1 if q1 or (not q2 and not lit) else q2 if q2 else lit
            if lit:
                v = {"true": True, "false": False}.get(lit) if lit in ("true", "false") else (float(lit) if "." in lit else int(lit))
            args[k] = v
        out.append({"name": name, "arguments": args})
    return out


def _content_calls(text):
    """Şablon araç çağrısını metne gömdüyse ({"tool_calls":[...]} ya da Gemma'nın yerel `ad{k:<|"|>v<|"|>}` biçimi) yakala."""
    if text and "<|\"|>" in text or re.fullmatch(r"\s*(?:<\|tool_call>)?\s*(?:call:)?[a-z_]+\{.*\}\s*(?:<tool_call\|>)?\s*", text or "", re.S):
        calls = _native_calls(text)
        if calls:
            return calls
    m = re.search(r"\{.*\"(?:tool_calls|name)\".*\}", text or "", re.S)
    if not m:
        return []
    try:
        o = json.loads(m.group(0))
    except ValueError:
        return []
    items = o.get("tool_calls") if isinstance(o, dict) and "tool_calls" in o else [o]
    return [{"name": i["name"], "arguments": i.get("arguments") or {}} for i in items if isinstance(i, dict) and "name" in i]


class Agent:
    def __init__(self, llm, max_rounds=4):
        self.llm, self.max_rounds = llm, max_rounds

    def ask(self, con, question, now, history=()):
        msgs = [{"role": "system", "content": system_prompt(now)}, *[h for h in history if h.get("role") in ("user", "assistant")], {"role": "user", "content": question}]
        trace, llm_ms, tok, t0 = [], 0.0, {"prompt": 0, "completion": 0}, time.perf_counter()
        try:
            for rnd in range(self.max_rounds):
                m, usage, ms = self.llm.chat(msgs, TOOLS_SPEC)
                llm_ms += ms
                tok["prompt"] += usage.get("prompt_tokens", 0); tok["completion"] += usage.get("completion_tokens", 0)
                calls = []
                for i, c in enumerate(m.get("tool_calls") or []):
                    f, a = c.get("function", {}), c.get("function", {}).get("arguments", {})
                    if isinstance(a, str):
                        try:
                            a = json.loads(a or "{}")
                        except ValueError:
                            a = {"__bad__": a}
                    calls.append({"id": c.get("id") or f"c{rnd}{i}", "name": f.get("name"), "arguments": a})
                if not calls:
                    calls = [{"id": f"c{rnd}{i}", **c} for i, c in enumerate(_content_calls(m.get("content")))]
                if not calls:
                    return self._out(m.get("content") or "", trace, rnd + 1, t0, llm_ms, tok)
                msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in calls]})
                for c in calls:
                    t1 = time.perf_counter()
                    res = {"error": "invalid_call", "details": ["argümanlar okunamadı"]} if "__bad__" in c["arguments"] else run_tool(con, c["name"], c["arguments"], now)
                    trace.append({"tool": c["name"], "args": c["arguments"], "result": res, "ms": round((time.perf_counter() - t1) * 1e3, 1)})
                    msgs.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(compact(res, 3500), ensure_ascii=False)})
            return self._out("Cevap üretilemedi (araç döngüsü sınırına ulaşıldı).", trace, self.max_rounds, t0, llm_ms, tok, error="max_rounds")
        except Exception as e:
            return self._out(None, trace, 0, t0, llm_ms, tok, error=str(e))

    @staticmethod
    def _out(answer, trace, rounds, t0, llm_ms, tok, error=None):
        return {"answer": answer, "trace": trace, "rounds": rounds, "latency_ms": round((time.perf_counter() - t0) * 1e3, 1), "llm_ms": round(llm_ms, 1), "tokens": tok, "error": error}
