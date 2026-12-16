"""Niyet düzeyinde araçlar (assistant-0.2): KOD olguyu hesaplar ve korur, SLM konuşur.

Her araç modele gidecek kısa bir sonuç döndürür (gösterim metni DEĞİL; cevabı her zaman model yazar):
  facts      : kısa, sayıları net Türkçe olgu satırları (8192 bağlam sınırı için az ve öz)
  assumption : kodun yaptığı varsayım (ör. "iz belirtilmedi: odaktaki #1 kullanıldı"); model bunu cevabında doğal bir cümleyle söyler
  focus      : diyalogda odağa alınacak iz
  data       : arayüz/iz kaydı için küçük yapılandırılmış veri
  quote      : (yalnız prosedür) insan onaylı metnin AYNEN alıntısı; model prosedür adımı yazmaz, kod bu alıntıyı ekler
  calls      : altta okunan düşük seviyeli araçlar (iz kaydında şeffaflık için)
Tüm argümanlar isteğe bağlıdır; eksikte varsayılanı kod seçer (iz: verilen > odaktaki > aktif > en son onaylanan; süre: 15 dk).

Nedensellik: tüm veriler agent_tools._visible üzerinden gelir (yalnızca şu ana kadar onaylanmış izler, sürenler şu ana kadarki noktalarla).
Gerçek referans (eval.db) burada KULLANILMAZ. Zayıf iz / zincir / dikkat düzeyi yalnız iz istatistiğine dayanan sezgilerdir; tehdit puanı değildir."""
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

from .agent_tools import _meta, _visible, run_tool
from .core import SECTOR_TR, iso
from . import track_classifier

ASSISTANT_VERSION = "assistant-0.3"
DIR_TR = {"right": "sağa", "up_right": "sağ yukarı", "up": "yukarı", "up_left": "sol yukarı", "left": "sola", "down_left": "sol aşağı",
          "down": "aşağı", "down_right": "sağ aşağı", "stationary": "yerinde"}
APP_TR = {"approaching": "kameraya yaklaşıyor", "steady": "kameraya yaklaşmıyor", "receding": "kameradan uzaklaşıyor"}
APP_PAST = {"approaching": "kameraya yaklaştı", "steady": "yaklaşmadı", "receding": "uzaklaştı"}
SENS_TR = {"infrared": "kızılötesi", "visible": "görünür"}
WEAK_DUR, WEAK_CONF = 1.0, 0.5          # bundan kısa VE düşük güvenli onaylı iz: olası yanlış alarm (sezgi)
CHAIN_GAP, CHAIN_DIST = 3.0, 0.2        # önceki iz bittikten <=3 sn sonra, <=0.2 (normalize) uzakta başlayan iz: aynı hedefin devamı (sezgi)
LONG_S, HIGH_CONF = 3.0, 0.7


# ---------------------------------------------------------------- biçim yardımcıları
def hms(ts):
    return str(ts)[11:19]


def f1(v):
    return f"{v:.1f}".replace(".", ",")


def f2(v):
    return f"{v:.2f}".replace(".", ",")


def dur(s):
    """Süre: saniye; 60 sn üstünde dakika karşılığıyla (modelin dakikaya çevirirken hata yapmaması için)."""
    return f"{f1(s)} sn" + (f" (~{f1(s / 60)} dk)" if s >= 60 else "")


def _ts(s):
    return datetime.fromisoformat(str(s)).timestamp()


def sector_tr(s):
    return SECTOR_TR.get(s, s)


def sug(*msgs):
    return [{"label": m, "message": m} for m in msgs if m]


# ---------------------------------------------------------------- sezgiler
def is_weak(r):
    return r["duration_s"] < WEAK_DUR and r["max_conf"] < WEAK_CONF


def chains(rows):
    """Konum-zaman sürekliliğiyle iz zincirleri: aynı hedefin kopmuş parçaları. Görüntü kimliği (re-ID) yok; sezgidir."""
    out, of = [], {}
    for r in sorted(rows, key=lambda r: r["first_seen"]):
        best = None
        for ch in out:
            a = ch[-1]
            if a["sensor"] != r["sensor"]:
                continue
            gap = _ts(r["first_seen"]) - _ts(a["last_seen"])
            d = math.hypot(r["start_cx"] - a["end_cx"], r["start_cy"] - a["end_cy"])
            if -0.5 <= gap <= CHAIN_GAP and d <= CHAIN_DIST and (best is None or d < best[0]):
                best = (d, ch)
        if best:
            best[1].append(r)
        else:
            out.append([r])
    for i, ch in enumerate(out):
        for r in ch:
            of[r["track_id"]] = i
    return out, of


def chain_span(ch):
    return _ts(ch[-1]["last_seen"]) - _ts(ch[0]["first_seen"])


def indicators(r, ch=None):
    """Dikkat göstergeleri (tehdit değerlendirmesi DEĞİL): (+) dikkat artırır, (-) azaltır; düzey 'şimdi' içindir."""
    pos, neg = [], []
    if r["status"] == "active":
        pos.append("şu an izleniyor")
    if r["approach"] == "approaching":
        pos.append("kameraya yaklaşıyor (görüntüde büyüyor)")
    if r["duration_s"] >= LONG_S:
        pos.append(f"{dur(r['duration_s'])} kesintisiz izlendi")
    if ch and len(ch) > 1 and chain_span(ch) >= 5:
        pos.append(f"aynı bölgede {len(ch)} parça iz, toplam ~{f1(chain_span(ch))} sn varlık")
    if r["max_conf"] >= HIGH_CONF:
        pos.append(f"dedektör güveni yüksek ({f2(r['max_conf'])})")
    if is_weak(r):
        neg.append(f"kısa ({f1(r['duration_s'])} sn) ve düşük güvenli ({f2(r['max_conf'])}): olası yanlış alarm")
    if r["approach"] == "receding":
        neg.append("uzaklaşıyor")
    score = len(pos) + (r["approach"] == "approaching") - 2 * len(neg)
    level = "yüksek" if score >= 4 else "orta" if score >= 2 else "düşük"
    if level == "yüksek" and r["status"] != "active":
        level = "orta"
    return level, pos, neg


def motion(r):
    a, b = sector_tr(r["entry_sector"]), sector_tr(r["exit_sector"])
    live = r["status"] == "active"
    where = f"{a} bölgesinde" if a == b else f"{a} bölgesinden {b} bölgesine"
    if r["direction"] == "stationary":
        mv = "belirgin yatay hareket yok" if live else "belirgin yatay hareket yapmadı"
    else:
        mv = f"{DIR_TR.get(r['direction'])} {'gidiyor' if live else 'gitti'}"
    return f"{where}, {mv}, {(APP_TR if live else APP_PAST).get(r['approach'])}"


def track_line(r, now, ch=None, with_level=True):
    level = indicators(r, ch)[0]
    when = (f"AKTİF, {dur(r['duration_s'])} süredir izleniyor (başlangıç {hms(r['first_seen'])})" if r["status"] == "active"
            else f"{hms(r['first_seen'])}-{hms(r['last_seen'])} arası {dur(r['duration_s'])} izlendi, bitti ({f1(_ts(iso(now)) - _ts(r['last_seen']))} sn önce)")
    return f"#{r['track_id']} {SENS_TR.get(r['sensor'], r['sensor'])}: {when}; {motion(r)}; en yüksek güven {f2(r['max_conf'])}" + (f"; dikkat düzeyi {level}" if with_level else "")


def _all(con, now):
    return _visible(con, now, {})


def last_confirmed(rows):
    return max(rows, key=lambda r: r["confirm_ts"]) if rows else None


def _find(rows, tid):
    return next((r for r in rows if r["track_id"] == tid), None)


def _warnings(meta):
    try:
        return json.loads(meta.get("warnings") or "[]")
    except ValueError:
        return []


def resolve_track(rows, tid=None, focus=None):
    """İz seçimi: verilen > odaktaki > aktif (en uzun) > en son onaylanan. (iz, varsayım) döndürür; verilen iz yoksa (None, sebep)."""
    if tid is not None:
        r = _find(rows, tid)
        if r:
            return r, None
        last = last_confirmed(rows)
        return None, f"#{tid} numaralı onaylı iz yok (şu ana kadar)" + (f"; bilinen son iz #{last['track_id']}" if last else "; henüz hiç onaylı iz yok")
    if focus is not None and _find(rows, focus):
        return _find(rows, focus), f"iz belirtilmedi: konuşmadaki odak iz #{focus} kullanıldı"
    act = sorted((r for r in rows if r["status"] == "active"), key=lambda r: -r["duration_s"])
    if act:
        return act[0], f"iz belirtilmedi: şu an aktif olan #{act[0]['track_id']} kullanıldı" + (f" ({len(act)} aktif iz var)" if len(act) > 1 else "")
    last = last_confirmed(rows)
    if last:
        return last, f"iz belirtilmedi ve aktif iz yok: en son onaylanan #{last['track_id']} kullanıldı"
    return None, "henüz hiç onaylı iz yok"


def _none(why):
    return {"facts": [why + "."], "data": {"found": False}, "focus": None}


# ---------------------------------------------------------------- her turdaki kısa "şu an" özeti (araç çağırmadan basit soruları cevaplatmak için)
def now_brief(con, now, focus=None):
    rows = _all(con, now)
    act = sorted((r for r in rows if r["status"] == "active"), key=lambda r: -r["duration_s"])
    win = [r for r in rows if r["last_seen"] >= iso(now - timedelta(minutes=15))]
    chs, of = chains(rows)
    lines = [f"Sanal saat {hms(iso(now))}. " + (f"Şu an {len(act)} aktif iz var." if act else "Şu an aktif iz yok.")]
    lines += [track_line(r, now, chs[of[r["track_id"]]], with_level=False) for r in act[:3]]      # dikkat düzeyi yalnız explain_track'te (her cevaba taşınmasın)
    if not act:
        last = last_confirmed(rows)
        lines.append(f"Son iz: {track_line(last, now, chs[of[last['track_id']]], with_level=False)}." if last else "Henüz hiç onaylı iz yok.")
    lines.append(f"Son 15 dk: {len(win)} alarm/onaylı iz ({sum(is_weak(r) for r in win)} zayıf). Toplam (şu ana kadar): {len(rows)} alarm/onaylı iz.")
    if focus is not None and _find(rows, focus):
        lines.append(f"Konuşmadaki odak iz: #{focus}.")
    w = _warnings(_meta(con))
    lines.append("Sistem uyarısı: " + ("; ".join(w[:2]) if w else "yok") + ".")
    return lines, {"active": [r["track_id"] for r in act], "ids": [r["track_id"] for r in rows]}


# ---------------------------------------------------------------- niyet araçları
def situation_report(con, now, minutes=None, since=None):
    rows = _all(con, now)
    minutes = minutes or 15
    start = since or (now - timedelta(minutes=minutes))
    label = f"saat {hms(iso(start))}'den (önceki sorudan) bu yana" if since else f"son {minutes} dakika"
    win = [r for r in rows if r["last_seen"] >= iso(start)]
    chs, of = chains(rows)
    active = [r for r in rows if r["status"] == "active"]
    weak = [r for r in win if is_weak(r)]
    k = len({of[r["track_id"]] for r in win})
    facts = [f"Bakılan aralık: {label}. Bu aralıkta {len(win)} alarm (her onaylı iz bir alarmdır); konum-zaman sürekliliğine göre ~{k} ayrı hedef/zincir; "
             f"{len(weak)} zayıf (<1 sn ve güven <0,5, olası yanlış alarm).",
             f"Şu an aktif iz: {len(active)}" + (" (" + ", ".join(f"#{r['track_id']}" for r in active) + ")." if active else ".")]
    ranked = sorted((r for r in win if not is_weak(r)), key=lambda r: (["düşük", "orta", "yüksek"].index(indicators(r, chs[of[r["track_id"]]])[0]), r["duration_s"]), reverse=True)
    facts += [track_line(r, now, chs[of[r["track_id"]]]) for r in ranked[:3]]
    if weak:
        facts.append("Zayıf izler: " + ", ".join(f"#{r['track_id']}" for r in weak[:10]) + ".")
    big = max((c for c in chs if any(x["track_id"] in {w["track_id"] for w in win} for x in c)), key=len, default=None)
    if big and len(big) > 1:
        facts.append(f"En uzun zincir: {', '.join('#' + str(r['track_id']) for r in big[:8])} ({hms(big[0]['first_seen'])}-{hms(big[-1]['last_seen'])}); büyük olasılıkla aynı hedefin parçaları.")
    w = _warnings(_meta(con))
    if w:
        facts.append("Sistem uyarıları: " + "; ".join(w[:3]) + ".")
    top = (active or ranked or win or [None])[0]
    return {"facts": facts, "focus": top["track_id"] if top else None,
            "assumption": None if since else (f"aralık belirtilmedi: son {minutes} dakikaya bakıldı" if minutes == 15 else None),
            "data": {"window_start": iso(start)[:19], "tracks": len(win), "chains": k, "weak": [r["track_id"] for r in weak],
                     "active": [r["track_id"] for r in active], "highlights": [r["track_id"] for r in ranked[:3]], "warnings": w}}


def explain_track(con, now, tid=None, focus=None):
    rows = _all(con, now)
    r, asm = resolve_track(rows, tid, focus)
    if not r:
        return {**_none(asm), "calls": [("get_track_details", {"track_id": tid})] if tid else []}
    chs, of = chains(rows)
    ch = chs[of[r["track_id"]]]
    level, pos, neg = indicators(r, ch)
    facts = [track_line(r, now, ch), f"Tespit sayısı {r['n_det']}, ortalama güven {f2(r['mean_conf'])}."]
    facts.append("Dikkat artıran: " + ("; ".join(pos) if pos else "yok") + ". Dikkat azaltan: " + ("; ".join(neg) if neg else "yok") + ".")
    if len(ch) > 1:
        facts.append("Aynı zincirdeki izler: " + ", ".join(f"#{x['track_id']}" for x in ch) + " (aynı hedefin parçaları olabilir).")
    cls = track_classifier.classify_track(con, iso(now), r["track_id"])
    facts += classifier_facts(cls)
    return {"facts": facts, "focus": r["track_id"], "assumption": asm, "calls": [("get_track_details", {"track_id": r["track_id"]})], "classifier": cls,
            "data": {"track_id": r["track_id"], "level": level, "status": r["status"], "plus": pos, "minus": neg, "chain": [x["track_id"] for x in ch],
                     "classifier": cls}}


# ---------------------------------------------------------------- videoda seçilen iz için kart (arayüz; SLM gerekmez)
def track_card(con, now, tid):
    rows = _all(con, now)
    r = _find(rows, tid)
    if not r:
        return {"track_id": tid, "found": False}
    chs, of = chains(rows)
    level = indicators(r, chs[of[tid]])[0]
    can = r["sensor"] == "visible" and track_classifier.model_path().exists()
    why = None if can else ("kızılötesi sensör: sınıflandırıcı yalnızca görünür kamerada çalışır" if r["sensor"] != "visible" else "sınıflandırıcı modeli bulunamadı")
    return {"track_id": tid, "found": True, "sensor": r["sensor"], "sensor_tr": SENS_TR.get(r["sensor"], r["sensor"]), "status": r["status"],
            "duration_s": r["duration_s"], "first_seen": r["first_seen"][:19], "last_seen": r["last_seen"][:19], "entry_sector": r["entry_sector"],
            "exit_sector": r["exit_sector"], "direction": r["direction"], "approach": r["approach"], "max_conf": r["max_conf"], "level": level,
            "weak": is_weak(r), "motion_tr": motion(r), "chain": [x["track_id"] for x in chs[of[tid]]], "can_classify": can, "classify_note": why}


# ---------------------------------------------------------------- iz sınıflandırıcısı (öneri; karar operatörde). İfade kuralları: ENTEGRASYON.md
CLS_NEDEN_TR = {"gece": "gece görüntüsü (kapsam dışı)", "dusuk_kontrast": "kırpmalarda kontrast çok düşük", "yetersiz_kare": "kapsam içi kare sayısı yetersiz (en az 3 gerekir)",
                "sensor_kapsam_disi": "kızılötesi sensör; sınıflandırıcı yalnızca görünür (gündüz) kamerada çalışır", "kirpma_yok": "izden kırpma alınamadı"}


def classifier_facts(cls):
    """Sınıflandırıcı sonucunu modele giden olgu satırına çevirir. Ham olasılık VERİLMEZ (kalibre değildir; ENTEGRASYON.md: 'durum' kullanın)."""
    if not cls or cls.get("hata"):
        return [f"Sınıflandırıcı şu an kullanılamadı ({(cls or {}).get('hata', 'bilinmeyen hata')}); tür hakkında fikir verilemez."]
    k = f"{cls['karar_verilen_kare']}/{cls['kare_sayisi']} kare değerlendirildi"
    d = cls["durum"]
    if d == "yuksek":
        line = f"Sınıflandırıcı (öneri): bu izde dron olabileceğine dair güçlü kanıt buldu ({k}). Kesin hüküm değildir; karar operatöre aittir."
    elif d == "orta":
        line = (f"Sınıflandırıcı (öneri): kararsız ({k}). Bu bantta kırpmaların çoğu gerçekte dron değildi; bunu ne güvence ne alarm olarak sun. "
                "Karar operatöre aittir.")
    elif d == "dusuk":
        line = (f"Sınıflandırıcı (öneri): bu izde dron kanıtı bulamadı ({k}). Bu 'dron değil' anlamına GELMEZ ve güvence olarak sunulamaz; "
                "özellikle silik, sisli, küçük hedeflerde yanılabilir. Karar operatöre aittir.")
    else:
        return [f"Sınıflandırıcı bu iz için karar vermedi: {CLS_NEDEN_TR.get(cls.get('neden'), cls.get('neden') or 'kapsam dışı')}. Tür hakkında fikir yok."]
    if cls.get("ipucu") == "kus_benzeri_olabilir":
        line += " Zayıf ipucu: kuş benzeri olabilir (kuş tanıma çok az gerçek kuş örneğiyle denendi)."
    return [line]


def classify_track(con, now, tid=None, focus=None):
    rows = _all(con, now)
    r, asm = resolve_track(rows, tid, focus)
    if not r:
        return _none(asm)
    cls = track_classifier.classify_track(con, iso(now), r["track_id"])
    facts = [f"#{r['track_id']} {SENS_TR.get(r['sensor'], r['sensor'])} sensör, {'aktif' if r['status'] == 'active' else 'bitmiş'} iz."] + classifier_facts(cls)
    return {"facts": facts, "focus": r["track_id"], "assumption": asm, "classifier": cls, "data": {"track_id": r["track_id"], "classifier": cls}}


def track_history(con, now, tid=None, focus=None):
    rows = _all(con, now)
    r, asm = resolve_track(rows, tid, focus)
    if not r:
        return _none(asm)
    chs, of = chains(rows)
    ch = chs[of[r["track_id"]]]
    prev = [x for x in ch if x["first_seen"] < r["first_seen"]]
    nxt = [x for x in ch if x["first_seen"] > r["first_seen"]]
    similar = [x for x in rows if of[x["track_id"]] != of[r["track_id"]] and x["first_seen"] < r["first_seen"] and x["sensor"] == r["sensor"]
               and x["entry_sector"] == r["entry_sector"] and x["direction"] == r["direction"] and not is_weak(x)]
    facts = [track_line(r, now, ch)]
    if prev:
        facts.append(f"Önceki parçalar (devamı gibi): {', '.join('#' + str(x['track_id']) for x in prev[-6:])}; zincir {hms(ch[0]['first_seen'])}'de başladı, toplam ~{f1(chain_span(ch))} sn.")
    else:
        facts.append(f"Bu izden önce ona bağlanabilecek iz yok (önceki {int(CHAIN_GAP)} sn içinde yakın konumda başlayan iz bulunmadı).")
    if nxt:
        facts.append("Sonraki parçalar: " + ", ".join(f"#{x['track_id']}" for x in nxt[:4]) + ".")
    facts.append(f"Benzer giriş bölgesi ve yönde (ayrı zincir) önceki iz: {len(similar)}" + (" (" + ", ".join(f"#{x['track_id']}" for x in similar[-5:]) + ")." if similar else "."))
    facts.append("Eşleştirme yalnız konum ve zaman sürekliliğine dayanır; görüntüden kimlik eşleştirme yok, kesin değildir.")
    return {"facts": facts, "focus": r["track_id"], "assumption": asm,
            "data": {"track_id": r["track_id"], "chain": [x["track_id"] for x in ch], "previous": [x["track_id"] for x in prev], "similar": [x["track_id"] for x in similar]}}


def explain_alarm(con, now, tid=None, focus=None):
    rows = _all(con, now)
    if tid is None and focus is None:
        r = last_confirmed(rows)
        asm = f"iz belirtilmedi: en son alarm (#{r['track_id']}) açıklandı" if r else None
    else:
        r, asm = resolve_track(rows, tid, focus)
    if not r:
        return _none(asm or "şu ana kadar hiç alarm (onaylı iz) yok")
    meta = _meta(con)
    thr, hits = meta.get("det_thr", "?"), meta.get("confirm_hits", "?")
    chs, of = chains(rows)
    ch = chs[of[r["track_id"]]]
    facts = [f"#{r['track_id']} için alarm VERİLDİ: dedektör bu izde güven eşiği {str(thr).replace('.', ',')} üzerinde art arda {hits} tespit yaptı, bu yüzden iz onaylandı ve alarm üretildi "
             f"(sistem kuralı: eşik üstünde art arda {hits} tespit = onaylı iz = alarm; iz {meta.get('max_age', '?')} kare tespitsiz kalınca kapanır).",
             f"#{r['track_id']}: ilk tespit {hms(r['first_seen'])}, onay {hms(r['confirm_ts'])} ({f1(_ts(r['confirm_ts']) - _ts(r['first_seen']))} sn sonra); "
             f"süre {dur(r['duration_s'])}, tespit sayısı {r['n_det']}, en yüksek güven {f2(r['max_conf'])}, ortalama {f2(r['mean_conf'])}.",
             ("Kısa ve düşük güvenli: olası yanlış alarm." if is_weak(r) else "Kısa/düşük güvenli değil: tutarlı bir tespit dizisi.")]
    if len(ch) > 1:
        facts.append(f"Bu iz {len(ch)} parçalı bir zincirin parçası; aynı hedef için tekrar alarm üretilmiş olabilir.")
    return {"facts": facts, "focus": r["track_id"], "assumption": asm, "calls": [("get_track_details", {"track_id": r["track_id"]})],
            "data": {"track_id": r["track_id"], "weak": is_weak(r), "confirm_ts": r["confirm_ts"][:19]}}


def system_health(con, now):
    meta = _meta(con)
    rows = _all(con, now)
    chs, _ = chains(rows)
    warns = _warnings(meta)
    weak = [r for r in rows if is_weak(r)]
    issues = []
    if meta.get("detector_fallback") in ("1", "True", "true"):
        issues.append("dedektör CUDA yerine CPU'da çalışıyor (yavaş)")
    issues += warns
    if rows and len(weak) / len(rows) >= 0.3:
        issues.append(f"yanlış alarm şüphesi yüksek ({len(rows)} izden {len(weak)} tanesi kısa ve düşük güvenli)")
    if len(rows) >= 4 and len(rows) / max(1, len(chs)) >= 2:
        issues.append(f"iz parçalanması yüksek ({len(rows)} iz ~{len(chs)} zincire bağlanıyor; aynı hedef tekrar tekrar alarm üretiyor olabilir)")
    facts = [f"Dedektör: sağlayıcı {meta.get('detector_provider', '?')}, model {meta.get('detector_model', '?')}, mod {meta.get('detector_mode')}.",
             f"İzleyici: güven eşiği {meta.get('det_thr')}, onay için {meta.get('confirm_hits')} ardışık tespit, {meta.get('max_age')} kare tespitsiz kalınca kapanış.",
             f"Şu ana kadar {len(rows)} onaylı iz, ~{len(chs)} zincir, {len(weak)} zayıf iz.",
             "Tespit edilen sorunlar: " + ("; ".join(issues) if issues else "yok") + ".",
             "Bu değerlendirme iz istatistiklerinden çıkarımdır; gerçek referansla doğrulama yapılamaz."]
    return {"facts": facts, "calls": [("get_system_status", {})], "data": {"issues": issues, "tracks": len(rows), "chains": len(chs), "weak": len(weak)}}


# ---------------------------------------------------------------- prosedürler (insan onaylı metin; SLM uydurmaz, kod AYNEN alıntılar)
def load_procedures(pdir):
    import yaml
    out = []
    for p in sorted(Path(pdir).glob("*.y*ml")) if pdir and Path(pdir).is_dir() else []:
        try:
            doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        for x in doc.get("prosedurler", []):
            out.append({**x, "_file": p.name, "_status": x.get("durum") or doc.get("durum", "?")})
    return out


def situation_tags(con, now):
    rows = _all(con, now)
    act = [r for r in rows if r["status"] == "active"]
    tags = set()
    if any(r["approach"] == "approaching" and not is_weak(r) for r in act):
        tags.add("yaklasan")
    if act:
        tags.add("aktif")
    if rows and sum(is_weak(r) for r in rows) / len(rows) >= 0.3:
        tags.add("yanlis_alarm")
    meta = _meta(con)
    if _warnings(meta) or meta.get("detector_fallback") in ("1", "True", "true"):
        tags.add("sistem_uyarisi")
    if not act:
        tags.add("rutin")
    return tags, act


TAG_W = {"yaklasan": 4, "aktif": 3, "sistem_uyarisi": 3, "yanlis_alarm": 2, "rutin": 1}
TAG_TR = {"yaklasan": "yaklaşan aktif iz var", "aktif": "aktif iz var", "yanlis_alarm": "izlerin önemli kısmı kısa ve düşük güvenli",
          "sistem_uyarisi": "sistem uyarısı var", "rutin": "aktif iz yok"}


def lookup_procedure(con, now, topic, pdir):
    procs = load_procedures(pdir)
    tags, act = situation_tags(con, now)
    sit = "Durum: " + "; ".join(TAG_TR[t] for t in sorted(tags)) + "."
    if not procs:
        return {"facts": [sit, "Onaylı prosedür kütüphanesi bulunamadı; prosedür metni yok (uydurulmamalı)."], "data": {"procedure": None}}
    q = (topic or "").lower()
    scored = []
    for p in procs:
        want = set(p.get("durumlar", []))
        s = sum(TAG_W.get(t, 1) for t in want & tags) - sum(TAG_W.get(t, 1) for t in want - tags) + sum(3 for k in p.get("anahtar", []) if k.lower() in q)
        scored.append((s, p))
    scored.sort(key=lambda x: -x[0])
    best = scored[0][1]
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(best.get("adimlar", []), 1))
    unapproved = str(best["_status"]).upper().startswith("ONAYSIZ")
    quote = f"Prosedür: “{best['baslik']}” ({best['_file']}{', ONAYSIZ ÖRNEK' if unapproved else ''}):\n{steps}"
    return {"facts": [sit, f"Duruma en uygun prosedür: “{best['baslik']}”" + (" (ONAYSIZ ÖRNEK metin)" if unapproved else "") +
                      ". Adımları sistem cevabın altına aynen ekleyecek; sen adım yazma, yalnız neden bu prosedürün uygun olduğunu söyle."],
            "quote": quote, "focus": act[0]["track_id"] if act else None,
            "data": {"procedure": best.get("id"), "title": best["baslik"], "status": best["_status"], "tags": sorted(tags), "others": [p.get("id") for _, p in scored[1:3]]}}


# ---------------------------------------------------------------- notlar (operatör isteğiyle; onay beklemez)
def read_notes(ndir):
    p = Path(ndir) / "notes.json" if ndir else None
    if not p or not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return []


def add_note(con, now, ndir, text, tid=None, focus=None, label=None):
    rows = _all(con, now)
    r, asm = resolve_track(rows, tid, focus) if (tid is not None or focus is not None or rows) else (None, None)
    if tid is not None and not r:
        return _none(asm)
    if not ndir:
        return {"facts": ["Not kaydedilemedi: koşu klasörü bilinmiyor."], "data": {}}
    notes = read_notes(ndir)
    n = {"id": f"n{len(notes) + 1}", "track_id": r["track_id"] if r else None, "label": label, "text": (text or "")[:300], "sim_ts": iso(now)[:19],
         "created_at": datetime.now().isoformat(timespec="seconds"), "by": "asistan (operatör isteği)"}
    notes.append(n)
    (Path(ndir) / "notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"facts": [f"Not kaydedildi: {('#' + str(n['track_id']) + ' için') if n['track_id'] else 'genel not'}, metin “{n['text']}”" + (f", etiket '{label}'" if label else "") +
                      ". Notlar devir raporunda görünür. Cevapta notun metnini ve hangi iz için düşüldüğünü söyle."], "focus": n["track_id"], "assumption": asm, "data": {"note": n}}


# ---------------------------------------------------------------- vardiya devri / genel özet
def shift_handover(con, now, ndir=None):
    rows = _all(con, now)
    meta = _meta(con)
    start = meta.get("sim_start") or (min(r["first_seen"] for r in rows) if rows else iso(now))
    rep = situation_report(con, now, since=datetime.fromisoformat(start))
    hl = system_health(con, now)
    facts = [f"Dönem: {hms(start)}-{hms(iso(now))} (koşunun başından şimdiye)."] + rep["facts"] + [hl["facts"][3]]
    notes = read_notes(ndir)
    if notes:
        facts.append("Operatör notları: " + "; ".join(f"{('#' + str(n['track_id'])) if n['track_id'] else 'genel'}: “{n['text']}”" for n in notes[-5:]) + ".")
    rules = []
    if ndir and (Path(ndir) / "rules.json").exists():
        try:
            rules = json.loads((Path(ndir) / "rules.json").read_text(encoding="utf-8"))
        except ValueError:
            pass
    if rules:
        cnt = {s: sum(x["state"] == s for x in rules) for s in ("pending", "approved", "rejected")}
        facts.append(f"Kural önerileri: {cnt['pending']} onay bekliyor, {cnt['approved']} onaylı, {cnt['rejected']} reddedildi.")
    return {"facts": facts, "focus": rep.get("focus"), "data": {**rep["data"], "notes": len(notes), "rules": len(rules)}}


# ---------------------------------------------------------------- liste / sayım (ikincil; eski sorgu araçları üzerinden)
def list_tracks(con, now, approach=None, sector=None, sensor=None, direction=None, status=None, sort_by=None, minutes=None, count_only=False):
    args = {k: v for k, v in (("approach", approach), ("sector", sector), ("sensor", sensor), ("direction", direction), ("status", status)) if v}
    if minutes:
        args.update({5: {"time_preset": "last_5m"}, 15: {"time_preset": "last_15m"}, 60: {"time_preset": "last_hour"}}.get(minutes) or
                    {"time_preset": "custom", "custom_minutes_ago": int(minutes)})
    name = "count_tracks" if count_only and not sort_by else "query_tracks"
    if name == "query_tracks" and sort_by:
        args.update(sort_by=sort_by, limit=1 if sort_by in ("duration", "speed", "confidence") else 5)
    res = run_tool(con, name, args, now)
    if "error" in res:
        return {"facts": ["Sorgu kurulamadı: " + "; ".join(res.get("details", []))], "data": res, "calls": [(name, args)], "raw": res}
    filt = ", ".join(f"{k}={v}" for k, v in args.items()) or "filtre yok (tüm onaylı izler)"
    if name == "count_tracks":
        return {"facts": [f"Sayım ({filt}): {res['total']} alarm/onaylı iz."], "data": res, "calls": [(name, args)], "raw": res,
                "assumption": None if minutes else "süre belirtilmedi: şu ana kadarki tüm izler sayıldı"}
    rows = {r["track_id"]: r for r in _all(con, now)}
    tr = [rows[t["track_id"]] for t in res["tracks"] if t["track_id"] in rows]
    facts = [f"Liste ({filt}): {res['total_matches']} onaylı iz eşleşti" + (f", ilk {len(tr)} tanesi:" if tr else ".")]
    facts += [track_line(r, now) for r in tr[:5]]
    return {"facts": facts, "data": res, "calls": [(name, args)], "raw": res, "focus": tr[0]["track_id"] if tr else None}


def propose_rule(con, now, name, conds):
    if not conds:
        conds = {"approach": "approaching"}
        asm = "koşul belirtilmedi: 'kameraya yaklaşan izler' kuralı önerildi"
    else:
        asm = None
    args = {"name": (name or "kural")[:60], **conds}
    res = run_tool(con, "propose_alert_rule", args, now)
    if "error" in res:
        return {"facts": ["Kural önerisi oluşturulamadı: " + "; ".join(res.get("details", []))], "data": res, "calls": [("propose_alert_rule", args)], "raw": res}
    desc = ", ".join(f"{k}={v}" for k, v in res["rule"].items() if k != "name")
    return {"facts": [f"Kural ÖNERİSİ kaydedildi ({desc}); şu ana kadar {res['matches_so_far']} iz bu kurala uyardı. "
                      "Kural operatör onayı bekliyor; asistan kural etkinleştiremez."], "data": res, "calls": [("propose_alert_rule", args)], "raw": res, "assumption": asm}


# ---------------------------------------------------------------- proaktif bildirimler (deterministik, SLM gerekmez; arayüz için)
def notices(con, now, since=None):
    """(since, now] aralığında olan biten: yeni onaylı iz, yaklaşma, uzun süren iz, sistem uyarısı. Nedenseldir (yalnız şu ana kadarki veri)."""
    rows = _all(con, now)
    chs, of = chains(rows)
    s = iso(since) if since else ""
    out = []
    for r in rows:
        tid = r["track_id"]
        if r["confirm_ts"] > s:
            ch = chs[of[tid]]
            prev = [x for x in ch if x["first_seen"] < r["first_seen"]]
            weak = is_weak(r)
            txt = f"Yeni onaylı iz #{tid} ({SENS_TR.get(r['sensor'])}, {sector_tr(r['entry_sector'])})"
            txt += f"; #{prev[-1]['track_id']} izinin devamı gibi" if prev else ""
            txt += "; kısa/düşük güvenli, olası yanlış alarm" if weak else ""
            out.append({"ts": r["confirm_ts"][:19], "kind": "new_track", "level": "bilgi" if weak or prev else "dikkat", "track_id": tid, "text": txt + ".",
                        "suggestions": sug(f"#{tid} izini anlat", "Neden alarm oldu?")})
        if r["approach"] == "approaching" and r["status"] == "active" and not is_weak(r) and r["last_seen"] > s:
            out.append({"ts": r["last_seen"][:19], "kind": "approaching", "level": "dikkat", "track_id": tid,
                        "text": f"#{tid} kameraya yaklaşıyor (görüntüde büyüyor).", "suggestions": sug(f"#{tid} izini anlat", "Ne yapmalıyım?")})
        long_at = iso(datetime.fromisoformat(r["first_seen"]) + timedelta(seconds=LONG_S))
        if r["duration_s"] >= LONG_S and s < long_at <= iso(now):
            out.append({"ts": long_at[:19], "kind": "long_track", "level": "dikkat", "track_id": tid,
                        "text": f"#{tid} {f1(LONG_S)} sn'yi geçti, hâlâ izleniyor." if r["status"] == "active" else f"#{tid} {f1(r['duration_s'])} sn izlendi.",
                        "suggestions": sug(f"#{tid} izini anlat")})
    if not since:
        for w in _warnings(_meta(con)):
            out.append({"ts": iso(now)[:19], "kind": "system", "level": "dikkat", "track_id": None, "text": w, "suggestions": sug("Sistem güvenilir mi?")})
    out.sort(key=lambda x: x["ts"])
    return out
