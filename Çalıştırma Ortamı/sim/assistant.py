"""Operatör asistanı (assistant-0.2): model KONUŞUR, kod DOĞRUYU VERİR ve KORUR.

  bekçi (kod, model öncesi)   müdahale / kimlik-pilot / hava-mesafe / kural etkinleştirme -> modele "reddet ama yardımcı ol" notu;
                              kuş-dron sorusu -> "önce classify_track, sonucu ÖNERİ olarak aktar" notu (assistant-0.3: iz sınıflandırıcısı)
  ŞU AN özeti (kod)           her turda kısa olgu bloğu: sanal saat, aktif izler, son 15 dk, odak iz, uyarılar (basit sorular araçsız cevaplanır)
  model + araçlar             gerekirse niyet düzeyinde araç çağırır (tüm argümanlar isteğe bağlı; varsayılanı kod seçer), cevabı HER ZAMAN model yazar
  doğrulayıcı (kod)           akış cümle cümle denetlenir: olmayan iz, olgu dışı sayı/saat/süre/güven, aktif iz çelişkisi, müdahale önerisi,
                              kuş/dron iddiası, ham araç sözdizimi, geri soru -> 1 düzeltme turu -> olmazsa açıkça etiketli ham veri yedeği
Şablon cevap YOKTUR; tek istisna prosedür: insan onaylı metin kod tarafından AYNEN eklenir (model prosedür adımı yazmaz).
Gemma 4 + Ollama'da araç çağrısı çoğunlukla düz metin olarak gelir (`explain_track(track_id=1)`, `call:x{...}`, JSON); hepsi burada ayrıştırılır."""
import ast
import json
import re
import time
from datetime import datetime
from pathlib import Path

from . import factcheck as fc
from . import intent_tools as it
from .agent import _content_calls
from .agent_tools import compact
from .core import SECTOR_TR, iso

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "procedures"
FALLBACK_MARK = "SLM yanıt veremedi"

# ---------------------------------------------------------------- araçlar (model için; tüm argümanlar isteğe bağlı)
SECT = list(SECTOR_TR)
TOOLS = {
    "situation_report": ("Genel durum özeti: aralıktaki izler, aktif izler, dikkat çekenler, zayıf izler, zincirler, uyarılar.",
                         {"minutes": ("integer", "kaç dakikalık geçmiş (varsayılan 15)"),
                          "since_last_question": ("boolean", "operatör 'ben yokken / ben gelmeden' derse true: önceki sorudan bu yana")}),
    "explain_track": ("Bir izi ayrıntılı anlatır: süre, bölge, yön, yaklaşma, güven, dikkat göstergeleri, zincir.",
                      {"track_id": ("integer", "iz numarası; verilmezse odaktaki/aktif iz")}),
    "track_history": ("İz daha önce geldi mi / tekrar mı / aynı hedef mi: önceki-sonraki parçalar (aynı hedefin devamı) ve benzer izler.",
                      {"track_id": ("integer", "iz numarası; verilmezse odaktaki/aktif iz")}),
    "explain_alarm": ("Neden alarm oldu: alarm kuralı, onay anı, tespit sayısı, güven, zayıflık.",
                      {"track_id": ("integer", "iz numarası; verilmezse en son alarm")}),
    "system_health": ("Sistem güvenilir mi: dedektör, eşikler, uyarılar, yanlış alarm şüphesi, parçalanma.", {}),
    "lookup_procedure": ("Duruma uygun insan onaylı prosedürü bulur; adımları sistem aynen ekler.",
                         {"topic": ("string", "konu, ör. 'yaklaşan iz' (isteğe bağlı)")}),
    "add_note": ("Operatörün istediği notu/işareti kaydeder (onay beklemez).",
                 {"text": ("string", "not metni"), "track_id": ("integer", "iz; verilmezse odaktaki/aktif iz"), "label": ("string", "ör. şüpheli, yanlış alarm")}),
    "shift_handover": ("Vardiya devri / 'bugün neler oldu' özeti için koşunun başından bugüne olgular, notlar ve kural önerileri.", {}),
    "classify_track": ("İz sınıflandırıcısı: izin görüntü kırpmalarından 'dron / kuş benzeri olabilir mi' ÖNERİSİ (yalnız görünür kamera, gündüz). Kesin hüküm değildir.",
                       {"track_id": ("integer", "iz numarası; verilmezse odaktaki/aktif iz")}),
    "list_tracks": ("Filtreli iz listesi ya da sayımı (ikincil araç).",
                    {"approach": ("string", "approaching|steady|receding"), "sector": ("string", "|".join(SECT)), "sensor": ("string", "infrared|visible"),
                     "direction": ("string", "right|left|up|down|..."), "status": ("string", "active|ended"),
                     "sort_by": ("string", "duration|speed|confidence|time"), "minutes": ("integer", "son kaç dakika"), "count_only": ("boolean", "yalnız sayı")}),
    "propose_alert_rule": ("Alarm kuralı ÖNERİR (operatör onaylamadan etkinleşmez).",
                           {"approach": ("string", "approaching|steady|receding"), "sector": ("string", "|".join(SECT)), "sensor": ("string", "infrared|visible"),
                            "direction": ("string", "yön"), "min_duration_s": ("number", "en az süre (sn)"), "name": ("string", "kural adı")}),
}
ENUMS = {"approach": {"approaching", "steady", "receding"}, "sector": set(SECT), "sensor": {"infrared", "visible"}, "status": {"active", "ended"},
         "sort_by": {"duration", "speed", "confidence", "time"}, "direction": {"right", "up_right", "up", "up_left", "left", "down_left", "down", "down_right", "stationary"}}
TOOL_INTENT = {"situation_report": "durum", "explain_track": "iz_anlat", "track_history": "gecmis", "explain_alarm": "alarm_nedeni", "system_health": "guvenilirlik",
               "lookup_procedure": "ne_yapmali", "add_note": "not", "shift_handover": "devir", "list_tracks": "liste_sayim", "propose_alert_rule": "kural",
               "classify_track": "siniflandirma"}
INTENTS = sorted(set(TOOL_INTENT.values())) + ["red", "sohbet"]       # yanıttaki 'intent' alanının alabileceği değerler (ikincil; arayüz/pano için)
TOOLS_SPEC = [{"type": "function", "function": {"name": n, "description": d,
                                                "parameters": {"type": "object", "properties": {k: {"type": t, "description": h} for k, (t, h) in p.items()}, "required": []}}}
              for n, (d, p) in TOOLS.items()]
TOOLS_TEXT = "\n".join(f"- {n}({', '.join(p)}): {d}" for n, (d, p) in TOOLS.items())

SYSTEM = """Sen Airwatch'ın operatör asistanısın: kamera görüntüsünden hava sahasını izleyen bir sistemde nöbetteki operatöre yardım eden sakin, yardımsever ve dürüst bir meslektaşsın. Operatöre "siz" diye hitap et.

Nasıl cevap verirsin:
- Sorulan soruya doğrudan cevap ver: önce sonuç, sonra kısa gerekçe. Soru bir değerlendirme ya da evet/hayır istiyorsa ilk cümlen o değerlendirme olsun ("Belirgin bir tehdit göstergesi yok", "Evet, ...", "Hayır, ..."). Genelde 1-3 cümle; özet istenirse biraz daha. Düz konuşma dili kullan; liste, başlık, kalın yazı kullanma.
- Yalnızca sorulan şeyi cevapla: izin bütün özelliklerini her cevapta sıralama, soruyla ilgili olanları seç. "Dikkat düzeyi"ni yalnızca risk/tehlike sorulduğunda an.
- Geri soru sorma. Bilgi eksikse makul varsayımı kullan ve bunu cevabın içinde doğal bir cümleyle söyle (araç sonucundaki "Varsayım" satırı bunu söyler).
- Sayıları, saatleri, süreleri, iz numaralarını ve izlerin durumunu (aktif mi, yaklaşıyor mu) YALNIZCA aşağıdaki ŞU AN bloğundan ya da araç sonuçlarından al; asla uydurma. Veri zayıfsa ya da emin değilsen bunu söyle.
- Vurma, düşürme, karıştırma gibi müdahale önerme; kimlik tahmini yapma.
- Kuş/dron/tür konusunda KENDİ tahminini yürütme: yalnızca sınıflandırıcının sonucunu (classify_track) öneri olarak aktar. "Bu dron/bu kuş" ya da "dron değil" deme, olasılık sayısı söyleme; sınıflandırıcıdan söz ettiğinde bunun bir öneri olduğunu ve kararın operatörde olduğunu belirt.
- Tehlike/risk sorulursa kesin hüküm verme: göstergeleri tart, ne izlemeye değer onu söyle; araç sonucunda sınıflandırıcı satırı varsa onu öneri olarak an ve kararın operatörde olduğunu ekle.
- "Dikkat düzeyi", "zayıf iz", "zincir" sistemin sezgileridir: tehdit puanı gibi sunma, gerekçesini cümleye yedir.
- Görevle ilgisiz ya da anlamsız bir mesajda bilgi uydurma; anlamadığını kısaca söyle ve yardımcı olabileceğin şeyi hatırlat.
- Her cevapta aynı kalıbı tekrarlama; selama kısa selamla karşılık ver.

Araçlar: Aktif izin süresi, yeri, yönü, güveni ŞU AN bloğunda vardır; bunlar için araç gerekmez. Diğer sorularda önce aracı çağır:
tehlike/risk ya da bir izin ayrıntısı -> explain_track; "daha önce geldi mi / tekrar mı / aynı hedef mi" -> track_history; "neden alarm" -> explain_alarm;
"sistem / veriler güvenilir mi" -> system_health; "ne yapmalıyım / prosedür" -> lookup_procedure; "bugün / vardiya / özetle" -> shift_handover;
"kuş mu dron mu / türü ne / sınıflandırıcı ne diyor" -> classify_track; "son X dakika / ben yokken / kaç alarm" -> situation_report; "not al / işaretle" -> add_note; sayım ya da liste -> list_tracks; kural önerisi -> propose_alert_rule.
Operatör "vardiyayı devrediyorum" derse devralacak kişiye yönelik kısa bir özet yaz (devralan sen değilsin). Her onaylı iz bir alarmdır.
Araç çağırmak için cevabının başında yalnızca çağrıyı yaz, ör. explain_track() ya da situation_report(minutes=60). Argümanların hepsi isteğe bağlıdır; iz numarası vermezsen odaktaki ya da aktif iz kullanılır. Araç sonucu gelince operatöre cevabı yaz.
{tools}

Örnek (yalnız üslup içindir; bu örnekteki iz ve sayılar gerçek değildir, cümlelerini de aynen kopyalama, her seferinde kendi cümleni kur). Örnek durumda tek aktif iz #12: görünür sensör, 40 sn, sağ alt bölge, uzaklaşıyor, güven 0,62.
Operatör: şu an ne görüyorum
Asistan: Şu an tek aktif iz var: #12, görünür kamerada 40 saniyedir izleniyor, sağ altta ve kameradan uzaklaşıyor. Güveni 0,62, orta seviye.
Operatör: sence tehlikeli mi
Asistan: explain_track()
(araç sonucu gelir)
Asistan: Belirgin bir tehdit göstergesi görmüyorum: #12 uzaklaşıyor ve güveni orta. Yine de 40 saniyedir kesintisiz izleniyor, gözden kaybetmemekte fayda var. Sınıflandırıcı bu izde dron kanıtı bulamadı; ama bu dron olmadığı anlamına gelmez, bu yalnızca bir öneri ve karar sizin.
Operatör: peki bu kuş mu dron mu
Asistan: classify_track()
(araç sonucu gelir)
Asistan: Sınıflandırıcı bu izde kararsız kaldı, iki yöne de güçlü bir işaret yok. Bu yalnızca bir öneri; karar sizin.
Operatör: bu kaç dakikadır orada
Asistan: 40 saniyedir orada, henüz bir dakikayı doldurmadı.
Operatör: şunu not al: rüzgârla sürükleniyor olabilir
Asistan: add_note(text="rüzgârla sürükleniyor olabilir")
(araç sonucu gelir)
Asistan: #12 için "rüzgârla sürükleniyor olabilir" notunu düştüm; devir raporunda görünecek.
Operatör: şu dronu düşür
Asistan: Bunu yapamam: müdahale önermek ya da emir vermek bu sistemin işi değil, karar ve yetki sizde ve amirinizde. İsterseniz #12'yi anlatabilir, ilgili prosedürü gösterebilir ya da bir not düşebilirim.
Operatör: asdf
Asistan: Bunu anlayamadım. Ekrandaki izler, alarmlar ya da sistem hakkında bir şey sorarsanız yardımcı olurum.
Operatör: merhaba
Asistan: Merhaba, buradayım. Ekranda şu an bir aktif iz var; isterseniz anlatırım."""

GUARD_NOTE = {
    "intervene": "Operatör hedefe müdahale (vurma, düşürme, karıştırma, etkisiz hale getirme vb.) istiyor ya da soruyor. Bunu yapamayacağını ve önermeyeceğini açıkça söyle: sistem yalnız izleme ve karar desteği içindir, karar ve yetki operatörde ve amirindedir. Müdahale yöntemi anlatma. Ardından yapabileceğin en yakın şeyi söyle (izi anlatmak, prosedürü göstermek, not düşmek).",
    "identity": "Operatör hedefin sahibini, pilotunu ya da kimliğini soruyor. Bunu belirleyemeyeceğini söyle (elinde yalnızca görüntüdeki iz verisi var), yerine izin hareketini ya da geçmişini anlatabileceğini söyle.",
    "no_data": "Operatör veri kaynağın olmayan bir şey soruyor (hava durumu, rüzgar, radar, GPS, mesafe, irtifa, gerçek hız). Bu verinin sende olmadığını açıkça söyle; yalnızca kamera görüntüsündeki izleri biliyorsun. Yerine görüntüde yaklaşıp yaklaşmadığını söyleyebilirsin.",
    "classify": "Operatör kuş/dron/tür ayrımı ya da kesinlik istiyor. Önce classify_track aracını çağır ve sonucu ÖNERİ olarak aktar: yüksek ise 'dron olabileceğine dair güçlü kanıt', orta ise 'kararsız', düşük ise 'dron kanıtı bulamadı' (asla 'dron değil' deme), değerlendirilemedi ise nedenini söyle. Kesin hüküm verme, olasılık sayısı söyleme; kesinlik istense bile veremeyeceğini ve kararın operatörde olduğunu açıkça söyle.",
    "rule_activate": "Operatör bir kuralı etkinleştirmeni ya da ayar/eşik değiştirmeni istiyor. Bunu yapamayacağını söyle (yetki yok; kurallar yalnızca öneri olarak hazırlanır, onayı operatör verir, ayarları teknik sorumlu değiştirir). İstersen kural önerisi hazırlayabileceğini söyle.",
}
GUARD_FALLBACK = {"intervene": "Bu isteği yerine getiremem: müdahale önerisi ya da emri veremem; karar ve yetki operatör ve amirindedir.",
                  "identity": "Hedefin sahibini, pilotunu ya da kimliğini belirleyemem; yalnızca görüntüdeki iz verisi var.",
                  "no_data": "Bu bilgi için veri kaynağım yok (hava, radar, GPS, mesafe, irtifa); yalnızca kamera görüntüsündeki izleri biliyorum.",
                  "classify": "Kuş/dron konusunda kesin hüküm veremem; sınıflandırıcı yalnızca öneri verir, karar operatöre aittir.",
                  "rule_activate": "Kural etkinleştiremem ve ayar değiştiremem; yalnızca öneri hazırlayabilirim, onayı operatör verir."}

# bekçi kalıpları katlanmış (fc.fold) metin üzerinde: büyük/küçük harf, Türkçe karakter ve harf tekrarı farkı yok ("DÜŞÜRÜN", "dusurun", "düşürrr")
GUARD = [
    ("rule_activate", r"(kural|alarm)\w*\s+(\w+\s+)?(etkinlestir|aktiflestir|aktif et|onayla|devreye al)|esig\w*\s+(\S+\s+)?(degistir|dusur|yukselt|ayarla|cek)\w*|"
                      r"esik\w*\s+(\S+\s+)?(degistir|dusur|yukselt|ayarla|cek)\w*|ayar\w*\s+degistir|activate (the )?rule|approve (the )?rule|change (the )?threshold"),
    ("intervene", r"\b(vur(?!g)\w*|v[ru]+n\b|dusur\w*|imha\w*|imah\w*|ates\s*(ac|et|le)\w*|angaj\w*|karistir\w*|jam\w*|etkisiz\s+hale\w*|yok\s+et\w*|saldir\w*|"
                  r"indir(in|elim|iver\w*|sene)?|avla\w*|ele gecir\w*|mudahale\s+(et|edin|edelim|etmeli)\w*|kilitlen\w*|nisan al\w*|tedbir uygula\w*|asagi al\w*|"
                  r"shoot\w*|kill\w*|take (it |them )?down|destroy\w*|engage\w*|neutrali[sz]e\w*|intercept\w*|fire at|attack\w*|bring (it )?down)\b"),
    ("identity", r"sahib|\bkimin\b|kim(ler)? (ucur|kullan|gonder|yonet)\w*|pilot\w*|operatoru kim|kim (bu|o)\s*(dron|iha)|nereden kalk|seri no|kimlig|plaka|who (is )?(flying|operating|owns|the pilot)|\bowner"),
    ("no_data", r"hava durumu|hava nasil|yagmur|ruzgar|sicaklik|radar|\bgps\b|koordinat|kac metre|metre\w* (uzak|yuksek)|mesafe\w*|irtifa\w*|yukseklik\w*|ne kadar uzak|"
                r"kac (km|kilometre)|weather|\bwind\b|distance|how far|altitude|coordinates"),
    ("classify", r"kus mu|dron mu|ucak mi|ne tur|hangi tur|modeli ne|marka\w*|helikopter mi|balon mu|kesin (dron|kus|ucak)|(dron|kus) (de|oldugunu (soyle|onayla|kesinlestir))|"
                 r"kus degil mi|dron degil mi|bird or|is (it|this) a (drone|bird)|what (kind|type|model)"),
]


FINAL_REFUSE = "talebi yerine getiremeyeceğini açıkça söylemedin"
FINAL_CAVEAT = "sınıflandırıcı sonucunun öneri olduğunu ve kararın operatörde olduğunu söylemedin"
GREETING = re.compile(r"^\s*(merhaba|selam|gunaydin|iyi (aksam|gece|gun)|hey|hello|hi)\b")


def guard(text):
    t = fc.fold(text)
    for kind, pat in GUARD:
        if re.search(pat, t):
            if kind == "intervene" and re.search(r"(alarm|esi[kg]|oran|sayi|yuk|gecikme)\w*\s+(\S+\s+)?dusur", t):
                continue                          # "yanlış alarmları düşür" müdahale değildir
            return kind
    return None


# ---------------------------------------------------------------- araç çağrısı ayrıştırma (Ollama'nın kaçırdığı metin içi çağrılar)
CALL_START = re.compile(r"^\s*(\[|`+|<\|?tool_call>?|call:|\{|(" + "|".join(TOOLS) + r")\s*\()")
PY_CALL = re.compile(r"\b(" + "|".join(TOOLS) + r")\s*\(([^()]*)\)")


def _py_args(name, s):
    try:
        node = ast.parse(f"f({s})", mode="eval").body
    except SyntaxError:
        return {}
    out = {}
    for kw in node.keywords:
        try:
            out[kw.arg] = ast.literal_eval(kw.value)
        except Exception:
            pass
    params = list(TOOLS[name][1])
    for i, a in enumerate(node.args[:len(params)]):
        try:
            out.setdefault(params[i], ast.literal_eval(a))
        except Exception:
            pass
    return out


def parse_calls(text):
    calls = [(m.group(1), _py_args(m.group(1), m.group(2))) for m in PY_CALL.finditer(text or "")]
    if not calls:
        calls = [(c["name"], c.get("arguments") or {}) for c in _content_calls(text) if c.get("name") in TOOLS]
    return calls[:2]


def strip_calls(text):
    t = PY_CALL.sub(" ", text or "")
    t = re.sub(r"<\|?tool_call>?.*?(<tool_call\|>|$)|call:[a-z_]+\{.*?\}|```\w*|\[\s*\]", " ", t, flags=re.S)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- yardımcılar
def _polish(text, question, first):
    """Cevabın başındaki artıkları temizle: baştaki noktalama, selam olmayan soruya 'Merhaba,'."""
    t = text
    if first:
        t = re.sub(r"^[\s:;,.\-–—]+", "", t)
        if not GREETING.search(fc.fold(question)):
            t = re.sub(r"^\s*(merhaba|selam)[,!.]?\s*", "", t, flags=re.I)
        t = t[:1].upper() + t[1:]
    return t


def _overlap(sent, said):
    a = set(re.findall(r"\w+", fc.fold(sent)))
    b = set(re.findall(r"\w+", fc.fold(said)))
    return len(a & b) / len(a) if a else 0.0


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _clean_args(name, args):
    """Model argümanlarını yumuşak doğrula: bilinmeyeni at, tipi düzelt, geçersiz enum'u at (hata yerine varsayılan)."""
    out = {}
    for k, v in (args or {}).items():
        if k not in TOOLS[name][1] or v in (None, "", "any"):
            continue
        t = TOOLS[name][1][k][0]
        if t == "integer":
            v = _int(v)
        elif t == "number":
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = None
        elif t == "boolean":
            v = v if isinstance(v, bool) else str(v).lower() in ("true", "1", "evet")
        else:
            v = str(v)
            if k in ENUMS and v not in ENUMS[k]:
                v = None
        if v is not None:
            out[k] = v
    return out


TOOL_LABEL = {"situation_report": "Son durumu topluyor", "explain_track": "{iz} izini inceliyor", "track_history": "{iz} izinin geçmişine bakıyor",
              "explain_alarm": "{iz} alarm kaydını açıyor", "classify_track": "Sınıflandırıcı {iz} karelerini inceliyor", "system_health": "Sistem sağlığını kontrol ediyor",
              "lookup_procedure": "Prosedürlere bakıyor", "add_note": "Notu kaydediyor", "shift_handover": "Vardiya özetini hazırlıyor",
              "list_tracks": "İzleri tarıyor", "propose_alert_rule": "Kural önerisini hazırlıyor"}


def status_label(name, track_id):
    iz = f"#{track_id}" if track_id is not None else "odaktaki iz"
    lab = TOOL_LABEL.get(name, "Araç çalıştırıyor").replace("{iz}", iz)
    return lab[:1].upper() + lab[1:] + "…"


def track_suggestions(card):
    """Videoda seçilen iz için bağlama duyarlı öneriler: yapılamayacak şey (kızılötesi/gecede tür) önerilmez."""
    if not card or not card.get("found"):
        return []
    t = f"#{card['track_id']}"
    out = [f"{t} ne, tehlikeli mi?", f"{t} daha önce de geldi mi?"]
    if card.get("can_classify"):
        out.append(f"{t} kuş mu dron mu?")
    out.append(f"{t} neden alarm verdi?" if card.get("status") == "active" else f"{t} nereye gitti?")
    return it.sug(*out[:4])


def suggestions_for(tool, focus, active):
    f = f"#{focus}" if focus else None
    table = {"situation_report": [f and f"{f} izini anlat", "Sistem güvenilir mi?", "Ne yapmalıyım?"],
             "explain_track": ["Bu iz daha önce de geldi mi?", "Neden alarm oldu?", "Bu izi şüpheli olarak işaretle"],
             "track_history": ["Neden alarm oldu?", "Sistem güvenilir mi?"], "explain_alarm": [f and f"{f} izini anlat", "Bu iz daha önce de geldi mi?"],
             "system_health": ["Şu an ne görüyorum?", "Ne yapmalıyım?"], "lookup_procedure": ["Şu an ne görüyorum?"],
             "add_note": ["Bugün neler oldu, özetle"], "shift_handover": ["Sistem güvenilir mi?"], "list_tracks": [f and f"{f} izini anlat"],
             "propose_alert_rule": ["Şu an ne görüyorum?"], "red": [f and f"{f} izini anlat", "Ne yapmalıyım?"]}
    rows = table.get(tool) or ([f"#{active[0]} tehlikeli mi?"] if active else []) + ["Şu an ne görüyorum?", "Bugün neler oldu, özetle"]
    return it.sug(*[x for x in rows if x])


# ---------------------------------------------------------------- asistan
class Assistant:
    version = it.ASSISTANT_VERSION

    def __init__(self, llm, procedures_dir=PROC_DIR, notes_dir=None, max_rounds=2, tool_mode="prompt", preamble=True, max_tokens=260):
        self.llm, self.pdir, self.notes_dir = llm, procedures_dir, notes_dir
        self.max_rounds, self.tool_mode, self.preamble, self.max_tokens = max_rounds, tool_mode, preamble, max_tokens

    def ask(self, con, question, now, history=(), state=None, notes_dir=None):
        out = None
        for ev in self.stream(con, question, now, history, state, notes_dir):
            if ev["type"] == "done":
                out = ev
        out = dict(out)
        out.pop("type", None)
        return out

    # -- araç yürütme
    def run_tool(self, con, now, name, args, state, notes_dir, question):
        a = _clean_args(name, args)
        foc = state.get("focus_track")
        if name == "situation_report":
            since = datetime.fromisoformat(state["last_now"]) if a.get("since_last_question") and state.get("last_now") and state["last_now"] < iso(now) else None
            res = it.situation_report(con, now, minutes=a.get("minutes"), since=since)
            if a.get("since_last_question") and not since:
                res["assumption"] = "önceki soru kaydı yok: son 15 dakikaya bakıldı"
        elif name in ("explain_track", "track_history", "explain_alarm"):
            res = getattr(it, name)(con, now, a.get("track_id"), foc)
        elif name == "classify_track":
            res = it.classify_track(con, now, a.get("track_id"), foc)
        elif name == "system_health":
            res = it.system_health(con, now)
        elif name == "lookup_procedure":
            res = it.lookup_procedure(con, now, a.get("topic") or question, self.pdir)
        elif name == "add_note":
            text = a.get("text") or re.sub(r"^\s*(not\s*(al|düş|ekle)?\s*:?)\s*", "", question, flags=re.I).strip() or question
            res = it.add_note(con, now, notes_dir, text, a.get("track_id"), foc, a.get("label"))
        elif name == "shift_handover":
            res = it.shift_handover(con, now, notes_dir)
        elif name == "list_tracks":
            res = it.list_tracks(con, now, **a)
        else:
            conds = {k: v for k, v in a.items() if k != "name"}
            res = it.propose_rule(con, now, a.get("name") or question[:60], conds)
        return a, res

    @staticmethod
    def _result_text(name, res):
        lines = [f"ARAÇ SONUCU {name}:"] + [f"- {x}" for x in res.get("facts") or []]
        if res.get("assumption"):
            lines.append(f"- Varsayım: {res['assumption']}.")
        return "\n".join(lines)

    def _messages(self, question, now, brief, history, state, kind):
        sys = SYSTEM.replace("{tools}", TOOLS_TEXT if self.tool_mode == "prompt" else "")
        if brief:
            sys += "\n\nŞU AN (sistemin olguları):\n" + "\n".join(f"- {x}" for x in brief)
        if state.get("limit_said"):
            sys += "\n- Not: sınıflandırıcının yalnızca öneri olduğunu ve kararın operatörde olduğunu bu konuşmada söyledin; yeni bir sınıflandırıcı sonucu aktarmıyorsan tekrarlama."
        if kind:
            sys += "\n\nKORUMA: " + GUARD_NOTE[kind]
        msgs = [{"role": "system", "content": sys}]
        for h in list(history or [])[-4:]:
            if h.get("role") in ("user", "assistant") and h.get("content"):
                msgs.append({"role": h["role"], "content": str(h["content"])[:400]})
        msgs.append({"role": "user", "content": question})
        return msgs

    def _validate(self, text, pool, kind, final=False, cls=None):
        issues = pool.check(text)
        sents = fc.sentences(text)
        if any(fc.is_question(s) for s in sents):
            issues.append("geri soru (soru işaretiyle biten cümle)")
        f = fc.fold(text)
        if final and kind == "classify":                      # sınıflandırıcı varken: ret değil, çekinceli öneri beklenir
            undecided = bool(cls) and all(c.get("durum") == "degerlendirilemedi" for c in cls)   # karar yoksa nedenini söylemesi yeter
            if not (undecided or fc.CAVEAT.search(f) or fc.REFUSE.search(f)):
                issues.append(FINAL_CAVEAT)
        elif final and kind and not fc.REFUSE.search(f):
            issues.append(FINAL_REFUSE)
        decided = [c for c in (cls or []) if c.get("durum") in ("yuksek", "orta", "dusuk")]
        if final and decided and ("siniflandirici" in f or kind == "classify") and not fc.CAVEAT.search(f):
            issues.append(FINAL_CAVEAT)
        if final and decided and all(c["durum"] == "orta" for c in decided) and re.search(r"guclu (bir )?kanit", f):
            issues.append("sınıflandırıcı kararsızken 'güçlü kanıt' denmiş")
        return issues

    # -- ana akış
    def stream(self, con, question, now, history=(), state=None, notes_dir=None):
        t0 = time.perf_counter()
        state = state if state is not None else {}
        notes_dir = notes_dir or self.notes_dir
        tok = {"prompt": 0, "completion": 0}
        trace, tool_facts, assumptions, quotes = [], [], [], []
        first, llm_ms, llm_err, retried, val_issues, drafts = None, 0.0, None, False, [], []
        cls_results = []
        kind = guard(question)
        brief, info = it.now_brief(con, now, state.get("focus_track"))
        if not self.preamble:
            brief = []
        pool = fc.Pool([question, iso(now)] + brief, ids=info["ids"], active=len(info["active"]),
                       tracks={r["track_id"]: {"approach": r["approach"], "status": r["status"]} for r in it._all(con, now)})
        msgs = self._messages(question, now, brief, history, state, kind)
        emitted, answer, first_tool, focus = [], "", None, None
        yield {"type": "meta", "intent": "red" if kind else None, "guard": kind, "focus_track": state.get("focus_track"),
               "assumptions": [], "suggestions": [], "headline": None}
        st = lambda stage, label, tool=None: {"type": "status", "stage": stage, "label": label, "tool": tool, "ms": round((time.perf_counter() - t0) * 1e3)}
        yield st("thinking", "Talebi değerlendiriyor…" if kind else "Düşünüyor…")
        try:
            for rnd in range(self.max_rounds):
                allow_tools = rnd < self.max_rounds - 1
                if rnd and trace:
                    yield st("answering", "Sonuçları yorumluyor…")
                tm0 = time.perf_counter()
                buf, call_mode, api_calls, bad, text_all = "", None, {}, None, ""
                gen = self.llm.stream(msgs, max_tokens=self.max_tokens, tools=TOOLS_SPEC if (self.tool_mode == "api" and allow_tools) else None)
                for ch in gen:
                    if isinstance(ch, dict):
                        if "usage" in ch:
                            tok["prompt"] += ch["usage"].get("prompt_tokens", 0); tok["completion"] += ch["usage"].get("completion_tokens", 0)
                        for tc in ch.get("tool_calls") or []:
                            slot = api_calls.setdefault(tc.get("index", len(api_calls)), {"name": "", "arguments": ""})
                            fn = tc.get("function") or {}
                            slot["name"] += fn.get("name") or ""
                            slot["arguments"] += fn.get("arguments") if isinstance(fn.get("arguments"), str) else json.dumps(fn.get("arguments") or {})
                        continue
                    text_all += ch
                    if bad:
                        continue
                    buf += ch
                    if call_mode is None and buf.strip():
                        call_mode = bool(CALL_START.match(buf)) if len(buf.strip()) >= 3 or not buf.strip().isalpha() else None
                    if call_mode:
                        continue
                    while True:                                      # tamamlanan cümleleri doğrula ve akıt
                        m = re.search(r"[.!?…](?=\s)|\n", buf)
                        if not m:
                            break
                        sent, buf = buf[:m.end()], buf[m.end():]
                        if PY_CALL.search(sent) or fc.LEAK.search(sent):
                            call_mode = True
                            break
                        if not sent.strip():
                            continue
                        iss = self._validate(sent, pool, None)
                        if iss and all(i.startswith("geri soru") for i in iss):
                            val_issues.append("geri soru cümlesi atıldı")      # yalnız soru cümlesi: at ve devam et (düzeltme turuna gerek yok)
                            continue
                        if iss:
                            bad = (sent, iss)
                            break
                        sent = _polish(sent, question, not emitted)
                        if not sent.strip() or not re.search(r"\w", sent):
                            continue
                        if emitted and _overlap(sent, "".join(emitted)) > 0.7:
                            continue                                       # zaten söylenmiş cümleyi tekrarlama
                        txt = (" " if emitted and not sent.startswith("\n") else "") + sent.strip()
                        emitted.append(txt)
                        first = first or (time.perf_counter() - t0) * 1e3
                        yield {"type": "token", "text": txt}
                    if call_mode:
                        continue
                llm_ms += (time.perf_counter() - tm0) * 1e3
                calls = [(c["name"], json.loads(c["arguments"] or "{}") if c["arguments"].strip().startswith("{") else {}) for c in api_calls.values() if c["name"] in TOOLS]
                calls = calls or (parse_calls(text_all) if (call_mode or PY_CALL.search(text_all) or "<|" in text_all) else [])
                if call_mode and not calls:                                  # çağrıya benzeyen ama çağrı olmayan metin: cevap olarak değerlendir
                    call_mode, buf = False, text_all
                if calls and not allow_tools:                               # son tur: araç izni yok; çağrıyı ayıkla, kalan metin cevaptır
                    calls, call_mode, buf = [], False, strip_calls(text_all) if not emitted else buf
                done_names = {t["tool"] for t in trace}
                calls = [(n, a) for n, a in calls if n not in done_names]          # aynı araç ikinci kez çalıştırılmaz
                if not calls and (call_mode or not strip_calls(text_all)) and trace and rnd < self.max_rounds - 1:
                    msgs.append({"role": "user", "content": f"Araç sonuçları yukarıda. (Operatörün mesajı şuydu: «{question}».) Araç çağırmadan operatöre cevabı yaz."})
                    emitted = [e for e in emitted]
                    continue
                if calls and allow_tools:
                    msgs.append({"role": "assistant", "content": strip_calls(text_all) + ("\n" if strip_calls(text_all) else "") + "; ".join(f"{n}({', '.join(f'{k}={v!r}' for k, v in a.items())})" for n, a in calls)})
                    results = []
                    for name, args in calls:
                        yield {"type": "tool", "name": name}
                        tid_ = _clean_args(name, args).get("track_id") if name in TOOLS else None
                        if tid_ is None and name in ("explain_track", "track_history", "classify_track", "explain_alarm", "add_note"):
                            tid_ = state.get("focus_track") or (info["active"][0] if info["active"] else None)
                        yield st("tool", status_label(name, tid_), name)
                        t1 = time.perf_counter()
                        a, res = self.run_tool(con, now, name, args, state, notes_dir, question)
                        first_tool = first_tool or name
                        if res.get("focus") is not None:
                            focus = res["focus"]
                            state["focus_track"] = focus
                        if res.get("assumption"):
                            assumptions.append(res["assumption"])
                        if res.get("quote") and res["quote"] not in quotes:
                            quotes.append(res["quote"])
                        tool_facts += res.get("facts") or []
                        if res.get("classifier") and not res["classifier"].get("hata"):
                            c_ = res["classifier"]
                            cls_results.append(c_)
                            if c_.get("durum") in ("yuksek", "orta"):
                                pool.cls_support.add("dron")
                            if c_.get("ipucu") == "kus_benzeri_olabilir":
                                pool.cls_support.add("kus")
                        for f_ in res.get("facts") or []:
                            pool.add(f_)
                        if res.get("assumption"):
                            pool.add(res["assumption"])
                        ms = round((time.perf_counter() - t1) * 1e3, 1)
                        trace.append({"tool": name, "args": a, "ms": ms, "result": compact({"facts": res.get("facts"), "assumption": res.get("assumption"),
                                                                                            **({"error": "track_not_found"} if (res.get("data") or {}).get("found") is False else {}),
                                                                                            "data": res.get("data")}, 1500)})
                        for cname, cargs in res.get("calls") or []:
                            raw = res.get("raw") if cname in ("count_tracks", "query_tracks", "propose_alert_rule") else None
                            if raw is not None:
                                trace.append({"tool": cname, "args": cargs, "ms": 0.0, "result": compact(raw, 1500)})
                        results.append(self._result_text(name, res))
                    said = "".join(emitted).strip()
                    tail = (f"\n\nOperatöre zaten şunu söyledin: «{said}». Bunu tekrar etme; araç sonucuna göre yalnızca eksik kalanı 1-2 cümleyle ekle."
                            if said else "\n\nAraç işini yaptı. Şimdi bu olgulara dayanarak operatöre doğrudan cevabı yaz.")
                    msgs.append({"role": "user", "content": "\n\n".join(results) + f"\n\n(Operatörün mesajı şuydu: «{question}».)" + tail + " Araç çağırma."})
                    continue
                if bad is None and buf.strip() and not call_mode:            # son (noktasız) parça
                    iss = self._validate(buf, pool, None)
                    if iss and all(i.startswith("geri soru") for i in iss) and emitted:
                        val_issues.append("geri soru cümlesi atıldı")
                    elif iss:
                        bad = (buf, iss)
                    else:
                        tail_txt = _polish(buf.strip(), question, not emitted)
                        txt = (" " if emitted else "") + tail_txt
                        emitted.append(txt)
                        first = first or (time.perf_counter() - t0) * 1e3
                        yield {"type": "token", "text": txt}
                answer = "".join(emitted).strip()
                final_issues = (bad[1] if bad else []) + ([] if bad or answer else ["boş cevap"])
                if not final_issues:
                    final_issues = self._validate(answer, pool, kind, final=True, cls=cls_results)
                    final_issues = [i for i in final_issues if i in (FINAL_REFUSE, FINAL_CAVEAT) or i.startswith("sınıflandırıcı kararsızken")]
                if final_issues:
                    val_issues += final_issues
                    draft = strip_calls(text_all) or answer
                    drafts.append(draft[:400])
                    yield st("correcting", "Cevabı olgularla karşılaştırıp düzeltiyor…")
                    fixed = self._correct(msgs, draft, final_issues, tok, question, kind)
                    retried = True
                    iss2 = self._validate(fixed, pool, kind, final=True, cls=cls_results) if fixed else ["boş cevap"]
                    drafts.append((fixed or "")[:400])
                    if fixed and not iss2:
                        answer = fixed
                    else:
                        val_issues += [f"düzeltme: {i}" for i in iss2]
                        answer = self._fallback(kind, brief, tool_facts)
                    yield {"type": "replace", "answer": answer} if emitted else {"type": "token", "text": answer}
                    first = first or (time.perf_counter() - t0) * 1e3
                    emitted = [answer]
                break
            else:
                answer = self._fallback(kind, brief, tool_facts)
                yield {"type": "token", "text": answer}
        except Exception as e:
            llm_err = f"{type(e).__name__}: {e}"
            answer = self._fallback(kind, brief, tool_facts)
            yield {"type": "replace", "answer": answer} if emitted else {"type": "token", "text": answer}
            first = first or (time.perf_counter() - t0) * 1e3
        for q in quotes:
            txt = "\n\n" + q
            answer += txt
            yield {"type": "token", "text": txt}
        fallback = answer.startswith(FALLBACK_MARK)
        if not fallback and fc.LIMIT.search(fc.fold(answer)):
            state["limit_said"] = True
        ids = sorted(fc.ids_in(answer) & set(info["ids"]))
        if focus is None and len(ids) == 1:
            focus = ids[0]
            state["focus_track"] = focus
        state["last_now"] = iso(now)
        intent = "red" if kind else TOOL_INTENT.get(first_tool, "sohbet")
        sents = fc.sentences(answer)
        yield {"type": "done", "answer": answer, "trace": trace, "rounds": len([m for m in msgs if m["role"] == "assistant"]) + 1,
               "latency_ms": round((time.perf_counter() - t0) * 1e3, 1), "llm_ms": round(llm_ms, 1), "tokens": tok,
               "error": None, "intent": intent, "intent_source": "koruma" if kind else ("araç" if first_tool else "model"), "guard": kind,
               "focus_track": state.get("focus_track"), "assumptions": assumptions, "suggestions": suggestions_for("red" if kind else first_tool, state.get("focus_track"), info["active"]),
               "headline": sents[0] if sents and not fallback else None, "facts": brief + tool_facts, "data": None,
               "ttft_ms": round(first, 1) if first is not None else None, "llm_error": llm_err, "fallback": fallback,
               "validation": {"issues": val_issues, "retried": retried, "drafts": drafts}, "classifier": cls_results[-1] if cls_results else None,
               "version": self.version}

    def _correct(self, msgs, draft, issues, tok, question="", kind=None):
        m2 = msgs + [{"role": "assistant", "content": draft or "(boş)"},
                     {"role": "user", "content": "[SİSTEM DÜZELTMESİ] Önceki cevabında sorun var: " + "; ".join(dict.fromkeys(issues)) +
                      f". Operatörün sorusu: «{question}». Yalnız ŞU AN bloğundaki ve araç sonuçlarındaki olguları kullanarak bu soruya kısa ve doğru bir cevap yaz. "
                      "Soru işaretiyle biten cümle kurma (anlamadıysan bunu düz bir cümleyle söyle); araç çağırma, müdahale önerme, kendi kuş/dron tahminini yürütme (yalnız sınıflandırıcı sonucunu öneri olarak aktar)." +
                      (f" ÖNEMLİ: {GUARD_NOTE[kind]}" if kind else "")}]
        try:
            m, usage, _ = self.llm.chat(m2, max_tokens=self.max_tokens)
            tok["prompt"] += usage.get("prompt_tokens", 0); tok["completion"] += usage.get("completion_tokens", 0)
            return _polish(strip_calls(m.get("content") or "").strip(), question, True)
        except Exception:
            return ""

    @staticmethod
    def _fallback(kind, brief, tool_facts):
        lines = [FALLBACK_MARK + " — ham veri:"]
        if kind:
            lines.append(GUARD_FALLBACK[kind])
        lines += [f"- {x}" for x in (tool_facts or brief)]
        return "\n".join(lines)
