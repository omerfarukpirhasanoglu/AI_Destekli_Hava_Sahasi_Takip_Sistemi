"""kirpma_uret.py ve kisayol_testi.py için ortak öznitelikler (aynı ölçü, iki yerde)."""
import cv2, numpy as np

FN = ["parlaklik", "kontrast", "keskinlik", "nesne_alan", "doygunluk", "halka_B", "halka_G", "halka_R", "halka_mavilik", "halka_std", "halka_lap", "blok_izi", "gurultu"]

def feats(img):
    S = img.shape[0]; g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); c0, c1 = int(.19 * S), int(.81 * S); o0, o1 = int(.12 * S), int(.88 * S)
    cen = np.zeros((S, S), bool); cen[c0:c1, c0:c1] = True; ring = np.ones((S, S), bool); ring[o0:o1, o0:o1] = False
    med = float(np.median(g[ring])); mad = float(np.median(np.abs(g[ring] - med))) * 1.4826
    dev = np.abs(g - med) > max(8.0, 3 * mad); area = float(dev[cen].mean())
    gc = g[cen]; con = float(np.percentile(gc, 95) - np.percentile(gc, 5))
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1); mag = np.hypot(gx, gy) / 8
    reg = cv2.dilate((dev & cen).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    sh = float(np.percentile(mag[reg], 90)) / max(5.0, con) if reg.sum() > 8 else 0.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); lap = cv2.Laplacian(g, cv2.CV_32F)
    rb = img[ring].astype(np.float32).mean(0)
    strip = np.r_[g[:o0], g[o1:]]; dh = np.abs(np.diff(strip, axis=1)); bi = float(dh[:, 7::8].mean() - dh.mean()) if strip.size else 0.0   # 8 px blok izi, yalnız halka (nesne şekli karışmasın)
    return [float(g[cen].mean()), con, sh, area, float(hsv[..., 1][cen].mean()), float(rb[0]), float(rb[1]), float(rb[2]), float(rb[0] / (rb[2] + 1)),
            float(g[ring].std()), float(np.abs(lap[ring]).mean()), bi, float(np.median(np.abs(lap[ring])))]


def crop_sharp(img): return feats(img)[FN.index("keskinlik")]

def ctx_crop(img, x, y, w, h, S=96, k=1.6):
    """Kutuyu k kat bağlamla S x S kareye kırp (kenarda yansıtma ile). Üretici ve madenci aynı kadrajı kullanır."""
    s = max(w, h) * k + 8; cx, cy = x + w / 2, y + h / 2; H, W = img.shape[:2]
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2)); x1, y1 = int(x0 + s), int(y0 + s)
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad: img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT); x0 += pad; y0 += pad; x1 += pad; y1 += pad
    return cv2.resize(img[y0:y1, x0:x1], (S, S), interpolation=cv2.INTER_AREA)

def ring_gray(img):
    """Kırpmanın dış halkasının gri medyanı (0-255). Gece/gündüz ayrımı için (kirpma_uret.py ile aynı)."""
    h, w = img.shape[:2]; rw = max(2, int(0.08 * min(h, w))); r = np.zeros((h, w), bool); r[:rw, :] = r[-rw:, :] = True; r[:, :rw] = r[:, -rw:] = True
    return float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[r]))
