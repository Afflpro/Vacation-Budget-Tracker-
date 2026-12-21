"""
Hybrid Leaf Feature Fusion Engine v2 for Agri-Predictor Pro.
Combines:
  1) 960-d deep visual embeddings from frozen MobileNetV3-Large (ImageNet pretrained)
  2) 42-d deterministic agronomic colorimetric & lesion texture features
     (GLI, VARI, ExG, NGRDI, HSV stress masks, color moments, edge & margin-scorch texture)
"""
import numpy as np
from PIL import Image, ImageOps

_BACKBONE = None
_PREPROCESS = None
_HAS_TORCH = False


def _load_backbone():
    global _BACKBONE, _PREPROCESS, _HAS_TORCH
    if _BACKBONE is not None:
        return _BACKBONE, _PREPROCESS, _HAS_TORCH
    try:
        import torch
        from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights

        weights = MobileNet_V3_Large_Weights.DEFAULT
        model = mobilenet_v3_large(weights=weights)
        model.eval()
        _BACKBONE = model
        _PREPROCESS = weights.transforms()
        _HAS_TORCH = True
    except Exception:
        _BACKBONE = False
        _PREPROCESS = None
        _HAS_TORCH = False
    return _BACKBONE, _PREPROCESS, _HAS_TORCH


def _rgb_to_hsv_np(rgb: np.ndarray):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-5
    rm = mask & (cmax == r)
    gm = mask & (cmax == g)
    bm = mask & (cmax == b)
    h[rm] = 60.0 * (((g[rm] - b[rm]) / delta[rm]) % 6.0)
    h[gm] = 60.0 * (((b[gm] - r[gm]) / delta[gm]) + 2.0)
    h[bm] = 60.0 * (((r[bm] - g[bm]) / delta[bm]) + 4.0)
    h = np.mod(h, 360.0)

    s = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0)
    return h, s, cmax


def extract_agronomic_features(pil_img: Image.Image) -> tuple[np.ndarray, dict]:
    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    w, h = img.size
    mx, my = int(w * 0.10), int(h * 0.10)
    roi = img.crop((mx, my, max(mx + 8, w - mx), max(my + 8, h - my))).resize((160, 160), Image.Resampling.BILINEAR)
    arr = np.asarray(roi, dtype=np.float32) / 255.0

    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    H, S, V = _rgb_to_hsv_np(arr)

    eps = 1e-5
    sum_rgb = R + G + B + eps
    rn, gn, bn = R / sum_rgb, G / sum_rgb, B / sum_rgb

    gli = (2.0 * G - R - B) / (2.0 * G + R + B + eps)
    vari = np.clip((G - R) / (G + R - B + eps), -1.0, 1.0)
    exg = 2.0 * gn - rn - bn
    ngrdi = (G - R) / (G + R + eps)

    m_green = (H >= 65) & (H <= 165) & (S >= 0.16) & (V >= 0.12)
    m_yellow = (H >= 38) & (H < 65) & (S >= 0.22) & (V >= 0.22)
    m_rust = (H >= 15) & (H < 38) & (S >= 0.35) & (V >= 0.20)
    m_purple = ((H >= 285) | (H <= 12)) & (S >= 0.18) & (V >= 0.10) & (V <= 0.65) & ((R + B) > G * 1.42)
    m_necrosis = (H >= 8) & (H < 38) & (S >= 0.18) & (V >= 0.08) & (V <= 0.52)
    m_mildew = (S < 0.18) & (V > 0.72)
    m_plant = m_green | m_yellow | m_rust | m_purple | m_necrosis

    total_px = float(arr.shape[0] * arr.shape[1])
    plant_cnt = float(np.sum(m_plant))
    denom = max(1.0, plant_cnt)
    foliage_ratio = plant_cnt / total_px

    use_mask = m_plant if plant_cnt >= 150 else np.ones_like(m_plant, dtype=bool)
    idx_feats = [
        float(np.mean(gli[use_mask])), float(np.std(gli[use_mask])),
        float(np.mean(vari[use_mask])), float(np.std(vari[use_mask])),
        float(np.mean(exg[use_mask])), float(np.std(exg[use_mask])),
        float(np.mean(ngrdi[use_mask])), float(np.std(ngrdi[use_mask])),
    ]

    green_r = float(np.sum(m_green)) / denom if plant_cnt else 0.0
    yellow_r = float(np.sum(m_yellow)) / denom if plant_cnt else 0.0
    rust_r = float(np.sum(m_rust)) / denom if plant_cnt else 0.0
    purple_r = float(np.sum(m_purple)) / denom if plant_cnt else 0.0
    necro_r = float(np.sum(m_necrosis)) / denom if plant_cnt else 0.0
    mildew_r = float(np.sum(m_mildew)) / total_px
    mask_feats = [foliage_ratio, green_r, yellow_r, rust_r, purple_r, necro_r, mildew_r]

    color_feats = []
    for ch in (R, G, B):
        vals = ch[use_mask]
        color_feats.extend([
            float(np.mean(vals)),
            float(np.std(vals)),
            float(np.percentile(vals, 85) - np.percentile(vals, 15)),
        ])
    for ch in (H / 360.0, S, V):
        vals = ch[use_mask]
        color_feats.extend([float(np.mean(vals)), float(np.std(vals))])

    gray = 0.299 * R + 0.587 * G + 0.114 * B
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    grad = np.sqrt(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)

    q1, q2 = np.var(gray[:80, :80]), np.var(gray[:80, 80:])
    q3, q4 = np.var(gray[80:, :80]), np.var(gray[80:, 80:])

    center_mask = np.zeros_like(m_plant, dtype=bool)
    center_mask[40:120, 40:120] = True
    outer_mask = ~center_mask
    tex_feats = [
        float(np.mean(grad)),
        float(np.std(grad)),
        float(np.percentile(grad, 90)),
        float(np.mean(grad > 0.12)),
        float(q1), float(q2), float(q3), float(q4),
        float(np.mean(m_necrosis[center_mask])), float(np.mean(m_necrosis[outer_mask])),
        float(np.mean(m_yellow[center_mask])), float(np.mean(m_yellow[outer_mask])),
    ]

    vec = np.nan_to_num(
        np.array(idx_feats + mask_feats + color_feats + tex_feats, dtype=np.float32),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    cv_metrics = {
        "foliage_pct": int(round(foliage_ratio * 100)),
        "gli": round(idx_feats[0], 3),
        "vari": round(idx_feats[2], 3),
        "exg": round(idx_feats[4], 3),
        "green_vigor_pct": int(round(green_r * 100)),
        "chlorosis_pct": int(round(yellow_r * 100)),
        "rust_pct": int(round(rust_r * 100)),
        "anthocyanin_pct": int(round(purple_r * 100)),
        "necrosis_pct": int(round(necro_r * 100)),
        "mildew_pct": int(round(mildew_r * 100)),
    }
    return vec, cv_metrics


def extract_deep_embeddings_batch(pil_imgs: list[Image.Image], batch_size: int = 32) -> np.ndarray:
    model, preprocess, ok = _load_backbone()
    if not ok or not pil_imgs:
        return np.zeros((len(pil_imgs), 0), dtype=np.float32)
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(pil_imgs), batch_size):
            batch = [preprocess(ImageOps.exif_transpose(im).convert("RGB")) for im in pil_imgs[i:i + batch_size]]
            tensor = torch.stack(batch, dim=0)
            feats = model.features(tensor)
            pooled = model.avgpool(feats)
            emb = torch.flatten(pooled, 1).cpu().numpy().astype(np.float32)
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            emb = emb / np.maximum(norms, 1e-6)
            out.append(emb)
    return np.vstack(out)


def extract_fused_features(pil_img: Image.Image) -> tuple[np.ndarray, dict, bool]:
    agro_vec, cv_metrics = extract_agronomic_features(pil_img)
    deep_mat = extract_deep_embeddings_batch([pil_img], batch_size=1)
    if deep_mat.shape[1] > 0:
        return np.concatenate([deep_mat[0], agro_vec], axis=0), cv_metrics, True
    return agro_vec, cv_metrics, False


def extract_fused_batch(pil_imgs: list[Image.Image], batch_size: int = 32) -> tuple[np.ndarray, bool]:
    agro_mat = np.vstack([extract_agronomic_features(im)[0] for im in pil_imgs])
    deep_mat = extract_deep_embeddings_batch(pil_imgs, batch_size=batch_size)
    if deep_mat.shape[1] > 0:
        return np.hstack([deep_mat, agro_mat]), True
    return agro_mat, False
