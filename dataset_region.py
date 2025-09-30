# dataset_region.py
import os
import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import torch
from torch.utils.data import Dataset


# -------------------- 基本影像處理/增強 --------------------
def random_hflip(imgs, p=0.5):
    """對一組 PIL 影像/遮罩同步做水平翻轉"""
    if np.random.rand() < p:
        return [ImageOps.mirror(im) for im in imgs]
    return imgs

def random_rotate(imgs, deg=10):
    """對一組 PIL 影像/遮罩同步做小角度旋轉"""
    if deg <= 0:
        return imgs
    angle = np.random.uniform(-deg, deg)
    return [im.rotate(angle, resample=Image.BILINEAR) for im in imgs]

def color_jitter(img, bcsh=(0.0, 0.0, 0.0, 0.0)):
    """只對 RGB 影像做色彩抖動；遮罩不做"""
    b, c, s, h = bcsh
    out = img
    if b > 0:
        out = ImageEnhance.Brightness(out).enhance(1.0 + np.random.uniform(-b, b))
    if c > 0:
        out = ImageEnhance.Contrast(out).enhance(1.0 + np.random.uniform(-c, c))
    if s > 0:
        out = ImageEnhance.Color(out).enhance(1.0 + np.random.uniform(-s, s))
    if h > 0:
        hsv = np.array(out.convert("HSV"))
        dh = int(np.random.uniform(-h * 255, h * 255))
        hsv[..., 0] = (hsv[..., 0].astype(np.int16) + dh) % 255
        out = Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB")
    return out

def resize_keep(imgs, size):
    """把一組 PIL 影像/遮罩同步 resize 成方形 size"""
    return [im.resize((size, size), Image.BILINEAR) for im in imgs]

def to_tensor(img):
    """PIL -> torch.FloatTensor CHW, 範圍 [0,1]"""
    arr = np.asarray(img).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr)

def mask_to_tensor(mask_img):
    """單通道 PIL -> (1,H,W) 二值 tensor（0/1）"""
    if mask_img.mode != "L":
        mask_img = mask_img.convert("L")
    arr = np.asarray(mask_img).astype(np.float32) / 255.0
    arr = (arr > 0.5).astype(np.float32)
    return torch.from_numpy(arr[None, ...])

def load_image(path):
    return Image.open(path).convert("RGB")

def load_mask_or_none(path):
    if not path or not isinstance(path, str):
        return None
    if not os.path.exists(path):
        return None
    return Image.open(path).convert("L")


# -------------------- 區域推導（不依賴 OpenCV） --------------------
def erode_mask_pil(mask_img, radius_px=3):
    """以 MinFilter 模擬侵蝕（白色區域收縮）。radius_px 約等於半徑像素"""
    k = max(1, int(radius_px * 2 + 1))
    return mask_img.filter(ImageFilter.MinFilter(k))

def derive_edge_from_tongue_mask(tongue_mask, px=8, use_percent=True, percent=0.05):
    """
    舌緣(edge)：原舌體 - 侵蝕後舌體。
    若 use_percent=True，會用最小邊長 * percent 決定帶寬。
    """
    if tongue_mask is None:
        return None
    m_bin = tongue_mask.point(lambda v: 255 if v >= 128 else 0)
    if use_percent:
        k = int(max(1, round(min(m_bin.size) * float(percent))))
    else:
        k = int(max(1, px))
    eroded = erode_mask_pil(m_bin, radius_px=k)
    a0 = np.array(m_bin, dtype=np.int16)
    a1 = np.array(eroded, dtype=np.int16)
    edge = np.clip(a0 - a1, 0, 255).astype(np.uint8)
    return Image.fromarray(edge, "L")

def thirds_center_root_from_tongue_mask(tongue_mask):
    """改成垂直方向三等分：上 1/3 = root, 中間 1/3 = center"""
    if tongue_mask is None:
        return None, None
    m = np.array(tongue_mask.convert("L")) >= 128
    if m.sum()==0:
        z = Image.fromarray(np.zeros_like(m, np.uint8), "L")
        return z, z
    rows = m.any(axis=1)
    ys = np.where(rows)[0]
    yT, yB = ys[0], ys[-1]
    h = yB - yT + 1
    r1 = yT + h//3
    r2 = yT + 2*h//3
    center = np.zeros_like(m, np.uint8); center[r1:r2, :] = m[r1:r2, :]
    root   = np.zeros_like(m, np.uint8); root[yT:r1, :]   = m[yT:r1, :]   # 上段=舌根
    return Image.fromarray(center*255, "L"), Image.fromarray(root*255, "L")
def heuristic_coat_body(img_rgb, tongue_mask):
    """
    舌苔/舌體粗分（只在舌體 mask 內運作）：
    - 舌苔(coat)：低飽和 + 高亮
    - 舌體(body)：其餘
    """
    if tongue_mask is None:
        z = Image.fromarray(np.zeros((img_rgb.size[1], img_rgb.size[0]), np.uint8), "L")
        return z, z
    hsv = np.array(img_rgb.convert("HSV")).astype(np.float32)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = np.array(tongue_mask.convert("L")) >= 128
    if m.sum() == 0:
        z = Image.fromarray(np.zeros_like(S, np.uint8), "L")
        return z, z
    S_in = S[m]; V_in = V[m]
    S_th = np.percentile(S_in, 35)  # 可調：分位數越低 -> 舌苔越「低飽和」
    V_th = np.percentile(V_in, 65)  # 可調：分位數越高 -> 舌苔越「高亮」
    coat = (m & (S <= S_th) & (V >= V_th))
    body = (m & (~coat))
    return Image.fromarray(coat.astype(np.uint8) * 255, "L"), Image.fromarray(body.astype(np.uint8) * 255, "L")

def estimate_tongue_mask(img_rgb):
    """
    ★ 無外部遮罩時的舌體粗估（不依賴 OpenCV）
    - 針對 HSV：紅色兩端(0~18、>=230) + 飽和度分位數下界 + 合理亮度區間
    - 再以 Max/MinFilter 平滑形狀
    回傳：PIL "L" (0/255)
    """
    hsv = np.array(img_rgb.convert("HSV")).astype(np.float32)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # 紅色/粉色區間（依資料可微調 18 和 230 門檻）
    H_red1 = (H <= 18)
    H_red2 = (H >= 230)
    H_ok = H_red1 | H_red2

    # 分位數比固定值穩定（適應不同曝光）
    S_th = np.percentile(S, 40)    # 飽和度下界
    V_lo = np.percentile(V, 35)    # 亮度下界
    V_hi = np.percentile(V, 95)    # 去掉過曝區
    S_ok = S >= S_th
    V_ok = (V >= V_lo) & (V <= V_hi)

    m = (H_ok & S_ok & V_ok).astype(np.uint8) * 255
    m_img = Image.fromarray(m, "L")

    # 平滑形狀（先膨脹再侵蝕，最後小幅收邊）
    m_img = m_img.filter(ImageFilter.MaxFilter(9))
    m_img = m_img.filter(ImageFilter.MinFilter(9))
    m_img = m_img.filter(ImageFilter.MinFilter(5))
    return m_img


# -------------------- Dataset：產出 RGB + 區域遮罩通道 --------------------
class RegionAwareCSVSet(Dataset):
    """
    與一般 CSV 資料集相同，但會額外產生分區遮罩通道：
    - 必要欄位：image_path + label_cols（於 config 指定）
    - 可選欄位：tongue_mask_path / coat_mask_path / body_mask_path
        * 若缺少 tongue_mask_path，會用 estimate_tongue_mask(img) 估計
        * 若缺 coat/body，將在舌體 mask 內用 HSV heuristic 推出
    產出 X: [RGB, (coat), (body), (edge), (root), (center)]
    """
    def __init__(self, csv_path, images_root, label_cols,
                 img_size=256, augment_conf=None, train=True,
                 col_tongue_mask="tongue_mask_path",
                 col_coat_mask="coat_mask_path",
                 col_body_mask="body_mask_path",
                 derive_edge_band_px=8, use_percent_edge=True, percent_edge=0.05):
        import pandas as pd
        self.df = pd.read_csv(csv_path)
        self.images_root = images_root
        self.label_cols = label_cols
        self.img_size = img_size
        self.augment_conf = augment_conf or {}
        self.train = train

        # 可選欄位（若 CSV 沒有，設為 None -> 走 fallback）
        self.col_tongue_mask = col_tongue_mask if col_tongue_mask in self.df.columns else None
        self.col_coat_mask   = col_coat_mask   if col_coat_mask   in self.df.columns else None
        self.col_body_mask   = col_body_mask   if col_body_mask   in self.df.columns else None

        # edge 帶寬設定
        self.derive_edge_band_px = derive_edge_band_px
        self.use_percent_edge = use_percent_edge
        self.percent_edge = percent_edge

        if "image_path" not in self.df.columns:
            raise ValueError("CSV 缺少 image_path 欄位")
        for c in self.label_cols:
            if c not in self.df.columns:
                raise ValueError(f"CSV 缺少標籤欄位: {c}")

    def __len__(self):
        return len(self.df)

    def _join(self, rel):
        if isinstance(rel, str) and not os.path.isabs(rel):
            return os.path.join(self.images_root, rel)
        return rel

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self._join(str(row["image_path"]))
        img = load_image(img_path)

        # labels（多標籤向量）
        y = torch.tensor([row[c] for c in self.label_cols], dtype=torch.float32)

        # ---- 讀/估 舌體遮罩 ----
        tongue_mask = None
        if self.col_tongue_mask:
            tongue_mask = load_mask_or_none(self._join(row.get(self.col_tongue_mask, None)))

        # Fallback：沒有欄位或路徑失敗 -> 估計舌體
        if tongue_mask is None:
            tongue_mask = estimate_tongue_mask(img)

        # ---- 舌苔/舌體（優先使用現成 coat/body；缺少則用 heuristic 從舌體內部產生）----
        coat_mask = load_mask_or_none(self._join(row.get(self.col_coat_mask, None))) if self.col_coat_mask else None
        body_mask = load_mask_or_none(self._join(row.get(self.col_body_mask, None))) if self.col_body_mask else None

        if (coat_mask is None or body_mask is None) and (tongue_mask is not None):
            coat_mask, body_mask = heuristic_coat_body(img, tongue_mask)

        # ---- 邊/根/中 ----
        edge = derive_edge_from_tongue_mask(
            tongue_mask, self.derive_edge_band_px, self.use_percent_edge, self.percent_edge
        ) if tongue_mask is not None else None
        center, root = thirds_center_root_from_tongue_mask(tongue_mask) if tongue_mask is not None else (None, None)

        # ---- 集合遮罩（固定順序）：[coat, body, edge, root, center] ----
        masks_pil = []
        if coat_mask is not None:   masks_pil.append(coat_mask)
        if body_mask is not None:   masks_pil.append(body_mask)
        if edge is not None:        masks_pil.append(edge)
        if root is not None:        masks_pil.append(root)
        if center is not None:      masks_pil.append(center)

        # ---- 同步增強 ----
        imgs = [img] + masks_pil
        if self.train:
            if self.augment_conf.get("hflip", True):
                imgs = random_hflip(imgs, p=0.5)
            deg = self.augment_conf.get("rot_deg", 10)
            imgs = random_rotate(imgs, deg=deg)
            bcsh = self.augment_conf.get("color_jitter", [0, 0, 0, 0])
            imgs[0] = color_jitter(imgs[0], tuple(bcsh))
        imgs = resize_keep(imgs, self.img_size)

        # ---- 轉 tensor：RGB + K masks ----
        img_t = to_tensor(imgs[0])                  # (3,H,W)
        mask_ts = [mask_to_tensor(m) for m in imgs[1:]]  # K 個 (1,H,W)
        if len(mask_ts) > 0:
            masks_cat = torch.cat(mask_ts, dim=0)   # (K,H,W)
            x = torch.cat([img_t, masks_cat], dim=0)  # (3+K,H,W)
        else:
            x = img_t                                # (3,H,W)

        return x, y
 