import os
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
import torch
from torch.utils.data import Dataset

# --------- 基本同步增強（影像） ----------
def random_hflip(img, p=0.5):
    if np.random.rand() < p:
        return ImageOps.mirror(img)
    return img

def random_rotate(img, deg=10):
    if deg <= 0:
        return img
    angle = np.random.uniform(-deg, deg)
    return img.rotate(angle, resample=Image.BILINEAR)

def color_jitter(img, bcsh=(0.0, 0.0, 0.0, 0.0)):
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

def resize_square(img, size):
    return img.resize((size, size), Image.BILINEAR)

def to_tensor(img):
    arr = np.asarray(img).astype(np.float32) / 255.0  # HWC
    if arr.ndim == 2:
        arr = arr[..., None]
    arr = np.transpose(arr, (2, 0, 1))               # CHW
    return torch.from_numpy(arr)

def load_image(path):
    return Image.open(path).convert("RGB")

class TongueCSVSet(Dataset):
    """
    讀取你的 fold CSV：
    需要欄位：
      - image_path（例如 0001_1000/2_1.jpg）
      - 其他多標籤欄位（於 label_cols 指定；值為 0/1）
    """
    def __init__(self, csv_path, images_root, label_cols,
                 img_size=256, augment_conf=None, train=True):
        import pandas as pd
        self.df = pd.read_csv(csv_path)
        self.images_root = images_root
        self.label_cols = label_cols
        self.img_size = img_size
        self.augment_conf = augment_conf or {}
        self.train = train

        if "image_path" not in self.df.columns:
            raise ValueError("CSV 缺少 image_path 欄位")

        for c in self.label_cols:
            if c not in self.df.columns:
                raise ValueError(f"CSV 缺少標籤欄位: {c}")

    def __len__(self):
        return len(self.df)

    def _join(self, rel):
        if os.path.isabs(rel):
            return rel
        return os.path.join(self.images_root, rel)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self._join(row["image_path"])
        img = load_image(img_path)

        # labels（多標籤向量）
        y = torch.tensor([row[c] for c in self.label_cols], dtype=torch.float32)

        # augmentation
        if self.train:
            if self.augment_conf.get("hflip", True):
                img = random_hflip(img, p=0.5)
            deg = self.augment_conf.get("rot_deg", 10)
            img = random_rotate(img, deg=deg)
            bcsh = self.augment_conf.get("color_jitter", [0, 0, 0, 0])
            img = color_jitter(img, tuple(bcsh))

        img = resize_square(img, self.img_size)
        x = to_tensor(img)  # (3,H,W)

        return x, y
