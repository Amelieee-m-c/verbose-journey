# debug_regions_preview.py
import os, yaml, argparse, csv
import numpy as np
from PIL import Image
import torch

from dataset_region import RegionAwareCSVSet  # ← 需要你已放好 dataset_region.py

# ---------- 視覺化工具 ----------
def tensor_rgb_to_pil(t: torch.Tensor) -> Image.Image:
    # t: (3,H,W) [0,1]
    arr = (t.clamp(0,1).permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")

def overlay_mask(rgb: Image.Image, mask_np: np.ndarray, color=(255,0,0), alpha=0.45):
    base = rgb.convert("RGBA")
    H, W = base.size[1], base.size[0]
    # mask_np: (H,W) or (1,H,W)
    if mask_np.ndim == 3:
        mask_np = mask_np[0]
    m = (mask_np > 0.5).astype(np.uint8) * 255
    a = (m * int(alpha * 255) // 255).astype(np.uint8)
    color_img = Image.new("RGBA", base.size, color + (0,))
    a_img = Image.fromarray(a, mode="L")
    color_img.putalpha(a_img)
    return Image.alpha_composite(base, color_img).convert("RGB")

def hstack_images(imgs, pad=4, bg=(30,30,30)):
    # 水平拼接數張等尺寸圖
    if len(imgs) == 0:
        return None
    w, h = imgs[0].size
    canvas = Image.new("RGB", (len(imgs)*w + pad*(len(imgs)-1), h), bg)
    x = 0
    for i,im in enumerate(imgs):
        canvas.paste(im, (x,0))
        x += w + pad
    return canvas

# ---------- 主程式 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--images_root", required=True)
    ap.add_argument("--folds_dir", required=True)
    ap.add_argument("--fold_index", type=int, default=1)
    ap.add_argument("--num_samples", type=int, default=16)
    ap.add_argument("--out_dir", default="debug_regions_out")
    ap.add_argument("--save_masks", action="store_true", help="另外輸出各遮罩的灰階圖")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))

    size = cfg["data"].get("img_size", 256)
    cols = cfg["data"]["label_cols"]
    aug  = cfg["data"].get("augment", {})

    # 可選欄位（若 CSV 有就用，沒有也能跑）
    ctm = cfg["data"].get("col_tongue_mask", "tongue_mask_path")
    ccm = cfg["data"].get("col_coat_mask",   "coat_mask_path")
    cbm = cfg["data"].get("col_body_mask",   "body_mask_path")
    band_px  = cfg["data"].get("derive_edge_band_px", 8)
    use_pct  = cfg["data"].get("use_percent_edge", True)
    pct_edge = cfg["data"].get("percent_edge", 0.05)

    train_csv = os.path.join(args.folds_dir, "train_fold", f"train_fold{args.fold_index}.csv")
    if not os.path.exists(train_csv):
        train_csv = os.path.join(args.folds_dir, "train_folds", f"train_fold{args.fold_index}.csv")
    if not os.path.exists(train_csv):
        raise FileNotFoundError(f"找不到 train_fold{args.fold_index}.csv，請確認 --folds_dir 路徑")

    ds = RegionAwareCSVSet(
        csv_path=train_csv, images_root=args.images_root, label_cols=cols,
        img_size=size, augment_conf=aug, train=False,
        col_tongue_mask=ctm, col_coat_mask=ccm, col_body_mask=cbm,
        derive_edge_band_px=band_px, use_percent_edge=use_pct, percent_edge=pct_edge
    )

    os.makedirs(args.out_dir, exist_ok=True)
    stats_path = os.path.join(args.out_dir, "region_stats.csv")

    # 色碼設定（可自行調）
    COLORS = {
        "coat":   (255,  64,  64),  # 紅
        "body":   ( 64, 200,  64),  # 綠
        "edge":   (255, 180,   0),  # 橘
        "root":   ( 64, 160, 255),  # 藍
        "center": (180,  80, 255),  # 紫
    }
    ORDER = ["coat","body","edge","root","center"]  # 與 dataset_region.py 一致

    # 統計 CSV 標頭
    headers = ["index","filename","coat_pct","body_pct","edge_pct","root_pct","center_pct",
               "coat_and_body_pct","coat_inside_tongue_pct"]
    with open(stats_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)

    N = min(args.num_samples, len(ds))
    print(f"[Info] dataset size={len(ds)}; dumping first {N} samples to {args.out_dir}")

    for i in range(N):
        x, _ = ds[i]  # x: (3+K,H,W)
        rgb = x[:3]
        H, W = x.shape[1], x.shape[2]
        K = x.shape[0] - 3
        masks = x[3:] if K > 0 else torch.zeros(0, H, W)

        # 取得檔名（若 CSV 有 image_path 欄）
        try:
            # 取得原始檔名（不一定包含在 Dataset；容錯處理）
            row = ds.df.iloc[i]
            filename = os.path.basename(str(row.get("image_path", f"idx{i:05d}.jpg")))
        except Exception:
            filename = f"idx{i:05d}.jpg"

        # 按既定順序取出遮罩（若不存在就 None）
        mask_map = {}
        for idx, name in enumerate(ORDER):
            mask_map[name] = masks[idx] if K >= idx+1 else None

        img_pil = tensor_rgb_to_pil(rgb)
        strips = [img_pil]  # 第一張放原圖
        # 也做聯集：舌體區域粗定義（有任一遮罩視為舌體）
        union = None

        # 統計覆蓋率
        def to_np(t):
            if t is None: return None
            return t.cpu().numpy()
        reg_np = {k: to_np(v) for k,v in mask_map.items()}
        for v in reg_np.values():
            if v is None: continue
            union = v if union is None else np.maximum(union, v)

        def pct(m):
            return float(m.sum() / (H*W)) * 100.0 if m is not None else None

        coat_np, body_np = reg_np["coat"], reg_np["body"]
        edge_np, root_np, cent_np = reg_np["edge"], reg_np["root"], reg_np["center"]

        coat_pct  = pct(coat_np)
        body_pct  = pct(body_np)
        edge_pct  = pct(edge_np)
        root_pct  = pct(root_np)
        cent_pct  = pct(cent_np)

        overlap_pct = None
        if coat_np is not None and body_np is not None:
            overlap = (coat_np > 0.5) & (body_np > 0.5)
            overlap_pct = float(overlap.sum() / (H*W)) * 100.0
        inside_pct = None
        if coat_np is not None and union is not None:
            coat_area = max(1, int((coat_np > 0.5).sum()))
            inside = (coat_np > 0.5) & (union > 0.5)
            inside_pct = float(inside.sum() / coat_area) * 100.0

        # 疊色輸出（每個區域一張）
        for name in ORDER:
            m = reg_np[name]
            if m is None: continue
            strips.append(overlay_mask(img_pil, m, color=COLORS[name], alpha=0.45))

        # 水平拼圖：原圖 + 5 個區域覆疊
        panel = hstack_images(strips, pad=6)
        base = os.path.splitext(filename)[0]
        out_path = os.path.join(args.out_dir, f"{i:03d}_{base}_overlay_all.png")
        panel.save(out_path)

        # （可選）輸出各遮罩灰階圖
        if args.save_masks:
            for name in ORDER:
                m = reg_np[name]
                if m is None: continue
                gray = Image.fromarray(((m > 0.5).astype(np.uint8) * 255), mode="L")
                gray.save(os.path.join(args.out_dir, f"{i:03d}_{base}_mask_{name}.png"))

        # 寫統計
        row = [i, filename, coat_pct, body_pct, edge_pct, root_pct, cent_pct, overlap_pct, inside_pct]
        with open(stats_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

        print(f"[{i:03d}] saved {os.path.basename(out_path)}  "
              f"coat%={coat_pct if coat_pct is not None else 'NA':>6}  "
              f"body%={body_pct if body_pct is not None else 'NA':>6}  "
              f"edge%={edge_pct if edge_pct is not None else 'NA':>6}  "
              f"root%={root_pct if root_pct is not None else 'NA':>6}  "
              f"center%={cent_pct if cent_pct is not None else 'NA':>6}  "
              f"(coat∩body)%={overlap_pct if overlap_pct is not None else 'NA'}  "
              f"coat_inside%={inside_pct if inside_pct is not None else 'NA'}")

    print(f"\n[Done] 可視化輸出在: {args.out_dir}")
    print(f"[Done] 統計 CSV   : {stats_path}")
    print("建議檢查：")
    print("  1) 舌苔(紅)是否大致在舌面、亮度高/飽和度低區域")
    print("  2) 舌體(綠)與舌苔重疊是否很小 (coat∩body ≈ 0%)")
    print("  3) 舌緣(橘)是貼邊的一圈或細帶")
    print("  4) 舌根(藍)在後段，舌中(紫)在中段；不要明顯超出舌體")
    print("  5) stats CSV 的 inside% 接近 100% 表示舌苔大多落在舌體內")
    
if __name__ == "__main__":
    main()
