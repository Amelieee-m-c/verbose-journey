# train.py
import os
import yaml
from argparse import ArgumentParser

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import TongueCSVSet
# 區域版（若沒用 --use_regions，不會被真正使用）
from dataset_region import RegionAwareCSVSet
from model import GAPNet
from model_region import RegionAwareNet
from utils import set_seed, to_device, multilabel_metrics


def parse_args():
    ap = ArgumentParser(description="Tongue Diagnosis - Modular Trainer")
    ap.add_argument("--config", type=str, required=True, help="Path to YAML config")
    ap.add_argument("--images_root", type=str, required=True, help="Path to images/ 目錄")
    ap.add_argument("--folds_dir", type=str, required=True, help="包含 train_fold/ 與 val_fold/ 的目錄")
    ap.add_argument("--fold_index", type=int, default=1, help="1~5")
    ap.add_argument("--use_regions", action="store_true",
                    help="啟用區域遮罩通道 + Mask-Guided Pooling（需 dataset_region.py / model_region.py）")
    return ap.parse_args()


def _normalize(path_str):
    return os.path.abspath(os.path.expanduser(path_str))


def _pick_first_exists(cands):
    for p in cands:
        if p and os.path.exists(p):
            return os.path.abspath(p)
    return None


def _search_anywhere(filename):
    # 從目前工作目錄遞迴搜尋第一個符合的檔案
    from pathlib import Path
    cwd = Path(os.getcwd())
    for p in cwd.rglob(filename):
        return str(p.resolve())
    return None


def make_datasets(cfg, images_root, folds_dir, fold_index, use_regions=False):
    """
    依 fold_index 拿對應 train/val CSV。
    支援：
      - folds_dir/train_fold/train_fold{K}.csv 或 folds_dir/train_folds/...
      - 若找不到，會從目前工作目錄遞迴搜尋檔名。
    """
    images_root = _normalize(images_root)
    folds_dir = _normalize(folds_dir)

    # 預期位置
    train_candidates = [
        os.path.join(folds_dir, "train_fold",  f"train_fold{fold_index}.csv"),
        os.path.join(folds_dir, "train_folds", f"train_fold{fold_index}.csv"),
    ]
    val_candidates = [
        os.path.join(folds_dir, "val_fold",  f"val_fold{fold_index}.csv"),
        os.path.join(folds_dir, "val_folds", f"val_fold{fold_index}.csv"),
    ]

    train_csv = _pick_first_exists(train_candidates)
    val_csv = _pick_first_exists(val_candidates)

    if train_csv is None:
        train_csv = _search_anywhere(f"train_fold{fold_index}.csv")
    if val_csv is None:
        val_csv = _search_anywhere(f"val_fold{fold_index}.csv")

    print("[Paths]")
    print("  images_root :", images_root)
    print("  folds_dir   :", folds_dir)
    print("  train_csv   :", train_csv if train_csv else "(NOT FOUND)")
    print("  val_csv     :", val_csv if val_csv else "(NOT FOUND)")

    missing = []
    if not train_csv or not os.path.exists(train_csv):
        missing.append(f"(train) train_fold{fold_index}.csv")
    if not val_csv or not os.path.exists(val_csv):
        missing.append(f"(val)   val_fold{fold_index}.csv")
    if not os.path.isdir(images_root):
        missing.append(f"(dir)   images_root: {images_root}")

    if missing:
        raise FileNotFoundError(
            "以下路徑/檔案找不到，請確認 --images_root / --folds_dir / --fold_index 是否正確：\n"
            + "\n".join("  - " + m for m in missing)
        )

    # dataset 參數
    size = cfg["data"].get("img_size", 256)
    cols = cfg["data"]["label_cols"]
    aug = cfg["data"].get("augment", {})

    if use_regions:
        # 讀可選遮罩欄位（若 CSV 有就用；沒有也能跑，會從 tongue_mask 衍生）
        ctm = cfg["data"].get("col_tongue_mask", "tongue_mask_path")
        ccm = cfg["data"].get("col_coat_mask", "coat_mask_path")
        cbm = cfg["data"].get("col_body_mask", "body_mask_path")
        band_px = cfg["data"].get("derive_edge_band_px", 8)
        use_pct = cfg["data"].get("use_percent_edge", True)
        pct_edge = cfg["data"].get("percent_edge", 0.05)

        ds_train = RegionAwareCSVSet(
            train_csv, images_root, cols, img_size=size,
            augment_conf=aug, train=True,
            col_tongue_mask=ctm, col_coat_mask=ccm, col_body_mask=cbm,
            derive_edge_band_px=band_px, use_percent_edge=use_pct, percent_edge=pct_edge
        )
        ds_val = RegionAwareCSVSet(
            val_csv, images_root, cols, img_size=size,
            augment_conf=aug, train=False,
            col_tongue_mask=ctm, col_coat_mask=ccm, col_body_mask=cbm,
            derive_edge_band_px=band_px, use_percent_edge=use_pct, percent_edge=pct_edge
        )
    else:
        ds_train = TongueCSVSet(train_csv, images_root, cols, img_size=size, augment_conf=aug, train=True)
        ds_val = TongueCSVSet(val_csv, images_root, cols, img_size=size, augment_conf=aug, train=False)

    return ds_train, ds_val


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    set_seed(cfg.get("seed", 42))

    # 準備資料集
    ds_train, ds_val = make_datasets(
        cfg, args.images_root, args.folds_dir, args.fold_index, use_regions=args.use_regions
    )
    num_classes = len(cfg["data"]["label_cols"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 取出設定
    label_names = cfg["data"]["label_cols"]
    region_heads = cfg["model"].get("region_heads", None)

    if args.use_regions:
        model = RegionAwareNet(
            num_classes=len(label_names),
            backbone=cfg["model"].get("backbone", "resnet50"),
            pretrained=cfg["model"].get("pretrained", True),
            dropout=cfg["model"].get("global_dropout", 0.1),
            label_names=label_names,            # ★ 新增
            region_heads=region_heads           # ★ 新增（有就啟用多 head；沒有就走共用 head）
        ).to(device)
    else:
        model = GAPNet(
            num_classes=len(label_names),
            backbone=cfg["model"].get("backbone","resnet50"),
            pretrained=cfg["model"].get("pretrained",True),
            dropout=cfg["model"].get("global_dropout",0.1)
        ).to(device)

    # DataLoader
    bs = cfg["train"]["batch_size"]
    nw = cfg["train"].get("num_workers", 4)
    train_loader = DataLoader(ds_train, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True)
    val_loader = DataLoader(ds_val, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)

    # Optim / Sched / Loss
    lr = cfg["train"]["lr"]
    wd = cfg["train"]["weight_decay"]
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg["train"]["epochs"])

    pos_w = cfg["train"].get("bce_pos_weight", None)
    if pos_w is not None:
        pos_w = torch.tensor(pos_w, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_f1 = -1.0
    epochs = cfg["train"]["epochs"]
    thr = cfg["train"].get("threshold", 0.5)

    for epoch in range(1, epochs + 1):
        # ---------------- train ----------------
        model.train()
        tr_loss = 0.0
        pbar_train = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]", ncols=100)
        for xb, yb in pbar_train:
            xb, yb = to_device(xb, device), to_device(yb, device)
            logits = model(xb)
            loss = criterion(logits, yb)

            optim.zero_grad()
            loss.backward()
            optim.step()

            tr_loss += loss.item() * xb.size(0)
            pbar_train.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optim.param_groups[0]['lr']:.2e}")

        tr_loss /= len(train_loader.dataset)
        sched.step()

        # ---------------- val ----------------
        model.eval()
        va_loss = 0.0
        all_logits, all_targets = [], []
        pbar_val = tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]  ", ncols=100)
        with torch.no_grad():
            for xb, yb in pbar_val:
                xb, yb = to_device(xb, device), to_device(yb, device)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss += loss.item() * xb.size(0)
                all_logits.append(logits.cpu())
                all_targets.append(yb.cpu())
                pbar_val.set_postfix(loss=f"{loss.item():.4f}")

        va_loss /= len(val_loader.dataset)
        all_logits = torch.cat(all_logits, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        metrics = multilabel_metrics(all_logits, all_targets, threshold=thr)
        f1 = metrics["f1_macro"]

        print(
            f"[{epoch:03d}/{epochs}] "
            f"train_loss={tr_loss:.4f}  val_loss={va_loss:.4f}  "
            f"val_acc={metrics['acc']:.4f}  val_f1={f1:.4f}  "
            f"lr={optim.param_groups[0]['lr']:.2e}"
        )

        # 儲存最佳
        if f1 > best_f1:
            best_f1 = f1
            os.makedirs("checkpoints", exist_ok=True)
            tag = "regions" if args.use_regions else "baseline"
            ckpt_path = os.path.join(
                "checkpoints", f"best_f1_{f1:.4f}_{tag}_fold{args.fold_index}_ep{epoch}.pt"
            )
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg,
                    "label_cols": cfg["data"]["label_cols"],
                    "args": {
                        "images_root": _normalize(args.images_root),
                        "folds_dir": _normalize(args.folds_dir),
                        "fold_index": args.fold_index,
                        "use_regions": args.use_regions,
                    },
                },
                ckpt_path,
            )
            print(f"  -> saved {ckpt_path}")


if __name__ == "__main__":
    main()
