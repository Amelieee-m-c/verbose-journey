# eval_multilabel.py
import os, json, argparse, yaml
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_fscore_support, accuracy_score
)
import matplotlib.pyplot as plt

from dataset import TongueCSVSet
from dataset_region import RegionAwareCSVSet
from model import GAPNet
from model_region import RegionAwareNet


def set_seed(seed=42):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_ckpt(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    return ckpt


def build_dataset(cfg, images_root, folds_dir, fold_index, use_regions):
    size = cfg["data"].get("img_size", 256)
    cols = cfg["data"]["label_cols"]
    aug  = cfg["data"].get("augment", {})
    # 預設評估用：不做隨機增強
    if use_regions:
        ctm = cfg["data"].get("col_tongue_mask", "tongue_mask_path")
        ccm = cfg["data"].get("col_coat_mask",   "coat_mask_path")
        cbm = cfg["data"].get("col_body_mask",   "body_mask_path")
        band_px  = cfg["data"].get("derive_edge_band_px", 8)
        use_pct  = cfg["data"].get("use_percent_edge", True)
        pct_edge = cfg["data"].get("percent_edge", 0.05)
        ds_val = RegionAwareCSVSet(
            os.path.join(folds_dir, "val_fold", f"val_fold{fold_index}.csv"),
            images_root, cols, img_size=size, augment_conf=aug, train=False,
            col_tongue_mask=ctm, col_coat_mask=ccm, col_body_mask=cbm,
            derive_edge_band_px=band_px, use_percent_edge=use_pct, percent_edge=pct_edge
        )
    else:
        ds_val = TongueCSVSet(
            os.path.join(folds_dir, "val_fold", f"val_fold{fold_index}.csv"),
            images_root, cols, img_size=size, augment_conf=aug, train=False
        )
    return ds_val


def build_model_from_cfg(cfg, use_regions, label_names=None, region_heads=None, device="cpu"):
    num_classes = len(cfg["data"]["label_cols"])
    if use_regions:
        model = RegionAwareNet(
            num_classes=num_classes,
            backbone=cfg["model"].get("backbone", "resnet18"),
            pretrained=cfg["model"].get("pretrained", True),
            dropout=cfg["model"].get("global_dropout", 0.1),
            label_names=label_names,
            region_heads=region_heads
        ).to(device)
    else:
        model = GAPNet(
            num_classes=num_classes,
            backbone=cfg["model"].get("backbone", "resnet18"),
            pretrained=cfg["model"].get("pretrained", True),
            dropout=cfg["model"].get("global_dropout", 0.1),
        ).to(device)
    return model


def logits_to_metrics(y_true, y_prob, thresholds=0.5, label_names=None, out_dir=None, prefix=""):
    """
    y_true: (N,C) 0/1
    y_prob: (N,C) [0,1]
    thresholds: float or list per-class
    """
    os.makedirs(out_dir, exist_ok=True) if out_dir else None
    N, C = y_true.shape
    if isinstance(thresholds, (list, tuple, np.ndarray)) and len(thresholds)==C:
        thr = np.array(thresholds, dtype=float)
    else:
        thr = np.full(C, float(thresholds), dtype=float)

    y_pred = (y_prob >= thr).astype(np.uint8)

    # Accuracy（subset-accuracy 不適合 multilabel，這裡給 micro accuracy）
    acc = accuracy_score(y_true.reshape(-1), y_pred.reshape(-1))

    # Precision/Recall/F1
    p_c, r_c, f1_c, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    # ROC-AUC / PR-AUC（需要概率）
    auc_roc_c = []
    ap_c = []
    for j in range(C):
        try:
            auc_roc_c.append(roc_auc_score(y_true[:, j], y_prob[:, j]))
        except ValueError:
            auc_roc_c.append(np.nan)
        try:
            ap_c.append(average_precision_score(y_true[:, j], y_prob[:, j]))
        except ValueError:
            ap_c.append(np.nan)
    auc_roc_macro = np.nanmean(auc_roc_c)
    ap_macro = np.nanmean(ap_c)

    summary = {
        "acc_micro": float(acc),
        "precision_micro": float(p_micro),
        "recall_micro": float(r_micro),
        "f1_micro": float(f1_micro),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "roc_auc_macro": float(auc_roc_macro),
        "pr_auc_macro": float(ap_macro),
        "thresholds": thr.tolist(),
    }

    # per-class table
    if label_names is None:
        label_names = [f"c{j}" for j in range(C)]
    per_class = pd.DataFrame({
        "label": label_names,
        "precision": p_c,
        "recall": r_c,
        "f1": f1_c,
        "roc_auc": auc_roc_c,
        "pr_auc": ap_c,
        "threshold": thr
    })
    if out_dir:
        per_class.to_csv(os.path.join(out_dir, f"{prefix}per_class_metrics.csv"), index=False)
        with open(os.path.join(out_dir, f"{prefix}summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary, per_class


def sweep_threshold(y_true, y_prob, label_names, out_dir, steps=19):
    """
    掃一個全域門檻，回傳最佳 F1_macro 與對應門檻。
    """
    os.makedirs(out_dir, exist_ok=True)
    thrs = np.linspace(0.05, 0.95, steps)
    records = []
    for t in thrs:
        s, _ = logits_to_metrics(y_true, y_prob, thresholds=t, label_names=label_names)
        records.append({"threshold": float(t), "f1_macro": s["f1_macro"], "f1_micro": s["f1_micro"]})
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(out_dir, "threshold_sweep.csv"), index=False)
    best_idx = df["f1_macro"].idxmax()
    return float(df.loc[best_idx, "threshold"]), df


def plot_roc_pr(y_true, y_prob, label_names, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    from sklearn.metrics import roc_curve, precision_recall_curve, auc
    C = y_true.shape[1]
    for j in range(C):
        try:
            fpr, tpr, _ = roc_curve(y_true[:, j], y_prob[:, j])
            roc_auc = auc(fpr, tpr)
            plt.figure()
            plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
            plt.plot([0,1],[0,1],'--')
            plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"ROC - {label_names[j]}")
            plt.legend(loc="lower right")
            plt.savefig(os.path.join(out_dir, f"roc_{label_names[j]}.png"), dpi=120, bbox_inches="tight")
            plt.close()
        except Exception:
            pass
        try:
            prec, rec, _ = precision_recall_curve(y_true[:, j], y_prob[:, j])
            ap = average_precision_score(y_true[:, j], y_prob[:, j])
            plt.figure()
            plt.plot(rec, prec, label=f"AP={ap:.3f}")
            plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"PR - {label_names[j]}")
            plt.legend(loc="lower left")
            plt.savefig(os.path.join(out_dir, f"pr_{label_names[j]}.png"), dpi=120, bbox_inches="tight")
            plt.close()
        except Exception:
            pass


def reliability_plot(y_true, y_prob, out_path, bins=10):
    """
    簡單校準曲線（多標籤 micro）：把所有類別視為一個二元集合做可靠度曲線。
    """
    conf = y_prob.reshape(-1)
    lab  = y_true.reshape(-1)
    edges = np.linspace(0, 1, bins+1)
    idx = np.digitize(conf, edges) - 1
    xs, ys, ns = [], [], []
    for b in range(bins):
        sel = (idx == b)
        if sel.sum() == 0:
            xs.append((edges[b]+edges[b+1])/2)
            ys.append(np.nan)
            ns.append(0)
            continue
        xs.append((edges[b]+edges[b+1])/2)
        ys.append(lab[sel].mean())
        ns.append(int(sel.sum()))
    plt.figure()
    plt.plot([0,1],[0,1],'--', label="perfect")
    plt.plot(xs, ys, marker="o", label="observed")
    plt.xlabel("predicted probability"); plt.ylabel("empirical positive rate")
    plt.title("Reliability (micro, all labels)")
    plt.legend()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    # 也存成 csv
    pd.DataFrame({"bin_center": xs, "empirical_pos": ys, "count": ns}).to_csv(
        out_path.replace(".png",".csv"), index=False
    )


def confusion_counts(y_true, y_pred, label_names, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    C = y_true.shape[1]
    rows = []
    for j in range(C):
        yt, yp = y_true[:, j], y_pred[:, j]
        TP = int(((yt==1)&(yp==1)).sum())
        FP = int(((yt==0)&(yp==1)).sum())
        FN = int(((yt==1)&(yp==0)).sum())
        TN = int(((yt==0)&(yp==0)).sum())
        rows.append({"label": label_names[j], "TP":TP, "FP":FP, "FN":FN, "TN":TN})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "confusion_per_class.csv"), index=False)


def main():
    ap = argparse.ArgumentParser("Multilabel evaluator")
    ap.add_argument("--config", required=True)
    ap.add_argument("--images_root", required=True)
    ap.add_argument("--folds_dir", required=True)
    ap.add_argument("--fold_index", type=int, default=1)
    ap.add_argument("--ckpt", required=True, help="模型權重 .pt")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--out_dir", default="eval_out")
    ap.add_argument("--per_class_threshold", action="store_true",
                    help="為每個類別各自掃門檻（尋找 per-class F1 最佳），預設為單一全域門檻")
    args = ap.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    label_names = cfg["data"]["label_cols"]

    # 讀 checkpoint，若裡面存了 args/use_regions/region_heads 就沿用
    ckpt = load_ckpt(args.ckpt)
    use_regions = False
    region_heads = cfg["model"].get("region_heads", None)
    if "args" in ckpt and isinstance(ckpt["args"], dict):
        use_regions = bool(ckpt["args"].get("use_regions", False))
    if region_heads is None and "config" in ckpt:
        # 若訓練時把 region_heads 寫進 ckpt["config"]
        region_heads = ckpt["config"].get("model", {}).get("region_heads", None)

    ds_val = build_dataset(cfg, args.images_root, args.folds_dir, args.fold_index, use_regions)
    loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # 建模並載權重
    model = build_model_from_cfg(cfg, use_regions, label_names, region_heads, device=device)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    # 推論
    y_true_list, y_prob_list, paths = [], [], []
    with torch.no_grad():
        for xb, yb in tqdm(loader, desc="Evaluating"):
            xb = xb.to(device, non_blocking=True)
            yb = yb.numpy()
            logits = model(xb)
            prob = torch.sigmoid(logits).cpu().numpy()
            y_true_list.append(yb)
            y_prob_list.append(prob)
    y_true = np.concatenate(y_true_list, axis=0).astype(np.uint8)
    y_prob = np.concatenate(y_prob_list, axis=0).astype(np.float32)

    os.makedirs(args.out_dir, exist_ok=True)
    # 1) 門檻掃描（全域）
    best_thr, thr_df = sweep_threshold(y_true, y_prob, label_names, args.out_dir, steps=19)
    thr_df.to_csv(os.path.join(args.out_dir, "threshold_sweep_global.csv"), index=False)

    # 2) 如果要 per-class 門檻
    if args.per_class_threshold:
        per_thr = []
        for j, name in enumerate(label_names):
            best_t = 0.5
            best_f1 = -1
            for t in np.linspace(0.05, 0.95, 19):
                y_pred_j = (y_prob[:, j] >= t).astype(np.uint8)
                p,r,f1,_ = precision_recall_fscore_support(y_true[:, j], y_pred_j, average="binary", zero_division=0)
                if f1 > best_f1:
                    best_f1, best_t = f1, t
            per_thr.append(best_t)
        thresholds = per_thr
    else:
        thresholds = best_thr

    # 3) 完整指標（用最佳門檻）
    summary, per_class = logits_to_metrics(y_true, y_prob, thresholds=thresholds,
                                           label_names=label_names, out_dir=args.out_dir, prefix="")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # 4) 產出預測 CSV（方便分析）
    #    注意：這裡不含 image 路徑，若你想加，請把 TongueCSVSet/RegionAwareCSVSet 回傳也帶 path（可自行擴）
    pred_bin = (y_prob >= (np.array(thresholds) if isinstance(thresholds, list) else thresholds)).astype(np.uint8)
    df_pred = pd.DataFrame(y_prob, columns=[f"prob_{n}" for n in label_names])
    df_true = pd.DataFrame(y_true, columns=[f"y_{n}" for n in label_names])
    df_bin  = pd.DataFrame(pred_bin, columns=[f"pred_{n}" for n in label_names])
    pd.concat([df_true, df_pred, df_bin], axis=1).to_csv(os.path.join(args.out_dir, "predictions.csv"), index=False)

    # 5) 混淆統計（每類 TP/FP/FN/TN）
    y_pred = pred_bin
    confusion_counts(y_true, y_pred, label_names, args.out_dir)

    # 6) ROC/PR 曲線（每類）
    plot_roc_pr(y_true, y_prob, label_names, args.out_dir)

    # 7) 校準曲線（micro）
    reliability_plot(y_true, y_prob, os.path.join(args.out_dir, "reliability.png"), bins=10)

    print(f"[Done] results saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
