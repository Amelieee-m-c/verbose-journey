# quick_probe.py
import os, yaml
from dataset_region import RegionAwareCSVSet

cfg = yaml.safe_load(open("configs/example.yaml", "r", encoding="utf-8"))
cols = cfg["data"]["label_cols"]; size = cfg["data"].get("img_size", 256)
ctm = cfg["data"].get("col_tongue_mask", "tongue_mask_path")
ccm = cfg["data"].get("col_coat_mask",   "coat_mask_path")
cbm = cfg["data"].get("col_body_mask",   "body_mask_path")

ds = RegionAwareCSVSet(
    csv_path=os.path.join(".", "train_fold", "train_fold1.csv"),
    images_root="./images", label_cols=cols, img_size=size, train=False,
    col_tongue_mask=ctm, col_coat_mask=ccm, col_body_mask=cbm
)
x, _ = ds[0]
print("x.shape =", tuple(x.shape), " -> K =", x.shape[0]-3)
