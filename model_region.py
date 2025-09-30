# model_region.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
from torchvision import models


# --------- 工具：建立 backbone，輸出 feature map 與通道數 C ---------
def build_backbone(name="resnet18", pretrained=True):
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        C = 512
    elif name == "resnet34":
        m = models.resnet34(weights=models.ResNet34_Weights.DEFAULT if pretrained else None)
        C = 512
    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        C = 2048
    else:
        raise ValueError(f"unknown backbone: {name}")

    # 砍掉 avgpool & fc，只保留 conv trunk
    layers = [
        m.conv1, m.bn1, m.relu, m.maxpool,
        m.layer1, m.layer2, m.layer3, m.layer4
    ]
    return nn.Sequential(*layers), C


# --------- 工具：Mask-Guided Pooling（支援多遮罩，回傳拼接特徵） ---------
class MaskGuidedPool(nn.Module):
    def __init__(self, pool="avg"):
        super().__init__()
        assert pool in ["avg", "sum"]
        self.pool = pool

    def forward(self, feat: torch.Tensor, masks: Optional[torch.Tensor]):
        """
        feat:  (B,C,h,w)
        masks: (B,K,H,W) or None; 會自動下採樣到 (h,w)
        回傳：
          - pooled_all: 若 masks==None -> (B,C)
                        若 masks 有 K -> (B, C*K)（每個遮罩各自 pool 後拼接）
          - list_feats: 若有 K -> list[ (B,C) ]；若無 -> [ (B,C) ]
        """
        B, C, h, w = feat.shape
        if masks is None or masks.shape[1] == 0:
            # 沒遮罩 -> 全域 avg pool
            pooled = F.adaptive_avg_pool2d(feat, 1).view(B, C)
            return pooled, [pooled]

        K = masks.shape[1]
        # 下採樣遮罩到特徵尺寸
        m = F.interpolate(masks.float(), size=(h, w), mode="bilinear", align_corners=False)
        m = (m > 0.5).float()  # 二值化
        # 避免零面積
        eps = 1e-6
        feats = []
        for k in range(K):
            mk = m[:, k:k+1, :, :]                 # (B,1,h,w)
            area = mk.sum(dim=[2, 3]) + eps        # (B,1)
            masked = feat * mk                      # (B,C,h,w)
            if self.pool == "avg":
                x = masked.sum(dim=[2, 3]) / area   # (B,C)
            else:
                x = masked.sum(dim=[2, 3])
            feats.append(x)
        pooled_all = torch.cat(feats, dim=1)        # (B, C*K)
        return pooled_all, feats                    # feats: list of (B,C)


# --------- 主體：RegionAwareNet（支援「每區域一個 head」或「共用 head」） ---------
class RegionAwareNet(nn.Module):
    """
    兩種模式：
      1) 共用 head（預設）：只要給 num_classes 即可。
      2) 區域專屬 head：另外給 label_names 與 region_heads（由 config 指定）。
         - region_heads: dict[str, list[str]]，key=區域名（'whole','body','edge','coat','root','center' 等），
           value=該 head 要預測的標籤名列表（必須出現在 label_names）。
         - 同一標籤可被多個 head 預測；整合時取各 head 該標籤 logit 的 max。
    遮罩通道順序（與你的 dataset_region.py 對齊）：[coat, body, edge, root, center]
    """
    REGION_ORDER = ["coat", "body", "edge", "root", "center"]

    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet18",
        pretrained: bool = True,
        dropout: float = 0.1,
        # 區域多頭模式參數：
        label_names: Optional[List[str]] = None,
        region_heads: Optional[Dict[str, List[str]]] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_p = float(dropout)
        self.backbone, self.C = build_backbone(backbone, pretrained=pretrained)
        self.pool = MaskGuidedPool(pool="avg")

        # --- 模式判斷 ---
        self.use_region_heads = (label_names is not None) and (region_heads is not None)
        if self.use_region_heads:
            self.label_names = list(label_names)
            if len(self.label_names) != num_classes:
                raise ValueError("num_classes 與 label_names 長度不一致")
            self.name2idx = {n: i for i, n in enumerate(self.label_names)}
            # 檢查 region_heads 合法性
            self.region_heads_spec = {}
            for region, names in region_heads.items():
                idxs = []
                for n in names:
                    if n not in self.name2idx:
                        raise ValueError(f"region_heads 裡的標籤 {n} 不在 label_names")
                    idxs.append(self.name2idx[n])
                self.region_heads_spec[region] = sorted(list(set(idxs)))  # 去重+排序

            # 建立各區域 head（Linear/MLP）
            self.region_mlps = nn.ModuleDict()
            for region, out_indices in self.region_heads_spec.items():
                out_dim = len(out_indices)
                self.region_mlps[region] = self._make_head(self.C, out_dim)

            # 也做一個「whole」head（可選）：若 spec 有 'whole' 就在 forward 用全域池化
            if "whole" in self.region_heads_spec and "whole" not in self.region_mlps:
                self.region_mlps["whole"] = self._make_head(self.C, len(self.region_heads_spec["whole"]))

            # 方便查合：反向映射 label_idx -> 哪些 head 會輸出它
            self.label_to_regions = {i: [] for i in range(self.num_classes)}
            for region, idxs in self.region_heads_spec.items():
                for i in idxs:
                    self.label_to_regions[i].append(region)
        else:
            # 傳統共用 head：對 (C*K) 或 (C) 做一個 MLP
            self.head = None  # 延遲建立

    def _make_head(self, in_dim, out_dim):
        hidden = 512 if in_dim >= 512 else max(128, in_dim // 2)
        return nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(hidden, out_dim),
        )

    # 取得各「命名區域」對應到 masks 的第幾個通道
    def _region_to_mask_idx(self):
        # dataset_region.py 的順序：[coat, body, edge, root, center]
        return {name: i for i, name in enumerate(self.REGION_ORDER)}

    def forward(self, x):
        """
        x: (B, 3+K, H, W)，K 可為 0~5
        回傳：
          logits: (B, num_classes)
        """
        if x.shape[1] > 3:
            rgb, masks = x[:, :3], x[:, 3:]
        else:
            rgb, masks = x, None

        feat = self.backbone(rgb)               # (B,C,h,w)

        if self.use_region_heads:
            # ------ 多頭模式：對各區域取特徵，丟給對應 head，最後整合 ------
            B = feat.size(0)
            # 先取全域（whole）特徵
            whole_feat = F.adaptive_avg_pool2d(feat, 1).view(B, self.C)  # (B,C)

            # 針對已知順序的遮罩做池化（可為空）
            _, region_feat_list = self.pool(feat, masks)  # list of (B,C) 對應 masks 的順序
            # 建一個 region_name -> (B,C) 的字典
            region_name_to_feat = {}
            order_map = self._region_to_mask_idx()
            for name, idx in order_map.items():
                if (masks is not None) and (masks.shape[1] > idx):
                    region_name_to_feat[name] = region_feat_list[idx]
                else:
                    # 如果該遮罩不存在，先跳過；使用者若在 region_heads 指定了它，就用 whole_feat 代替（退化）
                    region_name_to_feat[name] = None

            # 準備收集各 head 的輸出
            # 為了易於整合：先建一個字典 {label_idx: list[tensor(B,)]}，再對同 label 取 max
            per_label_logits = {i: [] for i in range(self.num_classes)}

            # 逐 head 計算
            for region, out_indices in self.region_heads_spec.items():
                head = self.region_mlps[region]
                # 選擇該 head 的輸入特徵
                if region == "whole":
                    in_feat = whole_feat
                else:
                    rf = region_name_to_feat.get(region, None)
                    in_feat = rf if rf is not None else whole_feat  # 沒對應遮罩時退化成 whole

                # 確保 head 與特徵在同裝置
                if head[0].weight.device != in_feat.device:
                    head = head.to(in_feat.device)
                    self.region_mlps[region] = head  # 回寫（只第一次會搬運）

                out = head(in_feat)  # (B, out_dim)
                # 把 out 的每一維對應到全域 label 的正確 index
                for j, lab_idx in enumerate(out_indices):
                    per_label_logits[lab_idx].append(out[:, j])

            # 把每個 label 收到的多個 logits 做融合（max / mean）
            out_logits = []
            for lab_idx in range(self.num_classes):
                if len(per_label_logits[lab_idx]) == 0:
                    # 這個 label 沒有任何 head 輸出 -> 給一個常數 0 logits（等於 p=0.5 的無偏置）
                    out_logits.append(torch.zeros(B, device=feat.device))
                elif len(per_label_logits[lab_idx]) == 1:
                    out_logits.append(per_label_logits[lab_idx][0])
                else:
                    # 取 element-wise max（你也可改成 torch.stack(...).mean(dim=0)）
                    stacked = torch.stack(per_label_logits[lab_idx], dim=0)  # (H,B)
                    out_logits.append(stacked.max(dim=0).values)            # (B,)

            logits = torch.stack(out_logits, dim=1)  # (B,num_classes)
            return logits

        else:
            # ------ 傳統單 head：把所有區域特徵 concat 後再 MLP ------
            pooled_all, _ = self.pool(feat, masks)  # (B, C*K) 或 (B, C)
            in_dim = pooled_all.shape[1]
            if (self.head is None) or (getattr(self.head[0], "in_features", None) != in_dim):
                self.head = self._make_head(in_dim, self.num_classes)
                self.head = self.head.to(pooled_all.device)

            logits = self.head(pooled_all)
            return logits
