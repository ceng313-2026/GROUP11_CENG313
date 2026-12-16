"""Model definitions.

Owner: Can

- MIPNet (B2): pretrained 2D CNN on maximum intensity projections from 3 views, 14 outputs
- B1-DICOM: LightGBM per label on DICOM header features (src.data.header_features), our Kaggle submission
- Net3D (main model): 3D CNN on the whole volume, 14 outputs and an auxiliary localizer heatmap
"""
import lightgbm as lgb
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.utils import LABEL_COLS, LOCATION_COLS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class MIPNet(nn.Module):
    """B2: one ResNet18 looks at the axial, coronal and sagittal MIP; the 3 feature vectors are joined
    and mapped to 14 logits (LABEL_COLS order).

    The same ResNet (shared weights) is used for all 3 views: the views look alike (vessels on a dark
    background), and sharing keeps the model small for about 3,500 training series.
    Inputs are uint8 tensors (batch, 3, H, W) from src.data.make_mips(); the 3 channels take the place
    of the RGB channels the ResNet was pretrained on.
    """

    def __init__(self, pretrained=True, dropout=0.3):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = torchvision.models.resnet18(weights=weights)
        n_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * n_features, len(LABEL_COLS)))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, axial, coronal, sagittal):
        features = [self.backbone((view.float() / 255 - self.mean) / self.std) for view in (axial, coronal, sagittal)]
        return self.head(torch.cat(features, dim=1))


# Same settings as B1-LGBM in notebooks/03_baselines.ipynb: small trees and a high minimum leaf size,
# because some labels have few positives.
B1_LGBM_PARAMS = dict(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=50,
                      subsample=0.8, subsample_freq=1, random_state=0, verbose=-1)


def fit_b1_dicom(features, labels):
    """B1-DICOM: one LightGBM per label on the header features (columns of src.data.HEADER_FEATURES).

    B1 uses age, sex and modality from train.csv, which does not exist for the hidden test series.
    B1-DICOM reads the same information, and a few tags that tell the MR types apart, from the header.
    Missing tags are NaN, LightGBM learns which side of a split they go to.
    Returns {label: model}.
    """
    return {col: lgb.LGBMClassifier(**B1_LGBM_PARAMS).fit(features, labels[col]) for col in LABEL_COLS}


def predict_b1_dicom(models, features):
    """Probabilities of fit_b1_dicom() models, a DataFrame with LABEL_COLS columns."""
    return pd.DataFrame({col: models[col].predict_proba(features)[:, 1] for col in LABEL_COLS}, index=features.index)


class ResBlock3d(nn.Module):
    """Two 3x3x3 convolutions with a shortcut (ResNet basic block). stride 2 halves every side."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.shortcut = nn.Identity() if stride == 1 and in_ch == out_ch else nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm3d(out_ch))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class Net3D(nn.Module):
    """Main model: a small 3D ResNet, trained from scratch, on the whole downsampled volume.

    Input: uint8 tensor (batch, in_ch, D, H, W), e.g. (B, 2, 80, 96, 96) from src.train_3d.load_volumes()
    (channel 0: mean of 2x2x2 blocks, channel 1: their maximum).
    Output: (logits, heatmap)
      logits:  (B, 14) in LABEL_COLS order, from the average and maximum of the deepest features
               and (heat_peaks=True) the peaks of the heatmap
      heatmap: (B, 13, D/4, H/4, W/4) logits, one channel per location in LOCATION_COLS order. It is
               trained to be high at the localizer points (auxiliary task, src.train_3d.heatmap_loss).

    The heatmap is the sum of 1x1x1 convolutions on the features of stages 2, 3 and 4 (the deeper
    ones upsampled), like a small feature pyramid. So the deep features that the classifier uses
    must also say where the aneurysm is, not only the shallow ones.

    heat_peaks: the classifier also gets the highest value of every heatmap channel (13 numbers) and
    the highest value over all channels. In the first run (fold 0, without peaks) the heatmap found
    the aneurysm in 62% of the series, but the classifier only saw the mean and maximum of the whole
    volume's features, where a 5 mm finding is lost. The peaks pass "something that looks like an
    aneurysm is here" straight to the decision.
    """

    def __init__(self, in_ch=2, widths=(16, 32, 64, 128, 256), blocks=(1, 2, 2, 1), dropout=0.3, heat_peaks=True):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(in_ch, widths[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm3d(widths[0]), nn.ReLU(inplace=True))
        self.stages = nn.ModuleList()
        for i, n in enumerate(blocks):  # every stage starts with stride 2
            layers = [ResBlock3d(widths[i], widths[i + 1], stride=2)]
            layers += [ResBlock3d(widths[i + 1], widths[i + 1]) for _ in range(n - 1)]
            self.stages.append(nn.Sequential(*layers))
        n_loc = len(LOCATION_COLS)
        self.heat_heads = nn.ModuleList([nn.Conv3d(widths[i], n_loc, 1, bias=i == 2) for i in (2, 3, 4)])
        # Start with a 1% chance at every cell: almost all cells are empty (focal loss, as in CenterNet).
        # Small weights, so that the random features do not push some cells far above 1% at the start.
        for head in self.heat_heads:
            nn.init.normal_(head.weight, std=0.001)
        nn.init.constant_(self.heat_heads[0].bias, -4.6)
        self.heat_peaks = heat_peaks
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * widths[-1] + (n_loc + 1 if heat_peaks else 0), len(LABEL_COLS))

    def forward(self, x):
        x = self.stem(x.float() / 255)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        # features[1]: stride 4, features[2]: stride 8, features[3]: stride 16
        size = features[1].shape[2:]
        heatmap = sum(F.interpolate(head(f), size=size, mode="trilinear", align_corners=False) if i else head(f)
                      for i, (head, f) in enumerate(zip(self.heat_heads, features[1:])))
        inputs = [self.dropout(torch.cat([x.mean(dim=(2, 3, 4)), x.amax(dim=(2, 3, 4))], dim=1))]
        if self.heat_peaks:
            peaks = heatmap.flatten(2).amax(dim=2)  # (B, 13): highest cell of every location channel
            inputs += [peaks, peaks.amax(dim=1, keepdim=True)]
        return self.fc(torch.cat(inputs, dim=1)), heatmap
