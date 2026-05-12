"""EEGNet reference script with detailed comments.

This file documents the EEGNet feature-selection pipeline used in the thesis
project. It is intentionally verbose: the goal is not to create the shortest
possible training script, but to make every important decision visible.

How to read this file
---------------------
The original experiments were written as notebooks. This reference file keeps
that notebook-like structure with `# %%` markers, so it can be opened as a
regular Python script or as notebook-style cells in editors that support it.

Data sources
------------
The preprocessed project data (`cut_data`, normalized EEG arrays, and manifests)
are stored externally in the project Google Drive folder:
https://drive.google.com/drive/folders/1haK5k7ednrD0RoFUJob3cUa5dFKBPesp

The original public dataset is Move4AS: A Multimodal Dataset Addressing Motor
Function in Autism, available from Figshare:
https://springernature.figshare.com/articles/dataset/Move4AS_A_Multimodal_Dataset_Addressing_Motor_Function_in_Autism/28296518

Why similar code appears in several project files
-------------------------------------------------
Many experiment files repeat the same setup on purpose. Each notebook/script is
self-contained: it loads the data, defines the model, creates subject-aware
splits, trains, and evaluates. This makes it easier to compare experiments and
to reproduce one result without depending on hidden state from another file.

Pipeline overview
-----------------
1. Mount Google Drive and locate the normalized EEG segment files.
2. Read the manifest CSV, which contains file paths, subject IDs, activity
   labels, and diagnostic labels.
3. Remove labels that are not part of the binary task.
4. Optionally keep only walk or only dance segments.
5. Exclude manually selected subjects when needed.
6. Convert the diagnostic label into a binary target:
   0 = non-autistic, 1 = autistic.
7. Load each `.npy` EEG segment, check that it has the expected shape, and
   apply a Butterworth bandpass filter.
8. Select the requested EEG channels.
9. Split data by subject with StratifiedGroupKFold. This is important because
   segments from the same subject must not appear in both train and test sets.
10. Train EEGNet with BCEWithLogitsLoss.
11. Save the best validation checkpoints and optionally add an SWA model.
12. Convert logits to probabilities, choose a threshold, and compute metrics.

Subject selection note
----------------------
Some non-autistic control subjects are excluded in the final ASD-vs-control
experiments. In preliminary experiments, these subjects repeatedly destabilized
classification performance. A separate non-autistic subgroup analysis showed
that the excluded controls formed a systematically distinguishable subgroup,
not just arbitrary noisy samples. Because the thesis focuses on ASD-vs-control
classification rather than within-control variability, the final experiments
use the more homogeneous included control subset.

Included controls:
    S11, S16, S17, S19, S2, S3, S8, S18, S20

Excluded controls:
    S12, S14, S7, S5, S6, S15, S13, S9, S1, S10, S4

The full explanation is in thesis section 4.4.6 and Appendix A.6.

Manifest labels and outputs
---------------------------
`label_0_meaning` stores the activity label, such as walk or dance.
`label_2_meaning` is converted into the binary target used for training:
0 = non-autistic, 1 = autistic.

The experiment produces fold-level metrics, confusion matrices, classification
reports, split tables, summary tables, and segment-level prediction tables.

Main boolean switches and what they change
------------------------------------------
USE_ONLY_WALK:
    If True, only rows where `label_0_meaning == "walk"` are kept.
    If False, walk data are not selected by this flag. When both
    USE_ONLY_WALK and USE_ONLY_DANCE are False, both activities can remain.

USE_ONLY_DANCE:
    If True, only rows where `label_0_meaning == "dance"` are kept.
    This is useful for checking whether the classifier behaves differently on
    dance-only data. Do not set both USE_ONLY_WALK and USE_ONLY_DANCE to True,
    because the second filter would overwrite/contradict the first intention.

ALL_CHANNELS_ALL_FREQS:
    If True, the script loops over every entry in CHANNELS_TO_TEST and every
    frequency band in FREQ_BANDS_TO_TEST. This is the feature-selection/search
    mode and can take much longer.
    If False, the script runs only the default SELECTED_CHANNELS with LOWCUT
    and HIGHCUT. This is faster and is used when a final configuration is
    already chosen.

USE_POS_WEIGHT:
    If True, BCEWithLogitsLoss receives a positive-class weight calculated from
    the training fold. This can help when autistic/non-autistic classes are
    imbalanced, because mistakes on the minority positive class become more
    expensive.
    If False, both classes contribute to the loss without this extra weighting.

USE_DROPOUT2D:
    If True, EEGNet uses spatial/channel-style Dropout2d inside convolutional
    blocks. This can regularize feature maps more aggressively.
    If False, standard Dropout is used. This is often simpler and less
    disruptive for small datasets.

USE_SWA:
    If True, Stochastic Weight Averaging keeps an averaged version of model
    weights near the end of training. This can make the final model smoother and
    more stable across folds.
    If False, only the normal trained checkpoints are used.

USE_FIXED_THRESHOLD:
    If True, probabilities are converted to class labels with FIXED_THRESHOLD.
    This makes experiments easier to compare because the threshold is constant.
    If False, the threshold is chosen on the validation fold using
    find_best_threshold.

Architecture summary: EEGNet
----------------------------
EEGNet is a compact convolutional neural network designed for EEG signals.
The input shape is [batch, 1, channels, time].

1. Temporal convolution:
   Learns frequency-like temporal filters over the time axis. This is similar
   to learning band-specific signal patterns directly from the data.

2. Depthwise spatial convolution:
   Learns spatial filters across EEG electrodes. Because groups=F1, each
   temporal filter gets its own spatial projection. This is efficient and keeps
   the number of parameters small.

3. Separable convolution:
   First applies depthwise temporal filtering, then a pointwise 1x1 convolution
   to mix features. This captures richer temporal patterns without making the
   model too large.

4. Pooling and dropout:
   Pooling shortens the time dimension and dropout reduces overfitting, which
   matters because EEG datasets are usually small.

5. Linear classifier:
   The final features are flattened and mapped to one logit. The logit is
   passed through sigmoid only during metric calculation, because
   BCEWithLogitsLoss expects raw logits during training.

Important hyperparameters
-------------------------
LOWCUT / HIGHCUT:
    Frequency band used by the Butterworth bandpass filter.

SELECTED_CHANNELS:
    EEG channel indices used for the current run. Fewer channels can reduce
    noise and model complexity; more channels can preserve more information.

BATCH_SIZE:
    Number of segments per optimizer step.

DROPOUT_RATE:
    Probability of dropping activations during training.

KERN_LENGTH:
    Temporal convolution kernel length in EEGNet.

F1_CH:
    Number of first-stage temporal filters.

D:
    Depth multiplier. Controls how many spatial filters are learned for each
    temporal filter. F2 is usually F1_CH * D.

MAX_EPOCHS / PATIENCE:
    Upper training limit and early-stopping patience.

SWA_START / SWA_LR:
    When SWA begins and which learning rate it uses after that point.
"""


# %% Notebook cell 0
from google.colab import drive
import os
import subprocess

drive.mount("/content/drive")

DRIVE_PROJECT_DIR = "/content/drive/MyDrive/diplom"
ZIP_PATH = "/content/drive/MyDrive/diplom/raw_normalized_zscore_per_subject_and_channel__TEST.zip"
LOCAL_PROJECT_DIR = "/content/diplom"
LOCAL_DATA_DIR = "/content/diplom/raw_normalized_zscore_per_subject_and_channel__TEST"

os.makedirs(LOCAL_PROJECT_DIR, exist_ok=True)

if not os.path.exists(LOCAL_DATA_DIR):
    print("Unzipping dataset to local Colab disk...")
    # Notebook shell command converted to Python for script syntax.
    subprocess.run(["unzip", "-q", ZIP_PATH, "-d", LOCAL_PROJECT_DIR], check=True)
else:
    print("Dataset already unzipped.")

manifest_path = "/content/diplom/raw_normalized_zscore_per_subject_and_channel__TEST/MASTER_manifest_RAW_NORMALIZED.csv"
base_dir = LOCAL_PROJECT_DIR

print("Manifest exists:", os.path.exists(manifest_path))
print("Local data dir exists:", os.path.exists(LOCAL_DATA_DIR))
print("Base dir:", base_dir)

# Print a small preview of available segment files.
subprocess.run(f'find "{LOCAL_PROJECT_DIR}" -name "*.npy" | head', shell=True, check=False)
# Count extracted segment files.
subprocess.run(f'find "{LOCAL_PROJECT_DIR}" -name "*.npy" | wc -l', shell=True, check=False)

import copy
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

from scipy.signal import butter, filtfilt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedGroupKFold

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

SEED = 42

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

seed_everything(SEED)

USE_ONLY_WALK = False
USE_ONLY_DANCE = False

LOWCUT = 13
HIGHCUT = 35
FS = 250
SAMPLES = 750

N_SPLITS = 5

CHANNEL_NAMES = [
    "Fp1", "Fp2", "F3", "Fz", "F4", "T7", "C3", "Cz",
    "C4", "T8", "P3", "Pz", "P4", "P04"
]


#SELECTED_CHANNELS = [0, 3, 6, 1, 7]
SELECTED_CHANNELS = [0, 1, 2, 3, 4]
#SELECTED_CHANNELS = [0, 1, 3, 6, 7]
SELECTED_CHANNELS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

SELECTED_CHANNEL_NAMES = [CHANNEL_NAMES[i] for i in SELECTED_CHANNELS]

# Set to False to run only with default/selected channels and frequency band
ALL_CHANNELS_ALL_FREQS = True # Reverted to original value

FREQ_BANDS_TO_TEST = [
    (1, 4),     # Delta
    (4, 8),     # Theta
    (8, 13),    # Alpha
    (13, 30),   # Beta
    (30, 45),   # Low gamma
    (1, 30),    # Broad non-gamma
    (1, 45),    # Full band
    (13, 35),   # Motor/social beta-low gamma
]

CHANNELS_TO_TEST = {
    "All_14": list(range(len(CHANNEL_NAMES))),
    "Frontal": [0, 1, 2, 3, 4],
    "Central": [6, 7, 8],
    "Parietal_Occipital": [10, 11, 12, 13],
    "Socio_Motor_Network": [0, 1, 3, 6, 7],
    "Mirror_Neuron_System": [6, 7, 8, 5, 9],
    "Cognitive_Control": [0, 1, 2, 4, 3],
}



BATCH_SIZE = 32 # Reverted to original value
LR = 1e-4 # Reverted to original value
WEIGHT_DECAY = 1e-4 # Reverted to original value
DROPOUT_RATE = 0.6 # Reverted to original value
KERN_LENGTH = 64
F1_CH = 8 # Reverted to original value
D = 2 # Reverted to original value
USE_POS_WEIGHT = True
USE_DROPOUT2D = False # Reverted to original value

MAX_EPOCHS = 80 # Reverted to original value
PATIENCE = 10 # Reverted to original value

USE_SWA = True
SWA_START = 0.75
SWA_LR = 5e-5

ENSEMBLE_TOP_K = 3

# Set to False to find optimal threshold later
USE_FIXED_THRESHOLD = True # Reverted to original value
FIXED_THRESHOLD = 0.62

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

df = pd.read_csv(manifest_path)

df = df[df["label_1"] != 2].reset_index(drop=True)

if USE_ONLY_DANCE:
    df = df[df["label_0_meaning"] == "dance"][["filepath", "subject", "label_2_meaning"]].reset_index(drop=True)

if USE_ONLY_WALK:
    df = df[df["label_0_meaning"] == "walk"][["filepath", "subject", "label_2_meaning"]].reset_index(drop=True)

# Exclude specified subjects

subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6", "S15", "S13", "S9", "S1", "S10", "S4"]

df = df[~df["subject"].isin(subjects_to_exclude)].reset_index(drop=True)

df["target"] = (df["label_2_meaning"] == "autistic").astype(np.float32)

print("Remaining segments:", len(df))
print("Remaining subjects:", df["subject"].nunique())
print("Class counts:")
print(df["target"].value_counts())

subject_level_df = (
    df.groupby("subject", as_index=False)
      .agg(target=("target", "first"))
)

print("Subject-level class counts:")
print(subject_level_df["target"].value_counts())

print("\nExample filepath from CSV:")
print(df["filepath"].iloc[0])

example_fp = df["filepath"].iloc[0].replace(
    "data/raw_normalized_zscore_per_subject_and_channel",
    "raw_normalized_zscore_per_subject_and_channel__TEST"
)

example_full_path = os.path.join(base_dir, example_fp)

print("\nExample full path:")
print(example_full_path)
print("Exists:", os.path.exists(example_full_path))

if not os.path.exists(example_full_path):
    print("\nWARNING: Example .npy file was not found.")
    print("Showing several real .npy paths from local extracted folder:")
    # Print the first 20 segment files while debugging missing paths.
    subprocess.run(f'find "{LOCAL_PROJECT_DIR}" -name "*.npy" | head -20', shell=True, check=False)




# =========================
# filter
# =========================
def bandpass_filter(data, lowcut=1, highcut=45, fs=250, order=4):
    nyq = 0.5 * fs

    if lowcut <= 0:
        raise ValueError(f"lowcut must be > 0, got {lowcut}")
    if highcut >= nyq:
        raise ValueError(f"highcut must be < Nyquist ({nyq}), got {highcut}")
    if lowcut >= highcut:
        raise ValueError(f"lowcut must be < highcut, got {lowcut} >= {highcut}")

    low = lowcut / nyq
    high = highcut / nyq

    b, a = butter(order, [low, high], btype="band")
    filtered = np.zeros_like(data)

    for ch in range(data.shape[0]):
        filtered[ch] = filtfilt(b, a, data[ch])

    return filtered

# =========================
# preload cache
# =========================
def preload_filtered_data(dataframe, lowcut=8, highcut=13):
    cache = {}
    missing_files = 0
    bad_shape_files = 0

    for idx, row in dataframe.iterrows():
        fp = row["filepath"].replace(
            "data/raw_normalized_zscore_per_subject_and_channel",
            "raw_normalized_zscore_per_subject_and_channel__TEST"
        )
        full_path = os.path.join(base_dir, fp)

        if not os.path.exists(full_path):
            missing_files += 1
            if missing_files <= 10:
                print("Missing:", full_path)
            continue

        arr = np.load(full_path)

        if arr.shape != (14, 750):
            bad_shape_files += 1
            print("Skipped bad shape:", full_path, arr.shape)
            continue

        arr = bandpass_filter(arr, lowcut=lowcut, highcut=highcut, fs=FS)
        cache[idx] = arr.astype(np.float32)

    print("Missing files:", missing_files)
    print("Bad-shape files:", bad_shape_files)
    return cache



# =========================
# preload cache
# =========================
# Call preload_filtered_data with the default LOWCUT and HIGHCUT first
print("Preloading filtered data with default frequency band...")
data_cache = preload_filtered_data(df, lowcut=LOWCUT, highcut=HIGHCUT)
print("Cached arrays:", len(data_cache))

if len(data_cache) == 0:
    raise RuntimeError("No arrays were cached. Check manifest_path, base_dir, zip extraction, and filepath values in CSV.")

# =========================
# load dataset
# =========================
def load_dataset_from_cache(dataframe, cache, selected_channels=None):
    X = []
    y = []
    subjects_used = []

    for idx, row in dataframe.iterrows():
        if idx not in cache:
            continue

        arr = cache[idx]

        if selected_channels is not None:
            arr = arr[selected_channels, :]

        X.append(arr.astype(np.float32))
        y.append(row["target"])
        subjects_used.append(row["subject"])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    subjects_used = np.array(subjects_used)

    return X, y, subjects_used

# =========================
# dataset
# =========================
class EEGDataset(Dataset):
    def __init__(self, X, y, subjects):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.subjects = np.array(subjects)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.subjects[idx]

# =========================
# max norm layers
# =========================
class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, max_norm=None, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        if self.max_norm is not None:
            with torch.no_grad():
                self.weight.data = torch.renorm(
                    self.weight.data, p=2, dim=0, maxnorm=self.max_norm
                )
        return super().forward(x)

class LinearWithConstraint(nn.Linear):
    def __init__(self, *args, max_norm=None, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        if self.max_norm is not None:
            with torch.no_grad():
                self.weight.data = torch.renorm(
                    self.weight.data, p=2, dim=0, maxnorm=self.max_norm
                )
        return super().forward(x)

# =========================
# EEGNet
# =========================
class EEGNet(nn.Module):
    def __init__(
        self,
        chans,
        samples,
        kern_length=64,
        F1=8,
        D=2,
        F2=None,
        dropout_rate=0.5,
        use_dropout2d=False
    ):
        super().__init__()

        if F2 is None:
            F2 = F1 * D

        DropLayer = nn.Dropout2d if use_dropout2d else nn.Dropout

        self.block1 = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=F1,
                kernel_size=(1, kern_length),
                padding=(0, kern_length // 2),
                bias=False
            ),
            nn.BatchNorm2d(F1),
            Conv2dWithConstraint(
                in_channels=F1,
                out_channels=F1 * D,
                kernel_size=(chans, 1),
                groups=F1,
                bias=False,
                max_norm=1.0
            ),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            DropLayer(dropout_rate)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(
                in_channels=F1 * D,
                out_channels=F1 * D,
                kernel_size=(1, 16),
                padding=(0, 8),
                groups=F1 * D,
                bias=False
            ),
            nn.Conv2d(
                in_channels=F1 * D,
                out_channels=F2,
                kernel_size=(1, 1),
                bias=False
            ),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            DropLayer(dropout_rate)
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, chans, samples)
            feat = self.forward_features(dummy)
            n_features = feat.reshape(1, -1).shape[1]

        self.classifier = LinearWithConstraint(
            n_features, 1, max_norm=0.25, bias=True
        )

    def forward_features(self, x):
        x = self.block1(x)
        x = self.block2(x)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = torch.flatten(x, start_dim=1)
        x = self.classifier(x).squeeze(1)
        return x

# =========================
# helpers
# =========================
def make_loaders(train_df, val_df, test_df, cache, selected_channels, batch_size):
    X_train, y_train, train_subject_ids = load_dataset_from_cache(
        train_df, cache=cache, selected_channels=selected_channels
    )
    X_val, y_val, val_subject_ids = load_dataset_from_cache(
        val_df, cache=cache, selected_channels=selected_channels
    )
    X_test, y_test, test_subject_ids = load_dataset_from_cache(
        test_df, cache=cache, selected_channels=selected_channels
    )

    train_dataset = EEGDataset(X_train, y_train, train_subject_ids)
    val_dataset = EEGDataset(X_val, y_val, val_subject_ids)
    test_dataset = EEGDataset(X_test, y_test, test_subject_ids)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=generator,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False,
    )

    return (
        train_loader, val_loader, test_loader,
        X_train, y_train, train_subject_ids,
        X_val, y_val, val_subject_ids,
        X_test, y_test, test_subject_ids
    )

def predict_probs_ensemble(models, loader):
    for m in models:
        m.eval()

    probs_all = []
    targets_all = []
    subjects_all = []

    with torch.no_grad():
        for X_batch, y_batch, subj_batch in loader:
            X_batch = X_batch.to(device)

            probs_sum = 0.0
            for m in models:
                logits = m(X_batch)
                probs_sum += torch.sigmoid(logits)

            probs = (probs_sum / len(models)).cpu().numpy()

            probs_all.extend(probs)
            targets_all.extend(y_batch.numpy())
            subjects_all.extend(subj_batch)

    return (
        np.array(probs_all, dtype=np.float32),
        np.array(targets_all, dtype=np.float32),
        np.array(subjects_all)
    )

def find_best_threshold(y_true, y_prob, metric="f1"): # Changed metric to 'f1'
    thresholds = np.linspace(0.05, 0.95, 181)
    best_thr = 0.5
    best_score = -np.inf

    for thr in thresholds:
        preds = (y_prob >= thr).astype(np.float32)

        if metric == "balanced_accuracy":
            score = balanced_accuracy_score(y_true, preds)
        elif metric == "f1":
            score = f1_score(y_true, preds, zero_division=0)
        else:
            raise ValueError("metric must be 'balanced_accuracy' or 'f1'")

        if score > best_score:
            best_score = score
            best_thr = thr

    return float(best_thr), float(best_score)

def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(np.float32)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    if len(np.unique(y_true)) > 1:
        auc = roc_auc_score(y_true, y_prob)
    else:
        auc = np.nan

    cm = confusion_matrix(y_true, y_pred, labels=[0.0, 1.0])
    tn, fp, fn, tp = cm.ravel()

    recall_non_autistic = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    recall_autistic = tp / (tp + fn) if (tp + fn) > 0 else np.nan

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "f1": f1,
        "roc_auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "recall_non_autistic": recall_non_autistic,
        "recall_autistic": recall_autistic,
        "confusion_matrix": cm,
        "y_pred": y_pred,
    }

def plot_fold_curves(fold_idx, train_losses, val_losses, train_accs, val_accs):
    epochs = np.arange(1, len(train_losses) + 1)

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="Train Loss", marker="o")
    plt.plot(epochs, val_losses, label="Validation Loss", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Fold {fold_idx} - Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, label="Train Accuracy", marker="o")
    plt.plot(epochs, val_accs, label="Validation Accuracy", marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Fold {fold_idx} - Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.show()

# =========================
# one fold
# =========================
def train_one_fold(
    train_df,
    val_df,
    test_df,
    fold_idx,
    selected_channels,
    cache,
    lowcut,
    highcut
):
    seed_everything(SEED + fold_idx)

    (train_loader, val_loader, test_loader, X_train, y_train, train_subject_ids, X_val, y_val, val_subject_ids, X_test, y_test, test_subject_ids) = make_loaders(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        cache=cache,
        selected_channels=selected_channels,
        batch_size=BATCH_SIZE
    )

    print(f"\n========== FOLD {fold_idx} ==========")
    print("Train subjects:", train_df["subject"].nunique(), "| segments:", len(X_train))
    print("Val subjects:", val_df["subject"].nunique(), "| segments:", len(X_val))
    print("Test subjects:", test_df["subject"].nunique(), "| segments:", len(X_test))
    print("Train class counts:", pd.Series(y_train).value_counts().sort_index().to_dict())
    print("Val class counts:", pd.Series(y_val).value_counts().sort_index().to_dict())
    print("Test class counts:", pd.Series(y_test).value_counts().sort_index().to_dict())

    model = EEGNet(
        chans=len(selected_channels),
        samples=SAMPLES,
        kern_length=KERN_LENGTH,
        F1=F1_CH,
        D=D,
        F2=F1_CH * D,
        dropout_rate=DROPOUT_RATE,
        use_dropout2d=USE_DROPOUT2D
    ).to(device)

    if USE_POS_WEIGHT:
        n_pos = np.sum(y_train == 1)
        n_neg = np.sum(y_train == 0)
        pos_weight_value = n_neg / max(n_pos, 1)
        pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    swa_model = AveragedModel(model).to(device) if USE_SWA else None
    swa_start_epoch = int(MAX_EPOCHS * SWA_START)
    swa_scheduler = SWALR(optimizer, swa_lr=SWA_LR) if USE_SWA else None

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    best_val_loss = np.inf
    best_epoch = 0
    epochs_no_improve = 0

    top_checkpoints = []

    for epoch in range(MAX_EPOCHS):
        # ---- train ----
        model.train()
        running_train_loss = 0.0
        train_probs_epoch = []
        train_targets_epoch = []

        for X_batch, y_batch, _ in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * X_batch.size(0)

            probs = torch.sigmoid(logits).detach().cpu().numpy()
            train_probs_epoch.extend(probs)
            train_targets_epoch.extend(y_batch.detach().cpu().numpy())

        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        epoch_train_acc = accuracy_score(
            np.array(train_targets_epoch, dtype=np.float32),
            (np.array(train_probs_epoch, dtype=np.float32) >= 0.5).astype(np.float32)
        )

        train_losses.append(epoch_train_loss)
        train_accs.append(epoch_train_acc)

        # ---- val ----
        model.eval()
        running_val_loss = 0.0
        val_probs_epoch = []
        val_targets_epoch = []

        with torch.no_grad():
            for X_batch, y_batch, _ in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                running_val_loss += loss.item() * X_batch.size(0)

                probs = torch.sigmoid(logits).cpu().numpy()
                val_probs_epoch.extend(probs)
                val_targets_epoch.extend(y_batch.cpu().numpy())

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        epoch_val_acc = accuracy_score(
            np.array(val_targets_epoch, dtype=np.float32),
            (np.array(val_probs_epoch, dtype=np.float32) >= 0.5).astype(np.float32)
        )

        val_losses.append(epoch_val_loss)
        val_accs.append(epoch_val_acc)

        print(
            f"Fold {fold_idx} | Epoch {epoch+1:03d}/{MAX_EPOCHS} | "
            f"train_loss={epoch_train_loss:.4f} | train_acc={epoch_train_acc:.4f} | "
            f"val_loss={epoch_val_loss:.4f} | val_acc={epoch_val_acc:.4f}"
        )

        checkpoint = {
            "epoch": epoch + 1,
            "val_loss": float(epoch_val_loss),
            "state_dict": copy.deepcopy(model.state_dict())
        }
        top_checkpoints.append(checkpoint)
        top_checkpoints = sorted(top_checkpoints, key=lambda x: x["val_loss"])[:ENSEMBLE_TOP_K]

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch + 1
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if USE_SWA and epoch >= swa_start_epoch:
            swa_model.update_parameters(model)
            swa_scheduler.step()

        if epochs_no_improve >= PATIENCE:
            print(f"Fold {fold_idx}: Early stopping triggered at epoch {epoch+1}")
            break

    plot_fold_curves(
        fold_idx=fold_idx,
        train_losses=train_losses,
        val_losses=val_losses,
        train_accs=train_accs,
        val_accs=val_accs
    )

    final_models = []

    for ckpt in top_checkpoints:
        m = EEGNet(
            chans=len(selected_channels),
            samples=SAMPLES,
            kern_length=KERN_LENGTH,
            F1=F1_CH,
            D=D,
            F2=F1_CH * D,
            dropout_rate=DROPOUT_RATE,
            use_dropout2d=USE_DROPOUT2D
        ).to(device)
        m.load_state_dict(ckpt["state_dict"])
        final_models.append(m)

    if USE_SWA and len(train_loader) > 0:
        update_bn(train_loader, swa_model, device=device)
        final_models.append(swa_model)

    val_probs, val_targets, _ = predict_probs_ensemble(final_models, val_loader)

    if USE_FIXED_THRESHOLD:
        best_threshold = FIXED_THRESHOLD
        # Calculate best_val_f1 for the fixed threshold
        preds_fixed_thr = (val_probs >= best_threshold).astype(np.float32)
        best_val_f1 = f1_score(val_targets, preds_fixed_thr, zero_division=0)
        # The original code also calculated best_val_bal_acc, keep it if needed later
        best_val_bal_acc = balanced_accuracy_score(
            val_targets,
            (val_probs >= best_threshold).astype(np.float32)
        )
    else:
        best_threshold, best_val_f1 = find_best_threshold(
            val_targets,
            val_probs,
            metric="f1"
        )

    print(
        f"Fold {fold_idx} | Validation threshold = {best_threshold:.3f} | "
        f"val_f1 = {best_val_f1:.4f}"
    )

    test_probs, test_targets, test_subjects = predict_probs_ensemble(final_models, test_loader)
    metrics = compute_metrics(test_targets, test_probs, threshold=best_threshold)

    print(
        f"Fold {fold_idx} | "
        f"acc={metrics['accuracy']:.4f} | "
        f"bal_acc={metrics['balanced_accuracy']:.4f} | "
        f"f1={metrics['f1']:.4f} | "
        f"auc={metrics['roc_auc']:.4f}"
    )

    print("\nClassification report:")
    print(classification_report(
        test_targets,
        metrics["y_pred"],
        target_names=["non-autistic", "autistic"],
        zero_division=0
    ))

    print("Confusion matrix:")
    print(metrics["confusion_matrix"])

    fold_predictions_df = pd.DataFrame({
        "fold": fold_idx,
        "subject": test_subjects,
        "target": test_targets,
        "prob": test_probs,
        "pred": metrics["y_pred"],
        "threshold": best_threshold
    })

    history = {
        "fold": fold_idx,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_threshold": best_threshold,
        "best_val_f1": best_val_f1, # Changed from best_val_balanced_accuracy
    }

    row = {
        "fold": fold_idx,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_threshold": best_threshold,
        "best_val_f1": best_val_f1, # Changed from best_val_balanced_accuracy
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "recall_non_autistic": metrics["recall_non_autistic"],
        "recall_autistic": metrics["recall_autistic"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
        "n_train_subjects": train_df["subject"].nunique(),
        "n_val_subjects": val_df["subject"].nunique(),
        "n_test_subjects": test_df["subject"].nunique(),
        "n_train_segments": len(X_train),
        "n_val_segments": len(X_val),
        "n_test_segments": len(X_test),
        "channels_idx": ",".join(map(str, selected_channels)),
        "channels_name": ",".join([CHANNEL_NAMES[i] for i in selected_channels]),
        "lowcut": lowcut,
        "highcut": highcut,
        "use_swa": USE_SWA,
        "ensemble_top_k": ENSEMBLE_TOP_K,
        "fixed_threshold": USE_FIXED_THRESHOLD,
    }

    return row, history, fold_predictions_df

# =========================
# main experiment loop
# =========================
# subject-level CV split
subjects = subject_level_df["subject"].values
subject_targets = subject_level_df["target"].values

sgkfs = {}
for k in CHANNELS_TO_TEST.keys():
    sgkfs[k] = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

all_results = []

if ALL_CHANNELS_ALL_FREQS:
    # Iterate over all defined channel combinations and frequency bands
    for ch_name, ch_indices in CHANNELS_TO_TEST.items():
        for freq_low, freq_high in FREQ_BANDS_TO_TEST:
            print(f"\n{'=' * 100}")
            print(f"Starting experiment for Channels: {ch_name} ({ch_indices}), Freq Band: {freq_low}-{freq_high} Hz")
            print(f"{'=' * 100}")

            # Reload data_cache with the current frequency band
            print(f"Preloading filtered data for {freq_low}-{freq_high} Hz...")
            current_data_cache = preload_filtered_data(df, lowcut=freq_low, highcut=freq_high)
            print("Cached arrays:", len(current_data_cache))

            if len(current_data_cache) == 0:
                print(f"WARNING: No arrays cached for {freq_low}-{freq_high} Hz. Skipping this combination.")
                continue

            # Perform N_SPLITS cross-validation for the current combination
            current_fold_metrics = []
            current_histories = []
            current_split_rows = []
            current_predictions_dfs = []

            for fold_idx, (trainval_subj_idx, test_subj_idx) in enumerate(
                sgkfs[ch_name].split(subjects, subject_targets, groups=subjects), start=1
            ):
                trainval_subjects = subject_level_df.iloc[trainval_subj_idx]["subject"].tolist()
                test_subjects = subject_level_df.iloc[test_subj_idx]["subject"].tolist()

                trainval_subject_df = subject_level_df[
                    subject_level_df["subject"].isin(trainval_subjects)
                ].reset_index(drop=True)

                inner_sgkf = StratifiedGroupKFold(
                    n_splits=4,
                    shuffle=True,
                    random_state=SEED + fold_idx
                )

                inner_subjects = trainval_subject_df["subject"].values
                inner_targets = trainval_subject_df["target"].values

                inner_train_idx, inner_val_idx = next(
                    inner_sgkf.split(inner_subjects, inner_targets, groups=inner_subjects)
                )

                train_subjects = trainval_subject_df.iloc[inner_train_idx]["subject"].tolist()
                val_subjects = trainval_subject_df.iloc[inner_val_idx]["subject"].tolist()

                assert len(set(train_subjects) & set(val_subjects)) == 0
                assert len(set(train_subjects) & set(test_subjects)) == 0
                assert len(set(val_subjects) & set(test_subjects)) == 0

                print(f"\n{'=' * 100}")
                print(f"FOLD {fold_idx} SPLIT SUBJECTS (Channels: {ch_name}, Freq: {freq_low}-{freq_high})")
                print(f"{'=' * 100}")
                print(f"TRAIN SUBJECTS ({len(train_subjects)}):")
                print(sorted(train_subjects))
                print(f"\nVAL SUBJECTS ({len(val_subjects)}):")
                print(sorted(val_subjects))
                print(f"\nTEST SUBJECTS ({len(test_subjects)}):")
                print(sorted(test_subjects))
                print(f"{'=' * 100}")

                train_df = df[df["subject"].isin(train_subjects)].copy()
                val_df = df[df["subject"].isin(val_subjects)].copy()
                test_df = df[df["subject"].isin(test_subjects)].copy()

                current_split_rows.append({
                    "fold": fold_idx,
                    "train_subjects": ",".join(sorted(map(str, train_subjects))),
                    "val_subjects": ",".join(sorted(map(str, val_subjects))),
                    "test_subjects": ",".join(sorted(map(str, test_subjects))),
                    "n_train_subjects": len(train_subjects),
                    "n_val_subjects": len(val_subjects),
                    "n_test_subjects": len(test_subjects),
                })

                fold_metrics, fold_history, fold_predictions_df = train_one_fold(
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    fold_idx=fold_idx,
                    selected_channels=ch_indices,
                    cache=current_data_cache,
                    lowcut=freq_low,
                    highcut=freq_high
                )

                current_fold_metrics.append(fold_metrics)
                current_histories.append(fold_history)
                current_predictions_dfs.append(fold_predictions_df)

            # Summarize results for the current channel/frequency combination
            results_df = pd.DataFrame(current_fold_metrics)
            summary_row = {
                "channels_idx": ",".join(map(str, ch_indices)),
                "channels_name": ch_name,
                "n_channels": len(ch_indices),
                "lowcut": freq_low,
                "highcut": freq_high,
                "accuracy_mean": results_df["accuracy"].mean(),
                "accuracy_std": results_df["accuracy"].std(),
                "balanced_accuracy_mean": results_df["balanced_accuracy"].mean(),
                "balanced_accuracy_std": results_df["balanced_accuracy"].std(),
                "f1_mean": results_df["f1"].mean(),
                "f1_std": results_df["f1"].std(),
                "roc_auc_mean": results_df["roc_auc"].mean(),
                "roc_auc_std": results_df["roc_auc"].std(),
                "recall_non_autistic_mean": results_df["recall_non_autistic"].mean(),
                "recall_non_autistic_std": results_df["recall_non_autistic"].std(),
                "recall_autistic_mean": results_df["recall_autistic"].mean(),
                "recall_autistic_std": results_df["recall_autistic"].std(),
                "best_val_loss_mean": results_df["best_val_loss"].mean(),
                "best_val_loss_std": results_df["best_val_loss"].std(),
                "best_epoch_mean": results_df["best_epoch"].mean(),
                "best_epoch_std": results_df["best_epoch"].std(),
                "best_threshold_mean": results_df["best_threshold"].mean(),
                "best_threshold_std": results_df["best_threshold"].std(),
                "use_swa": USE_SWA,
                "ensemble_top_k": ENSEMBLE_TOP_K,
                "fixed_threshold": USE_FIXED_THRESHOLD,
            }
            all_results.append(summary_row)

else:
    # Run with default settings (SELECTED_CHANNELS, LOWCUT, HIGHCUT)
    print(f"\n{'=' * 100}")
    print(f"Starting experiment for Default Channels: {SELECTED_CHANNEL_NAMES} ({SELECTED_CHANNELS}), Freq Band: {LOWCUT}-{HIGHCUT} Hz")
    print(f"{'=' * 100}")

    # Use the initially loaded data_cach
    current_data_cache = data_cache

    current_fold_metrics = []
    current_histories = []
    current_split_rows = []
    current_predictions_dfs = []

    # Use the sgkf for the default channel setup
    default_sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    for fold_idx, (trainval_subj_idx, test_subj_idx) in enumerate(
        default_sgkf.split(subjects, subject_targets, groups=subjects), start=1
    ):
        trainval_subjects = subject_level_df.iloc[trainval_subj_idx]["subject"].tolist()
        test_subjects = subject_level_df.iloc[test_subj_idx]["subject"].tolist()

        trainval_subject_df = subject_level_df[
            subject_level_df["subject"].isin(trainval_subjects)
        ].reset_index(drop=True)

        inner_sgkf = StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=SEED + fold_idx
        )

        inner_subjects = trainval_subject_df["subject"].values
        inner_targets = trainval_subject_df["target"].values

        inner_train_idx, inner_val_idx = next(
            inner_sgkf.split(inner_subjects, inner_targets, groups=inner_subjects)
        )

        train_subjects = trainval_subject_df.iloc[inner_train_idx]["subject"].tolist()
        val_subjects = trainval_subject_df.iloc[inner_val_idx]["subject"].tolist()

        assert len(set(train_subjects) & set(val_subjects)) == 0
        assert len(set(train_subjects) & set(test_subjects)) == 0
        assert len(set(val_subjects) & set(test_subjects)) == 0

        print(f"\n{'=' * 100}")
        print(f"FOLD {fold_idx} SPLIT SUBJECTS (Default Channels, Freq: {LOWCUT}-{HIGHCUT})")
        print(f"{'=' * 100}")
        print(f"TRAIN SUBJECTS ({len(train_subjects)}):")
        print(sorted(train_subjects))
        print(f"\nVAL SUBJECTS ({len(val_subjects)}):")
        print(sorted(val_subjects))
        print(f"\nTEST SUBJECTS ({len(test_subjects)}):")
        print(sorted(test_subjects))
        print(f"{'=' * 100}")

        train_df = df[df["subject"].isin(train_subjects)].copy()
        val_df = df[df["subject"].isin(val_subjects)].copy()
        test_df = df[df["subject"].isin(test_subjects)].copy()

        current_split_rows.append({
            "fold": fold_idx,
            "train_subjects": ",".join(sorted(map(str, train_subjects))),
            "val_subjects": ",".join(sorted(map(str, val_subjects))),
            "test_subjects": ",".join(sorted(map(str, test_subjects))),
            "n_train_subjects": len(train_subjects),
            "n_val_subjects": len(val_subjects),
            "n_test_subjects": len(test_subjects),
        })

        fold_metrics, fold_history, fold_predictions_df = train_one_fold(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            fold_idx=fold_idx,
            selected_channels=SELECTED_CHANNELS,
            cache=current_data_cache,
            lowcut=LOWCUT,
            highcut=HIGHCUT
        )

        current_fold_metrics.append(fold_metrics)
        current_histories.append(fold_history)
        current_predictions_dfs.append(fold_predictions_df)

    # Summarize results for the default setup
    results_df = pd.DataFrame(current_fold_metrics)
    all_predictions_df = pd.concat(current_predictions_dfs, ignore_index=True)
    splits_df = pd.DataFrame(current_split_rows)

    summary_row = {
        "channels_idx": ",".join(map(str, SELECTED_CHANNELS)),
        "channels_name": ",".join(SELECTED_CHANNEL_NAMES),
        "n_channels": len(SELECTED_CHANNELS),
        "lowcut": LOWCUT,
        "highcut": HIGHCUT,
        "accuracy_mean": results_df["accuracy"].mean(),
        "accuracy_std": results_df["accuracy"].std(),
        "balanced_accuracy_mean": results_df["balanced_accuracy"].mean(),
        "balanced_accuracy_std": results_df["balanced_accuracy"].std(),
        "f1_mean": results_df["f1"].mean(),
        "f1_std": results_df["f1"].std(),
        "roc_auc_mean": results_df["roc_auc"].mean(),
        "roc_auc_std": results_df["roc_auc"].std(),
        "recall_non_autistic_mean": results_df["recall_non_autistic"].mean(),
        "recall_non_autistic_std": results_df["recall_non_autistic"].std(),
        "recall_autistic_mean": results_df["recall_autistic"].mean(),
        "recall_autistic_std": results_df["recall_autistic"].std(),
        "best_val_loss_mean": results_df["best_val_loss"].mean(),
        "best_val_loss_std": results_df["best_val_loss"].std(),
        "best_epoch_mean": results_df["best_epoch"].mean(),
        "best_epoch_std": results_df["best_epoch"].std(),
        "best_threshold_mean": results_df["best_threshold"].mean(),
        "best_threshold_std": results_df["best_threshold"].std(),
        "use_swa": USE_SWA,
        "ensemble_top_k": ENSEMBLE_TOP_K,
        "fixed_threshold": USE_FIXED_THRESHOLD,
    }
    all_results.append(summary_row)
    all_fold_metrics = current_fold_metrics
    all_histories = current_histories

summary_df = pd.DataFrame(all_results)

print("\n========== FINAL SUMMARY ==========")
print(summary_df)

if not ALL_CHANNELS_ALL_FREQS:
    print("\n========== FOLD RESULTS ==========")
    print(results_df)

    print("\n========== SPLITS ==========")
    print(splits_df)

# %% Notebook cell 1
summary_df
# %% Notebook cell 2
print("\n========== TOP COMBINATIONS BY BALANCED ACCURACY ==========")
display(summary_df.sort_values(by='balanced_accuracy_mean', ascending=False).head(50))
