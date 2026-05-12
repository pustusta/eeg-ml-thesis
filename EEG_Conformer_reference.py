"""EEG Conformer reference script with detailed comments.

This file documents the EEG Conformer frequency/channel search pipeline used in
the thesis project. It is intentionally detailed so that the experiment can be
read as a commented reference, not only executed as code.

How to read this file
---------------------
The original code was written in a notebook. This reference file keeps
notebook-like `# %%` markers, which makes it easy to navigate by sections while
still keeping everything in a normal `.py` file.

Data sources
------------
The preprocessed project data (`cut_data`, normalized EEG arrays, and manifests)
are stored externally in the project Google Drive folder:
https://drive.google.com/drive/folders/1haK5k7ednrD0RoFUJob3cUa5dFKBPesp

The original public dataset is Move4AS: A Multimodal Dataset Addressing Motor
Function in Autism, available from Figshare:
https://springernature.figshare.com/articles/dataset/Move4AS_A_Multimodal_Dataset_Addressing_Motor_Function_in_Autism/28296518

Why the project contains similar experiment files
-------------------------------------------------
The similarity is intentional. Each experiment file contains its own data
loading, filtering, splitting, model definition, training loop, and evaluation.
This reduces hidden dependencies between experiments and makes results easier
to reproduce and compare.

Pipeline overview
-----------------
1. Mount Google Drive and define the dataset paths used in Colab.
2. Read the manifest CSV and keep only the labels needed for binary
   autistic/non-autistic classification.
3. Optionally restrict the experiment to walk-only or dance-only segments.
4. Exclude selected subjects when the experiment requires a cleaner subgroup.
5. Build a subject-level table so cross-validation can split by subject.
6. Load each EEG segment from `.npy`, validate its shape, and apply the chosen
   Butterworth bandpass filter.
7. Select the EEG channel subset for the current experiment.
8. Create train, validation, and test loaders with subject-aware splits.
9. Train the EEG Conformer using BCEWithLogitsLoss.
10. Keep the best validation checkpoints and optionally add an SWA model.
11. Average model probabilities in an ensemble.
12. Apply either a fixed threshold or a validation-selected threshold.
13. Report fold metrics, confusion matrices, classification reports, and final
    summary tables.

Subject selection note
----------------------
Some non-autistic control subjects are excluded in the final ASD-vs-control
experiments. Preliminary experiments showed that these subjects consistently
destabilized classification and could drive near-random prediction behavior.
A separate EEGNet subgroup experiment on non-autistic participants showed that
the excluded controls were systematically distinguishable from the included
controls. For this reason, the final experiments use the more homogeneous
included control subset.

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
    If True, only walk segments are kept before training and evaluation.
    If False, the script does not restrict the data to walk by this flag.

USE_ONLY_DANCE:
    If True, only dance segments are kept. This is useful for testing whether
    model performance depends on activity type.
    Usually either USE_ONLY_WALK or USE_ONLY_DANCE is True, or both are False.

ALL_CHANNELS_ALL_FREQS:
    If True, the outer experiment loop tests all channel combinations from
    CHANNELS_TO_TEST and all bands from FREQ_BANDS_TO_TEST.
    If False, it runs only SELECTED_CHANNELS with LOWCUT/HIGHCUT. This is the
    faster mode for checking one chosen setup.

USE_POS_WEIGHT:
    If True, the binary loss gives more weight to the positive class based on
    the current training fold. This can help class imbalance.
    If False, BCEWithLogitsLoss treats positive and negative examples equally.

USE_DROPOUT2D:
    This flag exists for consistency with the EEGNet experiments. In this
    Conformer implementation, dropout is controlled mainly by DROPOUT_RATE in
    the patch embedding, attention, feed-forward, and classifier blocks.

USE_SWA:
    If True, Stochastic Weight Averaging keeps a running averaged model after
    SWA_START * MAX_EPOCHS. The averaged model is added to the final ensemble.
    If False, the final ensemble only uses saved best checkpoints.

USE_FIXED_THRESHOLD:
    If True, FIXED_THRESHOLD is used to convert probabilities into labels.
    If False, the script searches for the best validation threshold.

use_temporal_padding:
    This model-construction argument controls whether the first temporal
    convolution pads the time axis. Padding keeps more edge information and
    changes the number of output tokens.

Architecture summary: EEG Conformer
-----------------------------------
The EEG Conformer combines convolutional EEG feature extraction with a
transformer encoder.

Input shape:
    [batch, 1, channels, time]

1. PatchEmbedding:
   A temporal convolution learns short time-pattern filters. A spatial
   convolution then combines all selected EEG channels. BatchNorm, ELU,
   average pooling, and dropout produce a sequence of compact tokens.

2. Token sequence:
   After pooling, the tensor is rearranged from convolution format
   [batch, embedding, 1, tokens] into transformer format
   [batch, tokens, embedding].

3. MultiHeadSelfAttention:
   Each token can attend to other tokens. This lets the model compare signal
   patterns across time windows instead of treating every window independently.

4. FeedForwardBlock:
   A small MLP expands and compresses each token representation. It adds
   nonlinear capacity after attention.

5. TransformerEncoderBlock:
   LayerNorm + self-attention + residual connection, then LayerNorm +
   feed-forward + residual connection. Residuals help gradients flow through
   the model.

6. ClassificationHead:
   All tokens are flattened and passed through fully connected layers to output
   one binary logit.

Important hyperparameters
-------------------------
LOWCUT / HIGHCUT:
    Frequency band applied before the model sees the EEG segment.

SELECTED_CHANNELS:
    Channel indices used by the current experiment. This directly changes the
    spatial convolution size in PatchEmbedding.

emb_size:
    Token embedding dimension. Larger values increase model capacity.

depth:
    Number of transformer encoder blocks.

num_heads:
    Number of attention heads. emb_size must be divisible by num_heads.

DROPOUT_RATE:
    Regularization used throughout the Conformer.

MAX_EPOCHS / PATIENCE:
    Maximum training length and early-stopping patience.

ENSEMBLE_TOP_K:
    Number of best validation checkpoints saved for the final ensemble.
"""


# %% [markdown] Notebook cell 0
# ## EEG-Conformer

# %% Notebook cell 1
from google.colab import drive
import os
import subprocess


# Mount Google Drive so Colab can read the project files.
drive.mount("/content/drive")

# Define project paths used for the dataset and manifest.
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/diplom"
ZIP_PATH = "/content/drive/MyDrive/diplom/raw_normalized_zscore_per_subject_and_channel__TEST.zip"
LOCAL_PROJECT_DIR = "/content/diplom"
LOCAL_DATA_DIR = "/content/diplom/raw_normalized_zscore_per_subject_and_channel__TEST"

# Ensure the local working folder exists.
os.makedirs(LOCAL_PROJECT_DIR, exist_ok=True)

# Extract the dataset once into local Colab storage.
if not os.path.exists(LOCAL_DATA_DIR):
    print("Unzipping dataset to local Colab disk...")
    # Notebook shell command converted to Python for script syntax.
    subprocess.run(["unzip", "-q", ZIP_PATH, "-d", LOCAL_PROJECT_DIR], check=True)
else:
    print("Dataset already unzipped.")

# Point to the manifest CSV and local data root.
manifest_path = "/content/diplom/raw_normalized_zscore_per_subject_and_channel__TEST/MASTER_manifest_RAW_NORMALIZED.csv"
base_dir = LOCAL_PROJECT_DIR

# Sanity-check that the expected files are available.
print("Manifest exists:", os.path.exists(manifest_path))
print("Local data dir exists:", os.path.exists(LOCAL_DATA_DIR))
print("Base dir:", base_dir)

# Preview available NumPy segment files.
# Print a small preview of available segment files.
subprocess.run(f'find "{LOCAL_PROJECT_DIR}" -name "*.npy" | head', shell=True, check=False)
# Count extracted segment files.
subprocess.run(f'find "{LOCAL_PROJECT_DIR}" -name "*.npy" | wc -l', shell=True, check=False)

# Import analysis, ML, and PyTorch utilities.
import copy
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Show full DataFrames when inspecting results.
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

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

# Keep notebook output focused on experiment logs.
warnings.filterwarnings("ignore")

# Fix randomness for reproducible splits and model training.
SEED = 42

def seed_everything(seed=42):
    """Set all random seeds used by this notebook."""
    # Seed Python, NumPy, and PyTorch generators.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Seed all CUDA devices when a GPU is available.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Make CuDNN deterministic for repeatable runs.
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

seed_everything(SEED)

# Choose whether to restrict the experiment to one activity type.
USE_ONLY_WALK = False
USE_ONLY_DANCE = False

# Configure frequency band, sampling rate, segment length, and folds.
LOWCUT = 13
HIGHCUT = 35
FS = 250
SAMPLES = 750

N_SPLITS = 5

# Map channel indices to EEG electrode names.
CHANNEL_NAMES = [
    "Fp1", "Fp2", "F3", "F4", "Fz", "T7", "C3", "Cz",
    "C4", "T8", "P3", "Pz", "P4", "P04"
]

#SELECTED_CHANNELS = [0, 3, 6, 1, 7]
# Select the default channels used when search mode is disabled.
SELECTED_CHANNELS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
#SELECTED_CHANNELS = [0, 1,2,3,4 ,6, 7,8,10,11,12,13] # ohne T7, T8
SELECTED_CHANNEL_NAMES = [CHANNEL_NAMES[i] for i in SELECTED_CHANNELS]

# Set to False to run only with default/selected channels and frequency band
# Toggle exhaustive channel/frequency search versus one default run.
ALL_CHANNELS_ALL_FREQS = False # Reverted to original value

# Candidate frequency bands for search mode.
FREQ_BANDS_TO_TEST = [

   # (1, 4),    # Delta
   # (4, 8),    # Theta
   # (1, 8),
   # (1, 13),
   # (4, 13),
   # (8, 13),   # Alpha
   # (1, 30),
   # (4, 30),
   # (8, 30),
   # (13, 30),  # Beta
   # (1, 45),
   # (4, 45),
   # (8, 45),
   # (13, 45),
   # (30, 45)   # Gamma (low)
    (13, 35)
]

# Define channel groups or combinations to evaluate.
CHANNELS_TO_TEST = {
    "All_14": list(range(len(CHANNEL_NAMES))),
  #"Selected_5": [0, 3, 6, 1, 7],
    "Selected 12": [0, 1,2,3,4 ,6, 7,8,10,11,12,13],
   # "Frontal": [0, 1, 2, 3, 4],
   # "Temporal": [5, 9],
   # "Central": [6, 7, 8],
   # "Parietal_Occipital": [10, 11, 12, 13]
}

# Define channel groups or combinations to evaluate.
CHANNELS_TO_TEST = {

"Combo_01": [0,1,3,4],
"Combo_02": [0,1,3,4,2],
"Combo_03": [0,1,3,4,5],
"Combo_04": [0,1,3,4,6],
"Combo_05": [0,1,3,4,7],
"Combo_06": [0,1,3,4,8],
"Combo_07": [0,1,3,4,9],
"Combo_08": [0,1,3,4,2,5],
"Combo_09": [0,1,3,4,2,6],
"Combo_10": [0,1,3,4,2,7],
"Combo_11": [0,1,3,4,2,8],
"Combo_12": [0,1,3,4,2,9],
"Combo_13": [0,1,3,4,5,6],
"Combo_14": [0,1,3,4,5,7],
"Combo_15": [0,1,3,4,5,8],
"Combo_16": [0,1,3,4,5,9],
"Combo_17": [0,1,3,4,6,7],
"Combo_18": [0,1,3,4,6,8],
"Combo_19": [0,1,3,4,6,9],
"Combo_20": [0,1,3,4,7,8],
"Combo_21": [0,1,3,4,7,9],
"Combo_22": [0,1,3,4,8,9],
"Combo_23": [0,1,3,4,2,5,6],
"Combo_24": [0,1,3,4,2,5,7],
"Combo_25": [0,1,3,4,2,5,8],
"Combo_26": [0,1,3,4,2,5,9],
"Combo_27": [0,1,3,4,2,6,7],
"Combo_28": [0,1,3,4,2,6,8],
"Combo_29": [0,1,3,4,2,6,9],
"Combo_30": [0,1,3,4,2,7,8],
"Combo_31": [0,1,3,4,2,7,9],
"Combo_32": [0,1,3,4,2,8,9],
"Combo_33": [0,1,3,4,5,6,7],
"Combo_34": [0,1,3,4,5,6,8],
"Combo_35": [0,1,3,4,5,6,9],
"Combo_36": [0,1,3,4,5,7,8],
"Combo_37": [0,1,3,4,5,7,9],
"Combo_38": [0,1,3,4,5,8,9],
"Combo_39": [0,1,3,4,6,7,8],
"Combo_40": [0,1,3,4,6,7,9],
"Combo_41": [0,1,3,4,6,8,9],
"Combo_42": [0,1,3,4,7,8,9],
"Combo_43": [0,1,3,4,2,5,6,7],
"Combo_44": [0,1,3,4,2,5,6,8],
"Combo_45": [0,1,3,4,2,5,6,9],
"Combo_46": [0,1,3,4,2,5,7,8],
"Combo_47": [0,1,3,4,2,5,7,9],
"Combo_48": [0,1,3,4,2,5,8,9],
"Combo_49": [0,1,3,4,2,6,7,8],
"Combo_50": [0,1,3,4,2,6,7,9],
"Combo_51": [0,1,3,4,2,6,8,9],
"Combo_52": [0,1,3,4,2,7,8,9],
"Combo_53": [0,1,3,4,5,6,7,8],
"Combo_54": [0,1,3,4,5,6,7,9],
"Combo_55": [0,1,3,4,5,6,8,9],
"Combo_56": [0,1,3,4,5,7,8,9],
"Combo_57": [0,1,3,4,6,7,8,9],
"Combo_58": [0,1,3,4,2,5,6,7,8],
"Combo_59": [0,1,3,4,2,5,6,7,9],
"Combo_60": [0,1,3,4,2,5,6,8,9],
"Combo_61": [0,1,3,4,2,5,7,8,9],
"Combo_62": [0,1,3,4,2,6,7,8,9],
"Combo_63": [0,1,3,4,5,6,7,8,9]

}



# Training hyperparameters for the EEG Conformer.
BATCH_SIZE = 32 # Reverted to original value
LR = 1e-4 # Reverted to original value
WEIGHT_DECAY = 1e-4 # Reverted to original value
DROPOUT_RATE = 0.6 # Reverted to original value
KERN_LENGTH = 64
F1_CH = 8 # Reverted to original value
D = 2 # Reverted to original value
USE_POS_WEIGHT = False
USE_DROPOUT2D = False # Reverted to original value

MAX_EPOCHS = 80 # Reverted to original value
PATIENCE = 10 # Reverted to original value

# Stochastic weight averaging and ensemble settings.
USE_SWA = True
SWA_START = 0.75
SWA_LR = 5e-5

ENSEMBLE_TOP_K = 3

# Set to False to find optimal threshold later
# Decision threshold for converting probabilities to classes.
USE_FIXED_THRESHOLD = True # Reverted to original value
FIXED_THRESHOLD = 0.75

# Select GPU when available.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load the manifest and remove labels outside the binary task.
df = pd.read_csv(manifest_path)

df = df[df["label_1"] != 2].reset_index(drop=True)

# Optionally keep only dance segments.
if USE_ONLY_DANCE:
    df = df[df["label_0_meaning"] == "dance"][["filepath", "subject", "label_2_meaning"]].reset_index(drop=True)

# Optionally keep only walk segments.
if USE_ONLY_WALK:
    df = df[df["label_0_meaning"] == "walk"][["filepath", "subject", "label_2_meaning"]].reset_index(drop=True)

# Exclude specified subjects
#subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6", "S15", "S13", "S1"]
subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6", "S15", "S13", "S9", "S1", "S10", "S4"]
#subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6",]
df = df[~df["subject"].isin(subjects_to_exclude)].reset_index(drop=True)

# Encode autistic vs non-autistic as binary targets.
df["target"] = (df["label_2_meaning"] == "autistic").astype(np.float32)

print("Remaining segments:", len(df))
print("Remaining subjects:", df["subject"].nunique())
print("Class counts:")
print(df["target"].value_counts())

# Build one row per subject for group-aware splitting.
subject_level_df = (
    df.groupby("subject", as_index=False)
      .agg(target=("target", "first"))
)

print("Subject-level class counts:")
print(subject_level_df["target"].value_counts())

print("\nExample filepath from CSV:")
print(df["filepath"].iloc[0])

# Convert manifest paths to the extracted Colab folder layout.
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
    """Apply a Butterworth bandpass filter to one EEG segment."""
    # Convert the frequency band to normalized Butterworth cutoffs.
    nyq = 0.5 * fs

    if lowcut <= 0:
        raise ValueError(f"lowcut must be > 0, got {lowcut}")
    if highcut >= nyq:
        raise ValueError(f"highcut must be < Nyquist ({nyq}), got {highcut}")
    if lowcut >= highcut:
        raise ValueError(f"lowcut must be < highcut, got {lowcut} >= {highcut}")

    low = lowcut / nyq
    high = highcut / nyq

    # Design the bandpass filter.
    b, a = butter(order, [low, high], btype="band")
    # Filter each EEG channel independently.
    filtered = np.zeros_like(data)

    for ch in range(data.shape[0]):
        filtered[ch] = filtfilt(b, a, data[ch])

    return filtered

# =========================
# preload cache
# =========================
def preload_filtered_data(dataframe, lowcut=8, highcut=13):
    """Load, validate, filter, and cache segment arrays."""
    cache = {}
    missing_files = 0
    bad_shape_files = 0

    # Walk through manifest rows and load each matching segment.
    for idx, row in dataframe.iterrows():
        fp = row["filepath"].replace(
            "data/raw_normalized_zscore_per_subject_and_channel",
            "raw_normalized_zscore_per_subject_and_channel__TEST"
        )
        full_path = os.path.join(base_dir, fp)

        # Skip paths that are listed in the manifest but missing on disk.
        if not os.path.exists(full_path):
            missing_files += 1
            if missing_files <= 10:
                print("Missing:", full_path)
            continue

        arr = np.load(full_path)

        # Skip segments that do not match the expected channel/time shape.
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
# Preload and filter all segments before cross-validation.
data_cache = preload_filtered_data(df, lowcut=LOWCUT, highcut=HIGHCUT)
print("Cached arrays:", len(data_cache))

if len(data_cache) == 0:
    raise RuntimeError("No arrays were cached. Check manifest_path, base_dir, zip extraction, and filepath values in CSV.")

# =========================
# load dataset
# =========================
def load_dataset_from_cache(dataframe, cache, selected_channels=None):
    """Build X, y, and subject arrays from cached segment data."""
    X = []
    y = []
    subjects_used = []

    # Walk through manifest rows and load each matching segment.
    for idx, row in dataframe.iterrows():
        if idx not in cache:
            continue

        arr = cache[idx]

        # Keep only the requested EEG channels for this experiment.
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
    """Wrap EEG arrays for PyTorch DataLoader batches."""
    def __init__(self, X, y, subjects):
        # Add the singleton Conv2D input dimension expected by the model.
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.subjects = np.array(subjects)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.subjects[idx]


# =========================
# EEG Conformer (paper-style architecture)
# =========================

class PatchEmbedding(nn.Module):
    """Convert EEG samples into temporal tokens for the transformer."""
    def __init__(
        self,
        n_channels,
        emb_size=40,          # paper: k = 40
        temporal_kernel=25,   # paper: (1, 25)
        pool_kernel=75,       # paper: (1, 75)
        pool_stride=15,       # paper: (1, 15)
        dropout=0.5,
        use_temporal_padding=False,
    ):
        super().__init__()

        temporal_padding = temporal_kernel // 2 if use_temporal_padding else 0

        self.temporal_conv = nn.Conv2d(
            in_channels=1,
            out_channels=emb_size,
            kernel_size=(1, temporal_kernel),
            stride=(1, 1),
            padding=(0, temporal_padding),
            bias=False,
        )

        self.spatial_conv = nn.Conv2d(
            in_channels=emb_size,
            out_channels=emb_size,
            kernel_size=(n_channels, 1),
            stride=(1, 1),
            padding=(0, 0),
            bias=False,
        )

        self.batch_norm = nn.BatchNorm2d(emb_size)
        self.activation = nn.ELU()

        self.avg_pool = nn.AvgPool2d(
            kernel_size=(1, pool_kernel),
            stride=(1, pool_stride),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, 1, C, T]
        x = self.temporal_conv(x)   # [B, k, C, T']
        x = self.spatial_conv(x)    # [B, k, 1, T']
        x = self.batch_norm(x)
        x = self.activation(x)
        x = self.avg_pool(x)        # [B, k, 1, m]
        x = self.dropout(x)

        # Rearrange: [B, k, 1, m] -> [B, m, k]
        x = x.squeeze(2)
        x = x.transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Compute transformer self-attention over EEG tokens."""
    def __init__(self, emb_size=40, num_heads=10, dropout=0.5):
        super().__init__()
        assert emb_size % num_heads == 0, "emb_size must be divisible by num_heads"

        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_dim = emb_size // num_heads

        self.q_proj = nn.Linear(emb_size, emb_size)
        self.k_proj = nn.Linear(emb_size, emb_size)
        self.v_proj = nn.Linear(emb_size, emb_size)
        self.out_proj = nn.Linear(emb_size, emb_size)

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, m, k]
        B, N, E = x.shape

        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, N, E)
        out = self.out_proj(out)
        out = self.out_dropout(out)
        return out


class FeedForwardBlock(nn.Module):
    """Apply the transformer MLP block after attention."""
    def __init__(self, emb_size=40, expansion=4, dropout=0.5):
        super().__init__()
        hidden_size = expansion * emb_size
        self.net = nn.Sequential(
            nn.Linear(emb_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, emb_size),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    """One transformer block with residual attention and MLP layers."""
    def __init__(
        self,
        emb_size=40,
        num_heads=10,
        dropout=0.5,
        forward_expansion=4,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(emb_size)
        self.attention = MultiHeadSelfAttention(
            emb_size=emb_size,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.norm2 = nn.LayerNorm(emb_size)
        self.feed_forward = FeedForwardBlock(
            emb_size=emb_size,
            expansion=forward_expansion,
            dropout=dropout,
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """Stack multiple transformer encoder blocks."""
    def __init__(
        self,
        depth=6,              # paper experiment setting: N = 6
        emb_size=40,
        num_heads=10,         # paper experiment setting: h = 10
        dropout=0.5,
        forward_expansion=4,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                emb_size=emb_size,
                num_heads=num_heads,
                dropout=dropout,
                forward_expansion=forward_expansion,
            )
            for _ in range(depth)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ClassificationHead(nn.Module):
    """Flatten transformer tokens and predict the binary class logit."""
    def __init__(self, input_tokens, emb_size=40, hidden_size=256, n_classes=4, dropout=0.5):
        super().__init__()

        in_features = input_tokens * emb_size

        # paper: classifier consists of two fully-connected layers
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x):
        # x: [B, m, k]
        x = x.reshape(x.size(0), -1)   # flatten all tokens
        x = self.classifier(x)         # [B, n_classes]
        return x


class EEGConformer(nn.Module):
    """Combine patch embedding, transformer encoder, and classifier."""
    def __init__(
        self,
        n_channels=22,
        input_time_length=1000,
        n_classes=4,
        emb_size=40,
        depth=6,
        num_heads=10,
        dropout=0.5,
        temporal_kernel=25,
        pool_kernel=75,
        pool_stride=15,
        forward_expansion=4,
        cls_hidden_size=256,
        use_temporal_padding=False,
    ):
        super().__init__()

        self.patch_embedding = PatchEmbedding(
            n_channels=n_channels,
            emb_size=emb_size,
            temporal_kernel=temporal_kernel,
            pool_kernel=pool_kernel,
            pool_stride=pool_stride,
            dropout=dropout,
            use_temporal_padding=use_temporal_padding,
        )

        self.transformer = TransformerEncoder(
            depth=depth,
            emb_size=emb_size,
            num_heads=num_heads,
            dropout=dropout,
            forward_expansion=forward_expansion,
        )

        n_tokens = self._infer_n_tokens(n_channels, input_time_length)

        self.classifier = ClassificationHead(
            input_tokens=n_tokens,
            emb_size=emb_size,
            hidden_size=cls_hidden_size,
            n_classes=n_classes,
            dropout=dropout,
        )

    def _infer_n_tokens(self, n_channels, input_time_length):
        was_training = self.patch_embedding.training
        self.patch_embedding.eval()

        # Disable gradients while evaluating validation or test data.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, input_time_length)
            tokens = self.patch_embedding(dummy)

        self.patch_embedding.train(was_training)
        return tokens.shape[1]

    def forward(self, x):
        # x: [B, C, T] or [B, 1, C, T]
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim != 4:
            raise ValueError("Input must be [B, C, T] or [B, 1, C, T]")

        x = self.patch_embedding(x)   # [B, m, k]
        x = self.transformer(x)       # [B, m, k]
        x = self.classifier(x)        # [B, n_classes]
        return x


# =========================
# helpers
# =========================
def make_loaders(train_df, val_df, test_df, cache, selected_channels, batch_size):
    """Create train, validation, and test DataLoaders for one fold."""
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

    # Use a seeded generator so train shuffling is reproducible.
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
    """Average model probabilities for ensemble prediction."""
    for m in models:
        m.eval()

    probs_all = []
    targets_all = []
    subjects_all = []

    # Disable gradients while evaluating validation or test data.
    with torch.no_grad():
        for X_batch, y_batch, subj_batch in loader:
            X_batch = X_batch.to(device)

            probs_sum = 0.0
            for m in models:
                logits = m(X_batch)
                probs_sum += torch.sigmoid(logits)

            probs = (probs_sum / len(models)).squeeze(-1).cpu().numpy()


            probs_all.extend(probs)
            targets_all.extend(y_batch.numpy())
            subjects_all.extend(subj_batch)

    return (
        np.array(probs_all, dtype=np.float32),
        np.array(targets_all, dtype=np.float32),
        np.array(subjects_all)
    )

def find_best_threshold(y_true, y_prob, metric="balanced_accuracy"):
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
    """Plot loss and accuracy curves for a completed fold."""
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

    model = EEGConformer(
        n_channels=len(selected_channels),
        input_time_length=SAMPLES,
        n_classes=1,
        emb_size=20,
        depth=2,
        num_heads=4,
        dropout=DROPOUT_RATE,
        temporal_kernel=25,
        pool_kernel=75,
        pool_stride=15,
        forward_expansion=2,
        cls_hidden_size=64,
        use_temporal_padding=True,
    ).to(device)

    if USE_POS_WEIGHT:
        n_pos = np.sum(y_train == 1)
        n_neg = np.sum(y_train == 0)
        pos_weight_value = n_neg / max(n_pos, 1)
        pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        # Binary cross-entropy expects raw logits from the model.
        criterion = nn.BCEWithLogitsLoss()

    # Adam updates model weights with L2 weight decay.
    optimizer = optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    # Track an averaged model after the SWA start epoch.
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

    # Train until max epochs or early stopping.
    for epoch in range(MAX_EPOCHS):
        # ---- train ----
        model.train()
        running_train_loss = 0.0
        train_probs_epoch = []
        train_targets_epoch = []

        for X_batch, y_batch, _ in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # Clear old gradients before the next backward pass.
            optimizer.zero_grad()
            logits = model(X_batch).squeeze(-1)
            loss = criterion(logits, y_batch)
            # Backpropagate the current batch loss.
            loss.backward()
            # Update model weights after backpropagation.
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

        # Disable gradients while evaluating validation or test data.
        with torch.no_grad():
            for X_batch, y_batch, _ in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                logits = model(X_batch).squeeze(-1)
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
        # Keep the best validation-loss checkpoints for the final ensemble.
        top_checkpoints.append(checkpoint)
        top_checkpoints = sorted(top_checkpoints, key=lambda x: x["val_loss"])[:ENSEMBLE_TOP_K]

        # Reset early stopping when validation loss improves.
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch + 1
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        # Update the SWA weights after the configured warm-up period.
        if USE_SWA and epoch >= swa_start_epoch:
            swa_model.update_parameters(model)
            swa_scheduler.step()

        # Stop training when validation loss has stalled.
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

    # Rebuild final models from the best checkpoints.
    final_models = []

    for ckpt in top_checkpoints:
        m = EEGConformer(
              n_channels=len(selected_channels),
              input_time_length=SAMPLES,
              n_classes=1,
              emb_size=20,
              depth=2,
              num_heads=4,
              dropout=DROPOUT_RATE,
              temporal_kernel=25,
              pool_kernel=75,
              pool_stride=15,
              forward_expansion=2,
              cls_hidden_size=64,
              use_temporal_padding=True,
        ).to(device)
        m.load_state_dict(ckpt["state_dict"])
        final_models.append(m)

    if USE_SWA and len(train_loader) > 0:
        update_bn(train_loader, swa_model, device=device)
        final_models.append(swa_model)

    # Pick the decision threshold using validation predictions.
    val_probs, val_targets, _ = predict_probs_ensemble(final_models, val_loader)

    if USE_FIXED_THRESHOLD:
        best_threshold = FIXED_THRESHOLD
        best_val_bal_acc = balanced_accuracy_score(
            val_targets,
            (val_probs >= best_threshold).astype(np.float32)
        )
    else:
        best_threshold, best_val_bal_acc = find_best_threshold(
            val_targets,
            val_probs,
            metric="balanced_accuracy"
        )

    print(
        f"Fold {fold_idx} | Validation threshold = {best_threshold:.3f} | "
        f"val_bal_acc = {best_val_bal_acc:.4f}"
    )

    # Evaluate the selected ensemble on held-out test subjects.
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

    # Store per-segment predictions for later error analysis.
    fold_predictions_df = pd.DataFrame({
        "fold": fold_idx,
        "subject": test_subjects,
        "target": test_targets.reshape(-1),
        "prob": test_probs.reshape(-1),
        "pred": metrics["y_pred"].reshape(-1),
        "threshold": best_threshold
    })

    # Store training curves and fold-level validation details.
    history = {
        "fold": fold_idx,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_threshold": best_threshold,
        "best_val_balanced_accuracy": best_val_bal_acc,
    }

    # Store the compact metric summary for this fold.
    row = {
        "fold": fold_idx,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_threshold": best_threshold,
        "best_val_balanced_accuracy": best_val_bal_acc,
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
# Prepare subject-level labels for StratifiedGroupKFold.
subjects = subject_level_df["subject"].values
subject_targets = subject_level_df["target"].values

# Create reusable splitters for each channel setup.
sgkfs = {}
for k in CHANNELS_TO_TEST.keys():
    sgkfs[k] = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

# Collect one summary row per experiment configuration.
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

    # Use the initially loaded data_cache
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
# %% Notebook cell 3
# Шаг 1: Определяем тестовых субъектов для 4-го фолда
fold_4_split = splits_df[splits_df['fold'] == 4]
if not fold_4_split.empty:
    test_subjects_fold_4_str = fold_4_split['test_subjects'].iloc[0]
    test_subjects_fold_4 = test_subjects_fold_4_str.split(',')
    print(f"Тестовые субъекты в 4-м фолде ({len(test_subjects_fold_4)}):\n{sorted(test_subjects_fold_4)}")
else:
    print("Информация для 4-го фолда не найдена в splits_df.")

# %% Notebook cell 4
# Шаг 2: Анализируем распределение классов для этих субъектов в основном датафрейме
if 'test_subjects_fold_4' in locals() and test_subjects_fold_4:
    df_fold_4_test = df[df['subject'].isin(test_subjects_fold_4)]
    print("\nРаспределение классов (0=non-autistic, 1=autistic) для тестовых субъектов 4-го фолда:")
    print(df_fold_4_test['target'].value_counts())
else:
    print("Не удалось получить тестовых субъектов для 4-го фолда для анализа распределения классов.")

# %% Notebook cell 5
# Шаг 3: Детальный анализ предсказаний для 4-го фолда
fold_4_predictions = all_predictions_df[all_predictions_df['fold'] == 4]

# Вычисление ошибок (несовпадения истинных меток и предсказаний)
fold_4_errors = fold_4_predictions[fold_4_predictions['target'] != fold_4_predictions['pred']]

print("\nОбщее количество ошибок в 4-м фолде:", len(fold_4_errors))
print("\nОшибочные предсказания для 4-го фолда (первые 10 строк):")
display(fold_4_errors.head(10))

# Группировка ошибок по субъектам
errors_by_subject = fold_4_errors.groupby('subject').size().sort_values(ascending=False)
print("\nКоличество ошибок по каждому тестовому субъекту в 4-м фолде:")
print(errors_by_subject)

# Подсчет ложноположительных (FP) и ложноотрицательных (FN) для каждого субъекта
fp_fn_by_subject = []
for subject in test_subjects_fold_4:
    subj_preds = fold_4_predictions[fold_4_predictions['subject'] == subject]

    # Истинные метки (target)
    y_true = subj_preds['target'].values
    # Предсказанные метки (pred)
    y_pred = subj_preds['pred'].values

    # Вычисление confusion matrix для текущего субъекта
    cm = confusion_matrix(y_true, y_pred, labels=[0.0, 1.0])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0,0,0,0) # Обработка случаев, когда может быть только один класс

    fp_fn_by_subject.append({
        'subject': subject,
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'total_segments': len(subj_preds)
    })

fp_fn_df = pd.DataFrame(fp_fn_by_subject)
print("\nЛожноположительные (FP) и ложноотрицательные (FN) предсказания по субъектам в 4-м фолде:")
display(fp_fn_df)

# %% Notebook cell 6
import numpy as np

# Metrics from the first run (both DANCE and WALK, default channels/freqs)
bal_acc_values = np.array([0.9676, 0.9983, 1.0000, 0.5518, 0.9161])
f1_values = np.array([0.9665, 0.9983, 1.0000, 0.4935, 0.9165])
auc_values = np.array([0.9913, 1.0000, 1.0000, 0.6975, 0.9859])

bal_acc_mean = np.mean(bal_acc_values)
bal_acc_std = np.std(bal_acc_values)
f1_mean = np.mean(f1_values)
f1_std = np.std(f1_values)
auc_mean = np.mean(auc_values)
auc_std = np.std(auc_values)

print("========== Сводка по обоим видам активности (DANCE + WALK) ==========")
print(f"Использованные каналы: Fp1, F4, C3, Fp2, Cz")
print(f"Использованный частотный диапазон: 13-30 Hz")
print(f"\nСредняя сбалансированная точность: {bal_acc_mean:.3f} (стандартное отклонение: {bal_acc_std:.3f})")
print(f"Средний F1-показатель: {f1_mean:.3f} (стандартное отклонение: {f1_std:.3f})")
print(f"Средний ROC AUC: {auc_mean:.3f} (стандартное отклонение: {auc_std:.3f})")
# %% [markdown] Notebook cell 7
# Из результатов `fp_fn_df` мы сможем увидеть, какие субъекты в 4-м фолде являются источником большей части ошибок. В частности, нас интересует, у каких субъектов много `false_positives` (модель ошибочно предсказывает "autistic", хотя на самом деле "non-autistic") или `false_negatives` (модель ошибочно предсказывает "non-autistic", хотя на самом деле "autistic").
#
# Если у одного или двух субъектов наблюдается непропорционально большое количество ошибок, это может указывать на то, что данные этих субъектов сильно отличаются от остальной части датасета или являются особенно сложными для модели.

# %% [markdown] Notebook cell 8
# # Testing
#
# Frequencies:
#
# - 8-30 Hz was slightly worse
# - 4-30 Hz was also worse
# - 8-13 Hz что-то лучше, что-то хуже
# - 13-35 Hz мне кажется это было ЛУЧШЕ
#
# Channels:
# - C3, Cz, C4, F3, Fz, F4 much worse
# - F01, F02, C3, Cz, C4, F3, Fz, F4 worse than chosen 5 channels
# - all channels: worse than 5

# %% Notebook cell 9
from google.colab import drive
import os

# Mount Google Drive so Colab can read the project files.
drive.mount("/content/drive")

# Define project paths used for the dataset and manifest.
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/diplom"
ZIP_PATH = "/content/drive/MyDrive/diplom/raw_normalized_zscore_per_subject_and_channel__TEST.zip"
LOCAL_PROJECT_DIR = "/content/diplom"
LOCAL_DATA_DIR = "/content/diplom/raw_normalized_zscore_per_subject_and_channel__TEST"

# Ensure the local working folder exists.
os.makedirs(LOCAL_PROJECT_DIR, exist_ok=True)

# Extract the dataset once into local Colab storage.
if not os.path.exists(LOCAL_DATA_DIR):
    print("Unzipping dataset to local Colab disk...")
    # Notebook shell command converted to Python for script syntax.
    subprocess.run(["unzip", "-q", ZIP_PATH, "-d", LOCAL_PROJECT_DIR], check=True)
else:
    print("Dataset already unzipped.")

# Point to the manifest CSV and local data root.
manifest_path = "/content/diplom/raw_normalized_zscore_per_subject_and_channel__TEST/MASTER_manifest_RAW_NORMALIZED.csv"
base_dir = LOCAL_PROJECT_DIR

# Sanity-check that the expected files are available.
print("Manifest exists:", os.path.exists(manifest_path))
print("Local data dir exists:", os.path.exists(LOCAL_DATA_DIR))
print("Base dir:", base_dir)

# Preview available NumPy segment files.
# Print a small preview of available segment files.
subprocess.run(f'find "{LOCAL_PROJECT_DIR}" -name "*.npy" | head', shell=True, check=False)
# Count extracted segment files.
subprocess.run(f'find "{LOCAL_PROJECT_DIR}" -name "*.npy" | wc -l', shell=True, check=False)

# Import analysis, ML, and PyTorch utilities.
import copy
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

# Keep notebook output focused on experiment logs.
warnings.filterwarnings("ignore")

# Fix randomness for reproducible splits and model training.
SEED = 42

def seed_everything(seed=42):
    """Set all random seeds used by this notebook."""
    # Seed Python, NumPy, and PyTorch generators.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Seed all CUDA devices when a GPU is available.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Make CuDNN deterministic for repeatable runs.
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

seed_everything(SEED)

# Choose whether to restrict the experiment to one activity type.
USE_ONLY_WALK = False
USE_ONLY_DANCE = False

# Configure frequency band, sampling rate, segment length, and folds.
LOWCUT = 13
HIGHCUT = 35
FS = 250
SAMPLES = 750

N_SPLITS = 5

# Map channel indices to EEG electrode names.
CHANNEL_NAMES = [
    "Fp1", "Fp2", "F3", "Fz", "F4", "T7", "C3", "Cz",
    "C4", "T8", "P3", "Pz", "P4", "P04"
]

SELECTED_CHANNELS = [0, 1, 2, 3, 4]
#SELECTED_CHANNELS = [0, 1, 2, 3, 4, 6, 7, 8] # C3, Cz, C4, F3, Fz, F4
#SELECTED_CHANNELS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]

SELECTED_CHANNEL_NAMES = [CHANNEL_NAMES[i] for i in SELECTED_CHANNELS]

# Set to False to run only with default/selected channels and frequency band
# Toggle exhaustive channel/frequency search versus one default run.
ALL_CHANNELS_ALL_FREQS = False # Reverted to original value

# Candidate frequency bands for search mode.
FREQ_BANDS_TO_TEST = [

   # (1, 4),    # Delta
   # (4, 8),    # Theta
   # (1, 8),
   # (1, 13),
   # (4, 13),
   # (8, 13),   # Alpha
   # (1, 30),
   # (4, 30),
   # (8, 30),
   # (13, 30),  # Beta
   # (1, 45),
   # (4, 45),
   # (8, 45),
   # (13, 45),
   # (30, 45),   # Gamma (low)
   # (13, 30),
   (13,35)
   # (8,13),
   # (8, 35)
]

# Define channel groups or combinations to evaluate.
CHANNELS_TO_TEST = {
   # "All_14": list(range(len(CHANNEL_NAMES))),
   # "Selected_5": [0, 3, 6, 1, 7],
   # "Selected 12": [0, 1,2,3,4 ,6, 7,8,10,11,12,13],
   # "Frontal": [0, 1, 2, 3, 4],
   # "Temporal": [5, 9],
   # "Central": [6, 7, 8],
   # "Parietal_Occipital": [10, 11, 12, 13]
    "Социально-моторный контур": [0, 1, 3, 6, 7], # Fp1, Fp2, F4, C3, Cz
    "Зеркальная система": [6, 7, 8, 5, 9], # C3, Cz, C4, T7, T8
    "Когнитивный контроль": [0, 1, 2, 4, 3],  # Fp1, Fp2, F3, Fz, F4
    "Пространственный баланс": [0, 1, 6, 8, 10, 12]  # Fp1, Fp2, C3, C4, P3, P4
}


# Define channel groups or combinations to evaluate.
CHANNELS_TO_TEST = {

"Combo_01": [0,1,3,4],
"Combo_02": [0,1,2,3,4],
"Combo_03": [0,1,3,4,5],
"Combo_04": [0,1,3,4,6],
"Combo_05": [0,1,3,4,7],
"Combo_06": [0,1,3,4,8],
"Combo_07": [0,1,3,4,9],

"Combo_08": [0,1,2,3,4,5],
"Combo_09": [0,1,2,3,4,6],
"Combo_10": [0,1,2,3,4,7],
"Combo_11": [0,1,2,3,4,8],
"Combo_12": [0,1,2,3,4,9],
"Combo_13": [0,1,3,4,5,6],
"Combo_14": [0,1,3,4,5,7],
"Combo_15": [0,1,3,4,5,8],
"Combo_16": [0,1,3,4,5,9],
"Combo_17": [0,1,3,4,6,7],
"Combo_18": [0,1,3,4,6,8],
"Combo_19": [0,1,3,4,6,9],
"Combo_20": [0,1,3,4,7,8],
"Combo_21": [0,1,3,4,7,9],
"Combo_22": [0,1,3,4,8,9],

"Combo_23": [0,1,2,3,4,5,6],
"Combo_24": [0,1,2,3,4,5,7],
"Combo_25": [0,1,2,3,4,5,8],
"Combo_26": [0,1,2,3,4,5,9],
"Combo_27": [0,1,2,3,4,6,7],
"Combo_28": [0,1,2,3,4,6,8],
"Combo_29": [0,1,2,3,4,6,9],
"Combo_30": [0,1,2,3,4,7,8],
"Combo_31": [0,1,2,3,4,7,9],
"Combo_32": [0,1,2,3,4,8,9],
"Combo_33": [0,1,3,4,5,6,7],
"Combo_34": [0,1,3,4,5,6,8],
"Combo_35": [0,1,3,4,5,6,9],
"Combo_36": [0,1,3,4,5,7,8],
"Combo_37": [0,1,3,4,5,7,9],
"Combo_38": [0,1,3,4,5,8,9],
"Combo_39": [0,1,3,4,6,7,8],
"Combo_40": [0,1,3,4,6,7,9],
"Combo_41": [0,1,3,4,6,8,9],
"Combo_42": [0,1,3,4,7,8,9],

"Combo_43": [0,1,2,3,4,5,6,7],
"Combo_44": [0,1,2,3,4,5,6,8],
"Combo_45": [0,1,2,3,4,5,6,9],
"Combo_46": [0,1,2,3,4,5,7,8],
"Combo_47": [0,1,2,3,4,5,7,9],
"Combo_48": [0,1,2,3,4,5,8,9],
"Combo_49": [0,1,2,3,4,6,7,8],
"Combo_50": [0,1,2,3,4,6,7,9],
"Combo_51": [0,1,2,3,4,6,8,9],
"Combo_52": [0,1,2,3,4,7,8,9],
"Combo_53": [0,1,3,4,5,6,7,8],
"Combo_54": [0,1,3,4,5,6,7,9],
"Combo_55": [0,1,3,4,5,6,8,9],
"Combo_56": [0,1,3,4,5,7,8,9],
"Combo_57": [0,1,3,4,6,7,8,9],

"Combo_58": [0,1,2,3,4,5,6,7,8],
"Combo_59": [0,1,2,3,4,5,6,7,9],
"Combo_60": [0,1,2,3,4,5,6,8,9],
"Combo_61": [0,1,2,3,4,5,7,8,9],
"Combo_62": [0,1,2,3,4,6,7,8,9],
"Combo_63": [0,1,3,4,5,6,7,8,9]

}


# Training hyperparameters for the EEG Conformer.
BATCH_SIZE = 32 # Reverted to original value
LR = 1e-4 # Reverted to original value
WEIGHT_DECAY = 1e-4 # Reverted to original value
DROPOUT_RATE = 0.6 # Reverted to original value
KERN_LENGTH = 64
F1_CH = 8 # Reverted to original value
D = 2 # Reverted to original value
USE_POS_WEIGHT = False
USE_DROPOUT2D = False # Reverted to original value

MAX_EPOCHS = 80 # Reverted to original value
PATIENCE = 10 # Reverted to original value

# Stochastic weight averaging and ensemble settings.
USE_SWA = True
SWA_START = 0.75
SWA_LR = 5e-5

ENSEMBLE_TOP_K = 3

# Set to False to find optimal threshold later
# Decision threshold for converting probabilities to classes.
USE_FIXED_THRESHOLD = True # Reverted to original value
FIXED_THRESHOLD = 0.75

# Select GPU when available.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load the manifest and remove labels outside the binary task.
df = pd.read_csv(manifest_path)

df = df[df["label_1"] != 2].reset_index(drop=True)

# Optionally keep only dance segments.
if USE_ONLY_DANCE:
    df = df[df["label_0_meaning"] == "dance"][["filepath", "subject", "label_2_meaning"]].reset_index(drop=True)

# Optionally keep only walk segments.
if USE_ONLY_WALK:
    df = df[df["label_0_meaning"] == "walk"][["filepath", "subject", "label_2_meaning"]].reset_index(drop=True)

# Exclude specified subjects
#subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6", "S15", "S13", "S1"]
subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6", "S15", "S13", "S9", "S1", "S10", "S4"]
#subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6",]
df = df[~df["subject"].isin(subjects_to_exclude)].reset_index(drop=True)

# Encode autistic vs non-autistic as binary targets.
df["target"] = (df["label_2_meaning"] == "autistic").astype(np.float32)

print("Remaining segments:", len(df))
print("Remaining subjects:", df["subject"].nunique())
print("Class counts:")
print(df["target"].value_counts())

# Build one row per subject for group-aware splitting.
subject_level_df = (
    df.groupby("subject", as_index=False)
      .agg(target=("target", "first"))
)

print("Subject-level class counts:")
print(subject_level_df["target"].value_counts())

print("\nExample filepath from CSV:")
print(df["filepath"].iloc[0])

# Convert manifest paths to the extracted Colab folder layout.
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
    """Apply a Butterworth bandpass filter to one EEG segment."""
    # Convert the frequency band to normalized Butterworth cutoffs.
    nyq = 0.5 * fs

    if lowcut <= 0:
        raise ValueError(f"lowcut must be > 0, got {lowcut}")
    if highcut >= nyq:
        raise ValueError(f"highcut must be < Nyquist ({nyq}), got {highcut}")
    if lowcut >= highcut:
        raise ValueError(f"lowcut must be < highcut, got {lowcut} >= {highcut}")

    low = lowcut / nyq
    high = highcut / nyq

    # Design the bandpass filter.
    b, a = butter(order, [low, high], btype="band")
    # Filter each EEG channel independently.
    filtered = np.zeros_like(data)

    for ch in range(data.shape[0]):
        filtered[ch] = filtfilt(b, a, data[ch])

    return filtered

# =========================
# preload cache
# =========================
def preload_filtered_data(dataframe, lowcut=8, highcut=13):
    """Load, validate, filter, and cache segment arrays."""
    cache = {}
    missing_files = 0
    bad_shape_files = 0

    # Walk through manifest rows and load each matching segment.
    for idx, row in dataframe.iterrows():
        fp = row["filepath"].replace(
            "data/raw_normalized_zscore_per_subject_and_channel",
            "raw_normalized_zscore_per_subject_and_channel__TEST"
        )
        full_path = os.path.join(base_dir, fp)

        # Skip paths that are listed in the manifest but missing on disk.
        if not os.path.exists(full_path):
            missing_files += 1
            if missing_files <= 10:
                print("Missing:", full_path)
            continue

        arr = np.load(full_path)

        # Skip segments that do not match the expected channel/time shape.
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
# Preload and filter all segments before cross-validation.
data_cache = preload_filtered_data(df, lowcut=LOWCUT, highcut=HIGHCUT)
print("Cached arrays:", len(data_cache))

if len(data_cache) == 0:
    raise RuntimeError("No arrays were cached. Check manifest_path, base_dir, zip extraction, and filepath values in CSV.")

# =========================
# load dataset
# =========================
def load_dataset_from_cache(dataframe, cache, selected_channels=None):
    """Build X, y, and subject arrays from cached segment data."""
    X = []
    y = []
    subjects_used = []

    # Walk through manifest rows and load each matching segment.
    for idx, row in dataframe.iterrows():
        if idx not in cache:
            continue

        arr = cache[idx]

        # Keep only the requested EEG channels for this experiment.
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
    """Wrap EEG arrays for PyTorch DataLoader batches."""
    def __init__(self, X, y, subjects):
        # Add the singleton Conv2D input dimension expected by the model.
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.subjects = np.array(subjects)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.subjects[idx]


# =========================
# EEG Conformer (paper-style architecture)
# =========================

class PatchEmbedding(nn.Module):
    """Convert EEG samples into temporal tokens for the transformer."""
    def __init__(
        self,
        n_channels,
        emb_size=40,          # paper: k = 40
        temporal_kernel=25,   # paper: (1, 25)
        pool_kernel=75,       # paper: (1, 75)
        pool_stride=15,       # paper: (1, 15)
        dropout=0.5,
        use_temporal_padding=False,
    ):
        super().__init__()

        temporal_padding = temporal_kernel // 2 if use_temporal_padding else 0

        self.temporal_conv = nn.Conv2d(
            in_channels=1,
            out_channels=emb_size,
            kernel_size=(1, temporal_kernel),
            stride=(1, 1),
            padding=(0, temporal_padding),
            bias=False,
        )

        self.spatial_conv = nn.Conv2d(
            in_channels=emb_size,
            out_channels=emb_size,
            kernel_size=(n_channels, 1),
            stride=(1, 1),
            padding=(0, 0),
            bias=False,
        )

        self.batch_norm = nn.BatchNorm2d(emb_size)
        self.activation = nn.ELU()

        self.avg_pool = nn.AvgPool2d(
            kernel_size=(1, pool_kernel),
            stride=(1, pool_stride),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, 1, C, T]
        x = self.temporal_conv(x)   # [B, k, C, T']
        x = self.spatial_conv(x)    # [B, k, 1, T']
        x = self.batch_norm(x)
        x = self.activation(x)
        x = self.avg_pool(x)        # [B, k, 1, m]
        x = self.dropout(x)

        # Rearrange: [B, k, 1, m] -> [B, m, k]
        x = x.squeeze(2)
        x = x.transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Compute transformer self-attention over EEG tokens."""
    def __init__(self, emb_size=40, num_heads=10, dropout=0.5):
        super().__init__()
        assert emb_size % num_heads == 0, "emb_size must be divisible by num_heads"

        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_dim = emb_size // num_heads

        self.q_proj = nn.Linear(emb_size, emb_size)
        self.k_proj = nn.Linear(emb_size, emb_size)
        self.v_proj = nn.Linear(emb_size, emb_size)
        self.out_proj = nn.Linear(emb_size, emb_size)

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, m, k]
        B, N, E = x.shape

        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, N, E)
        out = self.out_proj(out)
        out = self.out_dropout(out)
        return out


class FeedForwardBlock(nn.Module):
    """Apply the transformer MLP block after attention."""
    def __init__(self, emb_size=40, expansion=4, dropout=0.5):
        super().__init__()
        hidden_size = expansion * emb_size
        self.net = nn.Sequential(
            nn.Linear(emb_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, emb_size),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    """One transformer block with residual attention and MLP layers."""
    def __init__(
        self,
        emb_size=40,
        num_heads=10,
        dropout=0.5,
        forward_expansion=4,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(emb_size)
        self.attention = MultiHeadSelfAttention(
            emb_size=emb_size,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.norm2 = nn.LayerNorm(emb_size)
        self.feed_forward = FeedForwardBlock(
            emb_size=emb_size,
            expansion=forward_expansion,
            dropout=dropout,
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """Stack multiple transformer encoder blocks."""
    def __init__(
        self,
        depth=6,              # paper experiment setting: N = 6
        emb_size=40,
        num_heads=10,         # paper experiment setting: h = 10
        dropout=0.5,
        forward_expansion=4,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                emb_size=emb_size,
                num_heads=num_heads,
                dropout=dropout,
                forward_expansion=forward_expansion,
            )
            for _ in range(depth)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ClassificationHead(nn.Module):
    """Flatten transformer tokens and predict the binary class logit."""
    def __init__(self, input_tokens, emb_size=40, hidden_size=256, n_classes=4, dropout=0.5):
        super().__init__()

        in_features = input_tokens * emb_size

        # paper: classifier consists of two fully-connected layers
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x):
        # x: [B, m, k]
        x = x.reshape(x.size(0), -1)   # flatten all tokens
        x = self.classifier(x)         # [B, n_classes]
        return x


class EEGConformer(nn.Module):
    """Combine patch embedding, transformer encoder, and classifier."""
    def __init__(
        self,
        n_channels=22,
        input_time_length=1000,
        n_classes=4,
        emb_size=40,
        depth=6,
        num_heads=10,
        dropout=0.5,
        temporal_kernel=25,
        pool_kernel=75,
        pool_stride=15,
        forward_expansion=4,
        cls_hidden_size=256,
        use_temporal_padding=False,
    ):
        super().__init__()

        self.patch_embedding = PatchEmbedding(
            n_channels=n_channels,
            emb_size=emb_size,
            temporal_kernel=temporal_kernel,
            pool_kernel=pool_kernel,
            pool_stride=pool_stride,
            dropout=dropout,
            use_temporal_padding=use_temporal_padding,
        )

        self.transformer = TransformerEncoder(
            depth=depth,
            emb_size=emb_size,
            num_heads=num_heads,
            dropout=dropout,
            forward_expansion=forward_expansion,
        )

        n_tokens = self._infer_n_tokens(n_channels, input_time_length)

        self.classifier = ClassificationHead(
            input_tokens=n_tokens,
            emb_size=emb_size,
            hidden_size=cls_hidden_size,
            n_classes=n_classes,
            dropout=dropout,
        )

    def _infer_n_tokens(self, n_channels, input_time_length):
        was_training = self.patch_embedding.training
        self.patch_embedding.eval()

        # Disable gradients while evaluating validation or test data.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, input_time_length)
            tokens = self.patch_embedding(dummy)

        self.patch_embedding.train(was_training)
        return tokens.shape[1]

    def forward(self, x):
        # x: [B, C, T] or [B, 1, C, T]
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim != 4:
            raise ValueError("Input must be [B, C, T] or [B, 1, C, T]")

        x = self.patch_embedding(x)   # [B, m, k]
        x = self.transformer(x)       # [B, m, k]
        x = self.classifier(x)        # [B, n_classes]
        return x


# =========================
# helpers
# =========================
def make_loaders(train_df, val_df, test_df, cache, selected_channels, batch_size):
    """Create train, validation, and test DataLoaders for one fold."""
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

    # Use a seeded generator so train shuffling is reproducible.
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
    """Average model probabilities for ensemble prediction."""
    for m in models:
        m.eval()

    probs_all = []
    targets_all = []
    subjects_all = []

    # Disable gradients while evaluating validation or test data.
    with torch.no_grad():
        for X_batch, y_batch, subj_batch in loader:
            X_batch = X_batch.to(device)

            probs_sum = 0.0
            for m in models:
                logits = m(X_batch)
                probs_sum += torch.sigmoid(logits)

            probs = (probs_sum / len(models)).squeeze(-1).cpu().numpy()


            probs_all.extend(probs)
            targets_all.extend(y_batch.numpy())
            subjects_all.extend(subj_batch)

    return (
        np.array(probs_all, dtype=np.float32),
        np.array(targets_all, dtype=np.float32),
        np.array(subjects_all)
    )

def find_best_threshold(y_true, y_prob, metric="balanced_accuracy"):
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
    """Plot loss and accuracy curves for a completed fold."""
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

    model = EEGConformer(
        n_channels=len(selected_channels),
        input_time_length=SAMPLES,
        n_classes=1,
        emb_size=20,
        depth=2,
        num_heads=4,
        dropout=DROPOUT_RATE,
        temporal_kernel=25,
        pool_kernel=75,
        pool_stride=15,
        forward_expansion=2,
        cls_hidden_size=64,
        use_temporal_padding=True,
    ).to(device)

    if USE_POS_WEIGHT:
        n_pos = np.sum(y_train == 1)
        n_neg = np.sum(y_train == 0)
        pos_weight_value = n_neg / max(n_pos, 1)
        pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        # Binary cross-entropy expects raw logits from the model.
        criterion = nn.BCEWithLogitsLoss()

    # Adam updates model weights with L2 weight decay.
    optimizer = optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    # Track an averaged model after the SWA start epoch.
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

    # Train until max epochs or early stopping.
    for epoch in range(MAX_EPOCHS):
        # ---- train ----
        model.train()
        running_train_loss = 0.0
        train_probs_epoch = []
        train_targets_epoch = []

        for X_batch, y_batch, _ in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # Clear old gradients before the next backward pass.
            optimizer.zero_grad()
            logits = model(X_batch).squeeze(-1)
            loss = criterion(logits, y_batch)
            # Backpropagate the current batch loss.
            loss.backward()
            # Update model weights after backpropagation.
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

        # Disable gradients while evaluating validation or test data.
        with torch.no_grad():
            for X_batch, y_batch, _ in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                logits = model(X_batch).squeeze(-1)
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
        # Keep the best validation-loss checkpoints for the final ensemble.
        top_checkpoints.append(checkpoint)
        top_checkpoints = sorted(top_checkpoints, key=lambda x: x["val_loss"])[:ENSEMBLE_TOP_K]

        # Reset early stopping when validation loss improves.
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch + 1
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        # Update the SWA weights after the configured warm-up period.
        if USE_SWA and epoch >= swa_start_epoch:
            swa_model.update_parameters(model)
            swa_scheduler.step()

        # Stop training when validation loss has stalled.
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

    # Rebuild final models from the best checkpoints.
    final_models = []

    for ckpt in top_checkpoints:
        m = EEGConformer(
              n_channels=len(selected_channels),
              input_time_length=SAMPLES,
              n_classes=1,
              emb_size=20,
              depth=2,
              num_heads=4,
              dropout=DROPOUT_RATE,
              temporal_kernel=25,
              pool_kernel=75,
              pool_stride=15,
              forward_expansion=2,
              cls_hidden_size=64,
              use_temporal_padding=True,
        ).to(device)
        m.load_state_dict(ckpt["state_dict"])
        final_models.append(m)

    if USE_SWA and len(train_loader) > 0:
        update_bn(train_loader, swa_model, device=device)
        final_models.append(swa_model)

    # Pick the decision threshold using validation predictions.
    val_probs, val_targets, _ = predict_probs_ensemble(final_models, val_loader)

    if USE_FIXED_THRESHOLD:
        best_threshold = FIXED_THRESHOLD
        best_val_bal_acc = balanced_accuracy_score(
            val_targets,
            (val_probs >= best_threshold).astype(np.float32)
        )
    else:
        best_threshold, best_val_bal_acc = find_best_threshold(
            val_targets,
            val_probs,
            metric="balanced_accuracy"
        )

    print(
        f"Fold {fold_idx} | Validation threshold = {best_threshold:.3f} | "
        f"val_bal_acc = {best_val_bal_acc:.4f}"
    )

    # Evaluate the selected ensemble on held-out test subjects.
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

    # Store per-segment predictions for later error analysis.
    fold_predictions_df = pd.DataFrame({
        "fold": fold_idx,
        "subject": test_subjects,
        "target": test_targets.reshape(-1),
        "prob": test_probs.reshape(-1),
        "pred": metrics["y_pred"].reshape(-1),
        "threshold": best_threshold
    })

    # Store training curves and fold-level validation details.
    history = {
        "fold": fold_idx,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_threshold": best_threshold,
        "best_val_balanced_accuracy": best_val_bal_acc,
    }

    # Store the compact metric summary for this fold.
    row = {
        "fold": fold_idx,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_threshold": best_threshold,
        "best_val_balanced_accuracy": best_val_bal_acc,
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
# Prepare subject-level labels for StratifiedGroupKFold.
subjects = subject_level_df["subject"].values
subject_targets = subject_level_df["target"].values

# Create reusable splitters for each channel setup.
sgkfs = {}
for k in CHANNELS_TO_TEST.keys():
    sgkfs[k] = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

# Collect one summary row per experiment configuration.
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

    # Use the initially loaded data_cache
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
# %% Notebook cell 10
# Show all columns before ranking experiment summaries.
pd.options.display.max_columns = None

print("\n========== TOP COMBINATIONS BY BALANCED ACCURACY ==========")
# Rank channel/frequency combinations by balanced accuracy.
display(summary_df.sort_values(by='balanced_accuracy_mean', ascending=False).head(100))
# %% Notebook cell 11
# Show all rows before ranking experiment summaries.
pd.options.display.max_rows = None

print("\n========== TOP COMBINATIONS BY F1 Score ==========")
# Rank channel/frequency combinations by F1 score.
display(summary_df.sort_values(by='f1_mean', ascending=False).head(100))
# %% Notebook cell 14
print("\n========== MOST STABLE COMBINATIONS (by Balanced Accuracy STD) ==========")
# Show the most stable balanced-accuracy results.
display(summary_df.sort_values(by='balanced_accuracy_std', ascending=True).head(10))
# %% Notebook cell 15
print("\n========== MOST STABLE COMBINATIONS (by BY F1 Score STD==========")
# Show the most stable F1-score results.
display(summary_df.sort_values(by='f1_std', ascending=True).head(10))
# %% [markdown] Notebook cell 16
# ### DANCE only

# %% Notebook cell 17
from google.colab import drive
import os

# Mount Google Drive so Colab can read the project files.
drive.mount("/content/drive")

# Define project paths used for the dataset and manifest.
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/diplom"
ZIP_PATH = "/content/drive/MyDrive/diplom/raw_normalized_zscore_per_subject_and_channel__TEST.zip"
LOCAL_PROJECT_DIR = "/content/diplom"
LOCAL_DATA_DIR = "/content/diplom/raw_normalized_zscore_per_subject_and_channel__TEST"

# Ensure the local working folder exists.
os.makedirs(LOCAL_PROJECT_DIR, exist_ok=True)

# Extract the dataset once into local Colab storage.
if not os.path.exists(LOCAL_DATA_DIR):
    print("Unzipping dataset to local Colab disk...")
    # Notebook shell command converted to Python for script syntax.
    subprocess.run(["unzip", "-q", ZIP_PATH, "-d", LOCAL_PROJECT_DIR], check=True)
else:
    print("Dataset already unzipped.")

# Point to the manifest CSV and local data root.
manifest_path = "/content/diplom/raw_normalized_zscore_per_subject_and_channel__TEST/MASTER_manifest_RAW_NORMALIZED.csv"
base_dir = LOCAL_PROJECT_DIR

# Sanity-check that the expected files are available.
print("Manifest exists:", os.path.exists(manifest_path))
print("Local data dir exists:", os.path.exists(LOCAL_DATA_DIR))
print("Base dir:", base_dir)

# Preview available NumPy segment files.
# Print a small preview of available segment files.
subprocess.run(f'find "{LOCAL_PROJECT_DIR}" -name "*.npy" | head', shell=True, check=False)
# Count extracted segment files.
subprocess.run(f'find "{LOCAL_PROJECT_DIR}" -name "*.npy" | wc -l', shell=True, check=False)

# Import analysis, ML, and PyTorch utilities.
import copy
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

# Keep notebook output focused on experiment logs.
warnings.filterwarnings("ignore")

# Fix randomness for reproducible splits and model training.
SEED = 42

def seed_everything(seed=42):
    """Set all random seeds used by this notebook."""
    # Seed Python, NumPy, and PyTorch generators.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Seed all CUDA devices when a GPU is available.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Make CuDNN deterministic for repeatable runs.
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

seed_everything(SEED)

# Choose whether to restrict the experiment to one activity type.
USE_ONLY_WALK = False
USE_ONLY_DANCE = True

# Configure frequency band, sampling rate, segment length, and folds.
LOWCUT = 13
HIGHCUT = 30
FS = 250
SAMPLES = 750

N_SPLITS = 5

# Map channel indices to EEG electrode names.
CHANNEL_NAMES = [
    "Fp1", "Fp2", "F3", "F4", "Fz", "T7", "C3", "Cz",
    "C4", "T8", "P3", "Pz", "P4", "P04"
]

SELECTED_CHANNELS = [0, 3, 6, 1, 7]
#SELECTED_CHANNELS = [0, 1,2,3,4 ,6, 7,8,10,11,12,13] # ohne T7, T8
SELECTED_CHANNEL_NAMES = [CHANNEL_NAMES[i] for i in SELECTED_CHANNELS]

# Set to False to run only with default/selected channels and frequency band
# Toggle exhaustive channel/frequency search versus one default run.
ALL_CHANNELS_ALL_FREQS = False # Reverted to original value

# Candidate frequency bands for search mode.
FREQ_BANDS_TO_TEST = [

    (1, 4),    # Delta
    (4, 8),    # Theta
    (1, 8),
    (1, 13),
    (4, 13),
    (8, 13),   # Alpha
    (1, 30),
    (4, 30),
    (8, 30),
    (13, 30),  # Beta
    (1, 45),
    (4, 45),
    (8, 45),
    (13, 45),
    (30, 45)   # Gamma (low)
]

# Define channel groups or combinations to evaluate.
CHANNELS_TO_TEST = {
    "All_14": list(range(len(CHANNEL_NAMES))),
    "Selected_5": [0, 3, 6, 1, 7],
    "Selected 12": [0, 1,2,3,4 ,6, 7,8,10,11,12,13],
   # "Frontal": [0, 1, 2, 3, 4],
   # "Temporal": [5, 9],
   # "Central": [6, 7, 8],
   # "Parietal_Occipital": [10, 11, 12, 13]
}


# Training hyperparameters for the EEG Conformer.
BATCH_SIZE = 32 # Reverted to original value
LR = 1e-4 # Reverted to original value
WEIGHT_DECAY = 1e-4 # Reverted to original value
DROPOUT_RATE = 0.6 # Reverted to original value
KERN_LENGTH = 64
F1_CH = 8 # Reverted to original value
D = 2 # Reverted to original value
USE_POS_WEIGHT = False
USE_DROPOUT2D = False # Reverted to original value

MAX_EPOCHS = 80 # Reverted to original value
PATIENCE = 10 # Reverted to original value

# Stochastic weight averaging and ensemble settings.
USE_SWA = True
SWA_START = 0.75
SWA_LR = 5e-5

ENSEMBLE_TOP_K = 3

# Set to False to find optimal threshold later
# Decision threshold for converting probabilities to classes.
USE_FIXED_THRESHOLD = True # Reverted to original value
FIXED_THRESHOLD = 0.75

# Select GPU when available.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load the manifest and remove labels outside the binary task.
df = pd.read_csv(manifest_path)

df = df[df["label_1"] != 2].reset_index(drop=True)

# Optionally keep only dance segments.
if USE_ONLY_DANCE:
    df = df[df["label_0_meaning"] == "dance"][["filepath", "subject", "label_2_meaning"]].reset_index(drop=True)

# Optionally keep only walk segments.
if USE_ONLY_WALK:
    df = df[df["label_0_meaning"] == "walk"][["filepath", "subject", "label_2_meaning"]].reset_index(drop=True)

# Exclude specified subjects
#subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6", "S15", "S13", "S1"]
subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6", "S15", "S13", "S9", "S1", "S10", "S4"]
#subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6",]
df = df[~df["subject"].isin(subjects_to_exclude)].reset_index(drop=True)

# Encode autistic vs non-autistic as binary targets.
df["target"] = (df["label_2_meaning"] == "autistic").astype(np.float32)

print("Remaining segments:", len(df))
print("Remaining subjects:", df["subject"].nunique())
print("Class counts:")
print(df["target"].value_counts())

# Build one row per subject for group-aware splitting.
subject_level_df = (
    df.groupby("subject", as_index=False)
      .agg(target=("target", "first"))
)

print("Subject-level class counts:")
print(subject_level_df["target"].value_counts())

print("\nExample filepath from CSV:")
print(df["filepath"].iloc[0])

# Convert manifest paths to the extracted Colab folder layout.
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
    """Apply a Butterworth bandpass filter to one EEG segment."""
    # Convert the frequency band to normalized Butterworth cutoffs.
    nyq = 0.5 * fs

    if lowcut <= 0:
        raise ValueError(f"lowcut must be > 0, got {lowcut}")
    if highcut >= nyq:
        raise ValueError(f"highcut must be < Nyquist ({nyq}), got {highcut}")
    if lowcut >= highcut:
        raise ValueError(f"lowcut must be < highcut, got {lowcut} >= {highcut}")

    low = lowcut / nyq
    high = highcut / nyq

    # Design the bandpass filter.
    b, a = butter(order, [low, high], btype="band")
    # Filter each EEG channel independently.
    filtered = np.zeros_like(data)

    for ch in range(data.shape[0]):
        filtered[ch] = filtfilt(b, a, data[ch])

    return filtered

# =========================
# preload cache
# =========================
def preload_filtered_data(dataframe, lowcut=8, highcut=13):
    """Load, validate, filter, and cache segment arrays."""
    cache = {}
    missing_files = 0
    bad_shape_files = 0

    # Walk through manifest rows and load each matching segment.
    for idx, row in dataframe.iterrows():
        fp = row["filepath"].replace(
            "data/raw_normalized_zscore_per_subject_and_channel",
            "raw_normalized_zscore_per_subject_and_channel__TEST"
        )
        full_path = os.path.join(base_dir, fp)

        # Skip paths that are listed in the manifest but missing on disk.
        if not os.path.exists(full_path):
            missing_files += 1
            if missing_files <= 10:
                print("Missing:", full_path)
            continue

        arr = np.load(full_path)

        # Skip segments that do not match the expected channel/time shape.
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
# Preload and filter all segments before cross-validation.
data_cache = preload_filtered_data(df, lowcut=LOWCUT, highcut=HIGHCUT)
print("Cached arrays:", len(data_cache))

if len(data_cache) == 0:
    raise RuntimeError("No arrays were cached. Check manifest_path, base_dir, zip extraction, and filepath values in CSV.")

# =========================
# load dataset
# =========================
def load_dataset_from_cache(dataframe, cache, selected_channels=None):
    """Build X, y, and subject arrays from cached segment data."""
    X = []
    y = []
    subjects_used = []

    # Walk through manifest rows and load each matching segment.
    for idx, row in dataframe.iterrows():
        if idx not in cache:
            continue

        arr = cache[idx]

        # Keep only the requested EEG channels for this experiment.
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
    """Wrap EEG arrays for PyTorch DataLoader batches."""
    def __init__(self, X, y, subjects):
        # Add the singleton Conv2D input dimension expected by the model.
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.subjects = np.array(subjects)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.subjects[idx]


# =========================
# EEG Conformer (paper-style architecture)
# =========================

class PatchEmbedding(nn.Module):
    """Convert EEG samples into temporal tokens for the transformer."""
    def __init__(
        self,
        n_channels,
        emb_size=40,          # paper: k = 40
        temporal_kernel=25,   # paper: (1, 25)
        pool_kernel=75,       # paper: (1, 75)
        pool_stride=15,       # paper: (1, 15)
        dropout=0.5,
        use_temporal_padding=False,
    ):
        super().__init__()

        temporal_padding = temporal_kernel // 2 if use_temporal_padding else 0

        self.temporal_conv = nn.Conv2d(
            in_channels=1,
            out_channels=emb_size,
            kernel_size=(1, temporal_kernel),
            stride=(1, 1),
            padding=(0, temporal_padding),
            bias=False,
        )

        self.spatial_conv = nn.Conv2d(
            in_channels=emb_size,
            out_channels=emb_size,
            kernel_size=(n_channels, 1),
            stride=(1, 1),
            padding=(0, 0),
            bias=False,
        )

        self.batch_norm = nn.BatchNorm2d(emb_size)
        self.activation = nn.ELU()

        self.avg_pool = nn.AvgPool2d(
            kernel_size=(1, pool_kernel),
            stride=(1, pool_stride),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, 1, C, T]
        x = self.temporal_conv(x)   # [B, k, C, T']
        x = self.spatial_conv(x)    # [B, k, 1, T']
        x = self.batch_norm(x)
        x = self.activation(x)
        x = self.avg_pool(x)        # [B, k, 1, m]
        x = self.dropout(x)

        # Rearrange: [B, k, 1, m] -> [B, m, k]
        x = x.squeeze(2)
        x = x.transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Compute transformer self-attention over EEG tokens."""
    def __init__(self, emb_size=40, num_heads=10, dropout=0.5):
        super().__init__()
        assert emb_size % num_heads == 0, "emb_size must be divisible by num_heads"

        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_dim = emb_size // num_heads

        self.q_proj = nn.Linear(emb_size, emb_size)
        self.k_proj = nn.Linear(emb_size, emb_size)
        self.v_proj = nn.Linear(emb_size, emb_size)
        self.out_proj = nn.Linear(emb_size, emb_size)

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, m, k]
        B, N, E = x.shape

        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, N, E)
        out = self.out_proj(out)
        out = self.out_dropout(out)
        return out


class FeedForwardBlock(nn.Module):
    """Apply the transformer MLP block after attention."""
    def __init__(self, emb_size=40, expansion=4, dropout=0.5):
        super().__init__()
        hidden_size = expansion * emb_size
        self.net = nn.Sequential(
            nn.Linear(emb_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, emb_size),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    """One transformer block with residual attention and MLP layers."""
    def __init__(
        self,
        emb_size=40,
        num_heads=10,
        dropout=0.5,
        forward_expansion=4,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(emb_size)
        self.attention = MultiHeadSelfAttention(
            emb_size=emb_size,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.norm2 = nn.LayerNorm(emb_size)
        self.feed_forward = FeedForwardBlock(
            emb_size=emb_size,
            expansion=forward_expansion,
            dropout=dropout,
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """Stack multiple transformer encoder blocks."""
    def __init__(
        self,
        depth=6,              # paper experiment setting: N = 6
        emb_size=40,
        num_heads=10,         # paper experiment setting: h = 10
        dropout=0.5,
        forward_expansion=4,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                emb_size=emb_size,
                num_heads=num_heads,
                dropout=dropout,
                forward_expansion=forward_expansion,
            )
            for _ in range(depth)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ClassificationHead(nn.Module):
    """Flatten transformer tokens and predict the binary class logit."""
    def __init__(self, input_tokens, emb_size=40, hidden_size=256, n_classes=4, dropout=0.5):
        super().__init__()

        in_features = input_tokens * emb_size

        # paper: classifier consists of two fully-connected layers
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x):
        # x: [B, m, k]
        x = x.reshape(x.size(0), -1)   # flatten all tokens
        x = self.classifier(x)         # [B, n_classes]
        return x


class EEGConformer(nn.Module):
    """Combine patch embedding, transformer encoder, and classifier."""
    def __init__(
        self,
        n_channels=22,
        input_time_length=1000,
        n_classes=4,
        emb_size=40,
        depth=6,
        num_heads=10,
        dropout=0.5,
        temporal_kernel=25,
        pool_kernel=75,
        pool_stride=15,
        forward_expansion=4,
        cls_hidden_size=256,
        use_temporal_padding=False,
    ):
        super().__init__()

        self.patch_embedding = PatchEmbedding(
            n_channels=n_channels,
            emb_size=emb_size,
            temporal_kernel=temporal_kernel,
            pool_kernel=pool_kernel,
            pool_stride=pool_stride,
            dropout=dropout,
            use_temporal_padding=use_temporal_padding,
        )

        self.transformer = TransformerEncoder(
            depth=depth,
            emb_size=emb_size,
            num_heads=num_heads,
            dropout=dropout,
            forward_expansion=forward_expansion,
        )

        n_tokens = self._infer_n_tokens(n_channels, input_time_length)

        self.classifier = ClassificationHead(
            input_tokens=n_tokens,
            emb_size=emb_size,
            hidden_size=cls_hidden_size,
            n_classes=n_classes,
            dropout=dropout,
        )

    def _infer_n_tokens(self, n_channels, input_time_length):
        was_training = self.patch_embedding.training
        self.patch_embedding.eval()

        # Disable gradients while evaluating validation or test data.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, input_time_length)
            tokens = self.patch_embedding(dummy)

        self.patch_embedding.train(was_training)
        return tokens.shape[1]

    def forward(self, x):
        # x: [B, C, T] or [B, 1, C, T]
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim != 4:
            raise ValueError("Input must be [B, C, T] or [B, 1, C, T]")

        x = self.patch_embedding(x)   # [B, m, k]
        x = self.transformer(x)       # [B, m, k]
        x = self.classifier(x)        # [B, n_classes]
        return x


# =========================
# helpers
# =========================
def make_loaders(train_df, val_df, test_df, cache, selected_channels, batch_size):
    """Create train, validation, and test DataLoaders for one fold."""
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

    # Use a seeded generator so train shuffling is reproducible.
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
    """Average model probabilities for ensemble prediction."""
    for m in models:
        m.eval()

    probs_all = []
    targets_all = []
    subjects_all = []

    # Disable gradients while evaluating validation or test data.
    with torch.no_grad():
        for X_batch, y_batch, subj_batch in loader:
            X_batch = X_batch.to(device)

            probs_sum = 0.0
            for m in models:
                logits = m(X_batch)
                probs_sum += torch.sigmoid(logits)

            probs = (probs_sum / len(models)).squeeze(-1).cpu().numpy()


            probs_all.extend(probs)
            targets_all.extend(y_batch.numpy())
            subjects_all.extend(subj_batch)

    return (
        np.array(probs_all, dtype=np.float32),
        np.array(targets_all, dtype=np.float32),
        np.array(subjects_all)
    )

def find_best_threshold(y_true, y_prob, metric="balanced_accuracy"):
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
    """Plot loss and accuracy curves for a completed fold."""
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

    model = EEGConformer(
        n_channels=len(selected_channels),
        input_time_length=SAMPLES,
        n_classes=1,
        emb_size=20,
        depth=2,
        num_heads=4,
        dropout=DROPOUT_RATE,
        temporal_kernel=25,
        pool_kernel=75,
        pool_stride=15,
        forward_expansion=2,
        cls_hidden_size=64,
        use_temporal_padding=True,
    ).to(device)

    if USE_POS_WEIGHT:
        n_pos = np.sum(y_train == 1)
        n_neg = np.sum(y_train == 0)
        pos_weight_value = n_neg / max(n_pos, 1)
        pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        # Binary cross-entropy expects raw logits from the model.
        criterion = nn.BCEWithLogitsLoss()

    # Adam updates model weights with L2 weight decay.
    optimizer = optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    # Track an averaged model after the SWA start epoch.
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

    # Train until max epochs or early stopping.
    for epoch in range(MAX_EPOCHS):
        # ---- train ----
        model.train()
        running_train_loss = 0.0
        train_probs_epoch = []
        train_targets_epoch = []

        for X_batch, y_batch, _ in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # Clear old gradients before the next backward pass.
            optimizer.zero_grad()
            logits = model(X_batch).squeeze(-1)
            loss = criterion(logits, y_batch)
            # Backpropagate the current batch loss.
            loss.backward()
            # Update model weights after backpropagation.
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

        # Disable gradients while evaluating validation or test data.
        with torch.no_grad():
            for X_batch, y_batch, _ in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                logits = model(X_batch).squeeze(-1)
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
        # Keep the best validation-loss checkpoints for the final ensemble.
        top_checkpoints.append(checkpoint)
        top_checkpoints = sorted(top_checkpoints, key=lambda x: x["val_loss"])[:ENSEMBLE_TOP_K]

        # Reset early stopping when validation loss improves.
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch + 1
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        # Update the SWA weights after the configured warm-up period.
        if USE_SWA and epoch >= swa_start_epoch:
            swa_model.update_parameters(model)
            swa_scheduler.step()

        # Stop training when validation loss has stalled.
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

    # Rebuild final models from the best checkpoints.
    final_models = []

    for ckpt in top_checkpoints:
        m = EEGConformer(
              n_channels=len(selected_channels),
              input_time_length=SAMPLES,
              n_classes=1,
              emb_size=20,
              depth=2,
              num_heads=4,
              dropout=DROPOUT_RATE,
              temporal_kernel=25,
              pool_kernel=75,
              pool_stride=15,
              forward_expansion=2,
              cls_hidden_size=64,
              use_temporal_padding=True,
        ).to(device)
        m.load_state_dict(ckpt["state_dict"])
        final_models.append(m)

    if USE_SWA and len(train_loader) > 0:
        update_bn(train_loader, swa_model, device=device)
        final_models.append(swa_model)

    # Pick the decision threshold using validation predictions.
    val_probs, val_targets, _ = predict_probs_ensemble(final_models, val_loader)

    if USE_FIXED_THRESHOLD:
        best_threshold = FIXED_THRESHOLD
        best_val_bal_acc = balanced_accuracy_score(
            val_targets,
            (val_probs >= best_threshold).astype(np.float32)
        )
    else:
        best_threshold, best_val_bal_acc = find_best_threshold(
            val_targets,
            val_probs,
            metric="balanced_accuracy"
        )

    print(
        f"Fold {fold_idx} | Validation threshold = {best_threshold:.3f} | "
        f"val_bal_acc = {best_val_bal_acc:.4f}"
    )

    # Evaluate the selected ensemble on held-out test subjects.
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

    # Store per-segment predictions for later error analysis.
    fold_predictions_df = pd.DataFrame({
        "fold": fold_idx,
        "subject": test_subjects,
        "target": test_targets.reshape(-1),
        "prob": test_probs.reshape(-1),
        "pred": metrics["y_pred"].reshape(-1),
        "threshold": best_threshold
    })

    # Store training curves and fold-level validation details.
    history = {
        "fold": fold_idx,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_threshold": best_threshold,
        "best_val_balanced_accuracy": best_val_bal_acc,
    }

    # Store the compact metric summary for this fold.
    row = {
        "fold": fold_idx,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_threshold": best_threshold,
        "best_val_balanced_accuracy": best_val_bal_acc,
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
# Prepare subject-level labels for StratifiedGroupKFold.
subjects = subject_level_df["subject"].values
subject_targets = subject_level_df["target"].values

# Create reusable splitters for each channel setup.
sgkfs = {}
for k in CHANNELS_TO_TEST.keys():
    sgkfs[k] = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

# Collect one summary row per experiment configuration.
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

    # Use the initially loaded data_cache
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
# %% [markdown] Notebook cell 18
# ### WALK only

# %% Notebook cell 19
from google.colab import drive
import os

# Mount Google Drive so Colab can read the project files.
drive.mount("/content/drive")

# Define project paths used for the dataset and manifest.
DRIVE_PROJECT_DIR = "/content/drive/MyDrive/diplom"
ZIP_PATH = "/content/drive/MyDrive/diplom/raw_normalized_zscore_per_subject_and_channel__TEST.zip"
LOCAL_PROJECT_DIR = "/content/diplom"
LOCAL_DATA_DIR = "/content/diplom/raw_normalized_zscore_per_subject_and_channel__TEST"

# Ensure the local working folder exists.
os.makedirs(LOCAL_PROJECT_DIR, exist_ok=True)

# Extract the dataset once into local Colab storage.
if not os.path.exists(LOCAL_DATA_DIR):
    print("Unzipping dataset to local Colab disk...")
    # Notebook shell command converted to Python for script syntax.
    subprocess.run(["unzip", "-q", ZIP_PATH, "-d", LOCAL_PROJECT_DIR], check=True)
else:
    print("Dataset already unzipped.")

# Point to the manifest CSV and local data root.
manifest_path = "/content/diplom/raw_normalized_zscore_per_subject_and_channel__TEST/MASTER_manifest_RAW_NORMALIZED.csv"
base_dir = LOCAL_PROJECT_DIR

# Sanity-check that the expected files are available.
print("Manifest exists:", os.path.exists(manifest_path))
print("Local data dir exists:", os.path.exists(LOCAL_DATA_DIR))
print("Base dir:", base_dir)

# Preview available NumPy segment files.
# Print a small preview of available segment files.
subprocess.run(f'find "{LOCAL_PROJECT_DIR}" -name "*.npy" | head', shell=True, check=False)
# Count extracted segment files.
subprocess.run(f'find "{LOCAL_PROJECT_DIR}" -name "*.npy" | wc -l', shell=True, check=False)

# Import analysis, ML, and PyTorch utilities.
import copy
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

# Keep notebook output focused on experiment logs.
warnings.filterwarnings("ignore")

# Fix randomness for reproducible splits and model training.
SEED = 42

def seed_everything(seed=42):
    """Set all random seeds used by this notebook."""
    # Seed Python, NumPy, and PyTorch generators.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Seed all CUDA devices when a GPU is available.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Make CuDNN deterministic for repeatable runs.
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

seed_everything(SEED)

# Choose whether to restrict the experiment to one activity type.
USE_ONLY_WALK = True
USE_ONLY_DANCE = False

# Configure frequency band, sampling rate, segment length, and folds.
LOWCUT = 13
HIGHCUT = 30
FS = 250
SAMPLES = 750

N_SPLITS = 5

# Map channel indices to EEG electrode names.
CHANNEL_NAMES = [
    "Fp1", "Fp2", "F3", "F4", "Fz", "T7", "C3", "Cz",
    "C4", "T8", "P3", "Pz", "P4", "P04"
]

SELECTED_CHANNELS = [0, 3, 6, 1, 7]
#SELECTED_CHANNELS = [0, 1,2,3,4 ,6, 7,8,10,11,12,13] # ohne T7, T8
SELECTED_CHANNEL_NAMES = [CHANNEL_NAMES[i] for i in SELECTED_CHANNELS]

# Set to False to run only with default/selected channels and frequency band
# Toggle exhaustive channel/frequency search versus one default run.
ALL_CHANNELS_ALL_FREQS = False # Reverted to original value

# Candidate frequency bands for search mode.
FREQ_BANDS_TO_TEST = [

    (1, 4),    # Delta
    (4, 8),    # Theta
    (1, 8),
    (1, 13),
    (4, 13),
    (8, 13),   # Alpha
    (1, 30),
    (4, 30),
    (8, 30),
    (13, 30),  # Beta
    (1, 45),
    (4, 45),
    (8, 45),
    (13, 45),
    (30, 45)   # Gamma (low)
]

# Define channel groups or combinations to evaluate.
CHANNELS_TO_TEST = {
    "All_14": list(range(len(CHANNEL_NAMES))),
    "Selected_5": [0, 3, 6, 1, 7],
    "Selected 12": [0, 1,2,3,4 ,6, 7,8,10,11,12,13],
   # "Frontal": [0, 1, 2, 3, 4],
   # "Temporal": [5, 9],
   # "Central": [6, 7, 8],
   # "Parietal_Occipital": [10, 11, 12, 13]
}


# Training hyperparameters for the EEG Conformer.
BATCH_SIZE = 32 # Reverted to original value
LR = 1e-4 # Reverted to original value
WEIGHT_DECAY = 1e-4 # Reverted to original value
DROPOUT_RATE = 0.6 # Reverted to original value
KERN_LENGTH = 64
F1_CH = 8 # Reverted to original value
D = 2 # Reverted to original value
USE_POS_WEIGHT = False
USE_DROPOUT2D = False # Reverted to original value

MAX_EPOCHS = 80 # Reverted to original value
PATIENCE = 10 # Reverted to original value

# Stochastic weight averaging and ensemble settings.
USE_SWA = True
SWA_START = 0.75
SWA_LR = 5e-5

ENSEMBLE_TOP_K = 3

# Set to False to find optimal threshold later
# Decision threshold for converting probabilities to classes.
USE_FIXED_THRESHOLD = True # Reverted to original value
FIXED_THRESHOLD = 0.75

# Select GPU when available.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load the manifest and remove labels outside the binary task.
df = pd.read_csv(manifest_path)

df = df[df["label_1"] != 2].reset_index(drop=True)

# Optionally keep only dance segments.
if USE_ONLY_DANCE:
    df = df[df["label_0_meaning"] == "dance"][["filepath", "subject", "label_2_meaning"]].reset_index(drop=True)

# Optionally keep only walk segments.
if USE_ONLY_WALK:
    df = df[df["label_0_meaning"] == "walk"][["filepath", "subject", "label_2_meaning"]].reset_index(drop=True)

# Exclude specified subjects
#subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6", "S15", "S13", "S1"]
subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6", "S15", "S13", "S9", "S1", "S10", "S4"]
#subjects_to_exclude = ["P9", "P2", "S12", "S14", "S7", "S5", "S6",]
df = df[~df["subject"].isin(subjects_to_exclude)].reset_index(drop=True)

# Encode autistic vs non-autistic as binary targets.
df["target"] = (df["label_2_meaning"] == "autistic").astype(np.float32)

print("Remaining segments:", len(df))
print("Remaining subjects:", df["subject"].nunique())
print("Class counts:")
print(df["target"].value_counts())

# Build one row per subject for group-aware splitting.
subject_level_df = (
    df.groupby("subject", as_index=False)
      .agg(target=("target", "first"))
)

print("Subject-level class counts:")
print(subject_level_df["target"].value_counts())

print("\nExample filepath from CSV:")
print(df["filepath"].iloc[0])

# Convert manifest paths to the extracted Colab folder layout.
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
    """Apply a Butterworth bandpass filter to one EEG segment."""
    # Convert the frequency band to normalized Butterworth cutoffs.
    nyq = 0.5 * fs

    if lowcut <= 0:
        raise ValueError(f"lowcut must be > 0, got {lowcut}")
    if highcut >= nyq:
        raise ValueError(f"highcut must be < Nyquist ({nyq}), got {highcut}")
    if lowcut >= highcut:
        raise ValueError(f"lowcut must be < highcut, got {lowcut} >= {highcut}")

    low = lowcut / nyq
    high = highcut / nyq

    # Design the bandpass filter.
    b, a = butter(order, [low, high], btype="band")
    # Filter each EEG channel independently.
    filtered = np.zeros_like(data)

    for ch in range(data.shape[0]):
        filtered[ch] = filtfilt(b, a, data[ch])

    return filtered

# =========================
# preload cache
# =========================
def preload_filtered_data(dataframe, lowcut=8, highcut=13):
    """Load, validate, filter, and cache segment arrays."""
    cache = {}
    missing_files = 0
    bad_shape_files = 0

    # Walk through manifest rows and load each matching segment.
    for idx, row in dataframe.iterrows():
        fp = row["filepath"].replace(
            "data/raw_normalized_zscore_per_subject_and_channel",
            "raw_normalized_zscore_per_subject_and_channel__TEST"
        )
        full_path = os.path.join(base_dir, fp)

        # Skip paths that are listed in the manifest but missing on disk.
        if not os.path.exists(full_path):
            missing_files += 1
            if missing_files <= 10:
                print("Missing:", full_path)
            continue

        arr = np.load(full_path)

        # Skip segments that do not match the expected channel/time shape.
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
# Preload and filter all segments before cross-validation.
data_cache = preload_filtered_data(df, lowcut=LOWCUT, highcut=HIGHCUT)
print("Cached arrays:", len(data_cache))

if len(data_cache) == 0:
    raise RuntimeError("No arrays were cached. Check manifest_path, base_dir, zip extraction, and filepath values in CSV.")

# =========================
# load dataset
# =========================
def load_dataset_from_cache(dataframe, cache, selected_channels=None):
    """Build X, y, and subject arrays from cached segment data."""
    X = []
    y = []
    subjects_used = []

    # Walk through manifest rows and load each matching segment.
    for idx, row in dataframe.iterrows():
        if idx not in cache:
            continue

        arr = cache[idx]

        # Keep only the requested EEG channels for this experiment.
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
    """Wrap EEG arrays for PyTorch DataLoader batches."""
    def __init__(self, X, y, subjects):
        # Add the singleton Conv2D input dimension expected by the model.
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.subjects = np.array(subjects)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.subjects[idx]


# =========================
# EEG Conformer (paper-style architecture)
# =========================

class PatchEmbedding(nn.Module):
    """Convert EEG samples into temporal tokens for the transformer."""
    def __init__(
        self,
        n_channels,
        emb_size=40,          # paper: k = 40
        temporal_kernel=25,   # paper: (1, 25)
        pool_kernel=75,       # paper: (1, 75)
        pool_stride=15,       # paper: (1, 15)
        dropout=0.5,
        use_temporal_padding=False,
    ):
        super().__init__()

        temporal_padding = temporal_kernel // 2 if use_temporal_padding else 0

        self.temporal_conv = nn.Conv2d(
            in_channels=1,
            out_channels=emb_size,
            kernel_size=(1, temporal_kernel),
            stride=(1, 1),
            padding=(0, temporal_padding),
            bias=False,
        )

        self.spatial_conv = nn.Conv2d(
            in_channels=emb_size,
            out_channels=emb_size,
            kernel_size=(n_channels, 1),
            stride=(1, 1),
            padding=(0, 0),
            bias=False,
        )

        self.batch_norm = nn.BatchNorm2d(emb_size)
        self.activation = nn.ELU()

        self.avg_pool = nn.AvgPool2d(
            kernel_size=(1, pool_kernel),
            stride=(1, pool_stride),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, 1, C, T]
        x = self.temporal_conv(x)   # [B, k, C, T']
        x = self.spatial_conv(x)    # [B, k, 1, T']
        x = self.batch_norm(x)
        x = self.activation(x)
        x = self.avg_pool(x)        # [B, k, 1, m]
        x = self.dropout(x)

        # Rearrange: [B, k, 1, m] -> [B, m, k]
        x = x.squeeze(2)
        x = x.transpose(1, 2)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Compute transformer self-attention over EEG tokens."""
    def __init__(self, emb_size=40, num_heads=10, dropout=0.5):
        super().__init__()
        assert emb_size % num_heads == 0, "emb_size must be divisible by num_heads"

        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_dim = emb_size // num_heads

        self.q_proj = nn.Linear(emb_size, emb_size)
        self.k_proj = nn.Linear(emb_size, emb_size)
        self.v_proj = nn.Linear(emb_size, emb_size)
        self.out_proj = nn.Linear(emb_size, emb_size)

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, m, k]
        B, N, E = x.shape

        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, N, E)
        out = self.out_proj(out)
        out = self.out_dropout(out)
        return out


class FeedForwardBlock(nn.Module):
    """Apply the transformer MLP block after attention."""
    def __init__(self, emb_size=40, expansion=4, dropout=0.5):
        super().__init__()
        hidden_size = expansion * emb_size
        self.net = nn.Sequential(
            nn.Linear(emb_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, emb_size),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    """One transformer block with residual attention and MLP layers."""
    def __init__(
        self,
        emb_size=40,
        num_heads=10,
        dropout=0.5,
        forward_expansion=4,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(emb_size)
        self.attention = MultiHeadSelfAttention(
            emb_size=emb_size,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.norm2 = nn.LayerNorm(emb_size)
        self.feed_forward = FeedForwardBlock(
            emb_size=emb_size,
            expansion=forward_expansion,
            dropout=dropout,
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """Stack multiple transformer encoder blocks."""
    def __init__(
        self,
        depth=6,              # paper experiment setting: N = 6
        emb_size=40,
        num_heads=10,         # paper experiment setting: h = 10
        dropout=0.5,
        forward_expansion=4,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                emb_size=emb_size,
                num_heads=num_heads,
                dropout=dropout,
                forward_expansion=forward_expansion,
            )
            for _ in range(depth)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ClassificationHead(nn.Module):
    """Flatten transformer tokens and predict the binary class logit."""
    def __init__(self, input_tokens, emb_size=40, hidden_size=256, n_classes=4, dropout=0.5):
        super().__init__()

        in_features = input_tokens * emb_size

        # paper: classifier consists of two fully-connected layers
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x):
        # x: [B, m, k]
        x = x.reshape(x.size(0), -1)   # flatten all tokens
        x = self.classifier(x)         # [B, n_classes]
        return x


class EEGConformer(nn.Module):
    """Combine patch embedding, transformer encoder, and classifier."""
    def __init__(
        self,
        n_channels=22,
        input_time_length=1000,
        n_classes=4,
        emb_size=40,
        depth=6,
        num_heads=10,
        dropout=0.5,
        temporal_kernel=25,
        pool_kernel=75,
        pool_stride=15,
        forward_expansion=4,
        cls_hidden_size=256,
        use_temporal_padding=False,
    ):
        super().__init__()

        self.patch_embedding = PatchEmbedding(
            n_channels=n_channels,
            emb_size=emb_size,
            temporal_kernel=temporal_kernel,
            pool_kernel=pool_kernel,
            pool_stride=pool_stride,
            dropout=dropout,
            use_temporal_padding=use_temporal_padding,
        )

        self.transformer = TransformerEncoder(
            depth=depth,
            emb_size=emb_size,
            num_heads=num_heads,
            dropout=dropout,
            forward_expansion=forward_expansion,
        )

        n_tokens = self._infer_n_tokens(n_channels, input_time_length)

        self.classifier = ClassificationHead(
            input_tokens=n_tokens,
            emb_size=emb_size,
            hidden_size=cls_hidden_size,
            n_classes=n_classes,
            dropout=dropout,
        )

    def _infer_n_tokens(self, n_channels, input_time_length):
        was_training = self.patch_embedding.training
        self.patch_embedding.eval()

        # Disable gradients while evaluating validation or test data.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, input_time_length)
            tokens = self.patch_embedding(dummy)

        self.patch_embedding.train(was_training)
        return tokens.shape[1]

    def forward(self, x):
        # x: [B, C, T] or [B, 1, C, T]
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim != 4:
            raise ValueError("Input must be [B, C, T] or [B, 1, C, T]")

        x = self.patch_embedding(x)   # [B, m, k]
        x = self.transformer(x)       # [B, m, k]
        x = self.classifier(x)        # [B, n_classes]
        return x


# =========================
# helpers
# =========================
def make_loaders(train_df, val_df, test_df, cache, selected_channels, batch_size):
    """Create train, validation, and test DataLoaders for one fold."""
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

    # Use a seeded generator so train shuffling is reproducible.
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
    """Average model probabilities for ensemble prediction."""
    for m in models:
        m.eval()

    probs_all = []
    targets_all = []
    subjects_all = []

    # Disable gradients while evaluating validation or test data.
    with torch.no_grad():
        for X_batch, y_batch, subj_batch in loader:
            X_batch = X_batch.to(device)

            probs_sum = 0.0
            for m in models:
                logits = m(X_batch)
                probs_sum += torch.sigmoid(logits)

            probs = (probs_sum / len(models)).squeeze(-1).cpu().numpy()


            probs_all.extend(probs)
            targets_all.extend(y_batch.numpy())
            subjects_all.extend(subj_batch)

    return (
        np.array(probs_all, dtype=np.float32),
        np.array(targets_all, dtype=np.float32),
        np.array(subjects_all)
    )

def find_best_threshold(y_true, y_prob, metric="balanced_accuracy"):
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
    """Plot loss and accuracy curves for a completed fold."""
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

    model = EEGConformer(
        n_channels=len(selected_channels),
        input_time_length=SAMPLES,
        n_classes=1,
        emb_size=20,
        depth=2,
        num_heads=4,
        dropout=DROPOUT_RATE,
        temporal_kernel=25,
        pool_kernel=75,
        pool_stride=15,
        forward_expansion=2,
        cls_hidden_size=64,
        use_temporal_padding=True,
    ).to(device)

    if USE_POS_WEIGHT:
        n_pos = np.sum(y_train == 1)
        n_neg = np.sum(y_train == 0)
        pos_weight_value = n_neg / max(n_pos, 1)
        pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        # Binary cross-entropy expects raw logits from the model.
        criterion = nn.BCEWithLogitsLoss()

    # Adam updates model weights with L2 weight decay.
    optimizer = optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    # Track an averaged model after the SWA start epoch.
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

    # Train until max epochs or early stopping.
    for epoch in range(MAX_EPOCHS):
        # ---- train ----
        model.train()
        running_train_loss = 0.0
        train_probs_epoch = []
        train_targets_epoch = []

        for X_batch, y_batch, _ in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # Clear old gradients before the next backward pass.
            optimizer.zero_grad()
            logits = model(X_batch).squeeze(-1)
            loss = criterion(logits, y_batch)
            # Backpropagate the current batch loss.
            loss.backward()
            # Update model weights after backpropagation.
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

        # Disable gradients while evaluating validation or test data.
        with torch.no_grad():
            for X_batch, y_batch, _ in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                logits = model(X_batch).squeeze(-1)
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
        # Keep the best validation-loss checkpoints for the final ensemble.
        top_checkpoints.append(checkpoint)
        top_checkpoints = sorted(top_checkpoints, key=lambda x: x["val_loss"])[:ENSEMBLE_TOP_K]

        # Reset early stopping when validation loss improves.
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch + 1
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        # Update the SWA weights after the configured warm-up period.
        if USE_SWA and epoch >= swa_start_epoch:
            swa_model.update_parameters(model)
            swa_scheduler.step()

        # Stop training when validation loss has stalled.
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

    # Rebuild final models from the best checkpoints.
    final_models = []

    for ckpt in top_checkpoints:
        m = EEGConformer(
              n_channels=len(selected_channels),
              input_time_length=SAMPLES,
              n_classes=1,
              emb_size=20,
              depth=2,
              num_heads=4,
              dropout=DROPOUT_RATE,
              temporal_kernel=25,
              pool_kernel=75,
              pool_stride=15,
              forward_expansion=2,
              cls_hidden_size=64,
              use_temporal_padding=True,
        ).to(device)
        m.load_state_dict(ckpt["state_dict"])
        final_models.append(m)

    if USE_SWA and len(train_loader) > 0:
        update_bn(train_loader, swa_model, device=device)
        final_models.append(swa_model)

    # Pick the decision threshold using validation predictions.
    val_probs, val_targets, _ = predict_probs_ensemble(final_models, val_loader)

    if USE_FIXED_THRESHOLD:
        best_threshold = FIXED_THRESHOLD
        best_val_bal_acc = balanced_accuracy_score(
            val_targets,
            (val_probs >= best_threshold).astype(np.float32)
        )
    else:
        best_threshold, best_val_bal_acc = find_best_threshold(
            val_targets,
            val_probs,
            metric="balanced_accuracy"
        )

    print(
        f"Fold {fold_idx} | Validation threshold = {best_threshold:.3f} | "
        f"val_bal_acc = {best_val_bal_acc:.4f}"
    )

    # Evaluate the selected ensemble on held-out test subjects.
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

    # Store per-segment predictions for later error analysis.
    fold_predictions_df = pd.DataFrame({
        "fold": fold_idx,
        "subject": test_subjects,
        "target": test_targets.reshape(-1),
        "prob": test_probs.reshape(-1),
        "pred": metrics["y_pred"].reshape(-1),
        "threshold": best_threshold
    })

    # Store training curves and fold-level validation details.
    history = {
        "fold": fold_idx,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_threshold": best_threshold,
        "best_val_balanced_accuracy": best_val_bal_acc,
    }

    # Store the compact metric summary for this fold.
    row = {
        "fold": fold_idx,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_threshold": best_threshold,
        "best_val_balanced_accuracy": best_val_bal_acc,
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
# Prepare subject-level labels for StratifiedGroupKFold.
subjects = subject_level_df["subject"].values
subject_targets = subject_level_df["target"].values

# Create reusable splitters for each channel setup.
sgkfs = {}
for k in CHANNELS_TO_TEST.keys():
    sgkfs[k] = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

# Collect one summary row per experiment configuration.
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

    # Use the initially loaded data_cache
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
