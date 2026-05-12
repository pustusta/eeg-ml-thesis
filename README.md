# EEG ML Thesis

This repository contains the preprocessing, feature-selection, and model-training code for an EEG-based binary classification thesis project.

The main task is to classify EEG segments as `autistic` or `non-autistic` using normalized EEG data, subject-aware cross-validation, and neural network models such as EEGNet and EEG Conformer.

## Reference Files

Two commented reference scripts are placed at the top level of the repository so they are easy to find:

```text
EEGNet_reference.py
EEG_Conformer_reference.py
```

These files are meant for reading and understanding the project. They explain the full EEGNet and EEG Conformer pipelines, including:

- what each major code block does
- why the experiment files are intentionally similar
- what the main `True` / `False` configuration variables control
- how data loading, filtering, channel selection, splitting, training, thresholding, and evaluation work
- how the EEGNet architecture works
- how the EEG Conformer architecture works

## Project Structure

```text
EEGNet_reference.py
EEG_Conformer_reference.py

data/
  MASTER_manifest_CLEAN.csv
  MASTER_manifest_RAW_NORMALIZED.csv

preprocessing_scripts/
  segmentation/
  artifact_handling/
  normalization/
  subject_selection/
  feature_selection/

training_scripts/
  eegnet/
  eeg-conformer/
```

Large data folders are not meant to be the main content of the repository. The preprocessed `cut_data` and normalized EEG arrays can be downloaded from the project Google Drive folder, while the original Move4AS dataset is available from Figshare.

## Data Sources

Preprocessed project data:

```text
https://drive.google.com/drive/folders/1haK5k7ednrD0RoFUJob3cUa5dFKBPesp
```

This Google Drive folder contains the prepared data used by the notebooks, including:

- `cut_data`
- normalized EEG segment arrays
- related manifest files

Original public dataset:

```text
https://springernature.figshare.com/articles/dataset/Move4AS_A_Multimodal_Dataset_Addressing_Motor_Function_in_Autism/28296518?file=54687659
```

The original dataset is **Move4AS: A Multimodal Dataset Addressing Motor Function in Autism**. It contains EEG and 3D motion data collected during walking and dancing imitation tasks. The dataset includes a non-autistic control group and an autistic clinical group.

Reference article:

```text
Paulo, J.R. et al. A Multimodal Dataset Addressing Motor Function in Autism.
Scientific Data 12, 959 (2025).
https://doi.org/10.1038/s41597-025-05313-0
```

## Important Note About Repetition

Many notebooks in this project are intentionally very similar.

This is done on purpose. The goal is consistency and safety: each experiment can be opened, checked, and run independently without needing to worry that hidden changes in another file will affect the result.

For example, EEGNet and EEG Conformer notebooks often share the same structure:

1. Mount/load the data.
2. Read the manifest.
3. Filter subjects or activities.
4. Select channels and frequency bands.
5. Build train/validation/test splits by subject.
6. Train the model.
7. Evaluate metrics and save fold-level results.

This structure makes the experiments easier to review and compare, because each notebook contains the full setup needed to reproduce its results.

## Main Workflows

### 1. Segmentation

Located in:

```text
preprocessing_scripts/segmentation/
```

These notebooks cut the original EEG recordings into fixed-length segments and help visually inspect individual segments.

### 2. Artifact Handling

Located in:

```text
preprocessing_scripts/artifact_handling/
```

This notebook creates the cleaned manifest used after manual artifact review:

```text
CLEAN_manifest_CREATION.ipynb
```

It loads the raw master manifest, removes EEG segments with known signal disconnections or invalid segment shapes, and checks the remaining class and activity distribution. In the current cleaned version, 546 problematic segments are excluded, reducing the manifest from 7253 to 6707 rows.

The resulting cleaned manifest is stored as:

```text
data/MASTER_manifest_CLEAN.csv
```

### 3. Normalization

Located in:

```text
preprocessing_scripts/normalization/
```

These notebooks normalize EEG data, especially per subject and per channel, so that model training is less affected by absolute amplitude differences between subjects.

### 4. Subject Selection

Located in:

```text
preprocessing_scripts/subject_selection/
```

These notebooks check subject groups and exclusion choices. This is important because the experiments use subject-level splitting, not random segment-level splitting.

The final ASD-vs-control experiments use a more homogeneous non-autistic control subset. During preliminary experiments, several non-autistic subjects consistently destabilized model performance. An additional exploratory subgroup analysis showed that these excluded controls were systematically distinguishable from the included controls, rather than arbitrary noisy samples.

Included control subgroup:

```text
S11, S16, S17, S19, S2, S3, S8, S18, S20
```

Excluded control subgroup:

```text
S12, S14, S7, S5, S6, S15, S13, S9, S1, S10, S4
```

The detailed motivation and subgroup-classification results are described in thesis section 4.4.6 and Appendix A.6.

### 5. Feature Selection

Located in:

```text
preprocessing_scripts/feature_selection/
```

These notebooks test different channel combinations and frequency bands. The goal is to find which EEG channels and frequency ranges work best for classification.

### 6. Final Training

Located in:

```text
training_scripts/eegnet/
training_scripts/eeg-conformer/
```

These notebooks run the final model configurations, including leave-one-subject-out or subject-aware evaluation setups.

## Data Manifests

The manifest CSV files describe where EEG segment files are stored after preprocessing and which labels they have. The large `.npy` segment files themselves should be downloaded from the Google Drive folder listed above.

Important files:

```text
data/MASTER_manifest_CLEAN.csv
data/MASTER_manifest_RAW_NORMALIZED.csv
```

`MASTER_manifest_CLEAN.csv` is the artifact-filtered manifest created after removing manually identified disconnected or invalid EEG segments. `MASTER_manifest_RAW_NORMALIZED.csv` points to the normalized EEG arrays used by the model notebooks.

The model scripts usually read a manifest, remove excluded subjects or labels, then construct a binary target:

```python
target = 1  # autistic
target = 0  # non-autistic
```

In the experiment scripts, `label_0_meaning` is used for the activity type, such as `walk` or `dance`. The diagnostic label is converted into the binary `target` column used by the neural networks.

## Models

The repository includes experiments with:

- EEGNet
- EEG Conformer

The EEGNet pipeline includes:

- bandpass filtering
- channel selection
- subject-aware train/validation/test splits
- PyTorch dataset and dataloaders
- compact convolutional EEG classification
- threshold selection
- fold-level metrics
- confusion matrices and classification reports

The EEG Conformer pipeline includes:

- bandpass filtering
- channel selection
- subject-aware train/validation/test splits
- PyTorch dataset and dataloaders
- transformer-based EEG classification
- threshold selection
- fold-level metrics
- confusion matrices and classification reports

## Evaluation

The project uses subject-aware splitting to reduce data leakage.

Common metrics:

- accuracy
- balanced accuracy
- F1 score
- ROC AUC
- confusion matrix
- recall for autistic and non-autistic classes

Balanced accuracy is especially important because the number of segments or subjects per class may not be perfectly balanced.

The experiments also create fold-level outputs such as `summary_df`, `splits_df`, and prediction tables. These make it possible to inspect subject splits, per-fold performance, selected thresholds, and segment-level predictions after training.

## Running the Code

Most notebooks were written for Google Colab.

Typical setup:

1. Upload or mount the dataset in Google Drive.
2. Open the notebook in Colab.
3. Check the paths at the top of the notebook.
4. Run the cells from top to bottom.

The notebooks expect paths similar to:

```text
/content/drive/MyDrive/diplom/
/content/diplom/
```

If running locally, paths may need to be changed.

## Requirements

The main Python libraries are:

- numpy
- pandas
- matplotlib
- scipy
- scikit-learn
- torch

## Commented Reference Scripts

The files below are meant to make the EEGNet and EEG Conformer experiment pipelines easier to read:

```text
EEGNet_reference.py
EEG_Conformer_reference.py
```

They keep the notebook-like structure with `# %%` cell markers and detailed comments. Each file explains the main True/False configuration variables, data preparation, channel and frequency selection, subject-aware splitting, training, threshold selection, evaluation metrics, confusion matrices, and the model architecture.

The notebooks remain the main interactive Colab workflow. The reference `.py` files are provided as readable documentation-style versions for understanding, checking, and explaining the code.
