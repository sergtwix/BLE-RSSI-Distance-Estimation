# -*- coding: utf-8 -*-
"""
VARIANT B — STAGE 1
Screening of 6 neural-network architectures for BLE RSSI distance estimation.

Protocol fixed for the dissertation:
    • Dataset configuration: OVERALL only.
    • Input window: W = 20 RSSI samples.
    • Four input channels are created inside the model:
      raw RSSI, delta RSSI, within-window std, within-window z-score.
    • Target: 17 distance classes, 0.0 ... 8.0 m, step 0.5 m.
    • Five predefined pair-group folds; only F1, F3 and F4 (TUNE) are used.
    • F2 and F5 (CONF) are reserved for later confirmation.
    • Per fold: 8 TRAIN physical pairs + 2 VALIDATION physical pairs.
    • NO TEST set is used in Stage 1.
    • Training seeds are exactly [42, 43, 44] for every model and every fold.
    • Primary selection metric: mean VALIDATION Soft MAE [m].

Dynamic balancing:
    1. Among all non-zero cells pair × distance × scenario(0/1), find the
       smallest available number of windows q_nonzero.
    2. For 0 m, scenario 2 is the shared measurement. Its capacity in q-units
       is floor(min_zero_count / 2), because every distance class must contain
       the same total amount 2q per physical pair.
    3. q = min(q_nonzero, floor(min_zero_count / 2)).
    4. For every pair and every non-zero distance:
           scenario 0 -> q windows
           scenario 1 -> q windows
       For every pair at 0 m:
           scenario 2 -> 2q windows

Thus every pair × distance class contributes exactly 2q windows, every
physical pair has equal weight, every distance class has equal weight, and
LoS / single-body obstruction are exactly balanced at non-zero distances.

Output policy:
    • NO .keras model files are saved.
    • History CSV is saved for every run.
    • Validation confusion matrix is saved for every run as:
          cm.csv   - raw counts
          cmn.csv  - row-normalised percentages
          cm.png   - row-normalised heat map
    • All report/audit files are saved.

Short output structure for one-model Kaggle jobs:
    /kaggle/working/S1_TUNE_M1/
        F1/42/hist.csv
              cm.csv
              cmn.csv
              cm.png
        F1/43/...
        ...
        F4/44/...
        runs.csv
        pairs.csv
        folds.csv
        model.csv
        pre.csv
        post.csv
        bal.csv
        faudit.csv
        integrity.txt
        cfg.json
        arch.txt
        done.txt

Default execution (Kaggle, Colab or local):
    RUN_ALL_MODELS = True
    All six models are trained sequentially (M1 through M6).
    Only the three TUNE folds are executed (F1, F3, F4).
    One model = 3 folds × 3 seeds = 9 trainings.
    Six models = 54 trainings in total.
    All-model output: S1_TUNE_ALL6/M1/... through S1_TUNE_ALL6/M6/...
    Optional single-model job: set RUN_ALL_MODELS=False and select SINGLE_MODEL.
"""

import os
import glob
import json
import shutil
import random
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import (
    Conv1D,
    Dense,
    Input,
    Dropout,
    BatchNormalization,
    GlobalAveragePooling1D,
    LSTM,
    GRU,
    LayerNormalization,
    MultiHeadAttention,
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.utils import to_categorical

from sklearn.metrics import confusion_matrix


# =============================================================================
# 1. FIXED EXPERIMENT SETTINGS
# =============================================================================

COUNT = 20
NUM_CLASSES = 17
DISTANCE_STEP_M = 0.5
BIN_START_M = 0.0
DATASET_CONFIGURATION = "OVERALL"

EXPECTED_PAIRS = [
    "20-21",
    "20-24",
    "20-26",
    "21-22",
    "21-25",
    "22-24",
    "22-26",
    "24-25",
    "24-26",
    "25-26",
]

EXPECTED_SCENARIOS = [0, 1, 2]

# EXACT SAME THREE TRAINING SEEDS FOR EVERY MODEL AND EVERY FOLD.
RUN_SEEDS = [42, 43, 44]

# One independent seed only for constructing the fixed balanced dataset.
# It is NOT a training seed.
BALANCE_SEED = 20260922

# Keep the complete predefined protocol for auditing.
# Only TUNE folds (F1/F3/F4) are used in Stage 1 and Stage 2.
# CONF folds (F2/F5) are reserved for confirmation after tuning.
ALL_FOLDS = [
    {"fold_id": 1, "role": "TUNE", "val_pairs": ["20-21", "22-24"]},
    {"fold_id": 2, "role": "CONF", "val_pairs": ["20-24", "22-26"]},
    {"fold_id": 3, "role": "TUNE", "val_pairs": ["20-26", "24-25"]},
    {"fold_id": 4, "role": "TUNE", "val_pairs": ["21-22", "25-26"]},
    {"fold_id": 5, "role": "CONF", "val_pairs": ["21-25", "24-26"]},
]

# Active folds: used by the training loop, fold audit and result reports.
ACTIVE_FOLD_ROLE = "TUNE"
FOLDS = [fold for fold in ALL_FOLDS if fold["role"] == ACTIVE_FOLD_ROLE]

# Training settings for initial architecture screening.
EPOCHS = 50
BATCH_SIZE = 64
FIT_VERBOSE = 2
LEARNING_RATE = 1e-4
LABEL_SMOOTHING = 0.05

# Model development is controlled by VALIDATION Soft MAE, not accuracy.
EARLY_STOP_MONITOR = "val_soft_mae_m"
EARLY_STOP_MODE = "min"
EARLY_STOP_PATIENCE = 7

REDUCE_LR_MONITOR = "val_soft_mae_m"
REDUCE_LR_MODE = "min"
REDUCE_LR_PATIENCE = 4

# Dataset is explicitly balanced, so class weights are not used.
USE_CLASS_WEIGHTS = False

# Request deterministic TensorFlow operations when supported.
ENABLE_TF_DETERMINISM = True

# Reports only; models are intentionally NOT saved in Stage 1.
SAVE_HISTORY = True
SAVE_CONFUSION_MATRIX = True
SAVE_MODEL_SUMMARY = True
CREATE_ZIP = True


# =============================================================================
# 2. MODELS / JOB SPLITTING
# =============================================================================

ALL_MODELS = [
    "M1_CNN",
    "M2_GRU",
    "M3_LSTM",
    "M4_CNN_GRU",
    "M5_CNN_LSTM",
    "M6_CNN_TRANSFORMER",
]

MODEL_TAG = {
    "M1_CNN": "M1",
    "M2_GRU": "M2",
    "M3_LSTM": "M3",
    "M4_CNN_GRU": "M4",
    "M5_CNN_LSTM": "M5",
    "M6_CNN_TRANSFORMER": "M6",
}

# Default: train all six architectures sequentially in one job.
RUN_ALL_MODELS = True
SINGLE_MODEL = "M4_CNN_GRU"

if RUN_ALL_MODELS:
    MODELS = ALL_MODELS.copy()
else:
    if SINGLE_MODEL not in ALL_MODELS:
        raise ValueError(f"Unknown SINGLE_MODEL={SINGLE_MODEL}. Allowed: {ALL_MODELS}")
    MODELS = [SINGLE_MODEL]


# =============================================================================
# 3. BASELINE ARCHITECTURE SETTINGS
# =============================================================================

CNN_FILTERS_BASE = [64, 64, 128]
RNN_UNITS_BASE = 64
DENSE_UNITS_BASE = 64

TRANSFORMER_CNN_FILTERS = [64, 64, 128]
TRANSFORMER_NUM_HEADS = 4
TRANSFORMER_KEY_DIM = 32
TRANSFORMER_FF_DIM = 128
TRANSFORMER_DROPOUT = 0.3

KERNEL_SIZE = 3
REG_STRENGTH = 0.0003
GAUSSIAN_NOISE = 0.05
RNN_DROPOUT = 0.3
RECURRENT_DROPOUT = 0.2
HEAD_DROPOUT = 0.4


# =============================================================================
# 4. INPUT / OUTPUT PATHS
# =============================================================================

KAGGLE_DATA_FILE = None
KAGGLE_DATASET_HINT = None

RESUME_MODE = True
AUTO_FIND_RESUME = True
KAGGLE_RESUME_SOURCE = None
RESUME_ROOT = None

RUN_TIMESTAMP = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def find_kaggle_data_file(filename, root="/kaggle/input", hint=None):
    candidates = sorted(glob.glob(os.path.join(root, "**", filename), recursive=True))
    if not candidates:
        raise SystemExit(
            f"DATA FILE NOT FOUND: {filename}\n"
            f"Add the Variant-B dataset through Kaggle Add Input.\n"
            f"Searched under: {root}"
        )

    print("=" * 100)
    print(f"KAGGLE CANDIDATES FOR {filename}")
    print("=" * 100)
    for p in candidates:
        print(p)

    filtered = candidates
    if hint:
        hinted = [p for p in candidates if str(hint).lower() in p.lower()]
        if hinted:
            filtered = hinted
            print(f"KAGGLE_DATASET_HINT matched: {hint}")
        else:
            print(f"WARNING: KAGGLE_DATASET_HINT matched nothing: {hint}")

    selected = sorted(filtered, key=lambda p: (len(p), p))[0]
    print(f"SELECTED: {selected}")
    print("=" * 100)
    return selected


def count_csv_rows(path):
    try:
        return len(pd.read_csv(path))
    except Exception:
        return -1


def find_resume_source(input_root, root_name):
    candidates = sorted(
        glob.glob(os.path.join(input_root, "**", "runs.csv"), recursive=True)
    )
    exact = []
    for csv_path in candidates:
        folder = os.path.dirname(csv_path)
        if os.path.basename(folder) == root_name:
            exact.append((count_csv_rows(csv_path), folder))

    if not exact:
        return None

    exact.sort(reverse=True)
    selected = exact[0][1]
    print("=" * 100)
    print("RESUME SOURCE")
    print("=" * 100)
    for n, folder in exact:
        print(f"rows={n} | {folder}")
    print(f"SELECTED RESUME: {selected}")
    print("=" * 100)
    return selected


def copy_resume_tree(source, destination):
    if not source or not os.path.isdir(source):
        return
    if os.path.abspath(source) == os.path.abspath(destination):
        return
    os.makedirs(destination, exist_ok=True)
    shutil.copytree(source, destination, dirs_exist_ok=True)
    print(f"RESUME COPIED:\n  FROM: {source}\n  TO:   {destination}")


# Very short root names.
if len(MODELS) == 1:
    ROOT_NAME = f"S1_TUNE_{MODEL_TAG[MODELS[0]]}"
else:
    ROOT_NAME = "S1_TUNE_ALL6"

IS_KAGGLE = os.path.isdir("/kaggle/input") and os.path.isdir("/kaggle/working")

if IS_KAGGLE:
    ENVIRONMENT = "KAGGLE"
    INPUT_ROOT = "/kaggle/input"
    OUTPUT_ROOT = "/kaggle/working"

    if KAGGLE_DATA_FILE is not None:
        DATA_FILE = KAGGLE_DATA_FILE
        if not os.path.exists(DATA_FILE):
            raise SystemExit(f"KAGGLE_DATA_FILE does not exist:\n{DATA_FILE}")
    else:
        DATA_FILE = find_kaggle_data_file(
            f"data_neiron_{COUNT}.csv",
            root=INPUT_ROOT,
            hint=KAGGLE_DATASET_HINT,
        )

    EXP_ROOT = RESUME_ROOT or os.path.join(OUTPUT_ROOT, ROOT_NAME)

    if RESUME_MODE:
        resume_source = KAGGLE_RESUME_SOURCE
        if resume_source is None and AUTO_FIND_RESUME:
            resume_source = find_resume_source(INPUT_ROOT, ROOT_NAME)
        if resume_source:
            copy_resume_tree(resume_source, EXP_ROOT)

else:
    try:
        import google.colab  # type: ignore
        from google.colab import drive  # type: ignore

        ENVIRONMENT = "COLAB"
        drive.mount("/content/drive")
        BASE = "/content/drive/MyDrive/DICERTACAO/17-CLASSES"
        DATA_FILE = os.path.join(BASE, str(COUNT), f"data_neiron_{COUNT}.csv")
        EXP_ROOT = RESUME_ROOT or os.path.join(BASE, "Experiments_Results", ROOT_NAME)

    except ImportError:
        ENVIRONMENT = "LOCAL"
        try:
            CODE_DIR = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            CODE_DIR = os.getcwd()
        PROJECT_ROOT = os.path.dirname(CODE_DIR)
        DATA_FILE = os.path.join(
            PROJECT_ROOT, "DATA", "Windows", str(COUNT), f"data_neiron_{COUNT}.csv"
        )
        EXP_ROOT = RESUME_ROOT or os.path.join(CODE_DIR, ROOT_NAME)

os.makedirs(EXP_ROOT, exist_ok=True)

# Short report names.
RUNS_CSV = os.path.join(EXP_ROOT, "runs.csv")
PAIRS_CSV = os.path.join(EXP_ROOT, "pairs.csv")
FOLDS_CSV = os.path.join(EXP_ROOT, "folds.csv")
MODEL_CSV = os.path.join(EXP_ROOT, "model.csv")
TOP3_CSV = os.path.join(EXP_ROOT, "top3.csv")
PRE_CSV = os.path.join(EXP_ROOT, "pre.csv")
POST_CSV = os.path.join(EXP_ROOT, "post.csv")
BAL_CSV = os.path.join(EXP_ROOT, "bal.csv")
FOLD_AUDIT_CSV = os.path.join(EXP_ROOT, "faudit.csv")
INTEGRITY_TXT = os.path.join(EXP_ROOT, "integrity.txt")
CONFIG_JSON = os.path.join(EXP_ROOT, "cfg.json")
DONE_TXT = os.path.join(EXP_ROOT, "done.txt")
ARCH_TXT = os.path.join(EXP_ROOT, "arch.txt")

print("=" * 100)
print("VARIANT B — STAGE 1")
print("=" * 100)
print(f"ENVIRONMENT: {ENVIRONMENT}")
print(f"DATA_FILE:   {DATA_FILE}")
print(f"OUTPUT:      {EXP_ROOT}")
print(f"MODELS:      {MODELS}")
print(f"FOLDS:       {[f['fold_id'] for f in FOLDS]} ({ACTIVE_FOLD_ROLE})")
print(f"SEEDS:       {RUN_SEEDS}")
print("=" * 100)


# =============================================================================
# 5. REPRODUCIBILITY
# =============================================================================


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


if ENABLE_TF_DETERMINISM:
    try:
        tf.config.experimental.enable_op_determinism()
        print("TensorFlow deterministic operations: ENABLED")
    except Exception as exc:
        print(f"WARNING: deterministic operations could not be enabled: {exc}")

set_all_seeds(RUN_SEEDS[0])


# =============================================================================
# 6. PROTOCOL CHECKS
# =============================================================================


def normalize_pair_group(value):
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none"}:
        return None
    parts = text.split("-")
    if len(parts) != 2:
        return None
    try:
        a = int(parts[0].strip())
        b = int(parts[1].strip())
    except ValueError:
        return None
    if a == b:
        return None
    return f"{min(a, b)}-{max(a, b)}"


def pair_members(pair):
    a, b = pair.split("-")
    return {int(a), int(b)}


def validate_folds():
    expected = set(EXPECTED_PAIRS)
    seen_val = []

    if len(ALL_FOLDS) != 5 or {f["fold_id"] for f in ALL_FOLDS} != {1, 2, 3, 4, 5}:
        raise SystemExit("Expected the five predefined folds F1 through F5.")
    if {f["fold_id"] for f in FOLDS} != {1, 3, 4} or len(FOLDS) != 3:
        raise SystemExit("Stage 1 must use only TUNE folds F1, F3 and F4.")
    if any(f["role"] != "CONF" for f in ALL_FOLDS if f["fold_id"] in (2, 5)):
        raise SystemExit("F2 and F5 must be reserved for confirmation.")

    # Validate the full partition, not just its three active folds.
    for fold in ALL_FOLDS:
        vals = list(fold["val_pairs"])
        if len(vals) != 2 or len(set(vals)) != 2:
            raise SystemExit(f"Fold {fold['fold_id']} must have two distinct VAL pairs.")
        unknown = set(vals) - expected
        if unknown:
            raise SystemExit(f"Fold {fold['fold_id']} unknown pairs: {sorted(unknown)}")
        if pair_members(vals[0]) & pair_members(vals[1]):
            raise SystemExit(
                f"Fold {fold['fold_id']} VAL pairs share smartphone ID: {vals}"
            )
        train = sorted(expected - set(vals))
        if len(train) != 8:
            raise SystemExit(f"Fold {fold['fold_id']} must have 8 TRAIN pairs.")
        seen_val.extend(vals)

    counts = pd.Series(seen_val).value_counts().to_dict()
    wrong = {p: counts.get(p, 0) for p in EXPECTED_PAIRS if counts.get(p, 0) != 1}
    if wrong:
        raise SystemExit(
            f"Every pair must appear exactly once across the five predefined validation folds. Problems: {wrong}"
        )

    print("FULL FOLD PROTOCOL: PASSED | ACTIVE: F1, F3, F4 (TUNE)")
    for fold in FOLDS:
        train = sorted(expected - set(fold["val_pairs"]))
        print(
            f"F{fold['fold_id']} | role={fold['role']} | "
            f"VAL={fold['val_pairs']} | TRAIN={train}"
        )


validate_folds()


# =============================================================================
# 7. DATASET AUDIT + DYNAMIC BALANCING
# =============================================================================


def save_integrity(lines, mode="w"):
    with open(INTEGRITY_TXT, mode, encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_audit(df):
    out = (
        df.groupby(["pair_group", "distance", "scenario"], as_index=False)
        .size()
        .rename(columns={"size": "rows"})
        .sort_values(["pair_group", "distance", "scenario"])
        .reset_index(drop=True)
    )
    out.insert(2, "distance_m", (out["distance"] - 1) * DISTANCE_STEP_M)
    return out


def validate_raw_dataset(df):
    report = [
        "VARIANT B — STAGE 1 DATASET INTEGRITY REPORT",
        "=" * 100,
        f"Timestamp: {datetime.now().isoformat()}",
        f"Data file: {DATA_FILE}",
        f"Rows loaded: {len(df)}",
        f"Columns: {list(df.columns)}",
    ]

    feature_cols = [f"x{i}" for i in range(1, COUNT + 1)]
    required = feature_cols + ["distance", "pair_group", "scenario"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        report.append(f"FAIL: missing columns: {missing}")
        save_integrity(report)
        raise SystemExit(f"Missing required Variant-B columns: {missing}")

    if "direction" in df.columns:
        report.append(
            "WARNING: direction exists in CSV but is not used as model input. "
            "Final merged Variant-B data normally omits it."
        )

    for c in feature_cols + ["distance", "scenario"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["pair_group"] = df["pair_group"].apply(normalize_pair_group)

    bad_numeric = df[feature_cols + ["distance", "scenario"]].isna().any(axis=1)
    bad_pair = df["pair_group"].isna()
    bad = bad_numeric | bad_pair
    if bad.any():
        n = int(bad.sum())
        report.append(f"FAIL: invalid rows: {n}")
        save_integrity(report)
        raise SystemExit(f"Invalid rows found: {n}. Fix dataset before training.")

    x = df[feature_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        report.append("FAIL: non-finite RSSI values detected.")
        save_integrity(report)
        raise SystemExit("Non-finite RSSI values detected.")

    df["distance"] = df["distance"].astype(int)
    df["scenario"] = df["scenario"].astype(int)

    expected_classes = list(range(1, NUM_CLASSES + 1))
    found_classes = sorted(df["distance"].unique().tolist())
    if found_classes != expected_classes:
        report.append(
            f"FAIL: class set mismatch. expected={expected_classes}, found={found_classes}"
        )
        save_integrity(report)
        raise SystemExit("Distance-class set is incorrect.")

    found_pairs = sorted(df["pair_group"].unique().tolist())
    if found_pairs != EXPECTED_PAIRS:
        missing_pairs = sorted(set(EXPECTED_PAIRS) - set(found_pairs))
        extra_pairs = sorted(set(found_pairs) - set(EXPECTED_PAIRS))
        report.append(f"FAIL: pairs missing={missing_pairs}, extra={extra_pairs}")
        save_integrity(report)
        raise SystemExit(
            f"Physical-pair set mismatch. Missing={missing_pairs}, Extra={extra_pairs}"
        )

    found_scenarios = sorted(df["scenario"].unique().tolist())
    if found_scenarios != EXPECTED_SCENARIOS:
        report.append(
            f"FAIL: scenario set mismatch. expected={EXPECTED_SCENARIOS}, "
            f"found={found_scenarios}"
        )
        save_integrity(report)
        raise SystemExit("Scenario set is incorrect.")

    # 0 m = class 1 = scenario 2 only.
    # 0.5..8.0 m = classes 2..17 = scenarios 0 and 1 only.
    wrong_semantics = (
        ((df["distance"] == 1) & (df["scenario"] != 2))
        | ((df["distance"] >= 2) & (~df["scenario"].isin([0, 1])))
    )
    if wrong_semantics.any():
        n = int(wrong_semantics.sum())
        report.append(f"FAIL: invalid class/scenario rows: {n}")
        save_integrity(report)
        raise SystemExit(
            f"Invalid class/scenario structure: {n} rows. "
            "0 m must be scenario 2 only; non-zero distances must be scenario 0/1 only."
        )

    counts = df.groupby(["pair_group", "distance", "scenario"]).size()
    missing_cells = []
    for pair in EXPECTED_PAIRS:
        if int(counts.get((pair, 1, 2), 0)) <= 0:
            missing_cells.append((pair, 1, 2))
        for cls in range(2, NUM_CLASSES + 1):
            for sc in (0, 1):
                if int(counts.get((pair, cls, sc), 0)) <= 0:
                    missing_cells.append((pair, cls, sc))

    if missing_cells:
        report.append(f"FAIL: missing expected cells: {missing_cells}")
        save_integrity(report)
        raise SystemExit(f"Missing pair/class/scenario cells: {missing_cells}")

    report.extend(
        [
            "PASS: RSSI features are numeric and finite.",
            "PASS: all 17 distance classes are present.",
            "PASS: all 10 physical pair groups are present.",
            "PASS: scenarios 0, 1 and 2 are present.",
            "PASS: scenario semantics match Variant B.",
            "PASS: every expected pair/class/scenario cell exists.",
        ]
    )
    save_integrity(report)
    return df, feature_cols


def build_balance_table(df):
    counts = df.groupby(["pair_group", "distance", "scenario"]).size()
    rows = []

    # Zero-distance cells.
    for pair in EXPECTED_PAIRS:
        n = int(counts.get((pair, 1, 2), 0))
        rows.append(
            {
                "pair_group": pair,
                "distance": 1,
                "distance_m": 0.0,
                "scenario": 2,
                "available": n,
                "cell_type": "ZERO_SHARED",
                "q_capacity": n // 2,
            }
        )

    # Non-zero scenario-specific cells.
    for pair in EXPECTED_PAIRS:
        for cls in range(2, NUM_CLASSES + 1):
            for sc in (0, 1):
                n = int(counts.get((pair, cls, sc), 0))
                rows.append(
                    {
                        "pair_group": pair,
                        "distance": cls,
                        "distance_m": (cls - 1) * DISTANCE_STEP_M,
                        "scenario": sc,
                        "available": n,
                        "cell_type": "NONZERO",
                        "q_capacity": n,
                    }
                )

    table = pd.DataFrame(rows)

    nonzero = table[table["cell_type"] == "NONZERO"]
    zero = table[table["cell_type"] == "ZERO_SHARED"]

    q_nonzero = int(nonzero["available"].min())
    min_zero = int(zero["available"].min())
    q_zero = int(min_zero // 2)
    q = int(min(q_nonzero, q_zero))

    if q <= 0:
        raise SystemExit(
            f"Dynamic balancing failed: q={q}, q_nonzero={q_nonzero}, q_zero={q_zero}"
        )

    table["q_final"] = q
    table["selected"] = np.where(
        table["cell_type"] == "ZERO_SHARED",
        2 * q,
        q,
    )
    table["unused"] = table["available"] - table["selected"]

    # Print the limiting cells for auditability.
    limiting = table.sort_values(["q_capacity", "available"]).head(20)
    print("=" * 100)
    print("DYNAMIC BALANCING")
    print("=" * 100)
    print(f"Minimum NON-ZERO cell:                 q_nonzero = {q_nonzero}")
    print(f"Minimum ZERO scenario-2 count:         min_zero  = {min_zero}")
    print(f"ZERO capacity expressed in q units:    q_zero    = {q_zero}")
    print(f"FINAL q = min(q_nonzero, q_zero):      q         = {q}")
    print(f"Rows per pair × distance class:                    {2*q}")
    print("Smallest/limiting cells:")
    print(
        limiting[
            [
                "pair_group",
                "distance_m",
                "scenario",
                "available",
                "cell_type",
                "q_capacity",
                "selected",
            ]
        ].to_string(index=False)
    )
    print("=" * 100)

    return table, q_nonzero, min_zero, q_zero, q


def sample_exact(part, n, seed):
    if len(part) < n:
        raise RuntimeError(f"Requested {n}, available {len(part)}")
    if len(part) == n:
        return part.copy()
    return part.sample(n=n, replace=False, random_state=seed)


def build_balanced_dataset(df, q):
    """
    Build the fixed balanced Overall dataset and print the balancing process
    pair-by-pair and distance-class-by-distance-class.

    For each physical pair:
      - 0.0 m: shared scenario 2 -> 2q windows
      - 0.5..8.0 m: scenario 0 -> q and scenario 1 -> q
    """
    parts = []
    counter = 0
    rows_per_pair = NUM_CLASSES * 2 * q

    print("=" * 118)
    print("BALANCING DATASET — PAIR / CLASS / SCENARIO PROGRESS")
    print("=" * 118)
    print(f"Final q: {q}")
    print(f"Target per non-zero scenario cell: q = {q}")
    print(f"Target for shared 0 m scenario-2 cell: 2q = {2*q}")
    print(f"Target per pair × distance class: 2q = {2*q}")
    print(f"Target rows per physical pair: {rows_per_pair}")
    print("=" * 118)

    for pair_idx, pair in enumerate(EXPECTED_PAIRS, start=1):
        print()
        print("-" * 118)
        print(f"PAIR {pair_idx:02d}/{len(EXPECTED_PAIRS)}: {pair}")
        print("-" * 118)

        # 0 m: only shared scenario 2, but take DOUBLE q.
        part = df[
            (df["pair_group"] == pair)
            & (df["distance"] == 1)
            & (df["scenario"] == 2)
        ]
        available = len(part)
        selected = 2 * q
        parts.append(sample_exact(part, selected, BALANCE_SEED + counter))
        counter += 1
        print(
            f"  0.0 m | shared sc=2 | available={available:6d} | "
            f"selected={selected:6d} | unused={available-selected:6d}"
        )

        # Non-zero distances: q from LoS + q from one-body obstruction.
        for cls in range(2, NUM_CLASSES + 1):
            distance_m = (cls - 1) * DISTANCE_STEP_M

            part0 = df[
                (df["pair_group"] == pair)
                & (df["distance"] == cls)
                & (df["scenario"] == 0)
            ]
            part1 = df[
                (df["pair_group"] == pair)
                & (df["distance"] == cls)
                & (df["scenario"] == 1)
            ]

            n0 = len(part0)
            n1 = len(part1)

            parts.append(sample_exact(part0, q, BALANCE_SEED + counter))
            counter += 1
            parts.append(sample_exact(part1, q, BALANCE_SEED + counter))
            counter += 1

            print(
                f"  {distance_m:>3.1f} m | "
                f"sc0 avail={n0:6d} -> {q:6d} | "
                f"sc1 avail={n1:6d} -> {q:6d} | "
                f"class total={2*q:6d}"
            )

        print(f"  PAIR {pair} COMPLETE -> selected rows = {rows_per_pair}")

    out = pd.concat(parts, ignore_index=True)
    print()
    print("=" * 118)
    print(f"ALL PAIRS BALANCED BEFORE FINAL SHUFFLE -> rows = {len(out)}")
    print("Shuffling the fixed balanced dataset with BALANCE_SEED... ")
    out = out.sample(frac=1.0, random_state=BALANCE_SEED).reset_index(drop=True)
    print("BALANCING/SAMPLING COMPLETE.")
    print("=" * 118)
    return out


def validate_balanced_dataset(df, q):
    per_pair_class = 2 * q
    expected_total = len(EXPECTED_PAIRS) * NUM_CLASSES * per_pair_class
    expected_pair_total = NUM_CLASSES * per_pair_class
    expected_class_total = len(EXPECTED_PAIRS) * per_pair_class

    if len(df) != expected_total:
        raise SystemExit(
            f"Balanced total mismatch: expected={expected_total}, found={len(df)}"
        )

    # Every physical pair has equal total weight.
    pair_counts = df["pair_group"].value_counts().to_dict()
    for pair in EXPECTED_PAIRS:
        if int(pair_counts.get(pair, 0)) != expected_pair_total:
            raise SystemExit(
                f"Pair balance failed: {pair}, expected={expected_pair_total}, "
                f"found={pair_counts.get(pair, 0)}"
            )

    # Every distance class has equal global weight.
    class_counts = df["distance"].value_counts().to_dict()
    for cls in range(1, NUM_CLASSES + 1):
        if int(class_counts.get(cls, 0)) != expected_class_total:
            raise SystemExit(
                f"Class balance failed: class={cls}, expected={expected_class_total}, "
                f"found={class_counts.get(cls, 0)}"
            )

    grouped = df.groupby(["pair_group", "distance", "scenario"]).size()
    for pair in EXPECTED_PAIRS:
        if int(grouped.get((pair, 1, 2), 0)) != 2 * q:
            raise SystemExit(f"0 m balance failed for pair {pair}")
        for cls in range(2, NUM_CLASSES + 1):
            if int(grouped.get((pair, cls, 0), 0)) != q:
                raise SystemExit(f"Scenario 0 balance failed: {pair}, class={cls}")
            if int(grouped.get((pair, cls, 1), 0)) != q:
                raise SystemExit(f"Scenario 1 balance failed: {pair}, class={cls}")

    scenario_counts = df["scenario"].value_counts().to_dict()
    expected_s0 = len(EXPECTED_PAIRS) * 16 * q
    expected_s1 = expected_s0
    expected_s2 = len(EXPECTED_PAIRS) * 2 * q
    expected_scenarios = {0: expected_s0, 1: expected_s1, 2: expected_s2}
    found_scenarios = {k: int(scenario_counts.get(k, 0)) for k in expected_scenarios}
    if found_scenarios != expected_scenarios:
        raise SystemExit(
            f"Scenario totals failed. Expected={expected_scenarios}, found={found_scenarios}"
        )

    print("=" * 118)
    print("FINAL BALANCE VERIFICATION")
    print("=" * 118)
    print("BALANCE CHECK: PASSED")
    print(f"q:                         {q}")
    print(f"Rows per pair/class:       {2*q}")
    print(f"Rows per physical pair:    {expected_pair_total}")
    print(f"Rows per distance class:   {expected_class_total}")
    print(f"Scenario totals:           {expected_scenarios}")
    print(f"Total rows:                {expected_total}")

    print("-" * 118)
    print("PAIR TOTALS AFTER BALANCING")
    for pair in EXPECTED_PAIRS:
        print(f"  {pair}: {int(pair_counts.get(pair, 0))}")

    print("-" * 118)
    print("DISTANCE-CLASS TOTALS AFTER BALANCING")
    for cls in range(1, NUM_CLASSES + 1):
        distance_m = (cls - 1) * DISTANCE_STEP_M
        print(
            f"  class={cls:02d} | distance={distance_m:>3.1f} m | "
            f"rows={int(class_counts.get(cls, 0))}"
        )

    print("-" * 118)
    print("SCENARIO TOTALS AFTER BALANCING")
    print(f"  scenario 0 (LoS, non-zero):             {found_scenarios[0]}")
    print(f"  scenario 1 (one-body, non-zero):        {found_scenarios[1]}")
    print(f"  scenario 2 (shared 0 m):                {found_scenarios[2]}")
    print("=" * 118)


if not os.path.exists(DATA_FILE):
    raise SystemExit(f"DATA_FILE not found:\n{DATA_FILE}")

print("=" * 100)
print("LOADING DATA")
print("=" * 100)
df_raw = pd.read_csv(DATA_FILE)
if df_raw.empty:
    raise SystemExit("Dataset is empty.")
print(f"Rows raw: {len(df_raw)}")
print(f"Columns:  {list(df_raw.columns)}")

# Strict structure audit.
df_raw, FEATURE_COLS = validate_raw_dataset(df_raw)

# Audit before balancing.
make_audit(df_raw).to_csv(PRE_CSV, index=False, encoding="utf-8-sig")

# Dynamic q based on the actual Variant-B dataset.
bal_table, Q_NONZERO, MIN_ZERO, Q_ZERO, Q = build_balance_table(df_raw)
bal_table.to_csv(BAL_CSV, index=False, encoding="utf-8-sig")

# Fixed balanced dataset used identically by ALL models/folds/seeds.
df = build_balanced_dataset(df_raw, Q)
validate_balanced_dataset(df, Q)
make_audit(df).to_csv(POST_CSV, index=False, encoding="utf-8-sig")

save_integrity(
    [
        "",
        "DYNAMIC BALANCING",
        "=" * 100,
        f"q_nonzero: {Q_NONZERO}",
        f"min_zero_count: {MIN_ZERO}",
        f"q_zero_capacity=floor(min_zero/2): {Q_ZERO}",
        f"FINAL q: {Q}",
        f"Rows per pair/class = 2q: {2*Q}",
        f"Balanced total rows: {len(df)}",
        "For each non-zero pair/class: scenario 0=q and scenario 1=q.",
        "For each 0 m pair/class: shared scenario 2=2q.",
        "PASS: pair, class and scenario balancing checks completed.",
    ],
    mode="a",
)

# Raw dataframe is no longer needed.
del df_raw

X_ALL = df[FEATURE_COLS].to_numpy(dtype=np.float32)
Y_ALL = df["distance"].to_numpy(dtype=np.int32) - 1
PAIR_ALL = df["pair_group"].astype(str).to_numpy()
SCENARIO_ALL = df["scenario"].to_numpy(dtype=np.int32)
del df

CLASS_CENTERS_M = (
    BIN_START_M + np.arange(NUM_CLASSES, dtype=np.float32) * DISTANCE_STEP_M
)

print("=" * 100)
print("FINAL INPUT")
print("=" * 100)
print(f"X_ALL:        {X_ALL.shape}")
print(f"Y_ALL:        {Y_ALL.shape}")
print(f"PAIR_ALL:     {PAIR_ALL.shape}")
print(f"SCENARIO_ALL: {SCENARIO_ALL.shape}")
print(f"Class centres [m]: {CLASS_CENTERS_M.tolist()}")
print("=" * 100)


# =============================================================================
# 8. FOLD INPUT AUDIT
# =============================================================================


def check_all_classes(name, y):
    found = sorted(np.unique(y).tolist())
    expected = list(range(NUM_CLASSES))
    if found != expected:
        raise SystemExit(f"{name}: expected classes={expected}, found={found}")


def assert_subset_balance(name, pairs, y, scenarios, expected_pair_count):
    unique_pairs = sorted(np.unique(pairs).tolist())
    if len(unique_pairs) != expected_pair_count:
        raise SystemExit(
            f"{name}: expected {expected_pair_count} pairs, found {len(unique_pairs)}"
        )
    check_all_classes(name, y)

    tmp = pd.DataFrame(
        {
            "pair_group": pairs,
            "distance": y + 1,
            "scenario": scenarios,
        }
    )

    pair_class = tmp.groupby(["pair_group", "distance"]).size()
    for pair in unique_pairs:
        for cls in range(1, NUM_CLASSES + 1):
            n = int(pair_class.get((pair, cls), 0))
            if n != 2 * Q:
                raise SystemExit(
                    f"{name}: pair/class imbalance pair={pair}, class={cls}, "
                    f"expected={2*Q}, found={n}"
                )

    grouped = tmp.groupby(["pair_group", "distance", "scenario"]).size()
    for pair in unique_pairs:
        if int(grouped.get((pair, 1, 2), 0)) != 2 * Q:
            raise SystemExit(f"{name}: 0 m / scenario 2 imbalance for {pair}")
        for cls in range(2, NUM_CLASSES + 1):
            if int(grouped.get((pair, cls, 0), 0)) != Q:
                raise SystemExit(f"{name}: scenario 0 imbalance {pair}, class={cls}")
            if int(grouped.get((pair, cls, 1), 0)) != Q:
                raise SystemExit(f"{name}: scenario 1 imbalance {pair}, class={cls}")


def create_fold_audit():
    rows = []
    expected = set(EXPECTED_PAIRS)

    for fold in FOLDS:
        fid = int(fold["fold_id"])
        vals = sorted(fold["val_pairs"])
        trains = sorted(expected - set(vals))

        val_mask = np.isin(PAIR_ALL, vals)
        train_mask = ~val_mask

        actual_val = sorted(np.unique(PAIR_ALL[val_mask]).tolist())
        actual_train = sorted(np.unique(PAIR_ALL[train_mask]).tolist())
        if actual_val != vals:
            raise SystemExit(f"F{fid}: VAL pairs mismatch. Expected={vals}, found={actual_val}")
        if actual_train != trains:
            raise SystemExit(
                f"F{fid}: TRAIN pairs mismatch. Expected={trains}, found={actual_train}"
            )
        if set(actual_val) & set(actual_train):
            raise SystemExit(f"F{fid}: pair leakage detected.")

        assert_subset_balance(
            f"F{fid} TRAIN",
            PAIR_ALL[train_mask],
            Y_ALL[train_mask],
            SCENARIO_ALL[train_mask],
            8,
        )
        assert_subset_balance(
            f"F{fid} VALIDATION",
            PAIR_ALL[val_mask],
            Y_ALL[val_mask],
            SCENARIO_ALL[val_mask],
            2,
        )

        for subset_name, mask in (("TR", train_mask), ("VA", val_mask)):
            tmp = pd.DataFrame(
                {
                    "pair_group": PAIR_ALL[mask],
                    "distance": Y_ALL[mask] + 1,
                    "scenario": SCENARIO_ALL[mask],
                }
            )
            g = (
                tmp.groupby(["pair_group", "distance", "scenario"], as_index=False)
                .size()
                .rename(columns={"size": "rows"})
            )
            g.insert(0, "subset", subset_name)
            g.insert(0, "role", fold["role"])
            g.insert(0, "fold", fid)
            rows.extend(g.to_dict("records"))

        print(f"F{fid} INPUT CHECK: PASSED | TR={trains} | VA={vals}")

    pd.DataFrame(rows).to_csv(FOLD_AUDIT_CSV, index=False, encoding="utf-8-sig")


create_fold_audit()


# =============================================================================
# 9. FOUR-CHANNEL INPUT REPRESENTATION
# =============================================================================


def features_4ch_raw(x):
    """
    Input:  (batch, W, 1)
    Output: (batch, W, 4)

    Channels:
        1. raw RSSI
        2. delta RSSI, with first delta = 0
        3. within-window RSSI std repeated across W
        4. within-window z-score
    """
    x_prev = tf.roll(x, shift=1, axis=1)
    delta_mask = tf.concat(
        [tf.zeros_like(x[:, :1, :]), tf.ones_like(x[:, 1:, :])], axis=1
    )
    delta = (x - x_prev) * delta_mask

    mean = tf.reduce_mean(x, axis=1, keepdims=True)
    std = tf.math.reduce_std(x, axis=1, keepdims=True)
    std_seq = tf.tile(std, [1, tf.shape(x)[1], 1])
    z = (x - mean) / (std_seq + 1e-6)

    return tf.concat([x, delta, std_seq, z], axis=-1)


CLASS_CENTERS_TF = tf.constant(CLASS_CENTERS_M, dtype=tf.float32)


def soft_mae_m(y_true, y_pred):
    """Expected-distance MAE in metres; monitored on VALIDATION."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    true_m = tf.reduce_sum(y_true * CLASS_CENTERS_TF, axis=-1)
    pred_m = tf.reduce_sum(y_pred * CLASS_CENTERS_TF, axis=-1)
    return tf.reduce_mean(tf.abs(pred_m - true_m))


soft_mae_m.__name__ = "soft_mae_m"


# =============================================================================
# 10. MODEL DEFINITIONS
# =============================================================================


def add_cnn_stack(x, filters_list, prefix):
    for i, filters in enumerate(filters_list):
        x = Conv1D(
            filters,
            KERNEL_SIZE,
            padding="same",
            activation="relu",
            kernel_regularizer=l2(REG_STRENGTH),
            name=f"{prefix}_{i}_{filters}",
        )(x)
        x = BatchNormalization(name=f"{prefix}_bn_{i}")(x)
    return x


def transformer_encoder(x):
    attn = MultiHeadAttention(
        num_heads=TRANSFORMER_NUM_HEADS,
        key_dim=TRANSFORMER_KEY_DIM,
        dropout=TRANSFORMER_DROPOUT,
        name="mha",
    )(x, x)
    x = LayerNormalization(epsilon=1e-6, name="mha_norm")(x + attn)

    ff = Dense(
        TRANSFORMER_FF_DIM,
        activation="relu",
        kernel_regularizer=l2(REG_STRENGTH),
        name="ff1",
    )(x)
    ff = Dropout(TRANSFORMER_DROPOUT, name="ff_drop")(ff)
    ff = Dense(
        int(x.shape[-1]),
        kernel_regularizer=l2(REG_STRENGTH),
        name="ff2",
    )(ff)
    return LayerNormalization(epsilon=1e-6, name="ff_norm")(x + ff)


def build_model(model_type):
    inp = Input(shape=(COUNT, 1), name="rssi")
    x = layers.Lambda(features_4ch_raw, name="feat4")(inp)

    if GAUSSIAN_NOISE > 0:
        x = layers.GaussianNoise(GAUSSIAN_NOISE, name="noise")(x)

    if model_type == "M1_CNN":
        x = add_cnn_stack(x, CNN_FILTERS_BASE, "cnn")
        x = GlobalAveragePooling1D(name="gap")(x)
        x = Dense(
            DENSE_UNITS_BASE,
            activation="relu",
            kernel_regularizer=l2(REG_STRENGTH),
            name="dense",
        )(x)
        x = Dropout(HEAD_DROPOUT, name="head_drop")(x)

    elif model_type == "M2_GRU":
        x = GRU(
            RNN_UNITS_BASE,
            return_sequences=False,
            unroll=True,
            dropout=0.0,
            recurrent_dropout=RECURRENT_DROPOUT,
            kernel_regularizer=l2(REG_STRENGTH),
            name="gru",
        )(x)
        x = Dropout(RNN_DROPOUT, name="rnn_drop")(x)
        x = Dense(
            DENSE_UNITS_BASE,
            activation="relu",
            kernel_regularizer=l2(REG_STRENGTH),
            name="dense",
        )(x)
        x = Dropout(HEAD_DROPOUT, name="head_drop")(x)

    elif model_type == "M3_LSTM":
        x = LSTM(
            RNN_UNITS_BASE,
            return_sequences=False,
            unroll=True,
            dropout=0.0,
            recurrent_dropout=RECURRENT_DROPOUT,
            kernel_regularizer=l2(REG_STRENGTH),
            name="lstm",
        )(x)
        x = Dropout(RNN_DROPOUT, name="rnn_drop")(x)
        x = Dense(
            DENSE_UNITS_BASE,
            activation="relu",
            kernel_regularizer=l2(REG_STRENGTH),
            name="dense",
        )(x)
        x = Dropout(HEAD_DROPOUT, name="head_drop")(x)

    elif model_type == "M4_CNN_GRU":
        x = add_cnn_stack(x, CNN_FILTERS_BASE, "cnn")
        x = GRU(
            RNN_UNITS_BASE,
            return_sequences=False,
            unroll=True,
            dropout=0.0,
            recurrent_dropout=RECURRENT_DROPOUT,
            kernel_regularizer=l2(REG_STRENGTH),
            name="gru",
        )(x)
        x = Dropout(RNN_DROPOUT, name="rnn_drop")(x)
        x = Dense(
            DENSE_UNITS_BASE,
            activation="relu",
            kernel_regularizer=l2(REG_STRENGTH),
            name="dense",
        )(x)
        x = Dropout(HEAD_DROPOUT, name="head_drop")(x)

    elif model_type == "M5_CNN_LSTM":
        x = add_cnn_stack(x, CNN_FILTERS_BASE, "cnn")
        x = LSTM(
            RNN_UNITS_BASE,
            return_sequences=False,
            unroll=True,
            dropout=0.0,
            recurrent_dropout=RECURRENT_DROPOUT,
            kernel_regularizer=l2(REG_STRENGTH),
            name="lstm",
        )(x)
        x = Dropout(RNN_DROPOUT, name="rnn_drop")(x)
        x = Dense(
            DENSE_UNITS_BASE,
            activation="relu",
            kernel_regularizer=l2(REG_STRENGTH),
            name="dense",
        )(x)
        x = Dropout(HEAD_DROPOUT, name="head_drop")(x)

    elif model_type == "M6_CNN_TRANSFORMER":
        x = add_cnn_stack(x, TRANSFORMER_CNN_FILTERS, "cnn6")
        x = transformer_encoder(x)
        x = GlobalAveragePooling1D(name="gap")(x)
        x = Dense(
            DENSE_UNITS_BASE,
            activation="relu",
            kernel_regularizer=l2(REG_STRENGTH),
            name="dense",
        )(x)
        x = Dropout(HEAD_DROPOUT, name="head_drop")(x)

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    out = Dense(NUM_CLASSES, activation="softmax", name="distance")(x)
    return keras.Model(inp, out, name=model_type)


# =============================================================================
# 11. VALIDATION METRICS + CONFUSION MATRIX
# =============================================================================


def compute_metrics(probs, y_true):
    y_pred = np.argmax(probs, axis=1)
    true_m = CLASS_CENTERS_M[y_true]
    argmax_m = CLASS_CENTERS_M[y_pred]
    soft_m = (probs * CLASS_CENTERS_M.reshape(1, -1)).sum(axis=1)

    err_argmax = np.abs(argmax_m - true_m)
    err_soft = np.abs(soft_m - true_m)

    return {
        "exact_acc": float(np.mean(y_pred == y_true)),
        "mae_soft_m": float(np.mean(err_soft)),
        "mae_argmax_m": float(np.mean(err_argmax)),
        "acc_05": float(np.mean(err_argmax <= 0.5)),
        "acc_10": float(np.mean(err_argmax <= 1.0)),
        "y_pred": y_pred,
    }


def macro_pair_metrics(probs, y_true, pair_values, val_pairs):
    rows = []
    for pair in sorted(val_pairs):
        mask = pair_values == pair
        if int(mask.sum()) == 0:
            raise SystemExit(f"Validation pair {pair} has zero rows.")
        m = compute_metrics(probs[mask], y_true[mask])
        rows.append(
            {
                "val_pair": pair,
                "rows": int(mask.sum()),
                "exact_acc": m["exact_acc"],
                "mae_soft_m": m["mae_soft_m"],
                "mae_argmax_m": m["mae_argmax_m"],
                "acc_05": m["acc_05"],
                "acc_10": m["acc_10"],
            }
        )

    pair_df = pd.DataFrame(rows)
    macro = {
        "val_acc": float(pair_df["exact_acc"].mean()),
        "val_soft": float(pair_df["mae_soft_m"].mean()),
        "val_argmax": float(pair_df["mae_argmax_m"].mean()),
        "val_05": float(pair_df["acc_05"].mean()),
        "val_10": float(pair_df["acc_10"].mean()),
        "worst_pair_soft": float(pair_df["mae_soft_m"].max()),
    }
    return macro, pair_df


def save_confusion_files(y_true, y_pred, out_dir, title):
    """
    Saves:
      cm.csv  - raw 17x17 counts
      cmn.csv - row-normalised percentages (0..100)
      cm.png  - row-normalised heat map in percentages
    """
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
    row_sum = cm.sum(axis=1, keepdims=True)
    cmn = np.divide(
        cm.astype(np.float64),
        row_sum,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sum != 0,
    ) * 100.0

    labels = [f"{m:.1f}" for m in CLASS_CENTERS_M]
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        os.path.join(out_dir, "cm.csv"), encoding="utf-8-sig"
    )
    pd.DataFrame(cmn, index=labels, columns=labels).to_csv(
        os.path.join(out_dir, "cmn.csv"), encoding="utf-8-sig", float_format="%.6f"
    )

    plt.figure(figsize=(10.5, 9.0))
    plt.imshow(cmn, interpolation="nearest", vmin=0, vmax=100)
    plt.title(title)
    plt.colorbar(label="Row-normalised [%]")
    ticks = np.arange(NUM_CLASSES)
    plt.xticks(ticks, labels, rotation=45, ha="right")
    plt.yticks(ticks, labels)
    plt.xlabel("Predicted distance [m]")
    plt.ylabel("True distance [m]")

    # Annotate only meaningful cells to keep 17x17 matrix readable.
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            value = cmn[i, j]
            if value >= 1.0:
                plt.text(
                    j,
                    i,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    fontsize=5,
                )

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "cm.png"), dpi=170, bbox_inches="tight")
    plt.close()


# =============================================================================
# 12. CONFIGURATION REPORT
# =============================================================================


def config_dict():
    return {
        "timestamp": RUN_TIMESTAMP,
        "environment": ENVIRONMENT,
        "data_file": DATA_FILE,
        "output_root": EXP_ROOT,
        "dataset_configuration": DATASET_CONFIGURATION,
        "window": COUNT,
        "num_classes": NUM_CLASSES,
        "distance_step_m": DISTANCE_STEP_M,
        "pairs": EXPECTED_PAIRS,
        "scenarios": EXPECTED_SCENARIOS,
        "folds": FOLDS,
        "all_predefined_folds": ALL_FOLDS,
        "active_fold_role": ACTIVE_FOLD_ROLE,
        "planned_runs": len(MODELS) * len(FOLDS) * len(RUN_SEEDS),
        "training_seeds": RUN_SEEDS,
        "balance_seed": BALANCE_SEED,
        "q_nonzero": Q_NONZERO,
        "min_zero_count": MIN_ZERO,
        "q_zero_capacity": Q_ZERO,
        "q_final": Q,
        "rows_per_pair_class": 2 * Q,
        "models": MODELS,
        "all_models": ALL_MODELS,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "label_smoothing": LABEL_SMOOTHING,
        "early_stop_monitor": EARLY_STOP_MONITOR,
        "early_stop_patience": EARLY_STOP_PATIENCE,
        "reduce_lr_monitor": REDUCE_LR_MONITOR,
        "reduce_lr_patience": REDUCE_LR_PATIENCE,
        "selection_primary": "mean validation Soft MAE [m]",
        "selection_secondary": "mean validation Argmax MAE [m]",
        "model_files_saved": False,
        "history_saved": SAVE_HISTORY,
        "confusion_matrix_saved": SAVE_CONFUSION_MATRIX,
        "hyperparameters": {
            "CNN_FILTERS_BASE": CNN_FILTERS_BASE,
            "RNN_UNITS_BASE": RNN_UNITS_BASE,
            "DENSE_UNITS_BASE": DENSE_UNITS_BASE,
            "TRANSFORMER_CNN_FILTERS": TRANSFORMER_CNN_FILTERS,
            "TRANSFORMER_NUM_HEADS": TRANSFORMER_NUM_HEADS,
            "TRANSFORMER_KEY_DIM": TRANSFORMER_KEY_DIM,
            "TRANSFORMER_FF_DIM": TRANSFORMER_FF_DIM,
            "TRANSFORMER_DROPOUT": TRANSFORMER_DROPOUT,
            "KERNEL_SIZE": KERNEL_SIZE,
            "REG_STRENGTH": REG_STRENGTH,
            "GAUSSIAN_NOISE": GAUSSIAN_NOISE,
            "RNN_DROPOUT": RNN_DROPOUT,
            "RECURRENT_DROPOUT": RECURRENT_DROPOUT,
            "HEAD_DROPOUT": HEAD_DROPOUT,
        },
    }


with open(CONFIG_JSON, "w", encoding="utf-8") as f:
    json.dump(config_dict(), f, indent=2, ensure_ascii=False)


# =============================================================================
# 13. RESUME HELPERS
# =============================================================================


RUN_COLUMNS = [
    "model",
    "model_id",
    "fold",
    "role",
    "seed",
    "train_pairs",
    "val_pair_1",
    "val_pair_2",
    "train_rows",
    "val_rows",
    "params",
    "best_epoch",
    "epochs_ran",
    "final_lr",
    "val_loss_pooled",
    "val_acc_pooled",
    "val_soft_pooled",
    "val_acc",
    "val_soft",
    "val_argmax",
    "val_05",
    "val_10",
    "worst_pair_soft",
    "run_dir",
]

PAIR_COLUMNS = [
    "model",
    "model_id",
    "fold",
    "role",
    "seed",
    "val_pair",
    "rows",
    "exact_acc",
    "mae_soft_m",
    "mae_argmax_m",
    "acc_05",
    "acc_10",
]


def ensure_csv(path, columns):
    if not os.path.exists(path):
        pd.DataFrame(columns=columns).to_csv(path, index=False, encoding="utf-8-sig")


def read_csv_safe(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def result_match(df, model, fold, seed):
    if df.empty or not {"model", "fold", "seed"}.issubset(df.columns):
        return pd.Series(False, index=df.index)
    return (
        (df["model"].astype(str) == str(model))
        & (pd.to_numeric(df["fold"], errors="coerce") == int(fold))
        & (pd.to_numeric(df["seed"], errors="coerce") == int(seed))
    )


def required_run_files(run_dir):
    files = []
    if SAVE_HISTORY:
        files.append(os.path.join(run_dir, "hist.csv"))
    if SAVE_CONFUSION_MATRIX:
        files.extend(
            [
                os.path.join(run_dir, "cm.csv"),
                os.path.join(run_dir, "cmn.csv"),
                os.path.join(run_dir, "cm.png"),
            ]
        )
    return files


def run_complete(runs_df, model, fold, seed, run_dir):
    match = result_match(runs_df, model, fold, seed)
    if match.empty or not bool(match.any()):
        return False
    return all(os.path.exists(p) for p in required_run_files(run_dir))


def remove_stale_run(model, fold, seed):
    # Remove stale run row to prevent duplicates when an interrupted run is repeated.
    runs = read_csv_safe(RUNS_CSV)
    if not runs.empty:
        match = result_match(runs, model, fold, seed)
        if bool(match.any()):
            runs.loc[~match].to_csv(RUNS_CSV, index=False, encoding="utf-8-sig")

    pairs = read_csv_safe(PAIRS_CSV)
    if not pairs.empty and {"model", "fold", "seed"}.issubset(pairs.columns):
        match = (
            (pairs["model"].astype(str) == str(model))
            & (pd.to_numeric(pairs["fold"], errors="coerce") == int(fold))
            & (pd.to_numeric(pairs["seed"], errors="coerce") == int(seed))
        )
        if bool(match.any()):
            pairs.loc[~match].to_csv(PAIRS_CSV, index=False, encoding="utf-8-sig")


def save_architecture_summary(model, model_type):
    if not SAVE_MODEL_SUMMARY:
        return
    mode = "a" if os.path.exists(ARCH_TXT) else "w"
    with open(ARCH_TXT, mode, encoding="utf-8") as f:
        f.write("=" * 100 + "\n")
        f.write(f"{model_type} | parameters={model.count_params()}\n")
        f.write("=" * 100 + "\n")
        model.summary(print_fn=lambda line: f.write(line + "\n"))
        f.write("\n")


def validate_result_scope(frame, report_name):
    """Reject incompatible reports rather than mixing old Stage-1 results."""
    if frame.empty:
        return
    required = {"model", "model_id", "fold", "role", "seed"}
    if not required.issubset(frame.columns):
        raise SystemExit(f"{report_name}: missing protocol columns.")
    allowed_folds = {fold["fold_id"] for fold in FOLDS}
    invalid = (
        ~frame["model"].isin(MODELS)
        | (frame["model"].map(MODEL_TAG) != frame["model_id"])
        | ~pd.to_numeric(frame["fold"], errors="coerce").isin(allowed_folds)
        | (frame["role"] != ACTIVE_FOLD_ROLE)
        | ~pd.to_numeric(frame["seed"], errors="coerce").isin(RUN_SEEDS)
    )
    if invalid.any():
        raise SystemExit(
            f"{report_name}: incompatible model/fold/seed records. "
            "Use a clean Stage-1 TUNE result directory."
        )


ensure_csv(RUNS_CSV, RUN_COLUMNS)
ensure_csv(PAIRS_CSV, PAIR_COLUMNS)
validate_result_scope(pd.read_csv(RUNS_CSV), "runs.csv")
validate_result_scope(pd.read_csv(PAIRS_CSV), "pairs.csv")


# =============================================================================
# 14. TRAINING LOOP
# =============================================================================

planned = len(MODELS) * len(FOLDS) * len(RUN_SEEDS)
print("=" * 100)
print("START TRAINING")
print("=" * 100)
print(f"Models this job: {MODELS}")
print(f"Folds:           {[f['fold_id'] for f in FOLDS]} ({ACTIVE_FOLD_ROLE})")
print(f"Seeds:           {RUN_SEEDS}")
print(f"Planned runs:    {planned}")
print("TEST SET:        NONE")
print("Primary metric:  VALIDATION Soft MAE [m]")
print("=" * 100)

for model_type in MODELS:
    model_id = MODEL_TAG[model_type]
    model_index = ALL_MODELS.index(model_type) + 1

    # If one model per job, root is already S1_TUNE_Mx.
    # If RUN_ALL_MODELS=True, create short M1...M6 subfolders.
    model_root = EXP_ROOT if len(MODELS) == 1 else os.path.join(EXP_ROOT, model_id)
    os.makedirs(model_root, exist_ok=True)

    architecture_written = False

    for fold in FOLDS:
        fid = int(fold["fold_id"])
        role = str(fold["role"])
        val_pairs = sorted(fold["val_pairs"])
        train_pairs = sorted(set(EXPECTED_PAIRS) - set(val_pairs))

        val_mask = np.isin(PAIR_ALL, val_pairs)
        train_mask = ~val_mask

        X_tr = X_ALL[train_mask].reshape(-1, COUNT, 1)
        y_tr = Y_ALL[train_mask]
        X_va = X_ALL[val_mask].reshape(-1, COUNT, 1)
        y_va = Y_ALL[val_mask]
        pair_va = PAIR_ALL[val_mask]

        y_tr_cat = to_categorical(y_tr, NUM_CLASSES)
        y_va_cat = to_categorical(y_va, NUM_CLASSES)

        # Exact counts after dynamic balancing.
        expected_train = 8 * NUM_CLASSES * 2 * Q
        expected_val = 2 * NUM_CLASSES * 2 * Q
        if len(X_tr) != expected_train or len(X_va) != expected_val:
            raise SystemExit(
                f"F{fid} row-count error: TR {len(X_tr)}/{expected_train}, "
                f"VA {len(X_va)}/{expected_val}"
            )

        for seed in RUN_SEEDS:
            run_dir = os.path.join(model_root, f"F{fid}", str(seed))
            os.makedirs(run_dir, exist_ok=True)

            current_runs = read_csv_safe(RUNS_CSV)
            if RESUME_MODE and run_complete(current_runs, model_type, fid, seed, run_dir):
                print(f"SKIP completed | {model_id} | F{fid} | seed={seed}")
                continue

            # If CSV says run exists but required reports do not, remove stale records.
            remove_stale_run(model_type, fid, seed)

            print("\n" + "#" * 100)
            print(f"RUN | {model_type} ({model_id}) | F{fid} | {role} | seed={seed}")
            print(f"TRAIN ({len(train_pairs)}): {train_pairs}")
            print(f"VAL   ({len(val_pairs)}): {val_pairs}")
            print(f"TRAIN rows={len(X_tr)} | VAL rows={len(X_va)}")
            print("#" * 100)

            tf.keras.backend.clear_session()
            set_all_seeds(seed)

            model = build_model(model_type)
            params = int(model.count_params())

            if SAVE_MODEL_SUMMARY and not architecture_written:
                # For one-model jobs arch.txt contains one model; for all-model jobs append.
                if len(MODELS) == 1 and os.path.exists(ARCH_TXT):
                    os.remove(ARCH_TXT)
                save_architecture_summary(model, model_type)
                architecture_written = True

            loss_fn = tf.keras.losses.CategoricalCrossentropy(
                label_smoothing=LABEL_SMOOTHING
            )
            model.compile(
                optimizer=Adam(learning_rate=LEARNING_RATE),
                loss=loss_fn,
                metrics=[
                    keras.metrics.CategoricalAccuracy(name="accuracy"),
                    soft_mae_m,
                ],
            )

            callbacks = [
                ReduceLROnPlateau(
                    monitor=REDUCE_LR_MONITOR,
                    mode=REDUCE_LR_MODE,
                    factor=0.5,
                    patience=REDUCE_LR_PATIENCE,
                    min_lr=1e-6,
                    verbose=1,
                ),
                EarlyStopping(
                    monitor=EARLY_STOP_MONITOR,
                    mode=EARLY_STOP_MODE,
                    patience=EARLY_STOP_PATIENCE,
                    restore_best_weights=True,
                    verbose=1,
                ),
            ]

            history = model.fit(
                X_tr,
                y_tr_cat,
                validation_data=(X_va, y_va_cat),
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                verbose=FIT_VERBOSE,
                callbacks=callbacks,
                shuffle=True,
                class_weight=None,
            )

            hist = pd.DataFrame(history.history)
            if "val_soft_mae_m" not in hist.columns:
                raise SystemExit("Keras did not produce val_soft_mae_m.")

            if SAVE_HISTORY:
                hist.to_csv(
                    os.path.join(run_dir, "hist.csv"),
                    index=False,
                    encoding="utf-8-sig",
                )

            best_epoch = int(hist["val_soft_mae_m"].idxmin() + 1)
            epochs_ran = int(len(hist))

            eval_dict = model.evaluate(
                X_va,
                y_va_cat,
                batch_size=BATCH_SIZE,
                verbose=0,
                return_dict=True,
            )
            probs = model.predict(X_va, batch_size=BATCH_SIZE, verbose=0)

            macro, pair_df = macro_pair_metrics(probs, y_va, pair_va, val_pairs)

            # Save pair-specific validation metrics.
            pair_df.insert(0, "seed", seed)
            pair_df.insert(0, "role", role)
            pair_df.insert(0, "fold", fid)
            pair_df.insert(0, "model_id", model_id)
            pair_df.insert(0, "model", model_type)
            pair_df = pair_df[PAIR_COLUMNS]
            pair_df.to_csv(
                PAIRS_CSV,
                mode="a",
                header=False,
                index=False,
                encoding="utf-8-sig",
            )

            # Confusion matrix is pooled over the two validation pairs.
            pooled = compute_metrics(probs, y_va)
            if SAVE_CONFUSION_MATRIX:
                cm_title = (
                    f"{model_id} | F{fid} | seed {seed}\n"
                    f"Validation Soft MAE = {macro['val_soft']:.3f} m"
                )
                save_confusion_files(y_va, pooled["y_pred"], run_dir, cm_title)

            try:
                final_lr = float(tf.keras.backend.get_value(model.optimizer.learning_rate))
            except Exception:
                final_lr = float("nan")

            row = {
                "model": model_type,
                "model_id": model_id,
                "fold": fid,
                "role": role,
                "seed": seed,
                "train_pairs": "|".join(train_pairs),
                "val_pair_1": val_pairs[0],
                "val_pair_2": val_pairs[1],
                "train_rows": int(len(X_tr)),
                "val_rows": int(len(X_va)),
                "params": params,
                "best_epoch": best_epoch,
                "epochs_ran": epochs_ran,
                "final_lr": final_lr,
                "val_loss_pooled": float(eval_dict.get("loss", np.nan)),
                "val_acc_pooled": float(eval_dict.get("accuracy", np.nan)),
                "val_soft_pooled": float(eval_dict.get("soft_mae_m", np.nan)),
                **macro,
                "run_dir": os.path.relpath(run_dir, EXP_ROOT),
            }
            pd.DataFrame([row], columns=RUN_COLUMNS).to_csv(
                RUNS_CSV,
                mode="a",
                header=False,
                index=False,
                encoding="utf-8-sig",
            )

            print("=" * 100)
            print("VALIDATION RESULT")
            print("=" * 100)
            print(f"Model:             {model_type}")
            print(f"Fold / seed:       F{fid} / {seed}")
            print(f"Parameters:        {params}")
            print(f"Best epoch:        {best_epoch}")
            print(f"Soft MAE:          {macro['val_soft']:.4f} m")
            print(f"Argmax MAE:        {macro['val_argmax']:.4f} m")
            print(f"Exact accuracy:    {macro['val_acc']:.4f}")
            print(f"Within ±0.5 m:     {macro['val_05']:.4f}")
            print(f"Within ±1.0 m:     {macro['val_10']:.4f}")
            print(f"Worst-pair Soft:   {macro['worst_pair_soft']:.4f} m")
            print(f"Reports:           {os.path.relpath(run_dir, EXP_ROOT)}")
            print("NO MODEL FILE SAVED")
            print("=" * 100)

            del model, probs, pair_df, history, hist
            tf.keras.backend.clear_session()

        del X_tr, y_tr, X_va, y_va, pair_va, y_tr_cat, y_va_cat


# =============================================================================
# 15. SUMMARIES — SEEDS FIRST, THEN FOLDS
# =============================================================================


def build_summaries():
    runs = pd.read_csv(RUNS_CSV)
    if runs.empty:
        raise SystemExit("runs.csv is empty.")
    validate_result_scope(runs, "runs.csv")
    # Require exactly one result per planned model/fold/seed combination.
    expected_runs = {
        (model_name, fold["fold_id"], seed)
        for model_name in MODELS for fold in FOLDS for seed in RUN_SEEDS
    }
    actual_runs = list(zip(runs["model"], runs["fold"].astype(int), runs["seed"].astype(int)))
    if set(actual_runs) != expected_runs or len(actual_runs) != len(expected_runs):
        raise SystemExit(
            "Incomplete or duplicate training results in runs.csv; "
            "cannot generate a final comparison."
        )

    numeric = [
        "val_acc",
        "val_soft",
        "val_argmax",
        "val_05",
        "val_10",
        "worst_pair_soft",
        "best_epoch",
        "params",
    ]
    for c in numeric:
        runs[c] = pd.to_numeric(runs[c], errors="coerce")

    # One row = model + fold, aggregating seeds 42/43/44 first.
    folds = (
        runs.groupby(
            ["model", "model_id", "fold", "role", "val_pair_1", "val_pair_2"],
            as_index=False,
        )
        .agg(
            seeds=("seed", "count"),
            params=("params", "first"),
            soft_mean=("val_soft", "mean"),
            soft_sd=("val_soft", "std"),
            argmax_mean=("val_argmax", "mean"),
            argmax_sd=("val_argmax", "std"),
            acc_mean=("val_acc", "mean"),
            acc_sd=("val_acc", "std"),
            a05_mean=("val_05", "mean"),
            a05_sd=("val_05", "std"),
            a10_mean=("val_10", "mean"),
            a10_sd=("val_10", "std"),
            worst_pair_mean=("worst_pair_soft", "mean"),
            epoch_mean=("best_epoch", "mean"),
            epoch_sd=("best_epoch", "std"),
        )
        .sort_values(["model_id", "fold"])
        .reset_index(drop=True)
    )
    folds.to_csv(FOLDS_CSV, index=False, encoding="utf-8-sig")

    # One row = architecture. Every fold has equal weight.
    model = (
        folds.groupby(["model", "model_id"], as_index=False)
        .agg(
            folds=("fold", "count"),
            params=("params", "first"),
            soft_mean=("soft_mean", "mean"),
            soft_sd_folds=("soft_mean", "std"),
            soft_worst_fold=("soft_mean", "max"),
            soft_seed_sd_mean=("soft_sd", "mean"),
            argmax_mean=("argmax_mean", "mean"),
            acc_mean=("acc_mean", "mean"),
            a05_mean=("a05_mean", "mean"),
            a10_mean=("a10_mean", "mean"),
            worst_pair_mean=("worst_pair_mean", "mean"),
        )
        .sort_values(
            ["soft_mean", "argmax_mean", "soft_worst_fold"],
            ascending=[True, True, True],
        )
        .reset_index(drop=True)
    )
    model.to_csv(MODEL_CSV, index=False, encoding="utf-8-sig")

    # Generate TOP 3 only after all six architectures have completed
    # every active TUNE fold and seed (54 runs in the default job).
    complete_models = set(model["model"].astype(str))
    if complete_models == set(ALL_MODELS) and bool((model["folds"] == len(FOLDS)).all()):
        top3 = model.head(3).copy()
        top3.insert(0, "position", np.arange(1, len(top3) + 1))
        top3.to_csv(TOP3_CSV, index=False, encoding="utf-8-sig")

    return folds, model


fold_summary, model_summary = build_summaries()

print("=" * 100)
print("MODEL SUMMARY")
print("=" * 100)
print(model_summary.to_string(index=False))
print("=" * 100)


# =============================================================================
# 16. COMPLETION + ZIP
# =============================================================================

with open(DONE_TXT, "w", encoding="utf-8") as f:
    f.write("VARIANT B Stage 1 completed successfully.\n")
    f.write(f"Timestamp: {datetime.now().isoformat()}\n")
    f.write(f"Models: {MODELS}\n")
    f.write(f"Seeds: {RUN_SEEDS}\n")
    f.write(f"Folds: {[fold['fold_id'] for fold in FOLDS]} ({ACTIVE_FOLD_ROLE}); 8 TRAIN + 2 VALIDATION pairs.\n")
    f.write(f"Completed runs: {planned}\n")
    f.write("F2/F5: reserved for confirmation, not executed.\n")
    f.write("TEST: not used.\n")
    f.write(f"Dynamic balance q: {Q}\n")
    f.write(f"Rows per pair/class: {2*Q}\n")
    f.write("Model files: not saved.\n")
    f.write("Confusion matrices: saved for every run.\n")

if CREATE_ZIP:
    zip_base = os.path.join(os.path.dirname(EXP_ROOT), os.path.basename(EXP_ROOT))
    zip_path = shutil.make_archive(zip_base, "zip", root_dir=EXP_ROOT)
    print(f"ZIP: {zip_path}")

print("=" * 100)
print("STAGE 1 FINISHED")
print("=" * 100)
print(f"Output root: {EXP_ROOT}")
print(f"runs.csv:   {RUNS_CSV}")
print(f"pairs.csv:  {PAIRS_CSV}")
print(f"folds.csv:  {FOLDS_CSV}")
print(f"model.csv:  {MODEL_CSV}")
print(f"bal.csv:    {BAL_CSV}")
print(f"faudit.csv: {FOLD_AUDIT_CSV}")
print(f"integrity:  {INTEGRITY_TXT}")
print("Each run contains: hist.csv + cm.csv + cmn.csv + cm.png")
print("NO .keras FILES ARE SAVED")
print("=" * 100)
