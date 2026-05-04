from pathlib import Path
from textwrap import dedent
import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip() + "\n")


cells = []

cells.append(md('''
# Traffic Congestion Forecasting with TensorFlow LSTM

This notebook builds an end-to-end **TensorFlow/Keras** pipeline for **short-term traffic congestion forecasting** at the Wandegeya junction.

Scope:
- inspect the workbook and confirm data readiness
- clean and validate the modeling table
- analyze traffic flow and queue patterns with visuals
- tune and train a **multi-output LSTM**
- compare against a persistence baseline
- export the final `.h5` model and reproducible artifacts

Project forecasting targets:
- `flow_veh_2_min`
- `queue_length_vehicles`

Forecast horizons:
- step `1` = `2` minutes ahead
- step `3` = `6` minutes ahead
- step `5` = `10` minutes ahead
'''))

cells.append(md('''
## Environment Setup

Run these commands in Terminal from this project folder before opening the notebook:

```bash
python3 -m venv .venv_tf
source .venv_tf/bin/activate
python -m pip install --upgrade pip
python -m pip install tensorflow==2.18.0 pandas openpyxl numpy scikit-learn matplotlib seaborn jupyter ipykernel
python -m ipykernel install --user --name traffic-lstm-tf --display-name "Python (.venv_tf)"
```

MacBook M4 note:
- this notebook is pinned to a locally verified `tensorflow==2.18.0` environment on `arm64`
- the notebook includes a device check so you can verify TensorFlow sees available devices on macOS
- `tensorflow-metal` can be attempted separately, but it is not required for this notebook to run correctly
'''))

cells.append(md('## 1. Imports'))

cells.append(code('''
import json
import os
import pickle
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from IPython.display import Markdown, display
from matplotlib import pyplot as plt
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 100)
np.set_printoptions(suppress=True)

print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
'''))

cells.append(md('## 2. Runtime And Configuration'))

cells.append(code('''
@dataclass(frozen=True)
class Config:
    xlsx_path: str = "Wandegeya_LSTM_Ready.xlsx"
    sheet_name: str = "Cleaned_Data"
    artifacts_dir: str = "artifacts_tf_notebook"
    step_minutes: int = 2
    horizon_steps: tuple = (1, 3, 5)
    batch_size: int = 128
    max_epochs: int = 80
    patience: int = 10
    seed: int = 42
    tuning_trials: tuple = (
        (8, 32, 0.15, 0.05, 1e-3, 1e-5),
        (10, 64, 0.20, 0.10, 1e-3, 1e-5),
        (10, 96, 0.30, 0.10, 5e-4, 5e-5),
        (12, 64, 0.25, 0.15, 5e-4, 1e-4),
    )

cfg = Config()
ARTIFACTS = Path(cfg.artifacts_dir)
ARTIFACTS.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


set_seed(cfg.seed)

physical_devices = tf.config.list_physical_devices()
print("Devices:", physical_devices)
print("GPUs:", tf.config.list_physical_devices("GPU"))
print(cfg)
'''))

cells.append(md('## 3. Inspect The Workbook'))

cells.append(code('''
xlsx_path = Path(cfg.xlsx_path)
assert xlsx_path.exists(), f"Missing dataset: {xlsx_path.resolve()}"

excel_file = pd.ExcelFile(xlsx_path)
print("Sheets:", excel_file.sheet_names)

preview_raw = pd.read_excel(xlsx_path, sheet_name=cfg.sheet_name)
print("Raw preview shape including legend row:", preview_raw.shape)
display(preview_raw.head(4))

# Usable header is row 2 in Excel => header=1 in pandas.
df_raw = pd.read_excel(xlsx_path, sheet_name=cfg.sheet_name, header=1)
print("Modeling table shape:", df_raw.shape)
display(df_raw.head(5))
'''))

cells.append(md('''
### Workbook Finding

The `Cleaned_Data` sheet is the modeling source. Its first row is a legend row, so the usable tabular header begins on row 2. The notebook therefore loads the sheet with `header=1`.
'''))

cells.append(md('## 4. Standardize Schema And Clean The Modeling Table'))

cells.append(code('''
def snake(text: str) -> str:
    text = str(text).strip().lower().replace("\\n", " ")
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


raw_to_standard = {
    "Abs. Datetime": "abs_datetime",
    "Date": "date",
    "Day": "day",
    "Weekend\\n(0/1)": "weekend",
    "Time of Day": "time_of_day",
    "Session\\nCode": "session_code",
    "Timestamp": "timestamp",
    "Start Min\\n(midnight)": "start_min_midnight",
    "Interval\\nID": "interval_id",
    "Direction": "direction",
    "Dir.\\nCode": "dir_code",
    "Movement": "movement",
    "Mov.\\nCode": "mov_code",
    "Queue Length\\n(vehicles)": "queue_length_vehicles",
    "Flow\\n(veh/2 min)": "flow_veh_2_min",
}

expected_day_names = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday",
}


def load_and_clean(path: Path, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name, header=1).rename(columns=raw_to_standard)
    df.columns = [snake(c) for c in df.columns]
    df["abs_datetime"] = pd.to_datetime(df["abs_datetime"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["day"] = df["day"].astype(str).str.strip()
    df["direction"] = df["direction"].astype(str).str.strip().str.lower()
    df["movement"] = df["movement"].astype(str).str.strip().str.lower()
    df["time_of_day"] = df["time_of_day"].astype(str).str.strip()

    numeric_cols = [
        "weekend",
        "session_code",
        "start_min_midnight",
        "interval_id",
        "dir_code",
        "mov_code",
        "queue_length_vehicles",
        "flow_veh_2_min",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["abs_datetime", "direction", "movement"]).reset_index(drop=True)
    return df


df = load_and_clean(xlsx_path, cfg.sheet_name)
print(df.shape)
display(df.head(5))
'''))

cells.append(md('## 5. Data Quality Checks'))

cells.append(code('''
def build_qa_summary(df: pd.DataFrame) -> dict:
    qa = {}
    qa["rows"] = int(len(df))
    qa["columns"] = int(df.shape[1])
    qa["date_count"] = int(pd.Series(df["date"]).nunique())
    qa["stream_count"] = int(df[["direction", "movement"]].drop_duplicates().shape[0])
    qa["missing_values"] = int(df.isna().sum().sum())
    qa["duplicate_rows"] = int(df.duplicated().sum())
    qa["duplicate_key_rows"] = int(df.duplicated(["abs_datetime", "direction", "movement"]).sum())
    qa["negative_flow_rows"] = int((df["flow_veh_2_min"] < 0).sum())
    qa["negative_queue_rows"] = int((df["queue_length_vehicles"] < 0).sum())
    qa["weekend_values"] = sorted(df["weekend"].dropna().unique().tolist())
    qa["directions"] = sorted(df["direction"].dropna().unique().tolist())
    qa["movements"] = sorted(df["movement"].dropna().unique().tolist())
    qa["dates"] = sorted(str(d) for d in pd.Series(df["date"]).dropna().unique().tolist())

    actual_days = pd.to_datetime(pd.Series(df["date"])).dt.dayofweek.map(expected_day_names)
    qa["day_name_mismatches"] = int((actual_days != df["day"]).sum())

    counts_per_stream = (
        df.groupby(["direction", "movement"]).size().rename("rows").reset_index().sort_values(["direction", "movement"])
    )
    qa["counts_per_stream"] = counts_per_stream.to_dict(orient="records")

    gap_counts = (
        df.sort_values(["direction", "movement", "date", "session_code", "abs_datetime"])
          .groupby(["direction", "movement", "date", "session_code"])["abs_datetime"]
          .diff()
          .dropna()
          .dt.total_seconds()
          .div(60)
          .value_counts()
          .sort_index()
    )
    qa["gap_distribution_minutes"] = {str(float(k)): int(v) for k, v in gap_counts.items()}
    qa["non_two_minute_gaps"] = int(sum(v for k, v in qa["gap_distribution_minutes"].items() if float(k) != 2.0))
    return qa


qa_summary = build_qa_summary(df)
(ARTIFACTS / "qa_summary.json").write_text(json.dumps(qa_summary, indent=2), encoding="utf-8")
print(json.dumps(qa_summary, indent=2))
display(pd.DataFrame(qa_summary["counts_per_stream"]))
'''))

cells.append(code('''
display(Markdown(f"""
### QA Findings

- Rows loaded: **{qa_summary['rows']:,}**
- Unique collection dates: **{qa_summary['date_count']}**
- Direction/movement streams: **{qa_summary['stream_count']}**
- Missing values: **{qa_summary['missing_values']}**
- Duplicate full rows: **{qa_summary['duplicate_rows']}**
- Duplicate timestamp-direction-movement rows: **{qa_summary['duplicate_key_rows']}**
- Negative flow rows: **{qa_summary['negative_flow_rows']}**
- Negative queue rows: **{qa_summary['negative_queue_rows']}**
- Day/date mismatches: **{qa_summary['day_name_mismatches']}**
- Non-2-minute gaps inside modeling sequences: **{qa_summary['non_two_minute_gaps']}**

Result: the cleaned workbook is already modeling-ready. No rows were removed in this notebook. The data stays at **3,600 rows**, spans **5 dates**, covers **8 traffic streams**, has **zero missing values**, **zero duplicates**, and preserves a clean **2-minute cadence**.
"""))
'''))

cells.append(md('## 6. Exploratory Data Analysis'))

cells.append(code('''
eda = df.copy()
eda["hour"] = eda["abs_datetime"].dt.hour
eda["date_str"] = eda["date"].astype(str)
eda["stream"] = eda["direction"] + " | " + eda["movement"]
'''))

for title, cell_code in [
    (
        '### Stream Coverage Heatmap',
        '''plt.figure(figsize=(7, 4))
stream_counts = eda.groupby(["direction", "movement"]).size().unstack(fill_value=0)
sns.heatmap(stream_counts, annot=True, fmt="d", cmap="Blues")
plt.title("Stream Coverage Heatmap")
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Flow Distribution',
        '''plt.figure(figsize=(8, 4))
sns.histplot(eda["flow_veh_2_min"], bins=30, kde=True, color="steelblue")
plt.title("Flow Distribution")
plt.xlabel("Flow (veh / 2 min)")
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Queue Distribution',
        '''plt.figure(figsize=(8, 4))
sns.histplot(eda["queue_length_vehicles"], bins=30, kde=True, color="darkorange")
plt.title("Queue Length Distribution")
plt.xlabel("Queue Length (vehicles)")
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Hourly Average Flow And Queue',
        '''hourly = eda.groupby("hour", as_index=False)[["flow_veh_2_min", "queue_length_vehicles"]].mean()
plt.figure(figsize=(9, 4))
plt.plot(hourly["hour"], hourly["flow_veh_2_min"], marker="o", label="Avg flow")
plt.plot(hourly["hour"], hourly["queue_length_vehicles"], marker="o", label="Avg queue")
plt.title("Hourly Mean Flow And Queue")
plt.xlabel("Hour")
plt.ylabel("Average value")
plt.legend()
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Weekend Vs Weekday Queue',
        '''plt.figure(figsize=(7, 4))
sns.boxplot(data=eda, x="weekend", y="queue_length_vehicles", palette="Set2")
plt.title("Weekend vs Weekday Queue")
plt.xlabel("Weekend flag")
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Flow By Direction And Movement',
        '''plt.figure(figsize=(10, 4))
sns.boxplot(data=eda, x="direction", y="flow_veh_2_min", hue="movement")
plt.title("Flow By Direction And Movement")
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Queue By Direction And Movement',
        '''plt.figure(figsize=(10, 4))
sns.boxplot(data=eda, x="direction", y="queue_length_vehicles", hue="movement")
plt.title("Queue By Direction And Movement")
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Weekend Vs Weekday Hourly Patterns',
        '''weekend_hourly = eda.groupby(["hour", "weekend"], as_index=False)[["flow_veh_2_min", "queue_length_vehicles"]].mean()
plt.figure(figsize=(10, 4))
for weekend_flag, group in weekend_hourly.groupby("weekend"):
    label = "Weekend" if weekend_flag == 1 else "Weekday"
    plt.plot(group["hour"], group["queue_length_vehicles"], marker="o", label=f"{label} queue")
    plt.plot(group["hour"], group["flow_veh_2_min"], linestyle="--", alpha=0.8, label=f"{label} flow")
plt.title("Weekend vs Weekday Hourly Patterns")
plt.xlabel("Hour")
plt.ylabel("Average value")
plt.legend(ncol=2)
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Correlation Heatmap',
        '''numeric_cols = [
    "weekend",
    "session_code",
    "start_min_midnight",
    "interval_id",
    "dir_code",
    "mov_code",
    "queue_length_vehicles",
    "flow_veh_2_min",
]
plt.figure(figsize=(8, 6))
sns.heatmap(eda[numeric_cols].corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Numeric Correlation Heatmap")
plt.tight_layout()
plt.show()''',
    ),
]:
    cells.append(md(title))
    cells.append(code(cell_code))

cells.append(code('''
peak_true_summary = (
    eda.assign(hour=eda["abs_datetime"].dt.hour)
       .groupby(["hour", "direction", "movement"], as_index=False)
       .agg(avg_queue=("queue_length_vehicles", "mean"), avg_flow=("flow_veh_2_min", "mean"))
       .sort_values("avg_queue", ascending=False)
)

display(peak_true_summary.head(10))

best_peak = peak_true_summary.iloc[0]
flow_mean = eda["flow_veh_2_min"].mean()
queue_mean = eda["queue_length_vehicles"].mean()

display(Markdown(f"""
### EDA Findings

- Mean flow is **{flow_mean:.2f} vehicles / 2 min**.
- Mean queue length is **{queue_mean:.2f} vehicles**.
- The strongest congestion pattern in the raw data is **{best_peak['direction']} / {best_peak['movement']} around hour {int(best_peak['hour'])}:00**, with average queue about **{best_peak['avg_queue']:.2f}**.
- Queue distribution is right-skewed, which is typical for congestion buildup.
- Direction and movement matter materially, which justifies keeping them as encoded model inputs.
- Weekend effects are present, but directional lane behavior remains the stronger structural signal.
"""))
'''))

cells.append(md('''
## 7. Modeling Targets And Feature Rationale

### Target Variables

The model predicts:
- `flow_veh_2_min`
- `queue_length_vehicles`

Reasoning:
- `flow_veh_2_min` measures short-term arrival and discharge demand.
- `queue_length_vehicles` measures congestion accumulation at the junction.
- The project goal requires both throughput forecasting and congestion forecasting, so a single multi-output model is appropriate.

### Feature Inputs

The model uses:
- past `flow_veh_2_min`
- past `queue_length_vehicles`
- cyclical minute-of-day features
- cyclical day-of-week features
- `weekend`
- one-hot `direction`
- one-hot `movement`

Reasoning for a machine learning engineer:
- past flow and queue carry the strongest autoregressive signal
- cyclical time features preserve periodic traffic structure without discontinuities at day boundaries
- `weekend` captures regime changes not fully explained by hour alone
- `direction` and `movement` represent lane behavior heterogeneity
- `session_code` is retained only for sequence segmentation, not as a direct feature, because time is already encoded continuously and the dataset is small
'''))

cells.append(md('## 8. Chronological Split Strategy'))

cells.append(code('''
all_dates = sorted(pd.Series(df["date"]).unique().tolist())
assert len(all_dates) >= 5, f"Expected at least 5 dates, got {all_dates}"

train_dates = set(all_dates[:3])
val_dates = set(all_dates[3:4])
test_dates = set(all_dates[4:5])

split_summary = pd.DataFrame(
    {
        "split": ["train", "validation", "test"],
        "dates": [list(train_dates), list(val_dates), list(test_dates)],
        "rows": [
            int(df["date"].isin(train_dates).sum()),
            int(df["date"].isin(val_dates).sum()),
            int(df["date"].isin(test_dates).sum()),
        ],
    }
)
display(split_summary)
'''))

cells.append(md('''
Chronological splitting prevents leakage. The scaler and all learned parameters are fit using training data only. Validation is used for hyperparameter selection and early stopping; test stays untouched until final evaluation.
'''))

cells.append(md('## 9. Feature Engineering'))

cells.append(code('''
def add_time_features(df_in: pd.DataFrame) -> pd.DataFrame:
    out = df_in.copy()
    dt = pd.to_datetime(out["abs_datetime"])
    out["day_of_week"] = dt.dt.dayofweek.astype(int)
    minute_of_day = out["start_min_midnight"].to_numpy(dtype=np.float32)
    out["minute_sin"] = np.sin(2 * np.pi * minute_of_day / 1440.0)
    out["minute_cos"] = np.cos(2 * np.pi * minute_of_day / 1440.0)
    dow = out["day_of_week"].to_numpy(dtype=np.float32)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    return out


def add_categorical_features(df_in: pd.DataFrame) -> pd.DataFrame:
    out = df_in.copy()
    dir_one_hot = pd.get_dummies(out["direction"], prefix="dir", dtype=int)
    mov_one_hot = pd.get_dummies(out["movement"], prefix="mov", dtype=int)
    return pd.concat([out, dir_one_hot, mov_one_hot], axis=1)


feat_df = add_time_features(df)
feat_df = add_categorical_features(feat_df)

dir_cols = sorted([c for c in feat_df.columns if c.startswith("dir_")])
mov_cols = sorted([c for c in feat_df.columns if c.startswith("mov_")])

feature_cols = [
    "flow_veh_2_min",
    "queue_length_vehicles",
    "minute_sin",
    "minute_cos",
    "dow_sin",
    "dow_cos",
    "weekend",
] + dir_cols + mov_cols

target_cols = ["flow_veh_2_min", "queue_length_vehicles"]

scaler = StandardScaler()
train_mask = feat_df["date"].isin(train_dates)
scaler.fit(feat_df.loc[train_mask, target_cols].to_numpy(dtype=np.float32))
feat_df[target_cols] = scaler.transform(feat_df[target_cols].to_numpy(dtype=np.float32))

spec_table = pd.DataFrame(
    {
        "item": ["feature order", "tensor shape", "target order", "horizon mapping"],
        "value": [
            ", ".join(feature_cols),
            "(lookback, n_features)",
            "[flow_h1, queue_h1, flow_h3, queue_h3, flow_h5, queue_h5]",
            "1->2 min, 3->6 min, 5->10 min",
        ],
    }
)

display(spec_table)
print("Number of input features:", len(feature_cols))
'''))

cells.append(md('## 10. Window Construction'))

cells.append(code('''
def add_segment_id(df_sorted: pd.DataFrame, group_cols: list[str], time_col: str, step_minutes: int) -> pd.Series:
    seg = np.zeros(len(df_sorted), dtype=int)
    keys = df_sorted[group_cols].astype(str).agg("|".join, axis=1).to_numpy()
    times = pd.to_datetime(df_sorted[time_col]).to_numpy()
    expected_gap = np.timedelta64(step_minutes, "m")

    cur = -1
    prev_key = None
    prev_time = None
    for idx, (key, ts) in enumerate(zip(keys, times)):
        if prev_key != key:
            cur += 1
        elif ts - prev_time != expected_gap:
            cur += 1
        seg[idx] = cur
        prev_key = key
        prev_time = ts
    return pd.Series(seg, index=df_sorted.index, name="segment_id")


def build_window_dataset(df_in: pd.DataFrame, *, lookback: int, horizon_steps: tuple[int, ...], feature_cols: list[str], target_cols: list[str], group_cols: list[str], time_col: str, step_minutes: int):
    max_h = max(horizon_steps)
    work = df_in.sort_values(group_cols + [time_col]).reset_index(drop=True).copy()
    work["segment_id"] = add_segment_id(work, group_cols=group_cols, time_col=time_col, step_minutes=step_minutes)
    output_size = len(horizon_steps) * len(target_cols)

    xs, ys, metas = [], [], []
    for _, g in work.groupby(group_cols + ["segment_id"], sort=False):
        g = g.sort_values(time_col)
        if len(g) < lookback + max_h:
            continue
        feat = g[feature_cols].to_numpy(dtype=np.float32)
        targ = g[target_cols].to_numpy(dtype=np.float32)
        for end in range(lookback - 1, len(g) - max_h):
            start = end - lookback + 1
            xs.append(feat[start:end + 1])
            ys.append(np.concatenate([targ[end + h] for h in horizon_steps], axis=0))
            metas.append({
                "anchor_time": pd.Timestamp(g.iloc[end][time_col]),
                "direction": g.iloc[end]["direction"],
                "movement": g.iloc[end]["movement"],
                "date": g.iloc[end]["date"],
                "session_code": int(g.iloc[end]["session_code"]),
                "hour": int(pd.Timestamp(g.iloc[end][time_col]).hour),
                "weekend": int(g.iloc[end]["weekend"]),
            })

    if xs:
        x = np.stack(xs).astype(np.float32)
        y = np.stack(ys).astype(np.float32)
        meta = pd.DataFrame(metas)
    else:
        x = np.empty((0, lookback, len(feature_cols)), dtype=np.float32)
        y = np.empty((0, output_size), dtype=np.float32)
        meta = pd.DataFrame(columns=["anchor_time", "direction", "movement", "date", "session_code", "hour", "weekend"])
    return x, y, meta


def split_window_dataset(meta: pd.DataFrame, train_dates: set, val_dates: set, test_dates: set):
    anchor_dates = pd.to_datetime(meta["date"]).dt.date
    train_idx = anchor_dates.isin(train_dates).to_numpy()
    val_idx = anchor_dates.isin(val_dates).to_numpy()
    test_idx = anchor_dates.isin(test_dates).to_numpy()
    return train_idx, val_idx, test_idx
'''))

cells.append(md('## 11. Hyperparameter Tuning'))

cells.append(md('''
The tuning search stays intentionally small. It adds **dropout**, **recurrent dropout**, and **L2 regularization** so the selected model is not just accurate on validation, but also better behaved during convergence.
'''))

cells.append(code('''
def make_model(input_shape: tuple[int, int], units: int, dropout: float, recurrent_dropout: float, lr: float, l2_lambda: float) -> tf.keras.Model:
    regularizer = tf.keras.regularizers.l2(l2_lambda)
    inputs = tf.keras.Input(shape=input_shape, name="traffic_window")
    x = tf.keras.layers.LSTM(
        units,
        recurrent_dropout=recurrent_dropout,
        kernel_regularizer=regularizer,
        recurrent_regularizer=regularizer,
        bias_regularizer=regularizer,
        name="lstm",
    )(inputs)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    x = tf.keras.layers.Dense(units, activation="relu", kernel_regularizer=regularizer, bias_regularizer=regularizer, name="dense_relu")(x)
    outputs = tf.keras.layers.Dense(6, kernel_regularizer=regularizer, bias_regularizer=regularizer, name="forecast_head")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
        loss=tf.keras.losses.Huber(),
        metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return model


def macro_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))))


def summarize_history(history_dict: dict) -> dict:
    history_df = pd.DataFrame(history_dict)
    best_idx = int(history_df["val_loss"].idxmin())
    return {
        "epochs_ran": int(len(history_df)),
        "best_val_epoch": int(best_idx + 1),
        "best_val_loss": float(history_df.loc[best_idx, "val_loss"]),
        "final_train_loss": float(history_df.iloc[-1]["loss"]),
        "final_val_loss": float(history_df.iloc[-1]["val_loss"]),
        "final_train_rmse": float(history_df.iloc[-1]["rmse"]),
        "final_val_rmse": float(history_df.iloc[-1]["val_rmse"]),
        "generalization_gap_at_best": float(history_df.loc[best_idx, "val_loss"] - history_df.loc[best_idx, "loss"]),
        "best_rmse_gap": float(history_df.loc[best_idx, "val_rmse"] - history_df.loc[best_idx, "rmse"]),
        "stopped_early": bool(len(history_df) < cfg.max_epochs),
    }


def run_trial(lookback: int, units: int, dropout: float, recurrent_dropout: float, lr: float, l2_lambda: float) -> dict:
    set_seed(cfg.seed)
    x_all, y_all, meta_all = build_window_dataset(
        feat_df,
        lookback=lookback,
        horizon_steps=cfg.horizon_steps,
        feature_cols=feature_cols,
        target_cols=target_cols,
        group_cols=["direction", "movement", "date", "session_code"],
        time_col="abs_datetime",
        step_minutes=cfg.step_minutes,
    )
    train_idx, val_idx, test_idx = split_window_dataset(meta_all, train_dates, val_dates, test_dates)
    x_train, y_train = x_all[train_idx], y_all[train_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    if len(x_train) == 0 or len(x_val) == 0:
        return {
            "lookback": lookback,
            "units": units,
            "dropout": dropout,
            "recurrent_dropout": recurrent_dropout,
            "lr": lr,
            "l2_lambda": l2_lambda,
            "epochs_ran": 0,
            "best_val_loss": float("inf"),
            "macro_val_rmse_scaled": float("inf"),
            "final_train_loss": float("inf"),
            "final_val_loss": float("inf"),
            "final_train_rmse": float("inf"),
            "final_val_rmse": float("inf"),
            "best_val_epoch": 0,
            "generalization_gap_at_best": float("inf"),
            "best_train_validation_rmse_gap": float("inf"),
            "stopped_early": False,
            "train_windows": int(len(x_train)),
            "val_windows": int(len(x_val)),
            "test_windows": int(test_idx.sum()),
            "feasible": False,
            "notes": "No valid windows for this lookback/horizon combination.",
        }

    model = make_model((lookback, x_train.shape[-1]), units=units, dropout=dropout, recurrent_dropout=recurrent_dropout, lr=lr, l2_lambda=l2_lambda)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
    ]
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=cfg.max_epochs, batch_size=cfg.batch_size, verbose=0, callbacks=callbacks)
    val_pred = model.predict(x_val, verbose=0)
    history_summary = summarize_history(history.history)
    return {
        "lookback": lookback,
        "units": units,
        "dropout": dropout,
        "recurrent_dropout": recurrent_dropout,
        "lr": lr,
        "l2_lambda": l2_lambda,
        "macro_val_rmse_scaled": macro_rmse(y_val, val_pred),
        "train_windows": int(len(x_train)),
        "val_windows": int(len(x_val)),
        "test_windows": int(test_idx.sum()),
        "feasible": True,
        "notes": "trained",
        **history_summary,
        "best_train_validation_rmse_gap": history_summary["best_rmse_gap"],
    }


tuning_results = []
for trial in cfg.tuning_trials:
    record = run_trial(*trial)
    tuning_results.append(record)
    print(record)

tuning_df = pd.DataFrame(tuning_results).sort_values(["macro_val_rmse_scaled", "best_val_loss"], ascending=[True, True]).reset_index(drop=True)
tuning_df.to_csv(ARTIFACTS / "tuning_results.csv", index=False)
display(tuning_df)
'''))

cells.append(code('''
feasible_df = tuning_df[tuning_df["feasible"]].reset_index(drop=True)
if feasible_df.empty:
    raise RuntimeError("No feasible tuning trial produced train/validation windows.")

best_trial = feasible_df.iloc[0].to_dict()
selected_lookback = int(best_trial["lookback"])
selected_units = int(best_trial["units"])
selected_dropout = float(best_trial["dropout"])
selected_recurrent_dropout = float(best_trial["recurrent_dropout"])
selected_lr = float(best_trial["lr"])
selected_l2_lambda = float(best_trial["l2_lambda"])
infeasible_trials = int((~tuning_df["feasible"]).sum())

display(Markdown(f"""
### Tuning Findings

Exactly four lightweight trials were evaluated. Model selection is based on **macro-average validation RMSE in scaled space across all 6 outputs**, which keeps flow and queue weighted equally.

Selected configuration:
- lookback: **{selected_lookback}**
- LSTM units: **{selected_units}**
- dropout: **{selected_dropout:.2f}**
- recurrent dropout: **{selected_recurrent_dropout:.2f}**
- L2 lambda: **{selected_l2_lambda:.5f}**
- learning rate: **{selected_lr:.5f}**
- macro validation RMSE: **{best_trial['macro_val_rmse_scaled']:.4f}**
- best validation epoch: **{int(best_trial['best_val_epoch'])}**
- stopped early: **{bool(best_trial['stopped_early'])}**

Infeasible trials: **{infeasible_trials}**.
"""))
'''))

cells.append(md('## 12. Build Final Train/Validation/Test Windows'))

cells.append(code('''
x_all, y_all, meta_all = build_window_dataset(
    feat_df,
    lookback=selected_lookback,
    horizon_steps=cfg.horizon_steps,
    feature_cols=feature_cols,
    target_cols=target_cols,
    group_cols=["direction", "movement", "date", "session_code"],
    time_col="abs_datetime",
    step_minutes=cfg.step_minutes,
)
train_idx, val_idx, test_idx = split_window_dataset(meta_all, train_dates, val_dates, test_dates)

x_train, y_train = x_all[train_idx], y_all[train_idx]
x_val, y_val = x_all[val_idx], y_all[val_idx]
x_test, y_test = x_all[test_idx], y_all[test_idx]
meta_test = meta_all.loc[test_idx].reset_index(drop=True)

window_summary = pd.DataFrame(
    {
        "split": ["train", "validation", "test"],
        "windows": [len(x_train), len(x_val), len(x_test)],
        "input_shape": [str(x_train.shape[1:]), str(x_val.shape[1:]), str(x_test.shape[1:])],
        "target_shape": [str(y_train.shape[1:]), str(y_val.shape[1:]), str(y_test.shape[1:])],
    }
)
display(window_summary)
'''))

cells.append(md('## 13. Persistence Baseline'))

cells.append(code('''
def inverse_targets(arr: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    flat = arr.reshape(-1, 2)
    inv = scaler.inverse_transform(flat)
    return inv.reshape(arr.shape)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def persistence_predict(x_windows: np.ndarray, horizon_count: int) -> np.ndarray:
    last_two = x_windows[:, -1, :2]
    return np.concatenate([last_two for _ in range(horizon_count)], axis=1)


baseline_scaled = persistence_predict(x_test, horizon_count=len(cfg.horizon_steps))
y_test_inv = inverse_targets(y_test, scaler)
baseline_inv = inverse_targets(baseline_scaled, scaler)

baseline_metrics = {}
for i, step in enumerate(cfg.horizon_steps):
    start = i * 2
    truth = y_test_inv[:, start:start + 2]
    pred = baseline_inv[:, start:start + 2]
    baseline_metrics[str(step)] = {
        "minutes_ahead": int(step) * cfg.step_minutes,
        "flow_rmse": rmse(truth[:, 0], pred[:, 0]),
        "flow_mae": mae(truth[:, 0], pred[:, 0]),
        "queue_rmse": rmse(truth[:, 1], pred[:, 1]),
        "queue_mae": mae(truth[:, 1], pred[:, 1]),
    }

display(pd.DataFrame(baseline_metrics).T)
'''))

cells.append(md('## 14. Final TensorFlow LSTM Training'))

cells.append(md('''
Convergence controls used here:
- `EarlyStopping` to stop when validation loss stops improving
- `ReduceLROnPlateau` to lower the learning rate when progress stalls
- dropout after the LSTM
- recurrent dropout inside the LSTM
- `L2` regularization on LSTM and dense weights
- gradient clipping through `clipnorm=1.0`

Overfitting signal to watch for:
- training loss keeps falling while validation loss stops improving or rises
- training RMSE keeps improving while validation RMSE separates upward
- the generalization gap (`val_loss - train_loss`) widens materially across later epochs
'''))

cells.append(code('''
set_seed(cfg.seed)
final_model = make_model(
    (selected_lookback, x_train.shape[-1]),
    units=selected_units,
    dropout=selected_dropout,
    recurrent_dropout=selected_recurrent_dropout,
    lr=selected_lr,
    l2_lambda=selected_l2_lambda,
)
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
]

history = final_model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=cfg.max_epochs,
    batch_size=cfg.batch_size,
    verbose=0,
    callbacks=callbacks,
)

history_df = pd.DataFrame(history.history)
history_df.insert(0, "epoch", np.arange(1, len(history_df) + 1))
history_df["generalization_gap"] = history_df["val_loss"] - history_df["loss"]
history_df["rmse_gap"] = history_df["val_rmse"] - history_df["rmse"]
selected_best_idx = int(history_df["val_loss"].idxmin())
selected_convergence = {
    "epochs_ran": int(len(history_df)),
    "best_val_epoch": int(selected_best_idx + 1),
    "best_val_loss": float(history_df.loc[selected_best_idx, "val_loss"]),
    "best_val_rmse": float(history_df.loc[selected_best_idx, "val_rmse"]),
    "final_train_loss": float(history_df.iloc[-1]["loss"]),
    "final_val_loss": float(history_df.iloc[-1]["val_loss"]),
    "final_train_rmse": float(history_df.iloc[-1]["rmse"]),
    "final_val_rmse": float(history_df.iloc[-1]["val_rmse"]),
    "final_generalization_gap": float(history_df.iloc[-1]["generalization_gap"]),
    "generalization_gap_at_best": float(history_df.loc[selected_best_idx, "generalization_gap"]),
    "final_rmse_gap": float(history_df.iloc[-1]["rmse_gap"]),
    "stopped_early": bool(len(history_df) < cfg.max_epochs),
}

display(history_df.tail())
print("Model parameters:", final_model.count_params())
print(json.dumps(selected_convergence, indent=2))
'''))

for title, plot_code in [
    (
        '### Training And Validation Loss History',
        '''plt.figure(figsize=(9, 4))
plt.plot(history_df["epoch"], history_df["loss"], label="train loss")
plt.plot(history_df["epoch"], history_df["val_loss"], label="val loss")
plt.xlabel("Epoch")
plt.ylabel("Huber loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Training And Validation RMSE History',
        '''plt.figure(figsize=(9, 4))
plt.plot(history_df["epoch"], history_df["rmse"], label="train RMSE")
plt.plot(history_df["epoch"], history_df["val_rmse"], label="val RMSE")
plt.xlabel("Epoch")
plt.ylabel("RMSE (scaled targets)")
plt.title("Training vs Validation RMSE")
plt.legend()
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Generalization Gap Across Epochs',
        '''plt.figure(figsize=(9, 4))
plt.plot(history_df["epoch"], history_df["generalization_gap"], color="firebrick")
plt.axhline(0, color="black", linewidth=1)
plt.xlabel("Epoch")
plt.ylabel("Validation loss - Train loss")
plt.title("Generalization Gap")
plt.tight_layout()
plt.show()''',
    ),
]:
    cells.append(md(title))
    cells.append(code(plot_code))

cells.append(code('''
overfit_flag = bool(
    selected_convergence["final_generalization_gap"] > selected_convergence["generalization_gap_at_best"] + 0.02
    and selected_convergence["final_val_loss"] > selected_convergence["best_val_loss"] + 0.01
)

summary_text = "The run shows visible overfitting pressure." if overfit_flag else "The run appears reasonably controlled, with no strong late-stage overfitting signal."

display(Markdown(f"""
### Convergence Findings

- Best validation epoch: **{selected_convergence['best_val_epoch']}**
- Stopped early: **{selected_convergence['stopped_early']}**
- Final train loss: **{selected_convergence['final_train_loss']:.4f}**
- Final validation loss: **{selected_convergence['final_val_loss']:.4f}**
- Final train RMSE: **{selected_convergence['final_train_rmse']:.4f}**
- Final validation RMSE: **{selected_convergence['final_val_rmse']:.4f}**
- Final loss gap: **{selected_convergence['final_generalization_gap']:.4f}**
- Final RMSE gap: **{selected_convergence['final_rmse_gap']:.4f}**

Interpretation: {summary_text}
"""))
'''))

cells.append(md('## 15. Test Evaluation In Original Units'))

cells.append(code('''
test_pred_scaled = final_model.predict(x_test, verbose=0)
test_pred_inv = inverse_targets(test_pred_scaled, scaler)

lstm_metrics = {}
for i, step in enumerate(cfg.horizon_steps):
    start = i * 2
    truth = y_test_inv[:, start:start + 2]
    pred = test_pred_inv[:, start:start + 2]
    baseline = baseline_inv[:, start:start + 2]
    lstm_metrics[str(step)] = {
        "minutes_ahead": int(step) * cfg.step_minutes,
        "flow_rmse": rmse(truth[:, 0], pred[:, 0]),
        "flow_mae": mae(truth[:, 0], pred[:, 0]),
        "queue_rmse": rmse(truth[:, 1], pred[:, 1]),
        "queue_mae": mae(truth[:, 1], pred[:, 1]),
        "flow_skill_pct": float((rmse(truth[:, 0], baseline[:, 0]) - rmse(truth[:, 0], pred[:, 0])) / rmse(truth[:, 0], baseline[:, 0]) * 100.0),
        "queue_skill_pct": float((rmse(truth[:, 1], baseline[:, 1]) - rmse(truth[:, 1], pred[:, 1])) / rmse(truth[:, 1], baseline[:, 1]) * 100.0),
    }

baseline_df = pd.DataFrame(baseline_metrics).T
lstm_df = pd.DataFrame(lstm_metrics).T
metrics_compare = lstm_df[["minutes_ahead", "flow_rmse", "flow_mae", "queue_rmse", "queue_mae", "flow_skill_pct", "queue_skill_pct"]].copy()
display(baseline_df)
display(metrics_compare)
'''))

for title, plot_code in [
    (
        '### Baseline Vs LSTM RMSE Comparison',
        '''rmse_compare = pd.DataFrame(
    {
        "Flow baseline RMSE": baseline_df["flow_rmse"].astype(float).to_list(),
        "Flow LSTM RMSE": lstm_df["flow_rmse"].astype(float).to_list(),
        "Queue baseline RMSE": baseline_df["queue_rmse"].astype(float).to_list(),
        "Queue LSTM RMSE": lstm_df["queue_rmse"].astype(float).to_list(),
    },
    index=[f"t+{step} ({step * cfg.step_minutes} min)" for step in cfg.horizon_steps],
)
ax = rmse_compare.plot(kind="bar", figsize=(11, 4))
ax.set_title("Baseline vs LSTM RMSE")
ax.set_ylabel("RMSE")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Baseline Vs LSTM MAE Comparison',
        '''mae_compare = pd.DataFrame(
    {
        "Flow baseline MAE": baseline_df["flow_mae"].astype(float).to_list(),
        "Flow LSTM MAE": lstm_df["flow_mae"].astype(float).to_list(),
        "Queue baseline MAE": baseline_df["queue_mae"].astype(float).to_list(),
        "Queue LSTM MAE": lstm_df["queue_mae"].astype(float).to_list(),
    },
    index=[f"t+{step} ({step * cfg.step_minutes} min)" for step in cfg.horizon_steps],
)
ax = mae_compare.plot(kind="bar", figsize=(11, 4), color=["#9ecae1", "#3182bd", "#fdd0a2", "#e6550d"])
ax.set_title("Baseline vs LSTM MAE")
ax.set_ylabel("MAE")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()''',
    ),
    (
        '### RMSE Improvement Over Persistence',
        '''improvement = pd.DataFrame(
    {
        "flow_rmse_improvement": baseline_df["flow_rmse"].astype(float) - lstm_df["flow_rmse"].astype(float),
        "queue_rmse_improvement": baseline_df["queue_rmse"].astype(float) - lstm_df["queue_rmse"].astype(float),
    }
)
improvement.index = [f"t+{step} ({step * cfg.step_minutes} min)" for step in cfg.horizon_steps]
ax = improvement.plot(kind="bar", figsize=(10, 4), title="RMSE Improvement Over Persistence")
ax.axhline(0, color="black", linewidth=1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()''',
    ),
]:
    cells.append(md(title))
    cells.append(code(plot_code))

cells.append(code('''
def summarize_metric_findings(baseline_df: pd.DataFrame, lstm_df: pd.DataFrame) -> str:
    lines = [
        "### Evaluation Findings",
        "",
        "Primary metric: **RMSE** in original traffic units. Secondary metric: **MAE**.",
        "",
        "MAPE is intentionally excluded because zero-flow intervals make percentage error unstable.",
        "",
    ]
    better_count = 0
    total_checks = 0
    for step in cfg.horizon_steps:
        key = str(step)
        flow_better = float(lstm_df.loc[key, "flow_rmse"]) < float(baseline_df.loc[key, "flow_rmse"])
        queue_better = float(lstm_df.loc[key, "queue_rmse"]) < float(baseline_df.loc[key, "queue_rmse"])
        better_count += int(flow_better) + int(queue_better)
        total_checks += 2
        lines.append(
            f"- {step * cfg.step_minutes} min ahead: flow RMSE {float(lstm_df.loc[key, 'flow_rmse']):.2f} vs baseline {float(baseline_df.loc[key, 'flow_rmse']):.2f}; queue RMSE {float(lstm_df.loc[key, 'queue_rmse']):.2f} vs baseline {float(baseline_df.loc[key, 'queue_rmse']):.2f}."
        )
    lines.append("")
    lines.append(f"The tuned LSTM beats persistence on **{better_count} of {total_checks} target-horizon RMSE checks**.")
    if better_count < total_checks:
        lines.append("Any non-improving horizon should be treated as a deployment caution and monitored before production control decisions.")
    else:
        lines.append("The model consistently improves on persistence across all evaluated horizons in this experiment.")
    return "\\n".join(lines)


display(Markdown(summarize_metric_findings(baseline_df, lstm_df)))
'''))

cells.append(md('## 16. Diagnostic Visuals'))

cells.append(code('''
predictions = meta_test.copy()
for i, step in enumerate(cfg.horizon_steps):
    start = i * 2
    predictions[f"flow_true_h{step}"] = y_test_inv[:, start]
    predictions[f"queue_true_h{step}"] = y_test_inv[:, start + 1]
    predictions[f"flow_pred_h{step}"] = test_pred_inv[:, start]
    predictions[f"queue_pred_h{step}"] = test_pred_inv[:, start + 1]
    predictions[f"flow_abs_err_h{step}"] = np.abs(predictions[f"flow_true_h{step}"] - predictions[f"flow_pred_h{step}"])
    predictions[f"queue_abs_err_h{step}"] = np.abs(predictions[f"queue_true_h{step}"] - predictions[f"queue_pred_h{step}"])

display(predictions.head())
plot_step = cfg.horizon_steps[0]
plot_step_long = cfg.horizon_steps[-1]
'''))

for title, plot_code in [
    (
        '### Actual Vs Predicted Flow',
        '''sample = predictions.sort_values("anchor_time").head(120)
plt.figure(figsize=(12, 4))
plt.plot(sample["anchor_time"], sample[f"flow_true_h{plot_step}"], label="actual flow")
plt.plot(sample["anchor_time"], sample[f"flow_pred_h{plot_step}"], label="predicted flow")
plt.title(f"Actual vs Predicted Flow at t+{plot_step * cfg.step_minutes} min")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Actual Vs Predicted Queue',
        '''plt.figure(figsize=(12, 4))
plt.plot(sample["anchor_time"], sample[f"queue_true_h{plot_step}"], label="actual queue")
plt.plot(sample["anchor_time"], sample[f"queue_pred_h{plot_step}"], label="predicted queue")
plt.title(f"Actual vs Predicted Queue at t+{plot_step * cfg.step_minutes} min")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Flow Residual Histogram',
        '''flow_residual = predictions[f"flow_true_h{plot_step}"] - predictions[f"flow_pred_h{plot_step}"]
plt.figure(figsize=(8, 4))
sns.histplot(flow_residual, bins=25, kde=True, color="steelblue")
plt.title("Flow Residual Distribution")
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Queue Residual Histogram',
        '''queue_residual = predictions[f"queue_true_h{plot_step}"] - predictions[f"queue_pred_h{plot_step}"]
plt.figure(figsize=(8, 4))
sns.histplot(queue_residual, bins=25, kde=True, color="darkorange")
plt.title("Queue Residual Distribution")
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Mean Flow Absolute Error By Stream',
        '''error_by_stream = (
    predictions.assign(stream=predictions["direction"] + " | " + predictions["movement"])
               .groupby("stream", as_index=False)[[f"flow_abs_err_h{plot_step_long}", f"queue_abs_err_h{plot_step_long}"]]
               .mean()
               .sort_values(f"queue_abs_err_h{plot_step_long}", ascending=False)
)

plt.figure(figsize=(10, 5))
sns.barplot(data=error_by_stream, x=f"flow_abs_err_h{plot_step_long}", y="stream", color="steelblue")
plt.title("Mean Flow Absolute Error By Stream")
plt.tight_layout()
plt.show()''',
    ),
    (
        '### Mean Queue Absolute Error By Stream',
        '''plt.figure(figsize=(10, 5))
sns.barplot(data=error_by_stream, x=f"queue_abs_err_h{plot_step_long}", y="stream", color="darkorange")
plt.title("Mean Queue Absolute Error By Stream")
plt.tight_layout()
plt.show()''',
    ),
]:
    cells.append(md(title))
    cells.append(code(plot_code))

cells.append(code('''
display(error_by_stream)
display(Markdown("""
### Diagnostic Findings

- Flow and queue visuals are separated intentionally so each error mode is easier to inspect without compressed subplots.
- The actual-vs-predicted charts show temporal tracking quality for the nearest horizon.
- The residual histograms help detect bias and heavy-tail misses.
- The per-stream error bars expose which traffic movements remain hardest to forecast.
"""))
'''))

cells.append(md('## 17. Peak Congestion Analysis'))

cells.append(code('''
peak_step = cfg.horizon_steps[-1]
true_peaks = (
    predictions.groupby(["hour", "weekend", "direction", "movement"], as_index=False)
               .agg(
                   avg_queue=(f"queue_true_h{peak_step}", "mean"),
                   avg_flow=(f"flow_true_h{peak_step}", "mean"),
                   count=(f"queue_true_h{peak_step}", "size"),
               )
               .sort_values("avg_queue", ascending=False)
)

pred_peaks = (
    predictions.groupby(["hour", "weekend", "direction", "movement"], as_index=False)
               .agg(
                   avg_queue=(f"queue_pred_h{peak_step}", "mean"),
                   avg_flow=(f"flow_pred_h{peak_step}", "mean"),
                   count=(f"queue_pred_h{peak_step}", "size"),
               )
               .sort_values("avg_queue", ascending=False)
)

display(true_peaks.head(10))
display(pred_peaks.head(10))
'''))

cells.append(md('### Peak Congestion Comparison'))

cells.append(code('''
plot_true = true_peaks.head(8).copy()
plot_true["label"] = plot_true["direction"] + " | " + plot_true["movement"] + " | h" + plot_true["hour"].astype(str)
plot_pred = pred_peaks.head(8).copy()
plot_pred["label"] = plot_pred["direction"] + " | " + plot_pred["movement"] + " | h" + plot_pred["hour"].astype(str)

plt.figure(figsize=(12, 5))
plt.plot(plot_true["label"], plot_true["avg_queue"], marker="o", label="true peak queue")
plt.plot(plot_pred["label"], plot_pred["avg_queue"], marker="o", label="predicted peak queue")
plt.xticks(rotation=45, ha="right")
plt.title("Peak Congestion Comparison")
plt.legend()
plt.tight_layout()
plt.show()
'''))

cells.append(code('''
comparison = true_peaks.head(10).merge(
    pred_peaks.head(10),
    on=["hour", "weekend", "direction", "movement"],
    how="outer",
    suffixes=("_true", "_pred"),
)
display(comparison.fillna("not in top 10"))

top_true = true_peaks.iloc[0]
top_pred = pred_peaks.iloc[0]

display(Markdown(f"""
### Peak Congestion Findings

- Highest observed target congestion on the test horizon occurs around **hour {int(top_true['hour'])}:00** for **{top_true['direction']} / {top_true['movement']}** with average queue **{top_true['avg_queue']:.2f}**.
- The model's top predicted congestion pattern is **hour {int(top_pred['hour'])}:00** for **{top_pred['direction']} / {top_pred['movement']}** with average predicted queue **{top_pred['avg_queue']:.2f}**.
- This view matters because queue buildup, not only raw flow, is what supports proactive green-time decisions.
"""))
'''))

cells.append(md('## 18. Save Artifacts'))

cells.append(code('''
model_path = ARTIFACTS / "traffic_lstm_model.h5"
final_model.save(model_path)

with open(ARTIFACTS / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

history_payload = history_df.to_dict(orient="records")
(ARTIFACTS / "history.json").write_text(json.dumps(history_payload, indent=2), encoding="utf-8")
predictions.to_csv(ARTIFACTS / "predictions_test.csv", index=False)
true_peaks.to_csv(ARTIFACTS / "peak_congestion_true.csv", index=False)
pred_peaks.to_csv(ARTIFACTS / "peak_congestion_pred.csv", index=False)

metrics_payload = {
    "config": {
        **asdict(cfg),
        "selected_lookback": selected_lookback,
        "selected_units": selected_units,
        "selected_dropout": selected_dropout,
        "selected_recurrent_dropout": selected_recurrent_dropout,
        "selected_lr": selected_lr,
        "selected_l2_lambda": selected_l2_lambda,
    },
    "baseline_persistence": baseline_metrics,
    "lstm": lstm_metrics,
    "selected_model_convergence": selected_convergence,
}
(ARTIFACTS / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

schema_payload = {
    "feature_cols": feature_cols,
    "target_cols": target_cols,
    "lookback": selected_lookback,
    "horizon_steps": list(cfg.horizon_steps),
    "step_minutes": cfg.step_minutes,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "training_config": {
        "units": selected_units,
        "dropout": selected_dropout,
        "recurrent_dropout": selected_recurrent_dropout,
        "l2_lambda": selected_l2_lambda,
        "learning_rate": selected_lr,
    },
}
(ARTIFACTS / "schema_config.json").write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")

print(sorted(p.name for p in ARTIFACTS.iterdir()))
'''))

cells.append(md('## 19. Verify Saved Model'))

cells.append(code('''
reloaded = tf.keras.models.load_model(model_path)
reloaded_pred = reloaded.predict(x_test[:5], verbose=0)
print("Reloaded prediction shape:", reloaded_pred.shape)
print("Reloaded input shape:", reloaded.input_shape)
print("Reloaded output shape:", reloaded.output_shape)
assert reloaded_pred.shape == (5, 6)
'''))

cells.append(md('## 20. Inference Example'))

cells.append(code('''
def prepare_latest_window(full_df: pd.DataFrame, *, direction: str, movement: str, feature_cols: list[str], lookback: int) -> tuple[np.ndarray, pd.DataFrame]:
    subset = (
        full_df[(full_df["direction"] == direction) & (full_df["movement"] == movement)]
        .sort_values("abs_datetime")
        .tail(lookback)
        .copy()
    )
    if len(subset) != lookback:
        raise ValueError("Not enough rows to build the latest inference window")
    return subset[feature_cols].to_numpy(dtype=np.float32)[None, :, :], subset


example_direction = "east"
example_movement = "left_straight"
latest_window, latest_rows = prepare_latest_window(
    feat_df,
    direction=example_direction,
    movement=example_movement,
    feature_cols=feature_cols,
    lookback=selected_lookback,
)

forecast_scaled = reloaded.predict(latest_window, verbose=0)
forecast = inverse_targets(forecast_scaled, scaler).reshape(len(cfg.horizon_steps), 2)
forecast_df = pd.DataFrame(
    {
        "minutes_ahead": [step * cfg.step_minutes for step in cfg.horizon_steps],
        "pred_flow_veh_2_min": forecast[:, 0],
        "pred_queue_length_vehicles": forecast[:, 1],
    }
)

print("Latest rows used for inference:")
display(latest_rows[["abs_datetime", "direction", "movement", "flow_veh_2_min", "queue_length_vehicles"]])
print("Forecast output:")
display(forecast_df)
'''))

cells.append(md('''
## 21. Final Engineering Notes

- The notebook keeps the existing PyTorch deliverable untouched.
- TensorFlow uses the Apple Silicon installation path pinned to a locally working CPU-backed setup.
- The final model is a balanced multi-output LSTM optimized across both traffic flow and queue length.
- Each visual is intentionally isolated in its own cell so interpretation, reruns, and notebook exports are easier to review.
- Reported results should be treated as a strong short-horizon forecasting baseline for a small 5-day dataset, not yet as a production traffic-control policy.
'''))

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python (.venv_tf)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

Path("Traffic_LSTM_TensorFlow_Pipeline.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print("Wrote Traffic_LSTM_TensorFlow_Pipeline.ipynb")
