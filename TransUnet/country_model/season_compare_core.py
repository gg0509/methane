# -*- coding: utf-8 -*-
"""
CH4 月度预测：Season-LSTM vs Season-XGBoost vs Seasonal-Naive
===========================================================
主模型保留：Season-LSTM
新增对比：Season-XGBoost
基线模型：Seasonal-Naive

命名说明：
- Season：上一年同期季节基线 + 月份正余弦编码，主写“季节性”
- LSTM：主写“长期依赖、跨年趋势和非线性残差”
- XGBoost：主写“非线性阈值关系、特征交互和表格型残差学习”

如何指定数据集路径：
python CH4_Season_Compare.py --data_path "country_detail.xlsx" --output_dir "compare_outputs"

Windows 示例：
python CH4_Season_Compare.py --data_path "D:/paper/data/country_detail.xlsx" --output_dir "D:/paper/compare_outputs"

如需使用 Season-XGBoost，请先安装：
pip install xgboost

本脚本完成：
1. 读取 Excel 数据并展开为月度长表；
2. 训练 Season-LSTM；
3. 训练 Season-XGBoost；
4. 在相同验证集 / 测试集上对比 Season-LSTM、Season-XGBoost、Seasonal-Naive；
5. 基于指定模型（默认 Season-LSTM）预测 2023-01 到 2030-12；
6. 输出详细评估指标和未来预测结果。
"""

from __future__ import annotations

import argparse
import json
import random
import warnings
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    import xgboost as xgb
except Exception:
    xgb = None

warnings.filterwarnings("ignore")

DEFAULT_DATA_PATH = r"/mnt/data/country_detail.xlsx"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="CH4 Season-LSTM vs Season-XGBoost comparison")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH, help="Excel 数据路径")
    parser.add_argument("--output_dir", type=str, default="compare_outputs", help="结果输出目录")

    parser.add_argument("--window", type=int, default=48, help="输入窗口长度（月）")
    parser.add_argument("--horizon", type=int, default=12, help="直接预测步长（月），建议固定 12")
    parser.add_argument("--season_lag", type=int, default=12, help="季节滞后长度（月）")
    parser.add_argument("--stride", type=int, default=6, help="训练样本滑窗步长，CPU 建议 6~12")
    parser.add_argument("--min_months", type=int, default=72, help="最短序列月数，小于该值的组合会跳过")

    parser.add_argument("--batch_size", type=int, default=512, help="LSTM 批大小")
    parser.add_argument("--epochs", type=int, default=28, help="LSTM 训练轮数")
    parser.add_argument("--final_refit_epochs", type=int, default=12, help="未来预测前 LSTM 重训轮数")
    parser.add_argument("--hidden_size", type=int, default=96, help="LSTM 隐层大小")
    parser.add_argument("--num_layers", type=int, default=2, help="LSTM 层数")
    parser.add_argument("--dropout", type=float, default=0.08, help="LSTM Dropout")
    parser.add_argument("--lr", type=float, default=7e-4, help="LSTM 学习率")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="AdamW 权重衰减")
    parser.add_argument("--patience", type=int, default=7, help="LSTM 早停耐心轮数")
    parser.add_argument("--lr_factor", type=float, default=0.6, help="验证集停滞时 LSTM 学习率衰减系数")
    parser.add_argument("--lr_patience", type=int, default=2, help="LSTM 学习率调度器耐心轮数")

    parser.add_argument("--xgb_estimators", type=int, default=300, help="XGBoost 树数量")
    parser.add_argument("--xgb_learning_rate", type=float, default=0.05, help="XGBoost 学习率")
    parser.add_argument("--xgb_max_depth", type=int, default=6, help="XGBoost 树深度")
    parser.add_argument("--xgb_subsample", type=float, default=0.8, help="XGBoost 行采样")
    parser.add_argument("--xgb_colsample_bytree", type=float, default=0.8, help="XGBoost 列采样")
    parser.add_argument("--xgb_reg_lambda", type=float, default=1.0, help="XGBoost L2 正则")
    parser.add_argument("--xgb_min_child_weight", type=float, default=1.0, help="XGBoost 叶子最小样本权重")
    parser.add_argument("--xgb_n_jobs", type=int, default=-1, help="XGBoost 并行线程")

    parser.add_argument("--device", type=str, default="auto", help="auto / cpu / cuda")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--train_origin_end", type=str, default="2018-12-01", help="训练样本最后一个 origin")
    parser.add_argument("--val_origins", type=str, default="2019-12-01", help="验证 origin，逗号分隔")
    parser.add_argument("--test_origins", type=str, default="2020-12-01,2021-12-01", help="测试 origin，逗号分隔")
    parser.add_argument("--forecast_start", type=str, default="2023-01-01", help="未来预测开始日期")
    parser.add_argument("--forecast_end", type=str, default="2030-12-01", help="未来预测结束日期")
    parser.add_argument(
        "--forecast_model",
        type=str,
        default="lstm",
        choices=["lstm", "xgb", "naive"],
        help="用于输出 2023-2030 最终预测的模型",
    )
    return parser.parse_args()


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def parse_date_list(s: str) -> List[pd.Timestamp]:
    return [pd.Timestamp(x.strip()) for x in s.split(",") if x.strip()]


def month_columns() -> List[str]:
    return [f"{i}月" for i in range(1, 13)]


def validate_columns(df: pd.DataFrame) -> None:
    required = ["大洲", "国家", "来源", "物质", "年份"] + month_columns()
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Excel 缺少必要字段：{missing}")


def load_long_monthly_panel(data_path: str) -> pd.DataFrame:
    df = pd.read_excel(data_path)
    validate_columns(df)
    long_df = df.melt(
        id_vars=["大洲", "国家", "来源", "物质", "年份"],
        value_vars=month_columns(),
        var_name="月份",
        value_name="排放量",
    )
    long_df["month_num"] = long_df["月份"].str.replace("月", "", regex=False).astype(int)
    long_df["date"] = pd.to_datetime(dict(year=long_df["年份"], month=long_df["month_num"], day=1))
    long_df["排放量"] = long_df["排放量"].astype(float)
    long_df = long_df.sort_values(["国家", "来源", "date"]).reset_index(drop=True)
    return long_df


@dataclass
class SeriesRecord:
    continent: str
    country: str
    source: str
    dates: pd.DatetimeIndex
    values: np.ndarray
    country_id: int = -1
    source_id: int = -1
    continent_id: int = -1
    mu: float = 0.0
    sd: float = 1.0
    z: np.ndarray | None = None
    diff: np.ndarray | None = None
    sin_m: np.ndarray | None = None
    cos_m: np.ndarray | None = None


def build_series_records(long_df: pd.DataFrame, min_months: int = 72) -> List[SeriesRecord]:
    records: List[SeriesRecord] = []
    for (country, source), g in long_df.groupby(["国家", "来源"]):
        continent = g["大洲"].iloc[0]
        full_idx = pd.date_range(g["date"].min(), g["date"].max(), freq="MS")
        s = g.set_index("date")["排放量"].reindex(full_idx)
        s = s.interpolate(method="time").ffill().bfill()
        if len(s) < min_months:
            continue
        records.append(
            SeriesRecord(
                continent=continent,
                country=country,
                source=source,
                dates=full_idx,
                values=s.to_numpy(dtype=np.float32),
            )
        )
    return records


def build_id_maps(records: List[SeriesRecord]):
    country2id = {name: i for i, name in enumerate(sorted({r.country for r in records}))}
    source2id = {name: i for i, name in enumerate(sorted({r.source for r in records}))}
    continent2id = {name: i for i, name in enumerate(sorted({r.continent for r in records}))}
    for r in records:
        r.country_id = country2id[r.country]
        r.source_id = source2id[r.source]
        r.continent_id = continent2id[r.continent]
    return country2id, source2id, continent2id


def attach_scaled_features(records: List[SeriesRecord], hist_end: pd.Timestamp) -> List[SeriesRecord]:
    out = deepcopy(records)
    for r in out:
        values = np.asarray(r.values, dtype=np.float32)
        logv = np.log1p(np.clip(values, 0.0, None)).astype(np.float32)
        train_mask = r.dates <= hist_end
        if train_mask.sum() == 0:
            raise ValueError(f"序列 {r.country}-{r.source} 在 hist_end={hist_end} 之前没有历史数据")
        mu = float(logv[train_mask].mean())
        sd = float(logv[train_mask].std())
        if sd < 1e-6:
            sd = 1.0
        z = ((logv - mu) / sd).astype(np.float32)
        diff = np.diff(z, prepend=z[0]).astype(np.float32)
        month_num = r.dates.month.to_numpy()
        sin_m = np.sin(2 * np.pi * month_num / 12).astype(np.float32)
        cos_m = np.cos(2 * np.pi * month_num / 12).astype(np.float32)
        r.mu = mu
        r.sd = sd
        r.z = z
        r.diff = diff
        r.sin_m = sin_m
        r.cos_m = cos_m
    return out


def collect_positions(
    records: List[SeriesRecord],
    window: int,
    horizon: int,
    season_lag: int,
    mode: str,
    stride: int = 6,
    train_origin_end: pd.Timestamp | None = None,
    origin_list: List[pd.Timestamp] | None = None,
) -> List[Tuple[int, int]]:
    positions: List[Tuple[int, int]] = []
    if horizon > season_lag:
        raise ValueError("当前实现要求 horizon <= season_lag（默认都为 12）")

    if mode == "train":
        assert train_origin_end is not None
        for si, r in enumerate(records):
            latest_t = len(r.dates) - horizon - 1
            earliest_t = max(window - 1, season_lag - 1)
            for t in range(earliest_t, latest_t + 1, stride):
                if r.dates[t] <= train_origin_end:
                    positions.append((si, t))
    else:
        origin_list = origin_list or []
        for si, r in enumerate(records):
            pos = {d: i for i, d in enumerate(r.dates)}
            for origin in origin_list:
                if origin in pos:
                    t = pos[origin]
                    if t >= max(window - 1, season_lag - 1) and (t + horizon) < len(r.dates):
                        positions.append((si, t))
    return positions


class PanelDataset(Dataset):
    def __init__(
        self,
        records: List[SeriesRecord],
        window: int,
        horizon: int,
        season_lag: int,
        mode: str,
        stride: int = 6,
        train_origin_end: pd.Timestamp | None = None,
        origin_list: List[pd.Timestamp] | None = None,
    ):
        self.records = records
        self.window = window
        self.horizon = horizon
        self.season_lag = season_lag
        self.samples = collect_positions(
            records=records,
            window=window,
            horizon=horizon,
            season_lag=season_lag,
            mode=mode,
            stride=stride,
            train_origin_end=train_origin_end,
            origin_list=origin_list,
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        si, t = self.samples[idx]
        r = self.records[si]

        x = np.stack(
            [
                r.z[t - self.window + 1 : t + 1],
                r.diff[t - self.window + 1 : t + 1],
                r.sin_m[t - self.window + 1 : t + 1],
                r.cos_m[t - self.window + 1 : t + 1],
            ],
            axis=-1,
        ).astype(np.float32)

        baseline = np.array(
            [r.z[t + h + 1 - self.season_lag] for h in range(self.horizon)],
            dtype=np.float32,
        )
        target = r.z[t + 1 : t + 1 + self.horizon].astype(np.float32)
        future_dates = r.dates[t + 1 : t + 1 + self.horizon]
        future_cal = np.stack(
            [
                np.sin(2 * np.pi * future_dates.month.to_numpy() / 12),
                np.cos(2 * np.pi * future_dates.month.to_numpy() / 12),
            ],
            axis=-1,
        ).astype(np.float32)

        return {
            "x": torch.tensor(x, dtype=torch.float32),
            "baseline": torch.tensor(baseline, dtype=torch.float32),
            "target": torch.tensor(target, dtype=torch.float32),
            "future_cal": torch.tensor(future_cal, dtype=torch.float32),
            "country_id": torch.tensor(r.country_id, dtype=torch.long),
            "source_id": torch.tensor(r.source_id, dtype=torch.long),
            "continent_id": torch.tensor(r.continent_id, dtype=torch.long),
            "series_idx": torch.tensor(si, dtype=torch.long),
            "origin_pos": torch.tensor(t, dtype=torch.long),
        }


class SeasonLSTM(nn.Module):
    def __init__(
        self,
        n_country: int,
        n_source: int,
        n_continent: int,
        horizon: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.10,
        country_emb_dim: int = 16,
        source_emb_dim: int = 4,
        continent_emb_dim: int = 4,
    ):
        super().__init__()
        self.horizon = horizon
        self.country_emb = nn.Embedding(n_country, country_emb_dim)
        self.source_emb = nn.Embedding(n_source, source_emb_dim)
        self.continent_emb = nn.Embedding(n_continent, continent_emb_dim)

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=4,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )

        stat_dim = 6
        feat_dim = hidden_size * 2 + country_emb_dim + source_emb_dim + continent_emb_dim + horizon * 2 + stat_dim
        self.decoder = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, horizon),
        )

    def forward(self, batch):
        x = batch["x"]
        baseline = batch["baseline"]
        future_cal = batch["future_cal"]

        out, _ = self.encoder(x)
        h_last = out[:, -1, :]
        h_mean = out.mean(dim=1)

        e_country = self.country_emb(batch["country_id"])
        e_source = self.source_emb(batch["source_id"])
        e_continent = self.continent_emb(batch["continent_id"])

        future_feat = future_cal.reshape(future_cal.size(0), -1)
        stats = torch.stack(
            [
                x[:, -1, 0],
                x[:, -1, 1],
                x[:, :, 0].mean(dim=1),
                x[:, :, 0].std(dim=1),
                baseline.mean(dim=1),
                baseline.std(dim=1),
            ],
            dim=1,
        )
        fusion = torch.cat([h_last, h_mean, e_country, e_source, e_continent, future_feat, stats], dim=-1)

        residual = self.decoder(fusion)
        pred = baseline + residual
        return pred


def mixed_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 0.5 * nn.functional.smooth_l1_loss(pred, target, beta=0.4) + 0.5 * nn.functional.mse_loss(pred, target)


def inverse_transform(z: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return np.expm1(z * sd + mu)


def build_loader(dataset: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=False)


def train_lstm(model, train_loader, val_loader, device, lr, weight_decay, epochs, patience, lr_factor: float = 0.6, lr_patience: int = 2):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=lr_factor,
        patience=lr_patience,
        min_lr=1e-5,
    )
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    patience_count = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        for batch in train_loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            pred = model(batch)
            loss = mixed_loss(pred, batch["target"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            bs = batch["x"].size(0)
            train_loss_sum += float(loss.item()) * bs
            train_n += bs

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                pred = model(batch)
                loss = mixed_loss(pred, batch["target"])
                bs = batch["x"].size(0)
                val_loss_sum += float(loss.item()) * bs
                val_n += bs

        train_loss = train_loss_sum / max(train_n, 1)
        val_loss = val_loss_sum / max(val_n, 1)
        scheduler.step(val_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": current_lr})
        print(f"[LSTM Epoch {epoch:02d}] train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | lr={current_lr:.6g}")

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"LSTM early stopping at epoch {epoch}, best_epoch={best_epoch}, best_val={best_val:.6f}")
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_epoch, best_val


def refit_lstm_no_val(model, train_loader, device, lr, weight_decay, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    hist = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n = 0
        for batch in train_loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            pred = model(batch)
            loss = mixed_loss(pred, batch["target"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            bs = batch["x"].size(0)
            loss_sum += float(loss.item()) * bs
            n += bs
        avg_loss = loss_sum / max(n, 1)
        hist.append({"epoch": epoch, "train_loss": avg_loss})
        print(f"[LSTM Refit {epoch:02d}] train_loss={avg_loss:.6f}")
    return model, pd.DataFrame(hist)


def metric_dict(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None))) * 100.0)
    smape = float(np.mean(2.0 * np.abs(y_pred - y_true) / np.clip(np.abs(y_true) + np.abs(y_pred), 1e-6, None)) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "MAPE(%)": mape, "SMAPE(%)": smape, "R2": r2, "N": int(len(y_true))}


def build_detail_rows(records, series_idx_arr, origin_pos_arr, actual_z_arr, baseline_z_arr, pred_z_arr, model_name: str, split_name: str) -> pd.DataFrame:
    rows = []
    for i in range(pred_z_arr.shape[0]):
        r = records[int(series_idx_arr[i])]
        t = int(origin_pos_arr[i])
        future_dates = r.dates[t + 1 : t + 1 + pred_z_arr.shape[1]]

        pred_real = inverse_transform(pred_z_arr[i], r.mu, r.sd)
        true_real = inverse_transform(actual_z_arr[i], r.mu, r.sd)
        base_real = inverse_transform(baseline_z_arr[i], r.mu, r.sd)

        for h, fdate in enumerate(future_dates, start=1):
            rows.append(
                {
                    "split": split_name,
                    "model": model_name,
                    "continent": r.continent,
                    "country": r.country,
                    "source": r.source,
                    "origin_date": str(r.dates[t].date()),
                    "target_date": str(pd.Timestamp(fdate).date()),
                    "horizon": h,
                    "actual": float(true_real[h - 1]),
                    "pred": float(pred_real[h - 1]),
                    "seasonal_naive": float(base_real[h - 1]),
                }
            )
    return pd.DataFrame(rows)


def summarize_metrics(pred_df: pd.DataFrame, split_name: str, model_name: str):
    overall = pd.DataFrame([{ "split": split_name, "model": model_name, **metric_dict(pred_df["actual"], pred_df["pred"]) }])

    by_source = []
    for source, g in pred_df.groupby("source"):
        by_source.append({"split": split_name, "source": source, "model": model_name, **metric_dict(g["actual"], g["pred"])})
    by_source = pd.DataFrame(by_source)

    by_h = []
    for h, g in pred_df.groupby("horizon"):
        by_h.append({"split": split_name, "horizon": h, "model": model_name, **metric_dict(g["actual"], g["pred"])})
    by_h = pd.DataFrame(by_h)
    return overall, by_source, by_h


def evaluate_naive_from_any_detail(detail_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split_name = detail_df["split"].iloc[0]
    tmp = detail_df.copy()
    tmp["pred"] = tmp["seasonal_naive"]
    return summarize_metrics(tmp, split_name, "Seasonal-Naive")


def evaluate_lstm_split(model, loader, records, device, split_name: str):
    model.eval()
    pred_batches = []
    y_batches = []
    base_batches = []
    series_batches = []
    origin_batches = []

    with torch.no_grad():
        for batch in loader:
            batch_cpu = batch
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            pred_z = model(batch).detach().cpu().numpy()

            pred_batches.append(pred_z)
            y_batches.append(batch_cpu["target"].numpy())
            base_batches.append(batch_cpu["baseline"].numpy())
            series_batches.append(batch_cpu["series_idx"].numpy())
            origin_batches.append(batch_cpu["origin_pos"].numpy())

    pred_z_all = np.concatenate(pred_batches, axis=0)
    y_all = np.concatenate(y_batches, axis=0)
    base_all = np.concatenate(base_batches, axis=0)
    series_all = np.concatenate(series_batches, axis=0)
    origin_all = np.concatenate(origin_batches, axis=0)

    detail = build_detail_rows(
        records=records,
        series_idx_arr=series_all,
        origin_pos_arr=origin_all,
        actual_z_arr=y_all,
        baseline_z_arr=base_all,
        pred_z_arr=pred_z_all,
        model_name="Season-LSTM",
        split_name=split_name,
    )
    overall, by_source, by_h = summarize_metrics(detail, split_name, "Season-LSTM")
    print("\n" + "=" * 70)
    print(f"[{split_name}] Season-LSTM metrics")
    print(overall.to_string(index=False))
    print("=" * 70 + "\n")
    return detail, overall, by_source, by_h


def build_xgb_feature_dict(
    r: SeriesRecord,
    t: int,
    window: int,
    horizon: int,
    season_lag: int,
):
    z_window = r.z[t - window + 1 : t + 1].astype(np.float32)
    d_window = r.diff[t - window + 1 : t + 1].astype(np.float32)
    baseline = np.array([r.z[t + h + 1 - season_lag] for h in range(horizon)], dtype=np.float32)
    target = r.z[t + 1 : t + 1 + horizon].astype(np.float32)
    future_dates = r.dates[t + 1 : t + 1 + horizon]

    row = {
        "country": r.country,
        "source": r.source,
        "continent": r.continent,
        "curr_sin": float(r.sin_m[t]),
        "curr_cos": float(r.cos_m[t]),
        "z_last": float(z_window[-1]),
        "z_mean_3": float(np.mean(z_window[-3:])),
        "z_mean_6": float(np.mean(z_window[-6:])),
        "z_mean_12": float(np.mean(z_window[-12:])),
        "z_std_12": float(np.std(z_window[-12:])),
        "trend_12": float(z_window[-1] - z_window[-12]) if len(z_window) >= 12 else 0.0,
        "trend_24": float(z_window[-1] - z_window[-24]) if len(z_window) >= 24 else 0.0,
    }

    z_rev = z_window[::-1]
    d_rev = d_window[::-1]
    for lag in range(1, window + 1):
        row[f"z_lag_{lag}"] = float(z_rev[lag - 1])
        row[f"d_lag_{lag}"] = float(d_rev[lag - 1])

    for h in range(1, horizon + 1):
        row[f"base_{h}"] = float(baseline[h - 1])
        row[f"f_sin_{h}"] = float(np.sin(2 * np.pi * future_dates[h - 1].month / 12))
        row[f"f_cos_{h}"] = float(np.cos(2 * np.pi * future_dates[h - 1].month / 12))

    return row, baseline, target


def build_xgb_table(
    records: List[SeriesRecord],
    window: int,
    horizon: int,
    season_lag: int,
    mode: str,
    stride: int = 6,
    train_origin_end: pd.Timestamp | None = None,
    origin_list: List[pd.Timestamp] | None = None,
):
    positions = collect_positions(
        records=records,
        window=window,
        horizon=horizon,
        season_lag=season_lag,
        mode=mode,
        stride=stride,
        train_origin_end=train_origin_end,
        origin_list=origin_list,
    )

    rows = []
    y = []
    base = []
    meta = []
    for si, t in positions:
        r = records[si]
        feat, baseline, target = build_xgb_feature_dict(r, t, window, horizon, season_lag)
        rows.append(feat)
        y.append(target - baseline)  # 学残差
        base.append(baseline)
        meta.append(
            {
                "series_idx": si,
                "origin_pos": t,
                "continent": r.continent,
                "country": r.country,
                "source": r.source,
                "origin_date": str(r.dates[t].date()),
            }
        )
    X = pd.DataFrame(rows)
    Y = np.vstack(y).astype(np.float32)
    B = np.vstack(base).astype(np.float32)
    meta_df = pd.DataFrame(meta)
    return X, Y, B, meta_df


def encode_xgb_frames(train_df: pd.DataFrame, *other_dfs: pd.DataFrame):
    cat_cols = ["country", "source", "continent"]
    train_enc = pd.get_dummies(train_df.copy(), columns=cat_cols, dtype=float)
    dummy_cols = list(train_enc.columns)
    out = [train_enc.reindex(columns=dummy_cols, fill_value=0.0)]
    for df in other_dfs:
        enc = pd.get_dummies(df.copy(), columns=cat_cols, dtype=float)
        enc = enc.reindex(columns=dummy_cols, fill_value=0.0)
        out.append(enc)
    return dummy_cols, out


def fit_xgb_model(X_train: pd.DataFrame, Y_train: np.ndarray, args) -> MultiOutputRegressor:
    if xgb is None:
        raise ImportError("未检测到 xgboost，请先运行：pip install xgboost")
    base_estimator = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=args.xgb_estimators,
        learning_rate=args.xgb_learning_rate,
        max_depth=args.xgb_max_depth,
        subsample=args.xgb_subsample,
        colsample_bytree=args.xgb_colsample_bytree,
        reg_lambda=args.xgb_reg_lambda,
        min_child_weight=args.xgb_min_child_weight,
        tree_method="hist",
        n_jobs=args.xgb_n_jobs,
        random_state=args.seed,
    )
    model = MultiOutputRegressor(base_estimator)
    model.fit(X_train, Y_train)
    return model


def evaluate_xgb_split(model, X_enc: pd.DataFrame, Y_resid: np.ndarray, B: np.ndarray, meta_df: pd.DataFrame, records, split_name: str):
    pred_resid = model.predict(X_enc)
    pred_z = B + pred_resid
    actual_z = B + Y_resid
    detail = build_detail_rows(
        records=records,
        series_idx_arr=meta_df["series_idx"].to_numpy(),
        origin_pos_arr=meta_df["origin_pos"].to_numpy(),
        actual_z_arr=actual_z,
        baseline_z_arr=B,
        pred_z_arr=pred_z,
        model_name="Season-XGBoost",
        split_name=split_name,
    )
    overall, by_source, by_h = summarize_metrics(detail, split_name, "Season-XGBoost")
    print("\n" + "=" * 70)
    print(f"[{split_name}] Season-XGBoost metrics")
    print(overall.to_string(index=False))
    print("=" * 70 + "\n")
    return detail, overall, by_source, by_h


def recursive_forecast_lstm(
    model,
    records: List[SeriesRecord],
    device: torch.device,
    window: int,
    horizon: int,
    season_lag: int,
    forecast_start: pd.Timestamp,
    forecast_end: pd.Timestamp,
) -> pd.DataFrame:
    model.eval()
    rows = []

    for r in records:
        z_hist = list(r.z.copy())
        date_hist = list(r.dates.copy())

        last_date = pd.Timestamp(date_hist[-1])
        expected_next = last_date + pd.offsets.MonthBegin(1)
        if expected_next != forecast_start:
            continue

        while last_date < forecast_end:
            x = np.stack(
                [
                    np.array(z_hist[-window:], dtype=np.float32),
                    np.diff(np.array(z_hist[-window:], dtype=np.float32), prepend=np.array(z_hist[-window], dtype=np.float32)),
                    np.sin(2 * np.pi * np.array([d.month for d in date_hist[-window:]]) / 12).astype(np.float32),
                    np.cos(2 * np.pi * np.array([d.month for d in date_hist[-window:]]) / 12).astype(np.float32),
                ],
                axis=-1,
            )
            baseline = np.array(z_hist[-season_lag:], dtype=np.float32)[:horizon]
            future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
            future_cal = np.stack(
                [
                    np.sin(2 * np.pi * future_dates.month.to_numpy() / 12),
                    np.cos(2 * np.pi * future_dates.month.to_numpy() / 12),
                ],
                axis=-1,
            ).astype(np.float32)

            batch = {
                "x": torch.tensor(x[None, :, :], dtype=torch.float32, device=device),
                "baseline": torch.tensor(baseline[None, :], dtype=torch.float32, device=device),
                "future_cal": torch.tensor(future_cal[None, :, :], dtype=torch.float32, device=device),
                "country_id": torch.tensor([r.country_id], dtype=torch.long, device=device),
                "source_id": torch.tensor([r.source_id], dtype=torch.long, device=device),
                "continent_id": torch.tensor([r.continent_id], dtype=torch.long, device=device),
            }

            with torch.no_grad():
                pred_z = model(batch).detach().cpu().numpy()[0]

            for i, d in enumerate(future_dates):
                if d > forecast_end:
                    break
                pred_real = float(inverse_transform(np.array([pred_z[i]], dtype=np.float32), r.mu, r.sd)[0])
                rows.append(
                    {
                        "model": "Season-LSTM",
                        "continent": r.continent,
                        "country": r.country,
                        "source": r.source,
                        "date": str(pd.Timestamp(d).date()),
                        "year": int(pd.Timestamp(d).year),
                        "month": int(pd.Timestamp(d).month),
                        "pred": pred_real,
                    }
                )
                z_hist.append(float(pred_z[i]))
                date_hist.append(pd.Timestamp(d))
                last_date = pd.Timestamp(d)
    return pd.DataFrame(rows)


def build_xgb_forecast_row(
    r: SeriesRecord,
    z_hist: List[float],
    date_hist: List[pd.Timestamp],
    window: int,
    horizon: int,
    season_lag: int,
):
    z_window = np.array(z_hist[-window:], dtype=np.float32)
    d_window = np.diff(z_window, prepend=z_window[0]).astype(np.float32)
    last_date = pd.Timestamp(date_hist[-1])
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    baseline = np.array(z_hist[-season_lag:], dtype=np.float32)[:horizon]

    row = {
        "country": r.country,
        "source": r.source,
        "continent": r.continent,
        "curr_sin": float(np.sin(2 * np.pi * last_date.month / 12)),
        "curr_cos": float(np.cos(2 * np.pi * last_date.month / 12)),
        "z_last": float(z_window[-1]),
        "z_mean_3": float(np.mean(z_window[-3:])),
        "z_mean_6": float(np.mean(z_window[-6:])),
        "z_mean_12": float(np.mean(z_window[-12:])),
        "z_std_12": float(np.std(z_window[-12:])),
        "trend_12": float(z_window[-1] - z_window[-12]) if len(z_window) >= 12 else 0.0,
        "trend_24": float(z_window[-1] - z_window[-24]) if len(z_window) >= 24 else 0.0,
    }
    z_rev = z_window[::-1]
    d_rev = d_window[::-1]
    for lag in range(1, window + 1):
        row[f"z_lag_{lag}"] = float(z_rev[lag - 1])
        row[f"d_lag_{lag}"] = float(d_rev[lag - 1])
    for h in range(1, horizon + 1):
        row[f"base_{h}"] = float(baseline[h - 1])
        row[f"f_sin_{h}"] = float(np.sin(2 * np.pi * future_dates[h - 1].month / 12))
        row[f"f_cos_{h}"] = float(np.cos(2 * np.pi * future_dates[h - 1].month / 12))
    return pd.DataFrame([row]), baseline, future_dates


def recursive_forecast_xgb(
    model,
    dummy_cols: List[str],
    records: List[SeriesRecord],
    window: int,
    horizon: int,
    season_lag: int,
    forecast_start: pd.Timestamp,
    forecast_end: pd.Timestamp,
) -> pd.DataFrame:
    rows = []
    for r in records:
        z_hist = list(r.z.copy())
        date_hist = list(r.dates.copy())

        last_date = pd.Timestamp(date_hist[-1])
        expected_next = last_date + pd.offsets.MonthBegin(1)
        if expected_next != forecast_start:
            continue

        while last_date < forecast_end:
            row_df, baseline, future_dates = build_xgb_forecast_row(r, z_hist, date_hist, window, horizon, season_lag)
            row_enc = pd.get_dummies(row_df.copy(), columns=["country", "source", "continent"], dtype=float)
            row_enc = row_enc.reindex(columns=dummy_cols, fill_value=0.0)
            pred_resid = model.predict(row_enc)[0]
            pred_z = baseline + pred_resid

            for i, d in enumerate(future_dates):
                if d > forecast_end:
                    break
                pred_real = float(inverse_transform(np.array([pred_z[i]], dtype=np.float32), r.mu, r.sd)[0])
                rows.append(
                    {
                        "model": "Season-XGBoost",
                        "continent": r.continent,
                        "country": r.country,
                        "source": r.source,
                        "date": str(pd.Timestamp(d).date()),
                        "year": int(pd.Timestamp(d).year),
                        "month": int(pd.Timestamp(d).month),
                        "pred": pred_real,
                    }
                )
                z_hist.append(float(pred_z[i]))
                date_hist.append(pd.Timestamp(d))
                last_date = pd.Timestamp(d)
    return pd.DataFrame(rows)


def recursive_forecast_naive(
    records: List[SeriesRecord],
    season_lag: int,
    forecast_start: pd.Timestamp,
    forecast_end: pd.Timestamp,
) -> pd.DataFrame:
    rows = []
    for r in records:
        z_hist = list(r.z.copy())
        date_hist = list(r.dates.copy())
        last_date = pd.Timestamp(date_hist[-1])
        expected_next = last_date + pd.offsets.MonthBegin(1)
        if expected_next != forecast_start:
            continue
        while last_date < forecast_end:
            baseline = np.array(z_hist[-season_lag:], dtype=np.float32)
            future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=season_lag, freq="MS")
            for i, d in enumerate(future_dates):
                if d > forecast_end:
                    break
                pred_z = baseline[i]
                pred_real = float(inverse_transform(np.array([pred_z], dtype=np.float32), r.mu, r.sd)[0])
                rows.append(
                    {
                        "model": "Seasonal-Naive",
                        "continent": r.continent,
                        "country": r.country,
                        "source": r.source,
                        "date": str(pd.Timestamp(d).date()),
                        "year": int(pd.Timestamp(d).year),
                        "month": int(pd.Timestamp(d).month),
                        "pred": pred_real,
                    }
                )
                z_hist.append(float(pred_z))
                date_hist.append(pd.Timestamp(d))
                last_date = pd.Timestamp(d)
    return pd.DataFrame(rows)


def build_selection_summary(metrics_overall: pd.DataFrame) -> pd.DataFrame:
    test_df = metrics_overall.loc[metrics_overall["split"] == "TEST"].copy()
    if test_df.empty:
        return pd.DataFrame()

    # 透明规则：以 RMSE 为主指标，R2 为第一辅助指标，MAE 为第二辅助指标。
    test_df = test_df.sort_values(["RMSE", "R2", "MAE", "MAPE(%)", "SMAPE(%)"], ascending=[True, False, True, True, True]).reset_index(drop=True)
    test_df["selection_rank_rmse_first"] = np.arange(1, len(test_df) + 1)
    test_df["recommended_for_forecast"] = False
    if not test_df.empty:
        test_df.loc[0, "recommended_for_forecast"] = True
    return test_df


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=False, encoding="utf-8-sig")
    elif path.suffix.lower() == ".xlsx":
        df.to_excel(path, index=False)
    else:
        raise ValueError(f"不支持的保存格式：{path.suffix}")


def main():
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    long_df = load_long_monthly_panel(args.data_path)
    records = build_series_records(long_df, min_months=args.min_months)
    country2id, source2id, continent2id = build_id_maps(records)

    train_origin_end = pd.Timestamp(args.train_origin_end)
    val_origins = parse_date_list(args.val_origins)
    test_origins = parse_date_list(args.test_origins)
    forecast_start = pd.Timestamp(args.forecast_start)
    forecast_end = pd.Timestamp(args.forecast_end)

    # 1) 用训练历史做缩放，评估模型
    eval_records = attach_scaled_features(records, hist_end=pd.Timestamp("2019-12-01"))

    # -----------------------------
    # Season-LSTM
    # -----------------------------
    train_ds = PanelDataset(
        eval_records, args.window, args.horizon, args.season_lag,
        mode="train", stride=args.stride, train_origin_end=train_origin_end
    )
    val_ds = PanelDataset(
        eval_records, args.window, args.horizon, args.season_lag,
        mode="eval", origin_list=val_origins
    )
    test_ds = PanelDataset(
        eval_records, args.window, args.horizon, args.season_lag,
        mode="eval", origin_list=test_origins
    )

    print(f"有效序列数: {len(eval_records)}")
    print(f"训练样本数: {len(train_ds)} | 验证样本数: {len(val_ds)} | 测试样本数: {len(test_ds)}")
    print(f"Device: {device}")

    train_loader = build_loader(train_ds, args.batch_size, shuffle=True)
    val_loader = build_loader(val_ds, args.batch_size, shuffle=False)
    test_loader = build_loader(test_ds, args.batch_size, shuffle=False)

    lstm_model = SeasonLSTM(
        n_country=len(country2id),
        n_source=len(source2id),
        n_continent=len(continent2id),
        horizon=args.horizon,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    lstm_model, train_hist, best_epoch, best_val = train_lstm(
        model=lstm_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        patience=args.patience,
        lr_factor=args.lr_factor,
        lr_patience=args.lr_patience,
    )
    torch.save(lstm_model.state_dict(), output_dir / "best_lstm_model.pt")
    save_dataframe(train_hist, output_dir / "lstm_training_history.csv")

    val_lstm_detail, val_lstm_overall, val_lstm_by_source, val_lstm_by_h = evaluate_lstm_split(lstm_model, val_loader, eval_records, device, "VAL")
    test_lstm_detail, test_lstm_overall, test_lstm_by_source, test_lstm_by_h = evaluate_lstm_split(lstm_model, test_loader, eval_records, device, "TEST")

    # -----------------------------
    # Season-XGBoost
    # -----------------------------
    X_train_df, Y_train, B_train, meta_train = build_xgb_table(
        eval_records, args.window, args.horizon, args.season_lag,
        mode="train", stride=args.stride, train_origin_end=train_origin_end
    )
    X_val_df, Y_val, B_val, meta_val = build_xgb_table(
        eval_records, args.window, args.horizon, args.season_lag,
        mode="eval", origin_list=val_origins
    )
    X_test_df, Y_test, B_test, meta_test = build_xgb_table(
        eval_records, args.window, args.horizon, args.season_lag,
        mode="eval", origin_list=test_origins
    )

    dummy_cols, [X_train_enc, X_val_enc, X_test_enc] = encode_xgb_frames(X_train_df, X_val_df, X_test_df)
    xgb_model = fit_xgb_model(X_train_enc, Y_train, args)

    val_xgb_detail, val_xgb_overall, val_xgb_by_source, val_xgb_by_h = evaluate_xgb_split(
        xgb_model, X_val_enc, Y_val, B_val, meta_val, eval_records, "VAL"
    )
    test_xgb_detail, test_xgb_overall, test_xgb_by_source, test_xgb_by_h = evaluate_xgb_split(
        xgb_model, X_test_enc, Y_test, B_test, meta_test, eval_records, "TEST"
    )

    # -----------------------------
    # Seasonal-Naive（从 LSTM 详细预测中提取即可）
    # -----------------------------
    val_naive_overall, val_naive_by_source, val_naive_by_h = evaluate_naive_from_any_detail(val_lstm_detail)
    test_naive_overall, test_naive_by_source, test_naive_by_h = evaluate_naive_from_any_detail(test_lstm_detail)

    # -----------------------------
    # 汇总对比指标
    # -----------------------------
    metrics_overall = pd.concat(
        [
            val_lstm_overall, val_xgb_overall, val_naive_overall,
            test_lstm_overall, test_xgb_overall, test_naive_overall,
        ],
        ignore_index=True,
    )
    metrics_by_source = pd.concat(
        [
            val_lstm_by_source, val_xgb_by_source, val_naive_by_source,
            test_lstm_by_source, test_xgb_by_source, test_naive_by_source,
        ],
        ignore_index=True,
    )
    metrics_by_horizon = pd.concat(
        [
            val_lstm_by_h, val_xgb_by_h, val_naive_by_h,
            test_lstm_by_h, test_xgb_by_h, test_naive_by_h,
        ],
        ignore_index=True,
    )

    evaluation_predictions = pd.concat(
        [val_lstm_detail, val_xgb_detail, test_lstm_detail, test_xgb_detail],
        ignore_index=True,
    )

    save_dataframe(metrics_overall, output_dir / "metrics_overall_compare.csv")
    save_dataframe(metrics_by_source, output_dir / "metrics_by_source_compare.csv")
    save_dataframe(metrics_by_horizon, output_dir / "metrics_by_horizon_compare.csv")
    save_dataframe(evaluation_predictions, output_dir / "evaluation_predictions_compare.csv")

    selection_summary = build_selection_summary(metrics_overall)
    if not selection_summary.empty:
        save_dataframe(selection_summary, output_dir / "model_selection_summary.csv")

    print("\n" + "=" * 78)
    print("[Combined] Overall metrics")
    print(metrics_overall.sort_values(["split", "model"]).to_string(index=False))
    print("=" * 78 + "\n")

    # -----------------------------
    # 2) 用 2022 及以前全量历史重新训练，用于 2023-2030 预测
    # -----------------------------
    full_records = attach_scaled_features(records, hist_end=pd.Timestamp("2022-12-01"))

    # LSTM full refit
    full_train_ds = PanelDataset(
        full_records, args.window, args.horizon, args.season_lag,
        mode="train", stride=args.stride, train_origin_end=pd.Timestamp("2021-12-01")
    )
    full_train_loader = build_loader(full_train_ds, args.batch_size, shuffle=True)
    final_lstm_model = SeasonLSTM(
        n_country=len(country2id),
        n_source=len(source2id),
        n_continent=len(continent2id),
        horizon=args.horizon,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    final_lstm_model.load_state_dict(lstm_model.state_dict())
    final_lstm_model, final_hist = refit_lstm_no_val(
        model=final_lstm_model,
        train_loader=full_train_loader,
        device=device,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.final_refit_epochs,
    )
    save_dataframe(final_hist, output_dir / "lstm_final_refit_history.csv")

    # XGBoost full refit
    X_full_df, Y_full, _, _ = build_xgb_table(
        full_records, args.window, args.horizon, args.season_lag,
        mode="train", stride=args.stride, train_origin_end=pd.Timestamp("2021-12-01")
    )
    dummy_cols_full, [X_full_enc] = encode_xgb_frames(X_full_df)
    final_xgb_model = fit_xgb_model(X_full_enc, Y_full, args)

    forecast_lstm = recursive_forecast_lstm(
        final_lstm_model, full_records, device,
        args.window, args.horizon, args.season_lag,
        forecast_start, forecast_end
    )
    forecast_xgb = recursive_forecast_xgb(
        final_xgb_model, dummy_cols_full, full_records,
        args.window, args.horizon, args.season_lag,
        forecast_start, forecast_end
    )
    forecast_naive = recursive_forecast_naive(
        full_records, args.season_lag,
        forecast_start, forecast_end
    )

    forecast_lstm = forecast_lstm.sort_values(["country", "source", "date"]).reset_index(drop=True)
    forecast_xgb = forecast_xgb.sort_values(["country", "source", "date"]).reset_index(drop=True)
    forecast_naive = forecast_naive.sort_values(["country", "source", "date"]).reset_index(drop=True)

    save_dataframe(forecast_lstm, output_dir / "forecast_2023_2030_lstm.csv")
    save_dataframe(forecast_xgb, output_dir / "forecast_2023_2030_xgb.csv")
    save_dataframe(forecast_naive, output_dir / "forecast_2023_2030_naive.csv")

    if args.forecast_model == "lstm":
        selected = forecast_lstm.copy()
    elif args.forecast_model == "xgb":
        selected = forecast_xgb.copy()
    else:
        selected = forecast_naive.copy()

    save_dataframe(selected, output_dir / "forecast_2023_2030_selected.csv")

    with pd.ExcelWriter(output_dir / "forecast_2023_2030_compare.xlsx", engine="openpyxl") as writer:
        forecast_lstm.to_excel(writer, sheet_name="forecast_lstm", index=False)
        forecast_xgb.to_excel(writer, sheet_name="forecast_xgb", index=False)
        forecast_naive.to_excel(writer, sheet_name="forecast_naive", index=False)
        selected.to_excel(writer, sheet_name="forecast_selected", index=False)
        metrics_overall.to_excel(writer, sheet_name="overall_metrics", index=False)
        metrics_by_source.to_excel(writer, sheet_name="metrics_by_source", index=False)
        metrics_by_horizon.to_excel(writer, sheet_name="metrics_by_horizon", index=False)

    config = vars(args).copy()
    config["device_resolved"] = str(device)
    config["n_series"] = len(records)
    config["n_country"] = len(country2id)
    config["n_source"] = len(source2id)
    config["n_continent"] = len(continent2id)
    config["best_lstm_epoch"] = best_epoch
    config["best_lstm_val_loss"] = float(best_val)
    with open(output_dir / "run_config_compare.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("运行完成，输出文件：")
    print(output_dir / "metrics_overall_compare.csv")
    print(output_dir / "metrics_by_source_compare.csv")
    print(output_dir / "metrics_by_horizon_compare.csv")
    print(output_dir / "evaluation_predictions_compare.csv")
    print(output_dir / "model_selection_summary.csv")
    print(output_dir / "forecast_2023_2030_compare.xlsx")
    print(output_dir / "forecast_2023_2030_selected.csv")


if __name__ == "__main__":
    main()
