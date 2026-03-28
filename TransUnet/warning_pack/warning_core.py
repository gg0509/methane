# -*- coding: utf-8 -*-
"""月度预警核心模块（v3）。

这版按“每年每月”输出预警结果，不再把 12 个月合并成年总量。

输出字段固定为：
- code
- name
- continent
- date
- given_value
- base_threshold
- orange_threshold
- red_threshold
- exceed_ratio
- risk_score
- level
- driver1
- driver2
- driver3

口径说明：
1. 每一行对应一个实体在某一年的某一个月；
2. given_value 是该“实体-年份-月份”的月度总量；
3. driver1~driver3 是该“实体-年份-月份”来源贡献最高的前 3 个来源；
4. 全球/国家的阈值基准：取该实体在预测首年（通常 2026）同月份的值；
5. 中国省份的阈值基准：优先取历史表最新历史年（通常 2025）同月份的值，缺失时退回预测首年同月份；
6. 阈值：
   - base_threshold   = reference_value * base_multiplier
   - orange_threshold = reference_value * orange_multiplier
   - red_threshold    = reference_value * red_multiplier
7. level：
   - given_value < base_threshold                 -> 正常
   - base_threshold <= given_value < orange      -> 黄色预警
   - orange_threshold <= given_value < red       -> 橙色预警
   - given_value >= red_threshold                -> 红色预警
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import re

import numpy as np
import pandas as pd

try:
    from babel import Locale  # type: ignore
except Exception:  # pragma: no cover
    Locale = None

try:
    import pycountry as _pycountry  # type: ignore
except Exception:  # pragma: no cover
    _pycountry = None

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

MONTH_COLS = [f"{i}月" for i in range(1, 13)]
MONTH_NUM_MAP = {f"{i}月": i for i in range(1, 13)}
TOTAL_SOURCE_CANDIDATES = {"总计", "合计", "总量", "total", "all", "overall"}

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(color="FFFFFF", bold=True)
THIN_BORDER = Border(
    left=Side(style="thin", color="D9E1F2"),
    right=Side(style="thin", color="D9E1F2"),
    top=Side(style="thin", color="D9E1F2"),
    bottom=Side(style="thin", color="D9E1F2"),
)
LEVEL_FILLS = {
    "红色预警": PatternFill("solid", fgColor="F4CCCC"),
    "橙色预警": PatternFill("solid", fgColor="FCE5CD"),
    "黄色预警": PatternFill("solid", fgColor="FFF2CC"),
    "正常": PatternFill("solid", fgColor="E2F0D9"),
}

PROVINCE_CODE_MAP: Dict[str, str] = {
    "北京": "CN-11",
    "天津": "CN-12",
    "河北": "CN-13",
    "山西": "CN-14",
    "内蒙古": "CN-15",
    "辽宁": "CN-21",
    "吉林": "CN-22",
    "黑龙江": "CN-23",
    "上海": "CN-31",
    "江苏": "CN-32",
    "浙江": "CN-33",
    "安徽": "CN-34",
    "福建": "CN-35",
    "江西": "CN-36",
    "山东": "CN-37",
    "河南": "CN-41",
    "湖北": "CN-42",
    "湖南": "CN-43",
    "广东": "CN-44",
    "广西": "CN-45",
    "海南": "CN-46",
    "重庆": "CN-50",
    "四川": "CN-51",
    "贵州": "CN-52",
    "云南": "CN-53",
    "西藏": "CN-54",
    "陕西": "CN-61",
    "甘肃": "CN-62",
    "青海": "CN-63",
    "宁夏": "CN-64",
    "新疆": "CN-65",
}

# 历史名称兼容。若 pycountry 可用，优先回到 alpha3；否则返回这里的手工码。
_COUNTRY_NAME_MANUAL_CODE: Dict[str, str] = {
    "塞尔维亚和黑山": "SCG",
    "荷属安的列斯": "ANT",
}


@dataclass
class ThresholdConfig:
    base_multiplier: float = 1.05
    orange_multiplier: float = 1.10
    red_multiplier: float = 1.20

    def validate(self) -> None:
        if self.base_multiplier <= 0 or self.orange_multiplier <= 0 or self.red_multiplier <= 0:
            raise ValueError("阈值倍数必须大于 0")
        if not (self.base_multiplier <= self.orange_multiplier <= self.red_multiplier):
            raise ValueError("阈值倍数必须满足 base <= orange <= red")


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def _validate_month_columns(df: pd.DataFrame) -> None:
    missing = [c for c in MONTH_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"缺少月份列: {missing}")


def validate_country_forecast(df: pd.DataFrame) -> None:
    required = {"大洲", "国家", "来源", "物质", "年份", *MONTH_COLS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"国家/全球预测表缺少字段: {missing}")


def validate_china_forecast(df: pd.DataFrame) -> None:
    required = {"省份", "来源", "年份", *MONTH_COLS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"中国省份预测表缺少字段: {missing}")


def read_country_forecast(data_path: str | Path) -> pd.DataFrame:
    df = pd.read_excel(data_path)
    df = _clean_columns(df)
    validate_country_forecast(df)
    df["大洲"] = df["大洲"].astype(str).str.strip()
    df["国家"] = df["国家"].astype(str).str.strip()
    df["来源"] = df["来源"].astype(str).str.strip()
    df["物质"] = df["物质"].astype(str).str.strip()
    df["年份"] = pd.to_numeric(df["年份"], errors="coerce").astype("Int64")
    for col in MONTH_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    if df["年份"].isna().any():
        raise ValueError("国家/全球预测表的 年份 列存在无法解析的值")
    return df


def read_china_forecast(data_path: str | Path) -> pd.DataFrame:
    df = pd.read_excel(data_path)
    df = _clean_columns(df)
    validate_china_forecast(df)
    df["省份"] = df["省份"].astype(str).str.strip()
    df["来源"] = df["来源"].astype(str).str.strip()
    df["年份"] = pd.to_numeric(df["年份"], errors="coerce").astype("Int64")
    for col in MONTH_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    if df["年份"].isna().any():
        raise ValueError("中国省份预测表的 年份 列存在无法解析的值")
    return df


def read_china_history(data_path: str | Path) -> pd.DataFrame:
    df = pd.read_excel(data_path)
    df = _clean_columns(df)
    validate_china_forecast(df)
    df["省份"] = df["省份"].astype(str).str.strip()
    df["来源"] = df["来源"].astype(str).str.strip()
    df["年份"] = pd.to_numeric(df["年份"], errors="coerce").astype("Int64")
    for col in MONTH_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    if df["年份"].isna().any():
        raise ValueError("中国历史表的 年份 列存在无法解析的值")
    return df


def detect_total_source_name(df: Optional[pd.DataFrame], source_col: str = "来源") -> Optional[str]:
    if df is None or source_col not in df.columns:
        return None
    values = [str(x).strip() for x in df[source_col].dropna().unique().tolist()]
    for value in values:
        if value.lower() in TOTAL_SOURCE_CANDIDATES:
            return value
    return None


def exclude_total_source(df: pd.DataFrame, total_source_name: Optional[str], source_col: str = "来源") -> pd.DataFrame:
    if not total_source_name or source_col not in df.columns:
        return df.copy()
    out = df[df[source_col] != total_source_name].copy()
    return out if not out.empty else df.copy()


def to_monthly_long(df: pd.DataFrame, value_name: str = "month_value") -> pd.DataFrame:
    work = df.copy()
    _validate_month_columns(work)
    id_cols = [c for c in work.columns if c not in MONTH_COLS]
    out = work.melt(id_vars=id_cols, value_vars=MONTH_COLS, var_name="month_name", value_name=value_name)
    out["month"] = out["month_name"].map(MONTH_NUM_MAP).astype(int)
    out[value_name] = pd.to_numeric(out[value_name], errors="coerce").fillna(0.0)
    return out


def entity_period_total(
    df: pd.DataFrame,
    entity_cols: Sequence[str],
    source_col: str = "来源",
    total_source_name: Optional[str] = None,
) -> pd.DataFrame:
    """月度总量。若存在总计来源，则优先直接使用总计行。"""
    work = to_monthly_long(df, value_name="month_value")
    if total_source_name and source_col in work.columns and (work[source_col] == total_source_name).any():
        use_df = work[work[source_col] == total_source_name].copy()
    else:
        use_df = work.copy()
    group_cols = list(entity_cols) + ["年份", "month"]
    out = use_df.groupby(group_cols, as_index=False)["month_value"].sum()
    return out.rename(columns={"month_value": "given_value"})


def source_period_amounts(
    df: pd.DataFrame,
    entity_cols: Sequence[str],
    source_col: str = "来源",
    total_source_name: Optional[str] = None,
) -> pd.DataFrame:
    work = to_monthly_long(df, value_name="month_value")
    work = exclude_total_source(work, total_source_name, source_col=source_col)
    group_cols = list(entity_cols) + ["年份", "month", source_col]
    out = work.groupby(group_cols, as_index=False)["month_value"].sum()
    return out.rename(columns={source_col: "source", "month_value": "source_value"})


def top_n_drivers(
    source_df: pd.DataFrame,
    entity_cols: Sequence[str],
    n: int = 3,
) -> pd.DataFrame:
    group_cols = list(entity_cols) + ["年份", "month"]
    cols = group_cols + [f"driver{i}" for i in range(1, n + 1)]
    if source_df.empty:
        return pd.DataFrame(columns=cols)

    work = source_df.copy()
    work["source_value"] = pd.to_numeric(work["source_value"], errors="coerce").fillna(0.0)
    work = work.sort_values(group_cols + ["source_value", "source"], ascending=[True] * len(group_cols) + [False, True])

    rows = []
    for keys, grp in work.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        item = {col: val for col, val in zip(group_cols, keys)}
        total = float(grp["source_value"].sum())
        top = grp.head(n).reset_index(drop=True)
        for i in range(1, n + 1):
            if i <= len(top):
                source = str(top.loc[i - 1, "source"])
                value = float(top.loc[i - 1, "source_value"])
                share = 0.0 if abs(total) < 1e-12 else value / total
                item[f"driver{i}"] = f"{source}({value:.4f}, {share:.1%})"
            else:
                item[f"driver{i}"] = ""
        rows.append(item)
    return pd.DataFrame(rows, columns=cols)


def latest_reference_from_history_or_fallback_monthly(
    history_df: Optional[pd.DataFrame],
    forecast_periods: pd.DataFrame,
    entity_cols: Sequence[str],
    source_col: str = "来源",
    total_source_name: Optional[str] = None,
) -> pd.DataFrame:
    """优先取历史表最新年份的同月份月值，否则退回预测表最早年份的同月份月值。"""
    group_cols = list(entity_cols) + ["month"]

    if history_df is not None and not history_df.empty:
        hist_periods = entity_period_total(history_df, entity_cols, source_col=source_col, total_source_name=total_source_name)
        hist_periods = hist_periods.sort_values(group_cols + ["年份"])
        idx = hist_periods.groupby(group_cols, dropna=False)["年份"].idxmax()
        ref_hist = hist_periods.loc[idx, group_cols + ["年份", "given_value"]].copy()
        ref_hist = ref_hist.rename(columns={"年份": "reference_year", "given_value": "reference_value"})
    else:
        ref_hist = pd.DataFrame(columns=group_cols + ["reference_year", "reference_value"])

    fc = forecast_periods.sort_values(group_cols + ["年份"])
    idx2 = fc.groupby(group_cols, dropna=False)["年份"].idxmin()
    ref_fc = fc.loc[idx2, group_cols + ["年份", "given_value"]].copy()
    ref_fc = ref_fc.rename(columns={"年份": "fallback_year", "given_value": "fallback_value"})

    out = ref_fc.merge(ref_hist, on=group_cols, how="left")
    out["reference_year"] = out["reference_year"].fillna(out["fallback_year"])
    out["reference_value"] = out["reference_value"].fillna(out["fallback_value"])
    return out[group_cols + ["reference_year", "reference_value"]]


def first_forecast_reference_monthly(
    forecast_periods: pd.DataFrame,
    entity_cols: Sequence[str],
) -> pd.DataFrame:
    group_cols = list(entity_cols) + ["month"]
    fc = forecast_periods.sort_values(group_cols + ["年份"])
    idx = fc.groupby(group_cols, dropna=False)["年份"].idxmin()
    out = fc.loc[idx, group_cols + ["年份", "given_value"]].copy()
    return out.rename(columns={"年份": "reference_year", "given_value": "reference_value"})


def _safe_value(x: float) -> float:
    try:
        x = float(x)
    except Exception:
        return 0.0
    if not np.isfinite(x):
        return 0.0
    return x


def classify_level(given_value: float, base_threshold: float, orange_threshold: float, red_threshold: float) -> str:
    gv = _safe_value(given_value)
    bt = _safe_value(base_threshold)
    ot = _safe_value(orange_threshold)
    rt = _safe_value(red_threshold)

    if bt <= 0:
        return "正常"
    if gv >= rt:
        return "红色预警"
    if gv >= ot:
        return "橙色预警"
    if gv >= bt:
        return "黄色预警"
    return "正常"


def calc_exceed_ratio(given_value: float, base_threshold: float) -> float:
    gv = _safe_value(given_value)
    bt = _safe_value(base_threshold)
    if bt <= 0:
        return 0.0
    return max((gv - bt) / bt, 0.0)


def calc_risk_score(given_value: float, base_threshold: float, orange_threshold: float, red_threshold: float) -> float:
    gv = _safe_value(given_value)
    bt = _safe_value(base_threshold)
    ot = _safe_value(orange_threshold)
    rt = _safe_value(red_threshold)
    eps = 1e-12

    if bt <= 0:
        return 0.0

    if gv < bt:
        score = 39.0 * max(gv, 0.0) / max(bt, eps)
    elif gv < ot:
        score = 40.0 + 19.0 * (gv - bt) / max(ot - bt, eps)
    elif gv < rt:
        score = 60.0 + 19.0 * (gv - ot) / max(rt - ot, eps)
    else:
        score = 80.0 + 20.0 * (gv - rt) / max(rt, eps)

    return float(min(max(score, 0.0), 100.0))


def apply_thresholds(df: pd.DataFrame, cfg: ThresholdConfig) -> pd.DataFrame:
    cfg.validate()
    out = df.copy()
    out["base_threshold"] = out["reference_value"] * cfg.base_multiplier
    out["orange_threshold"] = out["reference_value"] * cfg.orange_multiplier
    out["red_threshold"] = out["reference_value"] * cfg.red_multiplier
    out["exceed_ratio"] = out.apply(lambda r: calc_exceed_ratio(r["given_value"], r["base_threshold"]), axis=1)
    out["risk_score"] = out.apply(
        lambda r: calc_risk_score(r["given_value"], r["base_threshold"], r["orange_threshold"], r["red_threshold"]),
        axis=1,
    )
    out["level"] = out.apply(
        lambda r: classify_level(r["given_value"], r["base_threshold"], r["orange_threshold"], r["red_threshold"]),
        axis=1,
    )
    return out


def _country_reverse_territories() -> Dict[str, str]:
    rev: Dict[str, str] = {}
    if Locale is None:
        return rev
    for locale_name in ["zh_Hans", "zh_Hant", "zh"]:
        try:
            loc = Locale.parse(locale_name)
        except Exception:
            continue
        for k, v in getattr(loc, "territories", {}).items():
            if isinstance(k, str) and len(k) == 2 and k.isalpha():
                rev[str(v)] = k.upper()
    return rev


_COUNTRY_ZH_TO_ALPHA2 = _country_reverse_territories()


def _sanitize_code(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "", str(name).strip())
    return clean[:24] if clean else "UNK"


def country_name_to_code(name: str) -> str:
    name = str(name).strip()
    if not name:
        return "UNK"
    if name in _COUNTRY_NAME_MANUAL_CODE:
        return _COUNTRY_NAME_MANUAL_CODE[name]

    alpha2 = _COUNTRY_ZH_TO_ALPHA2.get(name)
    if alpha2:
        if _pycountry is not None:
            obj = _pycountry.countries.get(alpha_2=alpha2)
            if obj is not None and getattr(obj, "alpha_3", None):
                return str(obj.alpha_3)
            hist = _pycountry.historic_countries.get(alpha_2=alpha2)
            if hist is not None and getattr(hist, "alpha_3", None):
                return str(hist.alpha_3)
        return alpha2

    return _sanitize_code(name)


def province_name_to_code(name: str) -> str:
    name = str(name).strip()
    return PROVINCE_CODE_MAP.get(name, f"CN-{_sanitize_code(name)}")


def make_period_date(year_series: pd.Series, month_series: pd.Series) -> pd.Series:
    years = pd.to_numeric(year_series, errors="coerce").fillna(0).astype(int)
    months = pd.to_numeric(month_series, errors="coerce").fillna(0).astype(int)
    return years.astype(str).str.zfill(4) + "-" + months.astype(str).str.zfill(2)


def safe_round_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            if col in {"risk_score"}:
                out[col] = out[col].round(1)
            elif col in {"exceed_ratio"}:
                out[col] = out[col].round(6)
            else:
                out[col] = out[col].round(4)
    return out


def _auto_width(text: object) -> int:
    text = "" if text is None else str(text)
    cn_bonus = sum(1 for ch in text if ord(ch) > 127)
    return min(max(len(text) + cn_bonus + 2, 8), 34)


def save_single_sheet_excel(df: pd.DataFrame, output_path: str | Path, sheet_name: str = "warning") -> Path:
    output_path = Path(output_path)
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name

    rows = [list(df.columns)] + df.astype(object).where(pd.notna(df), None).values.tolist()
    for row in rows:
        ws.append(row)

    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = THIN_BORDER

    header_to_idx = {cell.value: idx for idx, cell in enumerate(ws[1], start=1)}
    level_idx = header_to_idx.get("level")
    score_idx = header_to_idx.get("risk_score")
    center_cols = [
        header_to_idx.get(x)
        for x in ["code", "name", "continent", "date", "level", "driver1", "driver2", "driver3"]
        if header_to_idx.get(x)
    ]

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        level_value = row[level_idx - 1].value if level_idx else None
        fill = LEVEL_FILLS.get(level_value)
        for cell in row:
            cell.border = THIN_BORDER
            if cell.column in center_cols:
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="right", vertical="center")
        if fill is not None:
            if level_idx:
                row[level_idx - 1].fill = fill
                row[level_idx - 1].font = Font(bold=True)
            if score_idx:
                row[score_idx - 1].fill = fill

    number_formats = {
        "given_value": "0.0000",
        "base_threshold": "0.0000",
        "orange_threshold": "0.0000",
        "red_threshold": "0.0000",
        "exceed_ratio": "0.000000",
        "risk_score": "0.0",
    }
    for col_name, fmt in number_formats.items():
        idx = header_to_idx.get(col_name)
        if idx:
            for cells in ws.iter_cols(min_col=idx, max_col=idx, min_row=2, max_row=ws.max_row):
                for c in cells:
                    c.number_format = fmt

    for col_idx in range(1, ws.max_column + 1):
        values = [ws.cell(row=r, column=col_idx).value for r in range(1, ws.max_row + 1)]
        ws.column_dimensions[get_column_letter(col_idx)].width = max(_auto_width(v) for v in values)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(output_path)
    return output_path


def build_country_warning_table(
    forecast_df: pd.DataFrame,
    cfg: Optional[ThresholdConfig] = None,
) -> pd.DataFrame:
    cfg = cfg or ThresholdConfig()
    total_source_name = detect_total_source_name(forecast_df)

    # 国家（月度）
    country_total = entity_period_total(forecast_df, ["大洲", "国家"], total_source_name=total_source_name)
    country_ref = first_forecast_reference_monthly(country_total, ["大洲", "国家"])
    country_source = source_period_amounts(forecast_df, ["大洲", "国家"], total_source_name=total_source_name)
    country_driver = top_n_drivers(country_source, ["大洲", "国家"], n=3)

    country_out = country_total.merge(country_ref, on=["大洲", "国家", "month"], how="left")
    country_out = country_out.merge(country_driver, on=["大洲", "国家", "年份", "month"], how="left")
    country_out = apply_thresholds(country_out, cfg)
    country_out["code"] = country_out["国家"].map(country_name_to_code)
    country_out["name"] = country_out["国家"]
    country_out["continent"] = country_out["大洲"]
    country_out["date"] = make_period_date(country_out["年份"], country_out["month"])

    # 全球（月度）
    global_total = country_total.groupby(["年份", "month"], as_index=False)["given_value"].sum()
    global_ref = first_forecast_reference_monthly(global_total, [])
    global_source = country_source.groupby(["年份", "month", "source"], as_index=False)["source_value"].sum()
    global_driver = top_n_drivers(global_source, [], n=3)

    global_out = global_total.merge(global_ref, on=["month"], how="left")
    global_out = global_out.merge(global_driver, on=["年份", "month"], how="left")
    global_out = apply_thresholds(global_out, cfg)
    global_out["code"] = "WORLD"
    global_out["name"] = "全球"
    global_out["continent"] = "全球"
    global_out["date"] = make_period_date(global_out["年份"], global_out["month"])

    keep_cols = [
        "code",
        "name",
        "continent",
        "date",
        "given_value",
        "base_threshold",
        "orange_threshold",
        "red_threshold",
        "exceed_ratio",
        "risk_score",
        "level",
        "driver1",
        "driver2",
        "driver3",
    ]

    country_out = country_out[keep_cols].copy()
    global_out = global_out[keep_cols].copy()
    out = pd.concat([global_out, country_out], ignore_index=True)
    out["_global_sort"] = (out["code"] != "WORLD").astype(int)
    out = out.sort_values(["date", "_global_sort", "continent", "risk_score", "given_value", "name"], ascending=[True, True, True, False, False, True]).reset_index(drop=True)
    out = out.drop(columns=["_global_sort"])
    return safe_round_columns(out)


def build_china_warning_table(
    forecast_df: pd.DataFrame,
    history_df: Optional[pd.DataFrame] = None,
    cfg: Optional[ThresholdConfig] = None,
) -> pd.DataFrame:
    cfg = cfg or ThresholdConfig()
    total_source_name_forecast = detect_total_source_name(forecast_df)
    forecast_total = entity_period_total(forecast_df, ["省份"], total_source_name=total_source_name_forecast)

    total_source_name_history = detect_total_source_name(history_df) if history_df is not None else None
    ref = latest_reference_from_history_or_fallback_monthly(
        history_df=history_df,
        forecast_periods=forecast_total,
        entity_cols=["省份"],
        total_source_name=total_source_name_history,
    )

    source_df = source_period_amounts(forecast_df, ["省份"], total_source_name=total_source_name_forecast)
    drivers = top_n_drivers(source_df, ["省份"], n=3)

    out = forecast_total.merge(ref, on=["省份", "month"], how="left")
    out = out.merge(drivers, on=["省份", "年份", "month"], how="left")
    out = apply_thresholds(out, cfg)
    out["code"] = out["省份"].map(province_name_to_code)
    out["name"] = out["省份"]
    out["continent"] = "中国"
    out["date"] = make_period_date(out["年份"], out["month"])

    keep_cols = [
        "code",
        "name",
        "continent",
        "date",
        "given_value",
        "base_threshold",
        "orange_threshold",
        "red_threshold",
        "exceed_ratio",
        "risk_score",
        "level",
        "driver1",
        "driver2",
        "driver3",
    ]
    out = out[keep_cols].copy()
    out = out.sort_values(["date", "risk_score", "given_value", "name"], ascending=[True, False, False, True]).reset_index(drop=True)
    return safe_round_columns(out)
