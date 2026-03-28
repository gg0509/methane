# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path
import sys

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from warning_core import (
    ThresholdConfig,
    build_china_warning_table,
    read_china_forecast,
    read_china_history,
    save_single_sheet_excel,
)

DEFAULT_INPUT = "/mnt/data/china_foreast.xlsx"
DEFAULT_HISTORY = "/mnt/data/china_detail.xlsx"
DEFAULT_OUTPUT = "/mnt/data/warning_china_province_monthly.xlsx"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="中国省份月度预警表")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="中国省份预测 Excel 路径")
    parser.add_argument("--history", type=str, default=DEFAULT_HISTORY, help="中国历史 Excel 路径")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="预警结果 Excel 输出路径")
    parser.add_argument("--sheet_name", type=str, default="warning", help="输出 sheet 名")
    parser.add_argument("--base_multiplier", type=float, default=1.05, help="基础阈值倍数")
    parser.add_argument("--orange_multiplier", type=float, default=1.10, help="橙色阈值倍数")
    parser.add_argument("--red_multiplier", type=float, default=1.20, help="红色阈值倍数")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = ThresholdConfig(
        base_multiplier=args.base_multiplier,
        orange_multiplier=args.orange_multiplier,
        red_multiplier=args.red_multiplier,
    )
    forecast_df = read_china_forecast(args.input)
    history_path = Path(args.history)
    history_df = read_china_history(history_path) if history_path.exists() else None
    out_df = build_china_warning_table(forecast_df, history_df=history_df, cfg=cfg)
    out_path = save_single_sheet_excel(out_df, args.output, sheet_name=args.sheet_name)
    print(f"[OK] saved: {out_path}")
    print(f"rows={len(out_df)}")


if __name__ == "__main__":
    main()
