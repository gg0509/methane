# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
import sys

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import run_compare_models_to_excel as compare_job


def main() -> None:
    args = compare_job.build_parser().parse_args()
    results = compare_job._inner_run_compare_pipeline(args)
    paths = compare_job.save_compare_outputs(results, Path(args.output_dir))

    print('运行完成。本脚本只训练并保存 Excel，不生成图片。')
    print(paths['metrics_excel_path'])
    print(paths['forecast_lstm_path'])
    print(paths['forecast_xgb_path'])
    print(paths['forecast_naive_path'])
    print('如需出图，请单独运行 plot_from_excel.py')


if __name__ == '__main__':
    main()
