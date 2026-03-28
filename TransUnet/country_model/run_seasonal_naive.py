
import argparse
from pathlib import Path
import sys

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import json
import numpy as np
import pandas as pd

import season_compare_core as core



def add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--data_path', type=str, default='country_detail.xlsx', help='Excel 数据路径')
    parser.add_argument('--output_dir', type=str, required=True, help='结果输出目录')
    parser.add_argument('--window', type=int, default=48, help='输入窗口长度（月）')
    parser.add_argument('--horizon', type=int, default=12, help='直接预测步长（月）')
    parser.add_argument('--season_lag', type=int, default=12, help='季节滞后长度（月）')
    parser.add_argument('--stride', type=int, default=6, help='训练样本滑窗步长')
    parser.add_argument('--min_months', type=int, default=72, help='最短序列月数')
    parser.add_argument('--device', type=str, default='auto', help='auto / cpu / cuda')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--train_origin_end', type=str, default='2018-12-01', help='训练样本最后一个 origin')
    parser.add_argument('--val_origins', type=str, default='2019-12-01', help='验证 origin，逗号分隔')
    parser.add_argument('--test_origins', type=str, default='2020-12-01,2021-12-01', help='测试 origin，逗号分隔')
    parser.add_argument('--forecast_start', type=str, default='2023-01-01', help='未来预测开始日期')
    parser.add_argument('--forecast_end', type=str, default='2030-12-01', help='未来预测结束日期')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run Seasonal-Naive only')
    add_shared_args(parser)
    return parser


def build_naive_detail(records, positions, horizon: int, season_lag: int, split_name: str) -> pd.DataFrame:
    series_idx_arr = []
    origin_pos_arr = []
    actual_z_arr = []
    baseline_z_arr = []
    pred_z_arr = []
    for si, t in positions:
        r = records[si]
        baseline = np.array([r.z[t + h + 1 - season_lag] for h in range(horizon)], dtype=np.float32)
        actual = r.z[t + 1:t + 1 + horizon].astype(np.float32)
        series_idx_arr.append(si)
        origin_pos_arr.append(t)
        actual_z_arr.append(actual)
        baseline_z_arr.append(baseline)
        pred_z_arr.append(baseline.copy())
    return core.build_detail_rows(
        records=records,
        series_idx_arr=np.array(series_idx_arr),
        origin_pos_arr=np.array(origin_pos_arr),
        actual_z_arr=np.stack(actual_z_arr),
        baseline_z_arr=np.stack(baseline_z_arr),
        pred_z_arr=np.stack(pred_z_arr),
        model_name='Seasonal-Naive',
        split_name=split_name,
    )


def main() -> None:
    args = build_parser().parse_args()
    core.set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    long_df = core.load_long_monthly_panel(args.data_path)
    records = core.build_series_records(long_df, min_months=args.min_months)
    core.build_id_maps(records)

    val_origins = core.parse_date_list(args.val_origins)
    test_origins = core.parse_date_list(args.test_origins)
    forecast_start = pd.Timestamp(args.forecast_start)
    forecast_end = pd.Timestamp(args.forecast_end)

    eval_records = core.attach_scaled_features(records, hist_end=pd.Timestamp('2019-12-01'))
    val_positions = core.collect_positions(eval_records, args.window, args.horizon, args.season_lag, mode='eval', origin_list=val_origins)
    test_positions = core.collect_positions(eval_records, args.window, args.horizon, args.season_lag, mode='eval', origin_list=test_origins)

    val_detail = build_naive_detail(eval_records, val_positions, args.horizon, args.season_lag, 'VAL')
    test_detail = build_naive_detail(eval_records, test_positions, args.horizon, args.season_lag, 'TEST')
    val_overall, val_by_source, val_by_h = core.summarize_metrics(val_detail, 'VAL', 'Seasonal-Naive')
    test_overall, test_by_source, test_by_h = core.summarize_metrics(test_detail, 'TEST', 'Seasonal-Naive')

    metrics_overall = pd.concat([val_overall, test_overall], ignore_index=True)
    metrics_by_source = pd.concat([val_by_source, test_by_source], ignore_index=True)
    metrics_by_horizon = pd.concat([val_by_h, test_by_h], ignore_index=True)
    detail = pd.concat([val_detail, test_detail], ignore_index=True)

    core.save_dataframe(metrics_overall, output_dir / 'metrics_overall_naive.csv')
    core.save_dataframe(metrics_by_source, output_dir / 'metrics_by_source_naive.csv')
    core.save_dataframe(metrics_by_horizon, output_dir / 'metrics_by_horizon_naive.csv')
    core.save_dataframe(detail, output_dir / 'evaluation_predictions_naive.csv')

    full_records = core.attach_scaled_features(records, hist_end=pd.Timestamp('2022-12-01'))
    forecast = core.recursive_forecast_naive(full_records, args.season_lag, forecast_start, forecast_end)
    forecast = forecast.sort_values(['country', 'source', 'date']).reset_index(drop=True)
    core.save_dataframe(forecast, output_dir / 'forecast_2023_2030_naive.csv')
    with pd.ExcelWriter(output_dir / 'forecast_2023_2030_naive.xlsx', engine='openpyxl') as writer:
        forecast.to_excel(writer, sheet_name='forecast_naive', index=False)
        metrics_overall.to_excel(writer, sheet_name='metrics_overall', index=False)
        metrics_by_source.to_excel(writer, sheet_name='metrics_by_source', index=False)
        metrics_by_horizon.to_excel(writer, sheet_name='metrics_by_horizon', index=False)

    config = vars(args).copy()
    config['n_series'] = len(records)
    (output_dir / 'run_config_naive.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')

    print(output_dir / 'metrics_overall_naive.csv')
    print(output_dir / 'forecast_2023_2030_naive.xlsx')


if __name__ == '__main__':
    main()
