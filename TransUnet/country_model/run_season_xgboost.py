
import argparse
from pathlib import Path
import sys

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import json
from joblib import dump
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


def add_xgb_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--xgb_estimators', type=int, default=300, help='树数量')
    parser.add_argument('--xgb_learning_rate', type=float, default=0.05, help='学习率')
    parser.add_argument('--xgb_max_depth', type=int, default=6, help='树深')
    parser.add_argument('--xgb_subsample', type=float, default=0.8, help='行采样')
    parser.add_argument('--xgb_colsample_bytree', type=float, default=0.8, help='列采样')
    parser.add_argument('--xgb_reg_lambda', type=float, default=1.0, help='L2 正则')
    parser.add_argument('--xgb_min_child_weight', type=float, default=1.0, help='叶子最小样本权重')
    parser.add_argument('--xgb_n_jobs', type=int, default=-1, help='并行线程')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run Season-XGBoost only')
    add_shared_args(parser)
    add_xgb_args(parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if core.xgb is None:
        raise ImportError('未检测到 xgboost，请先执行: pip install xgboost')

    core.set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    long_df = core.load_long_monthly_panel(args.data_path)
    records = core.build_series_records(long_df, min_months=args.min_months)
    core.build_id_maps(records)

    train_origin_end = pd.Timestamp(args.train_origin_end)
    val_origins = core.parse_date_list(args.val_origins)
    test_origins = core.parse_date_list(args.test_origins)
    forecast_start = pd.Timestamp(args.forecast_start)
    forecast_end = pd.Timestamp(args.forecast_end)

    eval_records = core.attach_scaled_features(records, hist_end=pd.Timestamp('2019-12-01'))
    X_train_df, Y_train, B_train, meta_train = core.build_xgb_table(eval_records, args.window, args.horizon, args.season_lag, mode='train', stride=args.stride, train_origin_end=train_origin_end)
    X_val_df, Y_val, B_val, meta_val = core.build_xgb_table(eval_records, args.window, args.horizon, args.season_lag, mode='eval', origin_list=val_origins)
    X_test_df, Y_test, B_test, meta_test = core.build_xgb_table(eval_records, args.window, args.horizon, args.season_lag, mode='eval', origin_list=test_origins)

    dummy_cols, [X_train_enc, X_val_enc, X_test_enc] = core.encode_xgb_frames(X_train_df, X_val_df, X_test_df)
    model = core.fit_xgb_model(X_train_enc, Y_train, args)
    dump(model, output_dir / 'best_xgb_model.joblib')
    pd.DataFrame({'feature_name': dummy_cols}).to_csv(output_dir / 'xgb_feature_columns.csv', index=False, encoding='utf-8-sig')

    val_detail, val_overall, val_by_source, val_by_h = core.evaluate_xgb_split(model, X_val_enc, Y_val, B_val, meta_val, eval_records, 'VAL')
    test_detail, test_overall, test_by_source, test_by_h = core.evaluate_xgb_split(model, X_test_enc, Y_test, B_test, meta_test, eval_records, 'TEST')

    metrics_overall = pd.concat([val_overall, test_overall], ignore_index=True)
    metrics_by_source = pd.concat([val_by_source, test_by_source], ignore_index=True)
    metrics_by_horizon = pd.concat([val_by_h, test_by_h], ignore_index=True)
    detail = pd.concat([val_detail, test_detail], ignore_index=True)

    core.save_dataframe(metrics_overall, output_dir / 'metrics_overall_xgb.csv')
    core.save_dataframe(metrics_by_source, output_dir / 'metrics_by_source_xgb.csv')
    core.save_dataframe(metrics_by_horizon, output_dir / 'metrics_by_horizon_xgb.csv')
    core.save_dataframe(detail, output_dir / 'evaluation_predictions_xgb.csv')

    full_records = core.attach_scaled_features(records, hist_end=pd.Timestamp('2022-12-01'))
    X_full_df, Y_full, _, _ = core.build_xgb_table(full_records, args.window, args.horizon, args.season_lag, mode='train', stride=args.stride, train_origin_end=pd.Timestamp('2021-12-01'))
    dummy_cols_full, [X_full_enc] = core.encode_xgb_frames(X_full_df)
    final_model = core.fit_xgb_model(X_full_enc, Y_full, args)
    dump(final_model, output_dir / 'final_xgb_model.joblib')
    pd.DataFrame({'feature_name': dummy_cols_full}).to_csv(output_dir / 'xgb_feature_columns_full.csv', index=False, encoding='utf-8-sig')

    forecast = core.recursive_forecast_xgb(final_model, dummy_cols_full, full_records, args.window, args.horizon, args.season_lag, forecast_start, forecast_end)
    forecast = forecast.sort_values(['country', 'source', 'date']).reset_index(drop=True)
    core.save_dataframe(forecast, output_dir / 'forecast_2023_2030_xgb.csv')
    with pd.ExcelWriter(output_dir / 'forecast_2023_2030_xgb.xlsx', engine='openpyxl') as writer:
        forecast.to_excel(writer, sheet_name='forecast_xgb', index=False)
        metrics_overall.to_excel(writer, sheet_name='metrics_overall', index=False)
        metrics_by_source.to_excel(writer, sheet_name='metrics_by_source', index=False)
        metrics_by_horizon.to_excel(writer, sheet_name='metrics_by_horizon', index=False)

    config = vars(args).copy()
    config['n_series'] = len(records)
    (output_dir / 'run_config_xgb.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')

    print(output_dir / 'metrics_overall_xgb.csv')
    print(output_dir / 'forecast_2023_2030_xgb.xlsx')


if __name__ == '__main__':
    main()
