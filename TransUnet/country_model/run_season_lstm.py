
import argparse
from pathlib import Path
import sys

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import json
import pandas as pd
import torch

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
    parser = argparse.ArgumentParser(description='Run Season-LSTM only')
    add_shared_args(parser)
    parser.add_argument('--batch_size', type=int, default=512, help='批大小')
    parser.add_argument('--epochs', type=int, default=28, help='训练轮数')
    parser.add_argument('--final_refit_epochs', type=int, default=12, help='未来预测前重训轮数')
    parser.add_argument('--hidden_size', type=int, default=96, help='隐层维度')
    parser.add_argument('--num_layers', type=int, default=2, help='LSTM 层数')
    parser.add_argument('--dropout', type=float, default=0.08, help='Dropout')
    parser.add_argument('--lr', type=float, default=7e-4, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='权重衰减')
    parser.add_argument('--patience', type=int, default=7, help='早停轮数')
    parser.add_argument('--lr_factor', type=float, default=0.6, help='验证集停滞时学习率衰减系数')
    parser.add_argument('--lr_patience', type=int, default=2, help='学习率调度器耐心轮数')
    return parser


def main() -> None:
    args = build_parser().parse_args()
    core.set_seed(args.seed)
    device = core.choose_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    long_df = core.load_long_monthly_panel(args.data_path)
    records = core.build_series_records(long_df, min_months=args.min_months)
    country2id, source2id, continent2id = core.build_id_maps(records)

    train_origin_end = pd.Timestamp(args.train_origin_end)
    val_origins = core.parse_date_list(args.val_origins)
    test_origins = core.parse_date_list(args.test_origins)
    forecast_start = pd.Timestamp(args.forecast_start)
    forecast_end = pd.Timestamp(args.forecast_end)

    eval_records = core.attach_scaled_features(records, hist_end=pd.Timestamp('2019-12-01'))
    train_ds = core.PanelDataset(eval_records, args.window, args.horizon, args.season_lag, mode='train', stride=args.stride, train_origin_end=train_origin_end)
    val_ds = core.PanelDataset(eval_records, args.window, args.horizon, args.season_lag, mode='eval', origin_list=val_origins)
    test_ds = core.PanelDataset(eval_records, args.window, args.horizon, args.season_lag, mode='eval', origin_list=test_origins)

    print(f'有效序列数: {len(eval_records)}')
    print(f'训练样本数: {len(train_ds)} | 验证样本数: {len(val_ds)} | 测试样本数: {len(test_ds)}')
    print(f'Device: {device}')

    train_loader = core.build_loader(train_ds, args.batch_size, shuffle=True)
    val_loader = core.build_loader(val_ds, args.batch_size, shuffle=False)
    test_loader = core.build_loader(test_ds, args.batch_size, shuffle=False)

    model = core.SeasonLSTM(
        n_country=len(country2id),
        n_source=len(source2id),
        n_continent=len(continent2id),
        horizon=args.horizon,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    model, train_hist, best_epoch, best_val = core.train_lstm(
        model=model,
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

    torch.save(model.state_dict(), output_dir / 'best_lstm_model.pt')
    core.save_dataframe(train_hist, output_dir / 'lstm_training_history.csv')

    val_detail, val_overall, val_by_source, val_by_h = core.evaluate_lstm_split(model, val_loader, eval_records, device, 'VAL')
    test_detail, test_overall, test_by_source, test_by_h = core.evaluate_lstm_split(model, test_loader, eval_records, device, 'TEST')

    metrics_overall = pd.concat([val_overall, test_overall], ignore_index=True)
    metrics_by_source = pd.concat([val_by_source, test_by_source], ignore_index=True)
    metrics_by_horizon = pd.concat([val_by_h, test_by_h], ignore_index=True)
    detail = pd.concat([val_detail, test_detail], ignore_index=True)

    core.save_dataframe(metrics_overall, output_dir / 'metrics_overall_lstm.csv')
    core.save_dataframe(metrics_by_source, output_dir / 'metrics_by_source_lstm.csv')
    core.save_dataframe(metrics_by_horizon, output_dir / 'metrics_by_horizon_lstm.csv')
    core.save_dataframe(detail, output_dir / 'evaluation_predictions_lstm.csv')

    full_records = core.attach_scaled_features(records, hist_end=pd.Timestamp('2022-12-01'))
    full_train_ds = core.PanelDataset(full_records, args.window, args.horizon, args.season_lag, mode='train', stride=args.stride, train_origin_end=pd.Timestamp('2021-12-01'))
    full_train_loader = core.build_loader(full_train_ds, args.batch_size, shuffle=True)
    final_model = core.SeasonLSTM(
        n_country=len(country2id),
        n_source=len(source2id),
        n_continent=len(continent2id),
        horizon=args.horizon,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    final_model.load_state_dict(model.state_dict())
    final_model, final_hist = core.refit_lstm_no_val(final_model, full_train_loader, device, args.lr, args.weight_decay, args.final_refit_epochs)
    core.save_dataframe(final_hist, output_dir / 'lstm_final_refit_history.csv')

    forecast = core.recursive_forecast_lstm(final_model, full_records, device, args.window, args.horizon, args.season_lag, forecast_start, forecast_end)
    forecast = forecast.sort_values(['country', 'source', 'date']).reset_index(drop=True)
    core.save_dataframe(forecast, output_dir / 'forecast_2023_2030_lstm.csv')
    with pd.ExcelWriter(output_dir / 'forecast_2023_2030_lstm.xlsx', engine='openpyxl') as writer:
        forecast.to_excel(writer, sheet_name='forecast_lstm', index=False)
        metrics_overall.to_excel(writer, sheet_name='metrics_overall', index=False)
        metrics_by_source.to_excel(writer, sheet_name='metrics_by_source', index=False)
        metrics_by_horizon.to_excel(writer, sheet_name='metrics_by_horizon', index=False)

    config = vars(args).copy()
    config['device_resolved'] = str(device)
    config['n_series'] = len(records)
    config['n_country'] = len(country2id)
    config['n_source'] = len(source2id)
    config['n_continent'] = len(continent2id)
    config['best_lstm_epoch'] = int(best_epoch)
    config['best_lstm_val_loss'] = float(best_val)
    (output_dir / 'run_config_lstm.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')

    print(output_dir / 'metrics_overall_lstm.csv')
    print(output_dir / 'forecast_2023_2030_lstm.xlsx')


if __name__ == '__main__':
    main()
