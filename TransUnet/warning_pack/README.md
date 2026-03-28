# 月度预警代码（v3）

这版已经按“每年每月”改好，不再把 12 个月汇总成年数据。

## 输出字段
- code
- name
- continent
- date（格式：YYYY-MM）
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

## 核心口径
- 每行是一个实体在某一年某一月的预警结果
- given_value 是该月总量
- driver1~driver3 是该月来源贡献最大的前 3 个来源
- 中国省份数据如果存在“总计”，总量优先直接取“总计”
- driver 排序时会排除“总计”

## 运行命令

### 1）全球 + 国家（月度）
```bash
python run_warning_global_country.py --input country_forest.xlsx --output warning_global_country_monthly.xlsx
```

### 2）中国各省（月度）
```bash
python run_warning_china_province.py --input china_foreast.xlsx --history china_detail.xlsx --output warning_china_province_monthly.xlsx
```

## 阈值参数
默认：
- base_multiplier = 1.05
- orange_multiplier = 1.10
- red_multiplier = 1.20

也可以自己改：
```bash
python run_warning_global_country.py --input country_forest.xlsx --output warning_global_country_monthly.xlsx --base_multiplier 1.03 --orange_multiplier 1.08 --red_multiplier 1.15
```

## 依赖
- pandas
- numpy
- openpyxl

说明：
- 这版不再强依赖 pycountry；
- 如果环境里装了 pycountry，会优先输出 ISO alpha-3 国家代码；
- 没装也能正常跑。
