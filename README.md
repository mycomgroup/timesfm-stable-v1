# stable-v1

`stable-v1` 是独立生产项目。代码、脚本、冻结配置、依赖清单、模型运行时、说明文档都在这个目录里，默认不依赖仓库根目录下的业务代码。

Python 要求：`>=3.10`

原因：
- `stable-v1` 自身代码兼容更低版本
- 但 vendored `timesfm-master` 推理运行时使用了 Python 3.10+ 语法
- 所以实际线上运行和 `doctor` 都必须使用 `Python 3.10+`

## 目录结构

- `app/timesfm_stable_v1/`
  - 独立 Python 包，包含 `cli / config / artifacts / prediction / runtime / scoring`
- `scripts/`
  - `bootstrap_venv.sh`
  - `run_live.sh`
  - `doctor.sh`
  - `freeze_artifacts.sh`
- `artifacts/frozen/`
  - 冻结后的正式配置和 batch 资产
- `artifacts/vendor/`
  - `local_timesfm_model`
  - `timesfm-master`
- `requirements.txt`
- `pyproject.toml`
- `runs/`
- `latest/`

## Artifact 交互

研究和线上通过 artifact 交互，不通过代码 import 交互。

线上当前消费：

- `artifacts/frozen/manifest.json`
- `artifacts/frozen/data/tasks/seed_stage2_final28/seed_stage2_final28_config.json`
- `artifacts/frozen/data/tasks/seed_stage2_final28_batch_20260416_092647/`
- `artifacts/frozen/data/group_definitions_all/`

如果研究侧要供给新版本，可以使用：

```bash
bash stable-v1/scripts/freeze_artifacts.sh <config_json> <batch_dir> <group_definitions_dir>
```

## 冻结资产

- `artifacts/frozen/data/tasks/seed_stage2_final28`
- `artifacts/frozen/data/tasks/seed_stage2_final28_batch_20260416_092647`
- `artifacts/frozen/data/group_definitions_all`

这三部分是线上固定配置，默认由 `app/timesfm_stable_v1/live.py` 直接读取。

## 初始化环境

```bash
bash stable-v1/scripts/bootstrap_venv.sh
```

如果机器上有多个 Python，建议显式指定：

```bash
PYTHON_BIN=python3.12 bash stable-v1/scripts/bootstrap_venv.sh
```

然后激活环境：

```bash
source stable-v1/.venv/bin/activate
```

## 启动前自检

```bash
bash stable-v1/scripts/doctor.sh
```

如果 `doctor` 提示 Python 版本不够，改用 3.10+ 解释器：

```bash
PYTHON_BIN=python3.12 bash stable-v1/scripts/doctor.sh
```

## 每日运行

```bash
bash stable-v1/scripts/run_live.sh
```

如果当前 shell 激活的是旧版本虚拟环境，直接显式指定运行解释器：

```bash
PYTHON_BIN=/Users/yuping/Downloads/git/timesfm-cn-forecast-clean/.venv/bin/python bash stable-v1/scripts/run_live.sh
```

可选环境变量：

- `PROVIDER=akshare|duckdb`
- `START_DATE=YYYY-MM-DD`
- `END_DATE=YYYY-MM-DD`
- `TOP_K=20`
- `CONTEXT_LEN=...`
- `OUTPUT_DIR=/abs/path`
- `AKSHARE_ADJUST=qfq`
- `MODEL_DIR=/abs/path/to/model`
- `PYTHON_BIN=/abs/path/to/python`

## 输出约定

每次运行会写入 `stable-v1/runs/<timestamp>/`，固定产出：

- `top_candidates.csv`
- `all_group_predictions.csv`
- `summary.json`

工程化附加产物：

- `run.log`
- `failed_symbols.csv`
- `group_run_summary.csv`
- `artifact_runtime_manifest.json`
- `groups/*.csv`

另外，最近一次运行的关键文件会同步复制到 `stable-v1/latest/`，方便线上任务固定读取。

## 周频低换手实盘并轨线（`weekly_lowturn`）

经 5 年全周期（`2022 ~ 2026`）零泄漏滚动重训与 5 维极限抗压验证的新版实盘配置，已与原有日频线完全并轨隔离，互不干扰：

- **主推配置**：`configs/weekly_lowturn_final28.yaml`（`final28`、`horizon=5`、`Top 20`、`pure_signal`、`last_price >= 5.0`、单组上限 `2`、`T=20` 分批轮动、`Blend50_50_MA20` 双基准择时，输出至 `latest_weekly_lowturn_final28/`）
- **高容量配置**：`configs/weekly_lowturn_strict55.yaml`（`strict55`、`horizon=5`、`Top 30`，其余同上，输出至 `latest_weekly_lowturn_strict55/`）

### 四线同台并轨运行（原有两条日频线 + 新增两条周频低换手线）

```bash
# 默认支持 eastmoney / akshare / duckdb 三种数据源
PROVIDER=eastmoney bash scripts/run_live_all_parallel.sh
```

单独运行周频低换手线（默认 `final28`，可指定 `UNIVERSE=strict55`）：

```bash
PROVIDER=eastmoney UNIVERSE=final28 bash scripts/run_live_weekly_lowturn.sh
```

除原有标准输出文件外，周频低换手线每次运行还会额外产出实盘执行文件：
- `timing_signal.json`（当日 `Blend50_50_MA20` 择时诊断与目标总仓位 `0% / 50% / 100%`）
- `target_weights.csv`（明日开盘目标持仓权重，跨 20 份 tranche 聚合）
- `rebalance_orders.csv`（相对上日持仓的精确 `BUY / SELL / HOLD` 调仓清单与预估换手率）

### 每季度初零泄漏滚动重训（建议每季度首个交易日前执行一次）

```bash
AS_OF_DATE=2026-11-27 PROVIDER=eastmoney bash scripts/retrain_weekly_lowturn.sh
```

## 测试

```bash
source stable-v1/.venv/bin/activate
export STABLE_V1_ROOT="$(pwd)/stable-v1"
export PYTHONPATH="$(pwd)/stable-v1/app"
python -m unittest discover -s stable-v1/tests -p 'test_*.py'
```

