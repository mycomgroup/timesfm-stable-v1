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

推荐使用已审计的 **100W × 10 只股票** 一键实盘入口（默认锁定 `pure_signal`、`10买30卖限组2`、`>=5元`、`20日均成交额>=3000万`、自动读 `configs/holdings.txt` 并按 Blend 50/50 MA20 红绿灯折算 100 股整数手）：

```bash
bash scripts/run_live_100w_10stocks.sh
# 试跑小资金（如 30 万）可直接覆盖：
CAPITAL=300000 bash scripts/run_live_100w_10stocks.sh
```

通用入口：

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
- `RANKING_MODE=composite|pure_signal`
- `RISK_MODE=tag_only|filter`（默认 `tag_only` 仅标记风险；设为 `filter` 时过滤停牌/涨停）
- `MAX_PER_GROUP=0`（默认不限组内席位；可设为 `2` 限制每组最多选 2 只）
- `MIN_PRICE=5.0` / `MIN_AVG_AMOUNT_20D=30000000`
- `HOLDINGS_FILE=configs/holdings.txt`（可选，传入当前持仓代码列表，自动生成 10 买 30 卖持仓缓冲调仓清单，格式参考 `configs/holdings.example.txt`）
- `BUFFER_BUY_K=10` / `BUFFER_HOLD_RANK=30` / `BUFFER_MAX_PER_GROUP=2` / `BUFFER_MIN_PRICE=5.0` / `BUFFER_MIN_AVG_AMOUNT_20D=30000000`
- `CAPITAL=1000000`（账户资金，用于在 `daily_report.md` 自动计算 100 股整数手下单参考）

## 输出约定

每次运行会写入 `stable-v1/runs/<timestamp>/`，固定产出：

- `daily_report.md`（**推荐每天直接看这个**：含本池/中证800 MA20 仓位红绿灯、10买30卖调仓清单与整数手下单参考、Top 候选全览）
- `rebalance_plan.json`（结构化红绿灯与继续持有/卖出/补买清单）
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

## 盘后收益复盘

定期回填历史 `runs/` 的真实 `T+horizon` 收益、胜率与扣费后净收益：

```bash
bash scripts/eval_live.sh
```

## 测试

```bash
source .venv/bin/activate
export STABLE_V1_ROOT="$(pwd)"
export PYTHONPATH="$(pwd)/app"
python -m unittest discover -s tests -p 'test_*.py'
```
