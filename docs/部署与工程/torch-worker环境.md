# PyTorch Worker 专属环境（.venv-torch）

本项目所有需要 torch 的训练与测试统一使用项目根目录的专属环境 `.venv-torch`，不再依赖临时环境或其他项目的 venv。该目录被 `.gitignore` 的 `.venv*` 规则忽略，不入库；重建方法见下。

## 当前固定版本

| 项 | 值 |
|---|---|
| Python | 3.12（`uv venv --python 3.12 .venv-torch`） |
| torch | 2.7.1+cu126 |
| numpy | 2.5.5 |
| CUDA | 本机 RTX 4060，driver 兼容 cu126 |
| triton | 未安装。本项目网络只用 eager 算子，不用 `torch.compile`，不需要 |
| 归档工具 | icechunk 2.4.1、zarr 3.4.2、psycopg 3.3.8、SQLAlchemy、polars、python-dotenv（供 GEFS/IFS 归档脚本在同一环境运行） |

主要依赖版本（torch 2.7.1 配套钉版）：nvidia-cublas-cu12==12.6.4.1、nvidia-cuda-runtime-cu12==12.6.77、nvidia-cuda-nvrtc-cu12==12.6.77、nvidia-cuda-cupti-cu12==12.6.80、nvidia-cudnn-cu12==9.5.1.17、nvidia-cufft-cu12==11.3.0.4、nvidia-cusolver-cu12==11.7.1.2、nvidia-cusparse-cu12==12.5.4.2、nvidia-curand-cu12==10.3.7.77、nvidia-nccl-cu12==2.26.2、nvidia-nvjitlink-cu12==12.6.85、nvidia-nvtx-cu12==12.6.77、nvidia-cufile-cu12==1.11.1.6、nvidia-cusparselt-cu12==0.6.3、sympy==1.14.0、networkx==3.7、jinja2==3.1.6。

## 使用方式

```sh
export WINDPOWER_TORCH_PYTHON="$PWD/.venv-torch/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run windpower run-exp configs/experiments/<exp>.json
uv run pytest -q   # torch 相关测试经 WINDPOWER_TORCH_PYTHON 调用该环境
```

验证环境可用：

```sh
.venv-torch/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

应输出 `2.7.1+cu126 True`。

## 重建

```sh
uv venv --python 3.12 .venv-torch
uv pip install --python .venv-torch/bin/python "torch==2.7.1" "numpy"
```

注意：torch 的 CUDA 依赖 wheel 合计数 GB，网络下载慢时该命令会运行数十分钟。网络不可用时，可从 uv 本地缓存的解包归档（`~/.cache/uv/archive-v0/<hash>/`，按上表版本逐包复制到 `.venv-torch/lib/python3.12/site-packages/`）离线组装，再用上面的验证命令确认。

## 等价性证据

2026-12-14 用该环境以相同配置复跑 V7 Champion（`v15_us_00_baseline_replay`），24 个提前量配对差值全为 0.000、准确率同为 75.219%、达标日同为 139。本环境与原 torch 2.9.1 worker 产物等价（确定性算法下逐项一致）。

## 维护约定

- 升级 torch 前先跑基线复跑并确认差值，再更新本页版本表。
- 不要把该环境复制进 Git；不要删除后改用其他临时 venv 混跑同一轮实验。
- 实验台账中记录 worker 版本（`runs/<exp>/manifest.json` 的 network_runtime）。
