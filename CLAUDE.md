## 本机服务器

- SSH：无需登录远程SSH，直接在本机运行
- GPU：1x A6000
- Conda 环境：`research`（Python 3.10 + PyTorch）
- 激活：`eval "$(/opt/conda/bin/conda shell.bash hook)" && conda activate research`
- 代码目录：`/home/soso/test2/`
- 后台运行用 `tmux`：`tmu new -s exp0 bash -c '...'`
