# GeoAgent 快速开始

准备 Python 3.12 和 Node.js 22.12 或更高的 22.x 版本。从仓库根目录创建 Python 虚拟环境。

```bash
python -m venv .venv
```

在 Windows PowerShell 中启动后端：

```powershell
cd backend
..\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
..\.venv\Scripts\python.exe -m app --serve
```

在 Linux 或 macOS 中使用同样的步骤：

```bash
cd backend
../.venv/bin/python -m pip install -r requirements-dev.txt
../.venv/bin/python -m app --serve
```

另开终端，从仓库根目录启动前端：

```bash
cd frontend
npm ci
npm run dev
```

打开 [GeoAgent 工作台](http://127.0.0.1:5173/) 并注册本地账户。后端默认监听 `127.0.0.1:8787`，可用 [健康检查](http://127.0.0.1:8787/health) 确认启动。SQLite 状态和 GIS 文件默认分别保存在 `state/geoagent.sqlite3` 和 `workspace/`。

提交自然语言任务前，将 [backend/.env.example](backend/.env.example) 复制为 `backend/.env`，按示例配置 `GEOAGENT_MODEL_PROFILES` 或 `GEOAGENT_ADDITIONAL_MODEL_PROFILES`，然后重启后端。

## 演示与验收

在 `backend/` 中用上述虚拟环境的 Python 运行以下命令。

| 命令 | 用途 |
| --- | --- |
| `python -m app --demo` | 生成道路、人口和 DEM 数据并打印路径，可上传到工作台 |
| `python -m app --evaluate` | 运行三条 GIS 端到端验收，无需模型密钥、ArcGIS 或外部数据 |
| `python -m pytest -q` | 运行后端回归和端到端测试 |

验收使用固定的模型响应，通过实际 API、工具发现、GIS 工具和临时 SQLite 验证三条路径。

1. 重投影道路并生成 500 米缓冲区，检查坐标系、几何、面积、范围、血缘、下载和地图预览。
2. 计算 DEM 分区统计，与合成数据的理论像元数、最小值、最大值和均值对照。
3. 在重投影落库后结束工作进程，启动新进程，自动续跑原 Run 和 Task，并检查已完成的重投影只执行一次。

验收以 JSON 输出场景结果、工具调用、耗时和本地 Token 计数。失败时退出码为 `1`。在 `frontend/` 执行 `npm test` 和 `npm run build` 可以复现前端的 CI 检查。
