"""GeoAgent CLI。"""

from __future__ import annotations

import argparse
import asyncio
import json

from app.api.app import create_app
from app.application import Application
from app.config import Settings
from app.demo import write_demo_data


def main() -> None:
    parser = argparse.ArgumentParser(prog="geoagent", description="GIS-oriented Agent Harness")
    parser.add_argument("--init", action="store_true", help="初始化 SQLite 和 workspace")
    parser.add_argument("--demo", action="store_true", help="生成可在工作台上传的 GIS 演示文件")
    parser.add_argument("--query", help="执行一次自然语言 GIS 请求")
    parser.add_argument("--serve", action="store_true", help="启动 FastAPI 服务")
    parser.add_argument("--evaluate", action="store_true", help="运行无需外部模型的 GIS 端到端验收")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    if args.evaluate:
        from app.acceptance import run_acceptance

        report = run_acceptance()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["passed"] != report["total"]:
            raise SystemExit(1)
    if args.demo:
        files = write_demo_data(Settings().workspace_path / "demo")
        print(json.dumps({"files": {name: str(path) for name, path in files.items()}}, ensure_ascii=False, indent=2))
    if not (args.init or args.query or args.serve):
        if not (args.evaluate or args.demo):
            parser.print_help()
        return

    application = Application()
    if args.init or args.query:
        application.start()
    if args.init:
        print(f"GeoAgent state: {application.store.database_path}")
        print(f"GeoAgent workspace: {application.workspace.root}")
    if args.query:
        result = asyncio.run(application.ask(args.query))
        print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
    if args.serve:
        import uvicorn

        uvicorn.run(create_app(application), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
