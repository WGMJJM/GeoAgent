"""GIS Tool 的参数与输出辅助函数。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.models import Dataset, ErrorCategory, new_id
from app.execution.tools import ToolContext
from app.gis.errors import GISFailure


def dataset_from_context(context: ToolContext, identifier: str | None) -> Dataset:
    registry = context.services["registry"]
    if not identifier:
        raise GISFailure("MISSING_DATASET", "Tool 缺少 dataset_id。", category=ErrorCategory.DATA)
    dataset = registry.resolve(identifier, user_id=context.services.get("user_id"))
    if dataset is None:
        raise GISFailure("MISSING_DATASET", f"未注册的数据集：{identifier}", category=ErrorCategory.DATA)
    return dataset


def output_path(context: ToolContext, requested: str | None, stem: str, suffix: str = ".gpkg", *, intermediate: bool = True) -> Path:
    workspace = context.services["workspace"]
    filename = requested or f"{stem}_{new_id('out').split('_', 1)[1]}{suffix}"
    directory = workspace.intermediate_dir if intermediate else workspace.output_dir
    target = workspace.resolve(directory / filename)
    if hasattr(workspace, "write_root"):
        # 子 Run 的显式绝对路径同样必须留在独立写目录中。
        try:
            target.relative_to(workspace.write_root)
        except ValueError as exc:
            raise PermissionError("子任务输出必须位于当前 Run 的独立目录") from exc
    if target.exists():
        raise FileExistsError(f"输出文件已存在，为避免覆盖请换一个 output_path：{target.name}")
    return target


def derived_output(
    context: ToolContext,
    result: Dataset,
    *,
    operation: str | None = None,
    parameters: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    registry = context.services["registry"]
    registered = registry.register_path(
        result.path, name=result.name, run_id=context.run_id,
        source_dataset_ids=result.source_dataset_ids,
        operation=operation or result.metadata["operation"],
        parameters=result.metadata["parameters"] if parameters is None else parameters,
        tool_call_id=result.metadata["tool_call_id"] or context.call_id,
    )
    dataset = registered.model_dump(mode="json")
    return {"output": dataset if details is None else {"dataset": dataset, **details}, "datasets": [registered.id]}
