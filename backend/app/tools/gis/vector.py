"""vector.* Tools。"""

from __future__ import annotations

from typing import Any

from app.execution.tools import ToolContext, ToolRegistry
from app.tools.gis import metadata

from .common import dataset_from_context, derived_output, output_path


def register(registry: ToolRegistry) -> None:
    registry.register(metadata("vector.validate", "检查矢量几何有效性和要素数 / Validate vector geometry and feature count", tags=["gis", "vector"], required_envs=["gis.vector"]), validate, deferred=True)
    registry.register(metadata("vector.repair", "修复无效矢量几何 / Repair invalid vector geometries", write=True, tags=["gis", "vector"], required_envs=["gis.vector", "workspace"]), repair, deferred=True)
    registry.register(metadata("vector.buffer", "按距离生成矢量缓冲区 / Create vector buffers by distance", write=True, tags=["gis", "vector"], required_envs=["gis.vector", "workspace"]), buffer, deferred=True)
    registry.register(metadata("vector.clip", "使用矢量边界裁剪数据 / Clip vector data with a boundary", write=True, tags=["gis", "vector"], required_envs=["gis.vector", "workspace"]), clip, deferred=True)
    registry.register(metadata("vector.intersection", "计算两个矢量数据集的相交区域 / Intersect two vector datasets", write=True, tags=["gis", "vector"], required_envs=["gis.vector", "workspace"]), intersection, deferred=True)
    registry.register(metadata("vector.dissolve", "按字段或整体融合矢量要素 / Dissolve vector features by field", write=True, tags=["gis", "vector"], required_envs=["gis.vector", "workspace"]), dissolve, deferred=True)
    registry.register(metadata("vector.spatial_join", "按空间关系连接矢量数据 / Spatially join vector datasets", write=True, tags=["gis", "vector"], required_envs=["gis.vector", "workspace"]), spatial_join, deferred=True)


def validate(arguments: dict[str, Any], context: ToolContext) -> dict:
    dataset = dataset_from_context(context, arguments.get("dataset_id"))
    result = context.services["vectors"].validate(dataset)
    return {"output": result, "datasets": [dataset.id], "warnings": ["检测到无效 geometry，请调用 vector.repair" ] if result.get("invalid_geometry_count", 0) else []}


def repair(arguments: dict[str, Any], context: ToolContext) -> dict:
    dataset = dataset_from_context(context, arguments.get("dataset_id"))
    target = output_path(context, arguments.get("output_path"), f"{dataset.name}_repaired")
    result = context.services["vectors"].repair(dataset, target, run_id=context.run_id, tool_call_id=arguments.get("tool_call_id"))
    return derived_output(context, result)


def buffer(arguments: dict[str, Any], context: ToolContext) -> dict:
    dataset = dataset_from_context(context, arguments.get("dataset_id"))
    distance = float(arguments.get("distance", 0))
    target = output_path(context, arguments.get("output_path"), f"{dataset.name}_buffer")
    result = context.services["vectors"].buffer(dataset, distance, target, run_id=context.run_id, tool_call_id=arguments.get("tool_call_id"))
    return derived_output(context, result, details={"distance": distance})


def clip(arguments: dict[str, Any], context: ToolContext) -> dict:
    dataset = dataset_from_context(context, arguments.get("dataset_id"))
    mask = dataset_from_context(context, arguments.get("mask_dataset_id"))
    target = output_path(context, arguments.get("output_path"), f"{dataset.name}_clipped")
    result = context.services["vectors"].clip(dataset, mask, target, run_id=context.run_id, tool_call_id=arguments.get("tool_call_id"))
    return derived_output(context, result)


def intersection(arguments: dict[str, Any], context: ToolContext) -> dict:
    left = dataset_from_context(context, arguments.get("left_dataset_id"))
    right = dataset_from_context(context, arguments.get("right_dataset_id"))
    target = output_path(context, arguments.get("output_path"), f"{left.name}_intersection")
    result = context.services["vectors"].intersection(left, right, target, run_id=context.run_id, tool_call_id=arguments.get("tool_call_id"))
    return derived_output(context, result)


def dissolve(arguments: dict[str, Any], context: ToolContext) -> dict:
    dataset = dataset_from_context(context, arguments.get("dataset_id"))
    by = arguments.get("by")
    target = output_path(context, arguments.get("output_path"), f"{dataset.name}_dissolved")
    result = context.services["vectors"].dissolve(dataset, by, target, run_id=context.run_id, tool_call_id=arguments.get("tool_call_id"))
    return derived_output(context, result)


def spatial_join(arguments: dict[str, Any], context: ToolContext) -> dict:
    left = dataset_from_context(context, arguments.get("left_dataset_id"))
    right = dataset_from_context(context, arguments.get("right_dataset_id"))
    target = output_path(context, arguments.get("output_path"), f"{left.name}_joined")
    predicate = arguments.get("predicate", "intersects")
    result = context.services["vectors"].spatial_join(left, right, target, predicate=predicate, run_id=context.run_id, tool_call_id=arguments.get("tool_call_id"))
    return derived_output(context, result, parameters={"predicate": predicate})
