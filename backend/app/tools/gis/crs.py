"""crs.* Tools。"""

from __future__ import annotations

from typing import Any

from app.core.models import DatasetKind
from app.execution.tools import ToolContext, ToolRegistry
from app.gis.crs.service import CRSService
from app.tools.gis import metadata

from .common import dataset_from_context, derived_output, output_path


def register(registry: ToolRegistry) -> None:
    registry.register(metadata("crs.inspect", "检查坐标参考系、CRS 和距离单位 / Inspect CRS and distance units", tags=["gis", "crs"], required_envs=["gis.crs"]), inspect_crs, deferred=True)
    registry.register(metadata("crs.reproject", "将矢量或栅格重投影到目标 CRS / Reproject vector or raster data", write=True, tags=["gis", "crs"], required_envs=["gis.crs", "workspace"]), reproject, deferred=True)


def inspect_crs(arguments: dict[str, Any], context: ToolContext) -> dict:
    dataset = dataset_from_context(context, arguments.get("dataset_id"))
    result = CRSService(default_crs=context.services["settings"].default_crs).inspect(dataset)
    return {"output": {"dataset_id": dataset.id, **result}, "datasets": [dataset.id]}


def reproject(arguments: dict[str, Any], context: ToolContext) -> dict:
    dataset = dataset_from_context(context, arguments.get("dataset_id"))
    target_crs = arguments.get("target_crs") or CRSService(default_crs=context.services["settings"].default_crs).choose_projected_crs(dataset)
    is_raster = dataset.kind is DatasetKind.RASTER
    suffix = ".tif" if is_raster else ".gpkg"
    target = output_path(context, arguments.get("output_path"), f"{dataset.name}_projected", suffix)
    service = context.services["rasters" if is_raster else "vectors"]
    result = service.reproject(dataset, target_crs, target, run_id=context.run_id, tool_call_id=arguments.get("tool_call_id"))
    return derived_output(context, result, operation="crs.reproject", details={"target_crs": target_crs})

