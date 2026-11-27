"""Offline acceptance of the API, GIS tools, and persisted Run recovery."""

from __future__ import annotations

import json
import math
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import geopandas as gpd
import numpy as np
from shapely.geometry import box
from starlette.testclient import TestClient

from app.agent.context import ANSWER_PREFIX, TASK_ANCHOR_FIELD
from app.api.app import create_app
from app.application import Application
from app.config import Settings
from app.core.models import RunStatus, TaskStatus, ToolExecutionStatus, ToolStatus
from app.demo import write_demo_data
from app.models import ModelAdapter, ModelRequest, ModelResponse

TEST_USER = {"username": "gis-acceptance", "password": "Local GIS acceptance fixture 42"}
TARGET_CRS = "EPSG:32650"
BUFFER_METRES = 500
INTERRUPTED_EXIT = 42


def _check(condition, explanation: str) -> None:
    if not condition:
        raise AssertionError(explanation)


def _json(response):
    if not response.is_success:
        raise AssertionError(f"{response.request.url.path}: HTTP {response.status_code}: {response.text}")
    return response.json()


def _call(request: ModelRequest, name: str, call_id: str, **arguments) -> ModelResponse:
    callable_names = {tool["function"]["name"] for tool in request.tools}
    _check(name in callable_names, f"{name} is absent from the active tool schemas")
    return ModelResponse(tool_calls=[{
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }])


def _observations(request: ModelRequest) -> dict:
    return {
        message["tool_call_id"]: json.loads(message["content"])
        for message in request.messages if message["role"] == "tool"
    }


def _successful(result: dict) -> dict:
    _check(result["status"] == "SUCCESS", f"Tool failed: {result.get('error')}")
    return result


def _verify_task_anchor(request: ModelRequest, result: dict, tool_name: str) -> None:
    tail = request.messages[-1]
    _check(tail["role"] == "tool", "Task anchor changed the tool message order")
    anchor = json.loads(tail["content"]).get(TASK_ANCHOR_FIELD, "")
    _check(f"{tool_name} SUCCESS" in anchor and result["call_id"] in anchor,
           f"Tail task anchor does not reference the persisted {tool_name} result")
    _check(all(identifier in anchor for identifier in result["datasets"]), "Task anchor lost the output dataset")


class _BufferModel(ModelAdapter):
    supports_tools = True

    def __init__(self, roads_id: str | None = None, *, interrupt: bool = False) -> None:
        self.roads_id = roads_id
        self.interrupt = interrupt

    async def complete(self, request: ModelRequest) -> ModelResponse:
        results = _observations(request)
        if "buffer" in results:
            _verify_task_anchor(request, _successful(results["buffer"]), "vector.buffer")
            return ModelResponse(content=ANSWER_PREFIX + "已生成 500 米道路缓冲区。")
        if "project" in results:
            projection = _successful(results["project"])
            _verify_task_anchor(request, projection, "crs.reproject")
            projected_id = projection["datasets"][0]
            if self.interrupt:
                # This worker exits at the next model call, after the real tool result and
                # checkpoint committed. A clean API shutdown would cancel the Run instead.
                os._exit(INTERRUPTED_EXIT)
            if "discover_buffer" not in results:
                return _call(request, "tool.search", "discover_buffer", query="vector.buffer")
            _successful(results["discover_buffer"])
            return _call(request, "vector.buffer", "buffer", dataset_id=projected_id,
                         distance=BUFFER_METRES, output_path="buffer_500m.gpkg")
        _check(self.roads_id is not None, "Restored context lost the projection observation")
        if "discover_project" not in results:
            return _call(request, "tool.search", "discover_project", query="crs.reproject")
        _successful(results["discover_project"])
        return _call(request, "crs.reproject", "project", dataset_id=self.roads_id,
                     target_crs=TARGET_CRS, output_path="roads_projected.gpkg")


class _ZonalModel(ModelAdapter):
    supports_tools = True

    def __init__(self, dem_id: str, zones_id: str) -> None:
        self.dem_id = dem_id
        self.zones_id = zones_id

    async def complete(self, request: ModelRequest) -> ModelResponse:
        results = _observations(request)
        if "stats" in results:
            stats = _successful(results["stats"])
            _verify_task_anchor(request, stats, "analysis.zonal_statistics")
            row = stats["output"]["zones"][0]
            return ModelResponse(content=ANSWER_PREFIX + f"分区平均高程为 {row['mean']:.4f} 米。")
        if "discover_stats" not in results:
            return _call(request, "tool.search", "discover_stats", query="analysis.zonal_statistics")
        _successful(results["discover_stats"])
        return _call(request, "analysis.zonal_statistics", "stats",
                     zones_dataset_id=self.zones_id, raster_dataset_id=self.dem_id)


def _application(root: Path) -> Application:
    # Fields are trusted constants. Bypass environment settings so the acceptance
    # cannot use the user's database, credentials, MCP endpoints, or ArcPy install.
    settings = Settings.model_construct(
        root=root, enable_arcpy=False, completion_review_enabled=False, retry_delay_seconds=0,
    )
    return Application(settings)


def _upload(client: TestClient, file: Path) -> str:
    with file.open("rb") as data:
        response = client.post("/api/v1/attachments", files={"file": (file.name, data)})
    return _json(response)["attachment_id"]


def _submit_buffer(root: Path, roads: Path, *, interrupt: bool = False) -> str:
    app = _application(root)
    with TestClient(create_app(app)) as client:
        _json(client.post("/api/v1/auth/register", json=TEST_USER))
        roads_id = _upload(client, roads)
        app.model_adapter = _BufferModel(roads_id, interrupt=interrupt)
        response = _json(client.post("/api/v1/messages", json={
            "message": "将道路重投影到 UTM 50N，然后生成 500 米缓冲区。",
            "attachment_ids": [roads_id],
        }))
        _check(response["result"]["status"] == "SUCCESS", f"Buffer Run failed: {response['result']}")
        return response["run"]["id"]


def _interrupt_worker(root: Path, roads: Path) -> None:
    _submit_buffer(root, roads, interrupt=True)


def _verify_run(app: Application, run_id: str, expected_tools: list[str]) -> tuple[dict, dict]:
    run = app.store.get_run(run_id)
    _check(run is not None and run.status is RunStatus.COMPLETED, f"Run did not complete: {run_id}")
    task = app.store.get_task(run.task_id) if run.task_id else None
    _check(task is not None and task.status is TaskStatus.SUCCEEDED, "Task did not complete with its Run")
    records = app.store.list_tool_calls(run_id)
    _check([call.name for call, _, _ in records] == expected_tools, "Unexpected persisted GIS calls")
    results = {}
    for call, status, result in records:
        _check(status is ToolExecutionStatus.COMPLETED and result is not None and result.status is ToolStatus.SUCCESS,
               f"{call.name} did not succeed: {result}")
        _check(call.attempt == 1, f"{call.name} executed again")
        results[call.name] = result
    events = app.store.list_events(run_id)
    _check(bool(events), "Run trace is missing")
    _check(run.token_usage is not None and run.token_usage.model_calls > 0, "Token usage is missing")
    return results, {
        "run_id": run_id,
        "task_id": run.task_id,
        "tool_calls": expected_tools,
        "trace_events": len(events),
        "token_usage": run.token_usage.model_dump(mode="json"),
    }


def _verify_buffer(app: Application, client: TestClient, run_id: str, roads: Path) -> dict:
    results, details = _verify_run(app, run_id, ["crs.reproject", "vector.buffer"])
    projected_id = results["crs.reproject"].datasets[0]
    buffer_id = results["vector.buffer"].datasets[0]
    original = gpd.read_file(roads).to_crs(TARGET_CRS).set_index("road_id").sort_index()
    with TemporaryDirectory(prefix="geoagent-download-") as directory:
        download = client.get(f"/api/v1/datasets/{buffer_id}/content")
        _check(download.is_success, "Generated GeoPackage cannot be downloaded")
        path = Path(directory) / "buffer.gpkg"
        path.write_bytes(download.content)
        buffered = gpd.read_file(path).set_index("road_id").sort_index()
    _check(buffered.crs.to_epsg() == 32650 and buffered.crs.axis_info[0].unit_name == "metre",
           "Buffer output does not use the expected projected CRS and metre units")
    _check(buffered.index.equals(original.index) and buffered.geometry.is_valid.all(),
           "Buffer output lost road IDs or contains invalid geometries")
    expected_area = 2 * BUFFER_METRES * original.length + math.pi * BUFFER_METRES**2
    np.testing.assert_allclose(buffered.area, expected_area, rtol=0.002)
    np.testing.assert_allclose(buffered.total_bounds,
                               original.total_bounds + [-BUFFER_METRES, -BUFFER_METRES, BUFFER_METRES, BUFFER_METRES],
                               atol=1, rtol=0)
    preview = _json(client.get(f"/api/v1/datasets/{buffer_id}/preview"))
    _check(preview["feature_count"] == len(original) and preview["geojson"] is not None, "Map preview is missing features")
    lineage = _json(client.get(f"/api/v1/datasets/{buffer_id}/lineage"))
    _check(len(lineage) == 1 and lineage[0]["operation"] == "vector.buffer"
           and lineage[0]["input_dataset_ids"] == [projected_id] and lineage[0]["run_id"] == run_id,
           "Buffer lineage does not point to the projection output")
    return {**details, "crs": TARGET_CRS, "buffer_metres": BUFFER_METRES, "features": len(buffered)}


def road_buffer(root: Path, data: dict[str, Path]) -> dict:
    run_id = _submit_buffer(root, data["roads"])
    app = _application(root)
    with TestClient(create_app(app)) as client:
        _json(client.post("/api/v1/auth/login", json=TEST_USER))
        return _verify_buffer(app, client, run_id, data["roads"])


def zonal_elevation(root: Path, data: dict[str, Path]) -> dict:
    # Select rows 20..39 and columns 10..29 of the 80x80 synthetic gradient DEM.
    root.mkdir(parents=True, exist_ok=True)
    zone = root / "zone.geojson"
    gpd.GeoDataFrame(geometry=[box(114, 22.54, 114.04, 22.58)], crs="EPSG:4326").to_file(zone, driver="GeoJSON")
    app = _application(root)
    with TestClient(create_app(app)) as client:
        _json(client.post("/api/v1/auth/register", json=TEST_USER))
        dem_id = _upload(client, data["dem"])
        zone_id = _upload(client, zone)
        app.model_adapter = _ZonalModel(dem_id, zone_id)
        response = _json(client.post("/api/v1/messages", json={
            "message": "计算分区内 DEM 的有效像元数量、最小值、最大值和平均高程。",
            "attachment_ids": [dem_id, zone_id],
        }))
        _check(response["result"]["status"] == "SUCCESS", f"Zonal Run failed: {response['result']}")
        results, details = _verify_run(app, response["run"]["id"], ["analysis.zonal_statistics"])
        output = results["analysis.zonal_statistics"].output
        _check(output["zone_count"] == output["zones_with_values"] == 1, "Expected one populated zone")
        stats = output["zones"][0]
        _check(stats["count"] == 400, "Expected 400 cells inside the zone")
        expected_minimum = 20 + (60 * 20 + 40 * 10) / 79
        expected_maximum = 20 + (60 * 39 + 40 * 29) / 79
        np.testing.assert_allclose([stats["min"], stats["max"], stats["mean"]],
                                   [expected_minimum, expected_maximum, (expected_minimum + expected_maximum) / 2],
                                   atol=1e-5, rtol=0)
        return {**details, "statistics": stats}


def restart_buffer(root: Path, data: dict[str, Path]) -> dict:
    worker = multiprocessing.get_context("spawn").Process(target=_interrupt_worker, args=(root, data["roads"]))
    worker.start()
    try:
        worker.join(timeout=60)
        _check(worker.exitcode == INTERRUPTED_EXIT, f"Worker did not reach the interruption point (exit {worker.exitcode})")
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join()
        worker.close()

    app = _application(root)
    runs = app.store.list_runs()
    _check(len(runs) == 1 and runs[0].status is RunStatus.RUNNING, "Expected one orphaned Run after the worker exit")
    run = runs[0]
    calls = app.store.list_tool_calls(run.id)
    _check(len(calls) == 1 and calls[0][0].name == "crs.reproject" and calls[0][1] is ToolExecutionStatus.COMPLETED,
           "The worker must exit after projection and before buffering")
    saved_projection = calls[0][2]
    _check(saved_projection is not None and saved_projection.status is ToolStatus.SUCCESS, "Projection result was not saved")
    dataset = app.store.get_dataset(saved_projection.datasets[0])
    _check(dataset is not None, "Projection dataset was not saved")
    path = Path(dataset.path)
    original_file = (path.read_bytes(), path.stat().st_mtime_ns)
    app.model_adapter = _BufferModel()
    with TestClient(create_app(app)) as client:
        _json(client.post("/api/v1/auth/login", json=TEST_USER))
        deadline = perf_counter() + 15
        while perf_counter() < deadline:
            current = _json(client.get(f"/api/v1/runs/{run.id}"))
            if current["status"] not in {"RUNNING", "WAITING_TOOL", "RETRYING"}:
                break
            sleep(0.05)
        details = _verify_buffer(app, client, run.id, data["roads"])
        _check(len(app.store.list_runs()) == 1 and details["task_id"] == run.task_id,
               "Restart created another Run or Task")
        _check(app.store.get_tool_call_record(calls[0][0].id) == (calls[0][0], saved_projection),
               "Persisted projection call changed during recovery")
        _check(original_file == (path.read_bytes(), path.stat().st_mtime_ns), "Projection output was rewritten during recovery")
        _check(len(app.store.list_lineage(dataset.id)) == 1, "Projection lineage was duplicated")
        return {**details, "resumed_same_run": True, "projection_executions": 1}


CASES = (road_buffer, zonal_elevation, restart_buffer)


def run_acceptance() -> dict:
    cases = []
    with TemporaryDirectory(prefix="geoagent-acceptance-") as directory:
        root = Path(directory)
        data = write_demo_data(root / "fixtures")
        for case in CASES:
            started = perf_counter()
            try:
                details = {"passed": True, **case(root / case.__name__, data)}
            except Exception as exc:
                details = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            cases.append({"case": case.__name__, "seconds": round(perf_counter() - started, 3), **details})
    return {"passed": sum(case["passed"] for case in cases), "total": len(cases), "cases": cases}
