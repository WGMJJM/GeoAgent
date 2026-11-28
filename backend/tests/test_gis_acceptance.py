import geopandas as gpd
import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from app.acceptance import CASES, TEST_USER, _application
from app.api.app import create_app
from app.core.models import Dataset, DatasetKind
from app.demo import write_demo_data
from app.execution.tools import ToolContext, ToolRegistry
from app.execution.tools.schema import validate_arguments
from app.gis.analysis.proximity import distance_summary
from app.gis.errors import GISFailure
from app.gis.raster.service import RasterService
from app.tools.gis import register_gis_tools


@pytest.fixture(scope="module")
def demo_files(tmp_path_factory):
    return write_demo_data(tmp_path_factory.mktemp("gis-fixtures"))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_gis_acceptance(case, tmp_path, demo_files):
    case(tmp_path, demo_files)


@pytest.mark.parametrize("nodata", [-9999.0, np.nan])
def test_slope_does_not_turn_nodata_neighbors_into_cliffs(tmp_path, nodata):
    path = tmp_path / "dem.tif"
    # A plane rising 10 m per 10 m horizontally has a known 45-degree slope.
    elevations = np.tile(np.arange(5, dtype="float32") * 10, (5, 1))
    elevations[2, 2] = nodata
    with rasterio.open(path, "w", driver="GTiff", width=5, height=5, count=1, dtype="float32",
                       crs="EPSG:32650", transform=from_origin(0, 50, 10, 10), nodata=nodata) as src:
        src.write(elevations, 1)
    dataset = Dataset(name="dem", kind=DatasetKind.RASTER, path=str(path), format="tif")
    output = RasterService().slope(dataset, tmp_path / "slope.tif")
    with rasterio.open(output.path) as src:
        slope = src.read(1, masked=True)
    expected_mask = np.zeros((5, 5), dtype=bool)
    expected_mask[2, 1:4] = expected_mask[1:4, 2] = True
    np.testing.assert_array_equal(np.ma.getmaskarray(slope), expected_mask)
    np.testing.assert_allclose(slope.compressed(), 45.0, atol=1e-5)


def test_distance_requires_explicit_target_and_reports_real_distances(tmp_path):
    registry = ToolRegistry()
    register_gis_tools(registry)
    schema = registry.get("analysis.distance").metadata.input_schema
    assert "target_dataset_id" in validate_arguments({"source_dataset_id": "source"}, schema)

    def points(name, values):
        path = tmp_path / f"{name}.gpkg"
        gpd.GeoDataFrame(geometry=values, crs="EPSG:32650").to_file(path)
        return Dataset(name=name, kind=DatasetKind.VECTOR, path=str(path), format="gpkg")

    source = points("source", [Point(500000, 4000000), Point(500300, 4000400)])
    target = points("target", [Point(500000, 4000000)])
    with pytest.raises(GISFailure) as error:
        distance_summary(source, threshold=1)
    assert error.value.error.code == "TARGET_DATASET_REQUIRED"
    result = distance_summary(source, target, threshold=1)
    assert result == {"feature_count": 2, "min_distance": 0.0, "max_distance": 500.0,
                      "mean_distance": 250.0, "threshold": 1, "within_threshold": 1}


@pytest.mark.parametrize("family,input_key,kind", [
    ("vector", "population", DatasetKind.VECTOR),
    ("raster", "dem", DatasetKind.RASTER),
])
def test_clip_tools_register_both_inputs_and_link_the_call(tmp_path, demo_files, family, input_key, kind):
    boundary = tmp_path / "mask.geojson"
    gpd.GeoDataFrame(geometry=[box(113.99, 22.49, 114.04, 22.53)], crs="EPSG:4326").to_file(boundary)
    app = _application(tmp_path)
    with TestClient(create_app(app)) as client:
        user = client.post("/api/v1/auth/register", json=TEST_USER).json()
        run = client.post("/api/v1/messages", json={"message": "Test GIS output registration."}).json()["run"]
        ids = []
        for path in (demo_files[input_key], boundary):
            with path.open("rb") as stream:
                response = client.post("/api/v1/attachments", files={"file": (path.name, stream)})
            assert response.is_success, response.text
            ids.append(response.json()["attachment_id"])
        context = ToolContext(run_id=run["id"], agent_id=run["agent_id"],
                              call_id="clip-output", services=app.execution_services(user["id"]))
        result = app.tool_registry.get(f"{family}.clip").handler({"dataset_id": ids[0], "mask_dataset_id": ids[1]}, context)
        dataset_id, = result["datasets"]
        dataset = app.store.get_dataset_for_user(dataset_id, user["id"])
        assert dataset.kind is kind and dataset.source_dataset_ids == ids
        assert result["output"]["id"] == dataset_id
        edge, = client.get(f"/api/v1/datasets/{dataset_id}/lineage").json()
        assert edge["operation"] == f"{family}.clip"
        assert edge["input_dataset_ids"] == ids
        assert edge["tool_call_id"] == "clip-output"
        assert edge["parameters"] == {"mask_dataset_id": ids[1]}
