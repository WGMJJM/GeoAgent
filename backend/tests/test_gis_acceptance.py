import pytest

from app.acceptance import CASES
from app.demo import write_demo_data


@pytest.fixture(scope="module")
def demo_files(tmp_path_factory):
    return write_demo_data(tmp_path_factory.mktemp("gis-fixtures"))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
def test_gis_acceptance(case, tmp_path, demo_files):
    case(tmp_path, demo_files)
