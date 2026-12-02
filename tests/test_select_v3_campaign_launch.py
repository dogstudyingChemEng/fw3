import importlib.util
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "scripts/v3/launch_campaign.py"
SPEC = importlib.util.spec_from_file_location("campaign_launch", SOURCE)
launch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launch)


def test_default_jobs_are_available_on_three_physical_gpus():
    assert launch.selected_jobs("0,1,2", None) == [(0, "orderA_storage"), (1, "orderB_storage"),
                                                  (2, "orderA_accuracy")]
    assert launch.selected_jobs("0", "orderB_accuracy") == [(0, "orderB_accuracy")]


@pytest.mark.parametrize(("gpus", "jobs"), [
    ("3", None), ("0,1,2,3", None), ("0,0", "orderA_storage,orderB_accuracy"),
    ("0,1", "orderB_accuracy"), ("0", "invalid"),
])
def test_gpu3_duplicate_or_invalid_assignments_are_rejected(gpus, jobs):
    with pytest.raises(ValueError):
        launch.selected_jobs(gpus, jobs)
