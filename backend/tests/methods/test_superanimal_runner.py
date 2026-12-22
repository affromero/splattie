"""Tests for isolated SuperAnimal prediction files."""

import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest


def test_superanimal_exports_live_predictions_without_reading_hdf5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Export the current inference even when old HDF5 predictions are present."""
    previous = tmp_path / "dlc_out"
    previous.mkdir()
    stale = previous / "a-stale.h5"
    stale.write_text("old prediction")

    frame = MagicMock()
    frame.columns = SimpleNamespace(names=["scorer"], levels=[["current_model"]])
    frame.__len__.return_value = 1
    points = frame["current_model"]
    points.columns = [("nose", "x"), ("nose", "y"), ("nose", "likelihood")]
    points.__getitem__.return_value = {
        "x": Mock(to_numpy=Mock(return_value=np.array([22.0]))),
        "y": Mock(to_numpy=Mock(return_value=np.array([36.0]))),
        "likelihood": Mock(to_numpy=Mock(return_value=np.array([0.9]))),
    }

    deeplabcut = ModuleType("deeplabcut")
    deeplabcut.video_inference_superanimal = Mock(return_value={str(tmp_path / "views.mp4"): frame})
    tables = ModuleType("tables")
    tables.parameters = SimpleNamespace(ALLOW_PICKLE=True)
    pandas = ModuleType("pandas")
    pandas.read_hdf = Mock(side_effect=AssertionError("unexpected HDF5 read"))
    imageio = ModuleType("imageio")
    imageio_v2 = ModuleType("imageio.v2")
    imageio_v2.get_writer = Mock(return_value=Mock())
    imageio.v2 = imageio_v2
    for module in (deeplabcut, tables, pandas, imageio, imageio_v2):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sys, "argv", ["superanimal_runner", str(tmp_path)])

    module_name = "splattie.methods.quadruped_mammal.superanimal_runner"
    runpy.run_module(module_name, run_name="__main__")

    assert tables.parameters.ALLOW_PICKLE is False
    with np.load(tmp_path / "keypoints2d.npz") as exported:
        np.testing.assert_allclose(exported["kp"], [[[22.0, 36.0, 0.9]]])
        assert exported["bodyparts"].tolist() == ["nose"]
    assert stale.read_text() == "old prediction"
