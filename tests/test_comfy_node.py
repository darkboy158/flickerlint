"""The ComfyUI node, with small stand-ins for torch and for ComfyUI's loader, so that neither is needed here."""

import importlib.util
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from output_samples import finding, picture, pictures, report

from flickerlint import comfy_node

ROOT = Path(__file__).parents[1]


class Tensor:
    """The few things the node uses from a torch tensor."""

    def __init__(self, data):
        self.data = np.asarray(data, np.float32)
        self.shape = self.data.shape

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        if i >= len(self.data):
            raise IndexError
        return Tensor(self.data[i])

    def detach(self):
        return self

    cpu = float = detach

    def numpy(self):
        return self.data


@pytest.fixture
def torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(from_numpy=Tensor))


def batch(numbers, channels=3):
    images = np.stack([picture(i) for i in numbers]).astype(np.float32) / 255
    return Tensor(images if channels == 3 else np.concatenate([images, np.ones_like(images[..., :1])], axis=-1))


def test_module_loads_without_torch_or_mcp():
    code = "import sys, flickerlint.comfy_node; print(sorted({'torch', 'mcp', 'PIL'} & set(sys.modules)))"
    done = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=100,
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert done.stdout.strip() == "[]", done.stderr


@pytest.mark.parametrize("folder", ["flickerlint", "flickerlint-0.1.0 (copy)"])
def test_folder_loads_the_way_comfyui_loads_it(tmp_path, folder):
    place = tmp_path / "custom_nodes" / folder
    place.mkdir(parents=True)
    shutil.copy(ROOT / "__init__.py", place)
    shutil.copytree(ROOT / "src", place / "src", ignore=shutil.ignore_patterns("__pycache__"))
    # The same steps as load_custom_node in ComfyUI's nodes.py.
    name = str(place).replace(".", "_x_")
    spec = importlib.util.spec_from_file_location(name, str(place / "__init__.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        node = module.NODE_CLASS_MAPPINGS["FlickerlintCheckVideo"]
        assert module.NODE_DISPLAY_NAME_MAPPINGS == {"FlickerlintCheckVideo": "Flickerlint: Check Video"}
        assert Path(sys.modules[node.__module__].__file__).is_relative_to(place)
    finally:
        for key in [k for k in sys.modules if k.startswith(name)]:
            del sys.modules[key]


def test_node_description_is_complete():
    node = comfy_node.FlickerlintCheckVideo
    inputs = node.INPUT_TYPES()
    assert inputs["required"]["images"][0] == "IMAGE" and inputs["required"]["fps"][0] == "FLOAT"
    assert node.RETURN_TYPES == ("IMAGE", "STRING", "BOOLEAN", "IMAGE")
    assert len(node.RETURN_TYPES) == len(node.RETURN_NAMES) == len(node.OUTPUT_TOOLTIPS)
    assert "does not mean the video is good" in node.DESCRIPTION
    assert callable(getattr(node, node.FUNCTION))


@pytest.mark.parametrize("channels", [3, 4])
def test_images_pass_through_and_the_answer_is_usable(torch, channels):
    images = batch(range(30), channels)
    before = images.data.copy()
    answer = comfy_node.FlickerlintCheckVideo().check(images, 24.0)
    same, text, passed, proof = answer["result"]
    assert same is images and np.array_equal(images.data, before)
    assert isinstance(passed, bool) and text.startswith("PASS") == passed
    assert answer["ui"]["text"] == [text]
    assert proof.shape[3] == 3 and proof.data.dtype == np.float32 and 0 <= proof.data.min() <= proof.data.max() <= 1


@pytest.mark.parametrize("level, passed", [("fail", False), ("review", False), ("note", True)])
def test_passed_is_true_only_for_pass(torch, monkeypatch, level, passed):
    monkeypatch.setattr(comfy_node.engine, "check_frames", lambda frames, *a, **k: list(frames) and report(
        [finding(level=level, start=3, end=6, evidence=(2, 3, 4, 7))]))
    same, text, ok, proof = comfy_node.FlickerlintCheckVideo().check(batch(range(8)), 24.0)["result"]
    assert ok is passed and proof.shape[0] == 1


def test_max_drift_reaches_the_engine(torch, monkeypatch):
    seen = []
    monkeypatch.setattr(comfy_node.engine, "check_frames",
                        lambda frames, fps, settings, source: seen.append((fps, settings.max_drift)) or report([]))
    node = comfy_node.FlickerlintCheckVideo()
    node.check(batch(range(2)), 23.976)
    node.check(batch(range(2)), 30, 2.5)
    assert seen == [(23.976, None), (30.0, 2.5)]


@pytest.mark.parametrize("size", [(180, 320), (320, 180), (64, 64)])
def test_evidence_pictures_share_one_size(size):
    r = report()
    strips = comfy_node.evidence_strips(r, pictures(range(144), *size))
    assert strips.shape[0] == len(r.findings) and strips.dtype == np.uint8
    assert strips[0, 60:100, :200].std() > 3  # there is a picture, not an empty field


def test_evidence_without_findings_says_so():
    pytest.importorskip("PIL")
    assert comfy_node.evidence_strips(report([]), pictures([0])).max() > 200  # words were drawn


def test_evidence_works_without_pillow(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    assert comfy_node.evidence_strips(report([]), pictures([0])).shape[0] == 1
    assert comfy_node.evidence_strips(report(), pictures(range(144))).shape[0] == 4
