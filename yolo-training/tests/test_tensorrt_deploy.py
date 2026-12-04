"""TensorRT 部署路径自检脚本测试 — 无 TRT 环境的优雅降级。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_deploy():
    spec = importlib.util.spec_from_file_location(
        "tensorrt_deploy", ROOT / "scripts" / "tensorrt_deploy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_env_reports_all_layers():
    mod = _load_deploy()
    rep = mod.check_env()
    assert {"gpu", "ultralytics", "onnx", "tensorrt",
            "ready_for_int8"} <= set(rep)


def test_check_env_exit_code_when_missing(tmp_path, capsys):
    mod = _load_deploy()
    rc = mod.main(["--check-env"])
    rep = mod.check_env()
    if not rep["ready_for_int8"]:
        assert rc == 3
    else:  # pragma: no cover — 具备 TRT 的现场机
        assert rc == 0


def test_build_int8_requires_enough_calib_images(tmp_path):
    pytest = __import__("pytest")
    mod = _load_deploy()
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        pytest.skip("TensorRT 未安装")
    empty = tmp_path / "calib"
    empty.mkdir()
    with pytest.raises(ValueError):
        mod._EntropyCalibrator(empty)
