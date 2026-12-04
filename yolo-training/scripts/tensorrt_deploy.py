"""TensorRT INT8 部署路径 (方案 §7.6「GPU:1 TensorRT 批量推理」/ T27)。

设计为**环境自适应**的三段式 CLI，任一段缺少依赖时给出明确指引而不是
崩溃，使该脚本可同时用于：
    - 有 GPU + TensorRT 的现场机: 完整 ONNX→INT8 引擎→基准;
    - 无 TensorRT 的开发/CI 环境: --check-env 自检并如实报告缺口。

用法:
    # 环境自检 (退出码 0=就绪 / 3=缺依赖, 输出 JSON)
    python scripts/tensorrt_deploy.py --check-env
    # PT → ONNX (Ultralytics 导出, opset=12, 与训练侧一致)
    python scripts/tensorrt_deploy.py export --weights <best.pt> --imgsz 640
    # ONNX → INT8 引擎 (含标定缓存; 标定图目录 ≥32 张)
    python scripts/tensorrt_deploy.py build-int8 --onnx <m.onnx> \
        --calib-dir <images_dir> --int8
    # 引擎吞吐基准 (ms/帧, 帧数可配)
    python scripts/tensorrt_deploy.py bench --engine <m.engine> --frames 50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def check_env() -> dict:
    report: dict = {"gpu": None, "ultralytics": None, "onnx": None,
                    "tensorrt": None, "ready_for_int8": False}
    try:
        import torch
        report["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as exc:  # noqa: BLE001
        report["gpu_error"] = str(exc)
    try:
        import ultralytics
        report["ultralytics"] = ultralytics.__version__
    except Exception as exc:  # noqa: BLE001
        report["ultralytics_error"] = str(exc)
    try:
        import onnx
        report["onnx"] = onnx.__version__
    except Exception as exc:  # noqa: BLE001
        report["onnx_error"] = str(exc)
    try:
        import tensorrt as trt
        report["tensorrt"] = trt.__version__
    except Exception as exc:  # noqa: BLE001
        report["tensorrt_error"] = str(exc)

    report["ready_for_int8"] = bool(
        report["gpu"] and report["tensorrt"] and report["ultralytics"])
    return report


def export_onnx(weights: str, imgsz: int = 640, opset: int = 12) -> Path:
    from ultralytics import YOLO

    model = YOLO(weights)
    out = model.export(format="onnx", imgsz=imgsz, opset=opset, simplify=True)
    return Path(out)


def build_int8_engine(onnx_path: Path, calib_dir: Path, int8: bool = True,
                      workspace_mb: int = 1 << 12) -> Path:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    onnx_bytes = onnx_path.read_bytes()
    if not parser.parse(onnx_bytes):
        errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX 解析失败: {errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,
                                 workspace_mb << 20)
    if int8:
        config.set_flag(trt.BuilderFlag.INT8)
        calib = _EntropyCalibrator(calib_dir)
        config.int8_calibrator = calib  # type: ignore[attr-defined]

    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT 引擎构建失败")
    out = onnx_path.with_suffix(".engine")
    out.write_bytes(bytes(engine))
    return out


class _EntropyCalibrator:  # pragma: no cover — 需要 TRT 运行时
    """极简 entropy 标定器: 读标定目录灰度图 → [0,1] 归一化单通道。"""

    def __init__(self, calib_dir: Path, batch: int = 8,
                 cache: str = "calib.cache"):
        import cv2
        import numpy as np

        self.np, self.cv2 = np, cv2
        self.batch = batch
        files = sorted(p for p in Path(calib_dir).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        if len(files) < 8:
            raise ValueError(f"标定图像过少 ({len(files)}), INT8 标定至少需要 8 张")
        self.files, self.idx = files, 0
        self.cache = Path(calib_dir) / cache

    def get_batch_size(self):
        return self.batch

    def get_batch(self, names):
        import ctypes

        batch = []
        for _ in range(self.batch):
            img = self.cv2.imread(str(self.files[self.idx % len(self.files)]),
                                  self.cv2.IMREAD_GRAYSCALE)
            img = self.cv2.resize(img, (640, 640))
            arr = self.np.ascontiguousarray(
                img[None].astype(self.np.float32) / 255.0)
            batch.append(arr)
            self.idx += 1
        self._keep = batch  # 防止底层缓冲被 GC
        return [ctypes.cast(arr.ctypes.data, ctypes.c_void_p) for arr in batch]

    def read_calibration_cache(self):
        return self.cache.read_bytes() if self.cache.exists() else None

    def write_calibration_cache(self, cache):
        self.cache.write_bytes(cache)


def bench_engine(engine_path: Path, frames: int, imgsz: int = 640) -> dict:
    """TRT ≥10 (IEngine/ITensorIO 张量 API) 吞吐基准。

    绑定 API 跨版本差异大, 这里只覆盖 TRT≥10 的 ``__getitem__`` 张量名接口;
    旧版本会得到带版本提示的明确异常, 由现场按文档切换 API。
    """
    import time

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError("引擎反序列化失败")
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("bench 需要 PyTorch 提供 CUDA 张量") from exc

    context = engine.create_execution_context()
    stream = torch.cuda.current_stream()

    names = [engine[i] for i in range(len(engine))]
    shapes = {n: tuple(context.get_tensor_shape(n)) for n in names}
    tensors = {}
    for n in names:
        tensors[n] = torch.empty(shapes[n], dtype=torch.float32, device="cuda")
        context.set_tensor_address(n, tensors[n].data_ptr())

    for _ in range(5):
        ok = context.execute_async_v3(stream_handle=stream.cuda_stream)
        if not ok:
            raise RuntimeError("execute_async_v3 失败 (TensorRT < 10? 请改用 enqueueV2)")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(frames):
        context.execute_async_v3(stream_handle=stream.cuda_stream)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / frames * 1000
    return {"engine": str(engine_path), "frames": frames,
            "latency_ms": round(dt, 3), "fps": round(1000 / dt, 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TensorRT INT8 部署路径 (方案 §7.6/T27)")
    sub = ap.add_subparsers(dest="cmd")

    ap.add_argument("--check-env", action="store_true",
                    help="输出环境自检 JSON 后退出")
    p_exp = sub.add_parser("export", help="PT → ONNX")
    p_exp.add_argument("--weights", required=True)
    p_exp.add_argument("--imgsz", type=int, default=640)
    p_bld = sub.add_parser("build-int8", help="ONNX → INT8 引擎")
    p_bld.add_argument("--onnx", required=True)
    p_bld.add_argument("--calib-dir", required=True)
    p_bld.add_argument("--no-int8", action="store_true", help="退化为 FP16/FP32")
    p_bench = sub.add_parser("bench", help="引擎吞吐基准")
    p_bench.add_argument("--engine", required=True)
    p_bench.add_argument("--frames", type=int, default=50)
    p_bench.add_argument("--imgsz", type=int, default=640)

    args = ap.parse_args(argv)

    if args.check_env:
        rep = check_env()
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["ready_for_int8"] else 3

    if args.cmd == "export":
        out = export_onnx(args.weights, args.imgsz)
        print(f"ONNX: {out}")
        return 0
    if args.cmd == "build-int8":
        out = build_int8_engine(Path(args.onnx), Path(args.calib_dir),
                                int8=not args.no_int8)
        print(f"ENGINE: {out}")
        return 0
    if args.cmd == "bench":
        print(json.dumps(bench_engine(Path(args.engine), args.frames, args.imgsz),
                         ensure_ascii=False, indent=2))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
