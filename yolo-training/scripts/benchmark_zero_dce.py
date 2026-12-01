"""Zero-DCE 推理延迟基准 (方案 §4.4 预算: <3ms @640×512, GPU)。

无 CUDA 时在 CPU 上如实测量并标注口径 — 预算达标与否以现场 GPU 实测为准。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "yolo-training"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Zero-DCE 延迟基准")
    ap.add_argument("--weights", default=None, help="train_zero_dce 输出; 缺省用随机初始化结构测延迟")
    ap.add_argument("--sizes", default="640x512,1280x720")
    ap.add_argument("--frames", type=int, default=20)
    args = ap.parse_args(argv)

    import numpy as np
    import torch

    from enhance_ctrl.zero_dce import build_model, apply_curves, curve_weights

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device).eval()
    if args.weights and Path(args.weights).exists():
        ckpt = torch.load(args.weights, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
    n_params = sum(p.numel() for p in model.parameters())

    print(f"device={device}  params={n_params}  frames={args.frames}")
    for spec in args.sizes.split(","):
        w, h = (int(v) for v in spec.lower().split("x"))
        x = torch.rand(1, 1, h, w, device=device)
        with torch.no_grad():
            for _ in range(5):
                apply_curves(x, curve_weights(model, x))
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.frames):
                apply_curves(x, curve_weights(model, x))
            if device == "cuda":
                torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / args.frames * 1000
        note = "" if device == "cuda" else "  [CPU 口径, GPU 预算需现场实测]"
        print(f"{w}x{h}: {ms:.2f} ms/帧{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
