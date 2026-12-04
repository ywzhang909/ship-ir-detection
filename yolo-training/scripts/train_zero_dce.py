"""Zero-DCE 红外增强训练入口 (方案 §4.4, 无监督)。

数据: 任意红外灰度图目录 (默认 dataset/simple/LWIR); 无需成对标注。
损失: 亮度保持 + 空间恒常(对比度) + 曝光自然度, 见 enhance_ctrl.zero_dce。

用法:
    python scripts/train_zero_dce.py --epochs 10 --img 192
    python scripts/train_zero_dce.py --images ../dataset/simple/SWIR --out data/zero_dce_swir.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "yolo-training"))

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_dataset(images_dir: Path, img_size: int) -> list[np.ndarray]:
    out = []
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        # 中心方形裁剪 → 缩放, 避免非等比拉伸
        h, w = g.shape[:2]
        s = min(h, w)
        g = g[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        out.append(cv2.resize(g, (img_size, img_size), interpolation=cv2.INTER_AREA))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Zero-DCE 无监督训练 (红外)")
    ap.add_argument("--images", default=str(REPO / "dataset" / "simple" / "LWIR"))
    ap.add_argument("--out", default=str(REPO / "yolo-training" / "data" / "zero_dce_ir.pt"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--img", type=int, default=192, help="训练分辨率 (CPU 冒烟用 128)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args(argv)

    import torch

    from enhance_ctrl.zero_dce import build_model, train_one_step

    images = load_dataset(Path(args.images), args.img)
    if not images:
        print(f"未找到训练图像: {args.images}", file=sys.stderr)
        return 1
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Zero-DCE(红外): {len(images)} 图 @ {args.img}px, 参数 {n_params}, "
          f"device={device}, epochs={args.epochs}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        rng.shuffle(images)
        losses = []
        for i in range(0, len(images), args.batch):
            batch = images[i:i + args.batch]
            if len(batch) < 2 and len(images) > 1:
                continue
            losses.append(train_one_step(model, opt, batch,
                                         img_size=args.img, device=device))
        print(f"epoch {ep:02d}/{args.epochs}  loss={np.mean(losses):.5f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "img_size": args.img,
                "trained_on": str(args.images), "params": n_params,
                "seconds": round(time.perf_counter() - t0, 1)}, out)
    print(f"权重: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
