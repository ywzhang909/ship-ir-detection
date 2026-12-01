"""ROI 舰艇分类器训练/评估入口 (方案 §6.2)。

数据布局 (ImageFolder 约定)::

    <data-root>/
        train/<class_a>/*.png
        train/<class_b>/*.png
        val/<class_a>/*.png ...

真实多类数据 (nor_irship 9 类 / sanya_ir) 需先完成 extract_datasets.py
解包; 解包前可用 ``--synthetic`` 在合成图形上端到端冒烟 (仅验证链路,
指标不代表真实性能)。

标签平滑: 方案「交叉熵 + 标签平滑正则化」→ CrossEntropyLoss(label_smoothing=0.1)。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "yolo-training"))


def _synthetic_dataset(size: int = 64, per_class: int = 24, seed: int = 0):
    """三类合成图形 (横条/竖条/圆斑) — 冒烟链路用。"""
    import numpy as np

    rng = np.random.default_rng(seed)
    classes = ["broadside", "beam", "headon"]
    data = {c: [] for c in classes}
    for ci, c in enumerate(classes):
        for _ in range(per_class):
            img = rng.integers(0, 20, (size, size)).astype("float32")
            if ci == 0:
                img[size // 3:size // 2, 4:-4] += 120
            elif ci == 1:
                img[4:-4, size // 3:size // 2] += 120
            else:
                yy, xx = np.mgrid[0:size, 0:size]
                img[(yy - size // 2) ** 2 + (xx - size // 2) ** 2 < 36] += 160
            data[c].append(img)
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ROI 轻量 CNN 分类器 (方案 §6.2)")
    ap.add_argument("--data-root", default=None,
                    help="ImageFolder 根目录 (含 train/ 与 val/)")
    ap.add_argument("--synthetic", action="store_true",
                    help="无数据时用合成图形冒烟 (指标不代表真实性能)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--img", type=int, default=64, help="训练分辨率 (ROI 标准 224)")
    ap.add_argument("--out", default=str(REPO / "yolo-training" / "data" / "roi_classifier.pt"))
    args = ap.parse_args(argv)

    import numpy as np
    import torch
    import torch.nn as nn

    from enhance_ctrl.roi import build_light_cnn

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.synthetic or not args.data_root:
        data = _synthetic_dataset(seed=1)
        classes = sorted(data)
        print(f"[synthetic] classes={classes} 每类 24 (train=20, val=4) — 仅链路冒烟")
        splits = {"train": {c: data[c][:20] for c in classes},
                  "val": {c: data[c][20:] for c in classes}}
    else:
        root = Path(args.data_root)
        splits = {}
        for split in ("train", "val"):
            d = root / split
            if not d.is_dir():
                print(f"缺少 {d}; 先运行 scripts/extract_datasets.py 或改用 --synthetic",
                      file=sys.stderr)
                return 1
            splits[split] = {p.name: p for p in sorted(d.iterdir()) if p.is_dir()}
        classes = sorted(splits["train"])
        if len(classes) < 2:
            print("类别数 < 2", file=sys.stderr)
            return 1

    def load_split(split: str):
        import cv2

        xs, ys = [], []
        for yi, cls in enumerate(classes):
            if cls not in splits[split]:
                continue
            if args.synthetic or not args.data_root:
                for img in splits[split][cls]:
                    xs.append(cv2.resize(img, (args.img, args.img))[None])
                    ys.append(yi)
            else:
                for p in sorted(splits[split][cls].glob("*.*")):
                    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    if g is None:
                        continue
                    xs.append(cv2.resize(g, (args.img, args.img))[None])
                    ys.append(yi)
        x = torch.from_numpy(np.stack(xs).astype("float32") / 255.0)
        y = torch.tensor(ys)
        return x.to(device), y.to(device)

    x_tr, y_tr = load_split("train")
    x_va, y_va = load_split("val")

    model = build_light_cnn(num_classes=len(classes)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    print(f"device={device} params={n_params} train={len(y_tr)} val={len(y_va)}")
    rng = torch.Generator().manual_seed(0)
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(y_tr), generator=rng)
        tot = 0.0
        for i in range(0, len(y_tr), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            out = model(x_tr[idx])
            loss = loss_fn(out, y_tr[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        with torch.no_grad():
            acc = (model(x_va).argmax(1) == y_va).float().mean().item()
        print(f"epoch {ep:02d} loss={tot / max(1, len(y_tr)):.4f} val_acc={acc:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes,
                "img_size": args.img, "synthetic_smoke": bool(args.synthetic),
                "params": n_params}, out)
    print(f"checkpoint: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
