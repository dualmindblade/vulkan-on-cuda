"""Reject the wrong adapters, blank output, incomplete frames and visible rendering regressions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read(directory, name, renderer):
    info = json.loads((directory / "adapter.json").read_text())
    if info["backend_type"] != "Vulkan" or renderer not in info["device"].lower():
        raise ValueError(f"{directory} is missing the expected Vulkan adapter {renderer}")
    with Image.open(directory / name) as image:
        if image.mode != "RGBA" or image.size != (960, 540):
            raise ValueError(f"{name} must be 960 by 540 RGBA")
        a = np.array(image, dtype=np.int16)
    if a[:, :, 3].min() != 255 or np.ptp(a[:, :, :3]) < 100:
        raise ValueError("Incomplete frame")
    if name == "color.png":
        # A bright sun, a dark bank, and a brighter reflection in the lake.
        if (a[230, 550, 0] < 235 or a[230, 550, 1] < 200 or
                a[519, 21, :3].max() > 40 or a[420:455, 510:570, 0].mean() < 130):
            raise ValueError("Missing or misplaced landscape features")
    elif not (a[20, 20, 0] < 35 and a[517, 10, 0] > 232 and a[231, 548, 0] in (61, 62)):
        raise ValueError("Invalid material plane")
    return a[:, :, :3]


def compare(cpu, cuda, layers=False):
    results = {}
    for name in (["color.png", "material.png"] if layers else ["color.png"]):
        reference = read(cpu, name, "llvmpipe")
        actual = read(cuda, name, "cudavk")
        delta = np.abs(reference - actual)
        peak = delta.max(axis=2)
        tile = max(delta[y:y+16, x:x+16].mean()
                   for y in range(0, 540, 16) for x in range(0, 960, 16))
        mean, fraction = float(delta.mean()), float((peak > 4).mean())
        results[name] = dict(differing_pixels=int(np.count_nonzero(peak)),
                             mean_abs_rgb=mean, max_channel=int(peak.max()),
                             fraction_over_4=fraction, worst_tile_mean=float(tile),
                             passed=bool(mean <= 0.25 and fraction <= 0.001 and tile <= 3.0),
                             sha256={k: hashlib.sha256((p/name).read_bytes()).hexdigest()
                                     for k, p in (("cpu", cpu), ("cuda", cuda))})
    return {"passed": all(item["passed"] for item in results.values()), "frames": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cpu", type=Path)
    cli.add_argument("cuda", type=Path)
    cli.add_argument("--layers", action="store_true")
    args = cli.parse_args()
    verdict = compare(args.cpu, args.cuda, args.layers)
    print(json.dumps(verdict, indent=2))
    raise SystemExit(0 if verdict["passed"] else 1)
