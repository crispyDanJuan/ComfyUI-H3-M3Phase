"""Compute official Richard Zhang LPIPS (Alex & VGG) on full frames and center face/text ROI."""
import json
import os
import glob
import numpy as np
from PIL import Image
import torch
import lpips

OUT_DIR = os.environ.get("M3_OUT_DIR", os.path.dirname(os.path.abspath(__file__)))
FRAMES_DIR = os.path.join(OUT_DIR, "audit_frames")
RESULTS_JSON = os.path.join(OUT_DIR, "audit_results.json")


def load_tensor(path, roi=False):
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    if roi:
        H, W, _ = arr.shape
        arr = arr[H // 4 : (3 * H) // 4, W // 4 : (3 * W) // 4, :]
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    return t


def main():
    # PyTorch >= 2.6 defaults weights_only=True, which breaks lpips 0.1.4 legacy .pth weights
    _orig_load = torch.load
    torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
    loss_alex = lpips.LPIPS(net="alex").eval()

    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    suites = [
        ("part_a_car4_nvfp4", "car4_dense"),
        ("part_b_portrait20_nvfp4", "portrait20_dense"),
    ]
    for suite_key, ref_key in suites:
        ref_dir = os.path.join(FRAMES_DIR, ref_key)
        ref_files = sorted(glob.glob(os.path.join(ref_dir, "f*.png")))
        for entry in data[suite_key]:
            k = entry["key"]
            if k == ref_key:
                entry["lpips_alex_full"] = 0.0
                entry["lpips_alex_roi"] = 0.0
                continue
            tst_dir = os.path.join(FRAMES_DIR, k)
            a_full, a_roi = [], []
            with torch.no_grad():
                for rf in ref_files:
                    tf = os.path.join(tst_dir, os.path.basename(rf))
                    tr_f, tt_f = load_tensor(rf, False), load_tensor(tf, False)
                    a_full.append(loss_alex(tr_f, tt_f).item())
                    tr_r, tt_r = load_tensor(rf, True), load_tensor(tf, True)
                    a_roi.append(loss_alex(tr_r, tt_r).item())
            entry["lpips_alex_full"] = round(float(np.mean(a_full)), 4)
            entry["lpips_alex_roi"] = round(float(np.mean(a_roi)), 4)

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
