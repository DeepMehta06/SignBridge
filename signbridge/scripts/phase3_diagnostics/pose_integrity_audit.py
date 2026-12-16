"""B2/B3: landmark and normalization integrity audit on a stratified sample of raw .pose files.

Per clip it measures: source FPS; per-frame shoulder-scale stability (CV, degenerate frames);
distribution of processed (valid-only) coordinates per modality; FPS-resampling contamination
(points that come out "valid" after linear interpolation although a bracketing raw frame was
undetected and zero-filled) and their coordinate error; wrist jitter under per-frame versus
clip-median scale normalization; and the share of wrist speed lost by factor-2 pooling.
Reads the source read-only; writes only to --out.

Usage:
    python scripts/phase3_diagnostics/pose_integrity_audit.py --manifest <csv> --n 1000 --out <dir>
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

LEFT_SH, RIGHT_SH = 11, 12
WRIST = 0


def _audit(path: str) -> dict:
    from pose_format import Pose

    from backend.phase3.constants import CONFIDENCE_THRESHOLD, TARGET_FPS
    from backend.phase3.data.preprocessor import PosePreprocessor, _resample_fps, load_raw

    with open(path, "rb") as f:
        pose = Pose.read(f.read())
    fps = float(pose.body.fps)
    coords, conf, sl = load_raw(pose)
    t_raw = coords.shape[0]
    r = {"path": path, "fps": fps, "raw_frames": t_raw}

    body, bconf = coords[:, sl["POSE_LANDMARKS"]], conf[:, sl["POSE_LANDMARKS"]]
    sh_ok = (bconf[:, LEFT_SH] >= CONFIDENCE_THRESHOLD) & (bconf[:, RIGHT_SH] >= CONFIDENCE_THRESHOLD)
    sw = np.linalg.norm(body[:, LEFT_SH, :2] - body[:, RIGHT_SH, :2], axis=-1)
    sw3 = np.linalg.norm(body[:, LEFT_SH] - body[:, RIGHT_SH], axis=-1)
    r["shoulder_valid_frac"] = float(sh_ok.mean())
    if sh_ok.any():
        med = float(np.median(sw[sh_ok]))
        r["shoulder_px_median"] = med
        r["shoulder_cv"] = float(np.std(sw[sh_ok]) / max(med, 1e-6))
        r["shoulder_small_frac"] = float(np.mean(sw[sh_ok] < 0.5 * med))
        r["shoulder_z_share"] = float(np.median((sw3[sh_ok] - sw[sh_ok]) / np.maximum(sw3[sh_ok], 1e-6)))

    contaminated, err_px, n_valid_after = 0, [], 0
    if abs(fps - TARGET_FPS) > 1e-6 and t_raw > 1:
        rc, rconf = _resample_fps(coords, conf, fps, TARGET_FPS)
        src_t = np.arange(t_raw) / fps
        dst_t = np.clip(np.arange(rc.shape[0]) / TARGET_FPS, 0, src_t[-1])
        lo = np.clip(np.searchsorted(src_t, dst_t, side="right") - 1, 0, t_raw - 1)
        hi = np.clip(lo + 1, 0, t_raw - 1)
        for comp in ("LEFT_HAND_LANDMARKS", "RIGHT_HAND_LANDMARKS"):
            s = sl[comp]
            raw_ok = conf[:, s] >= CONFIDENCE_THRESHOLD
            new_ok = rconf[:, s] >= CONFIDENCE_THRESHOLD
            mixed = new_ok & ~(raw_ok[lo] & raw_ok[hi])
            n_valid_after += int(new_ok.sum())
            contaminated += int(mixed.sum())
            if mixed.any():
                ref = np.where(raw_ok[lo][..., None], coords[lo][:, s], coords[hi][:, s])
                e = np.linalg.norm(rc[:, s, :2] - ref[..., :2], axis=-1)[mixed]
                err_px.extend(e.tolist())
    r["resample_hand_points_valid"] = n_valid_after
    r["resample_hand_points_contaminated"] = contaminated
    r["resample_contam_err_px_median"] = float(np.median(err_px)) if err_px else None
    r["resample_contam_err_px_max"] = float(np.max(err_px)) if err_px else None
    if err_px and "shoulder_px_median" in r:
        r["resample_contam_err_shoulder_units_median"] = float(np.median(err_px) / r["shoulder_px_median"])

    s = PosePreprocessor().process(pose)
    r["processed_len"] = s.length
    for name, arr, valid in (
        ("body_img", s.body[:, :99], s.body_valid[:, :33]),
        ("body_world", s.body[:, 99:], s.body_valid[:, 33:]),
        ("hands", s.hands, s.hands_valid),
        ("face", s.face, s.face_valid),
    ):
        pts = arr.reshape(arr.shape[0], -1, 3)
        v = valid > 0.5
        xy = pts[..., :2][v]
        z = pts[..., 2][v]
        if xy.size:
            a = np.abs(xy)
            r[f"{name}_absxy_p50"] = float(np.quantile(a, 0.5))
            r[f"{name}_absxy_p99"] = float(np.quantile(a, 0.99))
            r[f"{name}_absxy_max"] = float(a.max())
            r[f"{name}_absz_p99"] = float(np.quantile(np.abs(z), 0.99))
            r[f"{name}_frac_gt5"] = float(np.mean(a > 5))
        r[f"{name}_frame_all_invalid_frac"] = float(np.mean(valid.sum(1) == 0))
        r[f"{name}_nonfinite"] = int((~np.isfinite(arr)).sum())

    hv = s.hands_valid
    for side, off in (("left", 0), ("right", 21)):
        miss = hv[:, off + WRIST] < 0.5
        runs, cur = [], 0
        for m in miss:
            cur = cur + 1 if m else 0
            if not m and cur == 0 and runs and runs[-1] != 0:
                pass
            runs.append(cur)
        r[f"{side}_hand_missing_frac"] = float(miss.mean())
        r[f"{side}_hand_longest_missing_run"] = int(max(runs) if runs else 0)
    r["both_hands_missing_frac"] = float(np.mean((hv[:, WRIST] < 0.5) & (hv[:, 21 + WRIST] < 0.5)))

    if sh_ok.sum() >= 3:
        rc25, rconf25 = (coords, conf) if abs(fps - TARGET_FPS) < 1e-6 else _resample_fps(coords, conf, fps, TARGET_FPS)
        b25, bc25 = rc25[:, sl["POSE_LANDMARKS"]], rconf25[:, sl["POSE_LANDMARKS"]]
        ok = (bc25[:, LEFT_SH] >= CONFIDENCE_THRESHOLD) & (bc25[:, RIGHT_SH] >= CONFIDENCE_THRESHOLD)
        w = rc25[:, sl["RIGHT_HAND_LANDMARKS"]][:, WRIST, :2]
        wok = rconf25[:, sl["RIGHT_HAND_LANDMARKS"]][:, WRIST] >= CONFIDENCE_THRESHOLD
        ctr = (b25[:, LEFT_SH, :2] + b25[:, RIGHT_SH, :2]) / 2
        swf = np.linalg.norm(b25[:, LEFT_SH, :2] - b25[:, RIGHT_SH, :2], axis=-1)
        good = ok & wok
        if good.sum() >= 3:
            med = np.median(swf[ok])
            frame_norm = (w - ctr) / np.maximum(swf, 1e-6)[:, None]
            clip_norm = (w - ctr) / med
            pair = good[1:] & good[:-1]
            if pair.any():
                vf = np.linalg.norm(np.diff(frame_norm, axis=0), axis=-1)[pair]
                vc = np.linalg.norm(np.diff(clip_norm, axis=0), axis=-1)[pair]
                r["wrist_speed_framewise_p50"] = float(np.median(vf))
                r["wrist_speed_framewise_p99"] = float(np.quantile(vf, 0.99))
                r["wrist_speed_clipmedian_p50"] = float(np.median(vc))
                r["wrist_speed_clipmedian_p99"] = float(np.quantile(vc, 0.99))
            n2 = (good.shape[0] // 2) * 2
            g2 = good[:n2].reshape(-1, 2).all(1)
            pooled = clip_norm[:n2].reshape(-1, 2, 2).mean(1)
            gp = g2[1:] & g2[:-1]
            if gp.any() and pair.any():
                path25 = np.linalg.norm(np.diff(clip_norm, axis=0), axis=-1)[pair].sum() / pair.sum()
                path_pooled = np.linalg.norm(np.diff(pooled, axis=0), axis=-1)[gp].sum() / gp.sum() / 2
                r["wrist_path_per_25fps_frame"] = float(path25)
                r["wrist_path_per_25fps_frame_after_pool"] = float(path_pooled)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    man["len_q"] = pd.qcut(man["src_length"], 10, labels=False, duplicates="drop")
    per = max(1, args.n // man["len_q"].nunique())
    sample = man.groupby("len_q", group_keys=False).apply(
        lambda g: g.sample(min(per, len(g)), random_state=args.seed)
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_audit, sample["pose_path"].tolist(), chunksize=4))
    df = pd.DataFrame(rows)
    df.insert(0, "uid", sample["uid"].tolist())
    df.to_csv(out / "per_clip_audit.csv", index=False)

    num = df.select_dtypes("number")
    summary = {
        "n_clips": len(df),
        "sampling": f"stratified by src_length deciles, {per}/decile, seed {args.seed}, from {Path(args.manifest).name}",
        "fps_counts": df["fps"].value_counts().to_dict(),
        "quantiles": {
            c: {str(q): float(num[c].quantile(q)) for q in (0.01, 0.5, 0.95, 0.99, 1.0)}
            for c in num.columns
            if num[c].notna().any()
        },
        "resample_contamination_rate_hands": float(
            df["resample_hand_points_contaminated"].sum() / max(df["resample_hand_points_valid"].sum(), 1)
        ),
        "clips_with_any_contamination": float((df["resample_hand_points_contaminated"] > 0).mean()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "quantiles"}, indent=2))
    keys = [
        "shoulder_cv", "shoulder_small_frac", "shoulder_z_share",
        "resample_contam_err_shoulder_units_median", "hands_absxy_p99", "hands_absxy_max",
        "body_img_absxy_max", "hands_frac_gt5", "face_absz_p99", "hands_absz_p99",
        "both_hands_missing_frac", "right_hand_longest_missing_run",
        "wrist_speed_framewise_p99", "wrist_speed_clipmedian_p99",
        "wrist_path_per_25fps_frame", "wrist_path_per_25fps_frame_after_pool",
    ]
    for k in keys:
        if k in summary["quantiles"]:
            print(k, {q: round(v, 4) for q, v in summary["quantiles"][k].items()})


if __name__ == "__main__":
    main()
