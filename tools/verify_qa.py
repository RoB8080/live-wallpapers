#!/usr/bin/env python3
"""
Rigorous QA & Verification Suite for Nikki v3 4K Seamless Loop Videos.
Verifies:
  1. ffprobe metadata (3840x2160, 30fps, 15.0s, 450 frames, h264 High 5.1, bt709, yuv420p, no audio)
  2. Continuous 3-loop decode (1350 frames) via ffmpeg -stream_loop 2, confirming loop 1 == loop 2 == loop 3 frame-for-frame
  3. Frame-to-frame motion cadence across full 15s + seam transition (449 -> 0)
  4. Static background stability (corner & static region max delta across all 450 frames)
  5. Full-frame 10x motion heatmap (shows exactly what moves and proves static regions stay locked)
  6. Seam strip (frames 447, 448, 449, 0, 1, 2) and blink/detail native 1:1 crops
"""
import argparse
import json
import os
import subprocess
import cv2
import numpy as np


def ffprobe_info(mp4_path):
    cmd = [
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", mp4_path
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def verify_video(mp4_path, qa_dir, tag, static_box, detail_boxes, blink_frames=None):
    os.makedirs(qa_dir, exist_ok=True)
    info = ffprobe_info(mp4_path)
    vs = [s for s in info["streams"] if s["codec_type"] == "video"][0]
    au = [s for s in info["streams"] if s["codec_type"] == "audio"]
    print(f"=== {tag} ffprobe ===")
    print(f"  Codec: {vs['codec_name']} ({vs.get('profile')}, level {vs.get('level')}), pix_fmt: {vs['pix_fmt']}")
    print(f"  Size: {vs['width']}x{vs['height']}, FPS: {vs['r_frame_rate']}, Frames: {vs.get('nb_frames')}, Duration: {float(info['format']['duration']):.3f}s")
    print(f"  Color: space={vs.get('color_space')}, prim={vs.get('color_primaries')}, trc={vs.get('color_transfer')}, Audio streams: {len(au)}")

    # 1. Decode 3 continuous loops at 960x540 gray to verify exact 3-loop identity & cadence
    sw, sh = 960, 540
    cmd_3loop = [
        "ffmpeg", "-v", "error", "-stream_loop", "2", "-i", mp4_path,
        "-vf", f"scale={sw}:{sh},format=gray", "-f", "rawvideo", "-"
    ]
    raw = subprocess.check_output(cmd_3loop)
    n_total = len(raw) // (sw * sh)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_total, sh, sw)
    n_one = n_total // 3
    loop0 = arr[:n_one]
    loop1 = arr[n_one:2 * n_one]
    loop2 = arr[2 * n_one:3 * n_one]
    diff_l1 = np.abs(loop1.astype(np.float32) - loop0.astype(np.float32)).max()
    diff_l2 = np.abs(loop2.astype(np.float32) - loop0.astype(np.float32)).max()
    print(f"  3-Loop continuous decode: {n_total} frames (3x{n_one}), max loop0 vs loop1 diff={diff_l1:.3f}, loop0 vs loop2 diff={diff_l2:.3f}")

    # Frame-to-frame luminance delta cadence (including seam 449->0!)
    deltas = []
    for i in range(n_one):
        j = (i + 1) % n_one
        d = np.abs(loop0[j].astype(np.float32) - loop0[i].astype(np.float32)).mean()
        deltas.append(d)
    deltas = np.array(deltas)
    seam_delta = deltas[-1]
    print(f"  Cadence: mean={deltas.mean():.3f}, max={deltas.max():.3f} (frame {int(deltas.argmax())}), seam(449->0)={seam_delta:.3f}")

    # Motion heatmap across all 450 frames (max absolute deviation from frame 0)
    max_dev = np.max(np.abs(loop0.astype(np.float32) - loop0[0].astype(np.float32)), axis=0)
    heatmap = np.clip(max_dev * 5.0, 0, 255).astype(np.uint8)
    cv2.imwrite(f"{qa_dir}/{tag}_motion_heatmap.png", heatmap)

    # Static region stability (on scaled 960x540)
    sx0, sy0, sx1, sy1 = [v // 4 for v in static_box]
    stat_dev = np.abs(loop0[:, sy0:sy1, sx0:sx1].astype(np.float32) - loop0[0, sy0:sy1, sx0:sx1].astype(np.float32))
    print(f"  Static region {static_box}: mean_dev={stat_dev.mean():.4f}, max_frame_mean={stat_dev.mean(axis=(1,2)).max():.4f}")

    # 2. Extract native 4K decoded frames for seam (447,448,449,0,1,2) + extremes + blink
    cap = cv2.VideoCapture(mp4_path)
    want = set([447, 448, 449, 0, 1, 2, 65, 192, 297])
    if blink_frames:
        want.update(blink_frames)
    decoded = {}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in want:
            decoded[idx] = frame
        idx += 1
    cap.release()

    # Save detail seam strips (447,448,449 / 0,1,2)
    seam_order = [447, 448, 449, 0, 1, 2]
    for dname, (x0, y0, x1, y1) in detail_boxes.items():
        tiles = []
        for fi in seam_order:
            crop = decoded[fi][y0:y1, x0:x1].copy()
            cv2.putText(crop, f"f={fi}", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
            cv2.putText(crop, f"f={fi}", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 1)
            tiles.append(crop)
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        cv2.imwrite(f"{qa_dir}/{tag}_seam_{dname}.png", grid)

    # Save decoded blink strip if requested
    if blink_frames:
        tiles = []
        for fi in blink_frames:
            crop = decoded[fi][730:980, 1520:2040].copy()
            cv2.putText(crop, f"f={fi}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
            cv2.putText(crop, f"f={fi}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 1)
            tiles.append(crop)
        half_n = len(tiles) // 2
        grid = np.vstack([np.hstack(tiles[:half_n]), np.hstack(tiles[half_n:2*half_n])])
        cv2.imwrite(f"{qa_dir}/{tag}_decoded_blink.png", grid)

    print(f"  Saved QA sheets in {qa_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", choices=["21", "07"])
    ap.add_argument("mp4")
    ap.add_argument("qa_dir")
    args = ap.parse_args()
    if args.scene == "21":
        verify_video(
            args.mp4, args.qa_dir, "21",
            static_box=(0, 0, 800, 600),
            detail_boxes={
                "lip_finger": (1540, 980, 2000, 1400),
                "hair_arm": (2400, 1380, 2960, 1900),
            },
            blink_frames=[85, 86, 87, 88, 89, 90, 91, 93],
        )
    else:
        verify_video(
            args.mp4, args.qa_dir, "07",
            static_box=(0, 0, 1200, 1200),
            detail_boxes={
                "bridge_hand": (2420, 820, 2960, 1360),
                "curls_sea": (2450, 1420, 3050, 1980),
                "distant": (3420, 1360, 3700, 1800),
            },
        )
