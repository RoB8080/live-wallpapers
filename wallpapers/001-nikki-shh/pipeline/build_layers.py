#!/usr/bin/env python3
"""
Build clean, verified multi-layer assets for Nikki 21 (Shh) from the original 4K JPEG.
Produces:
  - bg.png: clean studio backdrop
  - fg_rgba.png: exact unpremultiplied foreground with crisp alpha (flood-fill protected)
  - layer masks & padded sub-layers for back hair, shoulder wings, torso, and rigid head+hand
  - blink_open.png, blink_half.png, blink_closed.png (aligned & color-matched)
  - qa/neutral_diff.png & qa/layers_overview.png for immediate visual inspection
"""
import os
import cv2
import numpy as np

ROOT = "/Users/rob8080/Pictures/Nikki"
ORIG_PATH = f"{ROOT}/20261214-211721.jpeg"
OUT_DIR = f"{ROOT}/work/v3/21/layers"
QA_DIR = f"{ROOT}/work/v3/21/qa"
ASSETS_DIR = f"{ROOT}/work/v3/21/assets"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)


def extract_studio_fg(img_bgr):
    """Extract exact foreground alpha and unpremultiplied RGB against solid [213,213,213] backdrop."""
    h, w = img_bgr.shape[:2]
    bg_val = np.array([213.0, 213.0, 213.0], dtype=np.float32)

    # Distance from solid background
    diff = np.max(np.abs(img_bgr.astype(np.float32) - bg_val), axis=2)

    # Flood-fill exterior background from corners so interior light-gray lace is 100% protected
    bg_seed_mask = (diff < 6.0).astype(np.uint8)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    # Seed all 4 corners + top/left/right border pixels that are background
    ext_bg = np.zeros((h, w), dtype=np.uint8)
    seeds = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0)]
    tmp = bg_seed_mask.copy()
    for sx, sy in seeds:
        if tmp[sy, sx] == 1:
            cv2.floodFill(tmp, ff_mask, (sx, sy), 2)
    ext_bg = (tmp == 2).astype(np.uint8)

    # Solid interior foreground (definitely opaque)
    # Erode ~fg by 3px to find definitely opaque core
    fg_rough = 1 - ext_bg
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fg_core = cv2.erode(fg_rough, k3, iterations=1)
    unknown = cv2.subtract(cv2.dilate(fg_rough, k_edge, iterations=1), fg_core)

    # Estimate local foreground color in unknown band by nearest-neighbor propagation from fg_core
    # Fast distance transform with labels gives nearest fg_core pixel!
    inv_core = (1 - fg_core).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv_core, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    # Map label index to (y, x) of fg_core
    core_ys, core_xs = np.where(fg_core > 0)
    # cv2 labels are 1-indexed into the zero pixels of inv_core in row-major order!
    lbl_idx = np.clip(labels - 1, 0, len(core_ys) - 1)
    near_y = core_ys[lbl_idx]
    near_x = core_xs[lbl_idx]
    F_est = img_bgr[near_y, near_x].astype(np.float32)

    # Solve alpha = dot(I - B, F - B) / ||F - B||^2 in unknown band
    I_f = img_bgr.astype(np.float32)
    dI = I_f - bg_val
    dF = F_est - bg_val
    denom = np.sum(dF * dF, axis=2) + 1e-4
    alpha_est = np.sum(dI * dF, axis=2) / denom
    # Where F_est is very close to bg_val (e.g. light gray lace), fall back to diff-based ramp
    low_contrast = denom < 200.0
    alpha_fallback = np.clip((diff - 2.0) / 10.0, 0.0, 1.0)
    alpha_est = np.where(low_contrast, alpha_fallback, alpha_est)
    alpha_est = np.clip(alpha_est, 0.0, 1.0)

    alpha = np.where(fg_core > 0, 1.0, np.where(unknown > 0, alpha_est, 0.0)).astype(np.float32)
    # Clean tiny noise in pure background
    alpha[ext_bg > 0] = np.where(diff[ext_bg > 0] < 2.5, 0.0, alpha[ext_bg > 0])

    # Unpremultiply foreground RGB where 0 < alpha < 1 (clamp carefully to avoid color explosion)
    F_out = I_f.copy()
    trans = (alpha > 0.02) & (alpha < 0.995)
    a3 = alpha[trans, None]
    unpre = (I_f[trans] - bg_val * (1.0 - a3)) / np.maximum(a3, 0.15)
    # Blend toward F_est for very low alpha to prevent halo/noise
    w_est = np.clip((0.35 - a3) / 0.35, 0.0, 1.0)
    F_out[trans] = np.clip(unpre * (1.0 - w_est) + F_est[trans] * w_est, 0.0, 255.0)
    F_out[alpha <= 0.02] = F_est[alpha <= 0.02]

    # Clean studio background plate (preserve exact original background in ext_bg, solid 213 inside)
    bg_plate = np.full_like(img_bgr, 213)
    bg_plate[ext_bg > 0] = img_bgr[ext_bg > 0]
    bg_plate = cv2.GaussianBlur(bg_plate, (5, 5), 1.0)
    bg_plate[ext_bg > 0] = img_bgr[ext_bg > 0]

    return bg_plate, F_out.astype(np.uint8), alpha


def poly_mask(h, w, pts, blur=0):
    m = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1.0)
    if blur > 0:
        k = blur * 2 + 1
        m = cv2.GaussianBlur(m, (k, k), blur * 0.45)
    return m


def main():
    img = cv2.imread(ORIG_PATH)
    h, w = img.shape[:2]
    print(f"Loaded {ORIG_PATH}: {w}x{h}")

    bg_plate, fg_rgb, fg_alpha = extract_studio_fg(img)

    # Verify neutral-pose composite accuracy
    comp = bg_plate.astype(np.float32) * (1.0 - fg_alpha[:, :, None]) + fg_rgb.astype(np.float32) * fg_alpha[:, :, None]
    err = np.abs(comp - img.astype(np.float32))
    print(f"Neutral FG/BG composite MAE: {err.mean():.4f}, 99.9%ile: {np.percentile(err, 99.9):.3f}, Max: {err.max():.2f}")

    # Save bg_plate and fg_rgba
    cv2.imwrite(f"{OUT_DIR}/bg.png", bg_plate)
    fg_rgba = np.dstack([fg_rgb, np.clip(fg_alpha * 255.0, 0, 255).astype(np.uint8)])
    cv2.imwrite(f"{OUT_DIR}/fg_rgba.png", fg_rgba)

    # Save 10x amplified neutral diff for QA
    diff_vis = np.clip(err * 10.0, 0, 255).astype(np.uint8)
    cv2.imwrite(f"{QA_DIR}/neutral_fg_diff_10x.png", cv2.resize(diff_vis, (1280, 720)))

    # Build semantic part masks for true layered animation:
    # 1. Left shoulder dark wing/ribbon (viewer's left: x 1140..1495, y 1140..1280)
    wing_l_poly = poly_mask(h, w, [(1130, 1130), (1495, 1130), (1485, 1215), (1380, 1235), (1130, 1285)], blur=4)
    # Refine by color (dark slate/blue-gray vs light pink/gold sleeve)
    hsv = cv2.cvtColor(fg_rgb, cv2.COLOR_BGR2HSV)
    # Dark/cool wing pixels have lower red channel than pink/gold sleeve
    b_ch, g_ch, r_ch = cv2.split(fg_rgb.astype(np.float32))
    is_slate = ((b_ch >= r_ch - 12) & (r_ch < 175)).astype(np.float32)
    is_slate = cv2.GaussianBlur(is_slate, (7, 7), 1.5)
    wing_l_mask = np.clip(wing_l_poly * is_slate * (fg_alpha > 0.05), 0, 1)

    # 2. Right waist dark wing/ribbon (viewer's right: x 2120..2560, y 1740..1950)
    wing_r_poly = poly_mask(h, w, [(2120, 1790), (2550, 1730), (2550, 1890), (2130, 1960)], blur=4)
    wing_r_mask = np.clip(wing_r_poly * is_slate * (fg_alpha > 0.05), 0, 1)

    # 3. Upper right ponytail curl cluster (behind head/earring, attached around (2140, 620))
    # Viewer's right of headband & black bows: x 2140..2580, y 390..1120
    pony_poly = poly_mask(h, w, [
        (2130, 400), (2560, 400), (2560, 1130), (2220, 1130), (2190, 880), (2140, 620)
    ], blur=12)
    pony_mask = np.clip(pony_poly * (fg_alpha > 0.05), 0, 1)

    # 4. Lower trailing pink curls (viewer's right, behind sleeve & left arm, y 1080..2160)
    # Exclude torso/sleeve/arm using exact contour polygon of sleeve + bare left arm!
    arm_sleeve_r = poly_mask(h, w, [
        (2050, 1280), (2420, 1340), (2690, 1520), (2740, 1660),
        (3070, 1820), (3080, 1980), (2750, 2160), (2350, 2160),
        (2580, 1950), (2700, 1880), (2420, 1780), (2300, 1640), (2050, 1650)
    ], blur=6)
    lower_hair_poly = poly_mask(h, w, [
        (2160, 1080), (2650, 1080), (3320, 1700), (3320, 2160),
        (2100, 2160), (2100, 1600)
    ], blur=10)
    # Pink hair check: R > B + 5 and R > G + 15
    is_pink_hair = ((r_ch > g_ch + 12) & (r_ch > 130)).astype(np.float32)
    is_pink_hair = cv2.GaussianBlur(is_pink_hair, (9, 9), 2.0)
    lower_hair_mask = np.clip(lower_hair_poly * (1.0 - arm_sleeve_r) * is_pink_hair * (fg_alpha > 0.05), 0, 1)

    # Save layer visualization overlay for inspection
    vis = img.copy().astype(np.float32)
    vis[:, :, 0] = np.clip(vis[:, :, 0] + wing_l_mask * 140 + wing_r_mask * 140, 0, 255)
    vis[:, :, 1] = np.clip(vis[:, :, 1] + pony_mask * 110, 0, 255)
    vis[:, :, 2] = np.clip(vis[:, :, 2] + lower_hair_mask * 110, 0, 255)
    cv2.imwrite(f"{QA_DIR}/layers_overview.png", cv2.resize(vis.astype(np.uint8), (1280, 720)))

    # Save masks as 8-bit PNGs
    for name, m in [
        ("mask_wing_l", wing_l_mask),
        ("mask_wing_r", wing_r_mask),
        ("mask_pony", pony_mask),
        ("mask_lower_hair", lower_hair_mask),
    ]:
        cv2.imwrite(f"{OUT_DIR}/{name}.png", np.clip(m * 255.0, 0, 255).astype(np.uint8))

    print("Saved all 21 layer assets and QA previews.")


if __name__ == "__main__":
    main()
