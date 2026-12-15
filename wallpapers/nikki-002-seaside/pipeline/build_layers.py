#!/usr/bin/env python3
"""
Build clean, verified multi-layer assets for Nikki 07 (Seaside Peace Sign) from the original 4K JPEG.
Produces:
  - bg_clean.png: original 4K image with AI-inpainted clean sea/beach/sky behind moving elements (bridge, stall, awning, balloons 100% locked)
  - sky_mask.png: precise sky-only mask behind the locked bridge & awning for unidirectional drifting clouds
  - distant_rgba.png: cleanly extracted distant beach figure (feet pinned at sand)
  - nikki_alpha.png: crisp alpha matte for Nikki (head, wink, peace-sign hand, torso, trailing curls)
  - mask_right_curls.png: independent trailing right curls mask behind Nikki's arm
  - mask_fg_balloon.png: locked foreground green balloon tube occluding Nikki's extended left-side arm
  - qa/07_layers_overview.png & qa/07_sky_mask.png & qa/07_bg_clean.png
"""
import os
import cv2
import numpy as np

ROOT = "/Users/rob8080/Pictures/Nikki"
ORIG_PATH = f"{ROOT}/20261214-211707.jpeg"
V3_07 = f"{ROOT}/work/v3/07"
LAYERS_DIR = f"{V3_07}/layers"
ASSETS_DIR = f"{V3_07}/assets"
QA_DIR = f"{V3_07}/qa"

os.makedirs(LAYERS_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)


def poly_mask(h, w, pts, blur=0):
    m = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1.0)
    if blur > 0:
        k = blur * 2 + 1
        m = cv2.GaussianBlur(m, (k, k), blur * 0.45)
    return m


def build_clean_bg(orig):
    h, w = orig.shape[:2]
    bg = orig.copy().astype(np.float32)

    # 1. Patch behind distant figure using Gemini AI-inpainted distant_bg_gemini.png (x: 3200..3840, y: 1200..1968)
    dist_patch = cv2.imread(f"{ASSETS_DIR}/distant_bg_gemini.png").astype(np.float32)
    m_dist = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(m_dist, (3560, 1575), (95, 225), 0, 0, 360, 1.0, -1)
    m_dist = cv2.GaussianBlur(m_dist, (51, 51), 16.0)
    m3 = m_dist[1200:1968, 3200:3840, None]
    bg[1200:1968, 3200:3840] = bg[1200:1968, 3200:3840] * (1.0 - m3) + dist_patch * m3

    # 2. Clean ocean + sandy beach plate behind Nikki's right trailing curls & arm (x: 2350..3374, y: 1136..2160)
    # Sample from clean ocean/beach columns RIGHT NEXT TO the curls (x: 2880..2980 -> crop cols 530..630)
    # so the perspective slope of the shoreline matches 100% seamlessly!
    hair_bg_raw = cv2.imread(f"{ASSETS_DIR}/hair_bg_gemini.png").astype(np.float32)
    ref_crop = bg[1136:2160, 2350:3374]
    clean_strip = ref_crop[:, 640:740, :]  # x in [2990, 3090] (strictly clear of elbow at x=2940!)
    row_ref = np.median(clean_strip, axis=1, keepdims=True)
    ai_row = np.median(hair_bg_raw, axis=1, keepdims=True)
    ai_detail = (hair_bg_raw - ai_row) * 0.12
    horiz_plate = np.repeat(row_ref, hair_bg_raw.shape[1], axis=1)
    hair_bg_final = np.clip(horiz_plate + ai_detail, 0, 255)

    return np.clip(bg, 0, 255).astype(np.uint8), hair_bg_final


def extract_nikki_alpha(orig):
    """Extract crisp alpha matte for Nikki in 07 using GrabCut + color refinement."""
    h, w = orig.shape[:2]
    # Work at half-res for fast, clean GrabCut, then refine edges at full 4K!
    # Check if work/07/alpha.png exists just to compare, or build purely from orig
    hs, ws = h // 2, w // 2
    img_s = cv2.resize(orig, (ws, hs), interpolation=cv2.INTER_AREA)

    # Seed GrabCut mask (0=BG, 1=FG, 2=PR_BG, 3=PR_FG)
    gc_mask = np.full((hs, ws), cv2.GC_BGD, dtype=np.uint8)
    # Probable FG bounding polygon around entire Nikki (head, peace hand, extended left-side arm, dress, right curls)
    pr_fg_pts = np.array([
        (1900, 620), (2550, 620), (2980, 920), (3050, 1650), (3120, 2160),
        (1180, 2160), (1180, 1850), (1620, 1380), (1880, 1150)
    ]) // 2
    cv2.fillPoly(gc_mask, [pr_fg_pts], cv2.GC_PR_FGD)

    # Definite FG core inside face, torso, dress, peace hand, pink curls
    def_fg_pts = [
        [(2080, 760), (2420, 760), (2420, 1140), (2080, 1140)],  # head/face
        [(1940, 1260), (2440, 1260), (2520, 2150), (1760, 2150)],  # torso/dress
        [(2640, 1020), (2820, 1020), (2840, 1240), (2640, 1240)],  # peace glove palm
        [(2460, 1520), (2740, 1520), (2860, 2140), (2460, 2140)],  # right curls core
    ]
    for pts in def_fg_pts:
        cv2.fillPoly(gc_mask, [np.array(pts) // 2], cv2.GC_FGD)

    # Definite BG: left balloon region, sky above headband, bridge right of hand, ocean right of curls
    def_bg_pts = [
        [(0, 0), (1850, 0), (1850, 1350), (0, 1350)],
        [(1850, 0), (3840, 0), (3840, 600), (1850, 600)],
        [(3120, 600), (3840, 600), (3840, 2160), (3120, 2160)],
    ]
    for pts in def_bg_pts:
        cv2.fillPoly(gc_mask, [np.array(pts) // 2], cv2.GC_BGD)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_s, gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
    fg_s = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)

    # Keep only largest connected component (Nikki)
    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats((fg_s > 0.5).astype(np.uint8), connectivity=8)
    if num_lbl > 1:
        best = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        fg_s = (lbls == best).astype(np.float32)

    # Upsample to 4K with gentle edge-preserving guided feather
    alpha = cv2.resize(fg_s, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(alpha, (7, 7), 1.6)
    return np.clip(alpha, 0.0, 1.0)


def extract_sky_mask(orig, nikki_alpha):
    """Build precise sky-only mask behind the locked bridge, awning, and ice-cream stall."""
    h, w = orig.shape[:2]
    b, g, r = cv2.split(orig.astype(np.float32))
    # Sky is bright (b > 175) and blue-white (b >= r - 8, g > 155)
    # Bridge girders & cables are dark blue-grey (r < 135, g < 155, b < 175)
    # Red/white awning has y < 270 and either red (r > b + 20) or dark underside
    sky_bright = np.clip((b - 170.0) / 38.0, 0.0, 1.0) * np.clip((g - 150.0) / 35.0, 0.0, 1.0)
    not_red = np.clip((b - r + 18.0) / 28.0, 0.0, 1.0)
    # Also exclude darker bridge truss shadows where luminance < 165
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    lum_ok = np.clip((luma - 155.0) / 32.0, 0.0, 1.0)

    # Restrict strictly to the right-side open sky zone (east of ice-cream stall, south of awning, north of ocean horizon)
    sky_zone = poly_mask(h, w, [
        (2060, 175), (2620, 185), (3080, 0), (3840, 0),
        (3840, 1345), (2320, 1345), (2180, 620), (2060, 260)
    ], blur=18)

    # Exclude the white ice-cream stall sign on the left of Nikki's head (x < 2190, y > 220)
    stall_excl = poly_mask(h, w, [
        (0, 0), (2075, 0), (2210, 660), (2210, 1360), (0, 1360)
    ], blur=16)

    # Exclude striped awning strictly
    awning_excl = poly_mask(h, w, [
        (1500, 0), (3070, 0), (3040, 110), (2750, 185), (2300, 220), (2050, 240), (1500, 240)
    ], blur=12)

    sky = sky_bright * not_red * lum_ok * sky_zone * (1.0 - stall_excl) * (1.0 - awning_excl) * (1.0 - nikki_alpha)
    sky = cv2.GaussianBlur(sky, (15, 15), 4.0)
    return np.clip(sky, 0.0, 1.0)


def extract_distant_figure(orig, bg_clean):
    """Extract the distant beach figure cleanly via difference against AI-inpainted ocean/beach."""
    h, w = orig.shape[:2]
    x0, y0, x1, y1 = 3450, 1340, 3670, 1800
    roi_orig = orig[y0:y1, x0:x1].astype(np.float32)
    roi_bg = bg_clean[y0:y1, x0:x1].astype(np.float32)
    diff = np.linalg.norm(roi_orig - roi_bg, axis=2)

    # Soft difference alpha centered on the figure
    a = np.clip((diff - 10.0) / 28.0, 0.0, 1.0)
    # Constrain to tight ellipse around figure so stray ocean bokeh differences are 0
    ell = np.zeros_like(a)
    cv2.ellipse(ell, (112, 230), (65, 195), 0, 0, 360, 1.0, -1)
    ell = cv2.GaussianBlur(ell, (31, 31), 10.0)
    a = np.clip(a * ell, 0.0, 1.0)
    a = cv2.GaussianBlur(a, (7, 7), 1.8)
    rgba = np.dstack([orig[y0:y1, x0:x1], np.clip(a * 255.0, 0, 255).astype(np.uint8)])
    return rgba, (x0, y0, x1, y1)


def main():
    orig = cv2.imread(ORIG_PATH)
    h, w = orig.shape[:2]
    print(f"Loaded {ORIG_PATH}: {w}x{h}")

    nikki_alpha = extract_nikki_alpha(orig)
    bg_clean, hair_bg_final = build_clean_bg(orig)

    # Apply hair_bg_final STRICTLY under Nikki's dilated hair/arm silhouette (leaving unoccluded ocean/shoreline 100% original!)
    hair_sil = (nikki_alpha[1136:2160, 2350:3374] > 0.05).astype(np.float32)
    hair_sil = cv2.dilate(hair_sil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
    hair_sil = cv2.GaussianBlur(hair_sil, (31, 31), 10.0)
    # Only below y=1340 (ocean & beach zone)
    y_gate = np.clip((np.arange(1136, 2160, dtype=np.float32) - 1300.0) / 60.0, 0.0, 1.0)[:, None]
    mh3 = (hair_sil * y_gate)[:, :, None]
    bg_clean[1136:2160, 2350:3374] = np.clip(
        bg_clean[1136:2160, 2350:3374].astype(np.float32) * (1.0 - mh3) + hair_bg_final * mh3, 0, 255
    ).astype(np.uint8)

    # Inpaint Nikki's upper head & peace-sign hand area in bg_clean:
    # Behind peace-sign hand (x: 2480..2940, y: 920..1370), sample right beside cuff (x: 2870..2930)
    # and restrict strictly to dilated nikki_alpha so unoccluded bridge underside stays 100% original!
    hand_col = np.median(orig[900:1380, 2875:2940, :].astype(np.float32), axis=1, keepdims=True)
    hand_fill = np.repeat(hand_col, 2960 - 2440, axis=1)
    hm = (nikki_alpha[900:1380, 2440:2960] > 0.08).astype(np.float32)
    hm = cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    hm = cv2.GaussianBlur(hm, (19, 19), 6.0)[:, :, None]
    bg_clean[900:1380, 2440:2960] = np.clip(
        bg_clean[900:1380, 2440:2960].astype(np.float32) * (1.0 - hm) + hand_fill * hm, 0, 255
    ).astype(np.uint8)

    # Behind head/headband (x: 1900..2520, y: 620..1240), use smooth Telea inpaint
    head_zone = poly_mask(h, w, [(1900, 620), (2520, 620), (2520, 1240), (1900, 1240)], blur=0)
    inpaint_mask = ((nikki_alpha > 0.08) & (head_zone > 0.5)).astype(np.uint8) * 255
    inpaint_mask = cv2.dilate(inpaint_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    bg_s = cv2.resize(bg_clean, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    m_s = cv2.resize(inpaint_mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    bg_inp_s = cv2.inpaint(bg_s, m_s, 14, cv2.INPAINT_TELEA)
    bg_inp = cv2.resize(bg_inp_s, (w, h), interpolation=cv2.INTER_CUBIC)
    m_blend = cv2.GaussianBlur((inpaint_mask > 0).astype(np.float32), (25, 25), 8.0)[:, :, None]
    bg_clean = np.clip(bg_clean.astype(np.float32) * (1.0 - m_blend) + bg_inp.astype(np.float32) * m_blend, 0, 255).astype(np.uint8)

    sky_mask = extract_sky_mask(orig, nikki_alpha)
    dist_rgba, dist_box = extract_distant_figure(orig, bg_clean)

    # Right trailing curls mask (behind Nikki's peace-sign arm & waist: x 2400..3100, y 1240..2160)
    r_ch, g_ch = orig[:, :, 2].astype(np.float32), orig[:, :, 1].astype(np.float32)
    is_pink = cv2.GaussianBlur(((r_ch > g_ch + 12) & (r_ch > 130)).astype(np.float32), (9, 9), 2.0)
    arm_dress_excl = poly_mask(h, w, [
        (0, 0), (2420, 0), (2460, 1280), (2660, 1320), (2880, 1460), (2960, 1580),
        (2850, 1650), (2620, 1530), (2480, 1560), (2540, 2160), (0, 2160)
    ], blur=8)
    curls_zone = poly_mask(h, w, [
        (2380, 1250), (3120, 1250), (3120, 2160), (2380, 2160)
    ], blur=10)
    curls_mask = np.clip(curls_zone * (1.0 - arm_dress_excl) * is_pink * nikki_alpha, 0.0, 1.0)

    # Foreground green balloon tube occluding Nikki's extended left-side arm (x 1480..1760, y 1450..1800)
    b_ch = orig[:, :, 0].astype(np.float32)
    is_green_balloon = ((g_ch > r_ch + 20) & (g_ch > b_ch + 45)).astype(np.float32)
    balloon_zone = poly_mask(h, w, [(1250, 1350), (1780, 1520), (1780, 1820), (1250, 1750)], blur=6)
    fg_balloon_mask = cv2.GaussianBlur(np.clip(is_green_balloon * balloon_zone, 0, 1), (9, 9), 2.0)

    # Save all assets
    cv2.imwrite(f"{LAYERS_DIR}/bg_clean.png", bg_clean)
    cv2.imwrite(f"{LAYERS_DIR}/nikki_alpha.png", np.clip(nikki_alpha * 255.0, 0, 255).astype(np.uint8))
    cv2.imwrite(f"{LAYERS_DIR}/sky_mask.png", np.clip(sky_mask * 255.0, 0, 255).astype(np.uint8))
    cv2.imwrite(f"{LAYERS_DIR}/distant_rgba.png", dist_rgba)
    cv2.imwrite(f"{LAYERS_DIR}/mask_curls.png", np.clip(curls_mask * 255.0, 0, 255).astype(np.uint8))
    cv2.imwrite(f"{LAYERS_DIR}/mask_fg_balloon.png", np.clip(fg_balloon_mask * 255.0, 0, 255).astype(np.uint8))

    # Save QA previews
    cv2.imwrite(f"{QA_DIR}/07_bg_clean.png", cv2.resize(bg_clean, (1280, 720)))
    vis_sky = orig.copy().astype(np.float32)
    vis_sky[:, :, 1] = np.clip(vis_sky[:, :, 1] + sky_mask * 120, 0, 255)
    vis_sky[:, :, 2] = np.clip(vis_sky[:, :, 2] + curls_mask * 120, 0, 255)
    vis_sky[:, :, 0] = np.clip(vis_sky[:, :, 0] + fg_balloon_mask * 150, 0, 255)
    cv2.imwrite(f"{QA_DIR}/07_layers_overview.png", cv2.resize(vis_sky.astype(np.uint8), (1280, 720)))
    print("Saved all 07 layer assets and QA previews.")


if __name__ == "__main__":
    main()
