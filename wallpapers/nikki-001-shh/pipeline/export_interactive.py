#!/usr/bin/env python3
"""
Export Live2D-style interactive 2.5D layered PNG assets & metadata JSON for Nikki 21 (Shh)
to /Users/rob8080/Pictures/Nikki/final/Nikki-21-Interactive/assets/

Also renders a 5-direction gaze QA sheet (Center, Left, Right, Up, Down) to verify
iris extraction, sclera cleanliness, and eyelid clipping at 1:1 resolution.
"""
import json
import os
import cv2
import numpy as np

ROOT = "/Users/rob8080/Pictures/Nikki"
V3_21 = f"{ROOT}/work/v3/21"
LAYERS_DIR = f"{V3_21}/layers"
ASSETS_DIR = f"{V3_21}/assets"
CROPS_DIR = f"{V3_21}/crops"
QA_DIR = f"{V3_21}/qa"
SCLERA_RAW = "/Users/rob8080/.gemini/antigravity-cli/brain/c62ab5f6-97ba-4b76-90b7-e2125a2d946e/face_sclera_base_1797264254966.jpg"
TORSO_INP_RAW = "/Users/rob8080/.gemini/antigravity-cli/brain/c62ab5f6-97ba-4b76-90b7-e2125a2d946e/torso_neck_1024_clean_1797265418325.jpg"
BACKHAIR_INP = f"{ASSETS_DIR}/back_hair_inpainted.png"

TORSO_X0, TORSO_Y0 = 1250, 980
BHAIR_X0, BHAIR_Y0 = 1850, 450

OUT_ROOT = f"{ROOT}/final/Nikki-21-Interactive"
OUT_ASSETS = f"{OUT_ROOT}/assets"
os.makedirs(OUT_ASSETS, exist_ok=True)

W, H = 3840, 2160
SCALE = 0.75  # 2880x1620 crisp Retina canvas (lightweight & 60fps in Muro WebView)
FACE_X0, FACE_Y0 = 1350, 420
FACE_SIZE = 1024


def poly_mask(h, w, pts, blur=0):
    m = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1.0)
    if blur > 0:
        k = blur * 2 + 1
        m = cv2.GaussianBlur(m, (k, k), blur * 0.45)
    return m


def pad_rgb_inward(rgb, alpha, pad_px=24):
    mask_u8 = (alpha > 0.25).astype(np.uint8)
    inv = (1 - mask_u8).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(mask_u8 > 0)
    if len(ys) == 0:
        return rgb
    idx = np.clip(labels - 1, 0, len(ys) - 1)
    rgb_pad = rgb[ys[idx], xs[idx]]
    return np.where(mask_u8[:, :, None] > 0, rgb, rgb_pad)


def align_sclera(sclera_raw_bgr, face_open_bgr):
    h, w = face_open_bgr.shape[:2]
    src = cv2.resize(sclera_raw_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
    mask = np.ones((h, w), dtype=np.uint8) * 255
    mask[360:550, 180:410] = 0
    mask[300:490, 450:680] = 0
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    cc, warp = cv2.findTransformECC(
        cv2.cvtColor(face_open_bgr, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(src, cv2.COLOR_BGR2GRAY),
        warp, cv2.MOTION_AFFINE, criteria, inputMask=mask
    )
    print(f"Sclera ECC cc: {cc:.6f}")
    aligned = cv2.warpAffine(src, warp, (w, h), flags=cv2.INTER_LANCZOS4 + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return aligned


def save_cropped_rgba(name, rgb, alpha, scale=SCALE, pad=8):
    ys, xs = np.where(alpha > 0.01)
    y0, y1 = max(0, int(ys.min()) - pad), min(rgb.shape[0], int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(rgb.shape[1], int(xs.max()) + pad)
    sub_rgb = rgb[y0:y1, x0:x1]
    sub_a = np.clip(alpha[y0:y1, x0:x1] * 255.0, 0, 255).astype(np.uint8)
    rgba = np.dstack([sub_rgb.astype(np.uint8), sub_a])
    nw, nh = max(1, int(round((x1 - x0) * scale))), max(1, int(round((y1 - y0) * scale)))
    rgba_s = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{OUT_ASSETS}/{name}.png", rgba_s, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    return {"file": f"assets/{name}.png", "x": x0 * scale, "y": y0 * scale, "w": nw, "h": nh}


def main():
    fg_rgba = cv2.imread(f"{LAYERS_DIR}/fg_rgba.png", cv2.IMREAD_UNCHANGED)
    fg_rgb = fg_rgba[:, :, :3].astype(np.float32)
    fg_alpha = fg_rgba[:, :, 3].astype(np.float32) / 255.0

    # --- 1. Eye Tracking Assets (Sclera, Irises, Eye Sockets, Blink Overlays) ---
    face_open = cv2.imread(f"{CROPS_DIR}/face_1024.png")
    face_half = cv2.imread(f"{ASSETS_DIR}/face_half_gemini.png")
    face_closed = cv2.imread(f"{ASSETS_DIR}/face_closed_gemini.png")
    sclera_raw = cv2.imread(SCLERA_RAW)
    face_sclera = align_sclera(sclera_raw, face_open)

    # Exact eye socket opening polygons in 1024x1024 face coords (measured from eye_grid_1024.png)
    sock_l_pts = [(261, 494), (266, 466), (286, 444), (316, 434), (344, 438), (355, 454), (348, 476), (324, 493), (288, 501)]
    sock_r_pts = [(496, 428), (508, 404), (534, 384), (568, 376), (602, 382), (620, 400), (604, 423), (568, 438), (524, 442)]

    sock_l_mask = poly_mask(FACE_SIZE, FACE_SIZE, sock_l_pts, blur=3)
    sock_r_mask = poly_mask(FACE_SIZE, FACE_SIZE, sock_r_pts, blur=3)
    sock_mask = np.clip(sock_l_mask + sock_r_mask, 0.0, 1.0)

    # Clean solid elliptical iris alpha (preserves bright white catchlights on the iris rim without notches!)
    ell_l = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    cv2.ellipse(ell_l, (315, 466), (40, 35), -14, 0, 360, 1.0, -1)
    ell_l = cv2.GaussianBlur(ell_l, (7, 7), 1.8)
    ell_r = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    cv2.ellipse(ell_r, (565, 405), (43, 38), -14, 0, 360, 1.0, -1)
    ell_r = cv2.GaussianBlur(ell_r, (7, 7), 1.8)

    iris_l_a = np.clip(ell_l * sock_l_mask, 0.0, 1.0)
    iris_r_a = np.clip(ell_r * sock_r_mask, 0.0, 1.0)

    # Replace eye interior of face_open with clean sclera so head_hand has clean white eyeballs!
    face_with_sclera = np.clip(
        face_open.astype(np.float32) * (1.0 - sock_mask[:, :, None])
        + face_sclera.astype(np.float32) * sock_mask[:, :, None],
        0, 255
    )

    # --- QA TEST: Render 5 gaze directions (Center, Left, Right, Up, Down) at 1:1 ---
    def render_gaze_test(gx, gy):
        out = face_with_sclera.copy()
        for ia, sm in [(iris_l_a, sock_l_mask), (iris_r_a, sock_r_mask)]:
            M = np.float32([[1, 0, gx], [0, 1, gy]])
            sh_rgb = cv2.warpAffine(face_open.astype(np.float32), M, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_CUBIC)
            sh_a = cv2.warpAffine(ia, M, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_LINEAR) * sm
            out = out * (1.0 - sh_a[:, :, None]) + sh_rgb * sh_a[:, :, None]
        return np.clip(out, 0, 255).astype(np.uint8)[340:530, 210:660]

    gaze_tiles = [
        render_gaze_test(0, 0),
        render_gaze_test(-12, 0),
        render_gaze_test(12, 0),
        render_gaze_test(0, -5),
        render_gaze_test(0, 4),
    ]
    labels = ["Center", "Look Left", "Look Right", "Look Up", "Look Down"]
    for tile, lbl in zip(gaze_tiles, labels):
        cv2.putText(tile, lbl, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3)
        cv2.putText(tile, lbl, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
    cv2.imwrite(f"{QA_DIR}/gaze_5dir_test.png", np.vstack(gaze_tiles))
    print("Saved gaze_5dir_test.png")

    # Export iris PNGs (cropped tight, scaled to canvas scale, with center offset in full 4K -> scaled canvas coords)
    meta = {
        "canvas": {"w": int(W * SCALE), "h": int(H * SCALE), "scale": SCALE},
        "pivots": {
            "head": [1865 * SCALE, 1265 * SCALE],
            "pony": [2140 * SCALE, 620 * SCALE],
            "lower_hair": [2260 * SCALE, 1140 * SCALE],
            "wing_l": [1470 * SCALE, 1190 * SCALE],
            "wing_r": [2150 * SCALE, 1860 * SCALE],
        },
        "sockets": {
            "left": [[(FACE_X0 + px) * SCALE, (FACE_Y0 + py) * SCALE] for px, py in sock_l_pts],
            "right": [[(FACE_X0 + px) * SCALE, (FACE_Y0 + py) * SCALE] for px, py in sock_r_pts],
        },
        "layers": {},
    }

    # Put irises on full 4K coords? Easier: save cropped in face_1024 coords and add FACE_X0/FACE_Y0!
    def save_face_sub(name, rgb1024, a1024):
        ys, xs = np.where(a1024 > 0.01)
        y0, y1 = max(0, int(ys.min()) - 4), min(FACE_SIZE, int(ys.max()) + 4)
        x0, x1 = max(0, int(xs.min()) - 4), min(FACE_SIZE, int(xs.max()) + 4)
        rgba = np.dstack([rgb1024[y0:y1, x0:x1].astype(np.uint8), np.clip(a1024[y0:y1, x0:x1] * 255.0, 0, 255).astype(np.uint8)])
        nw, nh = max(1, int(round((x1 - x0) * SCALE))), max(1, int(round((y1 - y0) * SCALE)))
        cv2.imwrite(f"{OUT_ASSETS}/{name}.png", cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA))
        return {"file": f"assets/{name}.png", "x": (FACE_X0 + x0) * SCALE, "y": (FACE_Y0 + y0) * SCALE, "w": nw, "h": nh}

    meta["layers"]["iris_l"] = save_face_sub("iris_l", face_open, iris_l_a)
    meta["layers"]["iris_r"] = save_face_sub("iris_r", face_open, iris_r_a)

    # Blink overlays (feathered eye region only!)
    eye_blink_mask = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    cv2.ellipse(eye_blink_mask, (295, 455), (90, 56), -14, 0, 360, 1.0, -1)
    cv2.ellipse(eye_blink_mask, (555, 400), (94, 56), -14, 0, 360, 1.0, -1)
    eye_blink_mask = cv2.GaussianBlur(eye_blink_mask, (27, 27), 9.0)
    meta["layers"]["blink_half"] = save_face_sub("blink_half", face_half, eye_blink_mask)
    meta["layers"]["blink_closed"] = save_face_sub("blink_closed", face_closed, eye_blink_mask)

    # --- 2. Export Body / Head+Hand / Back Hair / Wings (ZERO white seams!) ---
    def harden_ext(mask_raw, excl=None):
        core = (mask_raw > 0.25).astype(np.uint8)
        dil = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))).astype(np.float32)
        out = np.maximum(mask_raw, dil)
        if excl is not None:
            out = out * (1.0 - excl)
        return np.clip(out, 0.0, 1.0)

    sleeve_l_excl = poly_mask(H, W, [(1180, 1290), (1310, 1245), (1395, 1235), (1440, 1225), (1495, 1190), (1560, 1140), (1600, 1400), (1180, 1400)], blur=4)
    m_wl = harden_ext(cv2.imread(f"{LAYERS_DIR}/mask_wing_l.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0, sleeve_l_excl)
    waist_r_excl = poly_mask(H, W, [(1900, 1650), (2180, 1650), (2180, 2000), (1900, 2000)], blur=4)
    m_wr = harden_ext(cv2.imread(f"{LAYERS_DIR}/mask_wing_r.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0, waist_r_excl)

    # Strictly protect entire head, black bow, heart earring (x<=2225, y<=1100), and front collar side-lock!
    head_excl = poly_mask(H, W, [
        (1300, 200), (2215, 200), (2245, 720), (2250, 1140), (2235, 1280), (1300, 1280)
    ], blur=10)
    m_pony = harden_ext(cv2.imread(f"{LAYERS_DIR}/mask_pony.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0, head_excl)

    r_ch, g_ch = fg_rgb[:, :, 2], fg_rgb[:, :, 1]
    is_pink = cv2.GaussianBlur(((r_ch > g_ch + 12) & (r_ch > 130)).astype(np.float32), (9, 9), 2.0)
    body_excl = poly_mask(H, W, [
        (0, 1240), (2280, 1240), (2440, 1340), (2710, 1520), (2750, 1660),
        (3090, 1820), (3100, 1990), (2760, 2160), (0, 2160)
    ], blur=8)
    # lower_hair strictly right of heart earring & front side-lock (x >= 2250)!
    lower_poly = poly_mask(H, W, [
        (2250, 1080), (2680, 1080), (3360, 1700), (3360, 2160), (2240, 2160)
    ], blur=10)
    m_lhair = harden_ext(
        np.clip(lower_poly * (1.0 - body_excl) * (1.0 - head_excl) * is_pink * (fg_alpha > 0.05), 0.0, 1.0),
        np.clip(body_excl + head_excl + m_wr, 0.0, 1.0)
    )

    # --- 1.5 Load & ECC-align AI-inpainted occluded torso/neck and back-hair bases ---
    torso_ref = cv2.imread(f"{CROPS_DIR}/torso_neck_1024.png")
    torso_src = cv2.resize(cv2.imread(TORSO_INP_RAW), (1024, 1024), interpolation=cv2.INTER_LANCZOS4)
    t_mask = np.zeros((1024, 1024), dtype=np.uint8)
    t_mask[620:, :] = 255   # lower bow/dress
    t_mask[220:650, :180] = 255  # left puff sleeve
    t_warp = np.eye(2, 3, dtype=np.float32)
    t_cc, t_warp = cv2.findTransformECC(
        cv2.cvtColor(torso_ref, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(torso_src, cv2.COLOR_BGR2GRAY),
        t_warp, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), inputMask=t_mask
    )
    print(f"Torso inpaint ECC cc: {t_cc:.6f}")
    torso_inp_aligned = cv2.warpAffine(torso_src, t_warp, (1024, 1024), flags=cv2.INTER_LANCZOS4 + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    cv2.imwrite(f"{ASSETS_DIR}/torso_neck_inpainted.png", torso_inp_aligned.astype(np.uint8))

    bhair_inp_aligned = cv2.imread(BACKHAIR_INP).astype(np.float32)

    # Build full-frame RGB canvases with AI-inpainted occluded regions seamlessly patched!
    fg_rgb_torso_inp = fg_rgb.copy()
    # Patch torso_inp strictly inside the occluded neck/collar/glove zone (y: 980..1720, x: 1320..2160)
    occ_glove_zone = poly_mask(H, W, [
        (1320, 1020), (2180, 1020), (2180, 1480), (1980, 1660), (1380, 1660), (1320, 1340)
    ], blur=22)
    oz = occ_glove_zone[TORSO_Y0:TORSO_Y0 + 1024, TORSO_X0:TORSO_X0 + 1024, None]
    fg_rgb_torso_inp[TORSO_Y0:TORSO_Y0 + 1024, TORSO_X0:TORSO_X0 + 1024] = (
        fg_rgb_torso_inp[TORSO_Y0:TORSO_Y0 + 1024, TORSO_X0:TORSO_X0 + 1024] * (1.0 - oz) + torso_inp_aligned * oz
    )

    fg_rgb_bhair_inp = fg_rgb.copy()
    # Patch back_hair_inp behind head, black bow, heart earring & upper collar (x: 1900..2360, y: 470..1440)
    occ_bhair_zone = poly_mask(H, W, [
        (1900, 470), (2350, 470), (2360, 1440), (1900, 1440)
    ], blur=22)
    ob = occ_bhair_zone[BHAIR_Y0:BHAIR_Y0 + 1024, BHAIR_X0:BHAIR_X0 + 1024, None]
    fg_rgb_bhair_inp[BHAIR_Y0:BHAIR_Y0 + 1024, BHAIR_X0:BHAIR_X0 + 1024] = (
        fg_rgb_bhair_inp[BHAIR_Y0:BHAIR_Y0 + 1024, BHAIR_X0:BHAIR_X0 + 1024] * (1.0 - ob) + bhair_inp_aligned * ob
    )

    # Back layers with AI-inpainted real hair texture underneath head/bow/earring (ZERO stretched stripes!)
    for name, mask, pad_px in [("wing_l", m_wl, 20), ("wing_r", m_wr, 20), ("lower_hair", m_lhair, 42), ("pony", m_pony, 40)]:
        sub_a = fg_alpha * mask
        dil_a = cv2.dilate((sub_a > 0.2).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_px * 2 + 1, pad_px * 2 + 1)))
        a_ext = np.maximum(sub_a, dil_a * fg_alpha)
        if name == "pony":
            yy = np.arange(H, dtype=np.float32)[:, None]
            a_ext = a_ext * np.clip((1135.0 - yy) / 45.0, 0.0, 1.0)
        if name in ("pony", "lower_hair"):
            # Use REAL AI-inpainted pink curly hair texture inside the dilated overlap band!
            rgb_src = fg_rgb_bhair_inp
        else:
            rgb_src = pad_rgb_inward(fg_rgb, sub_a, pad_px=pad_px)
        meta["layers"][name] = save_cropped_rgba(name, rgb_src, a_ext)

    # --- True Live2D ZERO-FEATHER Split (Crisp 1.5px AA contour on front layer, 100% SOLID back layer!) ---
    back_union = np.clip(m_wl + m_wr + m_lhair + m_pony, 0.0, 1.0)
    main_alpha = np.clip(fg_alpha * (1.0 - back_union), 0.0, 1.0)

    # Put clean sclera face into fg_rgb for head_hand!
    fg_rgb_sclera = fg_rgb.copy()
    fg_rgb_sclera[FACE_Y0:FACE_Y0 + FACE_SIZE, FACE_X0:FACE_X0 + FACE_SIZE] = face_with_sclera

    # 1. CRISP Head + Lace Headband + Left Hair + Left/Right Heart Earrings + Gloved Shh-Hand & Lace Cuff (blur=2 ONLY!)
    # Strictly excludes the left puff sleeve (follows exact ruffled lace cuff edge from cuff_grid.png!)
    head_hand_m = poly_mask(H, W, [
        # Top & right side (includes headband, black bow, right heart earring, front collar curl)
        (1340, 220), (2250, 220), (2260, 1140), (2185, 1265), (2060, 1255),
        # Right edge of gloved hand & lace cuff
        (1955, 1225), (1955, 1495), (1855, 1555), (1710, 1620),
        # Bottom & left edge of ruffled lace cuff (strictly clear of puff sleeve!)
        (1540, 1685), (1425, 1670), (1368, 1585), (1358, 1495),
        (1388, 1410), (1418, 1345), (1435, 1275), (1515, 1235),
        (1615, 1205), (1638, 1145),
        # Left hanging hair & black ribbon (above left shoulder y <= 1145)
        (1470, 1145), (1380, 1080), (1340, 880)
    ], blur=2)
    head_a = np.clip(main_alpha * head_hand_m, 0.0, 1.0)

    # 2. 100% SOLID Torso Layer (ZERO hole cut out under head/hand -> ZERO white feather gap possible!)
    # Strictly clipped BELOW the true shoulder/collar/neck silhouette so ZERO duplicate hair/earrings float above left shoulder!
    torso_silhouette = poly_mask(H, W, [
        # Left side: bare right forearm + puff sleeve + left shoulder (strictly <= y=1145 so left hanging hair is excluded!)
        (780, 1650), (1200, 1220), (1475, 1165), (1565, 1140), (1735, 1140),
        # Neck column (rises cleanly up behind chin to y=1020)
        (1755, 1020), (1995, 1020), (2020, 1160),
        # Right shoulder, sleeve, bare left arm, dress bottom
        (2250, 1235), (2460, 1320), (2750, 1520), (3140, 1820),
        (3140, 2160), (780, 2160)
    ], blur=3)
    # Keep 100% solid fg_alpha inside torso_silhouette (excluding back wings & back hair)
    torso_a = np.clip(main_alpha * torso_silhouette, 0.0, 1.0)
    # Inside the neck column (x: 1755..1995, y: 1020..1240), ensure full alpha=1.0 for the AI-inpainted neck!
    neck_solid = poly_mask(H, W, [(1760, 1030), (1990, 1030), (2010, 1260), (1740, 1260)], blur=3)
    torso_a = np.maximum(torso_a, neck_solid)

    # Re-patch fg_rgb_torso_inp ONLY inside the true collar/neck/glove region (excluding left hair above y=1145!)
    occ_glove_clean = poly_mask(H, W, [
        (1460, 1145), (1745, 1145), (1755, 1020), (1995, 1020), (2020, 1150),
        (2140, 1220), (2040, 1640), (1420, 1660), (1420, 1250)
    ], blur=14)
    oz2 = occ_glove_clean[TORSO_Y0:TORSO_Y0 + 1024, TORSO_X0:TORSO_X0 + 1024, None]
    fg_rgb_torso_clean = fg_rgb.copy()
    fg_rgb_torso_clean[TORSO_Y0:TORSO_Y0 + 1024, TORSO_X0:TORSO_X0 + 1024] = (
        fg_rgb_torso_clean[TORSO_Y0:TORSO_Y0 + 1024, TORSO_X0:TORSO_X0 + 1024] * (1.0 - oz2) + torso_inp_aligned * oz2
    )

    meta["layers"]["torso"] = save_cropped_rgba("torso", fg_rgb_torso_clean, torso_a)
    meta["layers"]["head_hand"] = save_cropped_rgba("head_hand", fg_rgb_sclera, head_a)

    with open(f"{OUT_ROOT}/rig.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Exported interactive layers to {OUT_ROOT}")


if __name__ == "__main__":
    main()
