#!/usr/bin/env python3
"""
Nikki 21 (Shh) — Commercial-Grade Layered 2.5D Renderer (Native 4K, 30 fps, 15s seamless loop).

Architecture:
  - Layer 0: Clean studio backdrop (exact original static background)
  - Layer 1: Left & right dark wing/ribbon accessories (independent damped secondary rotation)
  - Layer 2: Lower trailing pink curls (independent layer behind right arm/sleeve, inward-padded, phase-lagged breeze)
  - Layer 3: Upper right ponytail cluster (inherits head motion + damped pendulum lag)
  - Layer 4: Main character (grounded torso breathing + articulated bare right forearm + 100% RIGID coupled Head & Gloved Shh-Hand)
  - Eye Blink: AI-generated 3-state (Open / Half / Closed) directional eyelid-curtain wipe applied before rigid head transform.
"""
import argparse
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = "/Users/rob8080/Pictures/Nikki"
V3_21 = f"{ROOT}/work/v3/21"
LAYERS_DIR = f"{V3_21}/layers"
ASSETS_DIR = f"{V3_21}/assets"
CROPS_DIR = f"{V3_21}/crops"
QA_DIR = f"{V3_21}/qa"

W, H = 3840, 2160
FPS = 30
DURATION = 15.0
N_FRAMES = int(FPS * DURATION)  # 450 frames: [0, 15) seamless loop

# Face crop offset in full 4K frame (must match face_1024.png extraction: y=420:1444, x=1350:2374)
FACE_X0, FACE_Y0 = 1350, 420
FACE_SIZE = 1024


def periodic_spline(knots):
    ts, vs = zip(*knots)
    return CubicSpline(ts, vs, bc_type="periodic")


# Natural, asymmetric breathing curve (3 breaths over 15s, varied depths, inhale + brief hold + slower exhale + rest)
BREATH_CURVE = periodic_spline([
    (0.00, -0.70),
    (0.55, -0.82),
    (2.10,  0.92),
    (2.45,  0.98),
    (4.25, -0.68),
    (4.95, -0.85),
    (6.65,  0.76),
    (7.05,  0.80),
    (8.95, -0.78),
    (9.65, -0.90),
    (11.35, 1.00),
    (11.75, 0.96),
    (13.55, -0.60),
    (14.30, -0.75),
    (15.00, -0.70),
])

# Subtle, organic head tilt (degrees) — slow contemplative micro-sway, non-robotic
HEAD_TILT_CURVE = periodic_spline([
    (0.00, -0.15),
    (1.80, -0.75),
    (3.20, -0.50),
    (5.10,  0.85),
    (6.40,  1.05),
    (8.20,  0.35),
    (9.90, -0.88),
    (11.40, -0.65),
    (13.20,  0.42),
    (15.00, -0.15),
])

# Subtle horizontal sway of upper body / neck pivot (pixels)
SWAY_X_CURVE = periodic_spline([
    (0.00,  0.0),
    (2.40, -2.2),
    (5.60,  1.8),
    (8.80,  2.6),
    (12.10, -1.6),
    (15.00,  0.0),
])

# Sparse natural blink start times (seconds) within 15s loop (away from seam t=0/15)
BLINK_EVENTS = [
    (2.85, 0.27),   # (start_s, duration_s)
    (8.20, 0.29),
    (12.65, 0.26),
]


def blink_progress(t):
    """Return blink closure p in [0, 1] with realistic fast close (35%) and smooth open (65%)."""
    p = 0.0
    for t0, dur in BLINK_EVENTS:
        u = (t - t0) / dur
        if 0.0 < u < 1.0:
            if u < 0.35:
                s = u / 0.35
                val = s * s * (3.0 - 2.0 * s)
            elif u < 0.45:
                val = 1.0
            else:
                s = (1.0 - u) / 0.55
                val = s * s * (3.0 - 2.0 * s)
            p = max(p, val)
    return p


class BlinkCompositor:
    """Directional eyelid-curtain compositor using AI-generated Open / Half / Closed face states."""

    def __init__(self, half_path, closed_path):
        self.open_img = cv2.imread(f"{CROPS_DIR}/face_1024.png").astype(np.float32)
        self.half_img = cv2.imread(half_path).astype(np.float32)
        self.closed_img = cv2.imread(closed_path).astype(np.float32)

        h, w = self.open_img.shape[:2]
        yy, xx = np.mgrid[:h, :w].astype(np.float32)

        # Eye centers and local tilted y-coordinate (eye axis tilted -14 deg)
        ang = math.radians(-14.0)
        ca, sa = math.cos(ang), math.sin(ang)

        # Viewer-left eye: center (295, 455), Viewer-right eye: center (555, 400)
        # Local vertical coordinate v increases downward perpendicular to eye axis
        self.v_left = -(xx - 295.0) * sa + (yy - 455.0) * ca
        self.v_right = -(xx - 555.0) * sa + (yy - 400.0) * ca

        # Tight feathered eye masks (protect bangs, eyebrows, nose, gloved finger)
        m_l = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(m_l, (295, 455), (90, 56), -14, 0, 360, 1.0, -1)
        m_l = cv2.GaussianBlur(m_l, (29, 29), 9.5)

        m_r = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(m_r, (555, 400), (94, 56), -14, 0, 360, 1.0, -1)
        m_r = cv2.GaussianBlur(m_r, (29, 29), 9.5)

        self.mask_l = m_l
        self.mask_r = m_r
        self.eye_mask = np.clip(m_l + m_r, 0.0, 1.0)
        # Split plane between left and right eye for local v selection
        self.v_eye = np.where(xx < 425.0, self.v_left, self.v_right)

    def render_face(self, p):
        """Render 1024x1024 face crop at blink closure p in [0, 1] without iris ghosting."""
        if p <= 1e-4:
            return self.open_img
        if p >= 0.999:
            m = self.eye_mask[:, :, None]
            return self.open_img * (1.0 - m) + self.closed_img * m

        # Directional downward eyelid curtain!
        # In local eye v-coords: upper lid open ~ -32, half ~ -4, closed ~ +26
        if p <= 0.5:
            q = p / 0.5
            # Curtain edge sweeps from v=-38 down to v=+40 as q goes 0->1
            cut = -38.0 + 78.0 * q
            curtain = np.clip((cut - self.v_eye) / 16.0 + 0.5, 0.0, 1.0)
            # Combine curtain with smooth ramp so upper eyelid slides cleanly down
            w_half = np.clip(curtain * (0.35 + 0.65 * q), 0.0, 1.0) * self.eye_mask
            w3 = w_half[:, :, None]
            return self.open_img * (1.0 - w3) + self.half_img * w3
        else:
            q = (p - 0.5) / 0.5
            # Start from half_img inside eye mask, sweep curtain from v=-18 down to v=+48 revealing closed_img
            cut = -18.0 + 66.0 * q
            curtain = np.clip((cut - self.v_eye) / 14.0 + 0.5, 0.0, 1.0)
            w_closed = np.clip(curtain * (0.25 + 0.75 * q), 0.0, 1.0)
            eye_blend = self.half_img * (1.0 - w_closed[:, :, None]) + self.closed_img * w_closed[:, :, None]
            m = self.eye_mask[:, :, None]
            return self.open_img * (1.0 - m) + eye_blend * m


def poly_mask(h, w, pts, blur=0):
    m = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1.0)
    if blur > 0:
        k = blur * 2 + 1
        m = cv2.GaussianBlur(m, (k, k), blur * 0.45)
    return m


def pad_layer_inward(rgb, alpha, pad_px=22):
    """Extend foreground layer texture inward behind occluding layers so motion never opens a gap."""
    mask_u8 = (alpha > 0.25).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_px * 2 + 1, pad_px * 2 + 1))
    dilated = cv2.dilate(mask_u8, kernel, iterations=1)
    # Propagate nearest valid RGB into dilated zone
    inv = (1 - mask_u8).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(mask_u8 > 0)
    if len(ys) == 0:
        return rgb, alpha
    idx = np.clip(labels - 1, 0, len(ys) - 1)
    rgb_pad = rgb[ys[idx], xs[idx]]
    rgb_out = np.where(mask_u8[:, :, None] > 0, rgb, rgb_pad)
    # Soft extended alpha inside the padded region
    a_pad = np.maximum(alpha, cv2.GaussianBlur(dilated.astype(np.float32), (15, 15), 4.0))
    return rgb_out, a_pad


def rigid_disp(x, y, px, py, deg, tx, ty):
    """Inverse-mapping displacement (dx, dy) for rigid rotation by deg around (px, py) + translation (tx, ty)."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    # Destination (x, y) came from source: R(-r)*(p - t - pivot) + pivot
    ux = x - tx - px
    uy = y - ty - py
    sx = c * ux + s * uy + px
    sy = -s * ux + c * uy + py
    return sx - x, sy - y


class Nikki21Rig:
    """True multi-layer 2.5D rig for Nikki 21 (Shh)."""

    def __init__(self, half_path, closed_path):
        self.bg = cv2.imread(f"{LAYERS_DIR}/bg.png").astype(np.float32)
        fg_rgba = cv2.imread(f"{LAYERS_DIR}/fg_rgba.png", cv2.IMREAD_UNCHANGED)
        self.fg_rgb = fg_rgba[:, :, :3].astype(np.float32)
        self.fg_alpha = fg_rgba[:, :, 3].astype(np.float32) / 255.0

        self.blink = BlinkCompositor(half_path, closed_path)

        # Load refined semantic layer masks and ensure exterior edges reach strict 1.0 so main_alpha leaves ZERO ghost!
        def harden_exterior(mask_raw, body_poly_exclude=None):
            # Inside exterior (where mask > 0.25), dilate outward by 10px so fuzzy anti-aliased edge is 100% owned by back layer
            core = (mask_raw > 0.25).astype(np.uint8)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
            dil = cv2.dilate(core, k, iterations=1).astype(np.float32)
            out = np.maximum(mask_raw, dil)
            if body_poly_exclude is not None:
                out = out * (1.0 - body_poly_exclude)
            return np.clip(out, 0.0, 1.0)

        sleeve_l_exclude = poly_mask(H, W, [
            (1180, 1290), (1310, 1245), (1395, 1235), (1440, 1225),
            (1495, 1190), (1560, 1140), (1600, 1400), (1180, 1400)
        ], blur=4)
        m_wl = cv2.imread(f"{LAYERS_DIR}/mask_wing_l.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        m_wl = harden_exterior(m_wl, sleeve_l_exclude)

        waist_r_exclude = poly_mask(H, W, [
            (1900, 1650), (2180, 1650), (2180, 2000), (1900, 2000)
        ], blur=4)
        m_wr = cv2.imread(f"{LAYERS_DIR}/mask_wing_r.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        m_wr = harden_exterior(m_wr, waist_r_exclude)

        head_exclude = poly_mask(H, W, [
            (1300, 200), (2155, 200), (2185, 650), (2210, 1150), (1300, 1150)
        ], blur=8)
        m_pony = cv2.imread(f"{LAYERS_DIR}/mask_pony.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        m_pony = harden_exterior(m_pony, head_exclude)

        # Tighten lower_hair mask so it strictly excludes dress corset, sleeve, and bare left arm
        r_ch, g_ch = self.fg_rgb[:, :, 2], self.fg_rgb[:, :, 1]
        is_pink = cv2.GaussianBlur(((r_ch > g_ch + 12) & (r_ch > 130)).astype(np.float32), (9, 9), 2.0)
        body_exclude = poly_mask(H, W, [
            (0, 1240), (2290, 1240), (2440, 1340), (2710, 1520), (2750, 1660),
            (3090, 1820), (3100, 1990), (2760, 2160), (0, 2160)
        ], blur=6)
        lower_poly = poly_mask(H, W, [
            (2140, 1020), (2680, 1020), (3360, 1700), (3360, 2160), (2180, 2160)
        ], blur=8)
        m_lhair = np.clip(lower_poly * (1.0 - body_exclude) * is_pink * (self.fg_alpha > 0.05), 0.0, 1.0)
        m_lhair = harden_exterior(m_lhair, np.clip(body_exclude + m_wr, 0.0, 1.0))

        # Build tightly-cropped bounding boxes for fast 4K per-layer rendering!
        self.layers_back = []
        for name, mask, pad_px, pivot in [
            ("wing_l", m_wl, 18, (1470.0, 1190.0)),
            ("wing_r", m_wr, 18, (2150.0, 1860.0)),
            ("lower_hair", m_lhair, 24, (2260.0, 1140.0)),
            ("pony", m_pony, 20, (2140.0, 620.0)),
        ]:
            ys, xs = np.where(mask > 0.02)
            y0, y1 = max(0, int(ys.min()) - 60), min(H, int(ys.max()) + 60)
            x0, x1 = max(0, int(xs.min()) - 60), min(W, int(xs.max()) + 60)
            sub_rgb = self.fg_rgb[y0:y1, x0:x1].copy()
            sub_a = (self.fg_alpha[y0:y1, x0:x1] * mask[y0:y1, x0:x1]).copy()
            # Pad texture inward ONLY on the side overlapping the foreground body, keep exterior alpha crisp!
            # Actually: pad RGB inward for anti-fringe, and dilate alpha only where body covers it
            sub_rgb_pad, _ = pad_layer_inward(sub_rgb, sub_a, pad_px=pad_px)
            # Extend back-layer alpha to FULL fg_alpha (1.0) across the seam & under main body
            # so Porter-Duff Over gives a_front + 1.0*(1 - a_front) = 1.000 (ZERO background bleed/white line!)
            fg_a_roi = self.fg_alpha[y0:y1, x0:x1]
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_px * 2 + 1, pad_px * 2 + 1))
            dil_a = cv2.dilate((sub_a > 0.2).astype(np.float32), k_dil)
            sub_a_ext = np.maximum(sub_a, dil_a * fg_a_roi)
            # For pony (upper right ponytail), taper its bottom edge smoothly above y=1140 so lower_hair takes over cleanly
            if name == "pony":
                yy_l = np.arange(y0, y1, dtype=np.float32)[:, None]
                taper = np.clip((1135.0 - yy_l) / 45.0, 0.0, 1.0)
                sub_a_ext = sub_a_ext * taper
            # Zero out 2px border of bbox so BORDER_REPLICATE never smears hair at bbox edge
            sub_a_ext[:2, :] = 0.0
            sub_a_ext[-2:, :] = 0.0
            sub_a_ext[:, :2] = 0.0
            sub_a_ext[:, -2:] = 0.0
            self.layers_back.append({
                "name": name,
                "bbox": (x0, y0, x1, y1),
                "rgb": sub_rgb_pad.astype(np.float32),
                "alpha": sub_a_ext.astype(np.float32),
                "pivot": pivot,
            })

        # Main character alpha = fg_alpha minus separated back layers (smooth partition of unity!)
        back_union = np.clip(m_wl + m_wr + m_lhair + m_pony, 0.0, 1.0)
        self.main_alpha = np.clip(self.fg_alpha * (1.0 - back_union), 0.0, 1.0)
        # Main character bounding box (tight crop around Nikki so we don't remap empty gray studio space!)
        ys, xs = np.where(self.main_alpha > 0.005)
        self.mx0 = max(0, int(xs.min()) - 50)
        self.my0 = max(0, int(ys.min()) - 50)
        self.mx1 = min(W, int(xs.max()) + 50)
        self.my1 = min(H, int(ys.max()) + 50)
        self.mw = self.mx1 - self.mx0
        self.mh = self.my1 - self.my0

        # Precompute coarse displacement grid (stride 4) weights for main character!
        self.stride = 4
        gy, gx = np.mgrid[self.my0:self.my1:self.stride, self.mx0:self.mx1:self.stride].astype(np.float32)
        self.gx, self.gy = gx, gy

        # 1. RIGID HEAD + GLOVED SHH-HAND WEIGHT (strictly 1.0 over entire head, headband, bangs, face, and lace glove!)
        head_hand_poly = poly_mask(H, W, [
            (1320, 220), (2220, 220), (2240, 1100), (2060, 1240),
            (1960, 1520), (1680, 1660), (1380, 1640), (1320, 1340), (1320, 900)
        ], blur=42)
        # Make sure face + finger + glove interior is 100% locked at 1.0 (zero blur bleed onto finger/lips/glove!)
        hard_lock = poly_mask(H, W, [
            (1380, 260), (2180, 260), (2190, 1080), (1990, 1220),
            (1920, 1510), (1660, 1610), (1410, 1590), (1380, 1320)
        ], blur=10)
        w_head_full = np.maximum(head_hand_poly, hard_lock)
        # Exclude lower chest/dress below glove & neck
        chest_cut = poly_mask(H, W, [
            (1100, 1660), (2400, 1660), (2400, 2160), (1100, 2160)
        ], blur=36)
        w_head_full = np.clip(w_head_full * (1.0 - chest_cut), 0.0, 1.0)
        self.w_head = w_head_full[self.my0:self.my1:self.stride, self.mx0:self.mx1:self.stride]

        # 2. Bare right forearm articulated bridge weight (connects elbow (880,1760) smoothly to gloved wrist (1430,1480))
        arm_bridge = poly_mask(H, W, [
            (840, 1660), (1440, 1240), (1560, 1580), (960, 1880)
        ], blur=30)
        # Ramp 0 at elbow (x=880) to 1 at wrist (x=1400)
        arm_ramp = np.clip((gx - 880.0) / 520.0, 0.0, 1.0)
        arm_ramp = arm_ramp * arm_ramp * (3.0 - 2.0 * arm_ramp)
        w_arm_sub = arm_bridge[self.my0:self.my1:self.stride, self.mx0:self.mx1:self.stride]
        self.w_head_eff = np.clip(np.maximum(self.w_head, w_arm_sub * arm_ramp), 0.0, 1.0)

        # 3. Grounded torso breathing weight: 0.0 at bottom y=2160, smoothly rising to 1.0 at collarbone y=1300
        self.w_breath = np.clip((2140.0 - gy) / 840.0, 0.0, 1.0)
        self.w_breath = self.w_breath * self.w_breath * (3.0 - 2.0 * self.w_breath)
        # Keep right bare elbow gently anchored
        elbow_pin = np.exp(-((gx - 880.0) ** 2 + (gy - 1770.0) ** 2) / (2.0 * 160.0 ** 2))
        self.w_breath = self.w_breath * (1.0 - 0.65 * elbow_pin)

        # 4. Left-side black headband ribbon & loose front side-lock subtle breeze weight
        ribbon_l = poly_mask(H, W, [(1400, 740), (1600, 740), (1620, 1140), (1400, 1140)], blur=16)
        self.w_ribbon_l = ribbon_l[self.my0:self.my1:self.stride, self.mx0:self.mx1:self.stride] * np.clip((gy - 780.0) / 280.0, 0.0, 1.0)

        # Pad main_rgb inward too so INTER_CUBIC never blends background color across soft main_alpha edge
        main_rgb_base = pad_layer_inward(
            self.fg_rgb[self.my0:self.my1, self.mx0:self.mx1].copy(),
            self.main_alpha[self.my0:self.my1, self.mx0:self.mx1],
            pad_px=12
        )[0]
        self.main_rgb_base = main_rgb_base.astype(np.float32)

        # Precompute full-res base pixel coordinates for main bbox
        self.base_y, self.base_x = np.mgrid[0:self.mh, 0:self.mw].astype(np.float32)

    def _warp_back_layer(self, layer, deg, tx, ty, wave_amp=0.0, wave_phase=0.0):
        x0, y0, x1, y1 = layer["bbox"]
        lh, lw = y1 - y0, x1 - x0
        px, py = layer["pivot"]

        # Coarse grid (stride 4) for fast smooth warp
        s = 4
        gy, gx = np.mgrid[y0:y1:s, x0:x1:s].astype(np.float32)
        dx, dy = rigid_disp(gx, gy, px, py, deg, tx, ty)

        if wave_amp > 0.0:
            # Distance from root pivot along hair length
            dist = np.hypot(gx - px, gy - py)
            u = np.clip(dist / 900.0, 0.0, 1.2)
            # Quadratic tip weighting + traveling breeze wave
            env = u * u
            phase = wave_phase - 2.8 * u
            wx = wave_amp * env * np.sin(phase)
            wy = 0.35 * wave_amp * env * np.cos(phase + 0.6)
            dx = dx - wx
            dy = dy - wy

        dx_full = cv2.resize(dx, (lw, lh), interpolation=cv2.INTER_LINEAR)
        dy_full = cv2.resize(dy, (lw, lh), interpolation=cv2.INTER_LINEAR)
        by, bx = np.mgrid[0:lh, 0:lw].astype(np.float32)
        mx = bx + dx_full
        my = by + dy_full

        w_rgb = cv2.remap(layer["rgb"], mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        w_a = cv2.remap(layer["alpha"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        return x0, y0, x1, y1, w_rgb, w_a

    def render_frame(self, frame_idx):
        t = (frame_idx % N_FRAMES) / FPS
        omega = 2.0 * math.pi * t / DURATION

        b = float(BREATH_CURVE(t))          # [-0.9, +1.0]
        b_lag = float(BREATH_CURVE((t - 0.35) % DURATION))
        tilt = float(HEAD_TILT_CURVE(t))    # deg [-0.9, +1.05]
        tilt_lag = float(HEAD_TILT_CURVE((t - 0.30) % DURATION))
        sway_x = float(SWAY_X_CURVE(t))     # px [-2.2, +2.6]

        # Collarbone / neck breathing lift (purely upward on inhale, 0 at bottom)
        breath_dy = -3.4 * b                # ~6.5 px total gentle breath amplitude at neck
        breath_dx = sway_x

        canvas = self.bg.copy()

        # --- Composite Back Layers (True Z-Order) ---
        # 1. Left & right shoulder/waist wings (delayed secondary response to breathing)
        # 2. Lower trailing pink curls (delayed breeze wave + breathing follow-through)
        # 3. Upper right ponytail (inherits head tilt + delayed pendulum lag)
        for layer in self.layers_back:
            name = layer["name"]
            if name == "wing_l":
                deg = -1.6 * b_lag + 0.5 * math.sin(2.0 * omega - 0.7)
                tx, ty = breath_dx * 0.5, breath_dy * 0.65
                x0, y0, x1, y1, wrgb, wa = self._warp_back_layer(layer, deg, tx, ty)
            elif name == "wing_r":
                deg = 1.4 * b_lag - 0.4 * math.sin(2.0 * omega - 1.1)
                tx, ty = breath_dx * 0.35, breath_dy * 0.35
                x0, y0, x1, y1, wrgb, wa = self._warp_back_layer(layer, deg, tx, ty)
            elif name == "lower_hair":
                deg = 0.65 * tilt_lag + 0.55 * math.sin(2.0 * omega - 1.2)
                tx, ty = breath_dx * 0.7, breath_dy * 0.7
                x0, y0, x1, y1, wrgb, wa = self._warp_back_layer(
                    layer, deg, tx, ty, wave_amp=11.5, wave_phase=2.0 * omega - 0.5
                )
            elif name == "pony":
                # Inherits head rigid rotation at pivot + secondary damped pendulum lag
                deg = tilt + 1.35 * (tilt_lag - tilt) + 0.75 * math.sin(2.0 * omega - 0.9)
                tx, ty = breath_dx, breath_dy
                x0, y0, x1, y1, wrgb, wa = self._warp_back_layer(
                    layer, deg, tx, ty, wave_amp=5.5, wave_phase=2.0 * omega - 1.1
                )
            wa3 = wa[:, :, None]
            roi = canvas[y0:y1, x0:x1]
            canvas[y0:y1, x0:x1] = roi * (1.0 - wa3) + wrgb * wa3

        # --- Prepare Main Character Texture with AI Eye Blink ---
        p_blink = blink_progress(t)
        main_rgb = self.main_rgb_base
        if p_blink > 1e-4:
            main_rgb = main_rgb.copy()
            face_bl = self.blink.render_face(p_blink)
            fx0 = FACE_X0 - self.mx0
            fy0 = FACE_Y0 - self.my0
            main_rgb[fy0:fy0 + FACE_SIZE, fx0:fx0 + FACE_SIZE] = face_bl

        # --- Compute Main Character Displacement Field ---
        # Torso breathing (grounded at y=2160)
        dx_torso = -breath_dx * self.w_breath
        dy_torso = -breath_dy * self.w_breath
        # Subtle ribcage horizontal expansion on inhale (very gentle, +/-1.2 px max)
        rib_env = np.exp(-((self.gy - 1540.0) ** 2) / (2.0 * 240.0 ** 2)) * self.w_breath
        dx_torso = dx_torso - 0.0045 * b * (self.gx - 1860.0) * rib_env

        # Pure RIGID Head + Gloved Shh-Hand transform around neck pivot (1865, 1265)
        dx_head, dy_head = rigid_disp(self.gx, self.gy, 1865.0, 1265.0, tilt, breath_dx, breath_dy)

        # Blend torso and rigid head+hand cleanly (100% rigid inside head & glove!)
        dx = dx_torso * (1.0 - self.w_head_eff) + dx_head * self.w_head_eff
        dy = dy_torso * (1.0 - self.w_head_eff) + dy_head * self.w_head_eff

        # Tiny secondary breeze on left headband ribbon tail
        dx = dx - 4.0 * self.w_ribbon_l * math.sin(2.0 * omega - 0.8)

        dx_full = cv2.resize(dx, (self.mw, self.mh), interpolation=cv2.INTER_LINEAR)
        dy_full = cv2.resize(dy, (self.mw, self.mh), interpolation=cv2.INTER_LINEAR)
        mx = self.base_x + dx_full
        my = self.base_y + dy_full

        w_main_rgb = cv2.remap(main_rgb, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        w_main_a = cv2.remap(
            self.main_alpha[self.my0:self.my1, self.mx0:self.mx1],
            mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )

        wa3 = w_main_a[:, :, None]
        roi = canvas[self.my0:self.my1, self.mx0:self.mx1]
        canvas[self.my0:self.my1, self.mx0:self.mx1] = roi * (1.0 - wa3) + w_main_rgb * wa3

        return np.clip(canvas, 0, 255).astype(np.uint8)


def run_blink_test(half_path, closed_path):
    bc = BlinkCompositor(half_path, closed_path)
    # Render 8 blink stages across a single blink (t = 2.85 .. 3.12)
    ps = [0.0, 0.22, 0.45, 0.72, 1.0, 0.68, 0.38, 0.14]
    tiles = []
    for p in ps:
        f = np.clip(bc.render_face(p), 0, 255).astype(np.uint8)
        crop = f[310:560, 170:690]
        cv2.putText(crop, f"p={p:.2f}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 3)
        cv2.putText(crop, f"p={p:.2f}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 1)
        tiles.append(crop)
    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    out = f"{QA_DIR}/blink_curtain_test.png"
    cv2.imwrite(out, grid)
    print(f"Saved {out}")


def render_video(rig, out_mp4):
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-an",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-profile:v", "high", "-level:v", "5.1", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(N_FRAMES):
        frame = rig.render_frame(i)
        proc.stdin.write(frame.tobytes())
        if (i + 1) % 30 == 0 or i == 0:
            el = time.time() - t0
            fps_cur = (i + 1) / max(el, 1e-3)
            print(f"21 frame {i+1}/{N_FRAMES} ({fps_cur:.2f} fps, {el:.1f}s)", flush=True)
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with code {ret}")
    print(f"Rendered {out_mp4} in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", default=f"{ASSETS_DIR}/face_half_gemini.png")
    ap.add_argument("--closed", default=f"{ASSETS_DIR}/face_closed_gemini.png")
    ap.add_argument("--test-blink", action="store_true")
    ap.add_argument("--test-frames", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", default=f"{V3_21}/Nikki-21-v3.mp4")
    args = ap.parse_args()

    if args.test_blink:
        run_blink_test(args.half, args.closed)
    if args.test_frames or args.render:
        rig = Nikki21Rig(args.half, args.closed)
        if args.test_frames:
            # Render key extreme frames & blink peak & seam frames (0, 65, 90, 192, 297, 449)
            frames = [0, 65, 90, 192, 297, 449]
            lip_tiles, hair_tiles, wing_tiles = [], [], []
            f0 = rig.render_frame(0)
            f449 = rig.render_frame(449)
            print("Seam MAE (frame 449 vs 0):", np.abs(f449.astype(np.float32) - f0.astype(np.float32)).mean().round(4))
            print("Static corner MAE (frame 192 vs 0):", np.abs(rig.render_frame(192)[:200, :200].astype(np.float32) - f0[:200, :200].astype(np.float32)).mean().round(4))
            for fi in frames:
                fr = rig.render_frame(fi)
                lip_tiles.append(fr[960:1420, 1520:2020])
                hair_tiles.append(fr[1350:1950, 2400:3050])
                wing_tiles.append(fr[1100:1360, 1120:1540])
            cv2.imwrite(f"{QA_DIR}/test_lip_contact.png", np.vstack([np.hstack(lip_tiles[:3]), np.hstack(lip_tiles[3:])]))
            cv2.imwrite(f"{QA_DIR}/test_hair_sway.png", np.vstack([np.hstack(hair_tiles[:3]), np.hstack(hair_tiles[3:])]))
            cv2.imwrite(f"{QA_DIR}/test_wing_left.png", np.vstack([np.hstack(wing_tiles[:3]), np.hstack(wing_tiles[3:])]))
            print("Saved test_lip_contact.png, test_hair_sway.png, test_wing_left.png")
        if args.render:
            render_video(rig, args.out)


if __name__ == "__main__":
    main()
