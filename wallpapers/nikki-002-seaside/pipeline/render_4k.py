#!/usr/bin/env python3
"""
Nikki 07 (Seaside Peace Sign) — Commercial-Grade Layered 2.5D Renderer (Native 4K, 30 fps, 15s seamless loop).

Architecture:
  - Layer 0: Locked static scene (original 4K balloons, stall, awning, bridge, horizon, beach) + AI-inpainted clean sea/sky/beach behind moving elements
  - Layer 1: Independent seamless unidirectional drifting clouds strictly behind locked bridge & awning (sky_mask)
  - Layer 2: Distant beach figure with feet pinned on sand, gentle weight shift / shoulder sway
  - Layer 3: Nikki's right trailing pink curls (independent back layer behind arm, sea-breeze wave)
  - Layer 4: Nikki main character (grounded breathing torso, rigid head+wink, rigid wrist-pivoted peace-sign hand, articulated forearm)
  - Layer 5: Locked foreground green balloon tube cleanly occluding Nikki's extended left-side arm
"""
import argparse
import math
import os
import subprocess
import time
import cv2
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = "/Users/rob8080/Pictures/Nikki"
ORIG_PATH = f"{ROOT}/20261214-211707.jpeg"
V3_07 = f"{ROOT}/work/v3/07"
LAYERS_DIR = f"{V3_07}/layers"
QA_DIR = f"{V3_07}/qa"

W, H = 3840, 2160
FPS = 30
DURATION = 15.0
N_FRAMES = int(FPS * DURATION)  # 450 frames: [0, 15)


def periodic_spline(knots):
    ts, vs = zip(*knots)
    return CubicSpline(ts, vs, bc_type="periodic")


BREATH_CURVE = periodic_spline([
    (0.00, -0.65),
    (0.60, -0.80),
    (2.15,  0.90),
    (2.55,  0.96),
    (4.40, -0.70),
    (5.10, -0.84),
    (6.80,  0.78),
    (7.20,  0.82),
    (9.05, -0.76),
    (9.75, -0.88),
    (11.45, 1.00),
    (11.85, 0.94),
    (13.65, -0.58),
    (14.35, -0.72),
    (15.00, -0.65),
])

HEAD_TILT_CURVE = periodic_spline([
    (0.00,  0.12),
    (2.00,  0.88),
    (3.60,  0.62),
    (5.50, -0.76),
    (7.00, -0.95),
    (8.90, -0.25),
    (10.80, 0.82),
    (12.50, 0.55),
    (14.00, -0.18),
    (15.00, 0.12),
])

HAND_WAVE_CURVE = periodic_spline([
    (0.00, -0.20),
    (2.40,  1.25),
    (4.80,  0.65),
    (7.20, -1.35),
    (9.60, -0.80),
    (12.20, 0.95),
    (15.00, -0.20),
])

DISTANT_SWAY_CURVE = periodic_spline([
    (0.00,  0.00),
    (3.10,  0.92),
    (6.20,  0.35),
    (9.40, -0.88),
    (12.50, -0.40),
    (15.00, 0.00),
])


def poly_mask(h, w, pts, blur=0):
    m = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1.0)
    if blur > 0:
        k = blur * 2 + 1
        m = cv2.GaussianBlur(m, (k, k), blur * 0.45)
    return m


def rigid_disp(x, y, px, py, deg, tx, ty):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    ux = x - tx - px
    uy = y - ty - py
    sx = c * ux + s * uy + px
    sy = -s * ux + c * uy + py
    return sx - x, sy - y


def make_periodic_cloud_field(h_roi, w_period):
    """Create a seamlessly horizontally-periodic organic bokeh-blurred cumulus cloud field (no vertical stripes!)."""
    yy, xx = np.mgrid[0:h_roi, 0:w_period].astype(np.float32)
    cloud = np.zeros((h_roi, w_period), dtype=np.float32)
    # Place organic overlapping elliptical cumulus puffs with periodic horizontal wrap
    puffs = [
        # (cx_frac, cy_frac, rx_px, ry_px, amp)
        (0.18, 0.34, 150, 95, 0.85),
        (0.28, 0.28, 125, 85, 0.90),
        (0.36, 0.38, 140, 80, 0.72),
        (0.62, 0.24, 165, 100, 0.82),
        (0.74, 0.32, 130, 88, 0.95),
        (0.84, 0.26, 120, 75, 0.70),
        (0.50, 0.50, 145, 70, 0.55),
        (0.06, 0.45, 135, 78, 0.60),
    ]
    for cx_f, cy_f, rx, ry, amp in puffs:
        cx = cx_f * w_period
        cy = cy_f * h_roi
        # Shortest periodic horizontal distance
        dx = ((xx - cx + w_period * 0.5) % w_period) - w_period * 0.5
        dy = yy - cy
        g = np.exp(-0.5 * ((dx / rx) ** 2 + (dy / ry) ** 2))
        cloud = np.maximum(cloud, amp * g)
    tiled = np.hstack([cloud, cloud, cloud])
    tiled = cv2.GaussianBlur(tiled, (0, 0), sigmaX=34.0, sigmaY=26.0)
    cloud_smooth = tiled[:, w_period:2 * w_period]
    cmax = max(float(cloud_smooth.max()), 1e-4)
    return (cloud_smooth / cmax).astype(np.float32)


def pad_layer_inward(rgb, alpha, pad_px=20):
    mask_u8 = (alpha > 0.25).astype(np.uint8)
    inv = (1 - mask_u8).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(mask_u8 > 0)
    if len(ys) == 0:
        return rgb
    idx = np.clip(labels - 1, 0, len(ys) - 1)
    rgb_pad = rgb[ys[idx], xs[idx]]
    return np.where(mask_u8[:, :, None] > 0, rgb, rgb_pad)


class Nikki07Rig:
    """True multi-layer 2.5D rig for Nikki 07 (Seaside Peace Sign)."""

    def __init__(self):
        self.orig = cv2.imread(ORIG_PATH).astype(np.float32)
        self.bg_clean = cv2.imread(f"{LAYERS_DIR}/bg_clean.png").astype(np.float32)
        self.nikki_alpha = cv2.imread(f"{LAYERS_DIR}/nikki_alpha.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        self.sky_mask = cv2.imread(f"{LAYERS_DIR}/sky_mask.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        self.fg_balloon = cv2.imread(f"{LAYERS_DIR}/mask_fg_balloon.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        # Distant figure layer (x: 3450..3670, y: 1340..1800)
        dist_rgba = cv2.imread(f"{LAYERS_DIR}/distant_rgba.png", cv2.IMREAD_UNCHANGED)
        self.dist_rgb = dist_rgba[:, :, :3].astype(np.float32)
        self.dist_alpha = dist_rgba[:, :, 3].astype(np.float32) / 255.0
        self.dist_box = (3450, 1340, 3670, 1800)
        dh, dw = self.dist_rgb.shape[:2]
        self.dist_by, self.dist_bx = np.mgrid[0:dh, 0:dw].astype(np.float32)
        # Foot pin weight: 0 at feet (local y >= 395 -> global y >= 1735), 1 at upper body (local y <= 200)
        self.dist_w = np.clip((395.0 - self.dist_by) / 210.0, 0.0, 1.0)
        self.dist_w = self.dist_w * self.dist_w * (3.0 - 2.0 * self.dist_w)

        # Sky cloud ROI: x in [2040, 3840], y in [0, 1350]
        self.sky_x0, self.sky_y0, self.sky_x1, self.sky_y1 = 2040, 0, 3840, 1350
        self.sky_h = self.sky_y1 - self.sky_y0
        self.sky_w = self.sky_x1 - self.sky_x0
        self.sky_m_roi = self.sky_mask[self.sky_y0:self.sky_y1, self.sky_x0:self.sky_x1]
        # Seamless cloud field with period 600 px -> drifts +600 px over 15s (40 px/s at 4K = clearly visible, dreamy!)
        self.cloud_period = 600
        self.cloud_field = make_periodic_cloud_field(self.sky_h, self.cloud_period)
        # Warm sunlit cloud highlight color (BGR) matching original sky clouds
        self.cloud_color = np.array([252.0, 248.0, 245.0], dtype=np.float32)

        # Tighten right trailing curls mask so it strictly excludes bare peace-sign forearm & dress!
        r_ch, g_ch = self.orig[:, :, 2], self.orig[:, :, 1]
        is_pink = cv2.GaussianBlur(((r_ch > g_ch + 12) & (r_ch > 130)).astype(np.float32), (9, 9), 2.0)
        # Strictly exclude torso, dress, AND entire peace-sign arm (follow natural dress-to-hair border!)
        arm_dress_excl = poly_mask(H, W, [
            (0, 0), (2440, 0), (2470, 1250), (2960, 1180), (3010, 1590),
            (2880, 1660), (2620, 1540), (2440, 1580), (2470, 2160), (0, 2160)
        ], blur=10)
        curls_zone = poly_mask(H, W, [
            (2380, 1420), (3120, 1480), (3140, 2160), (2380, 2160)
        ], blur=10)
        m_curls_raw = np.clip(curls_zone * (1.0 - arm_dress_excl) * is_pink * (self.nikki_alpha > 0.05), 0.0, 1.0)
        # Harden exterior edge of curls so main_alpha leaves ZERO ghost behind moving curls
        core_c = (m_curls_raw > 0.25).astype(np.uint8)
        dil_c = cv2.dilate(core_c, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))).astype(np.float32)
        m_curls = np.clip(np.maximum(m_curls_raw, dil_c) * (1.0 - arm_dress_excl), 0.0, 1.0)

        # Build tightly cropped curls back-layer (with inward RGB & FULL nikki_alpha padding across seam -> ZERO white line!)
        ys, xs = np.where(m_curls > 0.02)
        self.cx0 = max(0, int(xs.min()) - 60)
        self.cy0 = max(0, int(ys.min()) - 60)
        self.cx1 = min(W, int(xs.max()) + 60)
        self.cy1 = min(H, int(ys.max()) + 60)
        self.cw, self.ch = self.cx1 - self.cx0, self.cy1 - self.cy0
        c_rgb = self.orig[self.cy0:self.cy1, self.cx0:self.cx1].copy()
        c_a = (self.nikki_alpha[self.cy0:self.cy1, self.cx0:self.cx1] * m_curls[self.cy0:self.cy1, self.cx0:self.cx1]).copy()
        self.curls_rgb = pad_layer_inward(c_rgb, c_a, pad_px=28)
        # Extend curls alpha to FULL nikki_alpha (1.0) across seam & under dress/arm so Porter-Duff Over = 1.000!
        nikki_a_roi = self.nikki_alpha[self.cy0:self.cy1, self.cx0:self.cx1]
        dil_ca = cv2.dilate((c_a > 0.2).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (57, 57)))
        self.curls_alpha = np.maximum(c_a, dil_ca * nikki_a_roi).astype(np.float32)
        self.curls_alpha[:2, :] = 0.0
        self.curls_alpha[:, :2] = 0.0
        self.curls_alpha[:, -2:] = 0.0
        self.curls_by, self.curls_bx = np.mgrid[0:self.ch, 0:self.cw].astype(np.float32)

        # Main Nikki alpha (partition of unity with curls)
        self.main_alpha = np.clip(self.nikki_alpha * (1.0 - m_curls), 0.0, 1.0)
        ys, xs = np.where(self.main_alpha > 0.005)
        self.mx0 = max(0, int(xs.min()) - 50)
        self.my0 = max(0, int(ys.min()) - 50)
        self.mx1 = min(W, int(xs.max()) + 50)
        self.my1 = min(H, int(ys.max()) + 50)
        self.mw, self.mh = self.mx1 - self.mx0, self.my1 - self.my0
        self.main_rgb = pad_layer_inward(
            self.orig[self.my0:self.my1, self.mx0:self.mx1].copy(),
            self.main_alpha[self.my0:self.my1, self.mx0:self.mx1],
            pad_px=10
        )
        self.main_a_roi = self.main_alpha[self.my0:self.my1, self.mx0:self.mx1]
        self.base_y, self.base_x = np.mgrid[0:self.mh, 0:self.mw].astype(np.float32)

        # Coarse stride-4 weight grids for Nikki main rig
        self.stride = 4
        gy, gx = np.mgrid[self.my0:self.my1:self.stride, self.mx0:self.mx1:self.stride].astype(np.float32)
        self.gx, self.gy = gx, gy

        # 1. RIGID HEAD + LACE HEADBAND + WINK FACE (strictly locked 1.0 across entire head/face/earrings!)
        head_soft = poly_mask(H, W, [
            (1920, 620), (2550, 620), (2560, 1140), (2360, 1210), (2040, 1210), (1920, 1080)
        ], blur=36)
        head_hard = poly_mask(H, W, [
            (1960, 650), (2510, 650), (2510, 1110), (2330, 1165), (2070, 1165), (1960, 1050)
        ], blur=8)
        w_head_full = np.maximum(head_soft, head_hard)
        # Keep peace-sign fingers strictly outside head weight!
        hand_excl = poly_mask(H, W, [(2470, 920), (2940, 920), (2940, 1360), (2470, 1360)], blur=14)
        w_head_full = np.clip(w_head_full * (1.0 - hand_excl), 0.0, 1.0)
        self.w_head = w_head_full[self.my0:self.my1:self.stride, self.mx0:self.mx1:self.stride]

        # 2. RIGID PEACE-SIGN GLOVED HAND (strictly locked 1.0 across fingers & lace glove!)
        hand_soft = poly_mask(H, W, [
            (2460, 920), (2940, 920), (2940, 1350), (2640, 1350), (2460, 1220)
        ], blur=26)
        hand_hard = poly_mask(H, W, [
            (2490, 945), (2900, 945), (2900, 1310), (2660, 1310), (2490, 1190)
        ], blur=6)
        w_hand_full = np.maximum(hand_soft, hand_hard)
        self.w_hand = w_hand_full[self.my0:self.my1:self.stride, self.mx0:self.mx1:self.stride]

        # 3. Bare peace-sign forearm bridge (elbow (2910, 1555) -> wrist (2735, 1295))
        forearm_zone = poly_mask(H, W, [
            (2670, 1270), (2940, 1270), (2990, 1600), (2750, 1600)
        ], blur=22)
        # Ramp 0 at elbow y=1560 to 1 at wrist y=1300
        fa_ramp = np.clip((1560.0 - gy) / 260.0, 0.0, 1.0)
        fa_ramp = fa_ramp * fa_ramp * (3.0 - 2.0 * fa_ramp)
        self.w_hand_eff = np.clip(
            np.maximum(self.w_hand, forearm_zone[self.my0:self.my1:self.stride, self.mx0:self.mx1:self.stride] * fa_ramp),
            0.0, 1.0
        )

        # 4. Grounded torso breathing (0 at bottom y=2160, smooth rise to collarbone y=1260)
        self.w_breath = np.clip((2140.0 - gy) / 880.0, 0.0, 1.0)
        self.w_breath = self.w_breath * self.w_breath * (3.0 - 2.0 * self.w_breath)
        # Dampen left-side extended arm behind foreground balloon so balloon connection stays rock solid!
        left_arm_damp = poly_mask(H, W, [(1150, 1500), (1820, 1500), (1820, 2160), (1150, 2160)], blur=45)
        self.w_breath = self.w_breath * (1.0 - 0.72 * left_arm_damp[self.my0:self.my1:self.stride, self.mx0:self.mx1:self.stride])

        # Pre-crop locked foreground balloon ROI for super fast top compositing
        ys, xs = np.where(self.fg_balloon > 0.01)
        self.bx0, self.by0, self.bx1, self.by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        self.b_rgb = self.orig[self.by0:self.by1, self.bx0:self.bx1]
        self.b_a = self.fg_balloon[self.by0:self.by1, self.bx0:self.bx1, None]

    def render_frame(self, frame_idx):
        t = (frame_idx % N_FRAMES) / FPS
        omega = 2.0 * math.pi * t / DURATION

        b = float(BREATH_CURVE(t))
        tilt = float(HEAD_TILT_CURVE(t))
        tilt_lag = float(HEAD_TILT_CURVE((t - 0.35) % DURATION))
        hand_deg = float(HAND_WAVE_CURVE(t))
        dist_sway = float(DISTANT_SWAY_CURVE(t))

        breath_dy = -3.2 * b
        breath_dx = 1.4 * math.sin(omega - 0.4)

        canvas = self.bg_clean.copy()

        # --- Layer 1: Seamless Unidirectional Drifting Clouds BEHIND Locked Bridge ---
        # Shift rightward by exactly 1 full cloud_period (600 px) over 15s (40 px/s, 100% periodic!)
        shift_px = (t / DURATION) * self.cloud_period
        # Build full sky_w horizontally-tiled cloud strip at sub-pixel offset shift_px
        xs_c = (np.arange(self.sky_w, dtype=np.float32) - shift_px) % self.cloud_period
        # Fast linear column interpolation of periodic cloud_field
        x0_i = np.floor(xs_c).astype(np.int32)
        x1_i = (x0_i + 1) % self.cloud_period
        frac = (xs_c - x0_i)[None, :]
        c_strip = self.cloud_field[:, x0_i] * (1.0 - frac) + self.cloud_field[:, x1_i] * frac
        # Composite sunlit cloud highlights subtly & clearly onto open sky behind bridge!
        cloud_alpha = (c_strip * 0.46 * self.sky_m_roi)[:, :, None]
        sky_roi = canvas[self.sky_y0:self.sky_y1, self.sky_x0:self.sky_x1]
        canvas[self.sky_y0:self.sky_y1, self.sky_x0:self.sky_x1] = (
            sky_roi * (1.0 - cloud_alpha) + self.cloud_color[None, None, :] * cloud_alpha
        )

        # --- Layer 2: Distant Beach Figure (Feet Pinned on Sand, Subtle Weight Shift) ---
        dx0, dy0, dx1, dy1 = self.dist_box
        # Pivot at feet (local x=118, y=415 -> global 3568, 1755)
        d_deg = 1.65 * dist_sway
        d_tx = 2.2 * dist_sway
        d_ty = 0.0
        ddx, ddy = rigid_disp(self.dist_bx, self.dist_by, 118.0, 415.0, d_deg, d_tx, d_ty)
        mx_d = self.dist_bx + ddx * self.dist_w
        my_d = self.dist_by + ddy * self.dist_w
        w_drgb = cv2.remap(self.dist_rgb, mx_d, my_d, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        w_da = cv2.remap(self.dist_alpha, mx_d, my_d, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        da3 = w_da[:, :, None]
        canvas[dy0:dy1, dx0:dx1] = canvas[dy0:dy1, dx0:dx1] * (1.0 - da3) + w_drgb * da3

        # --- Layer 3: Nikki's Right Trailing Curls (Independent Back Layer, Sea-Breeze Wave) ---
        s = 4
        cgy, cgx = np.mgrid[self.cy0:self.cy1:s, self.cx0:self.cx1:s].astype(np.float32)
        px_c, py_c = 2470.0, 1420.0
        cdx, cdy = rigid_disp(cgx, cgy, px_c, py_c, 0.7 * tilt_lag, breath_dx * 0.6, breath_dy * 0.6)
        dist_c = np.hypot(cgx - px_c, cgy - py_c)
        u_c = np.clip(dist_c / 680.0, 0.0, 1.2)
        env_c = u_c * u_c
        # Multi-frequency sea breeze (flowing outward/rightward)
        wave_c = (
            10.5 * np.sin(2.0 * omega - 2.6 * u_c - 0.3)
            + 4.2 * np.sin(3.0 * omega - 4.1 * u_c + 1.1)
        )
        cdx = cdx - wave_c * env_c
        cdy = cdy - 0.30 * wave_c * env_c
        cdx_f = cv2.resize(cdx, (self.cw, self.ch), interpolation=cv2.INTER_LINEAR)
        cdy_f = cv2.resize(cdy, (self.cw, self.ch), interpolation=cv2.INTER_LINEAR)
        w_crgb = cv2.remap(self.curls_rgb, self.curls_bx + cdx_f, self.curls_by + cdy_f, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        w_ca = cv2.remap(self.curls_alpha, self.curls_bx + cdx_f, self.curls_by + cdy_f, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        ca3 = w_ca[:, :, None]
        canvas[self.cy0:self.cy1, self.cx0:self.cx1] = canvas[self.cy0:self.cy1, self.cx0:self.cx1] * (1.0 - ca3) + w_crgb * ca3

        # --- Layer 4: Nikki Main Character (Grounded Torso + Rigid Head/Wink + Rigid Peace Hand) ---
        dx_torso = -breath_dx * self.w_breath
        dy_torso = -breath_dy * self.w_breath
        rib_env = np.exp(-((self.gy - 1540.0) ** 2) / (2.0 * 220.0 ** 2)) * self.w_breath
        dx_torso = dx_torso - 0.004 * b * (self.gx - 2210.0) * rib_env

        # Rigid Head + Wink Face around neck pivot (2210, 1185)
        dx_head, dy_head = rigid_disp(self.gx, self.gy, 2210.0, 1185.0, tilt, breath_dx, breath_dy)

        # Rigid Peace-Sign Gloved Hand around wrist pivot (2735, 1295), forearm-constrained
        hand_tx = breath_dx * 0.8 + 2.2 * math.sin(omega + 0.5)
        hand_ty = breath_dy * 0.85 - 1.5 * math.cos(omega - 0.3)
        dx_hand, dy_hand = rigid_disp(self.gx, self.gy, 2735.0, 1295.0, hand_deg, hand_tx, hand_ty)

        # Combine cleanly (head and hand are disjoint regions, both 100% rigid inside their cores!)
        w_body = np.clip(1.0 - self.w_head - self.w_hand_eff, 0.0, 1.0)
        dx = dx_torso * w_body + dx_head * self.w_head + dx_hand * self.w_hand_eff
        dy = dy_torso * w_body + dy_head * self.w_head + dy_hand * self.w_hand_eff

        dx_f = cv2.resize(dx, (self.mw, self.mh), interpolation=cv2.INTER_LINEAR)
        dy_f = cv2.resize(dy, (self.mw, self.mh), interpolation=cv2.INTER_LINEAR)
        mx = self.base_x + dx_f
        my = self.base_y + dy_f

        w_mrgb = cv2.remap(self.main_rgb, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        w_ma = cv2.remap(self.main_a_roi, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        ma3 = w_ma[:, :, None]
        roi = canvas[self.my0:self.my1, self.mx0:self.mx1]
        canvas[self.my0:self.my1, self.mx0:self.mx1] = roi * (1.0 - ma3) + w_mrgb * ma3

        # --- Layer 5: Locked Foreground Green Balloon Tube ON TOP of Left-Side Extended Arm ---
        broi = canvas[self.by0:self.by1, self.bx0:self.bx1]
        canvas[self.by0:self.by1, self.bx0:self.bx1] = broi * (1.0 - self.b_a) + self.b_rgb * self.b_a

        return np.clip(canvas, 0, 255).astype(np.uint8)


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
            print(f"07 frame {i+1}/{N_FRAMES} ({(i+1)/max(el,1e-3):.2f} fps, {el:.1f}s)", flush=True)
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with code {ret}")
    print(f"Rendered {out_mp4} in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-frames", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", default=f"{V3_07}/Nikki-07-v3.mp4")
    args = ap.parse_args()

    rig = Nikki07Rig()
    if args.test_frames:
        f0 = rig.render_frame(0)
        f150 = rig.render_frame(150)
        f300 = rig.render_frame(300)
        f449 = rig.render_frame(449)
        print("07 Seam MAE (449 vs 0):", np.abs(f449.astype(np.float32) - f0.astype(np.float32)).mean().round(4))
        print("07 Static left-balloon MAE (150 vs 0):", np.abs(f150[:1200, :1200].astype(np.float32) - f0[:1200, :1200].astype(np.float32)).mean().round(4))

        # Save 4-frame progression for clouds+bridge, peace-hand, curls+sea, distant figure
        frames = [0, 112, 225, 337]
        rendered = [rig.render_frame(fi) for fi in frames]
        # Clouds & bridge (top-right sky)
        sky_strip = np.hstack([cv2.resize(fr[0:1080, 2100:3840], (640, 400)) for fr in rendered])
        cv2.imwrite(f"{QA_DIR}/test_07_clouds.png", sky_strip)
        # Peace hand + bridge edge
        hand_strip = np.hstack([fr[850:1400, 2400:2960] for fr in rendered])
        cv2.imwrite(f"{QA_DIR}/test_07_hand.png", hand_strip)
        # Right curls + ocean/beach
        curls_strip = np.hstack([fr[1450:2100, 2450:3080] for fr in rendered])
        cv2.imwrite(f"{QA_DIR}/test_07_curls.png", curls_strip)
        # Distant figure
        dist_strip = np.hstack([fr[1350:1820, 3420:3700] for fr in rendered])
        cv2.imwrite(f"{QA_DIR}/test_07_distant.png", dist_strip)
        print("Saved 07 test QA strips.")
    if args.render:
        render_video(rig, args.out)


if __name__ == "__main__":
    main()
