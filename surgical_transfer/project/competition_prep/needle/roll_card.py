"""Render two assisted development holds from one fixed, gravity-upright camera."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pybullet as p

from measurements import centerline, imposed_hold, rotation, unit


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    from matplotlib import get_data_path
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / name), size)


def panel(env, target, palm):
    # Fix the camera from the reference (pre-installation) jaw pose; both panels
    # use exactly the same camera and scale. Gravity up maps to screen up.
    side = palm[:, 1].copy()
    side[2] = 0.
    eye = target - .53 * unit(side)
    view = p.computeViewMatrix(eye, target, [0., 0., 1.])
    proj = p.computeProjectionMatrixFOV(44, 1.15, .018, 20)
    w, h = 690, 600
    raw = p.getCameraImage(w, h, viewMatrix=view, projectionMatrix=proj, shadow=1,
                           lightDirection=[2, -3, 8], renderer=p.ER_TINY_RENDERER,
                           flags=p.ER_NO_SEGMENTATION_MASK)[2]
    im = Image.fromarray(np.asarray(raw, dtype=np.uint8).reshape(h,w,4)[:,:,:3]).convert("RGB")
    pos, q = p.getLinkState(env.obj_id, 0)[4:6]
    mat = np.array(proj).reshape(4,4, order="F") @ np.array(view).reshape(4,4, order="F")
    tip = np.asarray(pos) + rotation(q) @ centerline(0)
    clip = mat @ np.r_[tip, 1]
    x, y = ((1 + clip[0]/clip[3])*w/2, (1 - clip[1]/clip[3])*h/2)
    if not (10 <= x < w-10 and 10 <= y < h-10):
        raise ValueError("Point out of view")
    draw = ImageDraw.Draw(im)
    color = "#ec683e"
    draw.ellipse((x-8,y-8,x+8,y+8), outline=color, width=3)
    lx = x + 23 if x < w/2 else x - 84
    ly = y - 44 if y > h/2 else y + 19
    draw.line((x,y + (-9 if ly < y else 9),lx+28,ly+12), fill=color, width=3)
    draw.rounded_rectangle((lx,ly,lx+61,ly+28), radius=5, fill="#1b3643")
    draw.text((lx+8,ly+2),"Point",font=font(18,True),fill="white")
    return im, (tuple(view),tuple(proj))


def make(out):
    panels = []
    for roll in (90,270):
        report = imposed_hold(roll, lambda *args: panels.append(panel(*args)))
        if not report["final_three_historical_usable"]:
            raise ValueError("Demonstration no longer retained")
    if panels[0][1] != panels[1][1]:
        raise ValueError("Camera changed between poses")
    sheet = Image.new("RGB",(1396,726),"#eef3f3")
    draw = ImageDraw.Draw(sheet)
    draw.text((14,9),"Which loaded needle would you present?",font=font(32,True),fill="#193342")
    for k, (frame, _) in enumerate(panels):
        x = 8 + 690*k + 8*k
        sheet.paste(frame,(x,88))
        draw.text((x+5,56), "Pose "+("D" if k==0 else "E"),font=font(22,True),fill="#274853")
    draw.text((14,695),"Both grips are near 60% of the arc. The fixed camera keeps gravity upward. Orange marks the pointed end.",
              font=font(18),fill="#284650")
    with out.open("xb") as handle:
        sheet.save(handle, format="PNG")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_png", type=Path)
    make(parser.parse_args().new_png)
