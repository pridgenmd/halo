"""Receiver-fixed heel and sharp-point view for blind stock-needle review."""
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from .stock_episode import world, features
from .teaching_candidates import FONTS, view, layout_hash, imageio
from measurements import p, centerline, rotation

W, H = 800, 390
FPS = 15


def needle_pose(env):
    pos, quat = p.getLinkState(env.obj_id, 0)[4:6]
    return np.array(pos), np.array(quat)


def unit(x):
    return x / np.linalg.norm(x)


def receiver(env):
    arm=env.psm2
    heel, q=p.getLinkState(arm.body,arm.EEF_LINK_INDEX)[4:6]
    heel=np.array(heel)
    # Both jaw revolute joints have zero offset from the receiver yaw link.
    for link in (6,7):
        assert np.linalg.norm(heel-p.getLinkState(arm.body,link)[4]) < 1e-5
    tip=np.array(p.getLinkState(arm.body,arm.TIP_LINK_INDEX)[4])
    return heel, rotation(q), tip


def camera(env, arc):
    heel, palm, tip = receiver(env)
    origin, quat = needle_pose(env)
    axes=rotation(quat)
    bite=origin+axes@centerline(arc)
    point=origin+axes@centerline(0)
    jaw=unit(sum(rotation(p.getLinkState(env.psm2.body,j)[5])[:,1] for j in (6,7)))
    assert jaw @ (tip-heel)>0
    normal=np.cross(jaw,point-bite)
    if np.linalg.norm(normal)<1e-7:
        normal=np.cross(jaw,palm[:,0])
    normal=unit(normal)
    if normal[2]<0:
        normal=-normal
    up=unit(np.cross(normal,jaw))
    # The two measured vectors lie in the image plane at the review endpoint.
    # Center on the jaw hinge and arc bounding box with the same scale for all cases.
    arc_points=np.array([origin+axes@centerline(f) for f in np.linspace(0,1,41)])
    landmarks=np.vstack([arc_points,heel,tip])-heel
    x=landmarks@jaw
    y=landmarks@up
    center=((min(x)+max(x))/2)*jaw+((min(y)+max(y))/2)*up
    return palm.T@normal, palm.T@up, palm.T@center


def inset(env, rig):
    heel, palm, jawtip=receiver(env)
    normal,up,offset=(palm@v for v in rig)
    origin, quat=needle_pose(env)
    point=origin+rotation(quat)@centerline(0)
    # Track just the receiver so the pre-contact needle motion stays visible.
    center=heel+offset
    cam=p.computeViewMatrix(center+1.55*normal,center,up)
    proj=p.computeProjectionMatrixFOV(10.8, W/H, .01, 10)
    rgba=p.getCameraImage(W,H,viewMatrix=cam,projectionMatrix=proj,
        renderer=p.ER_TINY_RENDERER,shadow=1,lightDirection=[4,-2,7],lightAmbientCoeff=.5,
        lightDiffuseCoeff=.55,lightSpecularCoeff=.15,flags=p.ER_NO_SEGMENTATION_MASK)[2]
    image=Image.fromarray(np.asarray(rgba,dtype=np.uint8).reshape(H,W,4)[:,:,:3])
    matrix=np.array(proj).reshape(4,4,order="F")@np.array(cam).reshape(4,4,order="F")
    def xy(pos):
        uv=matrix@np.r_[pos,1.]
        return np.array([(1+uv[0]/uv[3])*W/2,(1-uv[1]/uv[3])*H/2])
    return image, xy(heel), xy(jawtip), xy(point)


def marker(draw, loc, text, offset):
    point=np.array(loc)
    end=point+offset
    side=1 if offset[0]>0 else -1
    label=end+[side*7,0]
    anchor="lm" if side==1 else "rm"
    # Thin open ring leaves the landmark visible.
    draw.line([tuple(point+unit(np.array(offset))*6),tuple(end)],fill="#f8faf8",width=4)
    draw.line([tuple(point+unit(np.array(offset))*6),tuple(end)],fill="#285964",width=2)
    x,y=point
    draw.ellipse([x-4,y-4,x+4,y+4],outline="#135967",width=2)
    font=FONTS[18]
    l,t,r,b=draw.textbbox(tuple(label),text,font=font,anchor=anchor)
    draw.rounded_rectangle((l-4,t-4,r+4,b+4),3,fill="#f8faf7")
    draw.text(tuple(label),text,font=font,anchor=anchor,fill="#153d43")


def frame(env, label, rig, time, still=False):
    out=Image.new("RGB",(W,708),"#f8f9f6"); draw=ImageDraw.Draw(out)
    draw.text((14,4),(label+"   Receiving grip").strip(),font=FONTS[21],fill="#132f37")
    draw.text((W-14,6),"Settled grip" if still else f"{time:.1f} s  ·  half speed",
              anchor="ra",font=FONTS[18],fill="#132f37")
    pos,quat=needle_pose(env)
    overview,_=view(env,W,241,pos+rotation(quat)@[-.043,0,0],[.476,-.105,.063],29)
    out.paste(overview,(0,35))
    draw.text((14,283),"Receiver close-up",font=FONTS[21],fill="#132f37")
    side,heel,tip,point=inset(env,rig)
    d=ImageDraw.Draw(side)
    marker(d,heel,"Heel",[-57,42])
    if still:
        if not (8<point[0]<W-8 and 8<point[1]<H-8):
            raise ValueError("Point outside review view")
        marker(d,point,"Needle point",[45, 26 if point[1]<H/2 else -26])
    out.paste(side,(0,318))
    return np.asarray(out)



def render_segment(seed, records, output, *, start, cutoff, sample, label=""):
    """Check all post-action states, then render a half-speed clip ending at the named grip."""
    if not 1 <= start <= cutoff <= len(records):
        raise ValueError("Invalid grip film boundaries")
    with world(seed) as (env, obs):
        for turn, row in enumerate(records, 1):
            obs, _, _, _ = env.step(np.array(row["action"]))
            if layout_hash(obs) != row["observation_sha256"]:
                raise ValueError(f"Grip replay diverged at {turn}")
            if turn == cutoff:
                geo = features(env)
                if (not geo["bilateral"] or geo["arc_fraction"] != sample["arc_fraction"] or
                    geo["bite_to_point_to_jaw_deg"] != sample["bite_to_point_vs_jaw_deg"]):
                    raise ValueError("Film and scored grip differ")
                rig = camera(env, geo["arc_fraction"])
    with world(seed) as (env, obs), imageio.get_writer(output, fps=FPS, codec="libx264",
            macro_block_size=1, ffmpeg_params=["-crf","18","-movflags","+faststart"]) as film:
        for turn, row in enumerate(records[:cutoff], 1):
            count = 0
            native = p.stepSimulation
            def advance():
                nonlocal count
                native()
                count += 1
                if turn >= start and count % 8 == 0:
                    film.append_data(frame(env, label, rig, (turn-1+count/48)/5))
            with patch.object(p, "stepSimulation", advance):
                obs, _, _, _ = env.step(np.array(row["action"]))
            if count != 48 or layout_hash(obs) != row["observation_sha256"]:
                raise ValueError(f"Filmed physics diverged at {turn}")
        still = frame(env, label, rig, 0, still=True)
        for _ in range(3*FPS):
            film.append_data(still)
