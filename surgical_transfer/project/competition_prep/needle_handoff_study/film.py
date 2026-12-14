"""Re-render the 50 native actions, including real intermediate physics samples."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import imageio.v2 as io
from PIL import Image, ImageDraw

from handoff import HERE, centerline, episode, features, layout_hash, np, p, rotation, telemetry
from roll_card import font

WIDTH, HEIGHT = 880, 720
FONTS = {s:font(s,bold) for s,bold in ((16,False),(18,False),(21,True),(25,True))}
INK, MUTED = "#132f37", "#41575b"
POINT, CONTACT = "#b94121", "#007568"


def view(env, width, height, target, offset, fov):
    pos, q = p.getLinkState(env.obj_id, 0)[4:6]
    axes = rotation(q)
    cam = p.computeViewMatrix(np.asarray(target)+offset,target,[0,0,1])
    proj = p.computeProjectionMatrixFOV(fov,width/height,.012,20)
    rgb = p.getCameraImage(width,height,viewMatrix=cam,projectionMatrix=proj,shadow=1,
                           renderer=p.ER_TINY_RENDERER,lightDirection=[4,-2,7],
                           lightAmbientCoeff=.48,lightDiffuseCoeff=.55,lightSpecularCoeff=.15,
                           flags=p.ER_NO_SEGMENTATION_MASK)[2]
    im = Image.fromarray(np.asarray(rgb,dtype=np.uint8).reshape(height,width,4)[:,:,:3])
    matrix = np.array(proj).reshape(4,4,order="F") @ np.array(cam).reshape(4,4,order="F")
    def xy(fraction):
        uv = matrix @ np.r_[pos + axes @ centerline(fraction), 1]
        return (1+uv[0]/uv[3])*width/2, (1-uv[1]/uv[3])*height/2
    return im, xy


def panel(env, time, tick, phase):
    geometry = features(env)
    pos, q = p.getLinkState(env.obj_id,0)[4:6]
    center = np.array(pos) + rotation(q)@[-.043,0,0]
    wide,_ = view(env,WIDTH,222,[2.875,.025,3.624],[.92,-.20,.41],44)
    close,xy = view(env,WIDTH,319,center,[.476,-.105,.063],27)
    overlay=ImageDraw.Draw(close)
    def mark(f, color, radius):
        x,y=xy(f)
        overlay.ellipse((x-radius,y-radius,x+radius,y+radius),outline="#f9fbf9",width=5)
        overlay.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=3)
    mark(0,POINT,7)
    if geometry["bilateral"]:
        mark(geometry["arc_fraction"], CONTACT,7)
    frame = Image.new("RGB",(WIDTH,HEIGHT),"#f8f9f6")
    d=ImageDraw.Draw(frame)
    names = {"reset":"Needle starts in the donor", "stock approach":"Bring the instruments together",
             "present and back receiver away":"Present the needle and turn the open receiver",
             "align open receiver":"Align the open receiver", "insert open receiver":"Advance the open jaws",
             "close receiver":"Close the receiver at the chosen site",
             "open donor without translating":"Open the donor while the receiver holds still",
             "separate and carry":"Separate the instruments and carry the needle"}
    d.text((14,6),names[phase],font=FONTS[25],fill=INK)
    d.text((WIDTH-105,11),f"{time:4.1f} s",font=FONTS[21],fill=INK)
    frame.paste(wide,(0,43))
    d.text((14,271),"Needle close-up",font=FONTS[21],fill=INK)
    d.text((207,274),"Orange ring = point       Green ring = two-jaw contact",font=FONTS[18],fill=MUTED)
    frame.paste(close,(0,303))
    if geometry["bilateral"]:
        text=f"Receiver contact    {100*geometry['arc_fraction']:.1f}% from point      {geometry['jaw_tangent_acute_deg']:.1f}° across shaft"
    else:
        text="Receiver contact    Both jaws have yet to contact the needle"
    d.text((14,634),text,font=FONTS[21],fill=INK)
    d.text((14,679),"Stock assisted grasp  ·  Fixed overview and gravity-upright tracking close-up  ·  Native simulation",font=FONTS[16],fill=MUTED)
    return frame


def build(out):
    tape = HERE/"tapes/present-0.json"
    data = json.loads(tape.read_text())
    out.mkdir(parents=True,exist_ok=False)
    video = out/"native-handoff.mp4"
    c = 0
    continuous = {}
    last_origin = None
    with episode(data["seed"]) as (env,obs), io.get_writer(video,fps=10,codec="libx264",macro_block_size=1,
        ffmpeg_params=["-pix_fmt","yuv420p","-crf","16","-preset","fast","-movflags","+faststart"]) as writer:
        if layout_hash(obs)!=data["reset_sha256"]:
            raise ValueError("Reset digest changed")
        writer.append_data(np.asarray(panel(env,0,0,"reset")))
        for row in data["ticks"]:
            n=0
            native=p.stepSimulation
            def advance():
                nonlocal n,c,last_origin
                native()
                n+=1
                c+=1
                if row["tick"] >= 27:
                    audit = telemetry(env, obs)
                    origin = np.array(p.getLinkState(env.obj_id,0)[4])*200
                    for label, ok in (("receiver_only",audit["receiver_only"]),
                                      ("receiver_only_both_pads",audit["receiver_only"] and len(audit["receiver_jaw_contacts"]) == 2),
                                      ("separated_receiver_only",audit["receiver_only"] and audit["donor_jaw_deg"] > 20 and audit["tip_gap_mm"] >= 40)):
                        if not ok:
                            continuous.pop(label,None)
                        elif label not in continuous:
                            continuous[label] = dict(first_physics_step=c, origin_mm=origin.tolist())
                    last_origin = origin
                if n==24:
                    frame=panel(env,(row["tick"]-.5)/5,row["tick"],row["phase"])
                    writer.append_data(np.asarray(frame))
            with patch.object(p,"stepSimulation",advance), patch.object(p,"resetBasePositionAndOrientation",side_effect=AssertionError("post-reset teleport")), patch.object(p,"resetBaseVelocity",side_effect=AssertionError("post-reset impulse")):
                obs, _, _, info=env.step(np.array(row["action"]))
            packet=np.concatenate([obs[key] for key in sorted(obs)]).astype("<f8").tobytes()
            if (n!=48 or sha256(packet).hexdigest()!=row["observation_sha256"] or
                features(env)!=row["geometry"] or telemetry(env,obs)!=row["audit"] or bool(info["is_success"])!=row["stock_goal"]):
                raise ValueError(f"Native replay mismatch at tick {row['tick']}")
            frame=panel(env,row["tick"]/5,row["tick"],row["phase"])
            writer.append_data(np.asarray(frame))
            if row["tick"] in (27,33,50):
                frame.save(out/f"tick-{row['tick']}.png")
    meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=width,height,r_frame_rate,nb_frames","-of","json",str(video)]))["streams"][0]
    if meta != {"width":WIDTH,"height":HEIGHT,"r_frame_rate":"10/1","nb_frames":"101"}:
        raise ValueError(f"Unexpected native movie properties {meta}")
    receipt=dict(source=tape.name,tape_sha256=sha256(tape.read_bytes()).hexdigest(), native_ticks=c, endpoint_observations_verified=50,
                 rendered_postreset_frames=100, stream=meta, clip_sha256=sha256(video.read_bytes()).hexdigest())
    if set(continuous) != {"receiver_only","receiver_only_both_pads","separated_receiver_only"}:
        raise ValueError("Missing carried endpoint in native trace")
    receipt["uninterrupted_ending_runs_240Hz"] = {
        key: dict(first_physics_step=x["first_physics_step"],samples=c-x["first_physics_step"]+1,
                  seconds=(c-x["first_physics_step"]+1)/240,
                  needle_origin_net_motion_mm=float(np.linalg.norm(last_origin-x["origin_mm"])))
        for key,x in continuous.items()}
    (out/"film-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_folder",type=Path)
    build(parser.parse_args().new_folder)
