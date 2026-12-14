"""Fixed simulated endoscope view, aimed at the nominal workspace, independent of layout."""
import numpy as np
import pybullet as p

WIDTH, HEIGHT = 640, 480
VIEW = p.computeViewMatrixFromYawPitchRoll([2.875, 0, 3.64], 1.02, 90, -35, 0, 2)
PROJECTION = p.computeProjectionMatrixFOV(43, WIDTH / HEIGHT, 0.04, 20)

def rgb():
    rgba = p.getCameraImage(WIDTH, HEIGHT, viewMatrix=VIEW, projectionMatrix=PROJECTION,
                            shadow=1, lightDirection=(10,0,10), renderer=p.ER_TINY_RENDERER,
                            flags=p.ER_NO_SEGMENTATION_MASK)[2]
    return np.ascontiguousarray(np.asarray(rgba, dtype=np.uint8).reshape(HEIGHT,WIDTH,4)[:, :, :3])

def calibration():
    # Pixel projection P maps homogeneous unscaled world mm to pixel x, y after dividing by w.
    view = np.array(VIEW).reshape(4,4,order="F")
    proj = np.array(PROJECTION).reshape(4,4,order="F")
    viewport = np.array([[WIDTH/2,0,0,WIDTH/2], [0,-HEIGHT/2,0,HEIGHT/2], [0,0,0,1]])
    return (viewport @ proj @ view @ np.diag([.005,.005,.005,1])).round(8).tolist()



ARMS = ("psm1", "psm2")

def robot_measurements(env):
    import pybullet as p
    result={}
    for name,arm in zip(ARMS,(env.psm1,env.psm2)):
        pos,quat=arm.pose_rcm2world(arm.get_current_position(),"tuple")
        tip=p.getLinkState(arm.body,arm.TIP_LINK_INDEX)[4]
        result[name]=dict(eef_mm=(np.asarray(pos)*200).round(3).tolist(),
                          tip_mm=(np.asarray(tip)*200).round(3).tolist(),
                          euler_deg=np.rad2deg(p.getEulerFromQuaternion(quat)).round(3).tolist(),
                          jaw_deg=round(float(np.rad2deg(arm.get_current_jaw_position())),3))
    return result
