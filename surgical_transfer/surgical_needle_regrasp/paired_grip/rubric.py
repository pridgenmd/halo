"""Viewer/evaluator only. Receiver collision contacts are sampled after each native step."""
import math
import numpy as np
import pybullet as p

def rotation(q):
    return np.array(p.getMatrixFromQuaternion(q)).reshape(3,3)

def centerline(f):
    """Scaled local coordinates, a 20 task mm radius semicircle at scale five."""
    theta=math.pi*f
    return .1*np.array([-math.sin(theta),-math.cos(theta),0])

def fraction(x):
    theta=math.atan2(-x[0],-x[1])
    # Contact on the convex end cap can extend past a semicircle endpoint.
    if theta<0:return 0.0 if x[1]<0 else 1.0
    return theta/math.pi

def acute(a,b):
    return math.degrees(math.acos(np.clip(abs(np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b)),0,1)))

def analyze(points, axes):
    by={str(j):[fraction(q) for q in pts] for j,pts in points.items() if pts}
    f=None if not by else float(np.mean([np.median(v) for v in by.values()]))
    angle=normal=None
    if f is not None:
        theta=math.pi*f
        axis=np.add(*axes)
        angle=acute(axis,[-math.cos(theta),math.sin(theta),0])
        normal=acute(axis,[0,0,1])
    central=len(by)==2 and all(1/3<=np.median(v)<=2/3 for v in by.values())
    return dict(finger_arc_fractions=by,bite_fraction=f,
                tangent_angle_deg=angle,plane_normal_angle_deg=normal,
                central_bilateral=bool(central),crosswise=bool(angle is not None and angle>=70))

def measure(env):
    pos,quat=p.getLinkState(env.obj_id,0)[4:6] # zero-offset fixed waypoint, original mesh frame (not COM)
    R=rotation(quat)
    points={j:[] for j in (6,7)}
    for c in p.getContactPoints(env.psm2.body,env.obj_id):
        if c[3] in points:points[c[3]].append(R.T@(np.asarray(c[6])-pos))
    axes=[R.T@rotation(p.getLinkState(env.psm2.body,j)[5])[:,1] for j in points]
    return analyze(points,axes)

def qualify(audit,geom):
    possession=audit['receiver_only'] and audit['donor_jaw_deg']>20 and audit['tip_gap_mm']>=40
    return possession, possession and geom['central_bilateral'] and geom['crosswise']
