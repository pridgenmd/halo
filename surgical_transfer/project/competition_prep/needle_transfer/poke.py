"""Geometric first-contact test against the rendered 3 mm-radius sphere."""
from functools import lru_cache
import numpy as np

from .stock_episode import dev
from .criteria import MIN_POKE_DEPTH_MM
from measurements import p, rotation

RADIUS = 3.0
MIN_DEPTH = MIN_POKE_DEPTH_MM
MAX_DEPTH = 1.5


@lru_cache(maxsize=1)
def needle_mesh():
    path = dev.SIBLING / "upstream/surrol/assets/needle/meshes/needle_40mm.obj"
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields[:1] == ["v"]:
            vertices.append(list(map(float, fields[1:4])))
        if fields[:1] == ["f"]:
            faces.append([int(x.split("/")[0])-1 for x in fields[1:]])
    vertices = np.array(vertices)*1000
    faces = np.array(faces)
    if not np.allclose(vertices[0], [0,-20,0]):
        raise ValueError("Sharp apex of the pinned mesh changed")
    tri = vertices[faces]
    edges = np.roll(tri,-1,axis=1)-tri
    normals = np.cross(edges[:,0],edges[:,1])
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    return tri, edges, (edges*edges).sum(axis=2), normals, (faces!=0).all(axis=1)


def distances(point):
    """Exact distance from a local point to each triangle, in task millimeters."""
    tri, edges, lengths, normals, shaft = needle_mesh()
    v = point-tri
    within = (np.einsum("fkj,fj->fk",np.cross(edges,v),normals) >= -1e-10).all(axis=1)
    u = np.clip((edges*v).sum(axis=2)/lengths,0,1)
    d = np.linalg.norm(v-u[:,:,None]*edges,axis=2).min(axis=1)
    plane = abs((normals*v[:,0]).sum(axis=1))
    d = np.where(within,plane,d)
    return d.min(), d[shaft].min()


class Poke:
    def __init__(self, min_depth=None):
        self.min_depth = MIN_DEPTH if min_depth is None else min_depth
        self.approach = None
        self.entry = None
        self.entry_axis = None
        self.entry_angle = None
        self.entry_elevation = None
        self.shaft_gap = float("inf")
        self.failures = set()
        self.depth = 0.
        self.peak_depth = 0.

    def observe(self, env, goal, independent):
        pos, q = p.getLinkState(env.obj_id,0)[4:6]
        axes = rotation(q)
        local_ball = axes.T @ ((goal-pos)*(1000/env.SCALING))
        rel = axes @ (np.array([0.,-20.,0.])-local_ball)
        tangent = axes[:,0]
        distance = np.linalg.norm(rel)
        self.depth = RADIUS-distance
        mesh, shaft = distances(local_ball)
        self.shaft_gap = min(self.shaft_gap, shaft-RADIUS)
        if shaft < RADIUS:
            self.failures.add("shaft entered sphere")
        if self.entry is None:
            if mesh < RADIUS-0.02 and distance > RADIUS+0.02:
                self.failures.add("needle surface entered ahead of apex")
            if distance >= RADIUS+2:
                self.approach = rel
            if self.depth >= 0:
                self.entry, self.entry_axis = rel, tangent.copy()
                if not independent or self.approach is None:
                    self.failures.add("entry before independent approach")
                else:
                    motion = rel-self.approach
                    motion /= max(np.linalg.norm(motion),1e-12)
                    self.entry_angle = float(np.degrees(np.arccos(np.clip(motion@tangent,-1,1))))
                    self.entry_elevation = float(np.degrees(np.arcsin(np.clip(motion[2],-1,1))))
                    if (self.entry_angle > 30 or self.entry_elevation < 45 or
                            rel[2] > -0.7*RADIUS or motion @ (-rel/max(distance,1e-12)) < 0.8):
                        self.failures.add("entry was not an upward point-first stroke from below")
        if self.entry is not None:
            self.peak_depth = max(self.peak_depth,self.depth)
            displacement = rel-self.entry
            lateral = displacement - self.entry_axis*(displacement@self.entry_axis)
            if np.linalg.norm(lateral)>0.6 or self.depth < self.peak_depth-0.25 or self.depth > MAX_DEPTH:
                self.failures.add("sweep, withdrawal or excessive depth after entry")
        return self.entry is not None and not self.failures and self.min_depth <= self.depth <= MAX_DEPTH

    def report(self):
        return dict(min_depth_mm=self.min_depth, entry_angle_to_point_tangent_deg=self.entry_angle, entry_elevation_deg=self.entry_elevation,
                    final_depth_below_surface_mm=float(self.depth), peak_penetration_mm=float(self.peak_depth),
                    minimum_shaft_surface_clearance_mm=float(self.shaft_gap), disqualifications=sorted(self.failures))


def command(env, obs, tick, action):
    """Privileged teaching trajectory after the exchange, with tick numbered from one."""
    pos, q = p.getLinkState(env.obj_id,0)[4:6]
    axes = rotation(q)
    tangent = axes[:,0]
    tip = pos - .02*env.SCALING*axes[:,1]
    rel = (tip-obs["desired_goal"])*(1000/env.SCALING)
    if tick <= 40:
        # Lower beside the ball before lining up underneath it.
        target = -8*tangent
        target[1] = 15
    elif tick <= 44:
        target = -8*tangent
    else:
        target = -max(2.,8.-1.5*(tick-44))*tangent
    action[5:8] = np.clip((target-rel)/10,-.7,.7)
