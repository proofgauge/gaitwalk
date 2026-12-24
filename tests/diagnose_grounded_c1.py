"""Independent civilian-only ankle-support interior continuity witness.

Run against original 577c2cbc source. No render/video/audio, file writes,
or actual-person motion claims. The fixture is canonical casual-stroll.
"""
from __future__ import annotations

import json
import math

import numpy as np
from gaitwalk.figure import foot_polygons
from gaitwalk.grounded import GroundedWalk
from gaitwalk.presets import get_preset
from gaitwalk.rig import PROP, build_locomotion_pose, foot_track, rot


def inspect():
    style=get_preset("casual-stroll").style
    g=GroundedWalk(style)
    def angle(phi):
        return math.radians(float(foot_track(phi,style)[1]))
    def ankle_world(phi):
        leg=g.pose(phi).legs["near"]
        return leg.ankle+np.array([phi*style.stride,0.])
    def find_angle(q,a,b):
        lo,hi=float(a),float(b);fa=angle(lo)-q;fb=angle(hi)-q
        if fa*fb>=0.:return None
        for _ in range(50):
            m=(lo+hi)/2.;fm=angle(m)-q
            if (fm<0.)==(fa<0.):lo,fa=m,fm
            else:hi=m
        return .5*(lo+hi)

    active_cuts=[float(g.shoe.cuts[i]) for i in range(1,len(g.shoe.cuts)-1)
                 if not np.array_equal(g.shoe.active[i-1],g.shoe.active[i])]
    duty=style.duty
    ranges=(("stance_heel_roll",0.,.16*duty),
            ("stance_toe_roll",.62*duty,np.nextafter(duty,0.)),
            ("swing_initial",duty,duty+.45*(1.-duty)),
            ("swing_final",duty+.60*(1.-duty),np.nextafter(1.,0.)))
    crossings=[]
    for th in active_cuts:
        for tag,a,b in ranges:
            q=find_angle(th,a,b)
            if q is None or q-a<1e-8 or b-q<1e-8:continue
            eps=1e-6
            c0=g.shoe.material_contact(angle(q-eps));c1=g.shoe.material_contact(angle(q+eps))
            if np.array_equal(c0,c1):continue
            rate=(angle(q+eps)-angle(q-eps))/(2.*eps/style.cycle_hz)
            predicted=-(rot(c1,th)[0]-rot(c0,th)[0])*rate
            data=[]
            for e in (1e-5,1e-6,1e-7):
                p=ankle_world(q)
                a0=ankle_world(q-e);p1=ankle_world(q+e)
                v0=(p-a0)/(e/style.cycle_hz);v1=(p1-p)/(e/style.cycle_hz)
                data.append({"phase_epsilon":e,
                             "horizontal_velocity_jump":float(v1[0]-v0[0]),
                             "vertical_velocity_jump":float(v1[1]-v0[1]),
                             "centered_position_span":float(np.linalg.norm(p1-a0))})
            crossings.append({"phase":q,"part":tag,"pitch_deg":math.degrees(th),
                "predicted_vertical_velocity_jump_stature_s":float(predicted),
                "one_sided":data})
    groups={};floor_error=bone_error=root_error=0.
    for phi in np.arange(720)/720.:
        p=g.pose(float(phi));old=build_locomotion_pose(float(phi),style)
        root_error=max(root_error,float(np.linalg.norm(p.hip-old.hip+[0.,g.height_offset])))
        for side,leg in p.legs.items():
            actual=float(np.min(np.concatenate(foot_polygons(leg))[:,1]))
            floor_error=max(floor_error,abs(actual-leg.sole_y))
            bone_error=max(bone_error,abs(np.linalg.norm(leg.knee-leg.hip)-PROP.thigh),
                           abs(np.linalg.norm(leg.ankle-leg.knee)-PROP.shin))
            if leg.contact:
                c=g.shoe.material_contact(math.radians(leg.pitch))
                cyc=math.floor(phi+(0. if side=="near" else .5))
                world=leg.ankle+np.array([phi*style.stride,0.])+rot(c,math.radians(leg.pitch))
                groups.setdefault((side,cyc,*c),[]).append(world)
    return {
        "source_candidate":"577c2cbc67a644ad35e7c7bd78e109c07ef89484",
        "canonical_civilian_only":True,
        "actual_phase_count":720,"actual_floor_error_max":floor_error,
        "actual_bone_error_max":bone_error,"constant_root_drop_error_max":root_error,
        "same_material_world_station_drift_max":max(float(np.linalg.norm(np.array(x)-x[0],axis=1).max()) for x in groups.values()),
        "active_support_switch_angle_count":len(active_cuts),
        "actual_internal_crossings":crossings,
        "positions_continuous_is_not_C1":True}

if __name__=="__main__":
    print(json.dumps(inspect(),indent=2,allow_nan=False))
