# Local exact branch diagnostic. It only uses the canonical casual-stroll
# preset and explicit invalid civilian input controls.
import math,json
import numpy as np
from types import SimpleNamespace
from gaitwalk import rig,figure,presets,grounded,render
M=SimpleNamespace(rig=rig,figure=figure,presets=presets,grounded=grounded,render=render)
s=M.presets.PRESETS["casual-stroll"].style;p=M.rig.PROP;G=M.grounded.GroundedWalk(s);clock=G.pitch_clock
# Reference ankle vertical position at identical old pitch time, using
# unchanged geometric support and original swing envelope. No new body
# solver is needed to prove the old material-support slope jump.
def old_y(psi):
 _,pitch,contact=M.rig.foot_track(psi,s)
 u=(psi%1-s.duty)/(1-s.duty)
 lift=0. if contact else (s.clearance+s.knee_lift)*math.sin(math.pi*u)**2
 return lift-G.shoe.height(math.radians(float(pitch)))
def new_y(psi):
 return float(G.foot(psi,"near")[1][1])
rows=[]
for phi in clock.interior_switch_phases:
 d={"phase":phi,"pitch_deg":clock.pitch(phi),"kind":"stance" if phi<s.duty else "swing"}
 for label,F in [("old",old_y),("retimed",new_y)]:
  eps=1e-6
  a=(F(phi)-F(phi-eps))/(eps/s.cycle_hz);b=(F(phi+eps)-F(phi))/(eps/s.cycle_hz)
  d[label+"_vy_left"]=a;d[label+"_vy_right"]=b;d[label+"_velocity_jump"]=abs(b-a)
  d[label+"_velocity_jump_eps1e7"]=abs((F(phi+1e-7)-2*F(phi)+F(phi-1e-7))/(1e-7/s.cycle_hz))
 rows.append(d)
N=16384;ph=np.arange(N)/N;dt=1/N/s.cycle_hz
old=np.deg2rad(np.asarray(M.rig.foot_track(ph,s)[1]));new=np.deg2rad(np.array([clock.pitch(float(t)) for t in ph]))
def rates(x):return dict(max_angular_speed_rad_s=float(np.max(abs(np.roll(x,-1)-x))/dt),
 max_angular_accel_rad_s2=float(np.max(abs(np.roll(x,-1)-2*x+np.roll(x,1)))/(dt**2)))
print(json.dumps(dict(phase="support_switch_time_reparameterization",original_actual_switch_angles=clock.switch_angles,number_of_switch_crossings=len(rows),stance_crossings=sum(a["kind"]=="stance" for a in rows),
 old_max_velocity_jump=max(a["old_velocity_jump"] for a in rows),retimed_max_velocity_jump=max(a["retimed_velocity_jump"] for a in rows),
 old_pitch_rates=rates(old),retimed_pitch_rates=rates(new),retimed_exact_max_angular_speed_bound=max(clock.stance_rate,clock.swing_rate)*s.cycle_hz,
 retimed_exact_max_angular_accel_bound=clock.max_accel*s.cycle_hz**2,
 min_clock_knot_interval_s=min(b-a for a,b in zip(clock.times,clock.times[1:]))/s.cycle_hz,
 max_pitch_change_deg=float(np.max(abs(np.rad2deg(new-old)))),height_plan=G.height_plan,witnesses=rows)),flush=True)
mins=[];slip=[];bone=[];yd=[];n=720;ep=1e-6
for phi in np.arange(n)/n:
 q=G.pose(float(phi));qd=G.pose(float(phi-ep));qu=G.pose(float(phi+ep));yd.append(q.hip[1])
 for side,f in q.legs.items():
  bone.extend([abs(np.linalg.norm(f.knee-f.hip)-p.thigh),abs(np.linalg.norm(f.ankle-f.knee)-p.shin)])
  if f.contact:
   mins.append(float(np.concatenate(M.figure.foot_polygons(f))[:,1].min()))
   if qd.legs[side].contact and qu.legs[side].contact:
    cc=G.shoe.material_contact(math.radians(f.pitch))
    a=qd.legs[side];b=qu.legs[side]
    a0=a.ankle+np.array([(phi-ep)*s.stride,0])+M.rig.rot(cc,math.radians(a.pitch))
    b0=b.ankle+np.array([(phi+ep)*s.stride,0])+M.rig.rot(cc,math.radians(b.pitch))
    slip.append(abs((b0-a0)[0]/(2*ep/s.cycle_hz)))
print(json.dumps(dict(phase="retimed_exact_contact_and_pose",n=n,stance_samples=len(mins),max_stance_y_error=float(max(abs(np.array(mins)))),max_same_material_horizontal_speed=max(slip),max_bone_error=max(bone),
pelvis_y_range=float(np.ptp(yd)),pelvis_y_accel_max=float(np.max(abs(np.roll(yd,-1)-2*np.array(yd)+np.roll(yd,1)))*n*n*s.cycle_hz*s.cycle_hz))),flush=True)
# Guards only, not an attempt to use unrelated presets.
from dataclasses import replace
guards=[]
for label,f in (("truthy string",lambda:M.render.ClipRenderer("casual-stroll",160,90,M.render.RenderOptions(grounded_walk="false"))),
("integer",lambda:M.render.ClipRenderer("casual-stroll",160,90,M.render.RenderOptions(grounded_walk=1))),
("custom same slug",lambda:M.render.ClipRenderer(replace(M.presets.PRESETS["casual-stroll"],name="different civilian"),160,90,M.render.RenderOptions(grounded_walk=True))),
("nan support",lambda:G.shoe.roll(float("nan"))),("negative foot length",lambda:M.grounded.GroundedWalk(s,replace(p,foot_len=-.1)))):
 try:f();guards.append(dict(case=label,rejected=False))
 except ValueError:guards.append(dict(case=label,rejected=True))
print(json.dumps(dict(phase="fail_closed_guards",results=guards,passed=all(x["rejected"] for x in guards))),flush=True)
