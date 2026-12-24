# Independent audit: rigid 2D contact passes, interior velocity fails

Civilian-only review of exact gaitwalk source
[577c2cbc67a644ad35e7c7bd78e109c07ef89484](https://github.com/proofgauge/gaitwalk/tree/577c2cbc67a644ad35e7c7bd78e109c07ef89484),
base 6fa6a2bcb6b67f4300955a44b130be53ce6cda62.
Author's later evidence commit
[fd9aa259](https://github.com/proofgauge/gaitwalk/tree/fd9aa2590b0fbc5077c1065cb6bf47db0b71def8)
has same source, only three added evidence files. No main changes,
other preset work, military/weapon operation, audio, external model,
paid service or 3D acceptance. This independent branch contains only
review documentation and a scalar reproduction script; no new image,
raw geometry, pose export or asset.

Source hash-verified base files from existing local checkout; evaluated
exact candidate figure/grounded/render source in memory with existing
NumPy/Pillow. Read-only, no network or file writes in actual diagnosis.

## Reproduced improvement (2026-12-25 JST)

Canonical civilian `casual-stroll`, actual sampled shoe + ankle-bridge
polygons, 720 phases and both legs. Coordinates are fractions of
stature, not metres. Same gait speed .76 statures/s, duty .62, original
clock/stride/pose parameters.

| Independent check | Actual result |
|---|---:|
| Same active material world point drift across 17 actual support groups | 2.220e−16 stature |
| Same material world velocity max away from active switches | 1.998e−10 stature/s |
| Actual shoe minimum vs declared sole_y | 4.857e−17 stature max residual |
| Actual shoe minimum floor penetration | 4.857e−17 stature (roundoff) |
| Both leg segment-length max residual | 1.943e−16 stature |
| Root XZ residual relative legacy side-view root | 0 |
| Relative upper-body wrist/root position residual | 0 |
| Constant pelvis drop error | 3.469e−18 stature |
| Root constant height offset | .019050293 stature |
| Continuous conservative lower-reach slack witness (canonical case) | .248398 stature |
| Root translational world speed | .76 stature/s unchanged |

The analytic rolling identity on one material-point interval is sound:
h(theta)=min((R c)_y); x_world'=h(theta)*theta_dot cancels the tangential
velocity of that fixed material point. y=-h cancels its vertical velocity
while that one material point is active. The world phase reference uses
unchanged stride × phase and cadence, not a claim of traction force.

The height planner's conservative horizontal bound .307526,
2048 grid half-step Lipschitz margin .00128443, constant drop .01905029
are internally consistent. Independent continuous lower slack bound for
this canonical fixture: minimum root height − (max shoe radius + max
authored lift + minimum reach) = .248398 stature >0. The helper's lower
bound is sampled/actual-pose checked generally; do not extrapolate this
fixture's additional witness to arbitrary proportions/style controls.

Tested .8, 1.15, 1.5 stride multipliers at 120 original phases each,
all feasible; 2 and 4 fail explicit horizontal reach. Takeoff and
touchdown leg-ankle velocity differences at epsilon=1e−6 phase were
~1.057e−5/~1.001e−5 statures/s for both sides and converge to zero.
Those *specific endpoint* C1 results reproduce author's evidence.

Legacy default rendering preservation: actual civilian 160×90 RGB
comparison, 8 frames default crowd1/ss1/seed7, all byte-exact; two
additional settings (crowd3/ss2/seed7; crowd1/ss1/seed47 with speed.8,
stride1.15), 4 frames each, all old/candidate default/candidate explicit
False bytes exact. No other preset is generated. Source boundary
original diff is only figure.py, render.py, new grounded.py and tests;
no CLI/UI/default source assembly change.

## New important failure: interior ankle velocity is not continuous

The exact support height h(theta) over a sampled polygon is a lower
envelope of vertex sinusoids. It is continuous but at a transition
between two distinct active vertices c_old,c_new, generally its
theta derivative changes by `(R c_new).x − (R c_old).x`.
For ankle y = lift − h(theta), with continuous swing lift:
```
Δv_y = − [(R c_new).x − (R c_old).x] * theta_dot
```
This is not a finite-difference artifact or a floor error. The
horizontal roll derivative uses continuous h, so horizontally the
instantaneous material station still behaves as designed.

Inspect every actual active support angle, bisection original
`foot_track` pitch crossing roots in each monotonic contact/swing
piece. 7 true active vertex switches, 14 interior crossings (7 in
stance, 7 swing) per near-foot cycle, not endpoint transitions.
World-ankle one-sided derivatives at epsilon=1e−5,1e−6,1e−7 phase
confirm the jump predicted by geometry. At the two largest:

| Part | phase | pitch | Predicted Δv_y | epsilon1e−5 | epsilon1e−6 | epsilon1e−7 |
|---|---:|---:|---:|---:|---:|---:|
| stance toe roll | .442037985 | −3.914544° | .2743524083 | .2743808961 | .2743552571 | .2743526932 |
| initial swing | .747940531 | −3.914544° | .5689794830 | .5689829298 | .5689798280 | .5689795166 |

Units statures/s. For the stance event centered world position spans
4.634e−6→4.634e−8 stature as epsilon shrinks by100; horizontal
velocity difference similarly tends to zero. Swing spans
5.311e−5→5.311e−7 stature. Thus the positions converge continuously
while vertical velocities converge to distinct one-sided values.
This is an interior **C1 failure**; exact material no-slip and pose
endpoint continuity are not sufficient to certify a smoothly timed
walk. If real sole compliance/pressure is not modeled, the remaining
rigid contact transition requires an explicitly justified temporal
contract, not quietly moving the contact point or floor.

Reproduce scalar witness using this branch:
```
PYTHONPATH=src python -B tests/diagnose_grounded_c1.py
```

## Additional fail-closed issues (nonweapon APIs only)

Canonical unsupported civilian slugs sprint-dash and cloak-wanderer
explicitly rejected when requested grounded, as intended. Explicit
Boolean False works, as byte comparisons show. However:

- `RenderOptions(grounded_walk="false")` and integer 1 are truthy
  and opt in; strict Boolean required for this claimed opt-in.
- A caller-created custom civilian umbrella look with the same
  nominal slug as casual-stroll is accepted. The check compares slug
  and motion, not the actual canonical supported preset. No such
  visual variant was generated; this is only a civilian API boundary
  construction witness. Guard the actual supported preset contract
  before interpreting look/equipment, not only a name.
- Public experimental `ShoeSupport.roll(float("nan"))` returns
  roll_end .0914967385 instead of rejecting; +/−inf and finite
  beyond stance angle reject as expected. Validate finite values
  before comparison and clamp.
- `GroundedWalk` with malformed negative `foot_len=-.1` accepts
  a finite pose; NaN foot length and infinite ankle height reject
  later with invalid numerical warnings. Validate shoe/geometry
  domain before building hull; no requirement to support a malformed
  body.

The canonical actual fixture is good evidence for planar contact
and default preservation, but it is not a global finite-input,
full velocity-continuity, physical balance or natural human-quality
pass. **HOLD for natural movement/overall integration** pending an
explicit treatment of interior support transitions and fail-closed
boundary improvements. No fix/threshold change has been made by this
independent audit.
