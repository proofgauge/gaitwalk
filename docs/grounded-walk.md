# Experimental grounded civilian walking — opt-in numerical candidate

Date: 2026-12-25 JST. Base gaitwalk main [6fa6a2bcb6b67f4300955a44b130be53ce6cda62](https://github.com/proofgauge/gaitwalk/tree/6fa6a2bcb6b67f4300955a44b130be53ce6cda62), after the reviewed narrow IK fix. Tested source [577c2cbc67a644ad35e7c7bd78e109c07ef89484](https://github.com/proofgauge/gaitwalk/tree/577c2cbc67a644ad35e7c7bd78e109c07ef89484). **A limited kinematic opt-in candidate, not a default change or physical human walk solver.** Existing civilian side-view `casual-stroll` only on a level plane. No other opt-in preset, new dependency, paid operation, audio, main push, unrelated preset, 3D cloth, or real biomechanical model. Default `RenderOptions.grounded_walk=False`. Experimental Python API only:

```python
from gaitwalk import RenderOptions, render_frames
frames = render_frames("casual-stroll", 640, 360, n_frames=60, fps=30,
                       opts=RenderOptions(crowd=1, grounded_walk=True))
```

No changes to default `rig.py`/gait timing, and no new command-line/UI workflow. Other opt-in slugs fail explicitly.

## Existing actual failure and new formulation

Prior [civilian audit](https://github.com/proofgauge/morphstage/blob/d78beff4f62348fbd850fe93c0673c3daa3fdce7/docs/gaitwalk-civilian-audit.md) showed that foot reference x moves exactly backwards relative to the nominal world root, but the actual foot is moved by the IK reach clamp; heel/toe/sole drift and occasional suspension result. Existing swing polynomial has incorrect endpoint tangents for this duty factor. The actual raster foot sole is not identical to the approximate foot-reference height.

This candidate calculates the support function from the **exact existing sampled draw_foot shoe and ankle-bridge polygons** (shared geometry helper unchanged in output). Convex support hull: 111 original sampled points, 23 vertices, 11 stance pitch intervals. For a rigid ankle-local material point c and pitch theta, h(theta)=min_c (R(theta)c)_y. Ankle y=-h(theta) in contact. Derivative dx_world/dtheta=h(theta): the corresponding contacting material point's tangential world derivative is zero because (J R c)_x=-(R c)_y. Integrate the piecewise sinusoidal support function analytically on stance hull-vertex intervals. Actual 100-angle derivative finite-difference oracle error 3.10e-10. Total rolling advance .091497 stature. No prescribed ankle-foot slide or invisible clamp.

A constant-speed translational world reference has root x=stride*phase. Stance world ankle follows its touchdown cycle anchor plus the integrated roll; offset balances relative ankle excursion about the body while preserving original stride, cadence and duty. Swing connects toe-off and next touchdown with ordinary cubic smoothstep in **world** x (zero endpoint world velocity), and requested existing clearance peak using C1 sin² lift. Original pitch curve retained. Level-plane rigid rolling/stance only, not physical traction/force/COM or arbitrary terrain. The renderer's fixed camera and scrolling background remain legacy; the world coordinate proof is the mathematical translating reference, not a newly implemented route camera.

Actual leg angles solved only after both actual feet are determined. Do not clamp foot endpoints; choose pelvis trajectory first. The pilot's phase-local smoothly rounded pelvis-height clamp gave excellent contact but worsened the maximum measured vertical pelvis acceleration from **1.9186 to 17.0739** stature/s². Reject that pilot as an unnatural motion trade-off. Final candidate retains the entire original bob trajectory shape and a constant height offset: bound horizontal ankle displacement using monotone rolling and cubic swing extrema; bound angular pitch derivatives and shoe-support radius, then bound the leg upper-reach-height envelope derivative in phase. On 2,048 equally spaced samples determine maximum required pelvis drop and add a conservative nearest-sample Lipschitz margin. At every actual pose check the lower and upper leg reach interval independently before analytic IK; impossible cases reject rather than move planted feet. For default casual, sampled drop .017765859 stature + margin .001284434 = **.019050293** constant offset. Horizontal bound .307526 < existing max reach; minimum sampled lower-height slack .335270. The derivation uses no new fabric property or claimed physical motion data. The body remains slightly lower, consciously reported, not hidden through camera framing.

## Final real geometry and temporal measurements

At 720 phases each, both feet (894 stance instances). Stature-normalized units. Inspect the actual shoe geometry *before rasterization*, not nominal flags or a shadow. Material-velocity finite difference uses the same currently contacting hull-local material point in the two neighboring real poses and root world translation. Flat heel material marker deliberately excludes changing roll pivots. Observational .001 stature height band is for counts, not a physical tolerance.

| Measurement | Legacy | Final opt-in |
|---|---:|---:|
| Maximum actual stance |y| (stature) | .042449201 | **4.86e-17** |
| Stance floating >.001 | 464 | **0** |
| Stance penetrating below -.001 | 290 | **0** |
| Same touching material world horizontal speed max (stature/s) | .508289585 | **2.00e-10** |
| Same touching material speed p95 | .467701182 | **9.99e-11** |
| Flat material heel world x drift max (stature) | .007907723 | **3.33e-16** |
| World ankle transition velocity max difference (dt=phase1e-6/hz) | .388918072 | **1.06e-5** |
| Max actual leg bone-length error | 1.67e-16 | 1.94e-16 |
| Actual rear swing sole height max (stature) | .064514411 | .044999763 |
| Pelvis height range | .0299998172 | same |
| Maximum vertical pelvis velocity | .1696415247 | same |
| Maximum vertical pelvis acceleration | 1.9185907027 | same |
| Near/far arm-vs-leg sagittal correlation | -.932558 | -.955506 |

Independent correspondence of all 111 canonical transformed foot polygon points to **actual draw_foot** points over 1,440 legs: max positional error 2.98e-15 stature. Original full draw_leg polygon fills (thigh, calf, shoe, ankle bridge) capture the same ground result: stance whole-leg minimum -4.86e-17 and max 2.26e-17; actual swing minimum strictly positive 2.14e-6. No below-ground clipping. This is 2D finite sampled silhouette contact, not a deformable actual 3D foot or collision proof against other bodies.

Allowed tested stride multipliers .8,1,1.15,1.5 complete without ankle clamp; 2 and 4 explicitly reject uncertifiable horizontal reach. No promises about untested controls. One CPU measurement: plan setup .6352 s, legacy pose 1.0917 ms→opt-in 1.3067 ms mean (single run, not renderer/production benchmark).

## Actual matched visual comparison

[Four same-phase comparison pairs, original renderer RGB](qa/grounded-walk-comparison.jpg). Left legacy, right opt-in. Top to bottom gait phases .02, .18, .61, .78. Same actual phase, framing, sun, rim, color, background and original renderer. 640×360 per frame, combined 1280×1440 JPEG. Final exact source rerender reproduces all eight raw RGB hashes, included in QA. Silent.

Visual review: the old rear extension and raised supporting shoe are reduced, and the shoes sit on the plane more convincingly. The opt-in stance/step can look somewhat bent-kneed in the passing phase because the entire pelvis is modestly lowered. Smooth side-view graphic silhouette is not three-dimensional anatomy or commercial cinematic naturalism. No claim that a real human recording or new athletic motion was matched; still images alone do not prove temporal plausibility. The numerical material-contact diagnostics are the evidence of the specific ground continuity improvement.

## Preserve legacy and scope

Source exact final verified (figure `c5e02e4efe750d5b35bdee190dc6a8fd28ddc760`, render `dfc7d85f384faf7a6781ae5fc1785f2776cfdf93`, grounded `7bdf8418311e0d3d3dd2432b72a08764a4db625f`). Original default with base IK: all complete actual civilian Pose arrays **3×720 phases, exact**, all three RGB stills pixel-exact, prior cloak scene four raw RGB hashes identical. Therefore the optional path leaves the existing visual and motion assets intact. Direct-call selected civilian existing tests 23/23, new seven independently check opt-in scope/default, integral/actual sole and lengths, same-material world tangential speed, boundary continuity, unchanged bob/upper body, cycle/world stride, explicit unreachable stride. No full-suite claim; root separately may perform actual pytest collection. Existing paid/hidden workflows not created or used.

**Remaining limitations:** still a planar rigid sampled shoe with prescribed phase and speed, not independent real anatomy, compliance, toe articulation, torso balance, terrain, 3D self/inter-layer body, or physically driven inertia. Does not transfer directly to GNM/morphstage or add a running mode. Do not claim the unrelated repository/production quality solved. Preserve only this optional numerical and comparison improvement pending independent review. No main change.

Reproduce seven new tests with declared existing dependencies:
`PYTHONPATH=src python -m pytest tests/test_grounded_walk.py`.
Evidence: [grounded-walk.json](qa/grounded-walk.json).
