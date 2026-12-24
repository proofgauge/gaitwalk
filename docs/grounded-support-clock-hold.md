# Grounded support-clock repair trial — HOLD

Date 2026-12-25 JST. Base opt-in grounded candidate [fd9aa2590](https://github.com/proofgauge/gaitwalk/tree/fd9aa2590b0fbc5077c1065cb6bf47db0b71def8) remains **HOLD** following independent QA: exact rigid 2D sampled sole/ground contact is not sufficient for time-continuous human walking. Independent QA located 7 genuine active support vertex angles, crossed by 14 events in stance and swing. For a fixed polygon, `h(theta)=min((R(theta)c).y)` is continuous but its derivative changes at active support switches. Thus ankle height `lift-h(theta)` has a vertical-velocity jump if pitch crosses that angle at nonzero angular velocity. Do not hide this by smoothing the true support surface or letting it float/sink.

## One narrow corrective experiment only

Keep the exact existing shoe polygons, support hull, height function, horizontal rolling integral and world foot reference. No changes to ground clearance/shape. For each exact genuine support-switch angle on the existing monotone pitch pieces, identify its original phase by bisection. Retain those **same angles and times**, original gait segment boundaries, flat holds and original endpoint angles. Replace within-interval pitch interpolation by monotone quintic ease with zero endpoint first and second derivatives. Thus pitch angular speed is zero at every real support vertex switch, without changing the contact surface. Recompute the same whole-cycle conservative constant pelvis drop with the new valid max pitch-rate bound; retain old bob shape, no per-foot clamp. No opposite-leg dynamics or new contact model.

Additional independent safety observations on the original opt-in were addressed as preconditions only: strict boolean opt-in; reject custom same-slug preset identity; reject nonfinite support pitch; reject nonpositive foot length/invalid geometry. Those guards are not an artistic or temporal acceptance of the retimed candidate.

## Actual numerical result

All 14 exact support switch phases replicated from the original clock, 7 stance and 7 swing. In the old grounded source, worst one-sided vertical ankle speed difference is **0.568979828 stature/s** (matches independent QA), 0.568979517 at 10x smaller epsilon. Retimed max difference 4.7027382e-6 at phase ±1e-6, 4.7037374e-7 at ±1e-7; tends to zero, as the analytical derivative predicts. The exact existing ground surface and material point rolling remain intact: 894 stance samples of 720 phases, max actual drawn stance y error 3.8164e-17 stature, max same-material world horizontal speed 1.9984e-10 stature/s, max bone length error 1.6653e-16. Existing pelvis range and acceleration remain .029999817 and 1.9185907; constant drop .019203836.

**But the pitch clock itself becomes far worse.**

| Measure (actual civilian pitch over 16,384 phase samples) | Previous | Retimed |
|---|---:|---:|
| Maximum angular speed rad/s | 6.8894567 | 12.4380476 |
| Maximum angular acceleration rad/s² | 144.86064 | **12,251.44374** |
| Shortest new pitch knot interval | — | **2.475 ms** |
| Analytic new max acceleration bound | — | 12,315.31147 |

Difference in pitch angle from original up to 3.633 degrees. Those extreme repeated accelerations occur because several required fixed contact switch angles are very close in the original clock. The increase in angular acceleration is approximately **85×**. Choosing exact zero velocity at each corner is mathematically time-continuous in position/velocity but produces a strongly undesirable stop-and-restart angular motion. This is not a human gait solution. No acceleration threshold or fake ground offset was introduced; do not adopt a candidate solely from the fixed-ground or C1 number. No new render from the rejected timing trial: still images would not certify temporal quality.

All five fail-closed controls passed (truthy string, integer option; changed same-slug civilian preset; NaN support; negative foot length). These are separate safety corrections in this research branch, not approval of its rejected temporal path. They may be considered separately if independently requested; no such production change is made here.

## Conclusion

**HOLD.** A polygon support curve has actual corner-induced height-derivative discontinuities. This particular fixed-clock zero-angular-speed solution removes the local discontinuity at prohibitive acceleration cost. It does not prove all feasible smooth motion impossible; a physical continuously rounded contact surface or a jointly planned limited-angular-rate clock with actual source/body constraints would require a separate study. One candidate only, no second or relaxed contact experiment; no change to default or main, new dependencies, paid work, other preset study or audio.

Reproduce exact actual civilian timing/shape measurements with existing dependencies and this branch:
`PYTHONPATH=src python tools/diagnose_grounded_support_clock.py`.
Aggregate numeric record: [grounded-support-clock-hold.json](qa/grounded-support-clock-hold.json).
