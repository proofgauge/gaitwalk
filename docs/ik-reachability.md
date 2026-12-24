# IK reachability contract repair — narrow candidate

Date 2026-12-25 JST. Base gaitwalk main `62f18d8d16705902f0904570af8badd9b902d09a`; reviewed source candidate `151acf63b447d1c4d6fc487501363bcdb3152b79` (rig blob `21a8caee0bb789d59a8fe71e188d9adc27de00b5`). **Candidate technical pass within the tested scope; not merged.** This is a single correction to the reachability/precision contract of the existing planar IK and adjacent radial projection, no animation, pose-style, rendering, costume or contact algorithm modifications.

## Confirmed root defect

The prior civilian audit [at Morphstage d78beff4](https://github.com/proofgauge/morphstage/blob/d78beff4f62348fbd850fe93c0673c3daa3fdce7/docs/gaitwalk-civilian-audit.md) demonstrates that a direct same-root-and-target call with positive .245/.236 stature bones returned a finite middle joint **244,999,999.99999997 stature** away. The test checked only finiteness. The public IK's existing documentation says the target must already be reachable. The old zero-direction branch fabricated a unit direction but divided it by a tiny distance; it also clipped actual reachable distances into an artificial interval, losing true collinear reach limits.

The correction:
- Validate real, finite 2D points, finite positive scalar bones, known bend, nonzero direction, real reachable closed interval. Reject invalid/ambiguous or unrepresentable inputs with descriptive ValueError. Small endpoint rounding is bounded by ULPs **and** short-bone relative precision; no large false projection. Do not silently return a finite impossible joint. Same-point equal-length input has infinitely many directions and is also rejected.
- Keep the original analytic arithmetic in the ordinary reachable interior where the old artificial clipping was inactive. Near true reach limits use stable scaled, factored law-of-cosines arithmetic. Collinear tangent endpoints get the true single middle position, and intermediate solutions converge continuously. Verify final representable positive bone lengths. Nonzero subnormal direction can be normalized by scaling first.
- Adjacent `clamp_reach` is the explicit radial projection API: validate finite ordered nonnegative radii; preserve an already reachable target as a detached copy, not the canceled sum of root plus rounded displacement; zero-radius projection returns root copy; if coincident and a positive minimum is intended, project deterministically down by that minimum. Well-conditioned ratios keep the old arithmetic, but underflow/subnormal/overflow uses normalized direction before scaling. If the required positive projected radius or projected vector cannot be represented at the origin, reject instead of returning a wrong radius/direction.
- Keep all gait styles and downstream source exact. Strengthen only the prior coincident test from finite-only to the already documented reachable-target contract's explicit rejection. New mathematical test file; no weakening of valid-target tests.

Independent review of the first candidate caught three additional radial projection boundary defects (underflow to zero, unrepresentable small movement at large origin, and cancellation of already-reachable tiny target). They were addressed in the reviewed final source, with direct regressions including extreme ratios and subnormal diagonal movement. Independent re-review of this exact source reported pass for those adverse cases, detached reachable target identity, and 1,000 scaled valid trial targets with max relative bone error 2.887e-15. This is a narrow technical review, not an artistic or physical walking certification.

## Exact final source validation

Existing CPU environments only, NumPy/Pillow/pytest already installed. Source blobs verified against GitHub and read back exactly after commit. The earlier civilian-only audit harness restricted actual preset entries to `casual-stroll`, `sprint-dash`, `cloak-wanderer`, retained original executed shared function bodies, and directly called selected test bodies excluding all unrelated presets and media paths. This is not a complete pytest collection or suite; the independent parent collection is a separate check.

- Before changing the obsolete invalid-target assertion: original selected 23 cases, 22 pass; **only** finite-only coincident test raises the intended ValueError.
- After strengthening that assertion: 23/23 selected existing cases pass.
- New independent test functions 8/8 pass: 18 invalid/unreachable cases, 512 valid random targets × both bend directions, true collinear extension/fold endpoint lengths, continuous approach from reachable side, finite scales 1e-160 to 1e160, nonzero tiny equal-bone reach, explicit radial projection at zero/minimum, unrepresentable large-coordinate radius/lengths, and extreme ratio/identity/subnormal diagonal regression. The continuous limit study was extended down to a 1e-13 fractional step to measure convergence rather than relaxing its endpoint error threshold.
- **2,048/2,048** ordinary valid old/new analytic IK outputs bit-exact (1,024 random reachable targets, both bends).
- **All complete pose arrays** at 720 phases each for three civilian presets old/new byte-exact, max absolute delta 0. All their actual 192×108 RGB still frames pixel-exact.
- Actual silent four-frame 640×360 cloak trial from previous audit rerendered using final exact source: all four raw RGB SHA-256 hashes equal. The already reviewed image did not change; do not manufacture a new visual improvement claim.

QA aggregate record: [ik-reachability.json](qa/ik-reachability.json). Existing full unrelated package test, CI and artistic/physical completion are not claimed. Base tree contains no existing GitHub Actions workflow; no workflow added or paid run required. New mathematical tests reproducible with `PYTHONPATH=src python -m pytest tests/test_ik_reachability.py` when declared dev dependencies are already installed. Existing tests were selected by specific civilian cases only; no unrelated preset, networking or media CLI, no audio, no extra dependencies.

## Honest remaining limitations (not changed here)

1. Actual clamped shoe still moves during nominal planted contact: the previous civilian audit measured sliding/floating despite nominal reference x being linear. Changing that behavior would require independent anchor/root reachability work; deliberately not hidden by this fix.
2. Swing-to-stance velocities do not match for the current fixed duration coefficient; sprint flight tags are not ballistic dynamics.
3. The cloak's stateful trailing chain has no finite knee/body/layer contact and its displayed shape is not an invariant material surface.

No main push, production deployment, automatic integration or other preset execution. Keep these separate technical regressions and the prior visual style intact; judge the actual motion/contact project separately.
