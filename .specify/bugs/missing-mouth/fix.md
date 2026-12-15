# Bug Fix: Connected mouth landmarks in holistic_lsec skeleton

- **Slug**: missing-mouth
- **Fixed**: 2026-12-10
- **Assessment**: ./assessment.md
- **Status**: applied

## Summary

Removed the stray lip-corner point (`face_291`) from the generic `face` group of `holistic_lsec.json` and added a dedicated, fully connected `mouth` group built from the canonical MediaPipe FaceMesh inner-lip ring plus both corners. The overlay now draws a closed mouth contour instead of a single dot, giving a measurable aperture for mouth movement and tongue-gesture analysis.

## Changes

| File | Change | Notes |
|------|--------|-------|
| `vision_pipeline/config/skeleton/holistic_lsec.json` | modified | Removed `face_291` from `points.face`; added `points.mouth` (20 lip landmarks); added 22 mouth connections (closed inner ring + corner links) |
| `vision_pipeline/tests/test_skeleton.py` | added tests | Regression coverage for the connected mouth group and its rendering |

## Diff Highlights

Config: the stray point is gone from `face`, and the new group/connections are added.

```json
     "face": [
       ...,
-      "face_291",
       "face_334",
       ...
     ],
+    "mouth": [
+      "face_61", "face_291",
+      "face_78", "face_80", "face_81", "face_82", "face_13",
+      "face_312", "face_311", "face_310", "face_308",
+      "face_324", "face_318", "face_402", "face_317",
+      "face_14", "face_87", "face_178", "face_88", "face_95"
+    ],
```

```json
     ["right_hand_0", "right_hand_20"],
+    ["face_78", "face_80"],
+    ["face_80", "face_81"],
+    ...
+    ["face_95", "face_78"],
+    ["face_61", "face_78"],
+    ["face_61", "face_95"],
+    ["face_291", "face_308"],
+    ["face_291", "face_402"]
```

Test: asserts the shipped config has a valid, non-isolated mouth group and that it renders as points plus lines.

```python
mouth = config.points.get("mouth")
assert mouth is not None
assert set(mouth) <= {f"face_{i}" for i in CANONICAL_LIP_INDICES}
connected = {name for connection in config.connections for name in connection}
assert set(mouth) <= connected          # no isolated mouth point
assert "face_291" not in config.points.get("face", [])
```

## Tests Added or Updated

- `tests/test_skeleton.py::test_holistic_lsec_has_connected_mouth_group` — pins that `holistic_lsec.json` defines a `mouth` group of ≥8 canonical lip landmarks, all connected, and that the lip corners are not left in `points.face`.
- `tests/test_skeleton.py::test_holistic_lsec_mouth_ring_renders_connected` — pins that the mouth ring renders as multiple points and ≥8 mouth connections (not a single dot).

## Local Verification

- `python -m pytest tests/test_skeleton.py -q` → `5 passed`
- `python -m pytest tests/test_config.py tests/test_skeleton.py -q` → `11 passed`
- Config sanity: `load_skeleton_config('config/skeleton/holistic_lsec.json')` → `mouth points: 20`, `total connections: 40`, `face_291 in face: False`
- Note: the project `.venv` has no `pytest` installed, so the system interpreter (`pytest 9.2.0`) was used for the test runs.
- Manual checks: none beyond the automated rendering test; no video was re-processed.

## Deviations from Assessment

None. The change is config-only, exactly as proposed. The optional outer-lip contour was intentionally left out to keep the change minimal; the inner ring already encodes the aperture needed for mouth/tongue analysis.

## Follow-ups

- Optionally add an outer-lip outline (`face_0`, `face_17`, `face_82`, `face_312`, `face_87`, `face_317`) if a fuller visual mouth contour is desired.
- Run `run --debug-skeleton` on a real sample video to visually confirm the closed mouth contour and check inner-lip visibility under occlusion.
- If downstream tongue-gesture detection is planned, add a mouth-aperture metric derived from the inner ring (`face_13`/`face_14` gap and ring width) in `src/vision_pipeline`.
