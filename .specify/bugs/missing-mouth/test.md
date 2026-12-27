# Bug Verification: Connected mouth landmarks in holistic_lsec skeleton

- **Slug**: missing-mouth
- **Tested**: 2026-12-10
- **Assessment**: ./assessment.md
- **Fix**: ./fix.md
- **Result**: verified

## Summary

The original symptom (a single isolated point on the mouth) reproduced with the pre-fix config and no longer reproduces with the fix. On a real sample video, every frame with a detected face now draws the full 20-point mouth ring with 22 connected segments. The new tests pass and the full regression suite is green.

## Checks Performed

| Check | Command / Action | Result | Notes |
|-------|------------------|--------|-------|
| Reproduction (pre-fix) | Rendered `HEAD` version of `holistic_lsec.json` against a real frame's landmarks from the run's JSONL | pass (symptom reproduced) | Old config drew exactly `['face_291']` with **0** mouth connections |
| Reproduction (post-fix) | `python -m vision_pipeline run --config config/app_holistic.json --source input.mp4 --debug-skeleton --ignore-audio --max-frames 60 --output-dir out/bug_missing_mouth` | pass (symptom gone) | 59/59 face frames: 0 bug-signature frames; 20 mouth points and 22 mouth edges per frame |
| New / updated tests | `python -m pytest tests/test_skeleton.py tests/test_config.py -q` | pass | 11 passed |
| Regression suite | `python -m pytest -q -p no:warnings` | pass | 87 passed, exit 0 |
| Lint / type-check | `python -m ruff check tests/test_skeleton.py` | fail (pre-existing, unrelated) | `F401 cv2 imported but unused`; the import already existed in `HEAD` and is not introduced by this fix |

## Output Excerpts

Real-video reproduction analysis (`frames_hands.jsonl`):

```text
frames total: 59
frames with face landmarks: 59
frames where exactly 1 mouth point and 0 mouth edges (bug signature): 0 []
frame_index  mouth_points  mouth_edges
          0            20           22
          1            20           22
max mouth points in a frame: 20
max mouth edges in a frame: 22
frames with >=3 mouth points and >=3 mouth edges: 59
```

Pre-fix config on the same frame:

```text
OLD config -> mouth points drawn: ['face_291']
OLD config -> mouth connections drawn: []
OLD config -> points_drawn count: 23
```

Regression suite:

```text
87 passed in 5.98s
EXIT=0
```

## Residual Risks

- The end-to-end reproduction sampled the first 60 frames of `input.mp4`; it did not exercise the entire video.
- Inner-lip landmarks can still drop out under occlusion, so the mouth ring may show gaps on some frames; the ring structure (and therefore aperture) is present whenever the inner lip is visible.
- The overlay is now denser by ~20 face points. No downstream mouth-aperture metric exists yet in `src/vision_pipeline`, so "detect tongue gestures" still requires a consumer of the new geometry.
- The lint failure is a pre-existing unused `cv2` import in `tests/test_skeleton.py`, unrelated to this change.

## Recommendation

Close the bug — verified end-to-end. The lone mouth point is gone, replaced by a connected lip ring that renders on real video, the new regression tests pin the behavior, and the full test suite passes. Optionally clean up the pre-existing unused `cv2` import and add a downstream mouth-aperture metric when tongue-gesture analysis is implemented.
