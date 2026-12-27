# Bug Assessment: Lone mouth point in holistic_lsec skeleton

- **Slug**: missing-mouth
- **Created**: 2026-12-10
- **Source**: pasted text
- **Verdict**: valid
- **Severity**: medium

## Report (verbatim or summarized)

> "When using the @config/skeleton/holistic_lsec.json configuration and processing a sample video, there is a single point on the mouth, with makes it harder to track its movement and to detect tounge gestures."

No URL was supplied, so the URL Trust Policy does not apply.

## Symptom

Using `config/skeleton/holistic_lsec.json` (both directly and via `run --debug-skeleton`, which forces that file), the rendered overlay shows exactly one landmark dot at a mouth corner and no surrounding mouth structure. Expected: either no mouth point at all, or a coherent set of lip landmarks with connections that makes mouth opening/movement (and by extension tongue gestures) trackable.

## Reproduction

1. From the project root, run the inspection mode that pins this config:
   `python -m vision_pipeline run --config config/app_holistic.json --source input.mp4 --debug-skeleton --ignore-audio --output-dir ../out/debug/missing-mouth`
2. Open the produced inspection video (`../out/debug/missing-mouth/...mp4`) and pause on a frame where the face is visible.
3. Observe the rendered skeleton: torso/arms/hands form connected structures, the face shows scattered points, and a single isolated dot sits on one mouth corner.
4. (Manual check) Confirm the dot corresponds to `face_291`, a canonical MediaPipe FaceMesh lip-corner landmark.

Unknowns:
- [NEEDS CLARIFICATION: exact sample video / frame timestamp used by the reporter]
- [NEEDS CLARIFICATION: whether the desired end state is "remove the stray dot" or "add a full mouth tracker"]

## Suspected Code Paths

- `config/skeleton/holistic_lsec.json:23-42` — the `points.face` list contains `face_291`. In the canonical MediaPipe FaceMesh topology, 291 is a **mouth corner** lip landmark. No other index in that list belongs to the lips, and there are **no mouth connections** in `connections`, so 291 is drawn as an isolated dot.
- `src/vision_pipeline/render/skeleton.py:150-175` — `SkeletonRenderer.draw` iterates `config.all_points()` and draws a circle for every configured, sufficiently visible landmark. There is no "hide isolated points" rule, so any stray configured point renders as a lone dot.
- `src/vision_pipeline/render/skeleton.py:55-76` — `SkeletonConfig` validates names against `ALL_LANDMARK_NAMES` (all 468 face indices are legal), so `face_291` passes validation silently; the config cannot catch "this face point is a mouth point with no mouth structure".
- `src/vision_pipeline/cli.py:50-56` — `--debug-skeleton` hard-overrides the skeleton path to `config/skeleton/holistic_lsec.json`, confirming the config under report is the one used by that workflow.
- `src/vision_pipeline/models.py:44-51` — confirms 468 `face_0..face_467` names exist; the renderer has no mouth-specific knowledge (no `FACEMESH_LIPS` group, no aperture metric).

## Root Cause Hypothesis

**Confidence: high.** `holistic_lsec.json` was intended to overlay a sparse face subset, but it includes `face_291`, which is a lip corner in the MediaPipe FaceMesh topology, while including none of the other lip landmarks and no mouth connections. The renderer faithfully draws every configured point, so this one mouth landmark appears as an isolated dot. Because there is no mouth group and no mouth connections, there is also no geometric structure to track mouth opening or infer tongue gestures. The defect is entirely in the skeleton configuration; the rendering code behaves as designed.

## Proposed Remediation

**Preferred**: Make the mouth a first-class, connected group in `holistic_lsec.json` and stop leaking a lip point into the generic `face` group.

1. Remove `face_291` from `points.face`.
2. Add a `points.mouth` group built from the canonical FaceMesh lip ring (inner aperture plus corners), e.g.:
   `face_61`, `face_291` (corners) and the inner ring `face_78`, `face_80`, `face_81`, `face_82`, `face_13`, `face_312`, `face_311`, `face_310`, `face_308`, `face_324`, `face_318`, `face_402`, `face_317`, `face_14`, `face_87`, `face_178`, `face_88`, `face_95`.
3. Add corresponding `connections` that (a) close the inner ring in order and (b) link both corners (`face_61`, `face_291`) to the adjacent inner-ring points, so the aperture is a closed polyline that can be measured per frame.
4. Optionally add an outer-lip outline (`face_0`, `face_17`, `face_82`, `face_312`, `face_87`, `face_317`) if a fuller visual mouth contour is wanted; keep the inner ring regardless, since it is what encodes opening.

This is a config-only change. No renderer/pipeline code needs to change because `SkeletonConfig` already accepts arbitrary face indices and connections and `SkeletonRenderer` already draws connected groups. The inner-lip ring gives downstream analysis a measurable aperture (distance between `face_13`/`face_14` and the inner-ring width) that is the actual signal needed to reason about mouth movement/tongue gestures.

**Alternatives**:
- *Minimal cleanup*: just drop `face_291` from `points.face`. Removes the stray dot but leaves the mouth untracked, so the "detect tongue gestures" part of the report is not addressed. Acceptable only as a stopgap.
- *Denser mouth mesh*: include the full `FACEMESH_LIPS` connection set (~40 points). Better fidelity but more visual clutter and more points that can drop below `min_visibility`, producing broken contours. The inner-ring subset is the better cost/benefit trade-off.

**Files likely to change**:
- `config/skeleton/holistic_lsec.json`
- `tests/test_skeleton.py` (or a new `tests/test_skeleton_configs.py`)

**Tests to add or update**:
- A test that loads `config/skeleton/holistic_lsec.json` and asserts a `mouth` group exists with at least 8 points, that every mouth point is a valid canonical lip landmark, and that every mouth point participates in at least one connection (no isolated mouth points).
- A regression test asserting `face_291` is not left in `points.face` (or, more generally, that no configured `face_*` lip landmark outside the `mouth` group is present).
- A renderer test: build synthetic `face` landmarks for the mouth ring, call `SkeletonRenderer.draw`, and assert the mouth points appear in `points_drawn` and a non-empty closed chain appears in `connections_drawn`.
- Optionally, extend `tests/test_config.py` / config-contract tests to assert the shipped skeleton JSON files still validate against `SkeletonConfig`.

## Risks & Considerations

- **Landmark index stability**: MediaPipe FaceMesh indices 0–467 are a fixed canonical topology; safe to hardcode, but document the source of the index set so future edits do not reintroduce arbitrary face points.
- **Visibility gaps**: inner-lip points have lower visibility during occlusion; with `min_visibility: 0.3` some ring segments may intermittently disappear. If this proves noisy, consider lowering `min_visibility` slightly or drawing the mouth group with a dedicated style.
- **Visual clutter**: adding ~20 points increases overlay density; the report prioritizes trackability over minimalism, so this is expected.
- **No API/perf/security impact**: config-only; no schema, migration, or dependency changes.
- **Not a code bug**: do not "fix" `SkeletonRenderer` to hide isolated points; that would mask genuine misconfiguration and is out of scope.

## Open Questions

- [NEEDS CLARIFICATION: Should the mouth be tracked using only the inner-lip ring, or is the outer-lip contour also required for the gesture analysis?]
- [NEEDS CLARIFICATION: Is there downstream code (or planned code) that consumes a mouth-aperture metric, or is this purely for the visual overlay today? None was found in `src/vision_pipeline`.]
- [NEEDS CLARIFICATION: Which sample video/frame should be used as the acceptance check?]
