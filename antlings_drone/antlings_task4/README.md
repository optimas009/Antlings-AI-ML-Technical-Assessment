# Task 4 — Object Tracking (Bonus)

> Antlings AI/ML Internship — Drone Human Detection & Counting System

## What this adds over Task 3

Task 3 counts humans and cars **per-frame** — each frame is independent. Useful
for "how many people are visible right now" but not "how many distinct people
walked past this corner."

Task 4 layers a tracker on top of the detector so each unique object gets a
**persistent ID across frames**. That enables two simultaneous counters:

- **Currently visible** — number of humans/cars in the current frame (the
  Task 3 quantity)
- **Unique seen** — count of distinct track IDs ever encountered so far
  (monotonically non-decreasing)

Both are overlaid live on the output video.

## Tracker choice: BoT-SORT (default), ByteTrack (alternative)

| Tracker | What it does | Why or why not |
|---|---|---|
| **BoT-SORT** | ByteTrack + camera-motion compensation + ReID appearance | **Default.** Drone footage has constant camera motion; explicit motion compensation prevents stale ID predictions. |
| ByteTrack | Pure Kalman + IoU association, uses all detections including low-conf | Lighter, faster. Use when camera is static or compute is constrained. |

We did **not** use DeepSORT — it's slower, older, and consistently beaten by
ByteTrack/BoT-SORT in recent benchmarks. Ultralytics doesn't ship it natively
either.

## How to run

```powershell
# Default — BoT-SORT, no trails
python scripts\track.py `
    --weights ..\antlings_task2\runs\visdrone_yolo26l_p2_stage2\weights\best.pt `
    --source D:\antlings_drone\input_video.mp4 `
    --out outputs\tracked.mp4

# With motion trails (visually striking for demo video)
python scripts\track.py --weights ... --source ... --out ... --trails

# Limit to first 60 seconds (quick demo)
python scripts\track.py --weights ... --source ... --out ... --max-seconds 60

# Compare against ByteTrack
python scripts\track.py --weights ... --source ... --out outputs\tracked_bytetrack.mp4 --tracker bytetrack
```

## Outputs

- `outputs/tracked.mp4` — annotated video with boxes, IDs, dual counters
- `outputs/tracked.tracking.json` — per-frame stats + summary:
  - `final_unique_humans` / `final_unique_cars` — total distinct IDs at end
  - `current_humans_per_frame` — min/max/mean/median
  - `per_frame` — array of every frame's counts

## Counting strategy

Inherits Task 3's conf=0.20 threshold. The Ultralytics `model.track()` call
unifies detection + tracking, so the same model runs once per frame and the
tracker associates results into trajectories. We don't add a separate stage.

Track IDs persist across frames via Kalman filter predictions + IoU/appearance
association. When an object leaves the frame and returns, the tracker may
issue a new ID — that's a known limit of online tracking without long-term ReID.

## Trails (optional)

`--trails` draws a fading polyline behind each tracked object, showing its
recent positions. Thickness fades with age over the last 30 frames. Useful for
showing path/direction in demo videos. Off by default because it adds clutter
in dense scenes.

## Limitations

- **ID swaps** in crowded scenes are unavoidable with online trackers. We see
  this most when two humans cross paths and the appearance model isn't strong
  enough to disambiguate.
- **No re-identification across long gaps.** If an object leaves the frame for
  10+ seconds and returns, it gets a new ID. Full ReID requires a dedicated
  embedding network and is out of scope for an internship bonus task.
- **Motorcycle confusion** — same as detection. Motors often get tracked as
  cars; we accept this for the demo.
- **No quantitative MOT metrics** (MOTA/IDF1/HOTA) — we used a free aerial
  drone clip without GT track annotations. Computing these would require
  VisDrone-MOT-test-dev (2 GB download + format conversion + MOT toolkit
  install) which is out of scope given the timeline.
