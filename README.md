# Littering Detection

**Catch the act of dropping litter on a street — a small object
appears at a pedestrian's feet, stays still, and the pedestrian
walks away.**

A fixed camera watches a street / pavement. YOLOv8n (OpenCV DNN —
no torch / ultralytics at run time) detects persons and small
litter-class objects (COCO bottle / cup / handbag / backpack /
suitcase / apple / orange / banana / sandwich) and a plain
centroid tracker follows both.

Objects already on the ground when the camera starts are fixtures
(bins, bags that were there before the camera started) and can
never flag — fixture-ness is decided from stillness, not from
being in frame at t = 0: an object that stays within 20 px of
where it first appeared for its first 1.0 s is a fixture, while
one that was moving (carried in a hand) is not. A litter object
that appears after the learning window, within 80 px of a moving
person's **feet**, becomes a **CANDIDATE**. It is flagged
**LITTERING** when it has stayed still (centroid drift < 8 px
over 2 s) while its dropper has walked away (≥ 120 px from the
drop point, or the dropper's track has ended) for 1.0 s. The flag
raises a red banner, a timestamped event log entry and an evidence
crop of the dropped item (`output_evidence_N.png`). An object
that is picked back up within 5 s of first sight never flags.

**A flag is a heuristic event for human review, never a fine.**
The detector only sees COCO litter classes (a crumpled paper
scrap or a cigarette butt is too small and reads as nothing), and
a bag set down and left is the same shape as a bag dropped as
litter — the walking-away test is what separates them.

## Demo (real footage — this is the delivered demo)

Free-license Pexels footage of a busy ferry-terminal plaza
(video 37036976, black-and-white, 18.9 s looped to 30 s — the
loop point is logged in the event log), processed by this code in
real mode. A fixed camera over a paved plaza with dozens of
pedestrians walking in all directions.

- 30 s, 900 frames, 300 tracker updates (detection every 3rd
  frame)
- 6,268 person detections (summed), 98 person tracks, max 29
  people at once
- 2 litter-class detections (summed) — both single-frame noise,
  neither became a candidate
- **0 candidates, 0 LITTERING flags**, final state CLEAR

Honest limits: nobody litters in this clip, so the real demo
shows person tracking and the clear state only — the flag path
is verified in simulation (below). The clip is black-and-white,
which costs the detector the colour cues a bottle or cup would
otherwise carry; track counts are segments, not distinct people
(the crowd fragments tracks, so 98 IDs cover ~30–40 real
pedestrians). YOLOv8n also fires an occasional false person box
on the stone bollard at the frame's left edge — it is drawn
like any other detection and counted in the board.

## Simulation (internal logic check only — NOT the demo)

`--simulate` renders a street: figure A (blue shirt) walks
left-to-right, drops a yellow bottle at 8 s and walks on;
figure B (green shirt) walks right-to-left carrying a bag the
whole time; a purple bin stands at the kerb from t = 0. The
simulation's person/litter source finds figures and objects
with colour masks — the tracking, stillness and flag logic are
the exact same code as real mode, and the detector never sees
the simulation's ground truth.

- 30 s, 900 tracker updates, 2 person tracks, 4 litter objects
- **1 LITTERING flag**: bottle #4, dropped at 8.0 s, CANDIDATE
  at 8.1 s (39 px from the dropper's feet), flagged at 11.9 s
  (still 3.9 s, dropper 175 px away), evidence crop saved
- The carried bag never flags; the bin fixture never flags;
  0 picked-up events

Four real bugs were found and fixed during verification: (1) the
drop test first measured centroid-to-centroid distance, but a
person's centroid sits ~120 px above their feet — the drop point
could never read as "near a person", so the flag never fired;
both proximity tests now use foot points; (2) fixture-ness was
first decided by "in frame at t = 0", which marked the bottle
still in the dropper's hand as a fixture — it is now decided by
stillness over the object's first 1.0 s; (3) the simulation's
colour masks overlapped — the blue bin fell inside figure A's
blue shirt range and read as a third person, and the green
bottle fell inside figure B's green shirt range and read as a
person at the drop point — all four hues were re-measured and
separated (A blue H=107, B green H=60, bottle yellow H=26, bin
purple H=146); (4) distant-person ID tags piled into an
unreadable stack at the top of the frame — tags are now drawn
only on boxes at least 80 px tall.

## How it works

1. YOLOv8n (ONNX, shipped as `yolov8n.onnx`, 12.8 MB) detects
   persons and litter-class objects, whole-frame 640; NMS
   0.45; a centroid tracker (60 px persons / 40 px objects,
   15 missed rounds) follows them.
2. An object first seen in the learning window is a fixture
   only if it stays within 20 px of its first position for
   1.0 s; a moving object is carried, not a fixture.
3. After learning, an object appearing within 80 px of a
   person's feet becomes a CANDIDATE (needs 3 sightings first,
   so single-frame noise never counts).
4. A candidate flags LITTERING once it is still (≤ 8 px drift
   over 2 s) and its dropper is ≥ 120 px away, held 1.0 s.
   A candidate that vanishes within 5 s of first sight is
   logged as picked up, never flagged.

## Run it

```bash
pip install -r requirements.txt
python littering_detection.py                 # opens a file picker
python littering_detection.py --source street.mp4
python littering_detection.py --source 0      # webcam
python littering_detection.py --simulate --max-seconds 30 --no-display
```

Press Q to quit. The video is written to `output.mp4`, the event
log to `output_events.log`, the counters to `output_summary.txt`
and one evidence crop per flag to `output_evidence_N.png`.

## Files

- `littering_detection.py` — the whole project
- `yolov8n.onnx` — YOLOv8n weights (12.8 MB, ships in this folder;
  auto-exported from `yolov8n.pt` with Ultralytics if missing)
- `requirements.txt`, `.gitignore`

Author: Abdul Hanan — Computer Vision & AI Developer
