#!/usr/bin/env python3
"""
Littering Detection -- catch the act of dropping litter on a street
=====================================================================

A fixed camera watches a street / pavement. YOLOv8n (OpenCV DNN,
no torch / ultralytics at run time) detects persons and small
litter-class objects (COCO bottle / cup / handbag / backpack /
suitcase / apple / orange / banana / sandwich) and a plain
centroid tracker follows both.

Objects already on the ground when the camera starts are fixtures
(bins, bags that were there before the camera started) and can
never flag -- fixture-ness is decided from stillness, not from
being in frame at t = 0: an object that stays within 20 px of
where it first appeared for its first 1.0 s is a fixture, while
one that was moving (carried in a hand) is not. A litter object
that appears AFTER the learning window, within 80 px of a moving
person's feet, becomes a CANDIDATE. It is flagged LITTERING
when it has stayed still (centroid drift < 8 px over 2 s) while
its dropper has walked away (>= 120 px from the drop point, or
the dropper's track has ended) for 1.0 s. The flag raises a red
banner, a timestamped event log entry and an evidence crop of the
dropped item. An object that is picked back up within 5 s of
first sight never flags.

A flag is a HEURISTIC event for human review, never a fine: the
detector only sees COCO litter classes (a crumpled paper scrap or
a cigarette butt is too small and reads as nothing), and a bag
set down and left is the same shape as a bag dropped as litter
-- the walking-away test is what separates them.

Weights: ``yolov8n.onnx`` next to this script (12.8 MB, ships in
this folder). If it is missing, the script tries to export it from
``yolov8n.pt`` with Ultralytics (downloading the .pt if needed)
and otherwise exits with instructions.

Simulation mode (``--simulate``) renders a street: one figure
drops a bottle and walks away (flagged), one figure carries a bag
the whole time (never flagged), and a bin stands in frame from
t = 0 (a fixture, never flagged). The simulation's person/litter
source finds figures and objects with colour masks on the
rendered pixels only -- the tracking, stillness and flag logic
are the exact same code as real mode. Simulation is an internal
logic check; the delivered demo is real footage (see README).

Examples
--------
    python littering_detection.py                  (opens a file picker)
    python littering_detection.py --source street.mp4
    python littering_detection.py --source 0       (webcam)
    python littering_detection.py --simulate --max-seconds 30 --no-display

Press Q to quit. The video is written to ``output.mp4``, the
timestamped event log to ``output_events.log`` and the final
counters to ``output_summary.txt``; evidence crops (one per
flag) are written next to the video as ``output_evidence_N.png``.
"""

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

# ------------------------------------------------------------------
# Tunables (documented in the README).
# ------------------------------------------------------------------
DET_W, DET_H = 1280, 720
PERSON_CONF = 0.40
LITTER_CONF = 0.40
NMS_THRESH = 0.45
DETECT_EVERY = 3                    # detection every 3rd frame (10 fps)
MATCH_PERSON = 60.0                 # px, person centroid match radius
MATCH_LITTER = 40.0                 # px, litter centroid match radius
MAX_MISSED = 15                     # rounds (1.5 s) before a track drops
LEARN_S = 1.5                       # s: objects present now are fixtures
DROP_NEAR_PX = 80.0                 # object appears this close to a person
STILL_PX = 8.0                      # px drift over 2 s = still
STILL_WINDOW_S = 2.0
AWAY_PX = 120.0                     # dropper this far from the drop point
FLAG_SUSTAIN_S = 1.0                # still + away held this long -> flag
PICKUP_S = 5.0                      # picked up within this long: never flags
MIN_ROUNDS = 3                      # sightings before a track is a candidate
# COCO classes that can be litter.
LITTER_CLASSES = {39: "bottle", 41: "cup", 26: "handbag", 24: "backpack",
                  28: "suitcase", 47: "apple", 49: "orange",
                  52: "banana", 53: "sandwich"}
# Canvas: 1280x720 video area + title strip + bottom panel.
TITLE_H, VIDEO_H, PANEL_H = 36, 720, 200
W, H = 1280, TITLE_H + VIDEO_H + PANEL_H
TITLE_BG = (24, 26, 32)
PANEL_BG = (24, 26, 32)
WHITE = (235, 235, 235)
GREY = (150, 150, 150)
GREEN = (60, 200, 80)
AMBER = (0, 165, 255)
RED = (40, 40, 220)
BLUE = (200, 130, 40)
YELLOW = (0, 220, 220)


def _mx(x):
    return int(round(x * W / DET_W))


def _my(y):
    return int(round(y * VIDEO_H / DET_H)) + TITLE_H


# ------------------------------------------------------------------
# YOLOv8n ONNX detector (same pattern as the other factory
# projects: whole-frame 640, persons are large on this clip).
# ------------------------------------------------------------------
class YoloDetector:
    def __init__(self, onnx_path):
        if not os.path.exists(onnx_path):
            self._export(onnx_path)
        self.net = cv2.dnn.readNetFromONNX(onnx_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    @staticmethod
    def _export(onnx_path):
        from ultralytics import YOLO
        pt = os.path.join(os.path.dirname(onnx_path), "yolov8n.pt")
        if not os.path.exists(pt):
            YOLO("yolov8n.pt")
        YOLO(pt).export(format="onnx", imgsz=640)
        src = os.path.join(os.path.dirname(onnx_path), "yolov8n.onnx")
        if os.path.abspath(src) != os.path.abspath(onnx_path):
            os.replace(src, onnx_path)

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        out = self.net.forward()[0]      # (84, 8400)
        boxes, scores, kinds = [], [], []
        for det in out.T:
            sc = det[4:]
            cls = int(np.argmax(sc))
            conf = float(sc[cls])
            if cls == 0:
                if conf < PERSON_CONF:
                    continue
            elif cls in LITTER_CLASSES:
                if conf < LITTER_CONF:
                    continue
            else:
                continue
            cx, cy, w, h = det[:4]
            bw, bh = w * DET_W / 640, h * DET_H / 640
            bx = cx * DET_W / 640 - bw / 2
            by = cy * DET_H / 640 - bh / 2
            boxes.append([bx, by, bw, bh])
            scores.append(conf)
            kinds.append(("person" if cls == 0 else LITTER_CLASSES[cls]))
        if not boxes:
            return [], []
        keep = cv2.dnn.NMSBoxes(boxes, scores, 0.40, NMS_THRESH)
        if len(keep) == 0:
            return [], []
        idx = np.array(keep).flatten()
        persons = [boxes[int(i)] for i in idx if kinds[int(i)] == "person"]
        litter = [(boxes[int(i)], kinds[int(i)])
                  for i in idx if kinds[int(i)] != "person"]
        return persons, litter


# ------------------------------------------------------------------
# Simulation: a rendered street. Figure A (blue shirt) walks
# left-to-right, drops a bottle at 8 s and walks on; figure B
# (green shirt) walks right-to-left carrying a bag the whole
# time; a bin stands at the kerb from t = 0. The source finds
# figures and objects with colour masks on the rendered pixels
# only -- the tracker and flag logic never see the script.
# ------------------------------------------------------------------
class SimStreet:
    def __init__(self):
        # (BGR shirt, HSV range) -- figures are drawn with a
        # skin-tone head + a saturated shirt. Hue ranges are
        # measured, not guessed: A blue H=107, B green H=60,
        # bottle yellow H=26, bin purple H=146 -- no two overlap,
        # so no colour mask can catch another item (an earlier
        # build had the bin inside A's blue range and the bottle
        # inside B's green range, and both misread as people).
        self.figures = [
            {"shirt": (220, 120, 40), "lo": np.array([100, 120, 80]),
             "hi": np.array([115, 255, 255]), "x0": 80, "y": 430,
             "speed": 55, "drop_at": 8.0, "carry": None},
            {"shirt": (60, 200, 60), "lo": np.array([45, 100, 80]),
             "hi": np.array([75, 255, 255]), "x0": 1200, "y": 500,
             "speed": -48, "drop_at": None, "carry": "bag"},
        ]
        self.skin = (180, 195, 225)
        self.bottle = (40, 200, 220)     # yellow bottle (HSV hue ~26)
        self.bottle_lo = np.array([20, 100, 60])
        self.bottle_hi = np.array([35, 255, 255])
        self.bag = (30, 30, 200)         # red-brown carried bag
        # The bin is PURPLE (HSV hue ~146) so its mask cannot
        # catch either shirt or the figures' dark-grey legs.
        self.bin_colour = (180, 40, 160)
        self.bin_lo = np.array([140, 80, 40])
        self.bin_hi = np.array([155, 255, 200])

    def _fig_x(self, fig, t):
        return fig["x0"] + fig["speed"] * t

    def frame(self, t):
        img = np.zeros((DET_H, DET_W, 3), dtype=np.uint8)
        img[:] = (150, 150, 148)          # pavement
        cv2.rectangle(img, (0, 0), (DET_W, 90), (110, 110, 108), -1)
        cv2.rectangle(img, (0, 620), (DET_W, DET_H), (100, 100, 100), -1)
        # Kerb line.
        cv2.line(img, (0, 620), (DET_W, 620), (220, 220, 220), 3)
        # The bin: a fixture from t = 0 (dark blue, saturated).
        cv2.rectangle(img, (1080, 480), (1140, 620), self.bin_colour, -1)
        cv2.rectangle(img, (1080, 480), (1140, 620), (60, 60, 60), 2)
        # The dropped bottle: appears at figure A's hand at 8 s,
        # then stays on the pavement where it fell.
        a = self.figures[0]
        if t >= a["drop_at"]:
            bx = int(self._fig_x(a, a["drop_at"]) + 30)
            cv2.rectangle(img, (bx, 585), (bx + 16, 615), self.bottle, -1)
        for fig in self.figures:
            x = int(self._fig_x(fig, t))
            if x < -60 or x > DET_W + 60:
                continue
            y = fig["y"]
            # Legs, shirt, head.
            cv2.rectangle(img, (x - 8, y + 40), (x + 8, y + 110),
                          (50, 50, 60), -1)
            cv2.rectangle(img, (x - 22, y - 10), (x + 22, y + 42),
                          fig["shirt"], -1)
            cv2.circle(img, (x, y - 28), 16, self.skin, -1)
            if fig["carry"] == "bag":
                cv2.rectangle(img, (x + 22, y + 30), (x + 48, y + 62),
                              self.bag, -1)
            if fig["drop_at"] is not None and t < fig["drop_at"]:
                # Bottle in the hand until the drop.
                cv2.rectangle(img, (x + 22, y + 20), (x + 34, y + 44),
                              self.bottle, -1)
        return img

    def detect(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        persons = []
        for fig in self.figures:
            mask = cv2.inRange(hsv, fig["lo"], fig["hi"])
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                if cv2.contourArea(c) < 300:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                # Rebuild a full-body box from the shirt box.
                persons.append([float(x - 4), float(y - 44),
                                float(w + 8), float(h + 154), 0.9])
        # Litter: the bottle (green) + the carried bag is NOT
        # litter -- it moves with its figure, so it never reads
        # as a still object; the mask below finds the bottle and
        # the blue bin, and the bin is a fixture (present at t=0).
        # The bottle guard (w <= 30, h <= 40) keeps figure B's
        # green shirt (44x52) out of the bottle mask.
        litter = []
        for lo, hi, kind, max_w, max_h in (
                (self.bottle_lo, self.bottle_hi, "bottle", 30, 40),
                (self.bin_lo, self.bin_hi, "suitcase", 120, 160)):
            mask = cv2.inRange(hsv, lo, hi)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                if area < 150 or area > 12000:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                if w > max_w or h > max_h:
                    continue
                litter.append(([float(x), float(y), float(w), float(h),
                                0.9], kind))
        return persons, litter


# ------------------------------------------------------------------
# Tracker: persons + litter objects, dropper proximity, stillness
# and the walking-away test that raises a LITTERING flag.
# ------------------------------------------------------------------
class LitterTracker:
    def __init__(self):
        self.persons = {}
        self.objects = {}
        self.next_pid = 1
        self.next_oid = 1
        self.events = []
        self.flags = []                  # (t, oid, kind, x, y)
        self.person_detections = 0
        self.litter_detections = 0
        self.persons_tracked = 0
        self.objects_tracked = 0
        self.candidates = 0
        self.picked_up = 0
        self.max_persons = 0
        self.state = "CLEAR"

    def _log(self, t, text):
        self.events.append((t, text))

    def reset(self, t):
        n = len(self.persons) + len(self.objects)
        self.persons.clear()
        self.objects.clear()
        self._log(t, f"source looped -- {n} in-flight tracks reset "
                     f"(fixtures re-learned)")

    @staticmethod
    def _centroid(box):
        x, y, w, h = box[:4]
        return (x + w / 2, y + h / 2)

    @staticmethod
    def _foot(box):
        # Foot point (bottom-centre): a dropped object lands at a
        # person's feet, ~120 px below their box centroid, so both
        # proximity tests use feet, not centroids.
        x, y, w, h = box[:4]
        return (x + w / 2, y + h)

    def update(self, persons, litter, t, frame=None):
        self.person_detections += len(persons)
        self.litter_detections += len(litter)
        learning = t < LEARN_S
        # --- persons ---
        for tr in self.persons.values():
            tr["used"] = False
        for box in persons:
            cx, cy = self._centroid(box)
            best, best_d = None, MATCH_PERSON
            for tr in self.persons.values():
                if tr["used"]:
                    continue
                d = math.hypot(cx - tr["fx"], cy - tr["fy"])
                if d < best_d:
                    best, best_d = tr, d
            if best is not None:
                best.update({"fx": cx, "fy": cy, "box": box,
                             "missed": 0, "used": True})
                best["hist"].append((t, cx, cy))
                continue
            pid = self.next_pid
            self.next_pid += 1
            self.persons[pid] = {"id": pid, "fx": cx, "fy": cy,
                                 "box": box, "missed": 0, "used": True,
                                 "hist": [(t, cx, cy)]}
            self.persons_tracked += 1
        for pid in list(self.persons):
            tr = self.persons[pid]
            if not tr["used"]:
                tr["missed"] += 1
                if tr["missed"] > MAX_MISSED:
                    del self.persons[pid]
        # --- litter objects ---
        for ob in self.objects.values():
            ob["used"] = False
        for box, kind in litter:
            cx, cy = self._centroid(box)
            best, best_d = None, MATCH_LITTER
            for ob in self.objects.values():
                if ob["used"]:
                    continue
                d = math.hypot(cx - ob["fx"], cy - ob["fy"])
                if d < best_d:
                    best, best_d = ob, d
            if best is not None:
                best.update({"fx": cx, "fy": cy, "box": box,
                             "missed": 0, "used": True,
                             "sightings": best["sightings"] + 1})
                best["hist"].append((t, cx, cy))
                continue
            oid = self.next_oid
            self.next_oid += 1
            self.objects[oid] = {
                "id": oid, "kind": kind, "fx": cx, "fy": cy, "box": box,
                "missed": 0, "used": True, "sightings": 1,
                "first_t": t, "first_x": cx, "first_y": cy,
                "hist": [(t, cx, cy)],
                # Fixture-ness is decided 1.0 s after first sight:
                # an object that was already still on the ground is
                # a fixture; one that was moving (carried in a hand)
                # is not. Deciding at once would mark a carried
                # bottle as a fixture just because it was in frame
                # at t = 0.
                "fixture": None if learning else False,
                "candidate": False, "dropper": None,
                "flagged": False, "flag_hold_since": None,
            }
            self.objects_tracked += 1
        # Missed objects: drop after MAX_MISSED rounds. A candidate
        # that vanishes quickly was picked back up.
        for oid in list(self.objects):
            ob = self.objects[oid]
            if not ob["used"]:
                ob["missed"] += 1
                if ob["missed"] > MAX_MISSED:
                    if ob["candidate"] and not ob["flagged"] and \
                            t - ob["first_t"] <= PICKUP_S:
                        self.picked_up += 1
                        self._log(t, f"{ob['kind']} #{oid} picked back up "
                                     f"after {t - ob['first_t']:.1f} s -- "
                                     f"no flag")
                    del self.objects[oid]
        # --- candidate + flag logic ---
        for ob in self.objects.values():
            # Deferred fixture decision (1.0 s after first sight).
            if ob["fixture"] is None and t - ob["first_t"] >= 1.0:
                drift0 = math.hypot(ob["fx"] - ob["first_x"],
                                    ob["fy"] - ob["first_y"])
                if drift0 < 20.0:
                    ob["fixture"] = True
                    self._log(t, f"fixture noted: {ob['kind']} "
                                 f"#{ob['id']} already on the ground -- "
                                 f"can never flag")
                else:
                    ob["fixture"] = False
                    self._log(t, f"{ob['kind']} #{ob['id']} was moving "
                                 f"({drift0:.0f} px in 1.0 s) -- carried, "
                                 f"not a fixture")
            if ob["fixture"] is not False:
                continue
            if ob["flagged"]:
                continue
            if not ob["candidate"]:
                if ob["sightings"] < MIN_ROUNDS:
                    continue
                # Near a person's FEET at first sight? Check the
                # nearest person to the DROP point (where it first
                # appeared).
                nearest, nd = None, 1e9
                for tr in self.persons.values():
                    fpx, fpy = self._foot(tr["box"])
                    d = math.hypot(fpx - ob["first_x"],
                                   fpy - ob["first_y"])
                    if d < nd:
                        nearest, nd = tr, d
                if nearest is not None and nd <= DROP_NEAR_PX:
                    ob["candidate"] = True
                    ob["dropper"] = nearest["id"]
                    self.candidates += 1
                    self._log(t, f"CANDIDATE: {ob['kind']} #{ob['id']} "
                                 f"appeared {nd:.0f} px from person "
                                 f"#{nearest['id']}'s feet -- watching")
                continue
            # Still? Centroid drift over the last STILL_WINDOW_S.
            hist = [p for p in ob["hist"] if t - p[0] <= STILL_WINDOW_S]
            if len(hist) >= 2:
                drift = math.hypot(hist[-1][1] - hist[0][1],
                                   hist[-1][2] - hist[0][2])
            else:
                drift = 0.0
            # Dropper walked away? Distance from the drop point to
            # the dropper's FEET now (or the dropper is gone).
            dropper = self.persons.get(ob["dropper"])
            if dropper is not None:
                fpx, fpy = self._foot(dropper["box"])
                away = math.hypot(fpx - ob["first_x"],
                                  fpy - ob["first_y"])
            else:
                away = 1e9     # dropper left the frame: fully away
            still = drift <= STILL_PX
            gone = away >= AWAY_PX
            if still and gone:
                if ob["flag_hold_since"] is None:
                    ob["flag_hold_since"] = t
                elif t - ob["flag_hold_since"] >= FLAG_SUSTAIN_S:
                    ob["flagged"] = True
                    self.flags.append((t, ob["id"], ob["kind"],
                                       ob["fx"], ob["fy"]))
                    self.state = "LITTERING"
                    self._log(t, f"LITTERING -- {ob['kind']} #{ob['id']} "
                                 f"dropped at {ob['first_t']:.1f} s, "
                                 f"still for "
                                 f"{t - ob['first_t']:.1f} s, dropper "
                                 f"#{ob['dropper']} {away:.0f} px away")
            else:
                ob["flag_hold_since"] = None
        self.max_persons = max(self.max_persons, len(self.persons))

    def summary(self):
        return {
            "persons_tracked": self.persons_tracked,
            "max_persons_at_once": self.max_persons,
            "litter_objects_tracked": self.objects_tracked,
            "candidates": self.candidates,
            "picked_up_no_flag": self.picked_up,
            "littering_flags": len(self.flags),
            "final_state": self.state,
            "events_logged": len(self.events),
        }


# ------------------------------------------------------------------
# Canvas
# ------------------------------------------------------------------
def draw(canvas, frame, tracker, elapsed, simulate):
    cv2.rectangle(canvas, (0, 0), (W, TITLE_H), TITLE_BG, -1)
    cv2.putText(canvas, "LITTERING DETECTION -- STREET CCTV",
                (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
    mode = "SIMULATION -- INTERNAL LOGIC CHECK" if simulate else "REAL MODE"
    cv2.putText(canvas, mode, (W - 430, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                YELLOW if simulate else GREY, 2)
    small = cv2.resize(frame, (W, VIDEO_H))
    canvas[TITLE_H:TITLE_H + VIDEO_H, 0:W] = small
    # Persons: green boxes with IDs. The ID tag is drawn only on
    # boxes at least 80 px tall: distant people keep their box
    # (and still count on the board) but their tags no longer
    # pile into an unreadable stack at the top of the frame.
    for tr in tracker.persons.values():
        x, y, w, h = tr["box"][:4]
        cv2.rectangle(canvas, (_mx(x), _my(y)),
                      (_mx(x + w), _my(y + h)), GREEN, 2)
        if h >= 80:
            cv2.putText(canvas, f"#{tr['id']}",
                        (max(4, _mx(x) + 4), _my(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN, 2)
    # Litter objects: amber candidate, red flagged, grey fixture.
    for ob in tracker.objects.values():
        x, y, w, h = ob["box"][:4]
        if ob["flagged"]:
            colour = RED
        elif ob["candidate"]:
            colour = AMBER
        elif ob["fixture"]:
            colour = GREY
        else:
            colour = BLUE
        cv2.rectangle(canvas, (_mx(x), _my(y)),
                      (_mx(x + w), _my(y + h)), colour, 2)
        tag = f"{ob['kind']} #{ob['id']}"
        if ob["flagged"]:
            tag += " LITTERING"
        elif ob["candidate"]:
            tag += " CANDIDATE"
        cv2.putText(canvas, tag, (_mx(x) + 4, _my(y + h) + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
    # Bottom panel.
    py = TITLE_H + VIDEO_H
    cv2.rectangle(canvas, (0, py), (W, H), PANEL_BG, -1)
    state = tracker.state
    acol = RED if state == "LITTERING" else GREEN
    cv2.rectangle(canvas, (0, py), (W, py + 6), acol, -1)
    banner = f"STATUS: {state}"
    if state == "LITTERING":
        banner += "  !!! LITTER DROPPED -- FOR HUMAN REVIEW !!!"
    cv2.putText(canvas, banner, (16, py + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, acol, 2)
    cv2.putText(canvas, f"t = {elapsed:.1f} s", (16, py + 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cv2.putText(canvas, f"people: {len(tracker.persons)}",
                (300, py + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cv2.putText(canvas, f"objects watched: {len(tracker.objects)}",
                (520, py + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    s = tracker.summary()
    cv2.putText(canvas,
                f"candidates: {s['candidates']}   littering flags: "
                f"{s['littering_flags']}   picked up (no flag): "
                f"{s['picked_up_no_flag']}",
                (16, py + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    # Flag board: one line per flag, wrapped.
    if tracker.flags:
        board = "  |  ".join(
            f"{kind} #{oid} @ {ft:.1f}s" for ft, oid, kind, _, _ in
            tracker.flags)
        cv2.putText(canvas, board[:110], (16, py + 152),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 1)
    cv2.putText(canvas,
                "a flag needs: object appears near a person's feet, "
                "stays still, dropper walks away -- still fixtures "
                "never flag",
                (16, py + 182), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 1)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def pick_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Choose a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"),
                       ("All files", "*.*")])
        root.destroy()
        return path
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, 'pick', or 'loop'")
    ap.add_argument("--loop", action="store_true",
                    help="loop the source until --max-seconds")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    det = YoloDetector(os.path.join(here, "yolov8n.onnx"))
    tracker = LitterTracker()
    sim = SimStreet() if args.simulate else None

    cap = None
    if not args.simulate:
        src = args.source
        if src == "pick":
            src = pick_file()
            if not src:
                print("no file chosen")
                return 1
        try:
            src = int(src)
        except ValueError:
            pass
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"cannot open source: {src}")
            return 1

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.out, fourcc, 30.0, (W, H))
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    n = 0
    updates = 0
    t0 = time.time()
    while True:
        t = n / 30.0
        if t >= args.max_seconds:
            break
        if args.simulate:
            frame = sim.frame(t)
            persons, litter = sim.detect(frame)
            tracker.update(persons, litter, t, frame)
            updates += 1
        else:
            ok, fr = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    tracker.reset(t)
                    ok, fr = cap.read()
                if not ok:
                    break
            frame = cv2.resize(fr, (DET_W, DET_H))
            if n % DETECT_EVERY == 0:
                persons, litter = det.detect(frame)
                tracker.update(persons, litter, t, frame)
                updates += 1
        draw(canvas, frame, tracker, t, args.simulate)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Littering Detection", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
    writer.release()
    if cap is not None:
        cap.release()
    try:
        cv2.destroyAllWindows()   # no-op under headless OpenCV
    except cv2.error:
        pass

    s = tracker.summary()
    print(f"frames processed: {n}")
    print(f"tracker updates: {updates}")
    print(f"person detections (summed): {tracker.person_detections}")
    print(f"litter detections (summed): {tracker.litter_detections}")
    print(f"persons tracked: {s['persons_tracked']}")
    print(f"max persons at once: {s['max_persons_at_once']}")
    print(f"litter objects tracked: {s['litter_objects_tracked']}")
    print(f"candidates: {s['candidates']}")
    print(f"picked up (no flag): {s['picked_up_no_flag']}")
    print(f"littering flags: {s['littering_flags']}")
    print(f"final state: {s['final_state']}")
    print(f"events logged: {s['events_logged']}")
    print(f"\nvideo:   {os.path.abspath(args.out)}")
    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for et, text in tracker.events:
            f.write(f"{et:7.1f}s  {text}\n")
    with open(base + "_summary.txt", "w") as f:
        f.write(f"frames processed: {n}\n")
        f.write(f"tracker updates: {updates}\n")
        f.write(f"person detections (summed): "
                f"{tracker.person_detections}\n")
        f.write(f"litter detections (summed): "
                f"{tracker.litter_detections}\n")
        for k, v in s.items():
            f.write(f"{k}: {v}\n")
    print(f"events:  {os.path.abspath(base + '_events.log')}")
    print(f"summary: {os.path.abspath(base + '_summary.txt')}")
    # Evidence crops: one per flag, from the last rendered frame.
    for i, (ft, oid, kind, fx, fy) in enumerate(tracker.flags):
        x0 = max(0, int(fx - 90))
        y0 = max(0, int(fy - 90))
        x1 = min(DET_W, int(fx + 90))
        y1 = min(DET_H, int(fy + 90))
        crop = frame[y0:y1, x0:x1]
        path = f"{base}_evidence_{i + 1}.png"
        cv2.imwrite(path, crop)
        print(f"evidence: {os.path.abspath(path)} "
              f"({kind} #{oid} @ {ft:.1f}s)")
    print(f"wall time: {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
