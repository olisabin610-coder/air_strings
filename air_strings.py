"""
AIR STRINGS - pull glowing strings out of the air and play them with your hands.

Install (once), in the VS Code terminal:   python -m pip install mediapipe
Run:                                       python air_strings.py

  Pinch with both hands, then pull apart  -> make a string (long = low note)
  Let go                                  -> it stays in the air
  Flick a finger through it               -> play it
  Pinch one end and move it               -> bend the note
  Squash it to nothing                    -> delete it
  Keys:  C = clear all strings     Q or Esc = quit
"""
import math
import random
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

# ---------------- Settings you can play with ----------------
CAMERA = 0                             # try 1 if the wrong camera opens
SCALE = ["C", "D", "Eb", "G", "Ab"]    # which notes are allowed
LOWEST, HIGHEST = "G3", "G6"           # note of the longest / shortest string
SHORT, LONG = 0.06, 0.46               # those string lengths, as a part of screen width
PINCH_ON = 0.25                        # thumb-index gap that starts a pinch (1 = palm length)
PINCH_OFF = 0.40                       # gap that ends it (bigger, so it can't flicker)
GRAB_RADIUS = 0.06                     # how close to a string's end you must pinch to grab it
MIN_FLICK = 0.25                       # slowest finger that plays, in screen widths per second
MAX_STRINGS = 8
VOLUME = 0.35

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_FILE = Path(__file__).with_name("hand_landmarker.task")

# MediaPipe gives 21 points per hand. These pairs are the bones between them.
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
         (18, 19), (19, 20), (0, 17)]
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_KNUCKLE = 0, 4, 8, 9
PLUCK_TIPS = [8, 12, 16, 20]

# Colors in OpenCV are (blue, green, red)
WHITE, GREEN, RED = (255, 255, 255), (60, 255, 89), (24, 36, 255)
GRAY, CYAN, ORANGE, YELLOW = (150, 145, 145), (224, 214, 127), (90, 138, 201), (122, 210, 255)


# ---------------- Notes ----------------
SEMITONE = {"C": 0, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5,
            "Gb": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}


def midi(name):
    """Turn a note name like 'A4' into its number (69)."""
    return SEMITONE[name[:-1]] + 12 * (int(name[-1]) + 1)


def make_notes():
    """Every allowed note from low to high, as (name, frequency, color)."""
    notes = []
    for octave in range(9):
        for n in sorted(SCALE, key=SEMITONE.get):
            number = midi(f"{n}{octave}")
            if midi(LOWEST) <= number <= midi(HIGHEST):
                hue = (SEMITONE[n] * 15 + 10) % 180
                bgr = cv2.cvtColor(np.uint8([[[hue, 130, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
                notes.append((f"{n}{octave}", 440 * 2 ** ((number - 69) / 12),
                              tuple(int(c) for c in bgr)))
    return notes


NOTES = make_notes()


# ---------------- Sound ----------------
class Synth:
    """Makes the sound. The sound card calls `callback` whenever it needs more samples."""
    RATE = 44100

    def __init__(self):
        self.voices = []
        self.echo = np.zeros(int(self.RATE * 0.28))
        self.echo_position = 0
        self.stream = None

    def start(self):
        try:
            import sounddevice
            self.stream = sounddevice.OutputStream(
                samplerate=self.RATE, channels=1, latency="low", callback=self.callback)
            self.stream.start()
        except Exception as error:
            self.stream = None
            print("No sound:", error)

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()

    def callback(self, out, frames, time_info, status):
        out[:, 0] = self.render(frames)

    def render(self, frames):
        mix = np.zeros(frames)
        for voice in list(self.voices):
            mix += voice.render(frames)
            if voice.dead and voice.level < 1e-4:
                self.voices.remove(voice)
        # Echo: mix in what was played 0.28 seconds ago.
        spots = (self.echo_position + np.arange(frames)) % len(self.echo)
        if frames <= len(self.echo):
            mix += 0.3 * self.echo[spots]
            self.echo[spots] = mix
            self.echo_position = (self.echo_position + frames) % len(self.echo)
        return np.tanh(mix * VOLUME)      # tanh stops loud chords from crackling


class Voice:
    """The sound of one string: a few sine waves that fade out, high ones fastest."""
    def __init__(self):
        self.freq = self.target = 440.0
        self.phase = 0.0
        self.level = self.attack = 0.0
        self.dead = False
        self.harmonics = np.arange(1, 7)
        self.tone = np.zeros(6)

    def pluck(self, strength):
        self.level = 0.3 + 0.7 * strength
        self.tone = self.level * np.array([1, .55, .4, .22, .15, .1])

    def render(self, frames):
        t = np.arange(1, frames + 1) / Synth.RATE
        # Slide to the target note, so a ringing string bends when you stretch it.
        freq = self.target + (self.freq - self.target) * np.exp(-t / 0.025)
        phase = self.phase + np.cumsum(freq) * 2 * math.pi / Synth.RATE
        fade_speed = (8 if self.dead else 1.5) + 1.6 * (self.harmonics - 1)
        fade = self.tone[:, None] * np.exp(-fade_speed[:, None] * t)
        # `attack` follows the volume a tiny bit late, which avoids a click.
        loudness = self.level if self.tone[0] else 0.0
        ramp = loudness + (self.attack - loudness) * np.exp(-t / 0.004)
        gain = ramp / self.level if self.level > 1e-6 else 0
        wave = (fade * np.sin(self.harmonics[:, None] * phase)).sum(axis=0) * gain
        self.freq, self.phase = float(freq[-1]), float(phase[-1] % (2 * math.pi))
        self.tone = fade[:, -1].copy()
        new_level = float(self.tone[0])
        self.attack = float(ramp[-1]) * (new_level / self.level if self.level > 1e-6 else 0)
        self.level = new_level
        return wave


# ---------------- Strings and hands ----------------
class String:
    def __init__(self, a, b, voice):
        self.ends = [np.array(a, float), np.array(b, float)]
        self.voice = voice
        self.note = None
        self.plucked_at = -1e9
        self.strength = 0.0
        self.is_new = True

    @property
    def length(self):
        return float(np.linalg.norm(self.ends[1] - self.ends[0]))

    @property
    def name(self):
        return NOTES[self.note][0]

    @property
    def color(self):
        return NOTES[self.note][2]

    def retune(self, width):
        t = min(max((self.length / width - SHORT) / (LONG - SHORT), 0), 1)
        exact = (1 - t) * (len(NOTES) - 1)
        # Only change once clearly past the halfway point, so the note doesn't wobble.
        if self.note is None or abs(exact - self.note) > 0.65:
            self.note = round(exact)
            self.voice.target = NOTES[self.note][1]

    def locate(self, point):
        """(distance from the line, + or - for the side; position along it from 0 to 1)"""
        d, p = self.ends[1] - self.ends[0], point - self.ends[0]
        length = self.length or 1
        return (d[0] * p[1] - d[1] * p[0]) / length, float(d @ p) / length ** 2


class Hand:
    def __init__(self, points, now):
        self.points, self.seen = points, now
        self.previous, self.elapsed = None, 0
        self.pinching = False
        self.holding = None      # (string, which end) while dragging
        self.sides = {}          # where each fingertip was, for each string


class AirStrings:
    def __init__(self, synth):
        self.synth = synth
        self.hands, self.strings, self.sparks = [], [], []
        self.log_lines = []
        self.width, self.height = 1280, 720
        self.last_tip_log = self.last_draw = 0
        self.fps = self.track_ms = 0

    def log(self, event, action, color):
        self.log_lines = (self.log_lines + [(event, action, color)])[-10:]

    def remove(self, string):
        string.voice.dead = True
        self.strings.remove(string)
        for hand in self.hands:
            hand.sides.pop(string, None)
            if hand.holding and hand.holding[0] is string:
                hand.holding = None

    def clear(self):
        for string in list(self.strings):
            self.remove(string)

    # ---- one step: take the detected hands and update everything ----
    def update(self, detected, now):
        self.match_hands(detected, now)
        visible = [h for h in self.hands if h.seen == now]
        for hand in visible:
            self.update_pinch(hand)
        for string in self.strings:
            string.retune(self.width)
        for hand in visible:
            self.check_plucks(hand, now)
        if visible and now - self.last_tip_log > 0.9:
            self.last_tip_log = now
            hand = random.choice(visible)
            x, y = hand.points[INDEX_TIP] / (self.width, self.height)
            self.log(f"index tip {x:.3f}, {y:.3f}", f"gap {hand.gap:.2f}", GRAY)

    def match_hands(self, detected, now):
        """Decide which detected hand is which hand from the last frame: the nearest one."""
        pairs = sorted(((float(np.linalg.norm(p[MIDDLE_KNUCKLE] - h.points[MIDDLE_KNUCKLE])), i, j)
                        for i, p in enumerate(detected) for j, h in enumerate(self.hands)))
        used, matched = set(), set()
        for distance, i, j in pairs:
            if i in used or j in matched or distance > self.width * 0.35:
                continue
            used.add(i)
            matched.add(j)
            hand = self.hands[j]
            hand.elapsed = now - hand.seen
            hand.previous = hand.points if hand.elapsed < 0.15 else None
            hand.points, hand.seen = detected[i], now
        # Tracking can lose a hand for a frame or two, so wait a moment before giving up.
        for hand in [h for h in self.hands if now - h.seen > 0.25]:
            self.let_go(hand)
            self.hands.remove(hand)
            self.log("hand left the picture", "let it go", ORANGE)
        for i, points in enumerate(detected):
            if i not in used and len(self.hands) < 2:
                self.hands.append(Hand(points, now))
                self.log("new hand, 21 points", "follow it", GREEN)

    def update_pinch(self, hand):
        p = hand.points
        palm = np.linalg.norm(p[WRIST] - p[MIDDLE_KNUCKLE]) or 1
        hand.gap = float(np.linalg.norm(p[THUMB_TIP] - p[INDEX_TIP]) / palm)
        hand.pinch_point = (p[THUMB_TIP] + p[INDEX_TIP]) / 2
        if not hand.pinching and hand.gap < PINCH_ON:
            self.start_pinch(hand)
        elif hand.pinching and hand.gap > PINCH_OFF:
            self.let_go(hand)
        if hand.holding:
            string, end = hand.holding
            # Move most of the way there each frame, which smooths out jitter.
            string.ends[end] += (hand.pinch_point - string.ends[end]) * 0.6

    def start_pinch(self, hand):
        hand.pinching = True
        self.log(f"fingers touch, gap {hand.gap:.2f}", "pinch", CYAN)
        # Is a free string end right here? Then grab it.
        taken = [(h.holding[0], h.holding[1]) for h in self.hands if h.holding]
        near = [(float(np.linalg.norm(s.ends[e] - hand.pinch_point)), i, e)
                for i, s in enumerate(self.strings) for e in (0, 1) if (s, e) not in taken]
        if near and min(near)[0] < self.width * GRAB_RADIUS:
            _, i, end = min(near)
            hand.holding = (self.strings[i], end)
            return
        # Otherwise, if the other hand pinches empty air too, pull a new string.
        others = [h for h in self.hands if h is not hand and h.pinching and not h.holding]
        if not others:
            return
        if len(self.strings) >= MAX_STRINGS:
            self.log("too many strings", "clear some", ORANGE)
            return
        string = String(others[0].pinch_point, hand.pinch_point, Voice())
        string.retune(self.width)
        self.synth.voices.append(string.voice)
        self.strings.append(string)
        others[0].holding, hand.holding = (string, 0), (string, 1)
        self.log("both hands pinch", "pull a string", CYAN)

    def let_go(self, hand):
        hand.pinching = False
        held, hand.holding = hand.holding, None
        if not held:
            return
        string = held[0]
        if string.length < self.width * 0.05:
            self.remove(string)
            self.log("string too short", "delete it", ORANGE)
        elif string.is_new:
            string.is_new = False
            number = self.strings.index(string) + 1
            self.log(f"let go, {string.length:.0f} px", f"string {number} is {string.name}", CYAN)

    def check_plucks(self, hand, now):
        """A finger plays a string if it was on one side last frame and is on the other now."""
        for string in self.strings:
            before = hand.sides.get(string)
            after = [string.locate(hand.points[tip]) for tip in PLUCK_TIPS]
            hand.sides[string] = after
            if (before is None or hand.previous is None or hand.holding
                    or now - string.plucked_at < 0.09):
                continue
            for tip, (side0, along0), (side1, along1) in zip(PLUCK_TIPS, before, after):
                if side0 * side1 > 0 or side0 == side1:
                    continue
                along = along0 + (along1 - along0) * side0 / (side0 - side1)
                speed = np.linalg.norm(hand.points[tip] - hand.previous[tip]) / hand.elapsed
                if 0 <= along <= 1 and speed > self.width * MIN_FLICK:
                    self.pluck(string, along, float(speed), now)
                    break

    def pluck(self, string, along, speed, now):
        string.plucked_at = now
        string.strength = min(max(speed / (self.width * 2), 0.15), 1)
        string.voice.pluck(string.strength)
        self.log(f"flick {speed:.0f} px/s", f"play {string.name}", string.color)
        a, b = string.ends
        for _ in range(int(20 + 40 * string.strength)):
            spot = a + (b - a) * min(max(along + random.uniform(-.25, .25), 0), 1)
            self.sparks.append([*spot, random.uniform(-160, 160), random.uniform(-260, 160),
                                random.uniform(0.5, 1.4), string.color])
        self.sparks = self.sparks[-500:]

    # ---- drawing ----
    def draw(self, picture, now):
        self.unit = max(self.width / 1280, 0.5)
        u, thin = self.unit, max(1, round(self.unit))
        for hand in self.hands:
            points = [(int(x), int(y)) for x, y in hand.points]
            for i, j in BONES:
                cv2.line(picture, points[i], points[j], RED, max(1, round(2.5 * u)), cv2.LINE_AA)
            for p in points:
                cv2.circle(picture, p, max(2, round(5 * u)), GREEN, -1, cv2.LINE_AA)

        # Draw everything that glows on a black picture, blur it, and add it on top.
        light = np.zeros_like(picture)
        for string in self.strings:
            self.draw_string(light, string, now, thin)
        self.draw_sparks(light, min(now - self.last_draw, 0.1))
        self.last_draw = now
        if self.strings or self.sparks:
            small = cv2.resize(light, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2.2 * u), (self.width, self.height))
            cv2.add(picture, light, picture)
            cv2.addWeighted(picture, 1, glow, 1.6, 0, picture)

        for string in self.strings:      # note names
            held = any(h.holding and h.holding[0] is string for h in self.hands)
            if held or now - string.plucked_at < 1:
                x, y = (string.ends[0] + string.ends[1]) / 2
                spot = (int(x - 16 * u), int(y - 20 * u))
                for color, thick in (((0, 0, 0), 5), (WHITE, 2)):
                    cv2.putText(picture, string.name, spot, cv2.FONT_HERSHEY_SIMPLEX,
                                0.7 * u, color, max(1, round(thick * u)), cv2.LINE_AA)
        self.draw_panel(picture, thin)
        return picture

    def draw_string(self, light, string, now, thin):
        a, b = string.ends
        age, length = now - string.plucked_at, string.length or 1
        ringing = string.strength * math.exp(-age * 2.2)
        along = (b - a) / length
        across = np.array([-along[1], along[0]])
        t = np.linspace(0, 1, 33)[:, None]
        shape = np.sin(math.pi * t) + 0.35 * np.sin(3 * math.pi * t + age * 20)
        size = min(length * 0.12, 46 * self.unit) * ringing

        def wave(bend, color, thick):
            line = np.int32(a + (b - a) * t + across * shape * bend)
            cv2.polylines(light, [line], False, color, thick, cv2.LINE_AA)

        if ringing > 0.02:               # faint copies: the blur of a vibrating string
            dim = tuple(c * 0.45 for c in string.color)
            for k in range(6):
                wave(size * math.sin(age * 55 + k), dim, thin)
        bend = size * 0.35 * math.cos(age * 70)
        wave(bend, string.color, max(2, round((4 + 3 * ringing) * self.unit)))
        wave(bend, WHITE, 2 * thin)
        for end in (a, b):               # little bar at each end
            tick = across * 8 * self.unit
            cv2.line(light, tuple(map(int, end - tick)), tuple(map(int, end + tick)), WHITE, 2 * thin)

    def draw_sparks(self, light, dt):
        for s in self.sparks:
            s[3] += 260 * dt
            s[0] += s[2] * dt * self.unit
            s[1] += s[3] * dt * self.unit
            s[4] -= dt
            glow = min(max(s[4] * 1.6, 0), 1)
            x, y = int(s[0]), int(s[1])
            tail = int((1 + abs(s[3]) * 0.02) * self.unit)
            color = tuple(c * glow for c in random.choice((WHITE, s[5])))
            cv2.line(light, (x, y), (x, y + tail), color, max(1, round(2 * self.unit)))
        self.sparks = [s for s in self.sparks if s[4] > 0]

    def draw_panel(self, picture, thin):
        u = self.unit
        w, h = int(420 * u), int(240 * u)
        x, y = self.width - w, self.height - h
        picture[y:, x:] = (picture[y:, x:] * 0.12).astype(np.uint8)
        cv2.rectangle(picture, (x, y), (self.width - 1, self.height - 1), (200, 200, 200), thin)
        cv2.line(picture, (x, y + int(26 * u)), (self.width, y + int(26 * u)), (200, 200, 200), thin)

        def text(words, left, top, color):
            cv2.putText(picture, words, (int(x + left * u), int(y + top * u)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43 * u, color, thin, cv2.LINE_AA)

        text("live tracking", 10, 18, WHITE)
        text(f"{self.fps:.0f} fps  {self.track_ms:.0f} ms", 300, 18, GREEN)
        text(f"hands {len(self.hands)}   points {len(self.hands) * 21}   "
             f"strings {len(self.strings)}", 10, 44, YELLOW)
        for i, (event, action, color) in enumerate(self.log_lines):
            fade = 0.45 + 0.55 * (i + 1) / len(self.log_lines)     # old lines are darker
            text("> " + event, 10, 64 + i * 18, tuple(c * fade for c in color))
            text("-> " + action, 235, 64 + i * 18, tuple(c * fade for c in WHITE))


# ---------------- Hand tracking ----------------
def make_tracker():
    if not MODEL_FILE.exists():
        print("Downloading the hand tracking model (8 MB, only the first time)...")
        unfinished = MODEL_FILE.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, unfinished)
        unfinished.replace(MODEL_FILE)
    # Reading the file here (not by path) also works in folders with special letters.
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL_FILE.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))


def find_hands(tracker, picture, now):
    """Return a list of hands. Each one is an array of 21 (x, y) points in pixels."""
    height, width = picture.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
    result = tracker.detect_for_video(image, int(now * 1000))
    return [np.array([(p.x * width, p.y * height) for p in hand]) for hand in result.hand_landmarks]


def main():
    camera = cv2.VideoCapture(CAMERA)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not camera.read()[0]:
        print("Can't read the camera. Close other apps that use it, check that VS Code is allowed\n"
              "to use the camera in your system's privacy settings, or change CAMERA to 1.")
        return
    tracker = make_tracker()
    synth = Synth()
    synth.start()
    app = AirStrings(synth)
    window = "Air Strings  (C = clear, Q = quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 720)
    start = last = time.perf_counter()
    try:
        while True:
            ok, picture = camera.read()
            if not ok:
                print("The camera stopped.")
                break
            picture = cv2.flip(picture, 1)          # like a mirror
            app.height, app.width = picture.shape[:2]
            now = time.perf_counter()
            hands = find_hands(tracker, picture, now - start)
            app.track_ms += ((time.perf_counter() - now) * 1000 - app.track_ms) * 0.1
            app.fps += (1 / max(now - last, 0.001) - app.fps) * 0.1
            last = now
            app.update(hands, now)
            cv2.imshow(window, app.draw(picture, now))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("c"):
                app.clear()
    finally:
        synth.stop()
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
