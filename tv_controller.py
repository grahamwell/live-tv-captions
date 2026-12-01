#!/usr/bin/env python3
"""
tv_controller.py - choose channels from your phone, with live English
captions on the TV.

Runs on the PC connected to the TV. It loads Whisper once, keeps one mpv
window open full screen, and serves a web page: open the address it prints
on your phone (same Wi-Fi), tap a channel, and adjust the captions while
you watch.

Usage:
  python tv_controller.py                # web page on port 8080
  python tv_controller.py --port 8090    # a different port
  python tv_controller.py --screen 1     # put mpv on the second display

Channels and their settings live in channels.json, next to this file.
live_subs.py must be in the same folder (its stream and caption code is
reused) and still works on its own with the .bat files.
"""
import argparse
import base64
import collections
import functools
import json
import math
import os
import queue
import re
import socket
import ssl
import subprocess
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# PyTorch (used for speaker detection) and faster-whisper each bring their
# own copy of Intel's OpenMP library on Windows; without this, loading the
# second stops Python with "OMP: Error #15".
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

import live_subs as ls
import speakers

HERE = os.path.dirname(os.path.abspath(__file__))
# Where the dish was last sent (degrees east, west negative), kept so the
# phone can show it after a restart. Only channels chosen on the phone
# update it: the receiver's own remote or a recording can move the dish
# without the controller knowing.
DISH_FILE = os.path.join(HERE, "dish.json")
# The channel last chosen, started again when the controller starts, so
# the TV comes on with a programme rather than a blank screen. Like
# dish.json, each PC keeps its own.
LAST_FILE = os.path.join(HERE, "last_channel.json")
PAGE_FILE = os.path.join(HERE, "remote.html")
SR = ls.SR

# Our own mpv control channel, so the controller and live_subs.py can't
# get their wires crossed if both are ever run at once.
ls.IPC = (r"\\.\pipe\tv-controller" if os.name == "nt"
          else "/tmp/tv-controller.sock")
# live_subs asks mpv for its option list on every style change; ask once.
ls.mpv_has_option = functools.lru_cache(maxsize=None)(ls.mpv_has_option)

# Same defaults as live_subs.py's command-line options.
DEFAULTS = {
    "lang": None, "delay": 10.0, "offset": 0.0, "margin": 50,
    "anchor": "bottom", "font_size": 46, "text_colour": "FFFFFF",
    "text_opacity": 100.0, "box_colour": "000000", "box_opacity": 75.0,
    "wait": 120.0, "min_chunk": 3.0, "max_chunk": 8.0, "silence": 0.01,
    # Not in live_subs.py's options: picture shape, deinterlacing, and
    # speaker changes.
    "aspect": "auto", "deinterlace": "auto",
    "speakers": "colour", "speaker_threshold": 0.35,
    # Missed speech: Whisper's no-speech cutoff (lines it thinks more likely
    # than this to be non-speech are dropped; 1 = keep everything; per
    # channel since 23 November), the voice detector's threshold (lower =
    # more sensitive; faster-whisper's default is 0.5), and whether to show
    # "..." where speech was heard but nothing came out of it.
    "no_speech": 0.6, "vad_threshold": 0.5, "gaps": "on",
}
# Settings that apply to every channel: changing them on the phone saves
# them as defaults straight away, and they carry over on channel changes.
GLOBAL_KEYS = ("speakers", "speaker_threshold", "vad_threshold", "gaps")
# Per-channel settings saved for the channel as soon as they're changed on
# the phone (no need to press "Save for this channel"). The value in
# "defaults" applies to channels that don't set their own.
SAVE_NOW_KEYS = ("no_speech",)
GAP_MARK = "\u2026"           # shown where speech was heard but not translated
GAP_MIN = 1.0                 # seconds: shorter dropped lines get no mark
HEARD_MIN = 1.5               # seconds of speech heard for a mark when
                              # Whisper returned nothing at all

# Lines Whisper is known to invent during music, applause or silence. They
# come from its training material: internet videos whose subtitles ended
# with a credit or a sign-off. Dropped (and noted in the phone's
# transcript). Lower case; any line containing one of these is dropped.
PHANTOMS = [
    "amara.org", "dimatorzok", "thanks for watching",
    "thank you for watching", "please subscribe", "like and subscribe",
    "subscribe to our channel", "subscribe to my channel",
    "untertitel im auftrag", "untertitelung", "sous-titrage st'",
    "sous-titres réalisés", "редактор субтитров", "субтитры сделал",
    "субтитры создавал", "корректор а.",
]
# Short subtitle credits in English ("Subtitles by X", "Subtitles made by
# the community of ..."), as Whisper's translation of the above.
PHANTOM_RE = re.compile(r"^\W*(subtitl|caption|transcri)\w*\b.{0,40}\b"
                        r"(by|community|editor)\b", re.I)


def phantom(text):
    t = text.lower()
    return any(p in t for p in PHANTOMS) or bool(
        len(t) < 80 and PHANTOM_RE.search(t))


# Whisper now and then writes English entirely in capitals, in the style of
# US television captions (a large part of its training material). Each
# chunk is translated separately, so it comes and goes. Such a chunk is
# translated again with a few recent captions as an example (Whisper tends
# to copy the example's style), which normally brings back ordinary case,
# names included. If it doesn't, the line is lowered to sentence case,
# keeping the words below as written here. Edit freely.
CAPS_KEEP = [
    "BBC", "ITV", "CNN", "NBC", "CBS", "ABC", "NATO", "UN", "EU", "UK",
    "USA", "UAE", "IDF", "FBI", "CIA", "NHS", "MP", "MPs", "PM", "GDP",
    "AI", "TV", "OK", "CEO", "G7", "G20", "IMF", "OPEC", "LNG", "ISIS",
    "COVID", "BRICS", "NASA", "FIFA", "UEFA", "IAEA", "OSCE", "Mr", "Mrs",
    "Ms", "Dr", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "Saturday", "Sunday", "January", "February", "April", "June", "July",
    "August", "September", "October", "November", "December", "God",
]
CAPS_SHARE = 0.8       # a line counts as capitals when at least this share
CAPS_MIN = 8           # of its letters (and at least this many) are capitals
CASE_PROMPT = "Hello, and welcome. Here is the latest news."   # if none yet
_CAPS_KEEP = {w.lower(): w for w in CAPS_KEEP}


def shouting(text):
    """True if the text is written (almost) entirely in capitals. Letters
    without case (Arabic, Chinese...) don't count either way."""
    letters = [c for c in text if c.isupper() or c.islower()]
    if len(letters) < CAPS_MIN:
        return False
    return sum(c.isupper() for c in letters) >= CAPS_SHARE * len(letters)


def sentence_case(text):
    """'THE BBC SAID. I THINK SO' -> 'The BBC said. I think so'."""
    parts = re.split(r"(\W+)", text.lower())
    cap_next = True
    for i, w in enumerate(parts):
        if not w:
            continue
        if i % 2:                        # punctuation and spaces
            if re.search(r"[.!?]", w):
                cap_next = True
            continue
        keep = _CAPS_KEEP.get(w) or ("I" if w == "i" else None)
        parts[i] = keep or (w[:1].upper() + w[1:] if cap_next else w)
        cap_next = False
    return re.sub(r"\bthe us\b", "the US", "".join(parts))


def _plain(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


SPEAKER_MODES = ("off", "dash", "colour", "both")
STYLE_KEYS = ["margin", "anchor", "font_size", "text_colour",
              "text_opacity", "box_colour", "box_opacity"]


def clean(key, value):
    """Check and convert one setting, as sent by the phone or read from
    channels.json. Raises ValueError with a readable message."""
    if key not in DEFAULTS:
        raise ValueError(f"unknown setting '{key}'")
    if key == "lang":
        value = (value or "").strip().lower()
        return None if value in ("", "auto") else value
    if key == "aspect":
        try:
            return ls.parse_aspect(value)
        except argparse.ArgumentTypeError as e:
            raise ValueError(str(e))
    if key == "speakers":
        if value not in SPEAKER_MODES:
            raise ValueError("speakers must be one of " + ", ".join(SPEAKER_MODES))
        return value
    if key == "speaker_threshold":
        return round(min(max(float(value), 0.0), 1.0), 2)
    if key == "no_speech":
        return round(min(max(float(value), 0.05), 1.0), 2)
    if key == "vad_threshold":
        return round(min(max(float(value), 0.05), 0.95), 2)
    if key == "gaps":
        v = str(value).strip().lower()
        v = {"true": "on", "yes": "on", "false": "off", "no": "off"}.get(v, v)
        if v not in ("on", "off"):
            raise ValueError("gaps must be on or off")
        return v
    if key == "deinterlace":
        v = str(value).strip().lower()
        v = {"true": "yes", "on": "yes", "false": "no", "off": "no"}.get(v, v)
        if v not in ("auto", "yes", "no"):
            raise ValueError("deinterlace must be auto, yes or no")
        return v
    if key == "anchor":
        if value not in ("top", "bottom"):
            raise ValueError("anchor must be top or bottom")
        return value
    if key in ("text_colour", "box_colour"):
        try:
            return ls.parse_colour(str(value))
        except argparse.ArgumentTypeError as e:
            raise ValueError(str(e))
    if key in ("margin", "font_size"):
        v = int(round(float(value)))
        return max(0, v) if key == "margin" else min(max(v, 10), 120)
    v = float(value)
    if key in ("text_opacity", "box_opacity"):
        return min(max(v, 0.0), 100.0)
    if key in ("delay", "wait"):
        return max(v, 0.0)
    return v


# ---------------------------------------------------------------- channels

def orbital(url):
    """The satellite a receiver channel is on, in degrees east (west is
    negative), read from its Enigma2 service reference, or None for
    internet streams and anything not from satellite. The 7th field of
    the reference is the "namespace": for satellite channels its top four
    hex digits are the orbital position in tenths of a degree, with west
    counted back from 3600 (11A0000 -> 282 -> 28.2E; DDE0000 -> 3550 ->
    5.0W). Cable and terrestrial use FFFF and EEEE there."""
    try:
        u = urllib.parse.urlparse(url)
        if u.port != 8001:
            return None
        ref = urllib.parse.unquote(u.path.lstrip("/")).split(":")
        pos = int(ref[6], 16) >> 16
    except (ValueError, IndexError):
        return None
    if not 0 < pos <= 3600:
        return None
    return round(pos / 10 if pos <= 1800 else (pos - 3600) / 10, 1)


class Channels:
    """channels.json: {"defaults": {...}, "channels": [{"id", "name",
    "group", "url", plus any settings that differ from the defaults}]}"""

    def __init__(self, path):
        self.path = path
        self.version = 0
        self.load()

    def load(self):
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        self.defaults = data.get("defaults", {})
        self.list = data.get("channels", [])
        for i, ch in enumerate(self.list):
            ch.setdefault("id", f"ch{i}")
            ch.setdefault("name", ch["id"])
            ch.setdefault("group", "")
        self.version += 1

    def save(self):
        data = {"defaults": self.defaults, "channels": self.list}
        tmp = self.path + ".new"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, self.path)       # never leaves a half-written file
        self.version += 1

    def find(self, cid):
        for ch in self.list:
            if ch["id"] == cid:
                return ch
        raise ValueError(f"no channel '{cid}'")

    def base(self):
        """Built-in defaults overlaid with the file's defaults."""
        out = dict(DEFAULTS)
        for k, v in self.defaults.items():
            if k in DEFAULTS:
                out[k] = clean(k, v)
        return out

    def settings_for(self, ch):
        out = self.base()
        for k, v in ch.items():
            if k in DEFAULTS and k not in GLOBAL_KEYS:
                out[k] = clean(k, v)
        return out

    def summary(self):
        return [{"id": c["id"], "name": c["name"], "group": c["group"],
                 "sat": orbital(c.get("url", ""))}
                for c in self.list]


# ------------------------------------------------- unchecked certificates

# For channels with "check_certificate": false in channels.json. Some
# streams (e.g. Russia 1 from Smotrim) have certificates that Windows and
# newer ffmpeg (8.0 on) don't accept. ffmpeg's own -tls_verify 0 isn't
# enough: its HLS reader doesn't pass that option on when it fetches the
# segments and refreshes the playlist. So ffmpeg is pointed at this
# program's web server instead, which fetches each playlist and segment
# without checking the certificate, and rewrites the playlists so that
# everything they list comes the same way. Only this PC can use it.
INSECURE_PREFIX = "/insecure/"
UNCHECKED = ssl.create_default_context()
UNCHECKED.check_hostname = False
UNCHECKED.verify_mode = ssl.CERT_NONE
URI_ATTR = re.compile(r'URI="([^"]+)"')
# No proxy settings (Windows' Internet Options or *_proxy variables): go
# straight to the server, as ffmpeg itself does.
UNCHECKED_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    urllib.request.HTTPSHandler(context=UNCHECKED))


def checks_certificate(ch):
    """False if the channel sets "check_certificate" to false (or "no" /
    "off"); everything else, including no setting, means check as usual."""
    v = ch.get("check_certificate", True)
    return not (v is False or str(v).strip().lower() in ("false", "no",
                                                          "off", "0"))


def insecure_url(url, port):
    """Our local address for `url`. The original address is packed into
    the path; the original file name is kept at the end, as ffmpeg checks
    segment file extensions."""
    token = base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
    name = urllib.parse.urlparse(url).path.rsplit("/", 1)[-1] or "stream"
    return (f"http://127.0.0.1:{port}{INSECURE_PREFIX}{token}/"
            f"{urllib.parse.quote(name)}")


def rewrite_playlist(text, base, port):
    """Point every address in an HLS playlist (segments, variant
    playlists, and URI="..." in tags such as keys and audio tracks) back
    through insecure_url, resolving relative ones against `base`."""
    def local(u):
        return insecure_url(urllib.parse.urljoin(base, u), port)
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            line = local(s)
        elif s.startswith("#"):
            line = URI_ATTR.sub(lambda m: f'URI="{local(m.group(1))}"', line)
        out.append(line)
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- relay

def audio_map(choice):
    """Which audio track the relay keeps (one only: mpv and Whisper both
    use it). A channel's optional "audio" in channels.json: a number (0 =
    first audio track, 1 = second, ...) or a language tag exactly as
    ffprobe shows it, e.g. "eng". Default: the first track. Needed where
    the first track isn't the main sound, e.g. Channel 4 HD, whose first
    track (tagged NAR) is audio description."""
    if choice is None or str(choice).strip() == "":
        return "0:a:0"
    c = str(choice).strip()
    return f"0:a:{int(c)}" if c.isdigit() else f"0:a:m:language:{c}"


class Relay:
    """One connection to the stream for each channel. ffmpeg fetches it
    (joining picture and sound when YouTube sends them separately) and
    rewraps it as MPEG-TS without re-encoding. The data goes both to mpv,
    which reads it from this program's web server, and to a second ffmpeg
    that extracts the audio for Whisper. Picture and captions come from
    the very same data, so they stay in step."""

    def __init__(self, ctl, gen, src, wait):
        self.ctl, self.gen, self.src, self.wait = ctl, gen, src, wait
        self.stopped = False
        self.procs = []
        self.client_q = queue.Queue()    # TS chunks waiting for mpv
        self.t0 = None                   # clock time of the first sample

    def start(self):
        self.decoder = subprocess.Popen(
            # "fatal": it complains harmlessly if no stream ever arrives
            ["ffmpeg", "-loglevel", "fatal", "-f", "mpegts", "-i", "-",
             "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.procs.append(self.decoder)
        threading.Thread(target=self._fetch, daemon=True).start()
        threading.Thread(target=self._pump, daemon=True).start()

    def _merger_cmd(self):
        src = self.src
        # -rw_timeout: give up on a connection that delivers nothing for
        # 15 s (e.g. while the dish moves), so the loop below can retry.
        def inp(url):
            return ["-rw_timeout", "15000000",
                    *ls.ffmpeg_input(src, realtime=True, url=url)]
        cmd = ["ffmpeg", "-loglevel", "error", *inp(src["url"])]
        if src.get("audio_url"):
            cmd += [*inp(src["audio_url"]), "-map", "0:v:0", "-map", "1:a:0"]
        else:
            cmd += ["-map", "0:v:0?", "-map", audio_map(src.get("audio"))]
        return cmd + ["-c", "copy", "-f", "mpegts", "-"]

    def _fetch(self):
        """Run the fetching ffmpeg, retrying until data flows or `wait`
        runs out (connecting makes the receiver tune and move the dish)."""
        start = time.monotonic()
        got_data = False
        while not self.stopped:
            merger = subprocess.Popen(self._merger_cmd(),
                                      stdout=subprocess.PIPE)
            self.procs.append(merger)
            while True:
                data = merger.stdout.read1(65536)
                if not data:
                    break
                if not got_data:
                    got_data = True
                    self.ctl.on_first_data(self.gen)
                self.client_q.put(data)
                try:
                    self.decoder.stdin.write(data)
                    self.decoder.stdin.flush()
                except OSError:
                    pass                 # decoder stopped: switching channel
            merger.wait()
            if self.stopped:
                break
            if got_data:
                self.ctl.set_status(self.gen, "The stream ended. Tap the "
                                    "channel to start it again.")
                break
            waited = time.monotonic() - start
            if waited >= self.wait:
                self.ctl.set_status(self.gen, f"No signal after "
                                    f"{waited:.0f} s. Check the channel, "
                                    "or raise its 'wait' setting.")
                break
            self.ctl.set_status(self.gen, f"Waiting for the signal "
                                f"({waited:.0f} s of {self.wait:.0f}); "
                                "the dish may be moving...")
            for _ in range(30):          # 3 s, but stop promptly if asked
                if self.stopped:
                    break
                time.sleep(0.1)
        try:
            self.decoder.stdin.close()
        except OSError:
            pass
        self.client_q.put(None)

    def _pump(self):
        """Pass the decoder's audio to Whisper's queue, tagged with this
        channel's generation; start the clock on the first block."""
        out = self.ctl.audio_q
        while True:
            raw = self.decoder.stdout.read(ls.BLOCK * 2)
            if not raw:
                out.put((self.gen, None))
                return
            block = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
            if self.t0 is None:
                self.t0 = time.monotonic() - len(block) / SR
                self.ctl.on_first_audio(self.gen)
            out.put((self.gen, block))

    def stop(self):
        self.stopped = True
        for p in self.procs:
            if p.poll() is None:
                try:
                    p.kill()
                except OSError:
                    pass
        self.client_q.put(None)


# ---------------------------------------------------------------- controller

class Controller:
    def __init__(self, args):
        self.args = args
        self.channels = Channels(args.channels)
        self.lock = threading.RLock()
        self.gen = 0                     # bumped on every channel change
        self.channel = None
        self.settings = types.SimpleNamespace(**self.channels.base())
        self.session_delay = self.settings.delay
        self.status = "Starting..."
        self.language = None
        self.behind = False
        self.captions_on = True
        self.relay = None
        self.mpv = None
        self.model = None
        self.audio_q = queue.Queue()
        self.transcript = collections.deque(maxlen=300)
        self.line_id = 0
        self.last_caption = None
        self.recent = collections.deque(maxlen=3)  # for the case prompt
        self.on_screen = None            # the caption being shown, and
        self.screen_until = 0.0          # when it goes (time.monotonic())
        self.embedder = speakers.Embedder(os.path.join(HERE, "models"))
        self.tracker = speakers.Tracker()
        self.dish = None
        try:
            with open(DISH_FILE, encoding="utf-8") as f:
                self.dish = json.load(f).get("orbital")
        except (OSError, ValueError, AttributeError):
            pass

    # ---- small helpers

    def stale(self, gen):
        return gen != self.gen

    def set_status(self, gen, text, osd=True):
        with self.lock:
            if self.stale(gen):
                return
            self.status = text
        print(text, flush=True)
        if osd:
            ls.mpv_command("show-text", text, "4000")

    def overlay_clear(self):
        ls.mpv_send({"name": "osd-overlay", "id": 1, "format": "none",
                     "data": ""})

    # ---- mpv

    def ensure_mpv(self):
        if self.mpv is not None and self.mpv.poll() is None:
            return
        self.close_stray_mpv()
        cmd = ["mpv", "--idle=yes", "--force-window=yes", "--fs",
               "--hwdec=auto", "--ytdl=no", f"--input-ipc-server={ls.IPC}",
               # no mpv logo or "Drop files or URLs to play here" when idle:
               # it clashed with our own messages
               "--script-opts-append=osc-idlescreen=no",
               "--cache=yes", "--cache-secs=60", "--demuxer-max-bytes=300MiB",
               *ls.caption_style(self.settings)]
        if self.args.screen is not None:
            cmd += [f"--screen={self.args.screen}",
                    f"--fs-screen={self.args.screen}"]
        self.mpv = subprocess.Popen(cmd)
        for _ in range(50):              # wait for its control channel
            if ls.mpv_command("get_property", "idle-active"):
                return
            time.sleep(0.2)
        print("mpv didn't answer on its control channel.", flush=True)

    def close_stray_mpv(self):
        """Close any mpv already answering on our control channel. Closing
        the tv.bat window (rather than Ctrl+C) ends Python without closing
        mpv, so the next start found the old window still there: our
        commands went to it while the new window stayed blank ("No file")
        in front."""
        if not ls.mpv_command("get_property", "idle-active"):
            return                       # nothing there: the usual case
        print("Closing an mpv window left from an earlier run.", flush=True)
        ls.mpv_command("quit")
        for _ in range(25):              # wait up to 5 s for it to go
            time.sleep(0.2)
            if not ls.mpv_command("get_property", "idle-active"):
                return
        print("The old mpv window didn't close; close it by hand.",
              flush=True)

    def apply_style(self):
        """Send the current caption style to mpv; it applies from the next
        caption onwards."""
        for opt in ls.caption_style(self.settings):
            name, _, value = opt[2:].partition("=")
            ls.mpv_command("set", name, value)
        if (self.settings.box_opacity == 0
                and ls.mpv_has_option("osd-border-style")):
            ls.mpv_command("set", "osd-border-style", "outline-and-shadow")

    def apply_aspect(self):
        ls.mpv_command("set", "video-aspect-override",
                       ls.mpv_aspect(self.settings.aspect))

    def apply_deinterlace(self):
        """Satellite channels are mostly interlaced (1080i/576i) and mpv 0.37
        doesn't deinterlace unless asked, so moving edges show comb lines.
        'auto' = on for the receiver's streams, off for internet streams
        (normally progressive already)."""
        d = self.settings.deinterlace
        if d == "auto":
            ch = self.channel
            d = ("yes" if ch and urllib.parse.urlparse(ch["url"]).port == 8001
                 else "no")
        ls.mpv_command("set", "deinterlace", d)

    def watch_mpv(self):
        """If mpv is closed (e.g. 'q' on the keyboard), stop the channel;
        the next tap on the phone opens mpv again."""
        while True:
            time.sleep(1)
            if (self.mpv is not None and self.mpv.poll() is not None
                    and self.relay is not None):
                with self.lock:
                    self.gen += 1
                    self._stop_relay()
                    self.status = ("mpv was closed. Tap a channel to "
                                   "start again.")
                print(self.status, flush=True)

    # ---- channel changes

    def _stop_relay(self):
        if self.relay is not None:
            self.relay.stop()
            self.relay = None

    def play(self, cid, hint=None):
        """Change channel. `hint` (the phone page's address, at start-up)
        is shown on the TV with the first message."""
        ch = self.channels.find(cid)
        with self.lock:
            self.gen += 1
            gen = self.gen
            self._stop_relay()
            self.channel = ch
            self.settings = types.SimpleNamespace(
                **self.channels.settings_for(ch))
            self.session_delay = self.settings.delay
            self.language = None
            self.behind = False
            self.last_caption = None
            self.recent.clear()
            self.on_screen, self.screen_until = None, 0.0
            self.tracker.reset()
            self.status = f"Tuning to {ch['name']}..."
            try:
                with open(LAST_FILE, "w", encoding="utf-8") as f:
                    json.dump({"id": ch["id"]}, f)
            except OSError as e:
                print(f"Couldn't save the last channel: {e}", flush=True)
            sat = orbital(ch.get("url", ""))
            if sat is not None and sat != self.dish:
                self.dish = sat
                try:
                    with open(DISH_FILE, "w", encoding="utf-8") as f:
                        json.dump({"orbital": sat}, f)
                except OSError as e:
                    print(f"Couldn't save the dish position: {e}", flush=True)
        threading.Thread(target=self._tune, args=(gen, ch, hint),
                         daemon=True).start()

    def _tune(self, gen, ch, hint=None):
        print(f"\n=== {ch['name']} ===", flush=True)
        self.ensure_mpv()
        ls.mpv_command("stop")
        self.overlay_clear()
        self.apply_style()
        self.apply_aspect()
        self.apply_deinterlace()
        self.set_status(gen, f"Tuning to {ch['name']}...")
        if hint:
            ls.mpv_command("show-text", f"Resuming {ch['name']}...\n"
                           f"Phone controls: {hint}", "8000")
        url = ch["url"]
        if not ls.is_direct(url):
            self.set_status(gen, f"Looking up the stream for {ch['name']}...")
        try:
            src = ls.resolve(url)        # exits on failure; catch that
        except SystemExit as e:
            self.set_status(gen, f"Couldn't open {ch['name']}: {e}")
            return
        src["audio"] = ch.get("audio")   # which audio track (see audio_map)
        if (not checks_certificate(ch) and ls.is_direct(url)
                and src["url"].lower().startswith("https://")):
            src["url"] = insecure_url(src["url"], self.args.port)
            print("Certificate checks are off for this channel.", flush=True)
        receiver = urllib.parse.urlparse(url).port == 8001
        wait = self.settings.wait if receiver else min(self.settings.wait, 20)
        with self.lock:
            if self.stale(gen):
                return
            self.relay = Relay(self, gen, src, wait)
            self.relay.start()
        if self.settings.speakers != "off":
            self.embedder.ready()

    def on_first_data(self, gen):
        """The stream is flowing: let mpv start reading it from the relay.
        It waits, paused, until the captions have had `delay` seconds."""
        ch = self.channel
        if self.stale(gen) or ch is None:
            return
        ls.mpv_command("set", "pause", "yes")
        ls.mpv_command("set", "force-media-title", ch["name"])
        ls.mpv_command("loadfile",
                       f"http://127.0.0.1:{self.args.port}/relay/{gen}")

    def on_first_audio(self, gen):
        if self.stale(gen):
            return
        self.set_status(gen, f"Buffering {self.session_delay:.0f} s...")
        ls.later(self.session_delay, self._unpause, gen)

    def _unpause(self, gen):
        ch = self.channel
        for _ in range(50):
            if self.stale(gen) or ch is None:
                return
            if ls.mpv_command("set", "pause", "no"):
                break
            time.sleep(0.2)
        if self.status.startswith("Buffering"):  # not if it ended already
            self.set_status(gen, f"Playing {ch['name']}", osd=False)

    def stop(self):
        with self.lock:
            self.gen += 1
            self._stop_relay()
            self.channel = None
            self.status = "Stopped"
        ls.mpv_command("stop")
        self.overlay_clear()

    # ---- Whisper

    def load_model(self):
        from faster_whisper import WhisperModel
        self.status = f"Loading Whisper ({self.args.model})..."
        print(self.status, flush=True)
        self.model = WhisperModel(self.args.model, device="cuda",
                                  compute_type="float16")
        with self.lock:
            if self.channel is None:
                self.status = "Ready: choose a channel"
        print("Whisper is ready.", flush=True)
        self.transcribe_loop()

    def transcribe_loop(self):
        cur = None
        audio = np.zeros(0, np.float32)
        audio_start = 0                  # sample index of audio[0]
        while True:
            gen, block = self.audio_q.get()
            if self.stale(gen):
                continue                 # left over from a previous channel
            if gen != cur:               # a new channel: start afresh
                cur, audio, audio_start = gen, np.zeros(0, np.float32), 0
            if block is None:
                continue
            relay = self.relay
            if relay is None or relay.gen != gen or relay.t0 is None:
                continue
            backlog = self.audio_q.qsize()
            if backlog > 10 and not self.behind:
                print("Warning: transcription is falling behind live.")
            self.behind = backlog > 10 or (self.behind and backlog > 3)

            audio = np.concatenate([audio, block])
            cut = ls.find_cut(audio, self.settings)
            if cut is None:
                continue
            chunk, audio = audio[:cut], audio[cut:]
            chunk_time = relay.t0 + audio_start / SR
            audio_start += cut

            s = self.settings
            marks = s.speakers != "off" and self.embedder.ready()
            segments, info = self.model.transcribe(
                chunk, language=s.lang, task="translate", beam_size=5,
                vad_filter=True,
                vad_parameters={"threshold": s.vad_threshold},
                no_speech_threshold=s.no_speech,
                condition_on_previous_text=False,
                word_timestamps=marks)
            segments = list(segments)
            recased = None
            if shouting(" ".join(seg.text for seg in segments)):
                segments, recased = self._recase(chunk, segments, s, marks)
            if s.lang is None and info.language != self.language:
                print(f"Language now: {info.language} "
                      f"({info.language_probability:.0%} sure)", flush=True)
            self.language = info.language
            good, extra = [], []
            for seg in segments:
                text = seg.text.strip()
                if not text:
                    continue
                if phantom(text):
                    why = "a phrase Whisper invents"
                elif seg.no_speech_prob > s.no_speech:
                    # confidence: Whisper's average probability per word
                    # piece (faster-whisper has already dropped lines
                    # with a high no-speech score *and* under 37% here)
                    why = (f"no-speech {seg.no_speech_prob:.2f}, confidence "
                           f"{math.exp(seg.avg_logprob):.0%}")
                else:
                    good.append(seg)
                    continue
                gap = (s.gaps == "on" and not why.startswith("a phrase")
                       and seg.end - seg.start >= GAP_MIN)
                extra.append({"kind": "gap" if gap else "note",
                              "start": seg.start, "end": seg.end,
                              "note": f"dropped ({why}): {text}"})
            heard = getattr(info, "duration_after_vad", None) or 0.0
            if not good and not extra and heard >= HEARD_MIN:
                mid = max(0.0, len(chunk) / SR / 2 - 1.0)
                extra.append({"kind": "gap" if s.gaps == "on" else "note",
                              "start": mid, "end": mid + 2.0,
                              "note": f"nothing came back from "
                                      f"{heard:.1f} s of speech"})
            recoloured = []
            if marks:
                try:
                    caps, recoloured = speakers.captions(
                        chunk, good, self.embedder, self.tracker,
                        s.speaker_threshold)
                except Exception as e:   # never lose captions over this
                    print(f"Speaker detection failed: {e}", flush=True)
                    marks = False
            if not marks:
                caps = [{"start": seg.start, "end": seg.end,
                         "text": seg.text.strip(), "slot": None,
                         "change": False, "sim": None} for seg in good]
            lowered = False
            for cap in caps:
                if shouting(cap["text"]):
                    cap["text"] = sentence_case(cap["text"])
                    lowered = True
                else:
                    self.recent.append(cap["text"])
            if recased or lowered:
                first = min((c["start"] for c in caps), default=0.0)
                extra.append({"kind": "note", "start": first, "end": first,
                              "note": "capitals: translated again in "
                                      "normal case" if not lowered else
                                      "capitals: lowered to sentence case"})
            if recoloured:
                self._recolour(gen, recoloured)
            for cap in extra:
                cap.update(text=GAP_MARK, slot=None, change=False, sim=None)
            for cap in sorted(caps + extra, key=lambda c: c["start"]):
                when = (chunk_time + cap["start"] + self.session_delay
                        + self.settings.offset)
                cap["duration"] = (2.0 if cap.get("kind") else
                                   min(max(cap["end"] - cap["start"] + 1.0,
                                           2.0), 7.0))
                ls.later(max(0.0, when - time.monotonic()),
                         self._caption, gen, cap)

    def _recase(self, chunk, segments, s, marks):
        """Whisper has written this chunk in capitals: translate it again
        with recent captions as a prompt. Returns (segments, True) if that
        worked, else the original segments and False."""
        prompt = " ".join(self.recent) or CASE_PROMPT
        try:
            again, _ = self.model.transcribe(
                chunk, language=s.lang, task="translate", beam_size=5,
                vad_filter=True,
                vad_parameters={"threshold": s.vad_threshold},
                no_speech_threshold=s.no_speech,
                condition_on_previous_text=False,
                word_timestamps=marks, initial_prompt=prompt)
            again = list(again)
        except Exception as e:           # never lose captions over this
            print(f"Translating again (capitals) failed: {e}", flush=True)
            return segments, False
        text = " ".join(seg.text for seg in again)
        # Not if it's still capitals, or Whisper just repeated the prompt.
        if (not text.strip() or shouting(text)
                or _plain(text) in _plain(prompt)):
            return segments, False
        return again, True

    def _render(self, cap):
        """The text and colour for a caption, marking a change of speaker
        if asked to: a dash before the words, and/or a colour per voice."""
        mode = self.settings.speakers
        text, colour = cap["text"], None
        if cap.get("change") and mode in ("dash", "both"):
            text = "\u2013 " + text             # an en dash, as on TV
        if cap.get("slot") is not None and mode in ("colour", "both"):
            colour = speakers.COLOURS[cap["slot"]]
        return text, colour

    def _caption(self, gen, cap):
        """Show one caption (kind: speech, the default; "gap", the "..."
        mark; or "note", for the phone's transcript only)."""
        kind = cap.get("kind", "speech")
        now = time.monotonic()
        with self.lock:
            if self.stale(gen):
                return
            self.line_id += 1
            self.transcript.append({
                "id": self.line_id, "text": cap["text"], "kind": kind,
                "note": cap.get("note"),
                "time": time.strftime("%H:%M:%S"),
                "slot": cap["slot"], "change": cap["change"],
                "voice": cap.get("voice"),
                "sim": None if cap["sim"] is None else round(cap["sim"], 2)})
            if kind == "note":
                return
            if kind == "gap" and now < self.screen_until - 1.0:
                return                   # don't cut a real caption short
                                         # (it lingers 1 s after speech)
            text, colour = self._render(cap)
            self.on_screen = cap
            self.screen_until = now + cap["duration"]
            if kind == "speech":
                self.last_caption = text
            show = self.captions_on
        if show:
            ls.show(text, cap["duration"], self.settings, colour)

    def _recolour(self, gen, caps):
        """Speaker detection has moved earlier captions to a new voice. Those
        not shown yet will appear in the new colour anyway; redraw the one
        on screen, if it is among them."""
        now = time.monotonic()
        with self.lock:
            if self.stale(gen) or not self.captions_on:
                return
            cap = self.on_screen
            if not any(c is cap for c in caps) or \
                    now > self.screen_until - 0.3:
                return
            text, colour = self._render(cap)
            left = self.screen_until - now
        ls.show(text, left, self.settings, colour)

    # ---- requests from the phone

    def change(self, updates):
        """Apply settings from the phone to the current channel."""
        style = False
        with self.lock:
            for k, v in updates.items():
                setattr(self.settings, k, clean(k, v))
                style = style or k in STYLE_KEYS
                if k == "speakers" and self.settings.speakers != "off":
                    self.embedder.ready()        # start loading the model
                if k in GLOBAL_KEYS:             # for all channels, kept
                    self.channels.defaults[k] = getattr(self.settings, k)
                    self.channels.save()
                elif k in SAVE_NOW_KEYS and self.channel is not None:
                    ch = self.channels.find(self.channel["id"])
                    value = getattr(self.settings, k)
                    if value == self.channels.base()[k]:
                        ch.pop(k, None)          # same as the default
                    else:
                        ch[k] = value
                    self.channels.save()
        if "aspect" in updates:
            self.apply_aspect()
        if "deinterlace" in updates:
            self.apply_deinterlace()
        if style:
            self.apply_style()
            if self.captions_on:         # show the effect straight away
                ls.show(self.last_caption or "This is how the captions "
                        "will look.", 4, self.settings)

    def save(self, scope):
        with self.lock:
            current = vars(self.settings)
            if scope == "defaults":
                for k in STYLE_KEYS:
                    self.channels.defaults[k] = current[k]
                msg = "Saved this caption style as the default."
            else:
                if self.channel is None:
                    raise ValueError("no channel is playing")
                base = self.channels.base()
                ch = self.channels.find(self.channel["id"])
                for k in DEFAULTS:
                    if current[k] != base[k] and k not in GLOBAL_KEYS:
                        ch[k] = current[k]
                    else:
                        ch.pop(k, None)  # same as the default: no need
                msg = f"Saved settings for {ch['name']}."
            self.channels.save()
        return msg

    def set_captions(self, on):
        self.captions_on = bool(on)
        if not on:
            self.overlay_clear()

    def state(self, since):
        with self.lock:
            return {
                "status": self.status,
                "channel": self.channel and self.channel["id"],
                "channel_name": self.channel and self.channel["name"],
                "language": self.language,
                "behind": self.behind,
                "captions_on": self.captions_on,
                "settings": dict(vars(self.settings)),
                "session_delay": self.session_delay,
                "speaker_note": (self.embedder.note()
                                 if self.settings.speakers != "off" else None),
                "channels_version": self.channels.version,
                "dish": self.dish,
                "transcript": [l for l in self.transcript if l["id"] > since],
            }


# ---------------------------------------------------------------- web server

def make_handler(ctl):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):       # keep the terminal quiet
            pass

        def send_json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/":
                with open(PAGE_FILE, "rb") as f:   # re-read: edits show
                    body = f.read()                # on a page refresh
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/api/state":
                q = urllib.parse.parse_qs(u.query)
                since = int(q.get("since", ["0"])[0])
                self.send_json(ctl.state(since))
            elif u.path == "/api/channels":
                self.send_json({"version": ctl.channels.version,
                                "channels": ctl.channels.summary()})
            elif u.path.startswith("/relay/"):
                self.relay(u.path)
            elif u.path.startswith(INSECURE_PREFIX):
                self.insecure(u.path)
            else:
                self.send_error(404)

        def relay(self, path):
            """The stream for mpv, from this PC only."""
            if self.client_address[0] != "127.0.0.1":
                return self.send_error(403)
            relay = ctl.relay
            gen = int(path.rsplit("/", 1)[1])
            if relay is None or relay.gen != gen:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "video/mp2t")
            self.end_headers()
            while True:
                data = relay.client_q.get()
                if data is None:
                    relay.client_q.put(None)   # in case mpv reconnects
                    return
                try:
                    self.wfile.write(data)
                except OSError:
                    return               # mpv moved on

        def insecure(self, path):
            """Fetch a playlist or segment without checking the server's
            certificate (see checks_certificate), for ffmpeg on this PC."""
            if self.client_address[0] != "127.0.0.1":
                return self.send_error(403)
            token = path[len(INSECURE_PREFIX):].split("/", 1)[0]
            try:
                url = base64.urlsafe_b64decode(
                    token + "=" * (-len(token) % 4)).decode()
            except (ValueError, UnicodeDecodeError):
                return self.send_error(404)
            if urllib.parse.urlparse(url).scheme not in ("http", "https"):
                return self.send_error(404)
            headers = {"User-Agent": self.headers.get("User-Agent")
                       or "Lavf"}         # pass on ffmpeg's own
            try:
                req = urllib.request.Request(url, headers=headers)
                with UNCHECKED_OPENER.open(req, timeout=15) as r:
                    body = r.read()
                    final = r.geturl()   # after any redirects
                    ctype = r.headers.get("Content-Type",
                                          "application/octet-stream")
            except urllib.error.HTTPError as e:
                return self.send_error(e.code)
            except (OSError, ValueError):
                return self.send_error(502)
            if body.lstrip().startswith(b"#EXTM3U"):
                body = rewrite_playlist(body.decode("utf-8", "replace"),
                                        final, self.server.server_address[1]
                                        ).encode("utf-8")
                ctype = "application/vnd.apple.mpegurl"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass                     # ffmpeg moved on

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                path = urllib.parse.urlparse(self.path).path
                msg = None
                if path == "/api/play":
                    ctl.play(body["id"])
                elif path == "/api/stop":
                    ctl.stop()
                elif path == "/api/settings":
                    ctl.change(body)
                elif path == "/api/save":
                    msg = ctl.save(body.get("scope", "channel"))
                elif path == "/api/reload":
                    ctl.channels.load()
                    msg = "Channel list reloaded."
                elif path == "/api/captions":
                    ctl.set_captions(body.get("on", True))
                elif path == "/api/volume":
                    ls.mpv_command("add", "volume", str(body.get("step", 5)))
                elif path == "/api/mute":
                    ls.mpv_command("cycle", "mute")
                else:
                    return self.send_error(404)
                self.send_json({"ok": True, "message": msg})
            except (ValueError, KeyError, TypeError) as e:
                self.send_json({"ok": False, "message": str(e)}, 400)
    return Handler


def lan_address():
    """This PC's address on the home network (no data is sent)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.1.1", 9))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return socket.gethostname()


def main():
    p = argparse.ArgumentParser(description="Phone-controlled TV captions")
    p.add_argument("--port", type=int, default=8080,
                   help="port for the phone's web page (default 8080)")
    p.add_argument("--screen", type=int, default=None,
                   help="display for mpv, counting from 0 (default: mpv's "
                        "choice)")
    p.add_argument("--model", default="large-v3",
                   help="Whisper model (must support translation; not turbo)")
    p.add_argument("--channels", default=os.path.join(HERE, "channels.json"),
                   help="channel list (default channels.json beside this)")
    args = p.parse_args()

    ctl = Controller(args)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(ctl))
    server.daemon_threads = True
    address = f"http://{lan_address()}:{args.port}"

    threading.Thread(target=ctl.load_model, daemon=True).start()
    ctl.ensure_mpv()
    last = None
    try:
        with open(LAST_FILE, encoding="utf-8") as f:
            last = ctl.channels.find(json.load(f)["id"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass                     # first run, or the channel has gone
    if last is not None:         # carry on with the last channel watched
        print(f"Resuming {last['name']}.", flush=True)
        ctl.play(last["id"], hint=address)
    else:
        ls.mpv_command("show-text",
                       f"Choose a channel on your phone: {address}", "15000")
    threading.Thread(target=ctl.watch_mpv, daemon=True).start()

    print(f"\nOn your phone, open  {address}\n"
          "(Same Wi-Fi as this PC. Press Ctrl+C here to quit.)\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ctl.stop()
        if ctl.mpv is not None and ctl.mpv.poll() is None:
            ctl.mpv.terminate()
        print("Stopped.")


if __name__ == "__main__":
    main()
