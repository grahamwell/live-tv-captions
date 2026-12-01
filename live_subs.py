#!/usr/bin/env python3
"""
live_subs.py - live English captions for a channel streamed from an
Enigma2 receiver (e.g. OpenPLI on an Octagon SF8008), using faster-whisper
on an NVIDIA GPU.

The picture is deliberately played DELAY seconds behind live, so each
translated line can be shown at the moment it is actually spoken.

Usage:
  python live_subs.py "http://192.168.1.50:8001/1:0:19:..." --lang fr
  python live_subs.py "<stream url>" --lang ru --delay 12
  python live_subs.py "<stream url>"            # auto-detect language
  python live_subs.py "<stream url>" --font-size 56 --anchor top --margin 40
  python live_subs.py "<stream url>" --box-opacity 50 --box-colour navy
  python live_subs.py "https://www.youtube.com/watch?v=..." --lang fr
  python live_subs.py "<stream url>" --aspect 16:9   # force the shape

Besides the receiver's own streams, a direct internet stream (.m3u8, .ts)
can be given, or a web-page link such as a YouTube live stream; page links
are turned into a direct stream with yt-dlp (pip install -U "yt-dlp[default]").
"""
import argparse
import json
import os
import queue
import re
import socket
import subprocess
import sys
import textwrap
import threading
import time
import urllib.parse

import numpy as np
from faster_whisper import WhisperModel

SR = 16000            # Whisper expects 16 kHz mono audio
BLOCK = SR // 2       # read audio in half-second blocks
WIN = SR // 10        # 100 ms windows when looking for pauses in speech
IPC = r"\\.\pipe\live-subs" if os.name == "nt" else "/tmp/live-subs.sock"

# Print any language (e.g. a Hebrew stream title), even when the output is
# redirected to a file, which Windows would otherwise write as cp1252.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


# ---------------------------------------------------------------- mpv control

# One connection to mpv is kept open for the whole session. This matters:
# mpv deletes a client's osd-overlay captions the moment that client
# disconnects, so connecting afresh for each command would make every
# caption vanish as soon as it appeared.
_send_lock = threading.Lock()
_conn = None            # (write, readline, close) for the open connection
_request_id = 0
_reported = set()       # mpv error messages already printed


def _connect():
    """Open the IPC pipe (Windows) or socket and turn off mpv's event
    messages, so that each line read back is the reply to our command."""
    if os.name == "nt":
        f = open(IPC, "r+b", buffering=0)
        conn = (f.write, f.readline, f.close)
    else:
        sock = socket.socket(socket.AF_UNIX)
        sock.settimeout(5)
        sock.connect(IPC)
        rf = sock.makefile("rb")
        conn = (sock.sendall, rf.readline,
                lambda: (rf.close(), sock.close()))
    conn[0](b'{"command": ["disable_event", "all"]}\n')
    return conn


def _reply(readline, rid):
    """Read lines until mpv's reply to request `rid`; return its error."""
    for _ in range(50):
        line = readline()
        if not line:
            raise OSError("mpv closed the connection")
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("request_id") == rid:
            return msg.get("error", "success")
    return "no reply"


def mpv_send(command):
    """Send one JSON command to mpv and wait for its reply. `command` is a
    list (positional arguments) or a dict (named arguments). Returns True
    if mpv accepted it."""
    global _conn, _request_id
    with _send_lock:                     # one command at a time
        for attempt in range(2):         # reconnect once if the link broke
            try:
                if _conn is None:
                    _conn = _connect()
                _request_id += 1
                rid = _request_id
                _conn[0]((json.dumps({"command": command,
                                      "request_id": rid}) + "\n").encode())
                err = _reply(_conn[1], rid)
                if err != "success" and err not in _reported:
                    _reported.add(err)
                    name = (command.get("name") if isinstance(command, dict)
                            else command[0])
                    print(f"mpv rejected '{name}': {err}", flush=True)
                return err == "success"
            except OSError:
                if _conn is not None:
                    try:
                        _conn[2]()
                    except OSError:
                        pass
                    _conn = None
                time.sleep(0.05)
        return False


def mpv_command(*args):
    return mpv_send(list(args))


# Captions are drawn with mpv's osd-overlay command rather than show-text.
# The overlay takes ASS tags, so {\an2} pins the BOTTOM of the text block
# (extra lines grow upwards) and {\an8} pins the TOP (lines grow downwards).
# It inherits the --osd-* style set when mpv starts (font size, colours, box),
# and --osd-margin-y sets the distance from the pinned edge.
_caption_gen = 0
_caption_lock = threading.Lock()


def show(text, seconds, args, colour=None):
    """Display a caption for `seconds`, replacing any caption already shown.
    `colour` (RRGGBB) overrides the text colour for this caption only."""
    global _caption_gen
    width = max(20, round(48 * 46 / args.font_size))   # wrap shorter if larger
    lines = textwrap.wrap(text, width)
    # Neutralise characters that ASS would treat as formatting.
    lines = [ln.replace("\\", "/").replace("{", "(").replace("}", ")")
             for ln in lines]
    tag = r"{\an8}" if args.anchor == "top" else r"{\an2}"
    if colour:                          # ASS writes colours as BBGGRR
        tag += r"{\c&H" + colour[4:6] + colour[2:4] + colour[0:2] + "&}"
    with _caption_lock:
        _caption_gen += 1
        gen = _caption_gen
        mpv_send({"name": "osd-overlay", "id": 1, "format": "ass-events",
                  "data": tag + r"\N".join(lines), "res_x": 0, "res_y": 720})
    later(seconds, clear_caption, gen)


def clear_caption(gen):
    """Remove the caption, unless a newer one has replaced it meanwhile."""
    with _caption_lock:
        if gen == _caption_gen:
            mpv_send({"name": "osd-overlay", "id": 1, "format": "none",
                      "data": ""})


def parse_colour(value):
    """'#RRGGBB', 'RRGGBB' or a simple colour name -> 'RRGGBB'."""
    names = {"black": "000000", "white": "FFFFFF", "yellow": "FFFF00",
             "grey": "808080", "gray": "808080", "darkgrey": "303030",
             "navy": "000040", "blue": "0000A0", "green": "006000",
             "red": "A00000", "cyan": "00FFFF"}
    v = names.get(value.lower(), value.lstrip("#"))
    try:
        if len(v) == 6:
            int(v, 16)
            return v.upper()
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(
        f"'{value}' isn't a colour: use RRGGBB hex (e.g. 000000) or one of "
        + ", ".join(names))


def percent(value):
    v = float(value)
    if not 0 <= v <= 100:
        raise argparse.ArgumentTypeError("must be between 0 and 100")
    return v


def parse_aspect(value):
    """'16:9', '4:3', '2.35' or 'auto' -> a checked aspect ratio, or 'auto'
    to use what the channel says. Some channels (e.g. Zee Alwan) send 16:9
    pictures labelled as 4:3."""
    v = str(value).strip().lower()
    if v in ("", "auto", "-1"):
        return "auto"
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)", v)
    if m and float(m.group(1)) > 0 and float(m.group(2)) > 0:
        return f"{m.group(1)}:{m.group(2)}"
    try:
        if float(v) > 0:
            return v
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(
        f"'{value}' isn't an aspect ratio: use e.g. 16:9, 4:3 or auto")


def mpv_aspect(value):
    """The value for mpv's video-aspect-override: -1 means don't override."""
    return "-1" if value == "auto" else value


def mpv_has_option(name):
    """False only if mpv's option list could be read and lacks `name`
    (older builds lack some options); if in doubt, assume it's there."""
    try:
        out = subprocess.run(["mpv", "--list-options"], capture_output=True,
                             text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return True
    if "--osd-font-size" not in out:     # couldn't read the list
        return True
    return f"--{name} " in out or f"--{name}\n" in out


def caption_style(args):
    """mpv options for the caption font, colours and background box.
    Colours are #AARRGGBB, where AA is the opacity: FF solid, 00 invisible."""
    text_alpha = round(args.text_opacity * 255 / 100)
    opts = [
        "--osd-align-x=center",
        "--osd-align-y=top" if args.anchor == "top" else "--osd-align-y=bottom",
        f"--osd-margin-y={args.margin}",
        f"--osd-font-size={args.font_size}", "--osd-bold=yes",
        f"--osd-color=#{text_alpha:02X}{args.text_colour}",
        # The text's outline fades with the text; a solid outline would
        # show through faint letters as a dark core.
        f"--osd-border-color=#{text_alpha:02X}000000",
        "--osd-bar=no",
    ]
    alpha = round(args.box_opacity * 255 / 100)
    if alpha > 0 and mpv_has_option("osd-border-style"):
        # Box behind the text.
        opts += ["--osd-border-style=background-box", "--osd-border-size=3",
                 f"--osd-back-color=#{alpha:02X}{args.box_colour}"]
    else:
        if alpha > 0:
            print("Note: this mpv is too old for a background box (needs "
                  "0.39 or later); using outlined text instead.")
        # No box: text with a black outline, plus a drop shadow when the
        # text is solid (a shadow under faint text just looks smudged).
        opts += ["--osd-border-size=3",
                 f"--osd-shadow-offset={2 if text_alpha == 255 else 0}"]
    return opts


def later(seconds, fn, *args):
    """Run fn(*args) after a delay, on a thread that won't keep Python alive."""
    t = threading.Timer(seconds, fn, args)
    t.daemon = True
    t.start()


# ---------------------------------------------------------------- stream source

DIRECT_EXTS = (".m3u8", ".m3u", ".ts", ".mpd", ".mp4", ".mkv", ".aac", ".mp3")


def is_direct(url):
    """True for links ffmpeg and mpv can open themselves: the receiver's
    port-8001 streams, anything on the home network, and URLs that end in
    a media file or playlist."""
    u = urllib.parse.urlparse(url)
    host = u.hostname or ""
    if u.scheme not in ("http", "https") or u.port == 8001:
        return True
    if host.startswith(("192.168.", "10.", "172.")) or "." not in host:
        return True
    return u.path.lower().endswith(DIRECT_EXTS)


class _YtLog:
    """Show yt-dlp's warnings but not its errors: the script retries with
    other formats and reports anything that's left itself."""
    def debug(self, msg):
        pass
    info = debug
    def warning(self, msg):
        print(f"yt-dlp: {msg}")
    def error(self, msg):
        pass


def describe(f):
    """One line about a yt-dlp format, e.g. '96 m3u8_native 1920x1080 avc1/mp4a'."""
    return (f"{f.get('format_id')} {f.get('protocol')} "
            f"{f.get('resolution') or ''} "
            f"{f.get('vcodec') or '?'}/{f.get('acodec') or '?'}")


def resolve(url):
    """Work out what to give ffmpeg and mpv. Web-page links (YouTube and
    the many other sites yt-dlp knows) are turned into the direct stream
    behind them, with any HTTP headers that stream needs. Returns a dict:
    url, headers, live (False for an ordinary recorded video), title."""
    src = {"url": url, "headers": {}, "live": True, "title": None,
           "relay": False}
    if is_direct(url):
        return src
    try:
        import yt_dlp
    except ImportError:
        host = urllib.parse.urlparse(url).hostname or ""
        if "youtu" in host:
            sys.exit('YouTube links need yt-dlp: pip install -U "yt-dlp[default]"')
        print("yt-dlp isn't installed, so using the link as it is.")
        return src

    print("Looking up the stream behind the link...")
    # Warnings are left on: yt-dlp uses them to say what's missing (such as
    # a JavaScript runtime for YouTube). Ask first for one stream holding
    # both picture and sound; failing that, separate video and audio.
    formats = ["b[height<=1080]/b", "bv*[height<=1080]+ba/bv*+ba"]
    info = None
    for fmt in formats:
        opts = {"quiet": True, "noplaylist": True, "format": fmt,
                "logger": _YtLog()}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
            break
        except Exception as e:                 # yt-dlp has many error types
            if "format is not available" not in str(e):
                sys.exit(f"yt-dlp couldn't find a stream at that link: {e}")
    if info is None:
        print("\nNo usable stream. These are the formats yt-dlp can see:")
        try:
            with yt_dlp.YoutubeDL({"listformats": True,
                                   "noplaylist": True}) as ydl:
                ydl.extract_info(url, download=False)
        except Exception:
            pass
        sys.exit("If the list above is empty or only 'storyboard' images, "
                 "yt-dlp is probably missing its JavaScript runtime (Deno) "
                 "or needs updating: pip install -U \"yt-dlp[default]\"")
    if info.get("entries"):                    # a channel page or playlist
        info = next(e for e in info["entries"] if e)

    parts = info.get("requested_formats")      # separate video + audio
    if parts:
        video, audio = parts[0], parts[-1]
        src["url"] = video["url"]
        src["audio_url"] = audio["url"]
        src["headers"] = dict(audio.get("http_headers")
                              or info.get("http_headers") or {})
    elif info.get("url"):
        src["url"] = info["url"]
        src["headers"] = dict(info.get("http_headers") or {})
    else:
        sys.exit("yt-dlp found the page but no stream to play.")
    src["title"] = info.get("title")
    src["live"] = info.get("is_live") or info.get("live_status") == "is_live"
    src["relay"] = True        # see start_relay()
    kind = "live stream" if src["live"] else "recorded video"
    print(f"Found {kind}: {src['title']}")
    for f in parts or [info]:
        print(f"  using format {describe(f)}")
    return src


def ffmpeg_input(src, realtime=False, url=None):
    """ffmpeg options to open the stream, with any headers it needs.
    `realtime` makes ffmpeg read a recorded video at playing speed rather
    than as fast as it can download, so captions keep step with mpv."""
    opts = []
    h = dict(src["headers"])
    ua = h.pop("User-Agent", None)
    if ua:
        opts += ["-user_agent", ua]
    if h:
        opts += ["-headers", "".join(f"{k}: {v}\r\n" for k, v in h.items())]
    if realtime and not src["live"]:
        opts.append("-re")
    # by default the audio stream, if picture and sound come separately
    return opts + ["-i", url or src.get("audio_url") or src["url"]]


def mpv_input(src):
    """mpv arguments to open the same stream with the same headers."""
    if src["relay"]:
        return ["-", "--ytdl=no", f"--force-media-title={src['title']}"]
    opts = [src["url"]]
    h = dict(src["headers"])
    ua = h.pop("User-Agent", None)
    if ua:
        opts.append(f"--user-agent={ua}")
    for k, v in h.items():                     # -append: commas are safe
        opts.append(f"--http-header-fields-append={k}: {v}")
    if src.get("audio_url"):
        opts.append(f"--audio-file={src['audio_url']}")
    if src["title"]:
        opts += ["--ytdl=no", f"--force-media-title={src['title']}"]
    return opts


# ---------------------------------------------------------------- audio input

def pump(stdout, out_q):
    """Pass raw 16 kHz mono samples from an ffmpeg pipe to the queue."""
    while True:
        raw = stdout.read(BLOCK * 2)
        if not raw:
            out_q.put(None)
            return
        out_q.put(np.frombuffer(raw, np.int16).astype(np.float32) / 32768)


def read_audio(src, out_q, procs):
    """Pull the stream's audio through ffmpeg as raw 16 kHz mono samples."""
    cmd = ["ffmpeg", "-loglevel", "error", *ffmpeg_input(src, realtime=True),
           "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    ff = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    procs.append(ff)                    # so main() can stop it on exit
    pump(ff.stdout, out_q)


def start_relay(src, mpv, out_q, procs):
    """For streams found by yt-dlp. One ffmpeg fetches the stream - both
    parts, when YouTube sends picture and sound separately - and joins
    them into a single MPEG-TS stream, like the receiver's. The script
    copies that stream to mpv and to a second ffmpeg, which extracts the
    audio for Whisper. Picture and captions therefore come from the very
    same data, so they stay in step (mpv alone froze on separate parts)."""
    inputs = ffmpeg_input(src, realtime=True, url=src["url"])
    if src.get("audio_url"):
        inputs += ffmpeg_input(src, realtime=True, url=src["audio_url"])
        maps = ["-map", "0:v:0", "-map", "1:a:0"]
    else:
        maps = ["-map", "0:v:0?", "-map", "0:a:0"]
    merger = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", *inputs, *maps, "-c", "copy",
         "-f", "mpegts", "-"], stdout=subprocess.PIPE)
    decoder = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-f", "mpegts", "-i", "-",
         "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    procs += [merger, decoder]

    def copy():
        sinks = [mpv.stdin, decoder.stdin]
        while sinks:
            data = merger.stdout.read(65536)
            if not data:
                break
            for sink in list(sinks):
                try:
                    sink.write(data)
                    sink.flush()
                except OSError:                # mpv closed, etc.
                    sinks.remove(sink)
        for sink in (mpv.stdin, decoder.stdin):
            try:
                sink.close()
            except OSError:
                pass

    threading.Thread(target=copy, daemon=True).start()
    threading.Thread(target=pump, args=(decoder.stdout, out_q),
                     daemon=True).start()


def wait_for_signal(src, wait):
    """Keep trying the stream until it delivers audio, or `wait` seconds pass.
    Connecting makes the receiver tune to the channel, moving the dish if
    needed; the stream stays silent (or drops) until the dish arrives and
    the tuner locks. Returns True once audio flows."""
    start = time.monotonic()
    deadline = start + wait
    cmd = ["ffmpeg", "-loglevel", "quiet", *ffmpeg_input(src), "-t", "0.5",
           "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    tries = 0
    while True:
        tries += 1
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        try:
            out = subprocess.run(cmd, capture_output=True,
                                 timeout=min(left, 60)).stdout
        except subprocess.TimeoutExpired:
            out = b""
        if len(out) >= SR // 2:        # a quarter-second of audio arrived
            if tries > 1:
                print(f"Signal found after {time.monotonic() - start:.0f} s.")
            return True
        if tries == 1:
            print("Waiting for the receiver (the dish may be moving)...")
        else:
            print(f"  still waiting: {time.monotonic() - start:.0f} s "
                  f"of {wait:.0f}", flush=True)
        time.sleep(min(3, max(0, deadline - time.monotonic())))


def find_cut(audio, args):
    """Choose where to end the current chunk: ideally in a pause, so words
    aren't split. Returns a sample index, or None to keep listening."""
    n_min, n_max = int(args.min_chunk * SR), int(args.max_chunk * SR)
    if len(audio) < n_min:
        return None
    # Search after the minimum length; once over the maximum, just take the
    # quietest moment in the last three seconds.
    start = n_min if len(audio) < n_max else max(n_min, len(audio) - 3 * SR)
    nwin = (len(audio) - start) // WIN
    if nwin == 0:
        return None
    frames = audio[start:start + nwin * WIN].reshape(nwin, WIN)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    i = int(rms.argmin())
    if rms[i] < args.silence or len(audio) >= n_max:
        return start + i * WIN + WIN // 2
    return None


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description="Live English captions for TV")
    p.add_argument("url", help="stream URL from OpenWebif (port 8001), a "
                   "direct internet stream, or a YouTube (or similar) link")
    p.add_argument("--lang", default=None,
                   help="source language code: fr, ru, uk... (default: auto)")
    p.add_argument("--aspect", type=parse_aspect, default="auto",
                   help="force the picture shape, e.g. 16:9 or 4:3, for "
                        "channels that label it wrongly (default: auto)")
    p.add_argument("--delay", type=float, default=10,
                   help="seconds the picture runs behind live (default 10)")
    p.add_argument("--offset", type=float, default=0,
                   help="nudge captions: positive = later, negative = earlier")
    p.add_argument("--model", default="large-v3",
                   help="Whisper model (must support translation; not turbo)")
    p.add_argument("--margin", type=int, default=50,
                   help="distance of the captions from the bottom edge (or "
                        "the top, with --anchor top); try 200+ to clear "
                        "news tickers")
    p.add_argument("--anchor", choices=["bottom", "top"], default="bottom",
                   help="bottom: captions sit on the bottom margin and extra "
                        "lines grow upwards (default); top: captions hang "
                        "from the top margin and grow downwards")
    p.add_argument("--font-size", type=int, default=46,
                   help="caption text size (default 46, scaled to the "
                        "window as if it were 720 pixels high)")
    p.add_argument("--text-colour", type=parse_colour, default="FFFFFF",
                   help="caption text colour (default white)")
    p.add_argument("--text-opacity", type=percent, default=100,
                   help="caption text opacity in percent: 100 = solid "
                        "(default), lower = more see-through")
    p.add_argument("--box-colour", type=parse_colour, default="000000",
                   help="background box colour: RRGGBB hex or a name such "
                        "as black, navy, darkgrey (default black)")
    p.add_argument("--box-opacity", type=percent, default=75,
                   help="background box opacity in percent: 100 = solid, "
                        "0 = no box, outlined text instead (default 75)")
    p.add_argument("--wait", type=float, default=120,
                   help="seconds to keep trying for a signal while the dish "
                        "moves (default 120)")
    p.add_argument("--min-chunk", type=float, default=3)
    p.add_argument("--max-chunk", type=float, default=8)
    p.add_argument("--silence", type=float, default=0.01,
                   help="loudness below which audio counts as a pause")
    args = p.parse_args()
    src = resolve(args.url)

    # Tune the receiver first, in the background, so the dish can move
    # while the model loads. mpv and the main audio reader start only once
    # the channel is delivering audio, so neither gives up while it moves.
    signal = {}
    tuner = threading.Thread(daemon=True, target=lambda: signal.setdefault(
        "ok", wait_for_signal(src, args.wait)))
    tuner.start()

    print(f"Loading {args.model} on the GPU...")
    model = WhisperModel(args.model, device="cuda", compute_type="float16")

    tuner.join()
    if not signal.get("ok"):
        sys.exit(f"No audio from the stream after {args.wait:.0f} s - check "
                 "the URL, or try a longer --wait if the dish is moving far.")

    mpv = subprocess.Popen([
        "mpv", *mpv_input(src), "--pause", "--fs", "--hwdec=auto",
        f"--input-ipc-server={IPC}",
        "--cache=yes", "--cache-secs=60", "--demuxer-max-bytes=300MiB",
        f"--video-aspect-override={mpv_aspect(args.aspect)}",
        *caption_style(args),
    ], stdin=subprocess.PIPE if src["relay"] else None)

    q = queue.Queue()
    ffmpeg_procs = []
    if src["relay"]:
        start_relay(src, mpv, q, ffmpeg_procs)
    else:
        threading.Thread(target=read_audio, args=(src, q, ffmpeg_procs),
                         daemon=True).start()
    try:
        first = q.get(timeout=30)
    except queue.Empty:
        first = None
    if first is None:
        for p in ffmpeg_procs:
            p.kill()
        mpv.terminate()
        sys.exit("No audio from the stream - check the URL.")
    t0 = time.monotonic() - len(first) / SR     # clock time of first sample

    def unpause():
        for _ in range(50):
            if mpv_command("set_property", "pause", False):
                return
            time.sleep(0.2)
    later(args.delay, unpause)
    print(f"Buffering {args.delay:.0f} s, then playing. Close mpv to stop.")

    audio, audio_start = first, 0      # audio_start = sample index of audio[0]
    try:
        run(model, mpv, q, audio, audio_start, t0, args)
    except KeyboardInterrupt:
        pass                           # Ctrl+C in the terminal also stops it
    finally:
        # Shut everything down cleanly so nothing is left running.
        for p in ffmpeg_procs:
            p.kill()
        if mpv.poll() is None:
            mpv.terminate()
        print("Stopped.")


def run(model, mpv, q, audio, audio_start, t0, args):
    """Main loop: gather audio, translate it, schedule the captions."""
    last_lang = None
    while mpv.poll() is None:
        try:
            block = q.get(timeout=1)   # wake up regularly to notice mpv closing
        except queue.Empty:
            continue
        if block is None:
            break
        if q.qsize() > 10:
            print("Warning: transcription is falling behind live.")
        audio = np.concatenate([audio, block])
        cut = find_cut(audio, args)
        if cut is None:
            continue

        chunk, audio = audio[:cut], audio[cut:]
        chunk_time = t0 + audio_start / SR
        audio_start += cut

        segments, info = model.transcribe(
            chunk, language=args.lang, task="translate", beam_size=5,
            vad_filter=True, condition_on_previous_text=False)
        # When auto-detecting, report the language only when it changes.
        if args.lang is None and info.language != last_lang:
            print(f"Language now: {info.language} "
                  f"({info.language_probability:.0%} sure)", flush=True)
            last_lang = info.language
        for seg in segments:
            text = seg.text.strip()
            if not text or seg.no_speech_prob > 0.6:
                continue                       # skip likely hallucinations
            when = chunk_time + seg.start + args.delay + args.offset
            duration = min(max(seg.end - seg.start + 1.0, 2.0), 7.0)
            wait = max(0.0, when - time.monotonic())
            later(wait, show, text, duration, args)


if __name__ == "__main__":
    main()
