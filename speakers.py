"""
speakers.py - notice when a different person starts speaking, so captions
can mark the change with a dash or a colour, as broadcast subtitles do.

Whisper gives the time of every word. The words are split into phrases at
pauses and sentence ends, and each phrase long enough to judge gets a
"voice fingerprint" (an embedding) from SpeechBrain's ECAPA speaker model.
Fingerprints of the same voice point in similar directions; the cosine
similarity between two of them is near 1 for the same voice and lower for
a different one. Each phrase is matched against the voices heard on the
channel so far (up to twelve), and each voice keeps its colour while it is
remembered, so a conversation that goes back and forth keeps its colours.
Only phrases of 1.5 s or more can start a new voice: shorter fingerprints
are too unreliable, and spurious voices used to push real ones out.
When the voice changes, the short undecided phrases just before the change
are looked at again and moved to the new voice if they sound more like it,
so a new speaker's opening words ("Well, look...") get the new colour too,
even if they came at the end of the previous chunk.
When one person hands straight over to another without a pause, Whisper's
words for both can run together into one phrase. So longer phrases are
also scanned for a change of voice inside them: the audio just before and
just after each gap between words is fingerprinted, and the phrase is cut
where the two sides sound least alike, if they really are different
voices. Each part then gets its own caption and colour.

Needs:  pip install speechbrain
(which also installs PyTorch). The model (about 80 MB) is downloaded from
Hugging Face the first time and kept in the models folder.
"""
import os
import threading
import time

import numpy as np

SR = 16000
MIN_PHRASE = 0.8      # seconds: shorter phrases are too short to judge
NEW_VOICE = 1.5       # seconds: a phrase must be this long to start a voice
PAUSE = 0.25          # seconds of silence between words that ends a phrase
MAX_VOICES = 12       # voices remembered per channel
MERGE_MARGIN = 0.15   # two voices this far above the threshold are one
LOOK_BACK_MAX = 3     # undecided phrases reconsidered at a change of voice
LOOK_BACK_MIN = 0.4   # seconds: shortest phrase fingerprinted when looking back
SPLIT_SIDE = 0.8      # seconds: each part of a phrase cut in two at a change
                      # of voice is at least this long (so phrases under
                      # 1.6 s are never cut)
SPLIT_WINDOW = 1.0    # seconds: the phrase is fingerprinted in windows
SPLIT_HOP = 0.4       # this long, starting every SPLIT_HOP seconds
SPLIT_BUDGET = 2.0    # seconds of searching per chunk at most (the speaker
                      # model runs on the CPU); the rest of a chunk is
                      # then left uncut
SPLIT_PARTS = 4       # a phrase can be cut into at most four parts
# One colour per voice, reused only when there are more voices than colours.
# The first is the normal text colour; the rest are pastel, so they are
# told apart without being garish. Edit freely (RRGGBB).
COLOURS = [None, "FFF0A0", "A8D8FF", "B4EBB4", "FFC8DC"]
#              pale yellow, pale blue, pale green, pale pink


class Embedder:
    """The ECAPA speaker model, loaded in the background on first use so
    that captions carry on (without speaker marks) while it loads."""

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.model = None
        self.error = None
        self.loading = False
        self._lock = threading.Lock()

    def ready(self):
        """True once the model can be used; otherwise starts loading it."""
        with self._lock:
            if self.model is not None:
                return True
            if self.loading or self.error:
                return False
            self.loading = True
        threading.Thread(target=self._load, daemon=True).start()
        return False

    def note(self):
        """A message for the phone, or None when all is well."""
        if self.model is not None:
            return None
        if self.error:
            return self.error
        if self.loading:
            return "Loading the speaker model..."
        return None

    def _load(self):
        try:
            import torch
            try:
                from speechbrain.inference.speaker import EncoderClassifier
            except ImportError:                  # SpeechBrain before 1.0
                from speechbrain.pretrained import EncoderClassifier
            extra = {}
            try:
                # Copy the model files rather than symlinking them, which
                # Windows only allows in Developer Mode.
                from speechbrain.utils.fetching import LocalStrategy
                extra["local_strategy"] = LocalStrategy.COPY
            except ImportError:
                pass
            torch.set_num_threads(2)             # leave the CPU for ffmpeg
            print("Loading the speaker model...", flush=True)
            model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=os.path.join(self.cache_dir, "spkrec-ecapa-voxceleb"),
                run_opts={"device": "cpu"}, **extra)
            self.torch = torch
            self.model = model
            print("Speaker model ready.", flush=True)
        except ImportError:
            self.error = ("Speaker detection needs SpeechBrain: "
                          "pip install speechbrain")
        except Exception as e:                   # download, files, etc.
            self.error = f"Couldn't load the speaker model: {e}"
        finally:
            self.loading = False
            if self.error:
                print(self.error, flush=True)

    def embed(self, audio):
        """Fingerprint of a stretch of 16 kHz mono audio, length 1."""
        with self.torch.no_grad():
            e = self.model.encode_batch(
                self.torch.from_numpy(np.ascontiguousarray(audio))
                .unsqueeze(0))
        v = e.squeeze().cpu().numpy().astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    def embed_many(self, audios):
        """Fingerprints of several stretches of audio in one go (much
        quicker than one at a time). Shorter ones are padded with silence
        and the model is told their real lengths. One row each, length 1."""
        n = max(len(a) for a in audios)
        batch = np.zeros((len(audios), n), np.float32)
        for i, a in enumerate(audios):
            batch[i, :len(a)] = a
        lens = self.torch.tensor([len(a) / n for a in audios])
        with self.torch.no_grad():
            e = self.model.encode_batch(self.torch.from_numpy(batch), lens)
        v = e.reshape(len(audios), -1).cpu().numpy().astype(np.float32)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


class Tracker:
    """Remembers the voices heard on this channel, and their colours."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.voices = []          # dicts: uid, slot, centroid, n, last
        self.clock = 0
        self.next_uid = 0
        self.current = None       # the voice of the last phrase
        self.open = []            # undecided captions at the end of the
                                  # last chunk (see captions())
        self.tail = 99.0          # seconds since the last phrase ended
        self.last_cap = None      # the last caption made

    def match(self, emb, threshold, duration, force=False):
        """Return (voice, similarity) for a fingerprint: the best-matching
        known voice if similar enough; otherwise a new voice, but only for
        a phrase long enough to trust, or if `force` (else voice is None:
        keep the current one). Similarity is None when there was nothing
        to compare with."""
        self.clock += 1
        best, sim = None, None
        for v in self.voices:
            c = float(np.dot(emb, v["centroid"]))
            if sim is None or c > sim:
                best, sim = v, c
        if best is not None and sim >= threshold:
            # The voice is the average of everything it has said (the last
            # 30 phrases or so count most, as voices drift a little).
            w = max(1.0 / (best["n"] + 1), 1.0 / 30)
            c = (1 - w) * best["centroid"] + w * emb
            best["centroid"] = c / (np.linalg.norm(c) + 1e-9)
            best["n"] += 1
            best["last"] = self.clock
            return self._merge(best, threshold), sim
        if duration < NEW_VOICE and not force:
            return None, sim
        return self._new(emb), sim

    def best(self, emb):
        """The closest known voice and its similarity (or None, None),
        changing nothing."""
        best, sim = None, None
        for v in self.voices:
            c = float(np.dot(emb, v["centroid"]))
            if sim is None or c > sim:
                best, sim = v, c
        return best, sim

    def _new(self, emb):
        if len(self.voices) >= MAX_VOICES:
            # Forget a voice heard only once if there is one, else the
            # voice heard least recently.
            once = [v for v in self.voices if v["n"] == 1]
            old = min(once or self.voices, key=lambda v: v["last"])
            self.voices.remove(old)
        voice = {"uid": self.next_uid, "slot": self._free_colour(),
                 "centroid": emb.copy(), "n": 1, "last": self.clock}
        self.next_uid += 1
        self.voices.append(voice)
        return voice

    def _free_colour(self):
        """An unused colour, or else the one whose voices were heard least
        recently."""
        last_used = {}
        for v in self.voices:
            last_used[v["slot"]] = max(last_used.get(v["slot"], -1),
                                       v["last"])
        for slot in range(len(COLOURS)):
            if slot not in last_used:
                return slot
        return min(last_used, key=last_used.get)

    def _merge(self, voice, threshold):
        """If another remembered voice is clearly the same person (split
        earlier by a poor fingerprint), fold them together, keeping the
        voice heard first, and its colour."""
        for other in self.voices:
            if other is voice:
                continue
            if float(np.dot(voice["centroid"], other["centroid"])) >= \
                    threshold + MERGE_MARGIN:
                keep, drop = sorted((voice, other), key=lambda v: v["uid"])
                n = keep["n"] + drop["n"]
                c = (keep["n"] * keep["centroid"]
                     + drop["n"] * drop["centroid"]) / n
                keep["centroid"] = c / (np.linalg.norm(c) + 1e-9)
                keep["n"] = n
                keep["last"] = max(keep["last"], drop["last"])
                self.voices.remove(drop)
                if self.current is drop:
                    self.current = keep
                return keep
        return voice


def phrases(segments):
    """Split Whisper's segments into phrases at pauses and sentence ends.
    Each phrase: start, end (seconds into the chunk), text, seg (index)."""
    out = []
    for si, seg in enumerate(segments):
        cur = None
        for w in seg.words or []:
            if cur is not None and (
                    w.start - cur["end"] >= PAUSE
                    or cur["text"].rstrip().endswith((".", "?", "!"))):
                out.append(cur)
                cur = None
            if cur is None:
                cur = {"start": w.start, "end": w.end, "text": w.word,
                       "seg": si, "words": []}
            else:
                cur["end"] = w.end
                cur["text"] += w.word
            cur["words"].append((w.start, w.end, w.word))
        if cur is not None:
            out.append(cur)
    return out


_warned = False


def _warn_slow():
    global _warned
    if not _warned:
        _warned = True
        print("Note: looking for changes of voice inside phrases is slow on "
              "this PC; some phrases were left uncut (SPLIT_BUDGET in "
              "speakers.py).", flush=True)


def _sim(emb, voice):
    return float(np.dot(emb, voice["centroid"]))


def _clip(chunk, start, end):
    return chunk[int(max(start, 0) * SR):int(max(end, 0) * SR)]


def _part(p, words):
    return {"start": words[0][0], "end": words[-1][1],
            "text": "".join(w[2] for w in words), "seg": p["seg"],
            "words": words}


def split_phrase(p, chunk, embedder, tracker, threshold):
    """Cut a phrase where the voice changes inside it, if it does.
    Two people can follow each other with no pause, and then Whisper's
    words for both run together into one phrase (one colour). For each gap
    between words, with at least SPLIT_SIDE seconds of the phrase on
    either side, the SPLIT_WINDOW seconds just before and just after it
    are fingerprinted. The phrase is cut tentatively wherever the two
    sides sound unlike (similarity below the speaker threshold, and less
    than at the neighbouring gaps). Then neighbouring parts that sound
    like the same person after all (similar enough, or both matching the
    same known voice) are joined up again. Returns a list of phrases: [p]
    if not cut. Parts after a cut are marked "after_cut"; parts before a
    cut, "before_cut"."""
    words = p.get("words") or []
    if len(words) < 2 or p["end"] - p["start"] < 2 * SPLIT_SIDE:
        return [p]
    gaps = []
    for i in range(1, len(words)):
        t = (words[i - 1][1] + words[i][0]) / 2
        if t - p["start"] >= SPLIT_SIDE and p["end"] - t >= SPLIT_SIDE:
            gaps.append((i, t))
    if not gaps:
        return [p]
    # Overlapping windows across the phrase, the last ending at its end,
    # all fingerprinted in one go. A gap is judged by the window ending
    # nearest before it against the one starting nearest after it.
    span = p["end"] - p["start"]
    starts = list(np.arange(0.0, span - SPLIT_WINDOW + 1e-6, SPLIT_HOP))
    if span - SPLIT_WINDOW - starts[-1] > 0.05:
        starts.append(span - SPLIT_WINDOW)
    starts = [p["start"] + x for x in starts]
    clips = [_clip(chunk, a, a + SPLIT_WINDOW) for a in starts]
    if min(len(c) for c in clips) < 0.9 * SPLIT_WINDOW * SR:
        return [p]                             # chunk ends early: no audio
    e = embedder.embed_many(clips)
    ends = np.array(starts) + SPLIT_WINDOW
    tol = SPLIT_HOP / 2 + 1e-6
    scores = []
    for _, t in gaps:
        li = [j for j in range(len(starts)) if ends[j] <= t + tol]
        ri = [j for j in range(len(starts)) if starts[j] >= t - tol]
        if li and ri:
            scores.append(float(np.dot(e[li[-1]], e[ri[0]])))
        else:
            scores.append(np.inf)
    scores = np.array(scores)

    # Tentative cuts: the lowest dips first, each at least SPLIT_SIDE from
    # the others, at most SPLIT_PARTS - 1 of them.
    cuts = []
    for k in np.argsort(scores):
        if scores[k] >= threshold or len(cuts) >= SPLIT_PARTS - 1:
            break
        left = scores[k - 1] if k > 0 else np.inf
        right = scores[k + 1] if k + 1 < len(scores) else np.inf
        t = gaps[k][1]
        if scores[k] <= min(left, right) and all(
                abs(t - gaps[c][1]) >= SPLIT_SIDE for c in cuts):
            cuts.append(int(k))
    if not cuts:
        return [p]
    bounds = [p["start"]] + [gaps[k][1] for k in sorted(cuts)] + [p["end"]]
    idx = [0] + [gaps[k][0] for k in sorted(cuts)] + [len(words)]
    parts = [{"from": bounds[j], "to": bounds[j + 1],
              "words": words[idx[j]:idx[j + 1]]} for j in range(len(cuts) + 1)]

    # Join neighbours that are the same person after all, most alike first.
    while len(parts) > 1:
        embs = embedder.embed_many([_clip(chunk, q["from"], q["to"])
                                    for q in parts])
        for q, emb in zip(parts, embs):
            q["emb"] = emb
        best, join = None, None
        for j in range(len(parts) - 1):
            a, b = parts[j]["emb"], parts[j + 1]["emb"]
            sim = float(np.dot(a, b))
            va, sa = tracker.best(a)
            vb, sb = tracker.best(b)
            same_known = (va is not None and va is vb
                          and sa >= threshold and sb >= threshold)
            if (sim >= threshold or same_known) and (best is None
                                                     or sim > best):
                best, join = sim, j
        if join is None:
            break
        a, b = parts[join], parts.pop(join + 1)
        a["to"], a["words"] = b["to"], a["words"] + b["words"]
    if len(parts) == 1:
        return [p]
    out = []
    for j, q in enumerate(parts):
        r = _part(p, q["words"])
        r["emb"] = q["emb"]
        r["after_cut"] = j > 0
        r["before_cut"] = j < len(parts) - 1
        out.append(r)
    return out


def _look_back(items, old, new, embedder):
    """A phrase has just been heard in a different voice (`new`) from the
    one before it (`old`). People often start with a few short words, too
    short to judge on their own, so those used to stay in the old voice
    and the new speaker's first line came out in the wrong colour. Look
    back at the undecided phrases just before the change (newest first)
    and move each one to the new voice if it sounds more like it; stop at
    the first that stays. Returns the items moved, oldest first."""
    moved = []
    for it in reversed(items[-LOOK_BACK_MAX:]):
        if it["voice"] is None or it["voice"]["uid"] != old["uid"]:
            break
        if it.get("emb") is None and len(it["audio"]) >= LOOK_BACK_MIN * SR:
            it["emb"] = embedder.embed(it["audio"])
        if it.get("emb") is not None:
            to_new = _sim(it["emb"], new) > _sim(it["emb"], old)
        else:                        # "Yes.": go with the nearer neighbour
            to_new = it["gap_before"] > it["gap_after"]
        if not to_new:
            break
        it["voice"] = new
        moved.append(it)
    moved.reverse()
    return moved


def _set_voice(cap, voice):
    cap["slot"] = voice["slot"] if voice else None
    cap["voice"] = voice["uid"] + 1 if voice else None


def captions(chunk, segments, embedder, tracker, threshold):
    """Turn a chunk's segments into captions split at speaker changes.
    Returns (captions, recoloured). Each caption: start, end, text, slot
    (voice colour index), change (a different voice from the caption
    before), voice (its number, from 1), sim (similarity score of the
    first phrase judged, for tuning the threshold). `recoloured` lists
    captions from the previous chunk whose voice was changed on looking
    back (they may be on screen already, so may need redrawing)."""
    ps, t0 = [], time.monotonic()
    for p in phrases(segments):
        if time.monotonic() - t0 > SPLIT_BUDGET:
            _warn_slow()
            ps.append(p)
        else:
            ps += split_phrase(p, chunk, embedder, tracker, threshold)
    n = len(chunk) / SR
    for i, p in enumerate(ps):
        p["audio"] = chunk[int(max(p["start"], 0) * SR):int(p["end"] * SR)]
        p["gap_before"] = (p["start"] - ps[i - 1]["end"] if i
                           else tracker.tail + p["start"])
        p["gap_after"] = (ps[i + 1]["start"] - p["end"] if i + 1 < len(ps)
                          else n - p["end"])
    pending = list(tracker.open)    # undecided captions from the last chunk
    if ps and pending:
        pending[-1]["gap_after"] = tracker.tail + ps[0]["start"]
    recoloured = []

    # Pass 1: a voice for every phrase, looking back at each change.
    for p in ps:
        prev = tracker.current
        voice, sim, firm = prev, None, False
        dur = len(p["audio"]) / SR
        if p.get("emb") is not None or (      # (parts of a cut phrase
                p["end"] - p["start"] >= MIN_PHRASE      # have one already)
                and dur >= MIN_PHRASE * 0.9):
            if p.get("emb") is None:
                p["emb"] = embedder.embed(p["audio"])
            # The part after a cut is a different voice from the part
            # before it, so it may start a new voice even if short.
            found, sim = tracker.match(p["emb"], threshold, dur,
                                       force=p.get("after_cut", False))
            if found is not None:
                voice = found
                firm = dur >= NEW_VOICE or p.get("after_cut", False)
        # The part before a cut stays as it is: the voice after the cut
        # is known not to be its own, so looking back mustn't move it.
        firm = firm or p.get("before_cut", False)
        p["voice"], p["sim"] = voice, sim
        if voice is not None and prev is None:
            for it in pending:       # before any voice was known
                if it["voice"] is None:
                    it["voice"] = voice
                    if "cap" in it:
                        _set_voice(it["cap"], voice)
        elif voice is not None and voice["uid"] != prev["uid"]:
            moved = [it for it in _look_back(pending, prev, voice, embedder)
                     if "cap" in it]
            for j, it in enumerate(moved):
                _set_voice(it["cap"], voice)
                it["cap"]["change"] = j == 0
                recoloured.append(it["cap"])
            pending = []
        tracker.current = voice
        # Phrases long enough to trust stay as they are; the rest may be
        # reconsidered if the voice changes soon after.
        pending = [] if firm else pending + [p]

    # Pass 2: join phrases into captions (same voice, same segment).
    caps = []
    for p in ps:
        v = p["voice"]
        vid = v["uid"] + 1 if v else None
        last = caps[-1] if caps else None
        if last is not None and last["seg"] == p["seg"] and \
                last["voice"] == vid:
            last["end"] = p["end"]
            last["text"] += p["text"]
            last["phrases"].append(p)
            if last["sim"] is None:
                last["sim"] = p["sim"]
            continue
        before = last if last is not None else tracker.last_cap
        bvid = before["voice"] if before else None
        caps.append({"start": p["start"], "end": p["end"], "text": p["text"],
                     "seg": p["seg"], "slot": v["slot"] if v else None,
                     "voice": vid, "sim": p["sim"], "phrases": [p],
                     "change": bvid is not None and vid is not None
                     and vid != bvid})

    # Keep the trailing captions made only of undecided phrases, so the
    # next chunk can still move them to a new voice.
    still = {id(it) for it in pending}
    carry = []
    for c in reversed(caps):
        if not all(id(p) in still for p in c["phrases"]):
            break
        a = chunk[int(max(c["start"], 0) * SR):int(c["end"] * SR)]
        carry.insert(0, {"audio": a, "emb": None, "cap": c,
                         "voice": c["phrases"][-1]["voice"],
                         "gap_before": c["phrases"][0]["gap_before"],
                         "gap_after": n - c["end"]})
    else:                            # every caption undecided: keep older too
        carry = [it for it in tracker.open if id(it) in still] + carry
    tracker.open = carry[-LOOK_BACK_MAX:]
    if ps:
        tracker.tail = n - ps[-1]["end"]
    else:
        tracker.tail += n
        if tracker.open:
            tracker.open[-1]["gap_after"] += n

    for c in caps:
        del c["phrases"]
        c["text"] = c["text"].strip()
    caps = [c for c in caps if c["text"]]
    if caps:
        tracker.last_cap = caps[-1]
    return caps, recoloured
