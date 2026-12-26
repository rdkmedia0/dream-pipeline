"""Ideas from somebody else's YouTube video (v1.34.0).

Gemini watches a public YouTube link and lists its clips in words: who,
what happens, how it is filmed, where, what is heard. The person ticks
clips, and dream_step.add_clip_ideas has a new idea of the project's own
written from each. Nothing is downloaded: Gemini opens the link itself, so
there are no frames either, only words.

Tried on a 28-minute video on 26 December 2026 before any of this was
built: 188 of 189 clips, start times at most 2 seconds off, at least 5
descriptions wrong. It called itself sure of every one, so it is not asked;
the page links each clip to its second instead.

A list is Gemini's answer, not data from YouTube, and it was paid for, so
the last few are kept. What the top videos search finds never is (see
youtube_analytics.top_videos).
"""
import json
import re
import threading
import time
from pathlib import Path

KEEP_LISTS = 10
AT_ONCE = 5                 # videos ticked for one request: each is a billed call
ONE_STORY = 12              # more clips than this is a compilation, not one idea
WATCH_TIMEOUT_S = 1500      # half an hour of video took 200 seconds
FIELDS = ("start", "who", "action", "camera", "place", "sound")

PROMPT = """This video may be one recording or many short clips cut together one after another. Watch all of it, to the very end, and list every single clip in order. A new clip starts at every cut to a different subject, place or recording. Do not skip short clips and do not merge neighbouring clips.

For each clip give:
- start: the time it starts in the video, as m:ss
- who: the animal, person or thing it is about, as exactly as you can tell
- action: what they do and what happens, in one or two plain sentences
- camera: shot size, height and movement
- place: where it is
- sound: what can be heard that matters for what happens (noises, what people or the narrator say, summed up in your own words), or "nothing notable\""""

SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {k: {"type": "STRING"} for k in FIELDS},
                                     "required": list(FIELDS)}}

LOOK_FIELDS = ("opening", "cuts", "speech", "ending")
LOOK_PROMPT = """Watch all of this video and say how it is made, in one or two plain sentences each:
- opening: what is seen and heard in the first two seconds
- cuts: how often the picture changes, and whether the camera moves
- speech: who speaks, how much, and about what, summed up in your own words; or "nobody speaks"
- ending: how the last few seconds go"""
LOOK_SCHEMA = {"type": "OBJECT", "properties": {k: {"type": "STRING"} for k in LOOK_FIELDS}, "required": list(LOOK_FIELDS)}

_LOCK = threading.Lock()
_WATCHING = {}      # folder -> {"video_id", "since"} or {"video_id", "error"}
_WORK = {}          # key -> {"since", "step", "of"}, then {"result"} or {"error"}


def video_id(link):
    """The id in a YouTube link of any usual kind, or None."""
    link = str(link or "").strip()
    m = re.search(r"(?:youtu\.be/|youtube(?:-nocookie)?\.com/(?:shorts/|embed/|live/|watch\?(?:[^#\s]*&)?v=))([\w-]{11})(?![\w-])", link)
    if m:
        return m.group(1)
    return link if re.fullmatch(r"[\w-]{11}", link) else None


def seconds(start):
    """"1:02:03" or "02:03" -> seconds; 0 when it can't be read."""
    parts = re.findall(r"\d+", str(start or ""))[:3]
    total = 0
    for part in parts:
        total = total * 60 + int(part)
    return total


def clip_url(vid, start):
    return f"https://youtu.be/{vid}?t={seconds(start)}"


def _ask(vid, prompt, schema):
    """One billed Gemini call about a video: its answer's text and whole
    answer. Never tried again by itself."""
    import gemini_image
    import gemini_text
    url = f"{gemini_text.API_BASE}/models/{gemini_text._resolve_vision_model()}:generateContent"
    body = {"contents": [{"parts": [{"fileData": {"fileUri": f"https://www.youtube.com/watch?v={vid}"}}, {"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": schema, "maxOutputTokens": 65536}}
    data = gemini_text._post(url, body, gemini_image.load_api_key(), timeout=WATCH_TIMEOUT_S)
    candidate = (data.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in ((candidate.get("content") or {}).get("parts") or []) if not p.get("thought"))
    return text, data, candidate


def _no_answer(what, data, candidate):
    reason = (data.get("promptFeedback") or {}).get("blockReason") or candidate.get("finishReason") or "no answer"
    return RuntimeError(f"Gemini gave no {what} ({reason}). Only public videos can be watched.")


def watch(vid):
    """The list of clips, or RuntimeError in words for the person who asked."""
    text, data, candidate = _ask(vid, PROMPT, SCHEMA)
    if candidate.get("finishReason") == "MAX_TOKENS":
        raise RuntimeError("The video has more clips than Gemini can list in one answer. Try a shorter one.")
    try:
        clips = json.loads(text)
    except ValueError:
        raise _no_answer("list of clips", data, candidate)
    clips = [{k: str(c.get(k) or "").strip() for k in FIELDS} for c in clips if isinstance(c, dict) and c.get("action")]
    if not clips:
        raise RuntimeError("Gemini found no clips in this video.")
    return clips


def look(vid):
    """How one video is made: LOOK_FIELDS. Kept nowhere."""
    text, data, candidate = _ask(vid, LOOK_PROMPT, LOOK_SCHEMA)
    try:
        said = json.loads(text)
        return {k: str(said.get(k) or "").strip() for k in LOOK_FIELDS}
    except (ValueError, AttributeError):
        raise _no_answer("answer", data, candidate)


def whole(kept):
    """A watched video as one moment, for one idea from the whole of it.
    None for a compilation: its clips have nothing to do with each other."""
    clips = kept["clips"]
    if len(clips) > ONE_STORY:
        return None
    if len(clips) == 1:
        return dict(clips[0])
    each = {k: list(dict.fromkeys(c[k] for c in clips if c[k])) for k in FIELDS}
    return {"start": clips[0]["start"], "who": ", ".join(each["who"]),
            "action": " Then: ".join(c["action"] for c in clips),
            **{k: "; ".join(each[k]) for k in ("camera", "place", "sound")}}


def begin(key, steps, fn):
    """fn in the background, for the page to ask about with work(key). It
    gets a function to call with the step it is at."""
    with _LOCK:
        if "since" in (_WORK.get(key) or {}):
            raise ValueError("This is already running.")
        mine = _WORK[key] = {"since": time.time(), "step": 1, "of": steps}

    def run():
        try:
            done = {"result": fn(lambda step: mine.update(step=step))}
        except (Exception, SystemExit) as e:    # shown on the page: nobody waits for this thread
            done = {"error": str(e).replace("[dream_step] ", "") or type(e).__name__}
            print(f"[clip_ideas] {done['error']}")
        with _LOCK:
            if _WORK.get(key) is mine:
                _WORK[key] = done
    threading.Thread(target=run, daemon=True).start()


def work(key):
    with _LOCK:
        now = dict(_WORK.get(key) or {})
    if "since" in now:
        now["seconds"] = int(time.time() - now.pop("since"))
    return now or None


def forget(key):
    """Clears an answer that was read; what is still running stays."""
    with _LOCK:
        if "since" not in (_WORK.get(key) or {}):
            _WORK.pop(key, None)


def lists(folder):
    """The kept lists, newest first."""
    out = []
    for path in Path(folder).glob("*.json"):
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda x: x.get("watched_at") or "", reverse=True)


def start(folder, vid):
    """Watches in the background: it takes minutes, and a page that waited
    for it would be cut off by the proxy in front of the tool."""
    folder = Path(folder)
    with _LOCK:
        now = _WATCHING.get(str(folder)) or {}
        if now.get("since"):
            raise ValueError("Gemini is already watching a video for this project.")
        _WATCHING[str(folder)] = {"video_id": vid, "since": time.time()}
    threading.Thread(target=_watch_in_background, args=(folder, vid), daemon=True).start()


def kept_or_watched(folder, vid):
    """The video's kept list, or a new one: a video is paid for once."""
    folder = Path(folder)
    kept = next((x for x in lists(folder) if x["video_id"] == vid), None)
    return kept or watch_and_keep(folder, vid)


def watch_and_keep(folder, vid):
    kept = {"video_id": vid, "watched_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "clips": watch(vid)}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{vid}.json").write_text(json.dumps(kept, indent=2, ensure_ascii=False), encoding="utf-8")
    for old in lists(folder)[KEEP_LISTS:]:
        (folder / f"{old['video_id']}.json").unlink(missing_ok=True)
    return kept


def _watch_in_background(folder, vid):
    error = None
    try:
        watch_and_keep(folder, vid)
    except Exception as e:      # shown on the page: nobody waits for this thread
        error = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"
        print(f"[clip_ideas] {vid}: {error}")
    with _LOCK:
        if error:
            _WATCHING[str(folder)] = {"video_id": vid, "error": error}
        else:
            _WATCHING.pop(str(folder), None)


def watching(folder):
    with _LOCK:
        now = dict(_WATCHING.get(str(Path(folder))) or {})
    if now.get("since"):
        now["seconds"] = int(time.time() - now.pop("since"))
    return now or None
