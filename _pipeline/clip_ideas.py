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

KEEP_LISTS = 5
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

_LOCK = threading.Lock()
_WATCHING = {}      # folder -> {"video_id", "since"} or {"video_id", "error"}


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


def watch(vid):
    """One billed Gemini call. The list of clips, or RuntimeError in words
    for the person who asked."""
    import gemini_image
    import gemini_text
    url = f"{gemini_text.API_BASE}/models/{gemini_text._resolve_vision_model()}:generateContent"
    body = {"contents": [{"parts": [{"fileData": {"fileUri": f"https://www.youtube.com/watch?v={vid}"}}, {"text": PROMPT}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMA, "maxOutputTokens": 65536}}
    data = gemini_text._post(url, body, gemini_image.load_api_key(), timeout=WATCH_TIMEOUT_S)
    candidate = (data.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in ((candidate.get("content") or {}).get("parts") or []) if not p.get("thought"))
    if candidate.get("finishReason") == "MAX_TOKENS":
        raise RuntimeError("The video has more clips than Gemini can list in one answer. Try a shorter one.")
    try:
        clips = json.loads(text)
    except ValueError:
        reason = (data.get("promptFeedback") or {}).get("blockReason") or candidate.get("finishReason") or "no answer"
        raise RuntimeError(f"Gemini gave no list of clips ({reason}). Only public videos can be watched.")
    clips = [{k: str(c.get(k) or "").strip() for k in FIELDS} for c in clips if isinstance(c, dict) and c.get("action")]
    if not clips:
        raise RuntimeError("Gemini found no clips in this video.")
    return clips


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
    threading.Thread(target=_watch_and_keep, args=(folder, vid), daemon=True).start()


def _watch_and_keep(folder, vid):
    error = None
    try:
        clips = watch(vid)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{vid}.json").write_text(json.dumps(
            {"video_id": vid, "watched_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "clips": clips},
            indent=2, ensure_ascii=False), encoding="utf-8")
        for old in lists(folder)[KEEP_LISTS:]:
            (folder / f"{old['video_id']}.json").unlink(missing_ok=True)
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
