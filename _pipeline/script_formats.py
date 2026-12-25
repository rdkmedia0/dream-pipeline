"""How a project's scripts are laid out: the Creative tab's Script format.

Video models read scripts differently. One keeps its sound in step with
timed beats, another follows one flowing paragraph better: the same story
rendered with the same seed kept its order and its camera in a paragraph and
lost both in timed beats (#156 and #157, 25 Dec 2026). So the project picks.

A layout only: what a video contains is the project's rules' business. The
timeline's own text and checks are in dream_step.py (script_format_text,
_validate_and_normalize_spec), where they have always been. To add a format,
add it to FORMATS and give it a text and a problem below.
"""
import re

DEFAULT = "timeline"

# id, name and what the Creative tab says about it.
FORMATS = (
    ("timeline", "Timeline", "Timed steps, each with what is seen and what is heard."),
    ("paragraph", "Paragraph", "One flowing text, with no times or labels."),
    ("screenplay", "Screenplay", "A scene heading, then action and lines, like a film script."),
)
IDS = tuple(f[0] for f in FORMATS)

_SPAN = re.compile(r"\d{1,3}:\d{2}\s*[-\u2013\u2014]\s*\d{1,3}:\d{2}")
_LABEL = re.compile(r"^[ \t*#]*(?:\[[^\]\n]{2,40}\][ \t]*:|\[?(?:scene setup|timeline\b[^\n:]{0,30})\]?[ \t*]*:"
                    r"|[-*][ \t]*(?:video|audio)[ \t]*:)", re.I | re.M)
_HEADING = re.compile(r"^[ \t*#]*(?:INT|EXT|INT\./EXT|I/E)\b[./ ]", re.M)


def clean(value):
    if value not in IDS:
        raise ValueError("Script format must be one of: " + ", ".join(f[1] for f in FORMATS) + ".")
    return value


def of_text(text):
    """The format a script is written in, whoever wrote it."""
    text = text or ""
    if _SPAN.search(text) or _LABEL.search(text):
        return "timeline"
    return "screenplay" if _HEADING.search(text) else "paragraph"


def tidy(kind, text):
    """An AI's paragraph as one paragraph: a line break in it is a slip, not
    a reason to ask again. Text with labels or times is left for problem()."""
    if kind == "paragraph" and of_text(text) == "paragraph":
        return re.sub(r"\s*\n\s*", " ", text).strip()
    return text


def problem(kind, text):
    """Why text isn't a script in this format (not the timeline), or None."""
    text = text or ""
    if kind not in ("paragraph", "screenplay"):
        raise ValueError(kind)
    span, label = _SPAN.search(text), _LABEL.search(text)
    if span or label:
        found = (span or label).group(0).strip()
        return f"it has a time or a label in it ({found!r}). This layout has neither."
    if kind == "screenplay":
        return None if _HEADING.search(text) else "it has no scene heading (a line such as INT. KITCHEN - MORNING)."
    if _HEADING.search(text):
        return "it has a scene heading. This layout is one paragraph with no headings."
    if len(re.findall(r"[.!?][\"\u201d')]*(?=\s|$)", text)) < 2:
        return "it is not a full paragraph: it needs at least two sentences."
    return None


# The same owl as the timeline's example, so the formats can be compared.
_EXAMPLES = {
    "paragraph": (
        'Cinematic shot of a barn owl perched on a rafter in a dim barn, moonlight cutting through a gap in '
        'the boards. The owl sits still, eyes wide open, and says in a low, slow voice, "Nine o\'clock. All quiet." '
        'It blinks once, unhurried. Then it tilts its head toward the branch below and says in the same low, slow '
        'voice, "This job is mostly quiet." A moment later it settles back into its watchful pose as the camera '
        'stays steady. The sound is its voice up front and a low barn hum behind it.'),
    "screenplay": (
        "INT. DIM BARN - NIGHT\n\n"
        "Cinematic shot of a barn owl perched on a rafter, moonlight cutting through a gap in the boards. "
        "A low barn hum. The owl sits still, eyes wide open.\n\n"
        "OWL (low, slow voice)\n"
        "\"Nine o'clock. All quiet.\"\n\n"
        "The owl blinks once, unhurried, then tilts its head toward the branch below.\n\n"
        "OWL (low, slow voice)\n"
        "\"This job is mostly quiet.\"\n\n"
        "The owl settles back into its watchful pose as the camera stays steady."),
}

_LAYOUTS = {
    "paragraph": (
        "positive_prompt is the script, written as one flowing paragraph. Its layout:\n"
        "- One paragraph in the present tense, with no headings, labels, lists, times or line breaks.\n"
        "- It opens with the look, the shot, the place and who is in it.\n"
        "- Then everything that happens, in order, joined by words such as \"then\" and \"a moment later\". "
        "It all has to fit into {seconds} seconds and fill them.\n"
        "- A spoken line stands where it is said, in quotation marks, after who says it and how the voice "
        "sounds: The owl says in a low, slow voice, \"All quiet.\" Describe one speaker's voice in the same "
        "words every time.\n"
        "- A sound is described where it is heard. The last sentence can say what is heard throughout.\n"),
    "screenplay": (
        "positive_prompt is the script, written like a page of a film script. Its layout:\n"
        "- It opens with a scene heading on its own line: INT. or EXT., the place, a dash and the time of day.\n"
        "- Then short action paragraphs in the present tense, in the order things happen. The first one gives "
        "the look, the shot and who is in it. Sounds are described where they are heard.\n"
        "- A spoken line has the speaker's name in capitals on a line of its own, with how the voice sounds in "
        "brackets, and under it the words in quotation marks. Use the same name and voice words every time.\n"
        "- No timestamps, numbered shots or other labels. It all has to fit into {seconds} seconds and fill them.\n"),
}


def example(kind):
    return _EXAMPLES[kind]


def layout_text(kind, seconds, purpose):
    """What the script writer is told about the format (not the timeline)."""
    return (_LAYOUTS[kind].format(seconds=seconds)
            + f"- {purpose.strip()}\n"
            "- Where one of this project's rules lays a script out differently (voice tags, quotation marks, "
            "beats), this layout wins and the rest of that rule still counts.\n\n"
            "This example shows the layout only. Its owl and its lines are not a suggestion: what happens, who "
            "is in it and how they speak come from this project's rules and this video's idea.\n\n" + example(kind))


# --- From one format to another, by rule and without an AI (the user, 25 Dec
# 2026: "if switched from timeline to paragraph it removes the times"). ---
# In between, a script is a list of parts in the order they happen:
#   ("time", "00:00-00:05"), ("scene", text), ("act", text), ("sound", text),
#   ("say", who, how the voice sounds, the words)

_TIME_LINE = re.compile(r"^\[?(\d{1,3}:\d{2})\s*[-\u2013\u2014]\s*(\d{1,3}:\d{2})\]?\s*:?\s*(.*)$")
_VOICE = re.compile(r"^(voice\s+\w+)\s*(?:\[([^\]]*)\]|\(([^)]*)\))?\s*:\s*(.*)$", re.I)
_QUOTED = re.compile(r"^[\"\u201c]([^\"\u201c\u201d]*)[\"\u201d]\s*(.*)$")
_SAID = re.compile(r"(?<!\S)(Voice \w+|The [\w'-]+(?: [\w'-]+){0,2}?)(?: \(([^()]*)\))? says, \"([^\"]*)\"")
_CUE = re.compile(r"^([A-Z][A-Z0-9 .'-]*?)\s*(?:\(([^()]*)\))?$")
# A timeline doesn't say whether it is indoors, so nothing is made up.
_ANY_PLACE = "INT./EXT. SCENE"


def _sentence(text):
    text = " ".join(text.split())
    return text if not text or re.search(r"[.!?:,;\u2026][\"'\u201d)]*$", text) else text + "."


def _from_timeline(text):
    parts, timed = [], False
    for line in filter(None, (raw.strip() for raw in text.split("\n"))):
        scene = re.match(r"^\[?scene setup\]?\s*:?\s*(.*)$", line, re.I)
        time = _TIME_LINE.match(line)
        if scene and not timed:
            parts.append(("scene", scene[1]))
        elif re.match(r"^\[?timeline[^\]:]*\]?\s*:?\s*$", line, re.I):
            continue
        elif time:
            timed = True
            parts += [("time", f"{time[1]}-{time[2]}"), ("act", time[3])]
        elif not timed:
            parts.append(("scene", re.sub(r"^\[[^\]]{2,40}\]\s*:\s*", "", line)))
        else:
            item = re.sub(r"^[-*\u2022]\s*", "", line)
            audio = re.match(r"^audio\s*:\s*(.*)$", item, re.I)
            if not audio:
                parts.append(("act", re.sub(r"^(?:video|\[[^\]]{2,40}\])\s*:\s*", "", item, flags=re.I)))
                continue
            voice = _VOICE.match(audio[1])
            if not voice:
                # "No speech." only fills the line a beat has to have.
                parts.append(("sound", re.sub(r"^no speech\b[.,;:]?\s*", "", audio[1], flags=re.I)))
                continue
            quoted = _QUOTED.match(voice[4])
            words, rest = (quoted[1], quoted[2]) if quoted else (re.sub(r"[\"\u201c\u201d]", "'", voice[4]), "")
            parts += [("say", voice[1], voice[2] or voice[3] or "", words), ("sound", rest)]
    return parts


def _from_paragraph(text):
    parts, at = [], 0
    text = " ".join(text.split())
    for said in _SAID.finditer(text):
        who = said[1]
        # "The cat (low voice) says" is a speaker; "The cat says" may be prose.
        if who.startswith("The ") and said[2] is None:
            continue
        parts += [("act", text[at:said.start()].strip()),
                  ("say", who if who.startswith("Voice ") else who[4:], said[2] or "", said[3])]
        at = said.end()
    return parts + [("act", text[at:].strip())]


def _from_screenplay(text):
    parts, lines, i = [], [line.strip() for line in text.split("\n")], 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if _HEADING.match(line):
            if line != _ANY_PLACE:
                place = re.sub(r"^[*# ]*(INT\.?/EXT|I/E|INT|EXT)[. ]*", "", line)
                where = {"INT": "Interior, ", "EXT": "Exterior, "}.get(re.match(r"[*# ]*(INT\.?/EXT|I/E|INT|EXT)", line)[1], "")
                place = where + ", ".join(p.strip() for p in place.split(" - ")).lower()
                parts.append(("act", _sentence(place[:1].upper() + place[1:])))
            continue
        cue = _CUE.match(line)
        after = next((j for j in range(i, len(lines)) if lines[j]), None)
        if cue and after is not None:
            how = cue[2] or ""
            aside = re.match(r"^\(([^()]*)\)$", lines[after])
            if aside and not how:
                how, after = aside[1], after + 1
            quoted = _QUOTED.match(lines[after]) if after < len(lines) else None
            if quoted:
                parts += [("say", cue[1].strip().capitalize() if not cue[1].startswith("VOICE ")
                           else "Voice " + cue[1][6:].strip(), how, quoted[1]), ("act", quoted[2])]
                i = after + 1
                continue
        parts.append(("act", line))
    return parts


def _to_timeline(parts, seconds):
    out = ["[Timeline & Audio Sync]:", f"00:00-{seconds // 60:02d}:{seconds % 60:02d}:"]
    letters = {}
    for part in parts:
        if part[0] == "say":
            who, how = part[1], part[2]
            if not who.lower().startswith("voice "):
                how = ", ".join(filter(None, (who.lower(), how)))
            if who not in letters:
                free = (c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if f"Voice {c}" not in letters.values())
                letters[who] = who if who.startswith("Voice ") else f"Voice {next(free)}"
            out.append(f"- Audio: {letters[who]}{f' [{how}]' if how else ''}: \"{part[3]}\"")
        else:
            out.append(f"- {'Audio' if part[0] == 'sound' else 'Video'}: {part[1]}")
    return "\n".join(out)


def _to_paragraph(parts):
    out = []
    for part in parts:
        if part[0] == "say":
            who = part[1] if part[1].startswith("Voice ") else f"The {part[1].lower()}"
            out.append(f"{who} ({part[2]}) says, \"{part[3]}\"" if part[2] else f"{who} says, \"{part[3]}\"")
        else:
            out.append(_sentence(part[1][:1].upper() + part[1][1:]))
    return " ".join(out)


def _to_screenplay(parts):
    out, run = [_ANY_PLACE], []
    for part in parts + [("end",)]:
        if part[0] in ("act", "sound"):
            run.append(_sentence(part[1][:1].upper() + part[1][1:]))
            continue
        if run:
            out.append(" ".join(run))
            run = []
        if part[0] == "scene":
            out.append(_sentence(part[1]))
        elif part[0] == "say":
            out.append(f"{part[1].upper()}{f' ({part[2]})' if part[2] else ''}\n\"{part[3]}\"")
    return "\n\n".join(out)


def convert(text, kind, seconds):
    """text in another format: the same words, only laid out differently. The
    times go when the new format has none. A script without times becomes one
    step over the whole length."""
    now = of_text(text)
    if clean(kind) == now or not text.strip():
        return text
    parts = {"timeline": _from_timeline, "paragraph": _from_paragraph, "screenplay": _from_screenplay}[now](text)
    parts = [p for p in parts if p[0] == "say" or p[1].strip()]
    if kind == "timeline":
        return _to_timeline(parts, seconds)
    out = _to_paragraph([p for p in parts if p[0] != "time"]) if kind == "paragraph" else _to_screenplay(parts)
    if of_text(out) != kind:
        raise ValueError("This script has a time or a label inside its text, so it can't be changed to this format. "
                         "Take that out first.")
    return out


def belongs(source, text, seconds):
    """Whether text is still what source turns into: nobody edited it since."""
    try:
        return bool(source) and of_text(source) != of_text(text) and \
            convert(source, of_text(text), seconds).strip() == (text or "").strip()
    except ValueError:
        return False


def switch(text, kind, source, seconds):
    """(text in kind, the script it was made from). Going back gives that
    script again, times and all, for as long as text wasn't edited."""
    base = source if belongs(source, text, seconds) else text
    out = convert(base, kind, seconds)
    return out, "" if out == base else base
