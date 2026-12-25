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
