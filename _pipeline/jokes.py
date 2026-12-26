"""How a funny video gets its joke (v1.25.0).

Asked for a whole funny script at once, a model writes the first joke that
comes to mind: an animal, person or thing talking in the jargon of a job.
A small local model does it nearly every time, and more rules in the same
prompt don't cure it. So the joke is made first, in two small requests that
a small model can manage: several different jokes, then the choice of one.
The script is then written around that joke.

What is funny on a channel stays its Creative tab's business. This file only
holds the way of working, the same for every project that wants jokes. It
only builds and reads text; dream_step.py makes the calls.
"""

IDEA_COUNT = 6
FUNNY_GENRES = ("comedy", "comic", "satire", "parody", "humor", "humour", "funny")

# The shapes a joke can take. Each idea is asked for in another one, because
# six ideas asked for together otherwise come back as one idea in six coats.
# A small model needs the example to see what is meant; the examples are
# about people at home, so that no channel's own subject is suggested.
SHAPES = (
    ("denial", "the speaker explains away something we can plainly see",
     "A chair breaks under a man. He stays sitting in the pieces. \"I like it low.\""),
    ("mix-up", "the speaker has understood the whole situation wrongly, and is happy about it",
     "A window cleaner wipes a window. The woman inside waves back at him. \"Such friendly people here.\""),
    ("backfire", "the speaker gets exactly what they wanted, and it is worse",
     "A boy pours his soup into the plant pot. His mother sees the empty bowl and fills it again. \"I wasn't that hungry.\""),
    ("late reveal", "one new thing comes into view and changes what everything before it meant",
     "A father tiptoes out of the nursery and closes the door without a sound. The baby is sitting behind him in the hall. "
     "\"How long have you been there?\""),
    ("wrong size", "a huge effort for a tiny thing, or a shrug at a huge one",
     "Four sweating men carry a matchbox up the stairs. \"Mind the walls.\""),
    ("turned tables", "it was the other one who was in charge the whole time",
     "A mother puts her little girl to bed and falls asleep on the pillow. The girl pulls the blanket over her and "
     "turns off the lamp. \"Works every time.\""),
)

METHOD = (
    "- One joke for the whole video. Everything before the last line prepares it.\n"
    "- The joke is the gap between what is said and what we see. The viewer spots it; nobody points it out.\n"
    "- Everyone talks the way people talk at home, to someone who is there. Never the jargon of a job, a report, "
    "an advert or a news reader.\n"
    "- Each line answers something that just happened in the picture and names only what can be seen.\n"
    "- The last line is short and comes as a surprise, yet the pictures before it made it possible. Its "
    "funniest word comes last. After it nobody explains, sums up or boasts.\n"
    "- At least one beat has no words, so the picture can do its work."
)


def wanted(choice, genre):
    """Whether this project's scripts start from a joke: its own choice, or
    without one whether its genre is a funny one."""
    if choice is not None:
        return bool(choice)
    genre = (genre or "").lower()
    return any(word in genre for word in FUNNY_GENRES)


def shape_names():
    return [name for name, _, _ in SHAPES]


def ideas_task(off=()):
    """off: the names of the shapes this project doesn't want (Creative tab)."""
    used = [s for s in SHAPES if s[0] not in off] or list(SHAPES)
    shapes = "\n".join(f"{i}. {name}: {what}. Example: {example}" for i, (name, what, example) in enumerate(used, 1))
    spread = "one in each of these shapes" if len(used) == IDEA_COUNT else \
        "in these shapes" if len(used) > 1 else "all in this shape, each with another turn"
    return (
        "Don't write the script yet. Think of the joke this one video is built on. The idea, title or "
        "direction in the context says what the video is about; keep to it. If human_direction asks for a joke or "
        "a line, every joke here uses it. A last line that comes from anywhere else is only a start: at most one "
        "joke ends on it, and every other joke has its own last line.\n"
        f"Write {IDEA_COUNT} different jokes for it, {spread}. The examples only show the "
        f"shape: use none of their people, things or words.\n{shapes}\n\n"
        "For each joke, fill in:\n"
        "- shape: its name from the list\n"
        "- we_see: what happens, in order, in at most 40 plain words. Only things a camera can film, and each "
        "with its cause. Nothing appears or changes without a reason.\n"
        "- last_line: the words spoken at the end, at most 9. Said as people talk at home: no jargon, no pun, "
        "no comment on how funny or strange it is.\n"
        "- truth: what the viewer realises at that moment, in a few words"
    )


IDEAS_SCHEMA = {"jokes": [{"shape": "string", "we_see": "string", "last_line": "string", "truth": "string"}]}


def without_repeats(ideas, direction=""):
    """One joke per last line: six with the same one leave nothing to choose
    from (#150, December 2026). A line the person asked for may come back."""
    def plain(text):
        return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())
    asked, seen, kept = plain(direction or ""), set(), []
    for idea in ideas:
        line = plain(idea["last_line"])
        if line not in seen or (line and line in asked):
            kept.append(idea)
        seen.add(line)
    return kept


def read_ideas(answer):
    """The usable jokes in the model's answer: each needs something to see
    and a last line. An empty list when it didn't answer the question."""
    found = answer.get("jokes") if isinstance(answer, dict) else answer
    ideas = []
    for joke in found if isinstance(found, list) else []:
        if not isinstance(joke, dict):
            continue
        idea = {k: " ".join(str(joke.get(k) or "").split()) for k in IDEAS_SCHEMA["jokes"][0]}
        if idea["we_see"] and idea["last_line"]:
            ideas.append(idea)
    return ideas


MARKS = ("clear", "caused", "surprise", "natural")


def pick_prompt(ideas):
    """The choice, asked for on its own: judging is a different job from
    inventing, and a model that does both at once keeps its first idea. It
    marks every joke on plain questions and the sum decides, because a small
    model asked for "the best one" goes for the most fanciful."""
    listed = "\n\n".join(
        f"{i}. We see: {j['we_see']}\n   Last line: \"{j['last_line']}\"" for i, j in enumerate(ideas, 1))
    return (
        "You are the hard-to-please audience of a short funny video. Here are some jokes for it:\n\n"
        f"{listed}\n\n"
        "Give each joke four marks from 0 (no) to 3 (very much). Be strict; most marks are 1.\n"
        "- clear: you get it at once from the picture and the last line alone\n"
        "- caused: everything we see has a cause we also see\n"
        "- surprise: you did not expect that line there, and it still fits what we saw\n"
        "- natural: a person at home would say that line in exactly those words\n\n"
        "Reply with ONLY this JSON object, with every joke in it: "
        "{\"marks\": [{\"joke\": 1, \"clear\": 0, \"caused\": 0, \"surprise\": 0, \"natural\": 0}]}"
    )


def read_pick(answer, ideas):
    """The best marked joke. None when the answer marks none of them.
    Surprise counts double, because plain marks took a tidy joke without a
    turn over two better ones (#150, December 2026). One nobody gets at all
    only wins when there is no other. The marks are kept with each joke, for
    the log."""
    best = None
    marks = answer.get("marks") if isinstance(answer, dict) else None
    for row in marks if isinstance(marks, list) else []:
        try:
            n, given = int(row["joke"]), {k: min(3, max(0, int(row.get(k) or 0))) for k in MARKS}
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
        if not 1 <= n <= len(ideas):
            continue
        ideas[n - 1]["marks"] = ", ".join(f"{k} {given[k]}" for k in MARKS)
        rank = (given["clear"] > 0, sum(given.values()) + given["surprise"], given["surprise"], -n)
        if best is None or rank > best[0]:
            best = (rank, ideas[n - 1])
    return best and best[1]


def script_note():
    """What the script request says about the chosen joke."""
    return (
        "Build the script on joke in the context: we_see is what happens, last_line is the last thing "
        "said. Keep last_line as it is, unless this project's rules forbid a word in it. Give away nothing "
        "of truth before that line."
    )
