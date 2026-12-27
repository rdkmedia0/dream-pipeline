"""
Finds where a ComfyUI template takes its script, pictures, size, length and
seed, so that any template can make this tool's videos (F59).

Works on the API format (comfy_catalog.convert) and the node types ComfyUI
declares, by following the links. No template and no model is named here:
what can't be found is said, and the human picks the text or tries another.
"""
import re

import comfy_catalog as cc

LENGTHS = {"length", "num_frames", "frames", "frames_number", "frame_count", "video_length", "video_frames",
           "duration", "duration_seconds", "seconds", "video_duration"}
RATES = {"fps", "frame_rate", "framerate"}
RATIOS = {"aspect_ratio", "ratio"}
NUMBERS = {"INT", "FLOAT"}
MAKES = {"LATENT", "VIDEO", "IMAGE", "CONDITIONING"}
ROLE_WORDS = (("last", ("last", "end")), ("middle", ("middle", "mid")), ("first", ("first", "start")))


def _last(name):
    return name.rsplit(".", 1)[-1].lower()


class _View:
    """A prompt with its types, and who uses what."""

    def __init__(self, prompt, types):
        self.prompt, self.types = prompt, types
        self.users = {}
        for node_id, node in prompt.items():
            for field, value in node["inputs"].items():
                if self.link(value):
                    self.users.setdefault(str(value[0]), []).append((node_id, field, value[1]))

    def link(self, value):
        return cc._is_link(value, self.prompt)

    def info(self, node_id):
        return self.types[self.prompt[node_id]["class_type"]]

    def specs(self, node_id):
        return cc._flat(cc._fields(self.info(node_id)), self.prompt[node_id]["inputs"])

    def title(self, node_id):
        return self.prompt[node_id]["_meta"]["title"]

    def makes(self, node_id):
        return {o for o in self.info(node_id).get("output") or [] if isinstance(o, str)}


# --- Choices that are fixed in the template ---------------------------------

def _switches(view):
    return [i for i, n in view.prompt.items() if {"switch", "on_true", "on_false"} <= set(n["inputs"])]


def _distance(view, value, target, seen=frozenset()):
    """Steps from an input back to a node, or None."""
    if not view.link(value):
        return None
    node_id = str(value[0])
    if node_id == target:
        return 0
    if node_id in seen:
        return None
    ways = [_distance(view, v, target, seen | {node_id}) for v in view.prompt[node_id]["inputs"].values()]
    ways = [w for w in ways if w is not None]
    return min(ways) + 1 if ways else None


def _fold(prompt, types, script=None):
    """Takes switches out, as ComfyUI would only run the side they point to.
    Where the script can go straight on or through a step that rewrites it,
    it goes straight on: this tool's scripts are used word for word."""
    while True:
        view = _View(prompt, types)
        for node_id in _switches(view):
            inputs = prompt[node_id]["inputs"]
            side = cc.constant(prompt, inputs["switch"])
            sources = [str(inputs[k][0]) for k in ("on_true", "on_false") if view.link(inputs[k])]
            if not script and any("STRING" in view.makes(s) for s in sources):
                continue        # settled once it is known which text is the script
            if script:
                yes, no = (_distance(view, inputs[k], script) for k in ("on_true", "on_false"))
                if yes is not None and no is not None and yes != no:
                    side = yes < no
            if side is None:
                continue
            value = inputs["on_true" if side else "on_false"]
            for user, field, _ in view.users.get(node_id, []):
                prompt[user]["inputs"][field] = value
            del prompt[node_id]
            break
        else:
            return _used(prompt, types)


def _makes_video(view, node_id):
    kind = view.prompt[node_id]["class_type"].lower()
    return "video" in kind or any(cc._kind_of(s) == "VIDEO" for s in view.specs(node_id).values())


def _used(prompt, types):
    """What the video needs. Steps that only show something are left out."""
    view, keep = _View(prompt, types), set()
    outputs = [i for i in prompt if view.info(i).get("output_node")]
    todo = [i for i in outputs if _makes_video(view, i)] or outputs
    while todo:
        node_id = todo.pop()
        if node_id not in keep:
            keep.add(node_id)
            todo += [str(v[0]) for v in prompt[node_id]["inputs"].values() if cc._is_link(v, prompt)]
    return {i: n for i, n in prompt.items() if i in keep}


# --- The script -------------------------------------------------------------

def _writes(view, node_id):
    """A step that writes text of its own from what it is given."""
    return "STRING" in view.makes(node_id) and any(
        _last(f) in ("max_length", "max_tokens", "max_new_tokens") for f in view.prompt[node_id]["inputs"])


def _roles(view, node_id, through=False):
    """The names of the inputs a node's value ends up in, up to the step
    that makes the picture. through: also past a step that writes text."""
    names, todo, seen = set(), [node_id], set()
    while todo:
        current = todo.pop()
        for user, field, _ in view.users.get(current, []):
            if (user, field) in seen:
                continue
            seen.add((user, field))
            if _writes(view, user) and not through:
                continue
            names.add(_last(field))
            if _last(field) not in ("positive", "negative") and all(
                    o in ("STRING", "CONDITIONING", "*") or o.startswith("COMFY_MATCHTYPE") for o in view.makes(user)):
                todo.append(user)
    return names


def _texts(view):
    """Every text typed into the template that could be the script, each
    with whether it is what to avoid."""
    out = []
    for node_id, node in view.prompt.items():
        for field, spec in view.specs(node_id).items():
            value = node["inputs"].get(field)
            if cc._kind_of(spec) != "STRING" or not isinstance(value, str) or view.link(value):
                continue
            name, own_text = _last(field), bool(cc._options(spec).get("multiline"))
            holder = set(node["inputs"]) == {"value"} and view.makes(node_id) == {"STRING"}
            if not own_text and not holder and name not in ("prompt", "text"):
                continue
            if any(w in name for w in ("system", "expression", "regex", "pattern", "delimiter")) or cc._is_file(value):
                continue
            roles = _roles(view, node_id)
            # Instructions for a step that rewrites the script look like one.
            direct = bool(roles) or not view.makes(node_id) <= {"STRING"}
            roles = roles or _roles(view, node_id, through=True)
            label = f"{view.title(node_id)} {name}".lower()
            avoid = "negative" in label or "negative" in roles and "positive" not in roles \
                or any(r.startswith("negative") for r in roles) and "positive" not in roles and "prompt" not in roles
            strong = ("positive" in roles) + ("prompt" in label) + (name == "prompt" or "prompt" in roles)
            out.append({"node": node_id, "field": field, "title": view.title(node_id), "text": value,
                        "avoid": bool(avoid), "strong": strong, "direct": direct})
    return out


def _pick(texts):
    texts = [t for t in texts if t["direct"]] or texts
    if len(texts) == 1:
        return texts[0]
    best = max((t["strong"] for t in texts), default=0)
    top = [t for t in texts if t["strong"] == best]
    return top[0] if len(top) == 1 and best else None


# --- Numbers ----------------------------------------------------------------

def _knobs(view, node_id, field, seen=None):
    """The places where a number is set, followed back through nodes that
    only calculate. "picture" when it is read from a picture. Where another
    kind of node works it out (from a list of shapes), the number is set
    where that comes in, and the node is no longer used."""
    seen = set() if seen is None else seen
    value = view.prompt[node_id]["inputs"].get(field)
    if (node_id, field) in seen or value is None:
        return []
    seen.add((node_id, field))
    if not view.link(value):
        return [(node_id, field)] if isinstance(value, (int, float)) and not isinstance(value, bool) else []
    source = str(value[0])
    specs = view.specs(source)
    kinds = {cc._kind_of(s) if isinstance(cc._kind_of(s), str) else "COMBO" for k, s in specs.items()
             if k in view.prompt[source]["inputs"]}
    if kinds & {"IMAGE", "VIDEO", "LATENT", "MASK"}:
        return ["picture"]
    if "COMBO" in kinds:
        return [(node_id, field)]
    out = []
    for name, inner in view.prompt[source]["inputs"].items():
        kind = cc._kind_of(specs.get(name))
        number = isinstance(inner, (int, float)) and not isinstance(inner, bool)
        if view.link(inner) or number or kind in NUMBERS:
            out += [k for k in _knobs(view, source, name, seen) if k not in out]
    return out


def _limits(view, node_id, field):
    spec = view.specs(node_id).get(field) or []
    options, choices = cc._options(spec) if spec else {}, cc._choices(spec) if spec else []
    out = {"node": node_id, "field": field, "whole": cc._kind_of(spec) != "FLOAT"}
    if choices:
        out["choices"] = choices
    else:
        out.update({k: options[k] for k in ("min", "max", "step") if isinstance(options.get(k), (int, float))
                    and abs(options[k]) < 10 ** 12})      # a plain number's limit is no limit
    return out


def _named(view, names, makers=True):
    return [(i, f) for i, n in view.prompt.items() for f in n["inputs"]
            if _last(f) in names and (not makers or view.makes(i) & MAKES)]


def _size(view, notes):
    found = {}
    for name in ("width", "height"):
        knobs = []
        for node_id, field in _named(view, {name}, makers=False):
            # A step that resizes a picture counts too: the video follows it.
            if not any(o in MAKES or o.startswith("COMFY_MATCHTYPE") for o in view.makes(node_id)):
                continue
            knobs += [k for k in _knobs(view, node_id, field) if k not in knobs]
        found[name] = knobs
    size = {name: [_limits(view, *k) for k in knobs if k != "picture"] for name, knobs in found.items()}
    if not all(size.values()):
        if "picture" in found["width"] + found["height"]:
            notes.append("The video takes the shape of the picture.")
        return {}
    return size


def _length(view, notes):
    rates = []
    for node_id, field in _named(view, RATES, makers=False):
        rates += [k for k in _knobs(view, node_id, field) if k != "picture" and k not in rates]
    fps = next((view.prompt[n]["inputs"][f] for n, f in rates
                if isinstance(view.prompt[n]["inputs"][f], (int, float))), None)
    out = []
    for node_id, field in _named(view, LENGTHS):
        if view.makes(node_id) <= {"IMAGE"} and not view.info(node_id).get("api_node"):
            continue
        knobs = [k for k in _knobs(view, node_id, field) if k != "picture" and k not in rates]
        spec = view.specs(node_id).get(field)
        if not knobs and spec and cc._choices(spec):        # "5", "10": a list to choose from
            knobs = [(node_id, field)]
        # Calculated from several numbers: the one called a length, else unknown.
        if len(knobs) > 1:
            knobs = [k for k in knobs if any(w in f"{view.title(k[0])} {k[1]}".lower() for w in ("duration", "second", "length", "frames"))]
        # A slider can keep the same number twice, whole and with a fraction,
        # beside the switch between the two: both are set.
        if len(knobs) > 1 and len({n for n, _ in knobs}) == 1:
            values = [view.prompt[n]["inputs"][f] for n, f in knobs]
            same = {v for v in values if v and values.count(v) > 1}
            knobs = [k for k, v in zip(knobs, values) if v in same] if len(same) == 1 else []
        elif len(knobs) != 1:
            continue
        for knob in knobs:
            label = f"{view.title(knob[0])} {_last(knob[1])}".lower()
            own = view.prompt[knob[0]]["inputs"][knob[1]]
            seconds = "duration" in label or "second" in label or _last(field) in ("duration", "seconds", "duration_seconds") \
                or (knob != (node_id, field) and isinstance(own, (int, float)) and own <= 60)
            if "frame" in _last(knob[1]):
                seconds = False
            entry = {**_limits(view, *knob), "unit": "seconds" if seconds else "frames"}
            if not seconds:
                # The model's own steps (8n+1) are declared where the number is used.
                entry.update({k: v for k, v in _limits(view, node_id, field).items() if k in ("min", "max", "step")})
                entry["fps"] = fps or 24
            if entry not in out:
                out.append(entry)
    return out


def longest(wiring):
    """The most seconds a template can make, or None when it sets no limit."""
    most = []
    for knob in wiring.get("lengths") or []:
        top = max((_number(c) for c in knob["choices"] if _number(c) is not None), default=None) \
            if knob.get("choices") else knob.get("max")
        if top is not None:
            most.append(top if knob["unit"] == "seconds" else top / knob["fps"])
    return min(most) if most else None


# --- Everything together ----------------------------------------------------

def _pictures(view, notes):
    loads = []
    for node_id in view.prompt:
        for field, spec in view.specs(node_id).items():
            options = cc._options(spec) if isinstance(spec, (list, tuple)) else {}
            if options.get("video_upload") or options.get("audio_upload") or options.get("file_upload"):
                what = "a sound" if options.get("audio_upload") else "a video"
                raise cc.ComfyError(f"It works from {what}, which this tool doesn't have.")
            if options.get("image_upload") and view.makes(node_id) & {"IMAGE"}:
                loads.append((node_id, field))
    clip = next((v for n in view.prompt.values() for v in n["inputs"].values() if cc.is_clip(v)), None)
    if clip:
        raise cc.ComfyError(f"It works from a video or sound ({clip}), which this tool doesn't have.")
    if len(loads) > 3:
        raise cc.ComfyError(f"It takes {len(loads)} pictures. This tool has up to 3.")
    if not loads:
        return loads, None
    roles, shown = {}, []
    for node_id, field in loads:
        near = {view.title(node_id).lower()} | {_last(f) for _, f, _ in view.users.get(node_id, [])}
        words = set(re.findall(r"[a-z]+", " ".join(near)))
        role = next((r for r, names in ROLE_WORDS if words & set(names)), None)
        if role and role not in roles:
            roles[role] = (node_id, field)
            continue
        # The whole name of the input, and of the node it goes to: a list of
        # reference pictures calls each one only "image_1".
        for user, f, _ in view.users.get(node_id, []):
            words |= set(re.findall(r"[a-z]+", f.lower()))
            words |= {w.lower() for w in re.findall(r"[A-Z][a-z]+", view.prompt[user]["class_type"])}
        if words & {"reference", "ref", "references", "refs", "subject", "subjects", "character", "characters"}:
            shown.append(node_id)
    if shown:
        raise cc.ComfyError("It uses reference pictures: who or what appears, not when. This tool can't send those yet.")
    if len(loads) == 1:
        return loads, None
    if len(roles) == len(loads) and "middle" not in roles or set(roles) == {"first", "middle", "last"}:
        return loads, roles
    order = ("first", "last") if len(loads) == 2 else ("first", "middle", "last")
    numbered = _numbered(view, loads)
    if numbered:
        return loads, dict(zip(order, numbered))
    notes.append("It doesn't say which picture is which. They are used in its own order: check the first video.")
    return loads, dict(zip(order, loads))


def _numbered(view, loads):
    """The pictures in the order of the numbers they have: at the step that
    places them in the video ("image_1" with "index_1"), else in their own
    titles ("Load Image1"). None when they don't all have one."""
    placed = {}
    for load in loads:
        for user, field in _places(view, load[0]):
            number = re.search(r"(\d+)$", field)
            if number:
                at = view.prompt[user]["inputs"].get(_beside(field, "index"))
                placed.setdefault(user, {}).setdefault(load, (int(number[1]), at))
    for found in placed.values():
        if len(found) == len(loads):
            # Its place in the video says more than its number, where it is set.
            if all(isinstance(at, int) for _, at in found.values()):
                return sorted(loads, key=lambda k: (found[k][1] < 0, found[k][1], found[k][0]))
            return sorted(loads, key=lambda k: found[k][0])
    titles = [re.findall(r"\d+", view.title(node_id)) for node_id, _ in loads]
    if all(len(t) == 1 for t in titles) and len({t[0] for t in titles}) == len(loads):
        return [load for _, load in sorted(zip((int(t[0]) for t in titles), loads))]
    return None


def fit(prompt, types, script=None):
    """(prompt, result): the prompt with its switches settled, and how to
    fill it in. result: kind (t2v, i2v or fml), wiring, notes for the human,
    and texts to choose from when it isn't clear which is the script; wiring
    is None then. script is that choice, as "node|field"."""
    prompt = _fold(_used(cc.copy_prompt(prompt), types), types)
    view, notes = _View(prompt, types), []
    if not any(view.makes(i) & {"VIDEO"} or "video" in n["class_type"].lower() or "video" in " ".join(n["inputs"]).lower()
               for i, n in prompt.items()):
        raise cc.ComfyError("It doesn't make a video.")
    loads, roles = _pictures(view, notes)
    texts = _texts(view)
    wanted = [t for t in texts if not t["avoid"]]
    chosen = next((t for t in texts if f"{t['node']}|{t['field']}" == script), None) if script else _pick(wanted)
    kind = {0: "t2v", 1: "i2v"}.get(len(loads), "fml")
    if not wanted:
        raise cc.ComfyError("It takes no script.")
    if chosen is None:
        return prompt, {"kind": kind, "wiring": None, "notes": notes, "texts": [
            {"id": f"{t['node']}|{t['field']}", "title": t["title"], "text": t["text"][:160]} for t in wanted]}

    prompt = _fold(prompt, types, chosen["node"])
    view = _View(prompt, types)
    if any(_rewrites(view, i, chosen["node"]) for i in prompt):
        notes.append("It rewrites the script before using it.")
    avoid = [t for t in texts if t["avoid"] and t is not chosen and t["node"] in prompt]
    wiring = {"positive": chosen["node"], "positive_field": chosen["field"],
              "negative": avoid[0]["node"] if len(avoid) == 1 else None,
              "negative_field": avoid[0]["field"] if len(avoid) == 1 else None,
              "seeds": [], "seed_fields": {}, "fit": True}
    for node_id, node in prompt.items():
        for field, value in node["inputs"].items():
            if _last(field) in cc.SEED_FIELDS and isinstance(value, int) and not isinstance(value, bool) \
                    and node_id not in wiring["seed_fields"]:
                wiring["seeds"].append(node_id)
                wiring["seed_fields"][node_id] = {**_limits(view, node_id, field)}
    if roles:
        wiring["image_nodes"] = {role: n for role, (n, _) in roles.items()}
        wiring["image_field"] = loads[0][1]
        wiring["strengths"] = _strengths(view, {r: at for r, at in roles.items() if at[0] in prompt})
    elif loads:
        wiring["image_node"], wiring["image_field"] = loads[0]
    wiring["size"] = _size(view, notes)
    wiring["ratios"] = [_limits(view, i, f) for i, f in _named(view, RATIOS, makers=False)
                        if cc._choices(view.specs(i).get(f) or [])]
    if not wiring["size"] and not wiring["ratios"] and not loads:
        notes.append("Its size can't be set from here.")
    wiring["lengths"] = _length(view, notes)
    if not wiring["lengths"]:
        notes.append("Its length can't be set from here.")
    wiring.update(controls=controls(prompt, types, wiring), controls_version=CONTROLS_VERSION)
    return prompt, {"kind": kind, "wiring": wiring, "notes": notes, "texts": []}


def _rewrites(view, node_id, script):
    return _writes(view, node_id) and any(
        _distance(view, v, script) is not None for v in view.prompt[node_id]["inputs"].values())


def _beside(field, name):
    """"num_images.image_2" -> "num_images.strength_2"."""
    group, dot, last = field.rpartition(".")
    return group + dot + re.sub("image|frame", name, last)


def _places(view, load):
    """[(step, input)] where a loaded picture goes into the video with a
    strength beside it, also after steps that resize it."""
    todo, seen, out = [load], set(), []
    while todo:
        current = todo.pop()
        made = view.info(current).get("output") or []
        for user, field, slot in view.users.get(current, []):
            # Only the picture itself, not the size a step also gives.
            if (user, field) in seen or slot >= len(made) or made[slot] in NUMBERS:
                continue
            seen.add((user, field))
            if cc.constant(view.prompt, view.prompt[user]["inputs"].get("bypass")):
                continue        # a step that is switched off: its strength does nothing
            beside = _beside(field, "strength")
            if beside != field and beside in view.prompt[user]["inputs"]:
                out.append((user, field))
            elif "IMAGE" in view.makes(user) or any(o.startswith("COMFY_MATCHTYPE") for o in view.makes(user)):
                todo.append(user)
    return out


def _strengths(view, loads):
    """{role: where its strength is set}: a step that places a picture in
    the video often takes a strength beside it ("image_2", "strength_2")."""
    out = {}
    for role, (load, _) in loads.items():
        found = []
        for user, field in _places(view, load):
            found += [k for k in _knobs(view, user, _beside(field, "strength")) if k != "picture" and k not in found]
        if len(found) == 1:
            out[role] = _limits(view, *found[0])
            out[role].pop("step", None)      # the page's arrows only: 0.25 is fine
    # One number for two pictures can't be set for each.
    places = [(k["node"], k["field"]) for k in out.values()]
    return out if len(set(places)) == len(places) else {}


# --- Settings worth changing from here (F63) --------------------------------
#
# A workflow has a hundred values and most only break it. These are the ones
# people change, by the names ComfyUI's steps give them, so they are found in
# any workflow. What has none of them simply offers none.

SETTINGS = {
    "temporal_size": ("memory", "Frames at a time"), "temporal_overlap": ("memory", "Frames shared with the next"),
    "tile_size": ("memory", "Tile size"), "overlap": ("memory", "Tile overlap"),
    "unet_name": ("model", "Model file"), "ckpt_name": ("model", "Model file"),
    "steps": ("look", "Steps"), "cfg": ("look", "Guidance"), "guidance": ("look", "Guidance"),
    "video_cfg": ("look", "Guidance, video"), "audio_cfg": ("look", "Guidance, sound"),
    "sampler_name": ("look", "Sampler"), "scheduler": ("look", "Scheduler"), "shift": ("look", "Shift"),
    "img_compression": ("look", "Picture compression"), "crf": ("look", "File compression (CRF)"),
}
GROUPS = ("memory", "lora", "model", "look")
CONTROLS_VERSION = 4        # raise it when controls() changes: kept ones are then read again


def _run_order(view):
    """The steps in the order they run, so the first pass comes first."""
    done, out = set(), []

    def visit(node_id):
        if node_id in done:
            return
        done.add(node_id)
        for value in view.prompt[node_id]["inputs"].values():
            if view.link(value):
                visit(str(value[0]))
        out.append(node_id)
    for node_id in view.prompt:
        visit(node_id)
    return out


def _file_label(name):
    return re.split(r"[\\/]", str(name))[-1].rsplit(".", 1)[0]


def model_files(prompt):
    """The model files a workflow loads to make the video, without their
    folder and ending. The files around them (VAE, text encoder, LoRAs) have
    other names there, so they stay out."""
    out = []
    for node in prompt.values():
        for field, value in node["inputs"].items():
            if _last(field) in ("unet_name", "ckpt_name", "model") and isinstance(value, str) \
                    and value.lower().endswith((".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".sft")) and _file_label(value) not in out:
                out.append(_file_label(value))
    return out


def _used_places(wiring):
    """What this tool fills in itself: script, pictures, seeds, size, length, weights."""
    knobs = [k for v in (wiring.get("size") or {}).values() for k in v] + (wiring.get("ratios") or []) \
        + (wiring.get("lengths") or []) + list((wiring.get("strengths") or {}).values())
    return {(k["node"], k["field"]) for k in knobs} | {
        (i, k.get("field")) for i, k in (wiring.get("seed_fields") or {}).items()}


GUIDE = re.compile(r"num_guides\.image_(\d+)$")


def _guides(view, wiring):
    """{step: {role: number}}: the steps that place several numbered pictures
    in the video, and which picture has which number there."""
    out = {}
    for role, load in (wiring.get("image_nodes") or {}).items():
        for step, field in _places(view, load) if load in view.prompt else ():
            inputs, found = view.prompt[step]["inputs"], GUIDE.match(field)
            if found and "num_guides" in inputs and _beside(field, "frame_idx") in inputs:
                out.setdefault(step, {})[role] = int(found.group(1))
    return {step: roles for step, roles in out.items() if str(view.prompt[step]["inputs"]["num_guides"]) == str(len(roles))}


def _left_out(view, wiring):
    """Pictures a later pass doesn't get: [(step, role, the earlier step that
    has it, its number there, the number it would get, the picture)]. The
    later pass redraws the video, so without the picture it makes up whatever
    was too small to see in the first: a thin syringe came back as a thick
    tube, at any weight (Tale #192, 27 December 2026)."""
    order, guides, out = _run_order(view), _guides(view, wiring), []
    steps = [s for s in order if s in guides]
    for i, step in enumerate(steps):
        kind = view.prompt[step]["class_type"]
        before = [s for s in steps[:i] if view.prompt[s]["class_type"] == kind and _distance(view, [step, 0], s) is not None]
        for role, number in guides[before[-1]].items() if before else ():
            if role in guides[step]:
                continue
            def picture(s, n):
                return view.prompt[s]["inputs"][next(f for f in view.prompt[s]["inputs"] if (m := GUIDE.match(f)) and int(m.group(1)) == n)]

            def rough(link):
                return view.link(link) and "img_compression" in view.prompt[str(link[0])]["inputs"]
            image = picture(before[-1], number)
            # The first pass often gets its pictures roughened. Only then
            # here too, when this pass has the others that way.
            if rough(image) and not any(rough(picture(step, n)) for n in guides[step].values()):
                image = next(v for v in view.prompt[str(image[0])]["inputs"].values() if view.link(v))
            place = 1 + sum(guides[before[-1]].get(r, 99) < number for r in guides[step])
            out.append((step, role, before[-1], number, place, image))
    return out


def _add_guide(prompt, control):
    """One picture more for a step that places several: at the moment and
    with the weight it has in the earlier pass."""
    guide, step = control["guide"], prompt[control["node"]]["inputs"]
    source, count = prompt[guide["from"]]["inputs"], int(step["num_guides"])
    parts = ("image", "frame_idx", "strength")
    for n in range(count, guide["place"] - 1, -1):
        for part in parts:
            step[f"num_guides.{part}_{n + 1}"] = step[f"num_guides.{part}_{n}"]
    for part in parts:
        step[f"num_guides.{part}_{guide['place']}"] = guide["image"] if part == "image" else source[f"num_guides.{part}_{guide['number']}"]
    step["num_guides"] = str(count + 1) if isinstance(step["num_guides"], str) else count + 1


def controls(prompt, types, wiring):
    """The settings of a fitted workflow that are worth offering, each with
    where it is, its own value and its limits. "key" stays the same when the
    workflow is changed in ComfyUI, as its steps keep their numbers there."""
    view, used, out = _View(prompt, types), _used_places(wiring), []

    def add(group, label, step, field, knob=None, **more):
        node_id, name = knob or (step, field)
        if (node_id, name) in used:
            return
        used.add((node_id, name))
        value = prompt[node_id]["inputs"][name]
        limits = {**_limits(view, step, field), "node": node_id, "field": name}
        limits["whole"] = isinstance(value, int) and limits["whole"]
        out.append({"key": f"{node_id}|{name}", "group": group, "label": label, "step_of": step, "name": _last(field),
                    "value": value, **limits, **more})

    for step in _run_order(view):
        inputs, makes = prompt[step]["inputs"], view.makes(step)
        if cc.constant(prompt, inputs.get("bypass")) or makes and makes <= {"STRING"}:
            continue
        for field, value in inputs.items():
            row = isinstance(value, dict) and {"on", "lora", "strength"} <= set(value)
            strength = next((f for f in ("strength_model", "strength") if f in inputs), None) if _last(field) == "lora_name" else None
            if row and value["on"] and isinstance(value["lora"], str):
                out.append({"key": f"{step}|{field}|{value['lora']}", "group": "lora", "label": _file_label(value["lora"]),
                            "step_of": step, "name": "lora", "value": value["strength"], "node": step, "field": field,
                            "whole": False, "min": min(0, value["strength"]), "max": max(2, value["strength"])})
            elif strength and isinstance(value, str) and _is_number(inputs[strength]):
                out.append({"key": f"{step}|{strength}|{value}", "group": "lora", "label": _file_label(value), "step_of": step,
                            "name": "lora", "value": inputs[strength], "node": step, "field": strength, "whole": False,
                            "min": min(0, inputs[strength]), "max": max(2, inputs[strength])})
            name = _last(field)
            if name not in SETTINGS:
                continue
            group, label = SETTINGS[name]
            if group == "memory" and ("tile_size" not in inputs or "IMAGE" not in makes):
                continue        # only where the finished video is decoded
            choices = cc._choices(view.specs(step).get(field) or [])
            if isinstance(value, str) and choices:
                if group == "model":
                    # Another file of the same model, never another model.
                    choices = [c for c in choices if cc._model_key(c) == cc._model_key(value)]
                if value in choices and len(choices) > 1:
                    add(group, label, step, field, choices=choices)
            elif not isinstance(value, str) and not choices:
                knobs = _knobs(view, step, field)
                if len(knobs) == 1 and knobs[0] != "picture":
                    add(group, label, step, field, knobs[0])
    # How closely it follows a picture, where that isn't a weight already.
    pictures = wiring.get("image_nodes") or ({"": wiring["image_node"]} if wiring.get("image_node") else {})
    for role, load in pictures.items():
        for step, field in _places(view, load) if load in prompt and role not in (wiring.get("strengths") or {}) else ():
            beside = _beside(field, "strength")
            knobs = _knobs(view, step, beside)
            if len(knobs) == 1 and knobs[0] != "picture":
                add("look", f"{role} picture weight".strip().capitalize(), step, beside, knobs[0])
    for step, role, earlier, number, place, image in _left_out(view, wiring):
        out.append({"key": f"{step}|guide|{role}", "group": "look", "label": f"{role.capitalize()} picture in second pass",
                    "step_of": step, "name": "guide", "value": "Off", "choices": ["Off", "On"], "whole": False, "node": step,
                    "field": "num_guides", "guide": {"from": earlier, "number": number, "place": place, "image": image}})
    order = {step: i for i, step in enumerate(_run_order(view))}
    out.sort(key=lambda c: (GROUPS.index(c["group"]), order[c["step_of"]] if c["group"] == "memory" else 0))
    # Every picture goes through the same compression: one setting for all.
    first = next((c for c in out if c["name"] == "img_compression"), None)
    same = [c for c in out if c["name"] == "img_compression" and c["value"] == first["value"]] if first else []
    if len(same) > 1:
        first["also"] = [[c["node"], c["field"]] for c in same[1:]]
        out = [c for c in out if c not in same[1:]]
    names = [c["label"] for c in out]
    for i, c in enumerate(out):
        if names.count(c["label"]) > 1:
            c["label"] += f" {names[:i + 1].count(names[i])}"
    return out


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def clean_setting(control, value):
    """A typed value as this setting takes it. ValueError says what it takes."""
    if control.get("choices"):
        if value not in control["choices"]:
            raise ValueError(f"{control['label']}: {value} isn't one of its choices.")
        return value
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{control['label']} must be a number.") from None
    low, high = control.get("min"), control.get("max")
    if value != value or low is not None and value < low or high is not None and value > high:
        between = f"between {low:g} and {high:g}" if low is not None and high is not None else \
            f"at least {low:g}" if low is not None else f"at most {high:g}" if high is not None else "a number"
        raise ValueError(f"{control['label']} must be {between}.")
    if control.get("step") and low is not None:
        value = min(low + round((value - low) / control["step"]) * control["step"], high if high is not None else value + 1)
    return int(round(value)) if control.get("whole") else round(value, 4)


def apply_controls(prompt, wiring, values):
    """Writes the settings chosen here into a workflow. Returns {label:
    value} of those that differ from its own."""
    changed = {}
    for control in wiring.get("controls") or []:
        if control["key"] not in (values or {}):
            continue
        try:
            value = clean_setting(control, values[control["key"]])
        except ValueError:
            continue            # a file that is gone since, or a limit that changed
        inputs, field = prompt[control["node"]]["inputs"], control["field"]
        if value == control["value"]:
            continue
        if control.get("guide"):
            _add_guide(prompt, control)
        elif control["name"] == "lora" and isinstance(inputs[field], dict):
            inputs[field] = {**inputs[field], "on": value != 0, "strength": value}
        elif control.get("choices"):
            inputs[field] = value
        else:
            for node_id, name in [(control["node"], field), *control.get("also", [])]:
                prompt[node_id]["inputs"][name] = value
            if control["name"] == "lora" and value == 0 and _is_number(inputs.get("strength_clip")):
                inputs["strength_clip"] = 0.0
        changed[control["label"]] = value
    return changed


def memory_advice(wiring, values, step):
    """Which Advanced settings may help after the GPU ran out of memory in
    that step, with their values now. "" when that step has none."""
    mine = [c for c in wiring.get("controls") or [] if c["step_of"] == step and c["name"] in ("temporal_size", "tile_size")]
    mine.sort(key=lambda c: c["name"] != "temporal_size")
    return " or ".join(f"{c['label']} (now {(values or {}).get(c['key'], c['value'])})" for c in mine)


# --- Filling it in ----------------------------------------------------------

def _number(text):
    found = re.match(r"\s*(\d+(?:\.\d+)?)\s*(s|sec|seconds)?\s*$", str(text))
    return float(found.group(1)) if found else None


def _set(prompt, knob, value):
    """The nearest value an input accepts."""
    if knob.get("choices"):
        known = [(abs(_number(c) - value), i, c) for i, c in enumerate(knob["choices"]) if _number(c) is not None]
        if known:
            prompt[knob["node"]]["inputs"][knob["field"]] = min(known)[2]
        return
    low, step = knob.get("min", 0), knob.get("step") or (1 if knob.get("whole") else 0)
    if step:
        value = low + round((value - low) / step) * step
    value = max(low, min(value, knob.get("max", value)))
    prompt[knob["node"]]["inputs"][knob["field"]] = int(round(value)) if knob.get("whole") else float(value)


def apply(prompt, wiring, width, height, seconds, strengths=None):
    """Writes this project's size and length into a template, and the
    weights of the pictures where it has a place for them."""
    for role, value in (strengths or {}).items():
        if role in (wiring.get("strengths") or {}):
            _set(prompt, wiring["strengths"][role], float(value))
    for name, value in (("width", width), ("height", height)):
        for knob in (wiring.get("size") or {}).get(name) or []:
            _set(prompt, knob, value)
    for knob in wiring.get("ratios") or []:
        shapes = []
        for choice in knob["choices"]:
            found = re.match(r"\s*(\d+)\s*[:x]\s*(\d+)", str(choice))
            if found and int(found.group(2)):
                shapes.append((abs(int(found.group(1)) / int(found.group(2)) - width / height), str(choice), choice))
        if shapes:
            prompt[knob["node"]]["inputs"][knob["field"]] = min(shapes)[2]
    for knob in wiring.get("lengths") or []:
        _set(prompt, knob, seconds if knob["unit"] == "seconds" else seconds * knob["fps"])
