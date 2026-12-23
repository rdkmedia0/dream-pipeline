"""
What the connected ComfyUI has: its version and card, the workflows people
saved in it, the model files it holds, and what a workflow still needs
before it can run (F59).

Everything is read over ComfyUI's own HTTP API, so it works the same for a
ComfyUI on another machine. Nothing here changes anything there.

  GET /system_stats             version, graphics card, memory
  GET /object_info              every node type it has, with its inputs
  GET /models, /models/<folder> the model files it can see
  GET /templates/index.json     its own templates, only for the models' names
  GET /userdata?dir=workflows   the workflows saved in ComfyUI
  GET /userdata/workflows%2F<file>

A saved workflow is in the editor's format; a job needs the API format. ComfyUI's
server has no converter (its web page does it), so to_api() does it here,
with the node types' own declarations as the guide, and refuses when the
result would not be complete.
"""
import collections
import concurrent.futures
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

CACHE_S = 600
CONTROL_VALUES = {"fixed", "increment", "decrement", "randomize"}
CLIP_FILES = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".gif", ".mp3", ".wav", ".flac", ".ogg", ".m4a")
NOTE_TYPES = {"Note", "MarkdownNote"}
MODEL_FILES = (".safetensors", ".ckpt", ".pt", ".pt2", ".pth", ".bin", ".gguf", ".sft", ".onnx", ".pkl")
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
SEED_FIELDS = ("seed", "noise_seed")
MUTED, BYPASSED = 2, 4


class ComfyError(ValueError):
    """Said to the human as it is."""


_cache = {}
_lock = threading.Lock()


def _get(base, path, timeout=20):
    try:
        with urllib.request.urlopen(base.rstrip("/") + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise ComfyError(f"ComfyUI has no {path} ({e.code}).") from e
    except (OSError, urllib.error.URLError) as e:
        raise ComfyError("ComfyUI isn't answering.") from e
    except ValueError as e:
        raise ComfyError(f"ComfyUI's answer to {path} couldn't be read.") from e


def _cached(base, path, force=False, timeout=20):
    """A failed read is never kept, so the next look tries again."""
    key = (base, path)
    with _lock:
        hit = _cache.get(key)
    if hit and not force and time.time() - hit[0] < CACHE_S:
        return hit[1]
    data = _get(base, path, timeout)
    with _lock:
        _cache[key] = (time.time(), data)
    return data


def forget():
    with _lock:
        _cache.clear()


def version_tuple(text):
    return tuple(int(n) for n in re.findall(r"\d+", str(text or ""))[:3])


def about(base, force=False):
    stats = _cached(base, "/system_stats", force)
    system = stats.get("system") or {}
    card = (stats.get("devices") or [{}])[0]
    # "cuda:0 NVIDIA GeForce RTX 5070 Ti : cudaMallocAsync"
    name = re.sub(r"^\w+:\d+\s+|\s+:.*$", "", card.get("name") or "")
    return {"version": system.get("comfyui_version"), "card": name,
            "vram_gb": round((card.get("vram_total") or 0) / 1024 ** 3) or None}


def node_types(base, force=False):
    # Several MB on an install with many node packs.
    return _cached(base, "/object_info", force, timeout=60)


# Which model a workflow is for is told by the model files it loads, and named
# as ComfyUI names it: it tags its own templates ("LTX-2.3").

_VERSIONED = re.compile(r"([a-z]+)[-_ ]?v?(\d+(?:[-_.]\d+(?![\db]))*)")


def _model_tag(tags):
    """The most exact of a template's tags: "Wan2.2", not "Wan"."""
    return next((t for t in tags or [] if re.search(r"\d", t)), (tags or [""])[0])


def _model_key(text):
    """The same for "LTX-2.3" and "ltx-2-3-22b-dev_fp8.safetensors". The
    number after the version is the model's size, not part of it."""
    text = re.split(r"[\\/]", str(text).lower())[-1]
    found = _VERSIONED.match(text)
    return f"{found[1]} {re.sub('[-_]', '.', found[2])}" if found else re.sub(r"[^a-z0-9]", "", text)


def model_of(files, title, known):
    # Of several names for one version the plainest wins: "Wan2.2", not "Wan2.2 Animate".
    keys = {_model_key(k): k for k in sorted(known, key=lambda k: (len(k), k), reverse=True)}

    def match(text):
        key = _model_key(text)
        return keys.get(key) or next((keys[k] for k in sorted(keys, key=len, reverse=True)
                                      if " " not in k and k and key.startswith(k)), None)
    hits = collections.Counter(filter(None, map(match, files)))
    return hits.most_common(1)[0][0] if hits else match(title) or "Other"


def _model_names(base, force):
    try:
        index = _cached(base, "/templates/index.json", force)
        return {_model_tag(t.get("models")) for c in index for t in c.get("templates") or []} - {""}
    except (ComfyError, AttributeError, TypeError):
        return set()        # an older ComfyUI: its workflows are listed all the same


def workflows(base, force=False):
    """The workflows saved in ComfyUI that make a video. Nothing in ComfyUI's
    list says what one makes, so each file is read. "name" says where it is:
    "saved/<path>". One that can't be read is listed with the "problem":
    left out without a word, people would look for it. A file with several
    options is listed once for each that this tool can use."""
    found = sorted({f.replace("\\", "/")[:-5] for f in _cached(base, "/userdata?dir=workflows&recurse=true", force)
                    if isinstance(f, str) and f.endswith(".json")}, key=str.lower)
    if not found:
        return []
    types = node_types(base, force)

    def read(path):
        try:
            workflow = _cached(base, _path(f"saved/{path}"), force)
        except ComfyError as e:         # one odd file doesn't hide the rest
            return [("", None, str(e))]
        if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list):
            return [("", None, "It isn't in the format ComfyUI saves a workflow in. Open it in ComfyUI and save it there.")]
        try:
            each = [(o, used_nodes(_opened(workflow, types, o)[0], types), None) for o in options(workflow)]
            usable = [e for e in each if e[1] and not any(_loads_clip(n, types) for n in e[1])]
            return usable or [("", used_nodes(workflow, types), None)]
        except Exception as e:
            print(f"[comfy_catalog] {path}: {type(e).__name__}: {e}")
            return [("", None, "This tool couldn't read it.")]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        read_all = list(pool.map(read, found))
    known = _model_names(base, force)
    out = []
    for path, each in zip(found, read_all):
        title = path.rsplit("/", 1)[-1]
        out += [{"name": f"saved/{path}" + (OPTION + option if option else ""), "title": f"{title}: {option}" if option else title,
                 "model": model_of([v for n in nodes or [] for v in _saved_values(n) if _is_file(v)], title, known),
                 "problem": problem} for option, nodes, problem in each if nodes or problem]
    return out


# --- Several options in one file --------------------------------------------
# A file can hold several ways to make a video, each in a group of its own,
# with a panel that has one of them on at a time. Picking one here does what
# clicking it on that panel does.

OPTION = "#option="
# What the panel calls a colour, and what the editor saves for it.
_GROUP_COLOURS = {"red": "aa8888", "brown": "b06634", "green": "88aa88", "blue": "8888aa", "pale_blue": "3f789e",
                  "cyan": "88aaaa", "purple": "a1309b", "yellow": "b58b2a", "black": "444444"}


def _colour(text):
    text = str(text or "").strip().lower().lstrip("#")
    return _GROUP_COLOURS.get(text) or ("".join(c * 2 for c in text) if len(text) == 3 else text[:6])


def _option_nodes(workflow):
    """({option: [node, ...]}, the mode of the ones that are off)."""
    for panel in workflow.get("nodes") or []:
        kind, given = str(panel.get("type")), panel.get("properties") or {}
        if not kind.startswith("Fast Groups ") or given.get("toggleRestriction") not in ("always one", "max one"):
            continue
        colours = {_colour(c) for c in str(given.get("matchColors") or "").split(",") if c.strip()}
        try:
            title = re.compile(given.get("matchTitle") or "", re.I)
        except re.error:
            continue
        out = {}
        for group in sorted(workflow.get("groups") or [], key=lambda g: str(g.get("title")).lower()):
            name = str(group.get("title") or "").strip()
            if not name or colours and _colour(group.get("color")) not in colours or not title.search(name):
                continue
            inside = [n for n in workflow["nodes"] if n is not panel and _is_inside(n, group.get("bounding"))]
            if inside:
                out[name] = inside
        if len(out) > 1:
            return out, MUTED if "Muter" in kind else BYPASSED
    return {}, BYPASSED


def _is_inside(node, box):
    """A node belongs to the group its middle is in."""
    def pair(value):        # older files save {"0": x, "1": y}
        value = [value.get("0"), value.get("1")] if isinstance(value, dict) else value
        return value[:2] if isinstance(value, list) and len(value) > 1 else None
    at, size = pair(node.get("pos")), pair(node.get("size")) or (0, 0)
    if at is None or not isinstance(box, list) or len(box) != 4:
        return False
    return all(box[k] <= (at[k] or 0) + (size[k] or 0) / 2 <= box[k] + box[k + 2] for k in (0, 1))


def options(workflow):
    return list(_option_nodes(workflow)[0])


def _opened(workflow, types, option=""):
    """(workflow, notes) with this option on and the others off. One that
    works from a sound or video file often has a switch to do without: then
    that is used, as this tool has no such file to send."""
    workflow, notes = json.loads(json.dumps(workflow)), []
    graphs = {g["id"]: g for g in (workflow.get("definitions") or {}).get("subgraphs") or []}
    if option:
        found, off = _option_nodes(workflow)
        if option not in found:
            raise ComfyError(f"{option} is no longer in this workflow. Press Check again.")
        others = [n for name, nodes in found.items() if name != option for n in nodes]
        if not all(n.get("mode") in (MUTED, BYPASSED) for n in others) \
                or all(n.get("mode") in (MUTED, BYPASSED) for n in found[option]):
            # The one that is on last: two can use the same subgraph.
            for nodes, mode in ((others, off), (found[option], 0)):
                todo, seen = list(nodes), set()
                while todo:
                    node = todo.pop()
                    node["mode"] = mode
                    if node.get("type") in graphs and node["type"] not in seen:
                        seen.add(node["type"])
                        todo += graphs[node["type"]].get("nodes") or []

    def clip():
        """Whether its video needs one; None when it makes no video."""
        used = used_nodes(workflow, types)
        return any(_loads_clip(n, types) for n in used) if used else None
    if clip():
        for node in [n for g in [workflow, *graphs.values()] for n in g.get("nodes") or []]:
            values = node.get("widgets_values")
            if not {"switch", "on_true", "on_false"} <= set(_fields(types.get(node.get("type")))) \
                    or not isinstance(values, list) or not values or not isinstance(values[0], bool):
                continue
            values[0] = not values[0]
            if clip() is False:
                notes.append(f'Its switch "{node.get("title") or node["type"]}" is set to {values[0]}, '
                             "so it needs no sound or video file.")
                break
            values[0] = not values[0]
    return workflow, notes


def _saved_values(node):
    saved = node.get("widgets_values")
    return list(saved.values()) if isinstance(saved, dict) else saved or []


def _makes_video(kind, info):
    """Whether a node that ends a workflow puts out a video. One of an add-on
    that isn't there can only be told by its name."""
    return "video" in kind.lower() or any(_kind_of(s) == "VIDEO" for s in _fields(info).values())


def _loads_clip(node, types):
    """Starts from a video or a sound, which this tool has none of."""
    fields = _fields(types.get(node.get("type")))
    return any(_options(s).get(k) for s in fields.values() if isinstance(s, (list, tuple))
               for k in ("video_upload", "audio_upload")) or any(is_clip(v) for v in _saved_values(node))


def used_nodes(workflow, types):
    """The nodes that the workflow's video needs, in subgraphs too; none when
    it makes no video. A file can hold more than what is switched on: other
    ways to make a video, and loaders for those."""
    graphs = {g["id"]: g for g in (workflow.get("definitions") or {}).get("subgraphs") or []}
    prompt, saved = {}, {}
    _Graph(workflow, graphs, types, made_types(types)).write(prompt, saved)
    _settle(prompt, types)
    fed = {str(v[0]) for n in prompt.values() for v in n["inputs"].values() if _is_link(v, prompt)}
    ends = [i for i, n in prompt.items() if _makes_video(n["class_type"], types.get(n["class_type"])) and (
        types[n["class_type"]].get("output_node") if n["class_type"] in types else i not in fed)]
    needed = _needed(ends, prompt)
    return [saved[i] for i in prompt if i in needed]


def _needed(outputs, nodes):
    needed, todo = set(), list(outputs)
    while todo:
        node_id = todo.pop()
        if node_id not in needed:
            needed.add(node_id)
            todo += [str(v[0]) for v in nodes[node_id]["inputs"].values() if _is_link(v, nodes)]
    return needed


def _path(name):
    where, _, rest = name.partition(OPTION)[0].partition("/")
    if where != "saved" or not rest or ".." in name or "\\" in name:
        raise ComfyError("No such workflow.")
    return "/userdata/" + urllib.parse.quote(f"workflows/{rest}.json", safe="")


def template(base, name, force=False):
    return _template(base, name, force)[0]


def _template(base, name, force=False):
    """(workflow, notes)"""
    workflow = _cached(base, _path(name or ""), force)
    return _opened(workflow, node_types(base, force), name.partition(OPTION)[2])


def models(base, force=False):
    """{folder: [file, ...]}, without the empty folders."""
    out = {}
    for folder in _cached(base, "/models", force):
        files = _cached(base, "/models/" + urllib.parse.quote(folder), force)
        # Some node packs list a folder of code or fonts here.
        files = [f for f in files if f.lower().endswith(MODEL_FILES)]
        if files:
            out[folder] = sorted(files, key=str.lower)
    return out


# --- What a template needs --------------------------------------------------

def _page_only(node, types):
    """A node that only ComfyUI's page knows, so its server never runs it: a
    note, a primitive, a reroute, a value put down under a name in one place
    and picked up in another, or a panel that is wired to nothing."""
    kind = node.get("type") or ""
    if kind in NOTE_TYPES or kind in ("Reroute", "PrimitiveNode"):
        return True
    if kind in types:
        return False
    wired = any(i.get("link") is not None for i in node.get("inputs") or []) \
        or any(o.get("links") for o in node.get("outputs") or [])
    return not wired or bool(_named_value(node)) or kind.startswith("Reroute")


def _named_value(node):
    """"set" or "get" for the two halves of a value kept under a name."""
    found = re.search(r"(set|get)node$", (node.get("type") or "").lower())
    return found.group(1) if found else None


def is_clip(value):
    """The name of a video or sound file: what an add-on's own loader takes."""
    return isinstance(value, str) and "\n" not in value and value.lower().endswith(CLIP_FILES)


def _same_file(a, b):
    return a.replace("\\", "/").rsplit("/", 1)[-1].lower() == b.replace("\\", "/").rsplit("/", 1)[-1].lower()


def needs(base, name, force=False):
    """What a template still needs: node types ComfyUI doesn't have, and the
    model files it names, each with whether it is there."""
    (workflow, notes), types = _template(base, name, force), node_types(base, force)
    missing_nodes, files, paid, pictures, clips = {}, {}, False, 0, False
    for n in used_nodes(workflow, types):
        kind = n.get("type")
        clips = clips or _loads_clip(n, types)
        if kind not in types:
            # The file says which add-on a node is from.
            missing_nodes[kind] = missing_nodes.get(kind) or (n.get("properties") or {}).get("cnr_id") or ""
        paid = paid or bool((types.get(kind) or {}).get("api_node"))
        pictures += kind == "LoadImage"
        for m in (n.get("properties") or {}).get("models") or []:
            if m.get("name"):
                files[(m.get("directory") or "", m["name"])] = m.get("url")
    if missing_nodes:       # it can't be converted yet: files are looked for here
        made, named, used = made_types(types), {f.lower() for _, f in files}, set()
        for n in used_nodes(workflow, types):
            if n["type"] in types:
                linked = {i["name"] for i in n.get("inputs") or [] if i.get("link") is not None}
                typed = {k: v for k, v in _widget_values(n, types[n["type"]], made).items() if k not in linked}
                used |= {v.replace("\\", "/").rsplit("/", 1)[-1].lower() for v in typed.values() if isinstance(v, str)}
                files.update({("", f): None for f in absent_files({"": {"class_type": n["type"], "inputs": typed}}, types)
                              if f.replace("\\", "/").rsplit("/", 1)[-1].lower() not in named})
        # A node can name a file it was once set to, and use another.
        files = {at: url for at, url in files.items() if at[1].replace("\\", "/").rsplit("/", 1)[-1].lower() in used}
    have = models(base, force) if files else {}
    listed = [{"name": file, "folder": folder, "url": url if str(url or "").startswith("https://") else None,
               "there": any(_same_file(file, f) for f in have.get(folder, []))}
              for (folder, file), url in sorted(files.items())]
    return {"name": name, "paid": paid, "pictures": pictures, "clips": clips, "notes": notes, "missing_nodes": sorted(missing_nodes), "addons": missing_nodes,
            "models": listed, "ready": not missing_nodes and all(m["there"] for m in listed)}


# --- Editor format to API format --------------------------------------------

def _fields(info):
    given = (info or {}).get("input") or {}
    return {**(given.get("required") or {}), **(given.get("optional") or {})}


def _kind_of(spec):
    return spec[0] if isinstance(spec, (list, tuple)) and spec else None


def _options(spec):
    return spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}


def _choices(spec):
    kind = _kind_of(spec)
    return kind if isinstance(kind, list) else (_options(spec).get("options") or []) if kind == "COMBO" else []


def _is_dynamic(spec, what):
    return str(_kind_of(spec)).startswith("COMFY_" + what)


def made_types(types):
    """Every type some node puts out. An input of any other type can't be
    linked, so it is something set on the node itself (a colour, a curve)."""
    return {o for info in types.values() for o in info.get("output") or [] if isinstance(o, str)}


def _is_widget(spec, made):
    kind = _kind_of(spec)
    if _options(spec).get("forceInput"):
        return False
    if _options(spec).get("socketless"):
        return True
    if isinstance(kind, list) or kind in WIDGET_TYPES or _is_dynamic(spec, "DYNAMICCOMBO"):
        return True
    if not isinstance(kind, str) or kind == "*" or kind.startswith("COMFY_"):
        return False
    return bool(_options(spec).get("widgetType")) or not set(kind.split(",")) & made


def _chosen(spec, value):
    """The inputs that come with a choice, for one that brings its own."""
    for option in _options(spec).get("options") or []:
        if option.get("key") == value:
            return _fields({"input": option.get("inputs")})
    return {}


def _default(spec):
    """What the editor puts in a new node, or None when that isn't known."""
    kind, options = _kind_of(spec), _options(spec)
    if options.get("default") is not None:
        return options["default"]
    if _is_dynamic(spec, "DYNAMICCOMBO"):
        return next((o.get("key") for o in options.get("options") or []), None)
    if isinstance(kind, list) or kind == "COMBO":
        return next(iter(_choices(spec)), None)
    return {"INT": options.get("min", 0), "FLOAT": options.get("min", 0.0), "STRING": "", "BOOLEAN": False}.get(kind)


def _is_file(value):
    return isinstance(value, str) and bool(re.search(r"\.[A-Za-z][A-Za-z0-9]{1,11}$", value))


def _wrong(spec, value):
    """True when a value can't belong to this input. A file that isn't there
    is no mistake: it may only have to be installed."""
    kind, choices = _kind_of(spec), _choices(spec)
    if isinstance(kind, list) or kind == "COMBO":
        return bool(choices) and not isinstance(value, list) and value not in choices and not _is_file(value)
    if _is_dynamic(spec, "DYNAMICCOMBO"):
        return value not in [o.get("key") for o in _options(spec).get("options") or []]
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return {"INT": not number, "FLOAT": not number, "STRING": not isinstance(value, str),
            "BOOLEAN": not isinstance(value, bool)}.get(kind, False)


def _flat(fields, values, prefix=""):
    """{input: spec} with the inputs a choice brings, named "model.prompt"."""
    out = {}
    for name, spec in fields.items():
        out[prefix + name] = spec
        if _is_dynamic(spec, "DYNAMICCOMBO"):
            out.update(_flat(_chosen(spec, values.get(prefix + name)), values, f"{prefix}{name}."))
    return out


def _take_control(values, name, spec=()):
    """A seed is followed by what happens to it after a run: no input. One
    that came with a choice has it saved twice."""
    if name.rsplit(".", 1)[-1] in SEED_FIELDS or _options(spec).get("control_after_generate"):
        while values and isinstance(values[0], str) and values[0] in CONTROL_VALUES:
            values.pop(0)


def _by_type(fields, values, made, sockets, prefix=""):
    """Names for the saved values from the node type, in its own order. A
    choice is followed by the inputs it brings."""
    out = {}
    for name, spec in fields.items():
        full = prefix + name
        if full in sockets or not _is_widget(spec, made):
            continue
        if not values:
            break
        out[full] = values.pop(0)
        _take_control(values, full, spec)
        if _is_dynamic(spec, "DYNAMICCOMBO"):
            out.update(_by_type(_chosen(spec, out[full]), values, made, sockets, full + "."))
    return out


def _by_list(node):
    """Names for the saved values from the node's own inputs."""
    out, values = {}, list(node.get("widgets_values") or [])
    for given in node.get("inputs") or []:
        if given.get("widget") and values:
            name = given["widget"].get("name") or given["name"]
            out[name] = values.pop(0)
            _take_control(values, name)
    return out, values


def _widget_values(node, info, made):
    """{input: value} for what is typed into a node. The saved values are
    only a list, without names. A file may list every one of them among the
    node's inputs, or only those that can be linked, so both that and the
    node type's order are tried and the one whose values fit is used. What
    was never saved gets the editor's own default."""
    fields, saved = _fields(info), node.get("widgets_values")
    if isinstance(saved, dict):
        # Saved by name: also settings a choice brings that the server
        # doesn't list, such as a video format's quality.
        out = {k: v for k, v in saved.items() if k in fields or isinstance(v, (str, int, float))}
    else:
        sockets = {i["name"] for i in node.get("inputs") or [] if not i.get("widget")}
        typed = _by_type(fields, list(saved or []), made, sockets)
        listed, left = _by_list(node)

        def faults(found):
            flat = _flat(fields, found)
            return sum(k not in flat or _wrong(flat[k], v) for k, v in found.items())
        out = listed if listed and not left and faults(listed) < faults(typed) else typed
    grown = True
    while grown:        # a default choice can bring more inputs
        grown = False
        for name, spec in _flat(fields, out).items():
            if name not in out and _is_widget(spec, made) and _default(spec) is not None:
                out[name] = _default(spec)
                grown = True
    # A node whose rows of LoRAs are added on the page: the server lists
    # none of them, and runs without any if they aren't sent as "lora_1"...
    if isinstance(saved, list):
        rows = [v for v in saved if isinstance(v, dict) and {"on", "lora", "strength"} <= set(v)]
        out.update({f"lora_{i}": row for i, row in enumerate(rows, 1)})
    return out


def _instance_values(node):
    """What is typed into a subgraph from outside, by the name of its input.
    Newer files name these in proxyWidgets, with "-1" for the subgraph."""
    values = node.get("widgets_values")
    if isinstance(values, dict):
        return values
    proxies = (node.get("properties") or {}).get("proxyWidgets") or []
    if proxies and len(proxies) == len(values or []):
        return {name: value for (owner, name, *_), value in zip(proxies, values) if str(owner) == "-1"}
    listed, left = _by_list(node)
    return {} if left else listed


def _links(graph):
    """{id: (from node, from slot)}: a list at the top, named inside a subgraph."""
    out = {}
    for link in graph.get("links") or []:
        if isinstance(link, dict):
            out[link["id"]] = (link["origin_id"], link["origin_slot"])
        else:
            out[link[0]] = (link[1], link[2])
    return out


class _Graph:
    """One level: the top, or one use of a subgraph. Node ids inside a
    subgraph get its id in front ("57:28"), as ComfyUI's own export does."""

    def __init__(self, data, graphs, types, made, prefix="", parent=None, instance=None):
        self.data, self.graphs, self.prefix = data, graphs, prefix
        self.types, self.made = types, made
        self.parent, self.instance = parent, instance
        self.nodes = {n["id"]: n for n in data.get("nodes") or []}
        self.links = _links(data)
        self.inner = {n["id"]: _Graph(graphs[n["type"]], graphs, types, made, f"{prefix}{n['id']}:", self, n)
                      for n in self.nodes.values() if n.get("type") in graphs}

    def source(self, link_id):
        """Where a link's value comes from: ("node", id, slot), ("value", v),
        or None for nothing."""
        if link_id is None or link_id not in self.links:
            return None
        origin, slot = self.links[link_id]
        if origin == -10:       # the subgraph's own input: look outside
            return self._outside(slot)
        node = self.nodes.get(origin)
        if node is None or node.get("mode") == MUTED:
            return None
        if node["type"] == "PrimitiveNode":
            values = node.get("widgets_values") or []
            return ("value", values[0]) if values else None
        if node["type"] == "Reroute":
            return self.source((node.get("inputs") or [{}])[0].get("link"))
        if node.get("mode") == BYPASSED:
            return self._through(node, slot)
        if node["type"] not in self.types and origin not in self.inner and _page_only(node, self.types):
            if _named_value(node) == "get":
                return self._put_down((node.get("widgets_values") or [None])[0])
            return self.source((node.get("inputs") or [{}])[0].get("link"))
        if origin in self.inner:
            return self.inner[origin].result(slot)
        return ("node", f"{self.prefix}{origin}", slot)

    def _put_down(self, name):
        """The value kept under this name, here or further out."""
        for node in self.nodes.values():
            if _named_value(node) == "set" and (node.get("widgets_values") or [None])[0] == name \
                    and node.get("mode") != MUTED:
                return self.source((node.get("inputs") or [{}])[0].get("link"))
        return self.parent._put_down(name) if self.parent else None

    def _outside(self, slot):
        port = (self.data.get("inputs") or [])[slot]
        given = next((i for i in self.instance.get("inputs") or [] if i.get("name") == port.get("name")), None)
        if given is None:
            return self._neighbour(port)
        if given.get("link") is not None:
            return self.parent.source(given["link"])
        if given.get("widget"):
            values = _instance_values(self.instance)
            if given["name"] in values:
                return ("value", values[given["name"]])
        return self._neighbour(port)

    def _neighbour(self, port):
        """Nothing came from outside: the value is the one saved on the first
        node in here that this input feeds, and holds for the others too."""
        for node in self.nodes.values():
            for given in node.get("inputs") or []:
                if given.get("link") in (port.get("linkIds") or []) and given.get("widget") and node["type"] in self.types:
                    values = _widget_values(node, self.types[node["type"]], self.made)
                    if given["name"] in values:
                        return ("value", values[given["name"]])
        return None

    def _through(self, node, slot):
        """A bypassed node hands on its input of the same type."""
        outputs, inputs = node.get("outputs") or [], node.get("inputs") or []
        kind = outputs[slot].get("type") if slot < len(outputs) else None
        same = [i for i in inputs if i.get("link") is not None
                and set(str(i.get("type")).split(",")) & set(str(kind).split(","))]
        if slot < len(inputs) and inputs[slot] in same:
            return self.source(inputs[slot]["link"])
        return self.source(same[0]["link"]) if same else None

    def result(self, slot):
        port = (self.data.get("outputs") or [])[slot]
        for link_id in port.get("linkIds") or []:
            found = self.source(link_id)
            if found:
                return found
        return None

    def write(self, out, saved=None):
        """saved, when given, gets each node as the file has it."""
        types, made = self.types, self.made
        for node in self.nodes.values():
            kind = node["type"]
            if node.get("mode") in (MUTED, BYPASSED):
                continue
            if node["id"] in self.inner:
                self.inner[node["id"]].write(out, saved)
                continue
            if _page_only(node, types):
                continue
            # What a node that isn't there would need is still followed.
            inputs = _widget_values(node, types[kind], made) if kind in types else {}
            for given in node.get("inputs") or []:
                found = self.source(given.get("link"))
                if found:
                    inputs[given["name"]] = found[1] if found[0] == "value" else [found[1], found[2]]
            out[f"{self.prefix}{node['id']}"] = {
                "class_type": kind, "_meta": {"title": node.get("title") or kind}, "inputs": inputs}
            if saved is not None:
                saved[f"{self.prefix}{node['id']}"] = node


def _gaps(node, info):
    """{input: spec} of what a node must have and doesn't. A group that
    grows ("images.image0", "images.image1") needs only its minimum."""
    inputs, gone = node["inputs"], {}
    required = (info.get("input") or {}).get("required") or {}
    todo = [("", required)]
    while todo:
        prefix, fields = todo.pop()
        for name, spec in fields.items():
            full = prefix + name
            if _is_dynamic(spec, "AUTOGROW"):
                have = sum(k.startswith(full + ".") for k in inputs)
                template = _options(spec).get("template") or {}
                # Its minimum is how many it shows; what it repeats can still be optional.
                shape = template.get("input") or {}
                if (shape.get("required") or not shape.get("optional")) and have < (template.get("min") or 0):
                    gone[full] = spec
            elif full not in inputs:
                gone[full] = spec
            elif _is_dynamic(spec, "DYNAMICCOMBO"):
                for option in _options(spec).get("options") or []:
                    if option.get("key") == inputs[full]:
                        todo.append((full + ".", (option.get("inputs") or {}).get("required") or {}))
    return gone


def _is_link(value, nodes):
    return isinstance(value, list) and len(value) == 2 and str(value[0]) in nodes


def constant(nodes, value):
    """A switch's setting, also when a node of its own holds it."""
    while _is_link(value, nodes):
        inputs = nodes[str(value[0])]["inputs"]
        if set(inputs) != {"value"}:
            return None
        value = inputs["value"]
    return value if isinstance(value, bool) else None


def _settle(nodes, types):
    """Takes out the switches with a fixed setting: what is on their other
    side isn't used, so it isn't missing or in the way either. A switch
    between texts stays: comfy_wiring settles it once it knows the script."""
    while True:
        for node_id, node in nodes.items():
            inputs = node["inputs"]
            if "switch" not in inputs or not {"on_true", "on_false"} & set(inputs):
                continue
            made = [(types.get(nodes[str(inputs[k][0])]["class_type"]) or {}).get("output") or []
                    for k in ("on_true", "on_false") if _is_link(inputs.get(k), nodes)]
            side = constant(nodes, inputs["switch"])
            value = inputs.get("on_true" if side else "on_false")
            if side is None or value is None or any("STRING" in m for m in made):
                continue
            for user in nodes.values():
                for key, given in user["inputs"].items():
                    if _is_link(given, nodes) and str(given[0]) == node_id:
                        user["inputs"][key] = value
            del nodes[node_id]
            break
        else:
            return


def _fault(node_id, node, info, nodes):
    """Why a node can't run, or None. Puts in the file's own name where this
    ComfyUI has it in another folder."""
    if info is None:
        return f"ComfyUI doesn't have {node['class_type']}, which this workflow uses."
    name, gone = f"{node['_meta']['title']} ({node_id})", _gaps(node, info)
    if gone:
        return f"{name} would miss {', '.join(gone)}."
    for key, spec in _flat(_fields(info), node["inputs"]).items():
        value = node["inputs"].get(key)
        if value is None or _is_link(value, nodes):
            continue
        choices = _choices(spec)
        if _is_file(value) and value not in choices:
            node["inputs"][key] = next((c for c in choices if isinstance(c, str) and _same_file(c, value)), value)
        elif _wrong(spec, value):
            return f"{name} can't have {str(value)[:60]!r} as its {key}."
    return None


def convert(workflow, types):
    """(prompt, left out): a template as ComfyUI's API takes it. As ComfyUI
    does, only what an output needs is run, and an output that can't be
    complete is left out when another can; those are named in the second.
    Raises ComfyError when none can, or when only previews would be left."""
    graphs = {g["id"]: g for g in (workflow.get("definitions") or {}).get("subgraphs") or []}
    nodes = {}
    _Graph(workflow, graphs, types, made_types(types)).write(nodes)
    _settle(nodes, types)
    faults = {i: _fault(i, n, types.get(n["class_type"]), nodes) for i, n in nodes.items()}
    keep, left_out, first = set(), [], None
    outputs = [i for i, n in nodes.items() if (types.get(n["class_type"]) or {}).get("output_node")]
    for output in outputs:
        needed = _needed([output], nodes)
        # In the file's order, so the same fault is named each time.
        fault = next((faults[i] for i in nodes if i in needed and faults[i]), None)
        if fault:
            saves = _saves(nodes[output]["class_type"])
            first = fault if first is None or saves else first
            left_out.append((nodes[output]["_meta"]["title"], saves))
        else:
            keep |= needed
    if not outputs:
        raise ComfyError("This workflow saves nothing.")
    saved = any(_saves(nodes[i]["class_type"]) for i in outputs if i in keep)
    if not keep or (not saved and any(saves for _, saves in left_out)):
        raise ComfyError(first)
    prompt = {i: n for i, n in nodes.items() if i in keep}
    for node in prompt.values():
        for key, value in node["inputs"].items():
            if isinstance(value, list) and not _is_link(value, nodes):
                node["inputs"][key] = {"__value__": value}      # or it would be read as a link
    return prompt, [title for title, _ in left_out]


def _saves(kind):
    return "save" in kind.lower() or "combine" in kind.lower()


def copy_prompt(prompt):
    return json.loads(json.dumps(prompt))


def to_api(workflow, types):
    return convert(workflow, types)[0]


def absent_files(api, types):
    """Files a template uses that ComfyUI doesn't offer, for templates that
    don't name them all. Pictures and clips to work on are left out: those
    are the human's own."""
    gone = set()
    loras = {c for info in types.values() for c in _choices(_fields(info).get("lora_name") or []) if isinstance(c, str)}
    for node in api.values():
        for row in node["inputs"].values():
            if isinstance(row, dict) and row.get("on") and _is_file(row.get("lora")) and not any(_same_file(row["lora"], c) for c in loras):
                gone.add(row["lora"])
        for key, spec in _flat(_fields(types[node["class_type"]]), node["inputs"]).items():
            value, choices = node["inputs"].get(key), _choices(spec)
            uploads = any(k.endswith("_upload") for k in _options(spec))
            if _is_file(value) and not uploads and (isinstance(_kind_of(spec), list) or choices) and value not in choices:
                gone.add(value)
    return sorted(gone)
