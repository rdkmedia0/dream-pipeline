"""
What the connected ComfyUI has to offer: its version and card, the
templates it comes with (free and paid), the model files it holds, and
what a template still needs before it can run (F59).

Everything is read over ComfyUI's own HTTP API, so it works the same for a
ComfyUI on another machine. Nothing here changes anything there.

  GET /system_stats             version, graphics card, memory
  GET /object_info              every node type it has, with its inputs
  GET /models, /models/<folder> the model files it can see
  GET /templates/index.json     the templates, by category
  GET /templates/<name>.json    one template, in the editor's format
  GET /workflow_templates       the ones that came with an add-on
  GET /api/workflow_templates/<add-on>/<name>.json
  GET /userdata?dir=workflows   the workflows saved in ComfyUI
  GET /userdata/workflows%2F<file>

A template is in the editor's format; a job needs the API format. ComfyUI's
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


def templates(base, force=False):
    """Every template that makes a video from text or pictures, in ComfyUI's
    own order. A template listed in two categories is given once."""
    version = version_tuple(about(base, force)["version"])
    out, seen = [], set()
    for category in _cached(base, "/templates/index.json", force):
        for t in category.get("templates") or []:
            name = t.get("name")
            if not name or name in seen:
                continue
            if not _is_ours(t, category):
                continue
            seen.add(name)
            needs = t.get("minComfyUIVersion")
            out.append({"name": name, "title": t.get("title") or name, "description": t.get("description") or "",
                        "paid": is_paid(t), "models": t.get("models") or [],
                        "size_gb": round((t.get("size") or 0) / 1024 ** 3, 1),
                        "source": "", "model": _model_tag(t.get("models")),
                        "needs_version": needs if needs and version and version_tuple(needs) > version else None})
    others, known = _others(base, force), {t["model"] for t in out if t["model"]}
    for t in others:
        t["model"] = model_of(t.pop("files"), t["title"], known)
    return others + out


# Which model a template is for: ComfyUI tags its own ("LTX-2.3"), and the
# rest are told by the model files they load.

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
    keys = {_model_key(k): k for k in known}

    def match(text):
        key = _model_key(text)
        return keys.get(key) or next((keys[k] for k in sorted(keys, key=len, reverse=True)
                                      if " " not in k and k and key.startswith(k)), None)
    hits = collections.Counter(filter(None, map(match, files)))
    return hits.most_common(1)[0][0] if hits else match(title) or "Other"


# The Templates window also shows what add-ons bring, and people keep
# workflows of their own. Neither is in the index, so each file is read to
# see what it makes. Their names here say where they are:
# "addon/<add-on>/<name>" and "saved/<path>".

def _others(base, force):
    found = []
    try:
        for pack, names in _cached(base, "/workflow_templates", force).items():
            found += [(f"addon/{pack}/{n}", n, pack) for n in names]
    except (ComfyError, AttributeError):
        pass        # an older ComfyUI: it still has its own templates
    try:
        for file in _cached(base, "/userdata?dir=workflows&recurse=true", force):
            if isinstance(file, str) and file.endswith(".json"):
                file = file.replace("\\", "/")
                found.append((f"saved/{file[:-5]}", file[:-5].rsplit("/", 1)[-1], "Saved in ComfyUI"))
    except ComfyError:
        pass        # none saved yet
    if not found:
        return []
    types = node_types(base, force)

    def read(item):
        try:
            workflow = _cached(base, _path(item[0]), force)
            return item, workflow if isinstance(workflow, dict) and isinstance(workflow.get("nodes"), list) else None
        except ComfyError:
            return item, None
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        read_all = list(pool.map(read, sorted(set(found), key=lambda f: (f[2] != "Saved in ComfyUI", f[2].lower(), f[1].lower()))))
    out = []
    for (name, title, source), workflow in read_all:
        nodes = list(_all_nodes(workflow)) if workflow else []
        if _makes_our_video(nodes, types):
            out.append({"name": name, "title": title, "description": "", "models": [], "size_gb": 0,
                        "paid": any((types.get(n.get("type")) or {}).get("api_node") for n in nodes),
                        "source": source, "needs_version": None,
                        "files": [v for n in nodes for v in _saved_values(n) if _is_file(v)]})
    return out


def _saved_values(node):
    saved = node.get("widgets_values")
    return list(saved.values()) if isinstance(saved, dict) else saved or []


def _makes_our_video(nodes, types):
    """The same choice as _is_ours, from the nodes themselves."""
    makes = False
    for n in nodes:
        info = types.get(n.get("type")) or {}
        fields = _fields(info)
        if any(_options(s).get(k) for s in fields.values() if isinstance(s, (list, tuple))
               for k in ("video_upload", "audio_upload")):
            return False
        saved = n.get("widgets_values")
        if any(is_clip(v) for v in (saved.values() if isinstance(saved, dict) else saved or [])):
            return False
        makes = makes or bool(info.get("output_node")) and (
            "video" in str(n.get("type")).lower() or any(_kind_of(s) == "VIDEO" for s in fields.values()))
    return makes


def _path(name):
    where, _, rest = name.partition("/")
    if ".." in name or "\\" in name:
        raise ComfyError("No such template.")
    if where == "addon" and rest.count("/") == 1:
        return "/api/workflow_templates/" + urllib.parse.quote(rest) + ".json"
    if where == "saved" and rest:
        return "/userdata/" + urllib.parse.quote(f"workflows/{rest}.json", safe="")
    if not re.fullmatch(r"[\w.\-]+", name):
        raise ComfyError("No such template.")
    return f"/templates/{urllib.parse.quote(name)}.json"


def _is_ours(t, category):
    """Makes a video, and doesn't start from a video or a sound, which this
    tool has none of. mediaType on the template is only the thumbnail's, so
    the category and what goes in and out are what count."""
    def media(side):
        return {o.get("mediaType") for o in (t.get("io") or {}).get(side) or []}
    return (category.get("type") == "video" or "video" in media("outputs")) and not media("inputs") & {"video", "audio"}


def is_paid(t):
    """Run by a company's servers on Comfy credits. The index has no flag
    of its own for it."""
    return "API" in (t.get("tags") or []) or (t.get("openSource") is False and not t.get("size"))


def template(base, name, force=False):
    return _cached(base, _path(name or ""), force)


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

def _all_nodes(workflow):
    """Each node that takes part, in subgraphs too; not muted or bypassed."""
    graphs = {g["id"]: g for g in (workflow.get("definitions") or {}).get("subgraphs") or []}

    def walk(nodes, inside):
        for n in nodes or []:
            if n.get("mode") in (MUTED, BYPASSED):
                continue
            inner = graphs.get(n.get("type"))
            if inner is None:
                yield n
            elif n["type"] not in inside:
                yield from walk(inner.get("nodes"), inside | {n["type"]})
    yield from walk(workflow.get("nodes"), frozenset())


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
    workflow, types = template(base, name, force), node_types(base, force)
    missing_nodes, files, paid, pictures = set(), {}, False, 0
    for n in _all_nodes(workflow):
        kind = n.get("type")
        if _page_only(n, types):
            continue
        if kind not in types:
            missing_nodes.add(kind)
        paid = paid or bool((types.get(kind) or {}).get("api_node"))
        pictures += kind == "LoadImage"
        for m in (n.get("properties") or {}).get("models") or []:
            if m.get("name"):
                files[(m.get("directory") or "", m["name"])] = m.get("url")
    have = models(base, force) if files else {}
    listed = [{"name": file, "folder": folder, "url": url if str(url or "").startswith("https://") else None,
               "there": any(_same_file(file, f) for f in have.get(folder, []))}
              for (folder, file), url in sorted(files.items())]
    return {"name": name, "paid": paid, "pictures": pictures, "missing_nodes": sorted(missing_nodes),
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

    def write(self, out):
        types, made = self.types, self.made
        for node in self.nodes.values():
            kind = node["type"]
            if node.get("mode") in (MUTED, BYPASSED):
                continue
            if node["id"] in self.inner:
                self.inner[node["id"]].write(out)
                continue
            if _page_only(node, types):
                continue
            if kind not in types:
                raise ComfyError(f"ComfyUI doesn't have {kind}, which this template uses.")
            inputs = _widget_values(node, types[kind], made)
            for given in node.get("inputs") or []:
                found = self.source(given.get("link"))
                if found:
                    inputs[given["name"]] = found[1] if found[0] == "value" else [found[1], found[2]]
            out[f"{self.prefix}{node['id']}"] = {
                "class_type": kind, "_meta": {"title": node.get("title") or kind}, "inputs": inputs}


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


def _fault(node_id, node, info, nodes):
    """Why a node can't run, or None. Puts in the file's own name where this
    ComfyUI has it in another folder."""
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
    faults = {i: _fault(i, n, types[n["class_type"]], nodes) for i, n in nodes.items()}
    keep, left_out, first = set(), [], None
    outputs = [i for i, n in nodes.items() if types[n["class_type"]].get("output_node")]
    for output in outputs:
        needed, todo = set(), [output]
        while todo:
            node_id = todo.pop()
            if node_id not in needed:
                needed.add(node_id)
                todo += [str(v[0]) for v in nodes[node_id]["inputs"].values() if _is_link(v, nodes)]
        # In the file's order, so the same fault is named each time.
        fault = next((faults[i] for i in nodes if i in needed and faults[i]), None)
        if fault:
            saves = _saves(nodes[output]["class_type"])
            first = fault if first is None or saves else first
            left_out.append((nodes[output]["_meta"]["title"], saves))
        else:
            keep |= needed
    if not outputs:
        raise ComfyError("This template saves nothing.")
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
    for node in api.values():
        for key, spec in _flat(_fields(types[node["class_type"]]), node["inputs"]).items():
            value, choices = node["inputs"].get(key), _choices(spec)
            uploads = any(k.endswith("_upload") for k in _options(spec))
            if _is_file(value) and not uploads and (isinstance(_kind_of(spec), list) or choices) and value not in choices:
                gone.add(value)
    return sorted(gone)
