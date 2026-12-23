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

A template is in the editor's format; a job needs the API format. ComfyUI's
server has no converter (its web page does it), so to_api() does it here,
with the node types' own declarations as the guide, and refuses when the
result would not be complete.
"""
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

CACHE_S = 600
CONTROL_VALUES = {"fixed", "increment", "decrement", "randomize"}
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
    """Every video and picture template, in ComfyUI's own order. A template
    listed in two categories is given once."""
    version = version_tuple(about(base, force)["version"])
    out, seen = [], set()
    for category in _cached(base, "/templates/index.json", force):
        for t in category.get("templates") or []:
            name, kind = t.get("name"), t.get("mediaType")
            if not name or name in seen:
                continue
            kind = _kind(t, category)
            if kind is None:
                continue
            seen.add(name)
            needs = t.get("minComfyUIVersion")
            out.append({"name": name, "title": t.get("title") or name, "description": t.get("description") or "",
                        "kind": kind, "paid": is_paid(t), "models": t.get("models") or [],
                        "size_gb": round((t.get("size") or 0) / 1024 ** 3, 1),
                        "needs_version": needs if needs and version and version_tuple(needs) > version else None})
    return out


def _kind(t, category):
    """"video", "image" or None. mediaType is only the thumbnail's (a video
    template can have a picture there), so the category and outputs go first."""
    outputs = {o.get("mediaType") for o in (t.get("io") or {}).get("outputs") or []}
    for kind in ("video", "image"):
        if category.get("type") == kind or kind in outputs:
            return kind
    return None


def is_paid(t):
    """Run by a company's servers on Comfy credits. The index has no flag
    of its own for it."""
    return "API" in (t.get("tags") or []) or (t.get("openSource") is False and not t.get("size"))


def template(base, name, force=False):
    if not re.fullmatch(r"[\w.\-]+", name or ""):
        raise ComfyError("No such template.")
    return _cached(base, f"/templates/{urllib.parse.quote(name)}.json", force)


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


def _same_file(a, b):
    return a.replace("\\", "/").rsplit("/", 1)[-1].lower() == b.replace("\\", "/").rsplit("/", 1)[-1].lower()


def needs(base, name, force=False):
    """What a template still needs: node types ComfyUI doesn't have, and the
    model files it names, each with whether it is there."""
    workflow, types = template(base, name, force), node_types(base, force)
    missing_nodes, files, paid, pictures = set(), {}, False, 0
    for n in _all_nodes(workflow):
        kind = n.get("type")
        if kind in NOTE_TYPES or kind in ("Reroute", "PrimitiveNode"):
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
    """A seed is followed by what happens to it after a run: no input."""
    if values and values[0] in CONTROL_VALUES and (
            name.rsplit(".", 1)[-1] in SEED_FIELDS or _options(spec).get("control_after_generate")):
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
        out = {k: v for k, v in saved.items() if k in fields}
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

    def __init__(self, data, graphs, prefix="", parent=None, instance=None):
        self.data, self.graphs, self.prefix = data, graphs, prefix
        self.parent, self.instance = parent, instance
        self.nodes = {n["id"]: n for n in data.get("nodes") or []}
        self.links = _links(data)
        self.inner = {n["id"]: _Graph(graphs[n["type"]], graphs, f"{prefix}{n['id']}:", self, n)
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
        if origin in self.inner:
            return self.inner[origin].result(slot)
        return ("node", f"{self.prefix}{origin}", slot)

    def _outside(self, slot):
        port = (self.data.get("inputs") or [])[slot]
        given = next((i for i in self.instance.get("inputs") or [] if i.get("name") == port.get("name")), None)
        if given is None:
            return None
        if given.get("link") is not None:
            return self.parent.source(given["link"])
        if given.get("widget"):
            values = _instance_values(self.instance)
            if given["name"] in values:
                return ("value", values[given["name"]])
        return None

    def _through(self, node, slot):
        """A bypassed node hands on its input of the same type."""
        outputs, inputs = node.get("outputs") or [], node.get("inputs") or []
        kind = outputs[slot].get("type") if slot < len(outputs) else None
        same = [i for i in inputs if i.get("type") == kind and i.get("link") is not None]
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

    def write(self, types, made, out):
        for node in self.nodes.values():
            kind = node["type"]
            if node.get("mode") in (MUTED, BYPASSED) or kind in NOTE_TYPES or kind in ("Reroute", "PrimitiveNode"):
                continue
            if node["id"] in self.inner:
                self.inner[node["id"]].write(types, made, out)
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
                if have < ((_options(spec).get("template") or {}).get("min") or 0):
                    gone[full] = spec
            elif full not in inputs:
                gone[full] = spec
            elif _is_dynamic(spec, "DYNAMICCOMBO"):
                for option in _options(spec).get("options") or []:
                    if option.get("key") == inputs[full]:
                        todo.append((full + ".", (option.get("inputs") or {}).get("required") or {}))
    return gone


def to_api(workflow, types):
    """A template as ComfyUI's API takes it. Raises ComfyError, naming the
    node, when it would be incomplete or a value can't be right."""
    graphs = {g["id"]: g for g in (workflow.get("definitions") or {}).get("subgraphs") or []}
    out, made = {}, made_types(types)
    _Graph(workflow, graphs).write(types, made, out)
    for node_id, node in list(out.items()):
        info, name = types[node["class_type"]], f"{node['_meta']['title']} ({node_id})"
        gone = _gaps(node, info)
        # A viewer (compare two pictures) only shows things on ComfyUI's own
        # page, and what is set in it is never saved.
        if gone and info.get("output_node") and not info.get("output") and all(
                _is_widget(spec, made) and _kind_of(spec) not in WIDGET_TYPES for spec in gone.values()):
            del out[node_id]
            continue
        if gone:
            raise ComfyError(f"{name} would miss {', '.join(gone)}.")
        for key, spec in _flat(_fields(info), node["inputs"]).items():
            value = node["inputs"].get(key)
            if value is None or (isinstance(value, list) and len(value) == 2 and str(value[0]) in out):
                continue
            choices = _choices(spec)
            if _is_file(value) and value not in choices:
                # The same file, in a folder of its own on this ComfyUI.
                node["inputs"][key] = next((c for c in choices if isinstance(c, str) and _same_file(c, value)), value)
            elif _wrong(spec, value):
                raise ComfyError(f"{name} can't have {str(value)[:60]!r} as its {key}.")
    if not any(types[n["class_type"]].get("output_node") for n in out.values()):
        raise ComfyError("This template saves nothing.")
    return out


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
