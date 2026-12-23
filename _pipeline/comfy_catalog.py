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


def _is_widget(spec):
    kind = spec[0] if isinstance(spec, list) and spec else None
    return isinstance(kind, list) or kind in WIDGET_TYPES or str(kind).startswith("COMFY_DYNAMICCOMBO")


def _widget_values(node, info):
    """{input: value} for what is typed into a node. The saved values are
    only a list; the names come from the node's own inputs, or, in older
    files that leave those out, from the node type. A seed is followed by
    what happens to it after a run, which is no input."""
    saved = node.get("widgets_values")
    if isinstance(saved, dict):
        return {k: v for k, v in saved.items() if k in _fields(info)}
    names = [i["widget"].get("name") or i["name"] for i in node.get("inputs") or [] if i.get("widget")]
    if not names:
        linked = {i["name"] for i in node.get("inputs") or []}
        names = [k for k, spec in _fields(info).items() if _is_widget(spec) and k not in linked]
    out, values = {}, list(saved or [])
    for name in names:
        if not values:
            break
        out[name] = values.pop(0)
        if name.rsplit(".", 1)[-1] in SEED_FIELDS and values and values[0] in CONTROL_VALUES:
            values.pop(0)
    return out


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
            values = _widget_values(self.instance, None)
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

    def write(self, types, out):
        for node in self.nodes.values():
            kind = node["type"]
            if node.get("mode") in (MUTED, BYPASSED) or kind in NOTE_TYPES or kind in ("Reroute", "PrimitiveNode"):
                continue
            if node["id"] in self.inner:
                self.inner[node["id"]].write(types, out)
                continue
            if kind not in types:
                raise ComfyError(f"ComfyUI doesn't have {kind}, which this template uses.")
            inputs = _widget_values(node, types[kind])
            for given in node.get("inputs") or []:
                found = self.source(given.get("link"))
                if found:
                    inputs[given["name"]] = found[1] if found[0] == "value" else [found[1], found[2]]
            out[f"{self.prefix}{node['id']}"] = {
                "class_type": kind, "_meta": {"title": node.get("title") or kind}, "inputs": inputs}


def to_api(workflow, types):
    """A template as ComfyUI's API takes it. Raises ComfyError, naming the
    node, when an input it must have would be left out."""
    graphs = {g["id"]: g for g in (workflow.get("definitions") or {}).get("subgraphs") or []}
    out = {}
    _Graph(workflow, graphs).write(types, out)
    for node_id, node in out.items():
        required = ((types[node["class_type"]].get("input") or {}).get("required") or {})
        gone = [k for k in required if k not in node["inputs"]]
        if gone:
            raise ComfyError(f"{node['_meta']['title']} ({node_id}) would miss {', '.join(gone)}.")
    if not out:
        raise ComfyError("This template has nothing to run.")
    return out
