"""
Render one Dream video through the locally running ComfyUI LTX-2.3 T2V fp8
"default" workflow, validate it, and file it into the Dreams folder
following the Dream #47 convention.

Usage:
    python generate_dream.py --spec spec.json

spec.json: {
  "number": 48,
  "title": "Some Title",
  "positive_prompt": "full script text with [NARRATION] \"...\" lines",
  "negative_prompt": "comma separated negative terms",
  "description": "two short paragraphs for the YouTube description",
  "tags": "comma,separated,tag,list",
  "workflow": "fp8_t2v"
}

"workflow" is optional -- defaults to "fp8_t2v" (see DEFAULT_WORKFLOW
below), the fp8-scaled text-to-video graph. The other supported values are
"i2v" (image-to-video, same GGUF checkpoint stack, rectified from a fp8
ComfyUI template): when set, the spec must also have "image_path" (a
reference start-frame image, path relative to the project folder).
positive_prompt/negative_prompt are used for every workflow, i2v included
-- there is no separate i2v-only prompt field. See dream_step.py's
do_rework / find_reference_image for how a spec gets switched into i2v
mode: the user drops an image into an already-rendered Dream's folder and
asks for a rework.

The graph is submitted EXACTLY as authored; only the two prompt text fields
are replaced. Seeds default to the graph's saved values; pass --randomize-seeds
for variation or --seeds A,B to reproduce a specific render.

Prints one JSON line to stdout: {"ok": bool, "path": str, "duration": float, "error": str|null}
"""
import argparse
import base64
import copy
import http.client
import json
import os
import random
import re
import shutil
import sys
import time
import traceback
import urllib.request
import urllib.error
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path

import av

import dream_step
import gemini_image

# Vision-model review text routinely contains characters (em dashes, curly
# quotes, arrows) that Windows console's default cp1252 codepage can't
# encode -- confirmed crashing a real render mid-run on a lone "->" arrow
# in a PASS verdict's own text. Force UTF-8 stdout so print() never dies
# on vision-model output.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Both vision review functions below delegate to dream_step._vision_query,
# which picks the actual backend (Ollama/Gemini/Claude API) from
# config.json's vision_backend -- the qwen3-vl thinking-model context-
# sizing workaround (VISION_OPTIONS) lives there, next to the Ollama
# call it applies to, not duplicated here.
MAX_IMAGE_RETRIES = 2  # extra attempts beyond the first, so 3 total tries max per image


def review_image_against_description(image_path, intended_description):
    """Ask the local vision model whether a generated still image actually
    matches what it was supposed to show. Returns (passed, response_text)
    -- passed is best-effort (the PASS/FAIL label itself is noisy on this
    small local model, confirmed by direct testing: identical image
    content got different verdicts depending on prompt phrasing), but the
    descriptive text is consistently accurate, so a caller that logs the
    full response (not just the boolean) still gets the real signal even
    when the label is wrong. Returns (None, error_message) if the vision
    model can't be reached -- callers should treat that as "couldn't
    check," not as a failure."""
    prompt = (f"This image is supposed to show exactly this: {intended_description!r} "
              f"Does the image actually match that description? Describe exactly what "
              f"you see, note any mismatch (wrong/missing body parts, wrong action, "
              f"wrong side of any barrier/divide, deformed or hybrid anatomy, wrong art "
              f"style), and end your reply with the single word PASS or FAIL.")
    b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    try:
        text = dream_step._vision_query(prompt, [b64])
    except Exception as e:
        return None, f"vision review unreachable ({e})"
    # Last non-empty line is where the model was told to put its verdict.
    last_line = next((l for l in reversed(text.strip().splitlines()) if l.strip()), "")
    passed = "FAIL" not in last_line.upper()
    return passed, text


def review_keyframe_pair(reference_path, reference_role, new_path, new_role, delta_description, story_context=None):
    """Compare a newly generated keyframe against the reference (first)
    frame it's conditioned on, structured as a pairwise challenge rather
    than a vague "are these consistent" question.

    A structured, itemized yes/no checklist per named element scores far
    more reliably on this model than a holistic "are these consistent"
    question, which tends to answer PASS even on images with clear
    defects -- do not simplify this prompt back to that holistic framing.

    Pairwise comparison (2 images at a time) is used because this model's
    /api/generate can return an EMPTY response for 3 images + a long
    prompt in one call.

    A terse delta_description alone ("maintain everything, but the goat
    argues more") makes the model flag STORY-INTENDED changes (a
    fence breaking, a duck's secret being revealed mid-scene) as
    defects, since nothing told it those changes were expected.
    story_context -- the full positive_prompt/story beat for
    this Dream -- gives the model enough to tell "intended story
    progression" apart from "unwanted drift," so pass it whenever
    it's available instead of the delta line alone.

    Question 1's identical-object check explicitly excludes "objects the
    delta/story names as changing" -- without that exception, a Tale
    where the story's own action destroys a fixed object (a goat
    shattering a fence) would auto-fail, since the object itself is the
    thing that's SUPPOSED to change but the question wouldn't otherwise
    carve out that case. The exception is scoped narrowly (only objects
    the delta/story actually names) so genuine unrelated drift -- fur
    color shifting, an unmentioned object appearing -- still gets flagged.

    The original 4 questions only check "did anything UNWANTED change,"
    never "did the WANTED change actually happen" -- an intended
    positional/spatial change (e.g. a character ending up on the far
    side of a fence) could fail to occur while every other question
    still answers cleanly PASS, since nothing else drifted and no
    unwanted object showed up. Question 5 explicitly verifies the
    delta's own intended change actually occurred, not just that
    nothing extra broke."""
    context_line = (
        f"For context, here is the full story action across all three keyframes: "
        f"{story_context!r} -- treat anything explicitly described there as an "
        f"EXPECTED change, not a defect.\n" if story_context else "")
    prompt = (
        f"The FIRST image attached is keyframe '{reference_role}' of an fml2v video "
        f"generation. The SECOND image attached is keyframe '{new_role}' of the SAME "
        f"video, which was supposed to: {delta_description!r} -- meaning everything "
        f"else (the setting, any fixed objects like a fence or gap, the main subject's "
        f"identity and appearance) should be UNCHANGED from the first image, ONLY "
        f"that specific thing (and anything the story context below also names) "
        f"should differ.\n"
        f"{context_line}"
        f"Answer each question with YES or NO, then a final verdict:\n"
        f"1. EXCLUDING any object that the delta or story context above explicitly "
        f"says changes (e.g. a fence that's stated to break/disintegrate), is every "
        f"OTHER fixed object (background structures, furniture, unrelated scenery) "
        f"identical in position, size, and shape between the two images?\n"
        f"2. Is the background/setting (plants, terrain, other scenery not named as "
        f"changing) identical between the two images?\n"
        f"3. Is it clearly the exact same main subject (person, animal, creature or "
        f"object), with the same look (fur, skin, clothing, colouring, markings), in both images?\n"
        f"4. Beyond what the delta/story explicitly describes, did anything else "
        f"shift (new objects appearing, unrelated background changes)?\n"
        f"5. Does the SECOND image actually show the specific change described in "
        f"{delta_description!r}? (If the delta describes a change in POSITION or "
        f"SIDE of something, e.g. moving to the opposite side of a barrier -- check "
        f"this literally and strictly: if the subject still looks like it's in the "
        f"same place/side as the first image, or the pose changed but the location "
        f"didn't, answer NO here even if everything else looks fine.)\n"
        f"If you answered NO to question 1, 2, 3, or 5, or YES to question 4, the "
        f"final verdict is FAIL. Otherwise the verdict is PASS. List what you "
        f"observed for each question, then end your answer with the single word "
        f"PASS or FAIL.")
    b64_ref = base64.b64encode(reference_path.read_bytes()).decode("utf-8")
    b64_new = base64.b64encode(new_path.read_bytes()).decode("utf-8")
    try:
        text = dream_step._vision_query(prompt, [b64_ref, b64_new])
    except Exception as e:
        return None, f"vision review unreachable ({e})"
    if not text.strip():
        return None, "vision review returned an empty response"
    last_line = next((l for l in reversed(text.strip().splitlines()) if l.strip()), "")
    passed = "FAIL" not in last_line.upper()
    return passed, text


PIPELINE_DIR = Path(__file__).resolve().parent
# DREAMS_DIR/INDEX_PATH are project-specific and NOT known until --spec is
# parsed in main() -- the project folder is the GRANDPARENT of the spec file
# (spec lives in <project>/_data/spec_NNN.json; index.json lives alongside it
# in _data/; rendered output folders go directly in <project>/, not in
# _data/, so the project folder isn't a mix of video output and JSON). This
# is what lets _pipeline stay shared/content-agnostic across multiple
# concurrent projects without any of them colliding.
DREAMS_DIR = None
INDEX_PATH = None

# The only supported workflow -- the user's own proven, tested graph.
WORKFLOWS = {
    # There is no "gguf12gb" entry here; workflow_api_gguf12gb.json does not
    # exist on disk. Comments elsewhere in this file still reference
    # "gguf12gb" by name as context for other workflows' hardcoded values
    # (they matched its node layout); those references are accurate context,
    # not a sign the workflow itself still exists.
    #
    # Image-to-video: same GGUF checkpoint/CLIP/VAE stack as gguf12gb used,
    # output size/length hardcoded to match gguf12gb exactly (512x896, 588
    # frames @24fps) so a Dream looks the same regardless of which workflow
    # rendered it. Used ONLY when a spec has an "image_path" (see do_rework's
    # image-detection in dream_step.py) -- renders from the spec's normal
    # positive_prompt/negative_prompt, same as every other workflow. A
    # separate i2v_positive_prompt/i2v_negative_prompt field does not exist
    # here: keeping prompt content in one field avoids a second place it
    # could silently go stale relative to the other.
    "i2v": {
        "path": PIPELINE_DIR / "workflow_api_i2v.json",
        "positive": "320:319", "negative": "320:313", "seeds": ["320:276", "320:277"],
        # 320:319 is a PrimitiveStringMultiline ("value"), NOT a
        # CLIPTextEncode ("text") like every other prompt node in this
        # pipeline -- missing this field type distinction causes i2v renders
        # to silently ignore the real prompt (see build_prompt).
        "positive_field": "value",
        "image_node": "269", "image_field": "image",
        # Node "320:323" is a ComfyMathExpression hardcoded to the constant
        # "588" (see the size/length rework in session notes) -- the ONE
        # isolated frame-count control point in this graph, same role as
        # gguf12gb's node "112" but a different field type (see
        # build_prompt's length_field handling). Not currently used by any
        # render path (multi-keyframe i2v was tried and abandoned -- see
        # session notes -- stitching separate generations together produced
        # a different voice/style per clip that never tied together), kept
        # only in case a single-image i2v render ever needs a non-default
        # length.
        "length_node": "320:323", "length_field": "expression", "fps": 24,
        "width_node": "320:312", "height_node": "320:299",
    },
    # fp8 text-to-video: same LTX-2.3 model family as gguf12gb, but using the
    # fp8-scaled unet (no GGUF dequantization overhead) instead of the
    # Q4_K_M GGUF checkpoint. Added to sidestep a severe, unexplained
    # per-step slowdown observed in gguf12gb this session (renders that
    # normally took ~3 minutes were taking 15-155 minutes, with nvidia-smi
    # showing VRAM maxed but low power draw -- a memory-bound thrashing
    # signature) that a full reboot and disabling newly-installed custom
    # node packs did not resolve. Only the single distilled LoRA at
    # strength 0.5 is active (matching gguf12gb's convention); output
    # size/length hardcoded to match gguf12gb exactly (512x896, 588 frames
    # @24fps) so a Dream looks the same regardless of which workflow
    # rendered it. Confirmed working via a direct ComfyUI API test at full
    # resolution/length before being wired in here.
    "fp8_t2v": {
        "path": PIPELINE_DIR / "workflow_api_fp8_t2v.json",
        "positive": "121", "negative": "110", "seeds": ["114", "115"],
        "length_node": "112", "fps": 24,
        # Both width and height live on the SAME node (EmptyImage "111"),
        "width_node": "111", "width_field": "width",
        "height_node": "111", "height_field": "height",
    },
    # First-Middle-Last multi-keyframe i2v: three reference stills (first
    # frame, middle/action frame, last frame) instead of one -- lets the
    # model see both the "before" and "after" state of a hard-to-animate
    # action (e.g. a chameleon's tongue strike, a fence breaking) instead
    # of inferring it from text alone. Same fp8-distilled checkpoint family
    # as fp8_t2v (used directly as the base checkpoint here, no separate
    # LoRA needed -- confirmed the Power Lora Loader node in this graph is
    # intentionally empty). Only reached via dream_step.py's do_rework: the
    # user drops exactly three images named 1/2/3 into an already-rendered
    # Dream's folder (see find_reference_images) and the spec is set up
    # with "workflow": "fml2v" plus the fml2v_* fields below. The graph's
    # own prompt-enhancer switch is baked OFF (node 2082) so the spec's
    # exact wording is used verbatim, not silently rewritten by an LLM.
    "fml2v": {
        "path": PIPELINE_DIR / "workflow_api_fml2v.json",
        "positive": "2103", "positive_field": "value",
        "negative": "11", "seeds": ["14", "15"],
        # Three separate LoadImage nodes, one per keyframe role -- see
        # build_prompt's image_filenames handling (plural, unlike i2v's
        # single image_node/image_field).
        "image_nodes": {"first": "45", "middle": "47", "last": "2172"},
        "image_field": "image",
        # Per-keyframe guide strength (PrimitiveFloat "value" nodes feeding
        # LTXVAddGuideMulti's strength_1/2/3). "first"/"last" each drive both
        # sampling stages; "middle" only feeds the second (refinement) stage
        # -- that's a property of the graph itself, not this mapping. Spec's
        # optional "fml2v_guide_strengths" (partial dict, e.g. {"middle": 0.7})
        # overrides the graph's own saved defaults; any role left unset keeps
        # the graph's value untouched, same convention as seeds.
        "strength_nodes": {"first": "2110", "middle": "2278", "last": "2108"},
        "strength_field": "value",
        # This graph's length control (node 2078) is in SECONDS directly
        # (unlike i2v/fp8_t2v's raw frame count) -- length_unit="seconds"
        # tells build_prompt to write the target duration straight through
        # rather than computing a frame count via the granularity formula.
        "length_node": "2078", "length_unit": "seconds",
        "width_node": "2080", "height_node": "2079",
    },
    # Flux2-based still-image generator used ONLY by generate_keyframes to
    # auto-create the fml2v workflow's three keyframe images from a script,
    # when the user hasn't manually dropped in 1/2/3 images themselves.
    # Structurally an image-reference/I2I graph (always needs a loaded
    # source image for its ReferenceLatent conditioning) rather than a pure
    # text-only T2I -- for the first frame, generate_keyframes feeds it a
    # neutral blank placeholder image instead of a real prior frame, which
    # lets the text prompt dominate. No negative-prompt node (Flux-family
    # models don't use classifier-free negative guidance the way LTX does).
    # Output size hardcoded to 512x896 to match the video workflows exactly,
    # decoupled from whatever reference image is loaded so it's always our
    # standard regardless of that image's own dimensions.
    "t2i_i2i": {
        "path": PIPELINE_DIR / "workflow_api_t2i_flux2.json",
        "positive": "68:6", "negative": None,
        "seeds": ["68:25"],
        "image_node": "118", "image_field": "image",
    },
}
# workflow_api_fp8_t2v.json -- do not "improve" it.
DEFAULT_WORKFLOW = "fp8_t2v"


def load_workflow_template(workflow_name, workflow_id=None):
    """Load a workflow's JSON graph AND confirm every node ID this
    pipeline's WORKFLOWS config expects (positive/negative/image_node/
    length_node/seeds/image_nodes/strength_nodes) actually exists as a
    top-level key in it. Node IDs are fixed, hand-recorded strings (see
    WORKFLOWS above) -- if the graph is ever re-exported from ComfyUI
    (even a trivial resave in a newer version), those IDs can silently
    shift, and prompt[stale_id] would either KeyError deep
    inside build_prompt with no context, or -- if a stale ID happened to
    collide with an unrelated node -- write the prompt into the WRONG
    node and render successfully with silently wrong content. Failing
    here, once, with every mismatched ID named up front, replaces both
    failure modes with one clear message pointing at the actual cause."""
    if workflow_name not in WORKFLOWS:
        raise SystemExit(f"[generate_dream] unknown workflow '{workflow_name}', "
                          f"choose from {sorted(WORKFLOWS)}")
    workflow_cfg = WORKFLOWS[workflow_name]
    # The workflow the script names; one that names none uses the file once
    # made active for its type, or the one that came with the tool.
    workflow_type = dream_step.WORKFLOW_TO_TYPE.get(workflow_name)
    if workflow_type:
        active_filename, active_entry = dream_step.active_custom_workflow_for_type(workflow_type)
        if workflow_id:     # the one picked for this video (F60)
            chosen = dream_step.chosen_workflow({"workflow": workflow_name, "workflow_id": workflow_id})
            if chosen is None:
                raise SystemExit("[generate_dream] the workflow this video was made for is no longer in this tool. "
                                 "Pick another one on its page.")
            active_filename, active_entry = chosen["id"], dream_step.load_custom_workflows().get(chosen["id"])
        if active_entry:
            workflow_cfg = {k: v for k, v in active_entry.items() if k not in ("type", "active")}
            workflow_cfg["path"] = dream_step.workflow_file(active_filename)
    path = workflow_cfg["path"]
    if not path.exists():
        raise SystemExit(
            f"[generate_dream] workflow '{workflow_name}' is configured to load "
            f"{path}, but that file doesn't exist. If this pipeline was just moved "
            f"to a new machine, make sure every workflow_api_*.json referenced in "
            f"WORKFLOWS (generate_dream.py) was copied along with it.")
    template = json.loads(path.read_text(encoding="utf-8"))
    expected_ids = []
    for key in ("positive", "negative", "image_node", "length_node"):
        v = workflow_cfg.get(key)
        if v:
            expected_ids.append(v)
    expected_ids.extend(workflow_cfg.get("seeds") or [])
    expected_ids.extend((workflow_cfg.get("image_nodes") or {}).values())
    expected_ids.extend((workflow_cfg.get("strength_nodes") or {}).values())
    missing = [nid for nid in expected_ids if nid not in template]
    if missing:
        raise SystemExit(
            f"[generate_dream] workflow '{workflow_name}' ({path.name}) is missing "
            f"node ID(s) {missing} that this pipeline's WORKFLOWS config expects. "
            f"This usually means the graph was re-exported/resaved from ComfyUI and "
            f"its node IDs shifted -- re-run convert_workflow_to_api.py on a fresh "
            f"export and update the matching WORKFLOWS entry's node IDs in "
            f"generate_dream.py, or restore the previously-working {path.name}.")
    if workflow_cfg.get("fit"):
        import comfy_wiring
        seconds, most = dream_step.project_render_settings()[2], comfy_wiring.longest(workflow_cfg)
        if most is not None and most < duration_band(seconds)[0]:
            raise SystemExit(f"[generate_dream] {workflow_cfg.get('title') or path.name} makes videos of up to "
                             f"{most:g} s, and this project's are {seconds} s. Pick another workflow.")
    return workflow_cfg, template

# NOTE: there is deliberately no auto-appended negative prompt. The spec's
# negative_prompt is submitted verbatim. Anything the render needs belongs in
# the spec where it is visible, not injected here.

CANDIDATE_PORTS = [8188, 8000, 8300]
CONFIGURED_PORT_HEAD_START_S = 1
MAX_ATTEMPTS = 2


def duration_band(target_s):
    """The lengths a finished video may have for a project whose clips are
    target_s long: a quarter either side. It was a fixed 18-30 s, the band
    around the 24 s the pipeline started with, so every render of a
    project set to 60 s or longer was thrown away as broken."""
    return 0.75 * target_s, 1.25 * target_s


# --- When ComfyUI does not answer ----------------------------------------
#
# ComfyUI runs on another machine and sometimes stops answering for a
# minute, also in the middle of a render (#144, December 2026, twice; a
# slow answer once ended a batch of four). The job usually survives that,
# and if it doesn't, the same job can be sent again. So an unanswered call
# is never by itself a reason to give up.

# How long to wait for ComfyUI to answer again. Short by default, for
# someone waiting for one picture; a render (main) is more patient.
PATIENCE_S = 20
RENDER_PATIENCE_S = 600
PING_EVERY_S = 3
# How often one job is sent again when ComfyUI came back without it.
MAX_RESENDS = 3


class ComfyUINotAnswering(RuntimeError):
    """ComfyUI stayed silent for longer than PATIENCE_S."""


class JobStopped(RuntimeError):
    """The human cancelled, so nothing may be tried again."""


class WorkflowFailed(RuntimeError):
    """ComfyUI ran the job and a step of it failed. The same job fails the
    same way again, so it isn't sent a second time: #147 kept showing as
    rendering while its second try ran out of memory too (23 Dec 2026)."""

    def __init__(self, status):
        super().__init__(_comfyui_error_text(status))
        self.out_of_memory = _ran_out_of_memory(status)
        self.step = str((_execution_error(status) or {}).get("node_id") or "")


class _JobLost(RuntimeError):
    """ComfyUI answers, but no longer knows the job: it was restarted."""


class UnusableVideo(RuntimeError):
    """A video came out, but not one that can be used."""


def _is_no_answer(error):
    """Whether a failed call means "nobody answered" rather than "ComfyUI
    said no". 502-504 come from a proxy in front of a ComfyUI that is down."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code in (502, 503, 504)
    return isinstance(error, (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException))


def _reason(error):
    return str(getattr(error, "reason", None) or error) or type(error).__name__


def _took(seconds):
    seconds = round(seconds)
    return f"{seconds // 60} min {seconds % 60} s" if seconds >= 60 else f"{seconds} s"


def _stop_requested():
    """Cancel in the web UI. It interrupts ComfyUI itself, but that never
    arrives while ComfyUI is unreachable and means nothing between two
    tries, so dream_step.run_render also leaves this process a file."""
    path = os.environ.get("DREAM_PIPELINE_STOP_FILE")
    return bool(path) and os.path.exists(path)


_stage = None


def set_stage(name):
    """Tell the web UI which step is running (it reads these lines)."""
    global _stage
    _stage = name
    print(f"[generate_dream] stage: {name}", flush=True)


def _wait_for_answer(ping, error, since):
    """Wait until ping() gets an answer. since: when this outage started,
    None for a new one. Returns that time, so a call that keeps failing
    while ComfyUI does answer pings still runs out of patience."""
    if since is None:
        since = time.monotonic()
        print("[generate_dream] stage: waiting for ComfyUI", flush=True)
        print(f"[generate_dream] ComfyUI is not answering ({_reason(error)}). "
              f"Waiting up to {_took(PATIENCE_S)} for it...", flush=True)
    while True:
        if _stop_requested():
            raise JobStopped("cancelled")
        if time.monotonic() - since > PATIENCE_S:
            raise ComfyUINotAnswering(f"ComfyUI (the GPU machine) did not answer for {_took(PATIENCE_S)}: "
                                      f"{_reason(error)}")
        time.sleep(PING_EVERY_S)
        try:
            ping()
            return since
        except Exception as e:
            if not _is_no_answer(e):
                return since
            error = e


def _answered(since):
    if since is not None:
        print(f"[generate_dream] ComfyUI answers again after {_took(time.monotonic() - since)}.", flush=True)
        if _stage:
            print(f"[generate_dream] stage: {_stage}", flush=True)


def _get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _ask_comfyui(comfyui_base, call):
    """Run one call that is safe to repeat, waiting out an outage."""
    since = None
    while True:
        try:
            result = call()
        except Exception as e:
            if not _is_no_answer(e):
                raise
            since = _wait_for_answer(lambda: _get_json(f"{comfyui_base}/queue", 5), e, since)
        else:
            _answered(since)
            return result


def probe_comfyui():
    """One look for a ComfyUI that answers: its full base URL
    ("http://host:port"), or raises ConnectionError.

    Not just a bare port -- hardcoding "http://127.0.0.1:{port}" would
    silently ignore the configured comfyui_url from config.json (which
    every OTHER part of this pipeline -- web_ui.py, vram_guard.py --
    already honors) and make a remote ComfyUI (comfyui_url pointing at a
    different host) unreachable outright, regardless of what Settings
    said. Derives the host from the configured comfyui_url, then probes
    CANDIDATE_PORTS against THAT host (configured port tried first), so
    it stays robust to the exact port drifting without needing
    comfyui_url to be byte-perfect.

    The other ports are asked only when the configured one fails or takes
    longer than CONFIGURED_PORT_HEAD_START_S: another program may own them
    (a Whisper server on 8300 logged thousands of our requests). Then all at
    once: a machine that is switched off lets each port run into its
    time-out, and someone is waiting for the answer."""
    cfg = dream_step.load_config()
    parsed = urllib.parse.urlparse(cfg["comfyui_url"])
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    ports = ([parsed.port] if parsed.port else []) + [p for p in CANDIDATE_PORTS if p != parsed.port]

    def look(port):
        base = f"{scheme}://{host}:{port}"
        try:
            with urllib.request.urlopen(f"{base}/system_stats", timeout=3) as r:
                return (base, None) if r.status == 200 else (None, f"HTTP {r.status}")
        except Exception as e:
            return None, _reason(e)
    pool = ThreadPoolExecutor(len(ports))
    looks = [pool.submit(look, port) for port in ports[:1]]
    if parsed.port:
        try:
            if looks[0].result(CONFIGURED_PORT_HEAD_START_S)[0]:
                ports = ports[:1]
        except FutureTimeout:
            pass
    looks += [pool.submit(look, port) for port in ports[1:]]
    pool.shutdown(wait=False)
    for found in looks:  # in order, so the configured port wins
        base, why = found.result()
        if base:
            return base
    raise ConnectionError(f"{looks[0].result()[1]} ({host}, ports {', '.join(map(str, ports))})")


def find_comfyui_base_url():
    """probe_comfyui, waiting out an outage."""
    try:
        return probe_comfyui()
    except ConnectionError as e:
        found = []
        since = _wait_for_answer(lambda: found.append(probe_comfyui()), e, None)
        _answered(since)
        return found[0]


def get_episode_label(data_dir):
    """Output folders are named '<label> #N <title>' -- the label defaults
    to 'Dream' but is configurable per-project via that project's
    upload_template.json ('episode_label'), since not every project is
    about dreams (e.g. a comedy project might use 'Tale')."""
    template_path = data_dir / "youtube" / "upload_template.json"
    if template_path.exists():
        try:
            template = json.loads(template_path.read_text(encoding="utf-8"))
            return template.get("episode_label", "Dream")
        except Exception:
            pass
    return "Dream"


def sanitize_filename(name):
    # Every CURRENT call site passes a string that already includes a
    # numbered prefix (e.g.
    # f"Dream #{number} {title}"), so in practice the combined result can't
    # collapse to empty even when title itself is nothing but forbidden/dot
    # characters -- but this function has no guarantee of that shape, and
    # nothing stops a future caller from passing just a raw title. Without
    # this fallback, an all-bad-character input strips to "", and
    # DREAMS_ROOT / "" resolves to DREAMS_ROOT itself -- the same
    # empty-folder-name collapse _validate_project_folder_name (dream_step.py)
    # already guards against for project names, just missing here.
    bad = '<>:"/\\|?*'
    out = "".join(c for c in name if c not in bad)
    out = out.strip().rstrip(".")
    return out or "untitled"


# Must match dream_step.py's own _FALLBACK_RENDER_WIDTH/HEIGHT/DURATION_S
# -- these are what every current workflow_api_*.json already has baked
# in. apply_render_settings only ever writes to a node when a project's
# own Duration:/Resolution: (CREATIVE.md) differs from these, so a
# project that's never set them changes NOTHING about existing render
# behavior ("set the default to what it is already").
_DEFAULT_RENDER_WIDTH = 512
_DEFAULT_RENDER_HEIGHT = 896
_DEFAULT_RENDER_DURATION_S = 24


def apply_render_settings(prompt, workflow_cfg, guide_strengths=None):
    """Overrides a workflow graph's own width/height/length nodes to match
    the current PROJECT's own Duration:/Resolution: settings (see
    dream_step.project_render_settings(); this lives in per-project
    CREATIVE.md rather than a global config.json Settings field since
    render size/length is a per-channel decision, not a pipeline-wide
    one) -- but
    ONLY when a value differs from this pipeline's long-standing default
    (_DEFAULT_RENDER_*), so a project that's never set these gets
    byte-identical behavior to before this existed. workflow_cfg's
    width_node/height_node/length_node (see WORKFLOWS above) are optional
    per workflow -- silently does nothing for a dimension a given
    workflow hasn't wired up.

    Frame-count math for length_node when length_unit isn't "seconds"
    (i2v/fp8_t2v, which take a raw frame count, not seconds) uses the
    SAME granularity formula fml2v's own graph already relies on
    internally (round to the nearest 8k+1 frames) -- the one formula in
    this codebase actually validated against this LTX build, rather than
    inventing a second one. NOTE: this does NOT reproduce the exact
    frame count (588) these graphs shipped with for their own ~24s
    default -- that's fine, since the default-duration case never
    reaches this branch at all (returns before computing anything)."""
    width, height, duration_s_int = dream_step.project_render_settings()
    duration_s = float(duration_s_int)
    if workflow_cfg.get("fit"):
        # A ComfyUI template: made for another size and length than ours,
        # so these are always written.
        import comfy_wiring
        comfy_wiring.apply(prompt, workflow_cfg, width, height, duration_s, guide_strengths)
        return

    width_node = workflow_cfg.get("width_node")
    if width_node and width != _DEFAULT_RENDER_WIDTH:
        prompt[width_node]["inputs"][workflow_cfg.get("width_field", "value")] = width

    height_node = workflow_cfg.get("height_node")
    if height_node and height != _DEFAULT_RENDER_HEIGHT:
        prompt[height_node]["inputs"][workflow_cfg.get("height_field", "value")] = height

    length_node = workflow_cfg.get("length_node")
    if length_node and duration_s != _DEFAULT_RENDER_DURATION_S:
        length_field = workflow_cfg.get("length_field", "value")
        if workflow_cfg.get("length_unit") == "seconds":
            prompt[length_node]["inputs"][length_field] = duration_s
        else:
            fps = workflow_cfg.get("fps", 24)
            frames = ((round((duration_s * fps - 1) / 8)) * 8) + 1
            value = str(frames) if length_field == "expression" else frames
            prompt[length_node]["inputs"][length_field] = value


def build_prompt(template, workflow_cfg, positive_prompt, negative_prompt,
                 seeds=None, randomize_seeds=False,
                 image_filename=None, image_filenames=None, guide_strengths=None, settings=None):
    """Submit the workflow graph EXACTLY as authored, changing only the two
    prompt text fields (and, only for i2v, the single isolated LoadImage
    node -- see run_once). Nothing else is touched -- no appended negative
    terms, no seed randomisation by default -- because silently altering
    the graph made render results impossible to reason about.

    seeds:           explicit list of ints to use (overrides the graph's own)
    randomize_seeds: opt in to fresh random seeds for variation
    image_filename:  filename (already present in ComfyUI's input/ folder,
                      see run_once) to feed into an i2v workflow's LoadImage
                      node. Only valid when workflow_cfg has "image_node".
    image_filenames: dict of {role: filename} (e.g. {"first": "...",
                      "middle": "...", "last": "..."}) to feed an fml2v
                      workflow's THREE separate LoadImage nodes. Only valid
                      when workflow_cfg has "image_nodes" (plural).
    guide_strengths:  optional dict of {role: float} (subset of "first"/
                      "middle"/"last") overriding an fml2v workflow's
                      per-keyframe guide strength nodes. Only valid when
                      workflow_cfg has "strength_nodes". Any role left out
                      keeps the graph's own saved value.
    settings:         {key: value} of the workflow's Advanced settings chosen
                      in this tool (comfy_wiring.controls).
    Default (both seeds args unset): use the seed values saved in the graph.
    """
    prompt = copy.deepcopy(template)
    # gguf12gb's positive/negative nodes are both CLIPTextEncode ("text");
    # the i2v graph's positive node is a PrimitiveStringMultiline ("value")
    # instead -- positive_field/negative_field let each workflow say which
    # input field its own prompt nodes actually take (same pattern as
    # length_field below). Assuming "text" for i2v's positive node would
    # silently write to a field that node doesn't read, leaving its real
    # "value" field stuck on the graph's placeholder text.
    positive_field = workflow_cfg.get("positive_field", "text")
    negative_field = workflow_cfg.get("negative_field", "text")
    prompt[workflow_cfg["positive"]]["inputs"][positive_field] = positive_prompt
    # "negative" is optional -- some graphs (e.g. Flux2 T2I/I2I keyframe
    # generation) have no negative-prompt node at all (Flux-family models
    # don't use classifier-free negative guidance the way LTX does).
    if workflow_cfg.get("negative") is not None:
        prompt[workflow_cfg["negative"]]["inputs"][negative_field] = negative_prompt
    if image_filename is not None:
        image_node = workflow_cfg.get("image_node")
        if image_node is None:
            raise RuntimeError("image_filename given but this workflow has no image_node configured")
        prompt[image_node]["inputs"][workflow_cfg["image_field"]] = image_filename
    if image_filenames is not None:
        image_nodes = workflow_cfg.get("image_nodes")
        if image_nodes is None:
            raise RuntimeError("image_filenames given but this workflow has no image_nodes configured")
        for role, filename in image_filenames.items():
            if role not in image_nodes and workflow_cfg.get("fit"):
                continue        # a template for the first and last picture
            if role not in image_nodes:
                raise RuntimeError(f"image_filenames has unknown role '{role}', expected one of {list(image_nodes)}")
            prompt[image_nodes[role]]["inputs"][workflow_cfg["image_field"]] = filename
    if guide_strengths is not None and not workflow_cfg.get("fit"):
        strength_nodes = workflow_cfg.get("strength_nodes")
        if strength_nodes is None:
            raise RuntimeError("guide_strengths given but this workflow has no strength_nodes configured")
        strength_field = workflow_cfg.get("strength_field", "value")
        for role, value in guide_strengths.items():
            if role not in strength_nodes:
                raise RuntimeError(f"guide_strengths has unknown role '{role}', expected one of {list(strength_nodes)}")
            prompt[strength_nodes[role]]["inputs"][strength_field] = float(value)
    apply_render_settings(prompt, workflow_cfg, guide_strengths)
    if settings:
        import comfy_wiring
        comfy_wiring.apply_controls(prompt, workflow_cfg, settings)
    used = []
    for i, nid in enumerate(workflow_cfg["seeds"]):
        knob = (workflow_cfg.get("seed_fields") or {}).get(nid) or {}
        field = knob.get("field", "noise_seed")
        if seeds and i < len(seeds):
            prompt[nid]["inputs"][field] = int(seeds[i])
        elif randomize_seeds:
            prompt[nid]["inputs"][field] = random.randint(0, min(2**48, int(knob.get("max", 2**48))))
        # else: leave the graph's own value untouched
        used.append(prompt[nid]["inputs"][field])
    return prompt, used


def queue_prompt(comfyui_base, prompt):
    """Send one job; returns its id. If the answer gets lost, ComfyUI may
    or may not have the job, so it is looked up by a mark of our own
    before it is sent again -- never twice on the GPU."""
    # Fixed, not a fresh uuid per call -- ComfyUI only pushes "progress_state"
    # websocket events to the connection whose clientId matches whichever
    # prompt is currently executing (comfy_execution/progress.py,
    # execution.py's `self.server.client_id = extra_data["client_id"]`), so
    # web_ui's _comfyui_progress_listener needs a client_id it can reliably
    # reconnect with at any time, not one it would have to learn from this
    # specific subprocess call. Safe as a shared constant: this pipeline
    # only ever runs one render at a time (vram_guard's whole point), so
    # there's never a second concurrent submitter to collide with.
    client_id = dream_step.COMFYUI_CLIENT_ID
    mark = uuid.uuid4().hex
    payload = json.dumps({"prompt": prompt, "client_id": client_id,
                          "extra_data": {"dream_pipeline_job": mark}}).encode("utf-8")
    req = urllib.request.Request(
        f"{comfyui_base}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    since = None
    while True:
        if _stop_requested():
            raise JobStopped("cancelled")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                resp = json.loads(r.read().decode("utf-8"))
            break
        except Exception as e:
            if not _is_no_answer(e):
                if isinstance(e, urllib.error.HTTPError):
                    body = e.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"ComfyUI rejected prompt: {e.code} {body}")
                raise
            since = _wait_for_answer(lambda: _get_json(f"{comfyui_base}/queue", 5), e, since)
            arrived = _find_job_by_mark(comfyui_base, mark)
            if arrived:
                _answered(since)
                return arrived
    _answered(since)
    if "prompt_id" not in resp:
        raise RuntimeError(f"ComfyUI did not return a prompt_id: {resp}")
    return resp["prompt_id"]


def _queued_jobs(comfyui_base):
    """ComfyUI's waiting and running jobs, each [number, id, graph, extra_data, ...]."""
    queue = _ask_comfyui(comfyui_base, lambda: _get_json(f"{comfyui_base}/queue"))
    return (queue.get("queue_running") or []) + (queue.get("queue_pending") or [])


def _find_job_by_mark(comfyui_base, mark):
    finished = _ask_comfyui(comfyui_base, lambda: _get_json(f"{comfyui_base}/history?max_items=10"))
    for job in _queued_jobs(comfyui_base) + [entry.get("prompt") or [] for entry in finished.values()]:
        if len(job) > 3 and isinstance(job[3], dict) and job[3].get("dream_pipeline_job") == mark:
            return job[1]
    return None


def _execution_error(status):
    """ComfyUI puts the actual error deep inside a list of events."""
    return next((m[1] for m in status.get("messages") or []
                 if isinstance(m, (list, tuple)) and len(m) > 1 and m[0] == "execution_error"), None)


def _ran_out_of_memory(status):
    info = _execution_error(status) or {}
    said = f"{info.get('exception_type', '')} {info.get('exception_message', '')}".lower()
    return any(words in said for words in ("outofmemory", "out of memory", "allocation on device"))


def _comfyui_error_text(status):
    """What went wrong, from a failed job's status."""
    info = _execution_error(status)
    if info:
        if _ran_out_of_memory(status):
            return (f"The GPU ran out of memory in the workflow's {info.get('node_type', '?')} step. Make the video "
                    f"shorter or smaller, or use a workflow with a smaller model.")
        return (f"ComfyUI failed in its {info.get('node_type', '?')} step: "
                f"{str(info.get('exception_message', '')).strip() or info.get('exception_type', 'no reason given')}")
    return f"ComfyUI reported an error: {json.dumps(status)[:500]}"


def wait_for_history(comfyui_base, prompt_id, timeout_s=3600, poll_s=5):
    """Wait for one job to finish; returns its history entry. An outage in
    between is waited out, because the job normally carries on meanwhile.
    Raises _JobLost when ComfyUI no longer knows the job at all."""
    deadline = time.monotonic() + timeout_s
    unknown = 0
    while time.monotonic() < deadline:
        if _stop_requested():
            raise JobStopped("cancelled")
        hist = _ask_comfyui(comfyui_base, lambda: _get_json(f"{comfyui_base}/history/{prompt_id}"))
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("completed") is True:
                return entry
            if status.get("status_str") == "error":
                if any(isinstance(m, (list, tuple)) and m and m[0] == "execution_interrupted"
                       for m in status.get("messages") or []):
                    raise JobStopped("cancelled (ComfyUI was told to stop this job)")
                raise WorkflowFailed(status)
        else:
            # Asked after the history, so a job that finishes in between
            # can be missing from both once, but not three times running.
            known = any(len(job) > 1 and job[1] == prompt_id for job in _queued_jobs(comfyui_base))
            unknown = 0 if known else unknown + 1
            if unknown >= 3:
                raise _JobLost(prompt_id)
        time.sleep(poll_s)
    raise TimeoutError(f"Timed out waiting for prompt {prompt_id} after {timeout_s}s")


def run_job(comfyui_base, prompt):
    """Send one job and wait for its result. A job that ComfyUI lost in a
    restart is sent again unchanged: the seeds are part of it, so what
    comes out is still the picture or video that was asked for."""
    for sends_left in range(MAX_RESENDS, -1, -1):
        try:
            return wait_for_history(comfyui_base, queue_prompt(comfyui_base, prompt))
        except _JobLost:
            if not sends_left:
                raise RuntimeError(f"ComfyUI lost this job {MAX_RESENDS + 1} times in a row. It seems to "
                                   f"restart every time; its own log on the GPU machine says why.")
            print("[generate_dream] ComfyUI was restarted and lost this job. Sending it again with the "
                  "same seeds.", flush=True)


def _find_output_item(history_entry, extensions):
    """Scans a ComfyUI history entry's outputs for the first item whose
    filename ends in one of `extensions` -- shared by find_output_video
    (a single ".mp4") and find_output_image (the keyframe still-image
    extensions) so they don't each duplicate this scan."""
    outputs = history_entry.get("outputs", {})
    for node_id, out in outputs.items():
        for key, items in out.items():
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and str(item.get("filename", "")).lower().endswith(extensions):
                    return item
    raise RuntimeError(f"No matching output found in history outputs: {json.dumps(outputs)[:500]}")


def find_output_video(history_entry):
    return _find_output_item(history_entry, (".mp4",))


def find_output_image(history_entry):
    """Same scan as find_output_video, but for a still-image output (used by
    the T2I/I2I keyframe-generation graphs -- see generate_keyframes)."""
    return _find_output_item(history_entry, (".png", ".jpg", ".jpeg", ".webp"))


def download_or_locate(comfyui_base, item, comfyui_output_dir=None):
    """Shared by the video and image output paths so the logic isn't
    duplicated byte-for-byte between them."""
    subfolder = item.get("subfolder", "")
    filename = item["filename"]
    itype = item.get("type", "output")
    if comfyui_output_dir:
        local_path = Path(comfyui_output_dir) / subfolder / filename
        if local_path.exists():
            return local_path
    # Fall back to HTTP view endpoint -- this is what actually kicks in
    # when comfyui_output_dir is a path on a DIFFERENT machine than this
    # process (see find_comfyui_base_url's docstring): the local_path
    # check above just won't exist, and this download path already works
    # correctly regardless of host.
    q = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": itype})
    url = f"{comfyui_base}/view?{q}"
    tmp_path = PIPELINE_DIR / f"_tmp_{filename}"

    def download():
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp_path, "wb") as f:
            shutil.copyfileobj(r, f)
    _ask_comfyui(comfyui_base, download)
    return tmp_path


def upload_image_to_comfyui(comfyui_base, src_path, dest_filename):
    """Uploads a local file's bytes to ComfyUI's own /upload/image endpoint
    (standard ComfyUI API, saves into ComfyUI's own input/ folder) instead
    of a local shutil.copy2() into comfyui_input_dir -- a plain file copy
    only works when this process and
    ComfyUI share a filesystem (comfyui_input_dir is actually the same
    physical folder ComfyUI reads from, e.g. same machine or an NFS/SMB
    mount). Uploading the bytes over HTTP instead works identically
    whether ComfyUI is on this machine or a remote one, matching how
    download_or_locate already falls back to HTTP when the
    local path doesn't exist. overwrite=true so the filename we ask for
    is always the filename that lands (no silent ComfyUI-side rename on
    collision), matching the deterministic naming this pipeline already
    relies on (e.g. "i2v_dream_83.png") when reading it back into the
    graph's LoadImage node. Returns dest_filename on success."""
    boundary = f"----geoformboundary{dream_step.COMFYUI_CLIENT_ID}"
    image_bytes = Path(src_path).read_bytes()
    parts = []
    parts.append(f"--{boundary}\r\n"
                 f'Content-Disposition: form-data; name="image"; filename="{dest_filename}"\r\n'
                 f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8"))
    parts.append(image_bytes)
    parts.append(b"\r\n")
    for field, value in (("type", "input"), ("overwrite", "true")):
        parts.append(f"--{boundary}\r\n"
                     f'Content-Disposition: form-data; name="{field}"\r\n\r\n'
                     f"{value}\r\n".encode("utf-8"))
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    req = urllib.request.Request(
        f"{comfyui_base}/upload/image", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST")

    def send():
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    try:
        resp = _ask_comfyui(comfyui_base, send)
    except urllib.error.HTTPError as e:
        body_text = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ComfyUI rejected image upload: {e.code} {body_text}")
    if resp.get("name") != dest_filename:
        raise RuntimeError(f"ComfyUI saved the upload under an unexpected name: {resp}")
    return dest_filename


class PictureFailed(RuntimeError):
    """The service chosen for a picture could not draw it. Always reaches
    the human: switching to the other service without a word (as a failed
    Gemini first frame used to) left them looking at a local picture they
    took for Gemini's."""


GEMINI_TRIES = 3
ROLE_NAMES = {"first": "the first frame (F)", "middle": "the middle frame (M)", "last": "the last frame (L)"}


def _gemini_reason(error):
    """Gemini's own sentence out of an error that carries the whole reply."""
    text = str(error)
    said = re.search(r'"message"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    if said:
        return f"{text.split(':')[0]}: {said.group(1)}"
    return text.split(" -- full response")[0]


def _ask_gemini(role, call):
    """Have Gemini draw one picture. Tries again when it declined this one
    request or didn't answer, which the same request often survives; a
    wrong key or a spending limit it doesn't."""
    model = dream_step.load_config().get("gemini_model") or gemini_image.MODEL
    started = time.monotonic()
    for attempt in range(1, GEMINI_TRIES + 1):
        if _stop_requested():
            raise JobStopped("cancelled")
        print(f"[generate_dream] -> {ROLE_NAMES[role]} via Gemini ({model}), try {attempt}...", flush=True)
        start = time.monotonic()
        try:
            call()
            print(f"[generate_dream] <- {ROLE_NAMES[role]} via Gemini done in "
                  f"{_took(time.monotonic() - start)}", flush=True)
            return model
        except Exception as e:
            print(f"[generate_dream] <- Gemini did not draw {ROLE_NAMES[role]} "
                  f"(after {_took(time.monotonic() - start)}): {e}", flush=True)
            declined = isinstance(e, gemini_image.GeminiContentBlocked)
            passing = declined or _is_no_answer(e) or re.match(r"Gemini API error (429|5\d\d)", str(e))
            # Someone may be waiting in the browser for this one picture.
            out_of_time = time.monotonic() - started > max(PATIENCE_S, 45)
            if attempt == GEMINI_TRIES or not passing or out_of_time:
                raise PictureFailed(
                    f"Gemini did not draw {ROLE_NAMES[role]}: {_gemini_reason(e).rstrip('.')}. Nothing was drawn "
                    f"in its place. Try again, choose a picture yourself, or switch Keyframe images to "
                    f"local in Settings.") from e
            if not declined:
                time.sleep(5 * attempt)


def _by_gemini(spec, role):
    """Whether Gemini draws this frame. Says so when it was asked for in
    Settings but is switched off or has no key, so ComfyUI draws instead."""
    if dream_step.picture_service(spec, role) == "gemini":
        return True
    if dream_step.gemini_wanted(spec, role):
        print(f"[generate_dream] {ROLE_NAMES[role]}: Gemini is chosen for it, but is switched off or has no "
              f"key in Settings, so ComfyUI draws it.", flush=True)
    return False


def draw_first_from_prompt(spec, role, prompt_text, dest_path, comfyui_base=None, comfyui_output_dir=None):
    """Draw a first frame from its words alone, by whichever service is
    chosen for it (dream_step.picture_service).

    Gemini: the SAME still-image description already written for this beat
    is used verbatim, prefixed with the size -- Gemini has no separate
    width/height parameter, it infers sizing from the text, and a generic
    "a photo of the animal" gave it no framing or pose guidance, so parts
    of the subject came back cut off. No local redraw pass on top: that
    would risk undoing exactly the accuracy Gemini is used for.

    Local: T2I conditioned on a blank placeholder image, since this
    graph's reference-conditioning mechanism always expects SOME source
    image."""
    if _by_gemini(spec, "first"):
        model = _ask_gemini(role, lambda: gemini_image.generate_reference_image(
            f"512x896 portrait image: {prompt_text}", dest_path))
        dream_step.record_picture(dest_path, by="gemini", model=model, prompt=prompt_text)
        return dest_path
    comfyui_base = comfyui_base or find_comfyui_base_url()
    blank_filename = f"t2i_blank_{spec['number']}.png"
    upload_image_to_comfyui(comfyui_base, PIPELINE_DIR / "blank_placeholder_512x896.png", blank_filename)
    return generate_one_keyframe_attempt(role, prompt_text, dest_path, comfyui_base, comfyui_output_dir,
                                          reference_filename=blank_filename)


def generate_one_keyframe_attempt(role, prompt_text, dest_path, comfyui_base=None, comfyui_output_dir=None,
                                   reference_filename=None, gemini_reference_image_path=None):
    """Single image generation for one keyframe role, not reviewed --
    either local ComfyUI T2I/I2I (reference_filename = a filename already
    uploaded to ComfyUI's own input folder) or Gemini image-edit
    (gemini_reference_image_path = a local path to condition on),
    whichever gemini_reference_image_path being set selects. Writes to
    dest_path directly and records who drew it from which words. Shared so
    the full-render path and an on-demand single candidate
    (generate_one_keyframe_candidate) can't drift apart."""
    if gemini_reference_image_path is not None:
        model = _ask_gemini(role, lambda: gemini_image.edit_image(
            prompt_text, [gemini_reference_image_path], dest_path))
        dream_step.record_picture(dest_path, by="gemini", model=model, prompt=prompt_text)
        return dest_path
    workflow_cfg, template = load_workflow_template("t2i_i2i")
    prompt, _ = build_prompt(template, workflow_cfg, prompt_text, None,
                              randomize_seeds=True, image_filename=reference_filename)
    set_stage(f"drawing {ROLE_NAMES[role]}")
    start = time.monotonic()
    comfyui_base = comfyui_base or find_comfyui_base_url()
    history_entry = run_job(comfyui_base, prompt)
    image_item = find_output_image(history_entry)
    tmp_image_path = download_or_locate(comfyui_base, image_item, comfyui_output_dir)
    try:
        shutil.copy2(tmp_image_path, dest_path)
    finally:
        if tmp_image_path.parent == PIPELINE_DIR:
            tmp_image_path.unlink(missing_ok=True)
    dream_step.record_picture(dest_path, by="local", prompt=prompt_text)
    print(f"[generate_dream] <- {ROLE_NAMES[role]} via local ComfyUI done in "
          f"{_took(time.monotonic() - start)}", flush=True)
    return dest_path


def draw_from_reference(spec, role, prompt_text, dest_path, reference_path,
                        comfyui_base=None, comfyui_output_dir=None):
    """Draw a frame from its words plus an existing picture: local I2I or
    Gemini image-edit, whichever is chosen for this role."""
    if _by_gemini(spec, role):
        return generate_one_keyframe_attempt(role, prompt_text, dest_path,
                                              gemini_reference_image_path=reference_path)
    comfyui_base = comfyui_base or find_comfyui_base_url()
    reference_filename = f"t2i_frame1_{spec['number']}.png"
    upload_image_to_comfyui(comfyui_base, reference_path, reference_filename)
    return generate_one_keyframe_attempt(role, prompt_text, dest_path, comfyui_base, comfyui_output_dir,
                                          reference_filename=reference_filename)


def generate_one_keyframe_candidate(spec, role, prompt_text, dest_path, reference_path=None,
                                     comfyui_base=None, comfyui_output_dir=None):
    """Generates ONE keyframe image for a human who is about to look at it
    (no review/retry loop), with the same service an actual render would
    use for this role. Writes directly to dest_path -- caller decides
    where that is.

    reference_path: the picture to condition on (the caller picks it, see
    dream_step.generate_keyframe_image_to_slot: the slot's own current
    picture, else the first frame). Only a first frame may do without.
    i2v's single frame is a "first" too -- same graph, same decision."""
    if reference_path is None:
        if role != "first":
            raise ValueError(f"generate_one_keyframe_candidate: role={role!r} requires reference_path")
        return draw_first_from_prompt(spec, role, prompt_text, dest_path, comfyui_base, comfyui_output_dir)
    return draw_from_reference(spec, role, prompt_text, dest_path, reference_path, comfyui_base, comfyui_output_dir)


def _draw_checked(spec, role, dest_path, draw, check, tries=MAX_IMAGE_RETRIES + 1):
    """Draw one picture and have the vision model check it, so a bad frame
    gets caught and fixed here, BEFORE the expensive full video render
    runs on top of it -- not after. A rejected one is drawn again with a
    fresh seed, up to `tries` in all; the last is used whatever the check
    says, since this signal isn't fully reliable and a human should make
    the final call, not an infinite retry loop.

    Nothing disappears unseen: rejected pictures go to the slot's earlier
    pictures, and doubts about the one that is used are noted on it."""
    for attempt in range(1, tries + 1):
        draw()
        passed, review_text = check()
        # sanitize_review_text_for_log strips the model's own literal
        # PASS/FAIL verdict word from the DISPLAYED text only (`passed`
        # already came from the raw text) -- a bare "FAIL" sitting in a
        # successful job's log reads as fatal when it was just this
        # self-correcting loop doing its job.
        shown = dream_step.sanitize_review_text_for_log(review_text)
        print(f"[generate_dream] {ROLE_NAMES[role]}, try {attempt} of {tries}, vision review:\n{shown}", flush=True)
        if passed is not False:  # True (passed) or None (couldn't check) -- accept
            return dest_path
        dream_step.note_picture(dest_path, f"The tool's own check had doubts: {shown}")
        if attempt < tries:
            print(f"[generate_dream] {ROLE_NAMES[role]} did not pass the check, drawing it again...", flush=True)
            dream_step.keep_earlier_picture(spec["number"], role, dest_path)
    print(f"[generate_dream] >>> {ROLE_NAMES[role]} is used although the check had doubts (see above). "
          f"Look at it in Manage.", flush=True)
    return dest_path


def generate_keyframes(spec, keyframe_prompts, comfyui_base, comfyui_output_dir, dest_dir,
                       slots=("first", "middle", "last")):
    """Draw whichever of the first/middle/last still images an fml2v
    render needs and the Dream's folder doesn't have, as 1.png/2.png/3.png
    (the names find_reference_images looks for). Returns all three paths.

    A picture that is there is the one that is used (the human's rule,
    2026-12-18: what is visible is what is used). Whether it still fits a
    changed prompt is settled when that prompt is saved
    (dream_step.write_row_keyframes), where the human can see it. This
    function used to decide that itself, from a record of old prompts, and
    could redraw a first frame the human had just chosen -- plus the
    middle and last frames whenever the first changed.

    The first frame comes from its words alone. The middle and last are
    BOTH conditioned on that same first frame (not chained) -- keeps them
    anchored to one stable, good result instead of compounding drift
    across a longer first->middle->last chain.

    keyframe_prompts: {"first": "...", "middle": "...", "last": "..."} --
                       still-image descriptions of each beat's visual
                       state, NOT positive_prompt (that describes the
                       ANIMATION across all three, used separately for
                       the actual video render once these images exist).
                       "middle"/"last" use this graph's ReferenceLatent
                       conditioning, which is a loose/soft style of
                       reference-following, not a strict img2img denoise
                       lock -- confirmed it can drift noticeably from the
                       reference if the prompt just re-describes the whole
                       scene fresh (competes with the reference instead of
                       reinforcing it). Confirmed working phrasing pattern
                       (worked example: a chameleon's tongue-strike
                       sequence): "Maintain everything in the image, but
                       make [X happen]" / "Keep everything the same, but
                       [Y]" -- lead with the maintain/keep instruction,
                       then describe ONLY the pose/state change, never
                       re-describe the full scene from scratch.
    """
    paths, missing = {}, []
    for role, stem in (("first", "1"), ("middle", "2"), ("last", "3")):
        if role not in slots:
            continue
        # By name, not ".png": a chosen .jpg is a picture too.
        there = sorted(p for p in dest_dir.glob(f"{stem}.*") if p.suffix.lower() in dream_step.IMAGE_EXTENSIONS)
        paths[role] = there[0] if there else dest_dir / f"{stem}.png"
        if not there:
            missing.append(role)
    if missing:
        have = [r for r in paths if r not in missing]
        print(f"[generate_dream] drawing {', '.join(ROLE_NAMES[r] for r in missing)}"
              + (f"; keeping {', '.join(ROLE_NAMES[r] for r in have)} as they are" if have else ""), flush=True)

    if "first" in missing:
        # One try with Gemini, which is billed per picture; its result is
        # used with a note rather than thrown away.
        by_gemini = dream_step.picture_service(spec, "first") == "gemini"
        _draw_checked(
            spec, "first", paths["first"],
            lambda: draw_first_from_prompt(spec, "first", keyframe_prompts["first"], paths["first"],
                                           comfyui_base, comfyui_output_dir),
            lambda: review_image_against_description(paths["first"], keyframe_prompts["first"]),
            **({"tries": 1} if by_gemini else {}))
    # Middle is checked against first. Last is checked against MIDDLE,
    # although it is drawn from first: the check protects the video's
    # actual transitions, which run first->middle->last IN ORDER, so what
    # matters for a smooth middle->last cut is whether THOSE TWO agree. A
    # comparison with a specific frame is confirmed more reliable than a
    # vague consistency question or a self-only check: it catches things
    # like an artificially widened fence gap.
    for role, compared_to in (("middle", "first"), ("last", "middle" if "middle" in slots else "first")):
        if role in missing:
            _draw_checked(
                spec, role, paths[role],
                lambda: draw_from_reference(spec, role, keyframe_prompts[role], paths[role], paths["first"],
                                            comfyui_base, comfyui_output_dir),
                lambda: review_keyframe_pair(paths[compared_to], compared_to, paths[role], role,
                                             keyframe_prompts[role], story_context=spec.get("positive_prompt")))
    return paths


def generate_i2v_first_frame(spec, prompt_text, comfyui_base, comfyui_output_dir, dest_dir):
    """Draw the single still image an i2v render needs, when the spec has
    no usable image_path yet: the same thing as fml2v's first frame. Saves
    as 1.png in the Dream's own folder and returns the path.

    prompt_text: a still-image description of the opening frame (what
    the animal/scene looks like before the i2v animation starts) -- NOT
    positive_prompt (that describes the ANIMATION, used separately for
    the actual video render once this image exists).
    """
    dest_path = dest_dir / "1.png"
    by_gemini = dream_step.picture_service(spec, "first") == "gemini"
    return _draw_checked(
        spec, "first", dest_path,
        lambda: draw_first_from_prompt(spec, "first", prompt_text, dest_path, comfyui_base, comfyui_output_dir),
        lambda: review_image_against_description(dest_path, prompt_text),
        **({"tries": 1} if by_gemini else {}))


def ffprobe_check(path, target_s=None):
    """Confirms a render actually produced a real, playable video within
    the expected duration band. Uses PyAV (a Python binding to ffmpeg's
    own decoding libraries, pip-installed -- see requirements.txt)
    instead of shelling out to a separate ffprobe binary -- reads the
    same stream/duration info a real ffprobe call would, with no
    subprocess call or system PATH dependency at all."""
    path = Path(path)
    try:
        container = av.open(str(path))
        try:
            has_video = any(s.type == "video" for s in container.streams)
            duration = float(container.duration) / 1_000_000 if container.duration else None
        finally:
            container.close()
    except Exception as e:
        raise RuntimeError(f"video probe failed: {e}")
    if not has_video:
        raise RuntimeError("no video stream found in output")
    if duration is None:
        raise RuntimeError("could not read video duration")
    if path.stat().st_size <= 0:
        raise RuntimeError("output file is empty")
    low, high = duration_band(target_s or dream_step.project_render_settings()[2])
    if not (low <= duration <= high):
        raise RuntimeError(f"duration {duration:.2f}s outside expected [{low:g},{high:g}]s band")
    return duration


def write_txt(dest_path, spec, final_negative_prompt, keyframe_prompts=None):
    """keyframe_prompts: the fml2v_keyframe_prompts dict (first/middle/last
    still-image descriptions), if this was an fml2v render -- these are
    NOT the same as spec['positive_prompt'] (the video animation prompt);
    including them here gives a written record of what each keyframe
    still was actually asked to show."""
    sections = [
        "POSITIVE PROMPT:\n\n"
        f"{spec['positive_prompt']}\n\n"
        "NEGATIVE PROMPT:\n\n"
        f"{final_negative_prompt}\n\n"
    ]
    if keyframe_prompts:
        sections.append(
            "KEYFRAME IMAGE PROMPTS (first/middle/last stills):\n\n"
            f"First: {keyframe_prompts.get('first', '')}\n\n"
            f"Middle: {keyframe_prompts.get('middle', '')}\n\n"
            f"Last: {keyframe_prompts.get('last', '')}\n\n"
        )
    sections.append(
        "DESCRIPTION:\n\n"
        f"{spec['description']}\n\n"
        "TAGS:\n\n"
        f"{spec['tags']}\n"
    )
    dest_path.write_text("".join(sections), encoding="utf-8")


def update_index(spec, folder_name, workflow_name, used_seeds=None, workflow_id=None, settings=None, models=None):
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8")) if INDEX_PATH.exists() else []
    entry = {
        "number": spec["number"],
        "title": spec["title"],
        "folder": folder_name,
        "published": False,
        "premise": spec.get("premise", ""),
        "workflow": workflow_name,
        "seeds": used_seeds,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    chosen = dream_step.chosen_workflow({"workflow": workflow_name, "workflow_id": workflow_id})
    if chosen:      # which one, so its results can be told apart later
        entry.update(workflow_id=chosen["id"], workflow_title=chosen["title"])
    if settings:    # what differed from the workflow's own values
        entry["workflow_settings"] = settings
    if models:      # the files it loaded: the workflow can load others later
        entry["models"] = models
    # A video uploaded from this row is still on YouTube, though it is not
    # this one any more: the next upload asks what happens to it.
    old = next((e for e in index if e.get("number") == spec["number"]), {})
    still_there = old.get("youtube_video_id") or old.get("replaced_youtube_id")
    if still_there:
        entry["replaced_youtube_id"] = still_there
    # Replace any existing entry for this number (e.g. a re-render) instead of
    # appending a duplicate.
    index = [e for e in index if e.get("number") != spec["number"]]
    index.append(entry)
    index.sort(key=lambda e: e["number"])
    INDEX_PATH.write_text(json.dumps(index, indent=2), encoding="utf-8")


def run_once(spec, template, workflow_cfg, comfyui_base, comfyui_output_dir, seeds=None,
             randomize_seeds=False, positive_prompt=None, negative_prompt=None,
             image_filename=None, image_filenames=None, guide_strengths=None, settings=None):
    prompt, used_seeds = build_prompt(
        template, workflow_cfg,
        positive_prompt if positive_prompt is not None else spec["positive_prompt"],
        negative_prompt if negative_prompt is not None else spec["negative_prompt"],
        seeds, randomize_seeds, image_filename=image_filename, image_filenames=image_filenames,
        guide_strengths=guide_strengths, settings=settings)
    print(f"[generate_dream] seeds: {', '.join(map(str, used_seeds))}", flush=True)
    history_entry = run_job(comfyui_base, prompt)
    video_item = find_output_video(history_entry)
    tmp_video_path = download_or_locate(comfyui_base, video_item, comfyui_output_dir)
    try:
        duration = ffprobe_check(tmp_video_path)
    except RuntimeError as e:
        if tmp_video_path.parent == PIPELINE_DIR:
            tmp_video_path.unlink(missing_ok=True)
        raise UnusableVideo(f"the finished video can't be used: {e}")
    return tmp_video_path, duration, used_seeds


def main():
    """Render one spec. Always ends with one line of JSON saying how it
    went; whatever goes wrong, "error" holds the reason in words
    (dream_step.run_render shows it to the human)."""
    global PATIENCE_S
    PATIENCE_S = RENDER_PATIENCE_S
    result = {"ok": False, "path": None, "duration": None, "error": None}
    try:
        _render(_parse_args(), result)
    except (ComfyUINotAnswering, JobStopped, PictureFailed, WorkflowFailed) as e:
        result.update(error=str(e), comfyui_down=isinstance(e, ComfyUINotAnswering),
                      out_of_memory=getattr(e, "out_of_memory", False))
    except SystemExit as e:  # the spec itself needs fixing; the text says how
        result["error"] = str(e)
    except Exception as e:
        traceback.print_exc(file=sys.stdout)
        result["error"] = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"
    print(json.dumps(result), flush=True)
    sys.exit(0 if result["ok"] else 1)


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--workflow", choices=sorted(WORKFLOWS), default=None,
                     help="Overrides the spec's \"workflow\" field, if any.")
    ap.add_argument("--randomize-seeds", action="store_true",
                     help="Use fresh random seeds instead of the graph's saved values.")
    ap.add_argument("--seeds", default=None,
                     help="Comma-separated noise seeds to reproduce an exact render "
                          "(e.g. --seeds 10,0). Overrides the spec's \"seeds\" field. "
                          "Omit for random. Lock these before iterating on wording, or "
                          "you cannot tell a prompt change from a re-roll.")
    ap.add_argument("--comfyui-output-dir", default=None,
                     help="Same-machine fast path: if ComfyUI's real output folder is "
                          "reachable at this local path, its files are read directly "
                          "instead of downloaded over HTTP. Omit entirely (the default) "
                          "when ComfyUI is on a different machine/container -- "
                          "download_or_locate() already falls back to HTTP over the "
                          "network in that case, so no default path is needed.")
    return ap.parse_args()


def _render(args, result):
    global DREAMS_DIR, INDEX_PATH
    spec_path = Path(args.spec).resolve()
    DREAMS_DIR = spec_path.parent.parent  # spec lives in <project>/_data/, output goes in <project>/
    INDEX_PATH = spec_path.parent / "index.json"
    # This script derives DREAMS_DIR/INDEX_PATH directly from --spec rather
    # than calling dream_step.resolve_project_globals(), so dream_step's own
    # module-level DATA_DIR is never set in this subprocess.
    # apply_render_settings() calls dream_step.project_render_settings()
    # -> creative_guidance_pointer() -> `DATA_DIR / "CREATIVE.md"`, which
    # would crash with "unsupported operand type(s) for /: 'NoneType' and
    # 'str'" if DATA_DIR were left None. spec_path.parent IS this project's
    # _data dir already (see DREAMS_DIR above), exactly what
    # resolve_project_globals() would have set.
    dream_step.DATA_DIR = spec_path.parent

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    workflow_name = args.workflow or spec.get("workflow") or DEFAULT_WORKFLOW
    workflow_id = None if args.workflow else spec.get("workflow_id")
    workflow_cfg, template = load_workflow_template(workflow_name, workflow_id)

    # Asking for new seeds wins over seeds pinned in the spec: otherwise
    # build_prompt would quietly reuse the pinned ones.
    raw_seeds = (args.seeds if args.seeds is not None
                 else None if args.randomize_seeds else spec.get("seeds"))
    if isinstance(raw_seeds, str):
        seeds = [int(s) for s in raw_seeds.split(",") if s.strip()]
    elif isinstance(raw_seeds, (list, tuple)):
        seeds = [int(s) for s in raw_seeds]
    else:
        seeds = None

    episode_label = get_episode_label(spec_path.parent)
    folder_name = f"{episode_label} #{spec['number']} {spec['title']}"
    folder_name_safe = sanitize_filename(folder_name)
    dest_dir = DREAMS_DIR / folder_name_safe
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_mp4 = dest_dir / f"{folder_name_safe}.mp4"
    dest_txt = dest_dir / f"{folder_name_safe}.txt"

    comfyui_base = find_comfyui_base_url()

    is_i2v = bool(workflow_cfg.get("image_node"))
    is_fml2v = bool(workflow_cfg.get("image_nodes"))

    i2v_image_filename = None
    if is_i2v:
        # positive_prompt/negative_prompt are the ONE source of truth for
        # every workflow -- image_path is the only thing i2v needs beyond
        # the base spec fields (see run_once, which renders straight from
        # spec["positive_prompt"]/spec["negative_prompt"] when no override
        # is given). A separate i2v_positive_prompt/i2v_negative_prompt
        # field would let two fields meant to hold the same content
        # silently drift apart -- worse than one field that's sometimes
        # more detailed than strictly necessary.
        # image_path is not required to be pre-set on the spec:
        # i2v_generate_image_prompt is checked too, consistent with fml2v
        # just below, which treats "no images yet, but a generate-prompt is
        # set" as a normal case needing nothing pre-computed. A spec written
        # with ONLY i2v_generate_image_prompt set (image_path never given --
        # nothing to point it at yet, since generate_i2v_first_frame decides
        # that path itself) still works, since everything needed to
        # auto-generate the image is right there. image_path is relative to
        # the project folder (DREAMS_DIR) unless already absolute --
        # keeps specs portable across machines the same way every other
        # path in this pipeline is project-relative.
        src_image = None
        image_path_str = spec.get("image_path")
        if image_path_str:
            # Normalizes backslash-separated path values -- see dream_step.rel_path_str's
            # docstring for the exact "does not exist" failure this
            # prevents on Linux, where '\\' is a normal filename character,
            # not a path separator.
            candidate = Path(image_path_str.replace("\\", "/"))
            if not candidate.is_absolute():
                candidate = DREAMS_DIR / candidate
            if candidate.exists():
                src_image = candidate
        if src_image is None:
            gen_prompt = spec.get("i2v_generate_image_prompt")
            if not gen_prompt:
                raise SystemExit(
                    f"workflow is 'i2v' but spec has neither an existing reference "
                    f"image nor an image-generation prompt.\n"
                    f"EXPECTED: either (a) image_path pointing to an already-existing "
                    f"image, OR (b) i2v_generate_image_prompt (a still-image "
                    f"description of the opening frame) to auto-generate one via T2I.\n"
                    f"TO FIX: add one of these to the spec via "
                    f"'dream_step.py --write-spec {spec.get('number', 'N')} "
                    f"--spec-json-stdin' with the rest of the spec's fields unchanged, "
                    f"then run this again.")
            src_image = generate_i2v_first_frame(
                spec, gen_prompt, comfyui_base, args.comfyui_output_dir, dest_dir)
        i2v_image_filename = f"i2v_dream_{spec['number']}{src_image.suffix}"
        upload_image_to_comfyui(comfyui_base, src_image, i2v_image_filename)

    fml2v_image_filenames = None
    fml2v_guide_strengths = None
    if is_fml2v:
        # If the three keyframe images aren't already provided (the user
        # dropped 1/2/3 into the Dream's folder manually), but the spec has
        # fml2v_keyframe_prompts, auto-generate them via T2I/I2I first (see
        # generate_keyframes) and use those results in their place.
        slots = [r for r in ("first", "middle", "last") if r in workflow_cfg["image_nodes"]]
        images_already_given = all(spec.get(f"fml2v_{r}_image") for r in slots)
        if not images_already_given:
            keyframe_prompts = spec.get("fml2v_keyframe_prompts")
            if not keyframe_prompts or not all(keyframe_prompts.get(r) for r in slots):
                raise SystemExit(
                    "workflow is 'fml2v' but spec has neither existing keyframe images "
                    "nor a complete fml2v_keyframe_prompts to generate them.\n"
                    "EXPECTED: either (a) fml2v_first_image/fml2v_middle_image/"
                    "fml2v_last_image pointing to three already-existing images, OR "
                    "(b) fml2v_keyframe_prompts as {\"first\": ..., \"middle\": ..., "
                    "\"last\": ...} (three still-image descriptions) to auto-generate "
                    "them via T2I/I2I.\n"
                    f"TO FIX: add fml2v_keyframe_prompts to the spec via "
                    f"'dream_step.py --write-spec {spec.get('number', 'N')} "
                    f"--spec-json-stdin' with the rest of the spec's fields unchanged, "
                    f"then run this again.")
            generated = generate_keyframes(
                spec, keyframe_prompts, comfyui_base, args.comfyui_output_dir, dest_dir, slots)
            spec = {**spec,
                    **{f"fml2v_{r}_image": str(path) for r, path in generated.items()}}
        for field in [f"fml2v_{r}_image" for r in slots]:
            if not spec.get(field):
                raise SystemExit(
                    f"workflow is 'fml2v' but spec is missing required field '{field}'.\n"
                    f"EXPECTED: fml2v needs all three fml2v_first_image/"
                    f"fml2v_middle_image/fml2v_last_image (image paths) -- "
                    f"positive_prompt/negative_prompt (the animation across all "
                    f"three) are already required of every spec.\n"
                    f"TO FIX: add '{field}' to the spec via "
                    f"'dream_step.py --write-spec {spec.get('number', 'N')} "
                    f"--spec-json-stdin' with the rest of the spec's fields "
                    f"unchanged, then run this again.")
        fml2v_image_filenames = {}
        for role, field in [(r, f"fml2v_{r}_image") for r in slots]:
            # Normalizes legacy backslash-separated values -- see
            # dream_step.rel_path_str's docstring.
            src_image = Path(spec[field].replace("\\", "/"))
            if not src_image.is_absolute():
                src_image = DREAMS_DIR / src_image
            if not src_image.exists():
                # A human manually replacing a keyframe image with a
                # different file TYPE (e.g. swapping in a .jpg where the
                # spec's stored path still says .png -- GUI upload/drag-drop
                # keeps whatever extension the source file actually had)
                # leaves the exact stored path pointing at nothing, even
                # though the real, intended image is sitting right there
                # under the same stem with a different suffix.
                # find_reference_images already treats a slot as satisfied
                # by matching the STEM alone (1/2/3), not the extension --
                # apply the same fallback here instead of hard-failing, so
                # a manually-swapped file actually gets used.
                fallback = None
                for candidate in src_image.parent.glob(f"{src_image.stem}.*"):
                    if candidate.is_file():
                        fallback = candidate
                        break
                if fallback is not None:
                    print(f"[generate_dream] {field}'s stored path ({src_image.name}) doesn't "
                          f"exist, but found {fallback.name} at the same stem -- using it instead.",
                          flush=True)
                    src_image = fallback
                else:
                    raise SystemExit(
                        f"spec's {field} does not exist: {src_image}\n"
                        f"EXPECTED: this must point to a real, already-existing image file.\n"
                        f"TO FIX: either place the image at that exact path, or correct "
                        f"'{field}' via 'dream_step.py --write-spec {spec.get('number', 'N')} "
                        f"--spec-json-stdin' to point at wherever the real image actually is.")
            dest_filename = f"fml2v_dream_{spec['number']}_{role}{src_image.suffix}"
            upload_image_to_comfyui(comfyui_base, src_image, dest_filename)
            fml2v_image_filenames[role] = dest_filename
        # The Tale's own weights over the project's (Creative tab).
        fml2v_guide_strengths = dream_step.render_guide_strengths(spec)

    import comfy_wiring
    settings = dream_step.render_workflow_settings(spec, workflow_id)

    as_sent = copy.deepcopy(template)
    comfy_wiring.apply_controls(as_sent, workflow_cfg, settings)

    def changed():
        return comfy_wiring.apply_controls(copy.deepcopy(template), workflow_cfg, settings)
    if changed():
        print(f"[generate_dream] workflow settings: {', '.join(f'{k} {v}' for k, v in changed().items())}", flush=True)
    # The name shown everywhere else: a workflow of the user's own still has
    # the type (fp8_t2v) of a workflow it isn't.
    made_with = (dream_step.chosen_workflow(spec) or {}).get("title") or workflow_name
    reroll = False
    failures = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = time.monotonic()
        try:
            set_stage(f"making the video with {made_with}")
            tmp_video_path, duration, used_seeds = run_once(
                spec, template, workflow_cfg, comfyui_base, args.comfyui_output_dir,
                None if reroll else seeds, args.randomize_seeds or reroll,
                image_filename=i2v_image_filename, image_filenames=fml2v_image_filenames,
                guide_strengths=fml2v_guide_strengths, settings=settings)
            try:
                shutil.copy2(tmp_video_path, dest_mp4)
            finally:
                # try/finally so a failed copy still cleans up the
                # downloaded temp file instead of leaking it in
                # PIPELINE_DIR forever.
                if tmp_video_path.parent == PIPELINE_DIR:
                    tmp_video_path.unlink(missing_ok=True)
            write_txt(dest_txt, spec, spec["negative_prompt"],
                      keyframe_prompts=spec.get("fml2v_keyframe_prompts") if is_fml2v else None)
            update_index(spec, folder_name_safe, workflow_name, used_seeds, workflow_id, changed(),
                         comfy_wiring.model_files(as_sent))
            result.update({"ok": True, "path": str(dest_mp4), "duration": duration,
                           "attempt": attempt, "workflow": workflow_name, "seeds": used_seeds})
            return
        except (ComfyUINotAnswering, JobStopped):
            raise  # waited long enough already / the human's own choice
        except WorkflowFailed as e:
            # It would fail the same way again. What to change is the human's choice.
            advice = comfy_wiring.memory_advice(workflow_cfg, settings, e.step) if e.out_of_memory else ""
            if advice:
                e.args = (f"The GPU ran out of memory while unpacking the finished video. Under Advanced on the video's "
                          f"page, a lower {advice} may help.",)
            raise
        except Exception as e:
            # Every try's reason goes in the log the moment it fails: the
            # next try may work, and then nobody would ever learn why the
            # first one didn't (#143, December 2026).
            failures.append(str(e) or type(e).__name__)
            print(f"[generate_dream] >>> try {attempt} of {MAX_ATTEMPTS} failed after "
                  f"{_took(time.monotonic() - started)}: {failures[-1]}", flush=True)
            # New seeds only help when a video came out wrong. Another error
            # is not the seeds' doing, and the human asked for these seeds.
            reroll = isinstance(e, UnusableVideo)
            if attempt < MAX_ATTEMPTS:
                print(f"[generate_dream] trying again with {'new' if reroll else 'the same'} seeds...", flush=True)
    result["error"] = (f"both tries failed: {failures[0]}" if len(set(failures)) == 1 else
                       "; ".join(f"try {i} failed: {why}" for i, why in enumerate(failures, 1)))


if __name__ == "__main__":
    main()
