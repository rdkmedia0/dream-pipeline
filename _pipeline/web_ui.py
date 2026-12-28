"""
web_ui.py -- the local browser front end for dream_step.py.

WHY THIS EXISTS
----------------
--interactive (dream_step.py) proved the "code drives, model only ever
answers one bounded creative question" principle works -- but a plain
terminal input() can't handle pasting multi-line creative content
correctly (it reads one line at a time; a paste with blank lines/
paragraph breaks gets cut off and the rest bleeds into the next
prompt as garbage answers). A real <textarea> in a browser has none of
that problem, and gives the actual human using this something far more
usable than parsing printed menu text: a project list, live status, and
a results panel.

This file is a pure presentation layer -- it imports dream_step and
calls its existing functions directly (compute_status,
build_spec_request_payload, _generate_and_write_spec, do_generate,
do_rework, do_upload, do_new_project, etc.). No business logic is
duplicated here; this only gathers input from HTTP requests instead of
stdin, and renders output as JSON/HTML instead of print().

The CLI (--status, --write-spec, --interactive, direct flags) is
untouched and still the normal way to drive this pipeline from a
script or by hand -- this is an additional surface, not a replacement.

SECURITY
--------
Binds 127.0.0.1 ONLY, never 0.0.0.0 -- this server can trigger real
file writes and GPU renders. It must never be reachable from outside
this machine. No auth: single user, localhost-only, same trust model
already established for the CLI.
"""
import base64
import concurrent.futures
import email.utils
import io
import json
import os
import re
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import dream_step as ds

# In-memory job tracker for the long-running actions (generate/rework).
# job_id -> {"status": "queued"|"running"|"done"|"failed", "log": [str],
#            "error": str|None, "project": str, "kind": str, "numbers": [int]}
JOBS = {}
JOBS_LOCK = threading.Lock()
# The pictures being drawn on ComfyUI now, by their job's id: which video and
# which picture. Each is a job of kind "picture", for its log.
DRAWING = {}

# Destructive/expensive actions the chat agent proposes (delete a video,
# start a render) are never executed inside the chat tool call itself --
# the tool call only registers what it WOULD do here, keyed by a token,
# and returns that token/description for h_chat to surface to the human
# as an explicit Confirm/Cancel choice. Only h_chat_confirm_action (fired
# by the human clicking Confirm) actually runs it. Short-lived/in-memory
# by design -- a token nobody confirms is just never looked up again.
CHAT_PENDING_ACTIONS = {}
CHAT_PENDING_ACTIONS_LOCK = threading.Lock()

# Video-review "Provide feedback" queue -- a separate, deliberately
# simple lane from JOBS above. Only serializes against ITSELF (one
# feedback-driven rework at a time, in submission order); a manual
# Manage-table render is never blocked by this queue. The one thing
# this DOES guard against is starting a feedback rework while ANYTHING
# else (including a manual render) is already using ComfyUI/the AI
# backend -- see _any_other_job_active -- since two concurrent renders
# have no serialization anywhere in this app and real VRAM/ComfyUI-queue
# contention risk is the whole reason this queue exists in the first
# place, not just ordering feedback items nicely.
#
# The AI-revision step (generate_feedback_revision) happens BEFORE
# anything lands in this queue now (see h_preview_feedback/
# h_accept_feedback) -- a human reviews and approves the proposed
# content first, and h_accept_feedback writes it to disk synchronously
# (cheap, no VRAM) right then. So by the time an item is queued here,
# there's nothing left to decide -- this queue exists purely to
# serialize the RENDER against other ComfyUI/AI activity, same as
# before, just without a "note" to act on anymore.
FEEDBACK_QUEUE = []  # [{"project": str, "number": int}, ...]
FEEDBACK_QUEUE_LOCK = threading.Lock()
FEEDBACK_WORKER_RUNNING = False
FEEDBACK_STATUS = {"current": None, "queue_length": 0, "last_result": None}
FEEDBACK_STATUS_LOCK = threading.Lock()

# Started lazily -- only once a human actually schedules an upload
# auto-retry (see h_schedule_upload_retry), never unconditionally at
# server start. Purely opt-in: nothing here ever decides on its own to
# wait 24 hours and try again (see ds.schedule_upload_retry's own
# comment on why do_upload never calls it automatically either).
UPLOAD_RETRY_POLLER_LOCK = threading.Lock()
UPLOAD_RETRY_POLLER_RUNNING = False
UPLOAD_RETRY_POLL_INTERVAL_S = 300

# In-memory cache of the credentials from the last successful
# client_secret authorization (Settings' Save/Reauthorize action) --
# an in-process speedup only; the actual persistence is the encrypted
# file _youtube_test_token_path() writes (see _save_youtube_test_creds),
# so this survives a server restart too, not just repeat clicks within
# one running process. Lets "Test connection" re-verify without popping
# a browser open every time by reusing this already-consented token
# (refreshing it via its own refresh_token if expired, still no browser
# needed). Cleared whenever the client_secret itself is saved fresh or
# removed, since a different/updated client invalidates whatever was
# tested before.
_YOUTUBE_TEST_CREDS = None

# Cross-site request guard. "No auth, bound to 127.0.0.1" (module
# docstring) keeps OTHER MACHINES out, but not other WEB PAGES in this
# same browser: any site the human has open can fire
# fetch("http://127.0.0.1:8420/api/project/delete", {method: "POST", ...})
# at this server (cross-site request forgery -- the JSON body doesn't
# need a preflight when sent as text/plain, and nothing here checked the
# content type). Handler._dispatch closes that with one check that needs
# no configuration and works behind any reverse proxy under any name:
#   a POST carrying an Origin header must have the SAME hostname as the
#   Host header the request arrived with. A browser always sends the
#   page's own origin, so a page on evil.example posting to this server
#   (however it's named) carries Origin: https://evil.example and fails;
#   the GUI's own page carries the same name it was loaded under and
#   passes. Requests with no Origin at all (curl, scripts, the
#   .claude/settings.json allowlist) are unaffected.
# Optional hardening, DREAM_PIPELINE_ALLOWED_HOSTS (comma-separated
# hostnames): when set, the Host header itself must ALSO be one of those
# names (or loopback, or the explicit --host this server bound). That
# additionally defeats DNS rebinding -- an attacker pointing their own
# domain at this server's address, so Origin and Host would both read
# evil.example and match. It is opt-in because the correct value is
# whatever name the human types into the browser, which only they know;
# defaulting it to loopback-only (2026-09-03, v1.0.2-v1.0.4) broke every
# existing reverse-proxy deployment on upgrade. See docker-compose.yml /
# .env.example for the setting.
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_BOUND_HOST = "127.0.0.1"  # what serve() actually bound; read by _allowed_hosts()
# Keyframe uploads arrive as base64 inside the JSON body (h_image_upload)
# and are the largest legitimate request by far; nothing real comes
# anywhere near this. Without a cap, `rfile.read(Content-Length)` would
# allocate whatever a client claimed.
MAX_BODY_BYTES = 64 * 1024 * 1024


def _allowed_hosts():
    """None when DREAM_PIPELINE_ALLOWED_HOSTS is unset (no Host pinning --
    the default), else the set of hostnames the Host header may carry."""
    extra = os.environ.get("DREAM_PIPELINE_ALLOWED_HOSTS", "").strip()
    if not extra:
        return None
    hosts = set(_LOOPBACK_HOSTS)
    if _BOUND_HOST and _BOUND_HOST not in ("0.0.0.0", "::", ""):
        hosts.add(_BOUND_HOST.lower())
    hosts.update(h.strip().lower() for h in extra.split(",") if h.strip())
    return hosts


def _hostname_of(value):
    """'127.0.0.1:8420', 'http://localhost:8420', '[::1]:8420' -> the bare
    hostname, lowercased; '' for anything unparseable (or 'null', the
    Origin a sandboxed/file:// page sends -- never a legitimate caller
    of this server)."""
    if not value:
        return ""
    if "://" not in value:
        value = "//" + value
    try:
        return (urllib.parse.urlsplit(value).hostname or "").lower()
    except ValueError:
        return ""

# Guards against a real race: clicking "Test connection" while a
# "Reauthorize" job is still mid-flight (before its browser consent
# completes and a cached token exists) sees no cache yet and would start
# its OWN independent auth job -- two separate browser windows fighting
# each other. Holds the in-flight job's id so a second call while one is
# already running returns that SAME job_id instead of starting a new one.
# One per project (None: the key in Settings), so two channels can be
# connected side by side and neither gets the other's sign-in.
_YOUTUBE_AUTH_JOBS = {}

# Pending redirect-based OAuth flows (see upload_dream.build_redirect_flow) --
# state -> {"event": threading.Event, "code": str|None, "error": str|None}.
# A job thread registers one here right after generating the auth URL,
# then blocks on its Event; h_youtube_oauth_submit (a completely separate
# request -- our own frontend POSTing the URL a human pasted back after
# clicking Allow in their own browser, possibly on a different machine)
# looks the pending entry up by `state`, fills in code/error, and sets
# the Event to wake the waiting job back up. Keyed by state (not job_id)
# because that's the only value both sides share: it's embedded in
# auth_url by authorization_url() and echoed back in the pasted URL's
# own query string.
_PENDING_YT_OAUTH = {}
_PENDING_YT_OAUTH_LOCK = threading.Lock()
# How long a job waits for the human to complete the browser step before
# giving up -- generous since it's a human-paced action (open tab, sign
# in, click Allow), not a machine one.
_YT_OAUTH_TIMEOUT_S = 300


class _LiveLog(io.TextIOBase):
    """Redirect target for print() during a background job -- every write()
    is appended to the job's log list immediately, so /api/job/<id> can
    return a live-growing transcript while the job is still running, the
    same raw text the CLI would have printed (not reworded)."""
    def __init__(self, job_id):
        self.job_id = job_id
        self._buf = ""

    def write(self, s):
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            # Wall-clock prefix -- every line otherwise only carries
            # whatever relative "done in N.Ns" timing an individual
            # print() call happens to include (see _log_ai_call), with no
            # way to tell from the log itself WHEN a step actually
            # happened, or how stale the last few lines are versus right
            # now. Blank lines (pure spacing in a multi-paragraph print)
            # skip the prefix so they stay genuinely blank.
            with JOBS_LOCK:
                if line.strip():
                    # ComfyUI writes in a render's log too, so there each line says whose it is.
                    if "comfy_since" in JOBS[self.job_id] and not re.match(r"\[\w+\] ", line):
                        line = f"[tool] {line}"
                    line = f"[{time.strftime('%H:%M:%S')}] {line}"
                JOBS[self.job_id]["log"].append(line)
                # generate_dream.py prints one of these right before EVERY
                # queue_prompt() call (T2I keyframes/first-frame, and the
                # main video render) -- surfaces which graph is actually
                # running right now (a multi-stage i2v/fml2v render spends
                # real time in a T2I sub-stage the human otherwise can't
                # tell apart from the main video stage in the progress
                # line, which only ever showed a bare percent).
                stage_marker = "[generate_dream] stage: "
                stage_idx = line.find(stage_marker)
                if stage_idx != -1:
                    JOBS[self.job_id]["stage"] = line[stage_idx + len(stage_marker):]
                # dream_step.py prints this once per Tale right before
                # dispatching that Tale's render_dream.py call -- the only
                # signal of which number in a multi-number batch is
                # actually being worked on right now (JOBS[...]["numbers"]
                # is the whole batch, unchanged for its whole duration).
                m = re.search(r"\[dream_step\] rendering #(\d+) via render_dream\.py", line)
                if m:
                    JOBS[self.job_id]["current_number"] = int(m.group(1))
                    JOBS[self.job_id]["number_started_at"] = time.time()
        return len(s)

    def flush(self):
        pass


class _StdoutRouter(io.TextIOBase):
    """Installed ONCE as the real sys.stdout, never reassigned again --
    routes each write() to whatever target the CURRENT THREAD registered
    (via a threading.local()), falling back to the real original stdout
    for threads that never registered one (e.g. the main thread, or a
    request thread doing nothing log-captured).

    "Render video" dispatches a "generate" job AND a "rework" job as two
    separate background threads for the same numbers (see
    h_generate_or_rework's two _start_job calls). A straight
    `sys.stdout = _LiveLog(job_id)` reassignment would touch one
    process-global attribute with no thread affinity: whichever of those
    two threads finishes first would reset sys.stdout back to whatever IT
    captured as "old_stdout", silently ripping out the OTHER
    (still-running) thread's redirect too -- its print() output would go
    to the real terminal from then on, invisible to JOBS[...]["log"] for
    the rest of that job's life. A thread-local target sidesteps this
    entirely: each thread's redirect is independent, so one thread
    finishing can never disturb another thread's in-flight capture."""
    def __init__(self, real_stdout):
        self._real = real_stdout
        self._local = threading.local()

    def set_target(self, target):
        self._local.target = target

    def clear_target(self):
        self._local.target = None

    def write(self, s):
        target = getattr(self._local, "target", None)
        return (target or self._real).write(s)

    def flush(self):
        target = getattr(self._local, "target", None)
        (target or self._real).flush()


# Installed once at import time -- individual jobs/requests call
# set_target()/clear_target() on THIS SAME instance (see _StdoutRouter's
# docstring for why per-thread targeting replaced straight `sys.stdout =
# ...` reassignment) rather than ever touching sys.stdout again.
_STDOUT_ROUTER = _StdoutRouter(sys.stdout)
sys.stdout = _STDOUT_ROUTER


def _run_job(job_id, fn, *args, **kwargs):
    with JOBS_LOCK:
        JOBS[job_id]["status"] = "running"
        JOBS[job_id]["started_at"] = time.time()
        kind = JOBS[job_id]["kind"]
    if kind in ("generate", "rework", "picture"):
        # _COMFYUI_LAST_PROGRESS is only ever updated BY the listener when
        # it hears a fresh progress_state event -- with nothing clearing
        # it when a NEW render starts, the display would keep showing the
        # PREVIOUS render's near-100%-complete progress for the first
        # several seconds of a brand new one (e.g. "97% -- 0m 8s elapsed"
        # on a render that had barely begun), until the new job's own
        # first event finally overwrote it. Reset it the instant a new
        # render job actually starts, so there's a clean "no data yet"
        # gap instead of misleadingly stale numbers.
        with _COMFYUI_PROGRESS_LOCK:
            _COMFYUI_LAST_PROGRESS.update(
                {"percent": None, "step": None, "total_steps": None, "node": None, "updated_at": 0.0,
                 "moved_at": None})
    if kind in ("generate", "rework", "feedback-rework", "picture"):
        before = _comfy_log_entries()
        with JOBS_LOCK:
            JOBS[job_id].update(comfy_since=before[-1]["t"] if before else "")
        threading.Thread(target=_follow_comfy_log, args=(job_id,), daemon=True).start()
    _STDOUT_ROUTER.set_target(_LiveLog(job_id))
    try:
        result = fn(*args, **kwargs)
        _update_comfy_log(job_id)
        with JOBS_LOCK:
            # A cancelled batch returns normally, like a finished one. The
            # "cancelled" flag is set by h_cancel_job BEFORE it stops
            # anything, so this check can't lose a race with it.
            if JOBS[job_id].get("cancelled"):
                JOBS[job_id]["status"] = "failed"
                JOBS[job_id]["error"] = "Cancelled by user"
            elif result is False:
                JOBS[job_id]["status"] = "failed"
                JOBS[job_id]["error"] = JOBS[job_id].get("error") or "See log above for what failed."
            else:
                JOBS[job_id]["status"] = "done"
    except (Exception, SystemExit) as e:
        # SystemExit too: it is how dream_step refuses things, and a job
        # that ended with one stayed "running" forever.
        why = str(e)
        _update_comfy_log(job_id)
        if not isinstance(e, (SystemExit, RuntimeError, ValueError)):
            traceback.print_exc(file=sys.stdout)  # a fault in the tool: the log says where
            why = f"{type(e).__name__}: {e}"
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = "Cancelled by user" if JOBS[job_id].get("cancelled") else why
    finally:
        _STDOUT_ROUTER.clear_target()


def _start_job(project, kind, numbers, fn, *args, job_id=None, **kwargs):
    job_id = job_id or uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "queued", "log": [], "error": None, "started_at": None,
                         "project": project, "kind": kind, "numbers": numbers,
                         "cancelled": False}
    t = threading.Thread(target=_run_job, args=(job_id, fn) + args, kwargs=kwargs, daemon=True)
    t.start()
    return job_id


def _any_other_job_active():
    """True if any Manage-table render/rework job is currently
    queued/running -- checked before firing each queued feedback item
    so the feedback worker never starts a second ComfyUI/AI call
    alongside one already in flight. One-directional: a manual render
    never waits on the feedback queue, only the feedback queue waits on
    it, so nothing about the existing render path needs to change."""
    with JOBS_LOCK:
        return any(j.get("status") in ("queued", "running") for j in JOBS.values())


def _run_feedback_queue():
    """Background worker, started once when the first feedback item is
    queued and exits once the queue drains (a fresh accept restarts it).
    Processes exactly one item at a time, in submission order. The
    AI-revision step already happened (and was already written to disk)
    in h_accept_feedback, before the item ever reached this queue -- see
    FEEDBACK_QUEUE's own module comment -- so all this does is render,
    through the exact same _start_job/with_vram_guard/do_rework path a
    manual Manage-table rework uses, and block on that job's own
    completion before moving to the next queued item."""
    global FEEDBACK_WORKER_RUNNING
    while True:
        with FEEDBACK_QUEUE_LOCK:
            if not FEEDBACK_QUEUE:
                FEEDBACK_WORKER_RUNNING = False
                return
        # It stays in the queue until its turn, so the page can show it waiting.
        while _any_other_job_active():
            time.sleep(2)
        with FEEDBACK_QUEUE_LOCK:
            item = FEEDBACK_QUEUE.pop(0)
            with FEEDBACK_STATUS_LOCK:
                FEEDBACK_STATUS["queue_length"] = len(FEEDBACK_QUEUE)
        with FEEDBACK_STATUS_LOCK:
            FEEDBACK_STATUS["current"] = {"number": item["number"]}
        ds.resolve_project_globals(item["project"])
        error = None
        job_id = uuid.uuid4().hex[:12]
        _start_job(item["project"], "feedback-rework", [item["number"]],
                   ds.with_vram_guard, ds.do_rework, [item["number"]],
                   randomize_seeds=False, type_arg=None, verbose=True, job_id=job_id,
                   cancel_check=lambda j=job_id: JOBS.get(j, {}).get("cancelled", False))
        while True:
            with JOBS_LOCK:
                status = JOBS.get(job_id, {}).get("status")
                job_error = JOBS.get(job_id, {}).get("error")
            if status not in ("queued", "running"):
                if status == "failed":
                    error = job_error or "render failed -- see job log"
                break
            time.sleep(2)
        with FEEDBACK_STATUS_LOCK:
            FEEDBACK_STATUS["last_result"] = {"number": item["number"], "ok": error is None, "detail": error}
            FEEDBACK_STATUS["current"] = None


def _run_upload_retry_poller():
    """Background worker, started once when a human first schedules an
    upload auto-retry (see h_schedule_upload_retry) and left running
    indefinitely after that -- unlike the feedback queue, this can't
    just exit once nothing's due right now, since the whole point is
    noticing a retry that becomes due possibly a day+ later. Wakes every
    UPLOAD_RETRY_POLL_INTERVAL_S and hands each due project's own
    resolve_project_globals/do_upload/outcome-recording through
    _STDOUT_ROUTER's per-thread target -- this poller runs on its own
    dedicated thread, so its target persists across the whole loop
    without disturbing any other concurrent request's own capture."""
    _STDOUT_ROUTER.set_target(io.StringIO())  # discard this thread's own log noise by default
    while True:
        time.sleep(UPLOAD_RETRY_POLL_INTERVAL_S)
        for name, retry in ds.due_upload_retry_projects():
            try:
                job_id = _start_upload(name, retry["numbers"], False)
            except ValueError:
                continue    # one is running: try again next time
            while True:
                with JOBS_LOCK:
                    job = dict(JOBS[job_id])
                if job["status"] not in ("queued", "running"):
                    break
                time.sleep(2)
            ds.resolve_project_globals(name)
            log = "\n".join(job["log"] + ([job["error"]] if job["error"] else []))
            pc = job.get("pending_confirmation")
            if job["error"] or pc and (pc.get("already_published") or pc.get("diagnose") or pc.get("conflict")):
                # Needs a human decision this poller can't make -- stop
                # retrying an unresolvable state every poll indefinitely;
                # the human resolves it manually next time they open
                # Upload (the normal reactive flow handles it from there).
                ds.cancel_upload_retry()
                ds._write_upload_retry_result("needs_attention", log)
            elif pc and pc.get("upload_limit"):
                # Hit the SAME limit again -- leave the (now-stale)
                # schedule in place rather than deleting it; this poller
                # never decides to reschedule on the human's behalf, same
                # opt-in-only rule as scheduling itself.
                ds._write_upload_retry_result("limit_again", log)
            else:
                ds.cancel_upload_retry()
                ds._write_upload_retry_result("done", log)


def h_preview_feedback(qs, body):
    """The video-review player's "Provide feedback" action, step one --
    generates a proposed revision for the human to review (see
    dream_step.generate_feedback_revision) WITHOUT writing or queuing
    anything yet. h_accept_feedback below is what actually commits to
    it. A synchronous call (not queued against _any_other_job_active()
    like the render itself) -- it's a plain AI text call, no VRAM/
    ComfyUI contention risk, so there's no reason to make the human wait
    behind an unrelated render just to see a proposal."""
    project = _project_from_body(body)
    number = int(body["number"])
    note = (body.get("note") or "").strip()
    if not note:
        raise ValueError("feedback text is required")
    ds.resolve_project_globals(project)
    spec_path = ds.DATA_DIR / f"spec_{number:03d}.json"
    if not spec_path.exists():
        raise ValueError(f"#{number}: no spec on disk -- nothing to give feedback on.")
    existing = json.loads(spec_path.read_text(encoding="utf-8"))
    workflow = existing.get("workflow", "fp8_t2v")
    fields = {k: existing.get(k, "") for k in ds.ROW_SPEC_FIELDS}
    result, model = ds.generate_feedback_revision(number, workflow, fields, note)
    if result is None:
        raise ValueError("nothing left for the AI to revise -- every field is already "
                          "locked/unchanged.")
    if result["kind"] == "error":
        raise ValueError(result["text"])
    if result["kind"] == "advice":
        return {"ok": True, "kind": "advice", "text": result["text"], "model": model}
    return {"ok": True, "kind": "revision", "content": result["content"],
            "change_summary": result["change_summary"], "model": model}


def h_accept_feedback(qs, body):
    """The video-review player's "Provide feedback" action, step two --
    writes a revision the human has already seen and approved in the
    review UI (see h_preview_feedback), then queues its render, starting
    immediately if the feedback worker isn't already busy (see
    _run_feedback_queue), or joining the line behind whatever's ahead of
    it otherwise. The write itself is synchronous (cheap, no VRAM) --
    only the render joins the serialized queue."""
    project = _project_from_body(body)
    number = int(body["number"])
    content = body.get("content")
    if not isinstance(content, dict):
        raise ValueError("content (the approved revision) is required")
    ds.resolve_project_globals(project)
    ds.refuse_if_locked(number)
    ds.accept_feedback_revision(number, content)
    global FEEDBACK_WORKER_RUNNING
    with FEEDBACK_QUEUE_LOCK:
        FEEDBACK_QUEUE.append({"project": project, "number": number})
        position = len(FEEDBACK_QUEUE)
        start_worker = not FEEDBACK_WORKER_RUNNING
        if start_worker:
            FEEDBACK_WORKER_RUNNING = True
    # Update the status snapshot immediately, not just when the worker
    # next pops an item -- otherwise a freshly-accepted item sits in
    # FEEDBACK_QUEUE for however long the current one takes while the
    # status endpoint still reports the queue as empty.
    with FEEDBACK_STATUS_LOCK:
        FEEDBACK_STATUS["queue_length"] = position
    if start_worker:
        threading.Thread(target=_run_feedback_queue, daemon=True).start()
    return {"ok": True, "queued_position": position}


def h_feedback_queue_status(qs, body):
    """Polled by the player's status overlay while a feedback rework is
    queued/running -- pure read, no side effects. queued_numbers (in
    submission order) lets the frontend show a status scoped to whatever
    video is CURRENTLY on screen -- "rendering" if it's status["current"],
    "queued, position N" if it's in this list, or nothing at all if it's
    neither -- rather than one global banner that keeps talking about
    some other video's status after the human navigates away from it."""
    with FEEDBACK_STATUS_LOCK:
        status = dict(FEEDBACK_STATUS)
    with FEEDBACK_QUEUE_LOCK:
        status["queued_numbers"] = [item["number"] for item in FEEDBACK_QUEUE]
    return status


# ComfyUI stops a render only between two steps, and one that hangs not at
# all. Then the next render waits behind it without anybody knowing why.
_CANCEL_GRACE_S = 300
_CANCEL_LOOK_EVERY_S = 10
_STILL_BUSY = {"since": None}


def _running_in_comfyui():
    """The IDs of what ComfyUI is running; None when it doesn't answer."""
    try:
        with urllib.request.urlopen(f"{ds.load_config()['comfyui_url']}/queue", timeout=5) as resp:
            return {item[1] for item in json.loads(resp.read().decode("utf-8"))["queue_running"]}
    except Exception:
        return None


def _watch_cancelled(ids):
    """Until ComfyUI has let go of what it ran at the cancel. After
    _CANCEL_GRACE_S the pages are told (h_health)."""
    since = time.time()
    while ids:
        time.sleep(_CANCEL_LOOK_EVERY_S)
        now = _running_in_comfyui()
        if now is not None and not ids & now:
            break
        if now is not None and time.time() - since >= _CANCEL_GRACE_S:
            _STILL_BUSY["since"] = int(since)
    _STILL_BUSY["since"] = None


def h_cancel_job(qs, body, job_id):
    """Cancels through ComfyUI's own API, plus the "cancelled" flag that
    dream_step passes on to the render (see _run_render_command), so one
    that is waiting for ComfyUI to come back stops too -- no local process
    killing. Killing the tracked render_dream.py subprocess doesn't work:
    it does a BLOCKING subprocess.run() for generate_dream.py (the actual
    ComfyUI-polling worker) as a further child, and terminating just the
    parent on Windows does NOT kill its children -- the grandchild would
    be left running orphaned, continuing to poll ComfyUI and finish the
    render on its own. A process-tree kill would fix that specific
    problem, but stays fundamentally local-machine-only (relies on
    os-level PIDs this web server can see) -- this
    pipeline's ComfyUI/ Ollama/GPU can legitimately run on a different
    host than this web server (see session notes on the Linux/Cloudflare
    question), where no local PID for the render even exists to kill.
    ComfyUI's own /interrupt already stops the actual GPU work outright,
    and generate_dream.py's wait_for_history() already raises cleanly the
    moment it sees the resulting "error" status entry (same code path as
    any other ComfyUI-side failure) -- the wrapper process chain exits on
    its own within one poll cycle (~5s) with NO killing needed at all,
    and this same mechanism works identically whether ComfyUI is on this
    machine or a remote one, since it's pure HTTP either way."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise ValueError("unknown job id")
        if job["status"] not in ("queued", "running"):
            return {"ok": False, "message": f"job is already {job['status']}, nothing to cancel"}
        job["cancelled"] = True
    threading.Thread(target=_watch_cancelled, args=(_running_in_comfyui(),), daemon=True).start()
    try:
        comfyui_url = ds.load_config()["comfyui_url"]
        req = urllib.request.Request(f"{comfyui_url}/interrupt", method="POST")
        urllib.request.urlopen(req, timeout=5)
    except Exception:
        pass  # best-effort -- the cancelled flag + wait_for_history's own error handling still apply
    # Unload models / free cached VRAM too, same as a normal completed
    # render's own cleanup -- otherwise a cancelled render leaves
    # ComfyUI holding VRAM from the interrupted execution indefinitely.
    # ds.load_config() (dream_step's plain config) has no "comfyui_ports"
    # key -- only vram_guard's own load_config() derives and adds that
    # from comfyui_url. Passing the wrong one raises KeyError('comfyui_ports'),
    # which -- happening AFTER cancelled is already set and /interrupt
    # already sent -- would still leave the cancel itself working, but
    # would keep this handler from ever sending a response, so the
    # browser would see a bare connection-reset instead of {"ok": true}.
    ds.vram_guard.comfyui_free_vram(ds.vram_guard.load_config())
    return {"ok": True}


_COMFYUI_LAST_PROGRESS = {"percent": None, "step": None, "total_steps": None, "node": None, "updated_at": 0.0,
                          "moved_at": None}   # when the step or the node last changed
_COMFYUI_PROGRESS_LOCK = threading.Lock()


def _comfyui_progress_listener():
    """Runs forever in its own background daemon thread (started once from
    serve()): keeps ONE persistent websocket connection open to ComfyUI and
    updates _COMFYUI_LAST_PROGRESS the instant a progress_state event
    arrives, instead of every /api/job poll opening its own short-lived
    connection and racing to catch the next event within a couple seconds.

    A fresh per-poll connection under a short wait can legitimately miss a
    progress_state event even with zero contention, whenever a render
    step takes longer than the wait window between broadcasts (normal for
    a real video render) -- the connection just times out with no percent,
    showing "ComfyUI: rendering" with no percentage even while the render is
    actively progressing. A single long-lived connection that's always
    listening can't miss an event that way; callers just read whatever it
    last heard."""
    import asyncio

    async def _listen_forever():
        import aiohttp
        while True:
            try:
                comfyui_url = ds.load_config()["comfyui_url"]
                ws_url = comfyui_url.replace("http://", "ws://").replace("https://", "wss://")
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(
                            f"{ws_url}/ws?clientId={ds.COMFYUI_CLIENT_ID}", heartbeat=20) as ws:
                        async for msg in ws:
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                continue
                            data = json.loads(msg.data)
                            if data.get("type") != "progress_state":
                                continue
                            # A whole-graph fraction (nodes finished + current node's
                            # fraction, over total nodes) would be misleading: the i2v
                            # graph has ~47 nodes total but only 2 of them (the two
                            # sampler stages) take any real time -- the other ~45
                            # (loaders, math expressions, primitives) all finish within
                            # the first second. That would push finished/total to
                            # ~95%+ almost immediately and leave it sitting there for
                            # the entire multi-minute render, while the 2 nodes
                            # actually doing the work barely move the number, since
                            # counting nodes as if they take equal time is a flawed
                            # assumption. Shows exactly what ComfyUI's own console
                            # reports for whichever node is currently running
                            # (step/max, the same "6/8" a human watching ComfyUI's
                            # terminal sees) -- resets per stage, same as ComfyUI's own
                            # display does, but at least it's never dishonest about
                            # overall completion. The job's own elapsed-time counter
                            # (see h_job/started_at) is what actually answers "how much
                            # has this taken so far," monotonically, without needing to
                            # fake a percentage.
                            nodes = data.get("data", {}).get("nodes", {})
                            running = [{"id": i, **n} for i, n in nodes.items() if n.get("state") == "running"]
                            with _COMFYUI_PROGRESS_LOCK:
                                if running:
                                    node = max(running, key=lambda n: n.get("value") or 0)
                                    step, total = node.get("value") or 0, node.get("max") or 0
                                    # One step only (loading a model, turning the frames
                                    # into a video) is no progress to show: 0% for minutes
                                    # looked stuck. Its name says what it is at.
                                    if (node["id"], step) != (_COMFYUI_LAST_PROGRESS["node"], _COMFYUI_LAST_PROGRESS["step"]):
                                        _COMFYUI_LAST_PROGRESS["moved_at"] = time.time()
                                    _COMFYUI_LAST_PROGRESS.update({
                                        "percent": int(step / total * 100) if total > 1 else None,
                                        "step": step, "total_steps": total, "node": node["id"],
                                        "updated_at": time.time(),
                                    })
                                # else: a genuine brief gap between nodes (nothing
                                # running right now) -- deliberately NOT touched here,
                                # so the UI keeps showing the last real value instead of
                                # flickering to blank for a transitional instant; the
                                # staleness check in _comfyui_progress() is what
                                # actually decides when a value is too old to trust.
            except Exception as e:
                # Swallowing every failure silently -- wrong URL, connection
                # refused, a missing dependency, a protocol error, anything --
                # and just retrying forever would look identical from the
                # outside to "ComfyUI's progress_state events just aren't
                # arriving yet," with zero way to tell them apart. Printed
                # once per distinct error message (not every 2s retry) so
                # a real persistent failure is actually visible in the
                # server console without spamming it.
                msg = f"{type(e).__name__}: {e}"
                if msg != _comfyui_progress_listener._last_error:
                    print(f"[web_ui] ComfyUI progress websocket connection failed "
                          f"({msg}) -- percent/step won't show until this resolves. "
                          f"Retrying every 2s.", flush=True)
                    _comfyui_progress_listener._last_error = msg
            await asyncio.sleep(2)  # ComfyUI unreachable/restarting/idle -- back off, then reconnect

    asyncio.run(_listen_forever())


_comfyui_progress_listener._last_error = None


def _comfyui_progress():
    """ComfyUI queue status via its plain HTTP /queue endpoint (confirms
    queued/running and how many jobs are ahead) plus real step-level
    percentage read from _COMFYUI_LAST_PROGRESS, kept fresh by the
    persistent background listener (_comfyui_progress_listener) instead of
    opened fresh on every call -- see that function's docstring for why.

    No staleness cutoff on the cached percent/step: a time-based cutoff
    would make the display flicker between "-- N% (step X/Y)" and bare
    "rendering" every time the gap between two progress_state events
    (e.g. a slower step, or the pause between finishing one sampler stage
    and the next one starting) happens to exceed the cutoff -- the render
    is still genuinely progressing the whole time, so blanking the last
    known value would be actively misleading, not honest. The real
    staleness case (data left over from a PREVIOUS, already-finished
    render) is handled at the source instead: _run_job resets
    _COMFYUI_LAST_PROGRESS the instant a NEW render job starts, so
    there's no "old render's numbers bleeding into a new one" scenario
    left for a time-based cutoff to guard against here."""
    comfyui_url = ds.load_config()["comfyui_url"]
    try:
        with urllib.request.urlopen(f"{comfyui_url}/queue", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        running = len(data.get("queue_running", []))
        pending = len(data.get("queue_pending", []))
        result = {"comfyui": "rendering" if running else ("queued" if pending else "idle"),
                   "queue_pending": pending}
    except Exception:
        result = {"comfyui": "unknown", "queue_pending": None}
    if result["comfyui"] == "rendering":
        with _COMFYUI_PROGRESS_LOCK:
            progress = dict(_COMFYUI_LAST_PROGRESS)
        if progress["percent"] is not None:
            result["percent"] = progress["percent"]
            result["step"] = progress["step"]
            result["total_steps"] = progress["total_steps"]
        # What the workflow itself calls the node that is running.
        try:
            node = data["queue_running"][0][2].get(progress["node"]) or {}
            result["node"] = (node.get("_meta") or {}).get("title") or node.get("class_type")
        except (LookupError, TypeError, AttributeError):    # between two nodes, or another ComfyUI
            pass
    return result


# ComfyUI's own console, in the job's log: it says which models load, how fast
# a step is and, when a render hangs, where. /internal/logs/raw is what its own
# log panel reads. It is not a promised address, so with a ComfyUI without it
# the log just has our own lines.
_COMFY_LOG_EVERY_S = 3


def _comfy_log_entries():
    """ComfyUI's last console output, oldest first: [{"t": time, "m": text}]."""
    try:
        with urllib.request.urlopen(f"{ds.load_config()['comfyui_url']}/internal/logs/raw", timeout=5) as resp:
            entries = json.loads(resp.read().decode("utf-8"))["entries"]
        return [e for e in entries if isinstance(e.get("t"), str) and isinstance(e.get("m"), str)]
    except Exception:
        return []


def _add_comfy_text(job, text):
    """Adds console output to the job's log, each line marked as ComfyUI's
    and with the time it was read. A progress bar writes itself over and over
    on one line, so that line is replaced and not repeated."""
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", job.get("comfy_open", "") + text).replace("\r\n", "\n")
    lines = text.split("\n")
    at = job.get("comfy_at")        # where the unfinished line is in the log
    for i, line in enumerate(lines):
        line = next((part for part in reversed(line.split("\r")) if part.strip()), "").rstrip()
        if line:
            line = re.sub(r"^\[(DEBUG|INFO|WARNING|ERROR|CRITICAL)\]", lambda m: m.group(0).lower(), line)
            line = f"[{time.strftime('%H:%M:%S')}] [comfyui] {line}"
            if at is None:
                at = len(job["log"])
                job["log"].append(line)
            else:
                job["log"][at] = line
        if i < len(lines) - 1:
            at = None
    job["comfy_open"], job["comfy_at"] = lines[-1][-5000:], at


def _update_comfy_log(job_id):
    """Adds what ComfyUI wrote since the last look to the job. Told apart by
    ComfyUI's own times: its clock need not agree with ours."""
    entries = _comfy_log_entries()
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job or "comfy_since" not in job:
            return
        new = [e for e in entries if e["t"] > job["comfy_since"]]
        if new:
            job["comfy_since"] = new[-1]["t"]
            _add_comfy_text(job, "".join(e["m"] for e in new))


def _follow_comfy_log(job_id):
    """Reads along while the job runs, whether or not a page is open, so
    ComfyUI's lines stand where they belong between ours."""
    while JOBS.get(job_id, {}).get("status") == "running":
        _update_comfy_log(job_id)
        time.sleep(_COMFY_LOG_EVERY_S)


# ---------------------------------------------------------------------------
# Request handlers -- each one gathers input from the HTTP request (never
# from stdin) and calls the exact same dream_step functions --interactive
# uses. No parallel business logic.
# ---------------------------------------------------------------------------

def _project_from_body(body):
    """Shared by every POST handler that needs a project: pull it from
    the JSON body and resolve it into dream_step's module globals.
    Raises KeyError (same as body["project"] would, same message shape
    as every other required-body-field lookup in these handlers) if
    missing."""
    project = body["project"]
    ds.resolve_project_globals(project)
    return project


def _project_from_qs(qs):
    """Shared by every GET handler that needs a project: pull it from
    the querystring and resolve it into dream_step's module globals."""
    project = qs.get("project", [None])[0]
    if not project:
        raise ValueError("project is required")
    ds.resolve_project_globals(project)
    return project


def h_projects(qs, body):
    return {"projects": ds.list_existing_projects()}


def h_status(qs, body):
    project = _project_from_qs(qs)
    status = ds.compute_status(project)
    # Gates the Analytics tab's visibility -- deliberately NOT tied to
    # this project's own upload history, since a fresh install/lost local
    # data would then hide the tab even though the real YouTube channel
    # and its videos still exist. Instead checks for an actual AUTHORIZED
    # session (a real token from a completed OAuth consent) -- not just a
    # client_secret.json having been pasted in, which proves nothing
    # actually connected yet. Checks both the shared test token
    # (from Settings' "Test connection"/"Reauthorize", any project) and
    # this project's own token -- either one means a working session
    # exists somewhere.
    status["youtube_authorized"] = _youtube_test_token_path().exists() or _token_enc_path().exists()
    # What the page calls this project's videos, and whether they are made
    # here or only managed (see ds.do_new_project).
    status["episode_label"] = ds.get_episode_label()
    status["kind"] = ds.project_kind()
    status["channel_handle"] = ds.load_json(ds.DATA_DIR / "youtube" / "upload_template.json", {}).get("channel_handle")
    return status


def h_new_project(qs, body):
    name = body["name"]
    args = _namespace_from(body, defaults={
        "category_id": "24", "privacy_status": "private", "made_for_kids": "false",
        "default_language": "en", "contains_synthetic_media": "false",
        "description_footer": "", "default_tags": "", "schedule_anchor_number": 1,
        "timezone": "Europe/Zurich", "time_of_day": "00:00:00", "kind": "make",
    })
    log = io.StringIO()
    _STDOUT_ROUTER.set_target(log)
    try:
        ds.do_new_project(name, args)
    finally:
        _STDOUT_ROUTER.clear_target()
    # do_new_project explains a refusal in its log instead of raising.
    if not (ds.projects_root() / name).exists():
        raise ValueError(log.getvalue().replace("[dream_step] >>> ", "").strip() or "The project was not created.")
    if body.get("kind") == "manage":
        # A name typed on the form is kept; a blank one is replaced by the
        # channel's own name when the project is set up from the channel.
        ds.resolve_project_globals(name)
        ds.set_name_from_channel(bool(body.get("name_from_channel")))
    return {"ok": True}


def h_youtube_import_preview(qs, body):
    """What Import from channel would add: reads the channel, writes
    nothing. Needs the project's YouTube sign-in."""
    _project_from_qs(qs)
    return ds.import_channel_videos(write=False)


def h_youtube_import(qs, body):
    """Adds the channel's videos the project doesn't have yet."""
    _project_from_body(body)
    log = io.StringIO()
    _STDOUT_ROUTER.set_target(log)
    try:
        out = ds.import_channel_videos(write=True)
    finally:
        _STDOUT_ROUTER.clear_target()
    return {**out, "log": log.getvalue()}


def h_channel_setup_get(qs, body):
    """Set up from the channel: what it would write, from files already
    here (imported videos, numbers, a drafted premise). Reads only."""
    _project_from_qs(qs)
    return ds.channel_setup_proposal()


def h_channel_setup_premise(qs, body):
    """Drafts the premise from the channel's best videos: one AI call,
    billed when the creative backend is Gemini. Saves the draft only."""
    _project_from_body(body)
    return ds.draft_channel_premise((body.get("comment") or "").strip())


def h_channel_setup_apply(qs, body):
    """Writes what the person approved on the setup screen."""
    _project_from_body(body)
    return ds.apply_channel_setup(body)


def h_project_rename(qs, body):
    old_name = body["old_name"]
    new_name = (body.get("new_name") or "").strip()
    if not new_name:
        raise ValueError("new_name is required")
    ds.rename_project(old_name, new_name)
    return {"ok": True, "name": new_name}


def h_project_delete(qs, body):
    name = body["name"]
    ds.delete_project(name)
    return {"ok": True}


def h_creative_fields_get(qs, body):
    """This project's Creative tab FORM fields, parsed live from its
    CREATIVE.md -- see ds.creative_fields(). Also hands back the dropdown
    option lists (genre/style/duration/resolution) so the form's
    datalists stay server-defined, one source, instead of a duplicated
    JS copy that could drift from dream_step.py's own constants."""
    _project_from_qs(qs)
    fields = ds.creative_fields()
    return {
        **fields,
        "genre_options": list(ds.GENRE_OPTIONS),
        "funny_genres": list(ds.jokes.FUNNY_GENRES),
        "style_options": list(ds.STYLE_OPTIONS),
        "script_formats": _script_formats(),
        "duration_options": list(ds.DURATION_OPTIONS),
        "resolution_options": list(ds.RESOLUTION_OPTIONS),
    }


def h_creative_page_get(qs, body):
    """Everything the Creative tab shows, in one call (v1.12.0): its fields,
    its rules with what each is sent with, the video defaults, and which
    AI a draft would call (Gemini is paid per call)."""
    _project_from_qs(qs)
    threading.Thread(target=_find_workflow_settings, daemon=True).start()    # ComfyUI may have been off
    uses = ds.golden_rules_section_uses()
    if_empty = ds.golden_rules_section_if_empty()
    return {
        **h_creative_fields_get(qs, body),
        "sections": ds.golden_rules_sections(),
        "section_defs": [{"key": k, "label": l, "hint": h, "uses": sorted(uses.get(k, ())),
                          "if_empty": if_empty.get(k, "")}
                         for k, l, h in ds.golden_rules_section_defs()],
        "word_limit": ds.GOLDEN_RULES_WORD_LIMIT,
        "max_duration_s": ds.MAX_DURATION_S,
        "backend": ds.load_config().get("creative_backend", "ollama"),
        "workflows": ds.workflow_choices(),
        "settings_workflow_id": ds.settings_default_workflow()["id"],
    }


def h_creative_page_save(qs, body):
    """The Creative tab's one Save: see ds.save_creative_page."""
    project = _project_from_body(body)
    ds.save_creative_page(project, body.get("fields"), body.get("sections"), body.get("guide_strengths"),
                          body.get("workflow_settings"))
    return h_creative_page_get({"project": [project]}, {})


def h_creative_page_draft(qs, body):
    """Draft from a sentence: fills the form, writes nothing."""
    _project_from_body(body)
    return ds.draft_creative_page(body.get("sentence"), body.get("parts"), body.get("current"))


def h_concept_list_get(qs, body):
    _project_from_qs(qs)
    return {"entries": ds.list_concept_entries()}


def h_concept_list_move(qs, body):
    _project_from_body(body)
    return {"moved": ds.move_concept_entries_to_end(int(n) for n in (body.get("numbers") or [body.get("number")]))}


def h_concept_list_remove(qs, body):
    _project_from_body(body)
    if body.get("numbers"):
        return {"ok": True, "emptied": ds.remove_concept_entries(body["numbers"])}
    return {"ok": True, "emptied": ds.remove_concept_entry(int(body["number"]))}


def h_concept_list_idea(qs, body):
    _project_from_body(body)
    number = int(body["number"])
    ds.set_concept_idea(number, body.get("title"), body.get("idea"), body.get("line"))
    return {"ok": True, "row": ds.get_manage_row(number)}


def h_concept_list_replace(qs, body):
    _project_from_body(body)
    ds.replace_concept_entry(int(body["number"]), body.get("text") or "")
    return {"ok": True}


def h_script_checks(qs, body):
    """The last script attempts and the check each one failed, newest last:
    read-only, for finding out why scripts keep needing retries."""
    _project_from_qs(qs)
    return {"checks": ds.script_checks()}


def h_golden_rules_get(qs, body):
    """Per-project golden_rules.md, parsed into its fixed form sections
    -- see golden_rules_section_defs() in dream_step.py (structure lives
    in golden_rules_sections.json, not hardcoded in Python)."""
    _project_from_qs(qs)
    return {
        "sections": ds.golden_rules_sections(),
        "section_defs": [{"key": k, "label": l, "hint": h} for k, l, h in ds.golden_rules_section_defs()],
        "word_limit": ds.GOLDEN_RULES_WORD_LIMIT,
    }


def h_golden_rules_discuss(qs, body):
    """Chat-based propose/discuss step behind the Creative tab's 'Check
    the rules' -- see ds.discuss_golden_rules. Never writes to disk: an
    accepted change goes into the form, and the tab's Save writes it."""
    _project_from_body(body)
    sections = body.get("sections") or {}
    message = (body.get("message") or "").strip()
    history = body.get("history") or []
    result, model_label = ds.discuss_golden_rules(sections, message, history)
    result["model"] = model_label
    return result


def h_chat(qs, body):
    project = _project_from_body(body)
    message = (body.get("message") or "").strip()
    if not message:
        raise ValueError("message is required")
    history = body.get("history") or []
    numbers_context = body.get("numbers") or ""
    model = body.get("model") or ""        # "": whoever writes, see Settings
    model_name = (body.get("model_name") or "").strip() or None

    # Destructive/expensive tools live here, not in dream_step.py's own
    # CHAT_BASE_TOOLS, because they need THIS module's job/confirmation
    # infrastructure (_start_job, CHAT_PENDING_ACTIONS) -- see
    # chat_with_agent's own docstring on why that split exists. `pending`
    # is a closure the tool functions below write into; at most one
    # proposal survives per chat turn (a model that called a second
    # propose_* tool after the first would just overwrite it here, same
    # as only ever acting on its LATEST proposal).
    pending = {}

    def _propose_delete_video(number=None, **_ignored):
        entries = [e for e in ds.list_media_folders(project) if e.get("number") == number]
        if not entries:
            return f"ERROR: no video with number {number} in this project."
        entry = entries[0]
        token = uuid.uuid4().hex
        earlier = len(entry.get("reserve") or [])
        with_them = f", with its {earlier} earlier video{'' if earlier == 1 else 's'}" if earlier else ""
        description = (f"Permanently delete video #{number} (\"{entry['folder']}\", currently "
                        f"in {entry['location']}){with_them}. This cannot be undone.")
        pending.clear()
        pending.update(token=token, project=project, description=description,
                        action="delete_video", kwargs={"folder": entry["folder"], "location": entry["location"]})
        return (f"CONFIRMATION REQUIRED -- do NOT say this is done. Tell the human exactly what "
                f"you're about to do: {description} They must click Confirm in the chat for it "
                f"to actually happen.")

    def _propose_render_video(number=None, **_ignored):
        entries = [e for e in ds.list_media_folders(project) if e.get("number") == number]
        if not entries:
            return f"ERROR: no video with number {number} in this project."
        token = uuid.uuid4().hex
        description = (f"Start a render/rework for #{number}. This uses real GPU time and "
                        f"overwrites the current video for that number.")
        pending.clear()
        pending.update(token=token, project=project, description=description,
                        action="render_video", kwargs={"number": number})
        return (f"CONFIRMATION REQUIRED -- do NOT say this is done. Tell the human exactly what "
                f"you're about to do: {description} They must click Confirm in the chat for it "
                f"to actually happen.")

    extra_tools = [
        {"type": "function", "function": {
            "name": "propose_delete_video",
            "description": "Propose permanently deleting one video by its row number -- this "
                            "does NOT delete anything yet, it only registers the action for the "
                            "human to explicitly confirm in the chat UI.",
            "parameters": {"type": "object", "properties": {
                "number": {"type": "integer"}}, "required": ["number"]}}},
        {"type": "function", "function": {
            "name": "propose_render_video",
            "description": "Propose starting a render/rework for one video by its row number -- "
                            "this does NOT start anything yet, it only registers the action for "
                            "the human to explicitly confirm in the chat UI.",
            "parameters": {"type": "object", "properties": {
                "number": {"type": "integer"}}, "required": ["number"]}}},
    ]
    extra_tool_fns = {"propose_delete_video": _propose_delete_video,
                       "propose_render_video": _propose_render_video}

    result = ds.chat_with_agent(project, message, history, numbers_context, model, model_name,
                                 extra_tools=extra_tools, extra_tool_fns=extra_tool_fns)
    if pending:
        with CHAT_PENDING_ACTIONS_LOCK:
            CHAT_PENDING_ACTIONS[pending["token"]] = pending
        result["pending_action"] = {"token": pending["token"], "description": pending["description"]}
    return result


def h_chat_confirm_action(qs, body):
    """Fired only by the human clicking Confirm on a chat-proposed
    destructive action -- see h_chat's propose_* tool closures above for
    how a token gets registered in the first place. Popped (not just
    read) so a token can only ever be confirmed once."""
    project = _project_from_body(body)
    token = (body.get("token") or "").strip()
    with CHAT_PENDING_ACTIONS_LOCK:
        pending = CHAT_PENDING_ACTIONS.pop(token, None)
    if not pending or pending["project"] != project:
        raise ValueError("This confirmation has expired or doesn't match the current project -- ask again in chat.")
    action = pending["action"]
    kwargs = pending["kwargs"]
    if action == "delete_video":
        ds.delete_media_folder(kwargs["folder"], kwargs["location"])
        return {"ok": True, "message": f"Deleted \"{kwargs['folder']}\"."}
    if action == "render_video":
        number = kwargs["number"]
        job_id = uuid.uuid4().hex[:12]
        cancel_check = lambda: JOBS.get(job_id, {}).get("cancelled", False)
        job_id = _start_job(project, "rework", [number], ds.with_vram_guard,
                             ds.do_rework, [number], randomize_seeds=False, type_arg=None,
                             verbose=True, cancel_check=cancel_check, job_id=job_id)
        return {"ok": True, "message": f"Render started for #{number} (job {job_id}).", "job_id": job_id}
    raise ValueError(f"unknown pending action type: {action}")


def h_config_get(qs, body):
    config = ds.load_config()
    # Read-only display helper, not a saved field -- lets Settings show
    # what an EMPTY projects_root actually resolves to, without the
    # frontend needing to know that resolution rule itself.
    config["pipeline_dir_parent"] = str(ds.PIPELINE_DIR.parent)
    return config


def h_config_save(qs, body):
    return ds.save_config(body)


def h_config_reset(qs, body):
    return ds.reset_config_to_defaults()


def h_config_ollama_models(qs, body):
    url = (qs.get("url", [None])[0] or ds.load_config()["ollama_url"]).strip()
    # Hard-bounds the wait the same way check_dependencies' probe does --
    # list_ollama_models' own urlopen(timeout=10) doesn't reliably bound
    # DNS resolution on a garbage/unreachable host (getaddrinfo can hang
    # well past it, especially on Windows), which would otherwise leave
    # Settings' "Refresh models" button looking frozen for however long
    # that took instead of a predictable ~6s.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        try:
            models = pool.submit(ds.list_ollama_models, url).result(timeout=6)
            return {"ok": True, "models": models}
        except concurrent.futures.TimeoutError:
            return {"ok": False, "error": "timed out", "models": []}
        except Exception as e:
            return {"ok": False, "error": str(e), "models": []}


def h_dependencies(qs, body):
    services = qs.get("service")  # e.g. ?service=ollama -- omit for both (default)
    return {"results": ds.check_dependencies(services=services)}


def h_local_addresses(qs, body):
    return {"addresses": sorted(ds.local_machine_addresses())}


def h_test_all_connections(qs, body):
    """Settings' "Test all connections" button --
    runs every real connectivity check this pipeline has (Ollama,
    ComfyUI, Gemini, YouTube) in one call instead of clicking each
    service's own Test button individually. Gemini/YouTube are skipped
    (not failed) when no key/client_secret is saved at all -- an
    unconfigured OPTIONAL backend isn't a connection failure, same
    reasoning as the dependency checks' undefined/error distinction.
    YouTube uses force=False (same as the auto-check on Settings open)
    so this never pops a browser OAuth window on its own -- only the
    explicit Reauthorize button does that."""
    import gemini_image
    results = [{"name": r["name"], "ok": r["status"] == "ok", "skipped": False,
                "detail": r["note"]} for r in ds.check_dependencies()]

    def _test_gemini():
        present, decryptable, reason = __import__("secret_store").decrypt_status(_gemini_key_enc_path())
        if not present:
            return {"name": "Gemini", "ok": None, "skipped": True, "detail": "no key saved -- optional"}
        if decryptable is False:
            return {"name": "Gemini", "ok": False, "skipped": False, "detail": f"can't decrypt: {reason}"}
        try:
            models = gemini_image.list_image_models()
            return {"name": "Gemini", "ok": True, "skipped": False, "detail": f"{len(models)} model(s) found"}
        except Exception as e:
            return {"name": "Gemini", "ok": False, "skipped": False, "detail": str(e)}

    def _test_youtube():
        import secret_store
        present, decryptable, reason = secret_store.decrypt_status(_client_secret_enc_path())
        if not present:
            return {"name": "YouTube", "ok": None, "skipped": True, "detail": "no client_secret.json saved -- optional"}
        if decryptable is False:
            return {"name": "YouTube", "ok": False, "skipped": False, "detail": f"can't decrypt: {reason}"}
        try:
            result = h_youtube_client_secret_test(qs, {"force": False})
            if result.get("ok"):
                return {"name": "YouTube", "ok": True, "skipped": False,
                        "detail": f"connected as {result.get('channel_title', '?')}"}
            return {"name": "YouTube", "ok": False, "skipped": False, "detail": result.get("error", "not verified")}
        except Exception as e:
            return {"name": "YouTube", "ok": False, "skipped": False, "detail": str(e)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results.extend(pool.map(lambda fn: fn(), [_test_gemini, _test_youtube]))
    return {"results": results}


def h_models_missing(qs, body):
    """Which model files (derived live from the workflow_api_*.json
    graphs and confirmed against ComfyUI's own /object_info, see
    install_manifest.required_model_candidates_from_workflows()) aren't
    present yet, wherever ComfyUI actually runs (config.json's
    comfyui_url, local or remote) -- used by Settings to show a count/
    list and a direct download link per file, without duplicating the
    missing-file logic that check_dependencies() already computes for
    the summary badge. Always a live check (no cache -- see
    setup_installer.check_models_status()'s docstring); `force` is
    accepted for the "Re-check" button's call-site compatibility but has
    nothing left to force. No local-path-based auto-download of any
    kind -- every missing file with a known source gets a direct
    download link instead, same pattern as Ollama/ComfyUI's own Download
    buttons: open the browser, the human places the file themselves, no
    local disk write from this process."""
    import setup_installer
    # Model-file completeness is ALWAYS a real, checked dependency, local
    # or remote ComfyUI alike: a workflow fails identically either way if
    # a model is genuinely missing wherever ComfyUI actually runs.
    # check_models_status() answers this purely from ComfyUI's own live
    # /object_info API, not a local directory scan.
    force = qs.get("force", ["0"])[0] == "1"
    total, missing, meta = setup_installer.check_models_status(None, force=force)
    reason = meta.get("reason")
    # stale (unconfirmed right now, ComfyUI unreachable) must never
    # render as a confident "ok" -- see dream_step.check_dependencies()'
    # identical fix for the full reasoning.
    status = "error" if (reason or meta["stale"]) else ("ok" if not missing else "error")
    import install_manifest
    return {"total": total, "stale": meta["stale"], "checked_at": meta["checked_at"],
            "reason": reason, "status": status, "critical": True,
            "missing": [{"filename": e["filename"], "size_gb": e.get("size_gb"),
                         "target_dir": e["target_dir"],
                         "direct_url": install_manifest.resolve_url(e["source"]) if e.get("source") else None,
                         "search_url": e.get("search_url")} for e in missing]}


def _namespace_from(body, defaults):
    import argparse
    merged = dict(defaults)
    merged.update(body)
    merged.pop("name", None)
    return argparse.Namespace(**merged)




def h_concepts_trend_availability(qs, body):
    """Lazily called when the "Use performance trends" checkbox is first
    ticked -- reports whether this project has its own analytics data yet,
    and which OTHER projects do, so the GUI can offer including them
    without a human needing to already know which channels have been
    refreshed."""
    project = _project_from_qs(qs)
    return {
        "current_has_data": bool(ds._project_performance(project)),
        "other_projects_with_data": ds.list_projects_with_analytics_data(exclude=project),
    }


def h_concepts(qs, body):
    project = _project_from_body(body)
    count = int(body["count"])
    use_trends = bool(body.get("use_trends"))
    trend_projects = body.get("trend_projects") or []
    # replace: rewrite these ideas, on these numbers. Checked before the
    # model is asked, so a refusal costs nothing.
    numbers = sorted(set(int(n) for n in body.get("replace") or [])) or None
    if numbers:
        ds._check_removable(numbers, rewriting=True)
        count = len(numbers)
    payload = ds.build_concepts_request_payload(project, count, web_search_available=True,
                                                 use_trends=use_trends, trend_projects=trend_projects,
                                                 numbers=numbers)
    # Ideas get the project's Creative tab and the rules sections meant
    # for ideas (tone, variety); the script layout is no business of theirs.
    prompt = ds._render_creative_prompt(payload, rules_for="ideas")
    # Web-search-capable completion -- backend picked by config.json's
    # creative_backend, same setting Creative writing uses (see
    # ds.tool_completion's own docstring): Ollama's local tool-calling
    # loop by default, or Gemini's own native server-side web search
    # tool if Creative writing is set to Gemini in Settings.
    response, history = ds.tool_completion(prompt)
    ds.commit_concepts_response(project, count, response, numbers=numbers)
    return {"ok": True, "count": len(response)}


def _clips_on():
    """Whether Gemini may watch a video here: Gemini on, with a key. No
    switch of its own; the page says next to its button that it is billed."""
    import gemini_image
    return gemini_image.is_enabled()


def h_clips_get(qs, body):
    """From a video: the kept lists of clips, and what is being watched."""
    import clip_ideas
    project = _project_from_qs(qs)
    folder = ds.DATA_DIR / "clips"
    used = {}
    for source in ds.load_json(ds.DATA_DIR / "idea_sources.json", {}).values():
        used.setdefault(source.get("video_id"), []).append(source.get("start"))
    return {"on": _clips_on(), "watching": clip_ideas.watching(folder), "at_once": ds.CLIP_IDEAS_AT_ONCE,
            "guides": clip_ideas.work((project, "guides")), "guides_at_once": clip_ideas.AT_ONCE,
            "lists": [{**x, "clips": [{**c, "url": clip_ideas.clip_url(x["video_id"], c["start"]),
                                       "used": c["start"] in used.get(x["video_id"], [])} for c in x["clips"]]}
                      for x in clip_ideas.lists(folder)]}


def h_clips_watch(qs, body):
    """Billed: one Gemini call, started only by the page's own button."""
    import clip_ideas
    _project_from_body(body)
    if not _clips_on():
        raise ValueError("Watching a video needs Gemini: add its key in Settings, AI services.")
    vid = clip_ideas.video_id(body.get("link"))
    if not vid:
        raise ValueError("That is not a link to a YouTube video.")
    clip_ideas.start(ds.DATA_DIR / "clips", vid)
    return {"ok": True, "video_id": vid}


def h_clips_ideas(qs, body):
    project = _project_from_body(body)
    return {"ok": True, "numbers": ds.add_clip_ideas(project, body.get("video_id"), body.get("clips") or [])}


def _video_ids(links, most):
    """The ids in these links, each once, or ValueError in words."""
    import clip_ideas
    if not _clips_on():
        raise ValueError("Watching a video needs Gemini: add its key in Settings, AI services.")
    ids = list(dict.fromkeys(clip_ideas.video_id(x) for x in links or []))
    if not ids or None in ids:
        raise ValueError("That is not a link to a YouTube video.")
    if len(ids) > most:
        raise ValueError(f"At most {most} videos at once.")
    return ids


def h_clips_guides(qs, body):
    """Watches the ticked videos one after another, then writes one idea
    from each. Billed: a Gemini call for each one not watched before, and
    the writing where Gemini writes. A compilation gets no idea of its own:
    its clips are listed to tick."""
    import clip_ideas
    project = _project_from_body(body)
    ids = _video_ids(body.get("links"), clip_ideas.AT_ONCE)
    folder = ds.DATA_DIR / "clips"

    def run(at):
        watched, failed = [], []
        for n, vid in enumerate(ids, 1):
            at(n)
            try:
                watched.append(clip_ideas.kept_or_watched(folder, vid))
            except RuntimeError as e:
                failed.append({"video_id": vid, "error": str(e)})
        at(len(ids) + 1)
        whole = [x for x in watched if clip_ideas.whole(x)]
        # Watching takes minutes, and the page may have opened another project meanwhile.
        ds.resolve_project_globals(project)
        numbers = ds.add_video_ideas(project, whole) if whole else []
        return {"numbers": numbers, "failed": failed,
                "pick": [x["video_id"] for x in watched if x not in whole]}
    clip_ideas.begin((project, "guides"), len(ids) + 1, run)
    return {"ok": True}


def h_youtube_look(qs, body):
    """How a few videos are made, watched by Gemini: one billed call each.
    The answers are in memory only."""
    import clip_ideas
    project = _project_from_body(body)
    ids = _video_ids(body.get("links"), clip_ideas.AT_ONCE + 1)

    def run(at):
        out = []
        for n, vid in enumerate(ids, 1):
            at(n)
            try:
                out.append({"video_id": vid, **clip_ideas.look(vid)})
            except RuntimeError as e:
                out.append({"video_id": vid, "error": str(e)})
        return out
    clip_ideas.begin((project, "look"), len(ids), run)
    return {"ok": True}


def h_youtube_look_get(qs, body):
    import clip_ideas
    return {"look": clip_ideas.work((_project_from_qs(qs), "look"))}


def h_rewrite(qs, body):
    """Asks for another script for one video. Nothing is saved: the page
    shows it beside the one there (h_rewrite_get) until the person chooses."""
    import clip_ideas
    project, number, mode = _project_from_body(body), int(body["number"]), body.get("mode")
    if mode not in ("joke", "video", "words"):
        raise ValueError("Choose how to rewrite it.")
    refusal = ds.rewrite_refusal(number)
    if refusal:
        raise ValueError(refusal)
    words = (body.get("words") or "").strip()
    if mode == "words" and not words:
        raise ValueError("Say what to change.")
    vid = _video_ids([body.get("link")], 1)[0] if mode == "video" else None
    folder = ds.DATA_DIR / "clips"

    def run(at):
        clip = None
        if vid:
            clip = clip_ideas.whole(clip_ideas.kept_or_watched(folder, vid))
            if clip is None:
                raise RuntimeError("That video is many clips cut together. Make ideas from its clips on the Ideas page instead.")
            at(2)
            ds.resolve_project_globals(project)
        return ds.propose_rewrite(number, mode, words, clip)
    clip_ideas.begin((project, "rewrite", number), 2 if vid else 1, run)
    return {"ok": True}


def h_rewrite_get(qs, body):
    import clip_ideas
    project, number = _project_from_qs(qs), int(qs["number"][0])
    now = clip_ideas.work((project, "rewrite", number))
    if now and now.get("result"):
        made = now["result"]
        now["result"] = {"kind": made["kind"], "text": made.get("text"), "summary": made.get("change_summary"),
                         "model": made["model"], "script": (made.get("content") or {}).get("positive_prompt")}
    return {"rewrite": now, "refusal": ds.rewrite_refusal(number)}


def h_rewrite_choose(qs, body):
    """use: the new script replaces the one there, and nothing is rendered.
    Otherwise it is dropped."""
    import clip_ideas
    project, number = _project_from_body(body), int(body["number"])
    key = (project, "rewrite", number)
    if body.get("use"):
        made = (clip_ideas.work(key) or {}).get("result") or {}
        if not made.get("content"):
            raise ValueError("The new version is no longer here. Write it again.")
        refusal = ds.rewrite_refusal(number)
        if refusal:
            raise ValueError(refusal)
        if ds.load_json(ds.DATA_DIR / f"spec_{number:03d}.json", {}).get("positive_prompt") != made["was"]:
            raise ValueError("The script was changed after this version was written. Write it again.")
        try:
            _refuse_while_rendering(project, number)
            ds.accept_feedback_revision(number, made["content"])
        except SystemExit as e:
            raise ValueError(str(e).replace("[dream_step] ", ""))
    clip_ideas.forget(key)
    return {"ok": True}


def h_youtube_top(qs, body):
    """Top videos on YouTube for some words: see youtube_analytics.top_videos.
    Answered straight to the page and kept nowhere. can_watch: whether the
    page may offer to make ideas from one."""
    _project_from_body(body)
    import upload_dream
    import youtube_analytics
    template, _error = ds.load_upload_template()
    template = template or {}
    client = upload_dream.get_authenticated_service(ds.DATA_DIR / "youtube", template.get("channel_handle"))
    return {"can_watch": _clips_on(), "videos": youtube_analytics.top_videos(
        client, body.get("words"), body.get("period") or "year", body.get("length") or "any",
        (template.get("category_id") or None) if body.get("same_category") else None)}


def h_generate_or_rework(qs, body, is_rework):
    project = _project_from_body(body)
    kind = "rework" if is_rework else "generate"
    s = ds.compute_status(project)
    candidates = s["rendered"] if is_rework else s["not_rendered"]
    numbers = ds.parse_number_spec(str(body["numbers"]))
    numbers = ds.resolve_all(numbers, candidates, f"all valid for {kind}")
    numbers = [n for n in numbers if n in candidates]
    if not numbers:
        # "Render video" asks both routes, and each takes the numbers that are
        # its own. A job without any still freed the GPU's memory, just as the
        # other one began, and its log covered the other's on the page.
        return {"job_id": None}
    type_choice = (body.get("type") or "keep").strip().lower()
    type_arg = None if type_choice in ("keep", "default", "") else type_choice

    # Pre-generated (rather than letting _start_job mint one) so this
    # closure can be handed to do_generate/do_rework as their
    # cancel_check -- it reads the SAME JOBS entry h_cancel_job flips
    # "cancelled" on, letting a mid-batch Cancel stop the batch between
    # numbers instead of only interrupting whichever render happened to
    # be in flight (see do_generate's own docstring for why).
    job_id = uuid.uuid4().hex[:12]
    cancel_check = lambda: JOBS.get(job_id, {}).get("cancelled", False)
    if is_rework:
        job_id = _start_job(project, kind, numbers, ds.with_vram_guard,
                             ds.do_rework, numbers, randomize_seeds=bool(body.get("new_seed")), type_arg=type_arg,
                             verbose=True, cancel_check=cancel_check, job_id=job_id,
                             # Absent = nobody was asked, see ds.wants_reserve.
                             keep_reserve=bool(body["keep_reserve"]) if "keep_reserve" in body else None)
    else:
        job_id = _start_job(project, kind, numbers, ds.with_vram_guard,
                             ds.do_generate, numbers, type_arg, verbose=True,
                             cancel_check=cancel_check, job_id=job_id)
    return {"job_id": job_id}


_UPLOAD_START_LOCK = threading.Lock()


def _last_upload(project):
    """(id, job) of the project's newest upload since the server started, or (None, None)."""
    with JOBS_LOCK:
        return next(((i, dict(j)) for i, j in reversed(JOBS.items())
                     if j["kind"] == "upload" and j["project"] == project), (None, None))


def _start_upload(project, numbers, force, answers=None):
    """Upload in the background, so it goes on when the page is closed, with
    where each video is in the job's "uploads". One that goes on after a
    question keeps the videos and the log from before it."""
    with _UPLOAD_START_LOCK:
        _, last = _last_upload(project)
        if last and last["status"] in ("queued", "running"):
            raise ValueError("An upload is already running. Wait until it is done.")
        before, log = [], []
        asked = (last or {}).get("pending_confirmation")
        if asked and set(numbers) <= set(asked["remaining_numbers"]) and time.time() - last["ended_at"] < 3600:
            before = [{**u, "state": u["state"] if u["state"] in ("done", "failed") else "stopped"}
                      for u in last["uploads"] if u["number"] not in numbers]
            log = last["log"]
        data = ds.projects_root() / project / "_data"
        rows = before + [{"number": n, "state": "waiting",
                          "title": ds.load_json(data / f"spec_{n:03d}.json", {}).get("title") or ""} for n in numbers]
        job_id = uuid.uuid4().hex[:12]
        return _start_job(project, "upload", numbers, _upload_job, job_id, project, numbers, force, answers, rows, log,
                          job_id=job_id)


def _upload_job(job_id, project, numbers, force, answers, rows, log):
    at = {u["number"]: i for i, u in enumerate(rows)}
    with JOBS_LOCK:
        JOBS[job_id].update(uploads=rows, log=list(log), force=force)

    def progress(number, **now):
        with JOBS_LOCK:     # a new dict each time: the page may be reading the old one
            rows[at[number]] = {**rows[at[number]], **now}
            JOBS[job_id]["current_number"] = number
    ds.resolve_project_globals(project)
    asked = None
    try:
        asked = ds.do_upload(numbers, force=force, answers=answers, progress=progress).get("pending_confirmation")
    finally:
        with JOBS_LOCK:
            for i, u in enumerate(rows):
                if u["state"] in ("checking", "sending"):   # it ended with an error
                    rows[i] = {**u, "state": "failed", "note": "The log says more."}
                elif u["state"] == "waiting":
                    rows[i] = {**u, "state": "stopped"}
            # Set when do_upload stopped to ask a human, for the page to ask.
            JOBS[job_id].update(pending_confirmation=asked, ended_at=time.time())


def h_upload(qs, body):
    project = _project_from_body(body)
    s = ds.compute_status(project)
    numbers = ds.parse_number_spec(str(body["numbers"]))
    numbers = ds.resolve_all(numbers, s["rendered_not_uploaded"], "all rendered-but-not-uploaded")
    return {"job_id": _start_upload(project, numbers, bool(body.get("force")),
                                    {int(n): a for n, a in (body.get("answers") or {}).items()})}


def h_last_upload(qs, body):
    """The upload to show on Publish after the page was closed or reloaded."""
    return {"job_id": _last_upload(qs["project"][0])[0]}


def h_upload_update_metadata(qs, body):
    project = _project_from_body(body)
    s = ds.compute_status(project)
    numbers = ds.parse_number_spec(str(body["numbers"]))
    # "all" here means every already-uploaded number, not rendered-but-
    # not-uploaded -- update-metadata only makes sense against a video
    # that's actually live, unlike a plain upload.
    numbers = ds.resolve_all(numbers, s["uploaded"], "all already-uploaded")
    log = io.StringIO()
    _STDOUT_ROUTER.set_target(log)
    try:
        ds.do_update_metadata(numbers, reschedule=bool(body.get("reschedule")))
    finally:
        _STDOUT_ROUTER.clear_target()
    return {"log": log.getvalue()}


def h_schedule_upload_retry(qs, body):
    """Opt-in only -- the human's own choice, hours typed by them, no
    default hardcoded (see ds.schedule_upload_retry's own comment). If
    the poller isn't already running (this may be the very first retry
    ever scheduled on this server), starts it."""
    _project_from_body(body)
    numbers = body["numbers"]
    hours = float(body["hours"])
    ds.schedule_upload_retry(numbers, hours)
    global UPLOAD_RETRY_POLLER_RUNNING
    with UPLOAD_RETRY_POLLER_LOCK:
        start_poller = not UPLOAD_RETRY_POLLER_RUNNING
        if start_poller:
            UPLOAD_RETRY_POLLER_RUNNING = True
    if start_poller:
        threading.Thread(target=_run_upload_retry_poller, daemon=True).start()
    return {"ok": True}


def h_cancel_upload_retry(qs, body):
    _project_from_body(body)
    ds.cancel_upload_retry()
    return {"ok": True}


def h_upload_retry_status(qs, body):
    project = _project_from_qs(qs)
    ds.resolve_project_globals(project)
    return {"pending": ds.get_pending_upload_retry(), "last_result": ds.get_upload_retry_last_result()}


def h_dismiss_upload_retry_result(qs, body):
    _project_from_body(body)
    ds.dismiss_upload_retry_last_result()
    return {"ok": True}


def h_upload_rename_video(qs, body):
    _project_from_body(body)
    number = int(body["number"])
    log = io.StringIO()
    _STDOUT_ROUTER.set_target(log)
    try:
        result = ds.rename_upload_video(number)
    finally:
        _STDOUT_ROUTER.clear_target()
    result["log"] = log.getvalue()
    return result


def h_videos(qs, body):
    project = _project_from_qs(qs)
    return {"videos": ds.list_media_folders(project), "reserve_limit": ds.reserve_limit()}


def _refuse_folder_in_use(project, folder):
    """A render puts its video into the folder it found at the start, so one
    moved away meanwhile lost the new video (#148, December 2026). In a batch
    the ones already done can go."""
    m = re.search(r"#(\d+) ", folder)
    number = int(m.group(1)) if m else None
    with JOBS_LOCK:
        for job in JOBS.values():
            numbers = job.get("numbers") or []
            if job.get("status") not in ("queued", "running") or job.get("project") != project \
                    or job.get("kind") not in ("generate", "rework", "feedback-rework") or number not in numbers:
                continue
            at = job.get("current_number")
            if at in numbers and numbers.index(number) < numbers.index(at):
                continue
            raise ValueError(f"#{number} is being rendered again. Wait until that is done, then look at the new video.")


def h_move_video(qs, body):
    _refuse_folder_in_use(_project_from_body(body), body["folder"])
    moved = ds.move_media_folder(body["folder"], body["from"], body["to"])
    return {"ok": True, "script_back": moved["script_back"]}


def _refuse_restore_while_rendering(project, body):
    """A render replaces the same files a restore swaps."""
    m = re.search(r"#(\d+) ", body["folder"])
    with JOBS_LOCK:
        busy = m and any(j.get("status") in ("queued", "running") and j.get("project") == project
                         and int(m.group(1)) in (j.get("numbers") or []) for j in JOBS.values())
    if busy:
        raise ValueError(f"#{m.group(1)} is being rendered or uploaded. Try again when that is done.")


def h_restore_reserve(qs, body):
    _refuse_restore_while_rendering(_project_from_body(body), body)
    return ds.restore_reserve(body["folder"], body["location"], body["id"])


def h_delete_current_video(qs, body):
    """Only the video on screen; the newest earlier one takes its place."""
    _refuse_restore_while_rendering(_project_from_body(body), body)
    return ds.delete_current_video(body["folder"], body["location"], body["rendered_at"])


def h_delete_reserve(qs, body):
    _project_from_body(body)
    ds.delete_reserve(body["folder"], body["location"], body["id"])
    return {"ok": True}


def h_renumber_video(qs, body):
    _refuse_folder_in_use(_project_from_body(body), body["folder"])
    log = io.StringIO()
    _STDOUT_ROUTER.set_target(log)
    try:
        result = ds.renumber_media_folder(body["folder"], body["location"], body["number"])
    finally:
        _STDOUT_ROUTER.clear_target()
    result["log"] = log.getvalue()
    return result


def h_swap_numbers(qs, body):
    """Exchange two numbers, or without "with" move one to the end of the
    plan. Not while one of them is being rendered: that render would write
    its video under the number it started with."""
    project = _project_from_body(body)
    numbers = {int(body["number"])} | ({int(body["with"])} if body.get("with") else set())
    with JOBS_LOCK:
        busy = {n for j in JOBS.values() if j.get("status") in ("queued", "running") and j.get("project") == project
                for n in j.get("numbers") or []}
    with FEEDBACK_QUEUE_LOCK:
        busy |= {item["number"] for item in FEEDBACK_QUEUE if item["project"] == project}
    if numbers & busy:
        raise ValueError(f"#{min(numbers & busy)} is being rendered or uploaded. Move it when that is done.")
    return ds.swap_numbers(body["number"], body.get("with"))


def h_plan_numbers(qs, body):
    _project_from_qs(qs)
    return ds.plan_numbers()


def h_compare_with_youtube(qs, body):
    _project_from_qs(qs)
    return ds.compare_with_youtube()


def h_sync_with_youtube(qs, body):
    _project_from_body(body)
    return ds.sync_with_youtube(body.get("gone") or [], body.get("links") or {})


def h_renumber_on_youtube(qs, body):
    _project_from_body(body)
    log = io.StringIO()
    _STDOUT_ROUTER.set_target(log)
    try:
        result = ds.renumber_on_youtube([int(n) for n in body["numbers"]])
    finally:
        _STDOUT_ROUTER.clear_target()
    return {**result, "log": log.getvalue()}


def h_renumber_positions(qs, body):
    _project_from_qs(qs)
    return ds.renumber_positions(qs.get("folder", [""])[0], qs.get("location", ["active"])[0])


def h_retitle_video(qs, body):
    _project_from_body(body)
    return ds.retitle_media_folder(body["folder"], body["location"])


def h_check_video_list(qs, body):
    _project_from_qs(qs)
    return ds.check_video_list()


def h_sync_video_list(qs, body):
    _project_from_body(body)
    log = io.StringIO()
    _STDOUT_ROUTER.set_target(log)
    try:
        result = ds.sync_video_list()
    finally:
        _STDOUT_ROUTER.clear_target()
    result["log"] = log.getvalue()
    return result


def h_delete_video(qs, body):
    _refuse_folder_in_use(_project_from_body(body), body["folder"])
    ds.delete_media_folder(body["folder"], body["location"])
    return {"ok": True}


def _script_formats():
    return [{"id": i, "label": label, "help": text} for i, label, text in ds.script_formats.FORMATS]


def _workflows_for_page():
    """The workflows to choose from, and the one a new video starts with."""
    return {"workflows": ds.workflow_choices(), "default_workflow_id": ds.project_default_choice()["id"],
            "duration_s": ds.project_render_settings()[2], "workflow_settings": ds.project_workflow_settings(),
            "script_formats": _script_formats(), "script_format": ds.project_script_format(),
            "draw_with": _draw_with()}


def _draw_with():
    """Who draws pictures unless told otherwise, and who else could."""
    import gemini_image
    return {"default": ds.picture_service({}), "choices": ["local"] + (["gemini"] if gemini_image.is_enabled() else [])}


def h_manage_rows(qs, body):
    project = qs.get("project", [None])[0]
    numbers_str = qs.get("numbers", [None])[0]
    if not project or not numbers_str:
        raise ValueError("project and numbers are required")
    ds.resolve_project_globals(project)
    numbers = ds.parse_number_spec(numbers_str)
    if numbers is ds.ALL_NUMBERS:
        s = ds.compute_status(project)
        numbers = ds.resolve_all(numbers, s["specced"], "all existing specs")
        # "all" means "everything I might still have work to do on" -- a
        # row whose video has already been moved to Reviewed is done, and
        # reloading it just re-fetches a spec with no useful next action
        # (see the human's own report: it comes back "without the
        # images", since nothing here re-renders a finished video). Only
        # applies to the ALL_NUMBERS sentinel -- an explicit number/range
        # (e.g. "83" or "1-5") always loads exactly what was asked for,
        # reviewed or not, since that's a deliberate request.
        reviewed = {e["number"] for e in ds.list_media_folders(project)
                    if e["location"] == "reviewed" and e["number"] is not None}
        numbers = [n for n in numbers if n not in reviewed]
    rows = [ds.get_manage_row(n) for n in numbers]
    # Where an uploaded Tale can be played once its local file is gone.
    ids = ds.youtube_ids()
    # An imported video's own date (when it went or goes out): a managed
    # channel has no schedule to work its dates out from.
    imported = {e["number"]: e.get("uploaded_at") for e in ds.load_json(ds.INDEX_PATH, [])
                if isinstance(e, dict) and e.get("imported")}
    for row in rows:
        row["youtube_id"] = ids.get(row["number"])
        row["passed"] = ds.date_passed(row["number"])
        if row["number"] in imported:
            row["imported"] = True   # its link came from the channel itself
        if imported.get(row["number"]):
            row["published_at"] = imported[row["number"]]
    return {"rows": rows, **_workflows_for_page()}


def h_youtube_link(qs, body):
    _project_from_body(body)
    return {"ok": True, "youtube_id": ds.set_youtube_link(int(body["number"]), body.get("link", ""))}


def h_youtube_links_backfill(qs, body):
    _project_from_body(body)
    return {"ok": True, **ds.backfill_youtube_links()}


def h_remove_local_video(qs, body):
    _project_from_body(body)
    return {"ok": True, **ds.remove_local_video(int(body["number"]))}


def _capture(fn, *args, **kwargs):
    """Run fn with stdout captured, return (ok, log_or_error). Every row
    action already prints its own outcome via print() (do_write_spec,
    _generate_and_write_spec, etc.) -- this is just the same log-capture
    pattern h_spec/h_keyframes already use, reused per-row here."""
    log = io.StringIO()
    _STDOUT_ROUTER.set_target(log)
    try:
        fn(*args, **kwargs)
        return True, log.getvalue()
    except SystemExit as e:
        # Returning str(e) alone would discard everything already printed
        # to `log`, such as what the AI answered on each attempt: just what
        # is needed when it failed.
        captured = log.getvalue()
        return False, (captured + str(e)) if captured else str(e)
    finally:
        _STDOUT_ROUTER.clear_target()


def _workflow_of(sent, default=None):
    """(family, workflow id) of what a page sent for one video: the workflow
    picked, or only its type (an older page, the chat)."""
    picked = ds.workflow_choice(sent["workflow_id"]) if sent.get("workflow_id") else None
    if sent.get("workflow_id") and not picked:
        raise ValueError("That workflow is no longer in this tool. Pick another one.")
    if picked:
        return picked["workflow"], picked["id"]
    family = ds.TYPE_TO_WORKFLOW.get((sent.get("type") or "").strip().lower())
    return (family, None) if family else (default["workflow"], default["id"]) if default else ("fp8_t2v", None)


def _refuse_while_rendering(project, number):
    """A render writes its video under the title it started with."""
    with JOBS_LOCK:
        busy = any(j.get("status") in ("queued", "running") and j.get("project") == project
                   and j.get("kind") != "write" and number in (j.get("numbers") or []) for j in JOBS.values())
    with FEEDBACK_QUEUE_LOCK:
        busy = busy or any(i["project"] == project and i["number"] == number for i in FEEDBACK_QUEUE)
    if busy:
        raise SystemExit(f"#{number} is being rendered or uploaded. Change its title when that is done.")


def h_title_change(qs, body):
    """What to ask before this number gets this title: see ds.title_change."""
    _project_from_qs(qs)
    return {"question": ds.title_change(int(qs["number"][0]), qs.get("title", [""])[0])}


def h_spec_row_save(qs, body):
    """Writes this row's spec -- non-blank fields save verbatim, any
    blank required field is composed by AI automatically (see
    write_row_spec). text_only is the Manage table's "Save text": the AI
    is never called, and a blank field is refused instead. title_choice:
    what happens to the video there when the title is new."""
    project = _project_from_body(body)
    number = int(body["number"])
    workflow, workflow_id = _workflow_of(body)
    fields = body.get("fields") or {}
    note = (body.get("note") or "").strip() or None
    verbose = bool(body.get("verbose"))
    if body.get("title_choice"):
        try:
            _refuse_while_rendering(project, number)
        except SystemExit as e:
            return {"ok": False, "log": str(e)}
    ok, log = _capture(ds.write_row_with_title, number, workflow, fields, note, verbose=verbose,
                       title_choice=body.get("title_choice"),
                       text_only=bool(body.get("text_only")), workflow_id=workflow_id,
                       script_format=body.get("script_format"), script_source=body.get("script_source"))
    return {"ok": ok, "log": log}


def h_switch_format(qs, body):
    """The script in the box in another format, by rule, not saved. Body:
    {text, script_format, source: what the text was made from}."""
    _project_from_body(body)
    text, source = ds.switch_script_format(body.get("text"), body.get("script_format"), body.get("source"))
    return {"text": text, "source": source}


def _write_scripts_job(job_id, rows):
    """Writes several Tales' scripts one after another, as Auto-generate
    does row by row, but on the server: it keeps going when the page is
    closed or the phone sleeps, and the page can show how far it is and
    which ones failed (JOBS[job_id]["results"]). One failure doesn't stop
    the rest."""
    with JOBS_LOCK:
        JOBS[job_id].setdefault("results", [])
    for row in rows:
        number = int(row["number"])
        with JOBS_LOCK:
            JOBS[job_id]["current_number"] = number
            if JOBS[job_id].get("cancelled"):
                break
        print(f"#{number}: writing...")
        error = None
        try:
            # None sent: the project's default workflow (Creative tab).
            workflow, workflow_id = _workflow_of(row, ds.project_default_choice())
            if row.get("spec", True):
                if row.get("title_choice"):
                    _refuse_while_rendering(JOBS[job_id]["project"], number)
                ds.write_row_with_title(number, workflow, row.get("fields") or {},
                                  (row.get("note") or "").strip() or None, verbose=True, workflow_id=workflow_id,
                                  script_format=row.get("script_format"), script_source=row.get("script_source"),
                                  title_choice=row.get("title_choice"))
            if row.get("keyframes"):
                ds.write_row_keyframes(number, workflow, row.get("kf_fields") or {}, verbose=True,
                                       keep_pictures=row.get("keep_pictures") or (), workflow_id=workflow_id)
        except (Exception, SystemExit) as e:
            error = str(e).replace("[dream_step] ", "").strip() or type(e).__name__
            print(f"#{number}: FAILED - {error}")
        else:
            print(f"#{number}: done")
        with JOBS_LOCK:
            JOBS[job_id]["results"].append({"number": number, "ok": error is None, "error": error})
    with JOBS_LOCK:
        JOBS[job_id]["current_number"] = None
        results = JOBS[job_id]["results"]
        if results and not any(r["ok"] for r in results):
            # Nothing written: the job failed, whatever the reasons were.
            JOBS[job_id]["error"] = "No script was written."
            return False


def h_write_scripts(qs, body):
    """Starts writing the given rows' scripts as a background job and
    returns its id at once. rows: what each row's form holds now
    (number, type, fields, note; spec/keyframes say which to write).
    Refused while another write for one of these numbers is running."""
    project = _project_from_body(body)
    rows = [r for r in (body.get("rows") or []) if r.get("number") is not None]
    if not rows:
        raise ValueError("no rows to write")
    numbers = [int(r["number"]) for r in rows]
    with JOBS_LOCK:
        busy = sorted({n for j in JOBS.values() if j["project"] == project and j["kind"] == "write"
                       and j["status"] in ("queued", "running") for n in j["numbers"]} & set(numbers))
    if busy:
        raise ValueError(f"#{', '.join(map(str, busy))} {'is' if len(busy) == 1 else 'are'} already being written.")
    job_id = uuid.uuid4().hex[:12]
    _start_job(project, "write", numbers, _write_scripts_job, job_id, rows, job_id=job_id)
    return {"ok": True, "job_id": job_id, "numbers": numbers}


def h_manage_clear_content(qs, body):
    """Wipes spec content for every given row number -- see
    clear_spec_content's own docstring for exactly what that touches
    (spec + staged images) and what it deliberately never touches
    (an already-rendered video)."""
    _project_from_body(body)
    numbers = [int(n) for n in (body.get("numbers") or [])]
    for n in numbers:   # all of them first: nothing is cleared when one can't be
        ds.refuse_if_locked(n)
    for n in numbers:
        ds.clear_spec_content(n)
    return {"ok": True, "cleared": len(numbers)}


def h_keyframes_row_save(qs, body):
    """Writes this row's keyframe prompt(s) -- non-blank fields save
    verbatim, any still-needed blank prompt is composed by AI
    automatically (see write_row_keyframes), unless text_only is set --
    same meaning as in h_spec_row_save. keep_pictures: the slots whose
    picture stays although its words changed."""
    _project_from_body(body)
    number = int(body["number"])
    workflow, workflow_id = _workflow_of(body)
    fields = body.get("fields") or {}
    verbose = bool(body.get("verbose"))
    ok, log = _capture(ds.write_row_keyframes, number, workflow, fields, verbose=verbose,
                       text_only=bool(body.get("text_only")), keep_pictures=body.get("keep_pictures") or (),
                       workflow_id=workflow_id)
    return {"ok": ok, "log": log}


def h_image_upload(qs, body):
    _project_from_body(body)
    ds.refuse_if_locked(int(body["number"]))
    number = int(body["number"])
    slot = body["slot"]
    filename = body.get("filename") or ""
    ext = Path(filename).suffix.lower() or ".png"
    if ext not in ds.IMAGE_EXTENSIONS:
        raise ValueError(f"unsupported image extension: {ext!r}")
    data = base64.b64decode(body["data_base64"])
    path = ds.replace_slot_image(number, slot, data, ext)
    ds.record_picture(path, by="file")
    return {"ok": True, "path": str(path)}


def h_manage_earlier_pictures(qs, body):
    _project_from_qs(qs)
    return {"pictures": ds.list_earlier_pictures(int(qs["number"][0]), qs["slot"][0])}


def h_manage_use_earlier_picture(qs, body):
    _project_from_body(body)
    ds.refuse_if_locked(int(body["number"]))
    ds.use_earlier_picture(int(body["number"]), body["slot"], body["id"])
    return {"ok": True}


def h_manage_delete_earlier_picture(qs, body):
    _project_from_body(body)
    ds.delete_earlier_picture(int(body["number"]), body["slot"], body["id"])
    return {"ok": True}


def h_manage_generate_keyframe_image(qs, body):
    """Manage's "Generate now" for one keyframe slot -- one new picture
    that replaces the slot's picture (see ds.generate_keyframe_image_to_slot
    for which picture it is drawn from). prompt_text is
    whatever's LIVE in that slot's textarea right now, even if unsaved
    -- so a human can
    tweak the prompt and try it immediately without a separate Save
    first."""
    _project_from_body(body)
    ds.refuse_if_locked(int(body["number"]))
    number = int(body["number"])
    workflow, _ = _workflow_of(body)
    slot = body["slot"]
    prompt_text = (body.get("prompt_text") or "").strip()
    if not prompt_text:
        raise ValueError(f"no prompt text given for slot {slot!r} -- type one in first.")
    base, draw_with = body.get("base") or None, body.get("draw_with") or None
    draw = lambda: ds.generate_keyframe_image_to_slot(number, workflow, slot, prompt_text, base=base, draw_with=draw_with)
    spec = ds.load_json(ds.DATA_DIR / f"spec_{number:03d}.json", {})
    if (draw_with or ds.picture_service(spec)) == "gemini":
        return draw()
    # ComfyUI makes one thing at a time. The picture would wait in its queue
    # behind a whole video, with nothing on the page to say so.
    # The page names the job, so it can read the log while it waits for this answer.
    key = str(body.get("job_id") or "") or uuid.uuid4().hex[:12]
    if not re.fullmatch(r"[0-9a-z]{8,32}", key):
        raise ValueError("bad job id")
    with JOBS_LOCK:
        if key in JOBS:
            raise ValueError("job id is in use")
        work = _comfyui_work()
        if work:
            raise ValueError(f"{_work_text(work)} Draw this picture when {'they are all' if work['waiting'] else 'that is'} done.")
        DRAWING[key] = {"project": body["project"], "number": number, "slot": slot}
        JOBS[key] = {"status": "queued", "log": [], "error": None, "started_at": None, "project": body["project"],
                     "kind": "picture", "numbers": [number], "cancelled": False}
    ended = {}

    def run():
        try:
            ended["result"] = draw()
        except (Exception, SystemExit) as e:
            ended["error"] = e
            raise
    try:
        _run_job(key, run)
        if "error" in ended:
            raise ended["error"]
        return ended["result"]
    finally:
        with JOBS_LOCK:
            DRAWING.pop(key, None)


_RENDER_KINDS = ("generate", "rework", "feedback-rework")


def _comfyui_work():
    """What this tool has ComfyUI doing now, in any project (they share it),
    and the videos waiting behind it; None when there is nothing. Call it
    with JOBS_LOCK held."""
    todo = []
    for job in JOBS.values():
        if job.get("status") not in ("queued", "running") or job.get("kind") not in _RENDER_KINDS \
                or not job.get("project") or job.get("cancelled"):
            continue
        numbers, at = list(job.get("numbers") or []), job.get("current_number")
        if at is not None:
            numbers = numbers[numbers.index(at):] if at in numbers else [at]
        # The first of a running job is at it; one still queued only waits.
        todo += [(i == 0 and job["status"] == "running", {"project": job["project"], "number": n})
                 for i, n in enumerate(numbers)]
    # A picture is only drawn while no video is rendering, so it was first.
    now = next(({"kind": "picture", **d} for d in DRAWING.values()), None)
    if now is None and todo:
        first = next((i for i, (running, _) in enumerate(todo) if running), 0)
        now = {"kind": "video", **todo.pop(first)[1]}
    if now is None:
        return None
    waiting = [video for _, video in todo] + [{"project": i["project"], "number": i["number"]} for i in FEEDBACK_QUEUE]
    return {**now, "waiting": waiting}


def _work_text(work):
    what = "rendering the video" if work["kind"] == "video" else "drawing a picture"
    waiting = ", ".join(f"#{w['number']}" + ("" if w["project"] == work["project"] else f" in {w['project']}")
                        for w in work["waiting"])
    return f"ComfyUI is {what} for #{work['number']} in {work['project']}." + (f" Waiting: {waiting}." if waiting else "")


def h_draft_keyframe_prompts(qs, body):
    """The Write prompt ticks under the pictures: AI-written
    picture prompts for the slots asked for, returned for the page's
    prompt boxes and not saved (see ds.draft_keyframe_prompts). fields:
    the words in every prompt box now, saved or not."""
    _project_from_body(body)
    number = int(body["number"])
    workflow, workflow_id = _workflow_of(body)
    return {"prompts": ds.draft_keyframe_prompts(number, workflow, body.get("slots") or [],
                                                 body.get("fields") or {}, workflow_id=workflow_id)}


def h_manage_clear_staged_image(qs, body):
    _project_from_body(body)
    number = int(body["number"])
    slot = body["slot"]
    ds.clear_staged_upload(number, slot)
    return {"ok": True}


def h_manage_delete_image(qs, body):
    """Takes a picture out of its slot; it is kept as a previous image."""
    _project_from_body(body)
    ds.refuse_if_locked(int(body["number"]))
    number = int(body["number"])
    slot = body["slot"]
    changed = ds.delete_slot_image(number, slot)
    return {"ok": True, "changed": changed}


def h_manage_rename_image(qs, body):
    """The manage table's per-slot "Use as..." reassignment -- swaps
    (never overwrites) an existing fml2v slot's image into a different
    slot, e.g. reusing an already-generated 'middle' pose as 'first'."""
    _project_from_body(body)
    ds.refuse_if_locked(int(body["number"]))
    number = int(body["number"])
    workflow = body["workflow"]
    changed = ds.rename_slot_image(number, workflow, body["from_slot"], body["to_slot"])
    return {"ok": True, "changed": changed}


def h_manage_copy_image(qs, body):
    _project_from_body(body)
    ds.refuse_if_locked(int(body["number"]))
    return {"ok": True, "changed": ds.copy_slot_image(int(body["number"]), body["from_slot"], body["to_slot"])}


def h_manage_guide_strengths_save(qs, body):
    """Saves the manage table's per-slot fml2v "weight" input (guide
    strength) -- how strongly that keyframe anchors motion at that point
    in the render."""
    _project_from_body(body)
    ds.refuse_if_locked(int(body["number"]))
    number = int(body["number"])
    strengths = body["strengths"]
    ds.save_guide_strengths(number, strengths)
    return {"ok": True}


def h_manage_workflow_settings_save(qs, body):
    """A video's own Advanced settings. Body: {number, workflow_id, values:
    {key: value, or null for the project's again}}."""
    _project_from_body(body)
    ds.refuse_if_locked(int(body["number"]))
    return {"values": ds.save_video_workflow_settings(int(body["number"]), body["workflow_id"], body.get("values"))}


def h_upload_template_get(qs, body):
    _project_from_qs(qs)
    template, error = ds.load_upload_template()
    return {"template": template, "error": error}


def h_upload_template_save(qs, body):
    _project_from_body(body)
    template = ds.write_upload_template(body["fields"])
    return {"template": template}


def _secrets_base_dir():
    """Where this app's own top-level secret folders (gemini/, youtube/)
    live -- DREAM_PIPELINE_CONFIG_DIR overrides to a mounted volume (the
    Docker image's /state) same as dream_step.CONFIG_PATH and
    secret_store._local_appdata_dir() already do, so these `.enc` files
    persist across container recreation instead of being baked-image
    ephemeral state that vanishes (or worse, orphans itself against a
    regenerated Fernet key) every restart."""
    override = os.environ.get("DREAM_PIPELINE_CONFIG_DIR")
    return Path(override) if override else ds.PIPELINE_DIR


def _client_secret_enc_path():
    return _secrets_base_dir() / "youtube" / "client_secret.json.enc"


def h_youtube_client_secret_status(qs, body):
    import secret_store
    plaintext = ds.PIPELINE_DIR / "youtube" / "client_secret.json"
    secret_store.migrate_plaintext_if_present(plaintext, _client_secret_enc_path())
    present, decryptable, reason = secret_store.decrypt_status(_client_secret_enc_path())
    return {"present": present, "decryptable": decryptable, "reason": reason}


def _youtube_test_token_path():
    return _secrets_base_dir() / "youtube" / "test_token.json.enc"


def _clear_youtube_test_creds():
    global _YOUTUBE_TEST_CREDS
    _YOUTUBE_TEST_CREDS = None
    _youtube_test_token_path().unlink(missing_ok=True)


def _save_youtube_test_creds(creds):
    """Persists the test session's credentials encrypted on disk (same
    mechanism as project token.json.enc files, via secret_store.py) so
    "Test connection" can reuse them after a server restart, not just
    within one continuous run -- explicitly requested over a browser
    cookie, which would mean storing a real OAuth refresh token
    client-side unencrypted, the exact plaintext-secret-at-rest problem
    this whole credentials feature was built to avoid. Also updates the
    in-memory cache for same-process reuse without a disk round trip."""
    global _YOUTUBE_TEST_CREDS
    import secret_store
    _YOUTUBE_TEST_CREDS = creds
    path = _youtube_test_token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    secret_store.write_encrypted(path, creds.to_json())


def _load_youtube_test_creds():
    """In-memory cache first, then the encrypted file (see
    _save_youtube_test_creds) -- only trusted if its client_id AND
    client_secret both still match the currently-saved client_secret.json
    (same reasoning as _find_any_stored_youtube_token(): a token from an
    old/replaced/reset client is not a valid answer to "does the current
    client work"). Returns None (and clears any stale cache/file found)
    if nothing valid is available."""
    global _YOUTUBE_TEST_CREDS
    if _YOUTUBE_TEST_CREDS is not None:
        return _YOUTUBE_TEST_CREDS
    path = _youtube_test_token_path()
    if not path.is_file():
        return None
    current_client_id, current_client_secret = _current_client_id_and_secret()
    import secret_store
    from google.oauth2.credentials import Credentials
    import upload_dream
    try:
        info = json.loads(secret_store.decrypt_text(path.read_bytes()))
        if info.get("client_id") != current_client_id or info.get("client_secret") != current_client_secret:
            _clear_youtube_test_creds()
            return None
        _YOUTUBE_TEST_CREDS = Credentials.from_authorized_user_info(info, upload_dream.SCOPES)
        return _YOUTUBE_TEST_CREDS
    except Exception:
        _clear_youtube_test_creds()
        return None


def h_youtube_client_secret_save(qs, body):
    """Body: {content: <raw client_secret.json text>} -- validated as
    real JSON with the shape Google's OAuth client download actually
    has ("web" for a key Google returns to this tool with, "installed"
    for a Desktop app one, which works headless through a pasted-back URL,
    see upload_dream.return_address) before being encrypted and saved, so a wrong/garbled paste
    fails clearly here rather than silently breaking the next upload
    attempt. The plaintext is never written to disk at any point --
    only ever held in memory for this one request. A different client
    invalidates whatever was cached from testing the previous one, so
    that cache is dropped here -- the auth+verify job this kicks off
    (see web_ui.js's saveYoutubeClientSecret) repopulates it fresh."""
    import secret_store
    import upload_dream
    content = body.get("content") or ""
    try:
        parsed = json.loads(content)
    except Exception as e:
        raise ValueError(f"not valid JSON: {e}")
    if not isinstance(parsed, dict) or not upload_dream._client_block(parsed):
        raise ValueError("This is not the file Google gives for an OAuth client.")
    if parsed.get("web"):
        try:
            upload_dream.return_address(parsed, body.get("origin"))
        except upload_dream.ChannelProblem as e:   # says which address is missing
            raise ValueError(str(e)) from e
    path = _client_secret_enc_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    secret_store.write_encrypted(path, content)
    _clear_youtube_test_creds()
    _end_waiting_sign_ins()
    return {"ok": True}


def h_youtube_client_secret_clear(qs, body):
    _client_secret_enc_path().unlink(missing_ok=True)
    _clear_youtube_test_creds()
    return {"ok": True}


def _gemini_key_enc_path():
    return _secrets_base_dir() / "gemini" / "gemini_api_key.enc"


def h_gemini_key_status(qs, body):
    import gemini_image, secret_store
    present, decryptable, reason = secret_store.decrypt_status(_gemini_key_enc_path())
    return {"present": present, "decryptable": decryptable, "reason": reason,
            # enabled reflects real usability, not just the config.json toggle --
            # a present-but-undecryptable key (see decrypt_status) is not "enabled"
            # no matter what the toggle says, otherwise the GUI shows a green
            # badge for a key that will fail on first real use.
            "enabled": ds.load_config().get("gemini_enabled", True) and decryptable is not False,
            "monthly_call_count": gemini_image.monthly_call_count()}


def h_gemini_key_save(qs, body):
    """Body: {content: <raw API key text>}. Same encrypted-at-rest
    mechanism as the YouTube client_secret (secret_store.py) -- the
    plaintext key is never written to disk, only held in memory for
    this one request.

    Validated with a real (free, unbilled) API call BEFORE persisting --
    a key should not save if it cannot validate, since a garbage/typo'd
    key saving successfully would only show as broken later, via the
    separately-optional Test button. Tries both the image-models and text-models
    listing endpoints and accepts either succeeding as real proof --
    image generation specifically needs billing linked on the project
    (see h_gemini_key_test's own docstring), so a text-only-billed key
    can legitimately fail that one half while still being genuinely
    valid. Only rejected when BOTH fail."""
    import secret_store
    content = (body.get("content") or "").strip()
    if not content:
        raise ValueError("no key given")
    import gemini_image
    import gemini_text
    try:
        gemini_image.list_image_models(api_key=content)
        verified = True
    except Exception:
        verified = False
    if not verified:
        try:
            gemini_text.list_text_models(api_key=content)
            verified = True
        except Exception:
            verified = False
    if not verified:
        # A short, human message, not the raw ~500-char JSON error body
        # (image_error/text_error) -- the user doesn't need to see the raw
        # JSON result from Gemini. Full detail is still one click away via
        # the Test button.
        raise ValueError("Key could not be validated -- click Test for the specific error.")
    path = _gemini_key_enc_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    secret_store.write_encrypted(path, content)
    return {"ok": True}


def h_gemini_key_clear(qs, body):
    _gemini_key_enc_path().unlink(missing_ok=True)
    return {"ok": True}


def h_gemini_toggle(qs, body):
    """Settings' Enable/Disable button -- flips config.json's
    gemini_enabled directly (an instant, single-field save, not routed
    through the whole-form Settings "Save" button at the bottom of the
    modal) so it takes effect the moment it's clicked, same as the
    key's own Save/Test/Remove buttons right next to it."""
    enabled = bool(body.get("enabled"))
    ds.save_config({"gemini_enabled": enabled})
    return {"ok": True, "enabled": enabled}


def h_gemini_key_test(qs, body):
    """Settings' "Test" button -- a lightweight connectivity/auth check,
    NOT a billed generation: calls list_image_models(), the same
    read-only /v1beta/models metadata endpoint "Refresh models" already
    uses (no per-call charge, unlike generateContent). Proves the key
    is valid and can actually reach the API without spending anything
    -- a bad/revoked key or a network problem fails here exactly the
    same way it would on a real generation call, just for free."""
    import gemini_image
    key_override = (body.get("content") or "").strip() or None
    models = gemini_image.list_image_models(api_key=key_override)
    return {"ok": True, "models": models}


def h_gemini_models(qs, body):
    import gemini_image
    try:
        models = gemini_image.list_image_models()
        return {"ok": True, "models": models}
    except Exception as e:
        return {"ok": False, "error": str(e), "models": []}


def h_gemini_text_models(qs, body):
    """Settings' Gemini text-model "Refresh models" -- same read-only,
    unbilled metadata lookup as h_gemini_models, but for creative_backend
    ="gemini" (plain-text spec/keyframe generation) rather than the
    image models."""
    import gemini_text
    try:
        models = gemini_text.list_text_models()
        return {"ok": True, "models": models}
    except Exception as e:
        return {"ok": False, "error": str(e), "models": []}


def _google_consent(job_id, origin):
    """Has a human allow access in their browser, and waits for it: (flow,
    code). The code comes back by itself where Google can return to this tool
    (upload_dream.return_address), else as the address the human pastes."""
    import secret_store
    import upload_dream
    path = _client_secret_enc_path()
    if not path.is_file():
        raise RuntimeError("No YouTube app file is saved yet. Add it in Settings first.")
    client_config = json.loads(secret_store.decrypt_text(path.read_bytes()))
    address = upload_dream.return_address(client_config, origin)
    flow, auth_url, state = upload_dream.build_redirect_flow(client_config, address)
    pending = {"event": threading.Event(), "code": None, "error": None, "job_id": job_id}
    with _PENDING_YT_OAUTH_LOCK:
        _PENDING_YT_OAUTH[state] = pending
    try:
        with JOBS_LOCK:
            JOBS[job_id].update(auth_url=auth_url, auth_returns=bool(address))
        print(f"Open this URL in your browser to authorize: {auth_url}")
        if not pending["event"].wait(timeout=_YT_OAUTH_TIMEOUT_S):
            raise RuntimeError("Google's answer did not come in time. Try again.")
    finally:
        with _PENDING_YT_OAUTH_LOCK:
            _PENDING_YT_OAUTH.pop(state, None)
    if pending["error"]:
        if pending["error"] == "file_changed":
            raise RuntimeError("The YouTube app file was changed. Start the sign-in again.")
        raise RuntimeError("Access was not allowed." if pending["error"] == "access_denied"
                           else f"Google reported an error: {pending['error']}")
    return flow, pending["code"]


def _end_waiting_sign_ins():
    """A sign-in still waiting was started with the file just replaced. Left
    open, the next Connect picked it up again for five minutes and asked for
    a pasted address although the new file needs none (25 Dec 2026)."""
    with JOBS_LOCK:
        _YOUTUBE_AUTH_JOBS.clear()
    with _PENDING_YT_OAUTH_LOCK:
        waiting = list(_PENDING_YT_OAUTH.values())
        _PENDING_YT_OAUTH.clear()
    for pending in waiting:
        pending["error"] = "file_changed"
        pending["event"].set()


def _sign_in_over(key, job_id):
    """Frees the slot for the next sign-in, unless a newer one has it."""
    with JOBS_LOCK:
        if _YOUTUBE_AUTH_JOBS.get(key) == job_id:
            del _YOUTUBE_AUTH_JOBS[key]


def _google_answer(q):
    """Google's answer (the query it adds to the return address) goes to the
    sign-in waiting for it. Returns that job's id. Only an answer with the
    state of a sign-in started here is taken, and only once."""
    state, code, error = ((q.get(k) or [None])[0] for k in ("state", "code", "error"))
    if not state or not (code or error):
        raise ValueError("That address has no answer from Google in it. Copy the whole address.")
    with _PENDING_YT_OAUTH_LOCK:
        pending = _PENDING_YT_OAUTH.pop(state, None)
    if pending is None:
        raise ValueError("This sign-in has ended or took too long. Start it again in Dream Pipeline.")
    pending.update(code=code, error=error)
    pending["event"].set()
    return pending["job_id"]


def _authorize_and_test_job(job_id, origin=None):
    """Runs in the background job thread -- generates a Google consent
    URL and BLOCKS waiting for the human to paste back the URL Google
    redirects their browser to after clicking Allow (see
    h_youtube_oauth_submit and upload_dream.build_redirect_flow's
    docstring for the full mechanism), so this can't run inline in the
    request handler (the HTTP response would just hang until that
    happens). Works regardless of which machine the human's browser is
    on -- unlike run_local_server()'s real bound loopback server, this
    never needs the browser to actually reach this process at all.

    Used right after Save (a fresh client needs a fresh consent+verify),
    and as h_youtube_client_secret_test()'s fallback when there's no
    cached session yet to reuse. Persists the resulting credentials
    (_save_youtube_test_creds) on success so a later "Test connection"
    click -- even after a server restart -- can skip the browser
    entirely. Always clears its entry in _YOUTUBE_AUTH_JOBS when it finishes
    (success or failure) so the NEXT click starts a fresh job instead of
    being permanently deduped onto this now-finished one -- see
    h_youtube_client_secret_test()'s dedup guard."""
    import upload_dream
    try:
        flow, code = _google_consent(job_id, origin)
        creds, result = upload_dream.finish_client_secret_authorization(flow, code)
        _save_youtube_test_creds(creds)
        print(f"Connected as channel: {result['channel_title']}")
        print(f"Granted scopes: {', '.join(result['authorized_scopes'])}")
    finally:
        _sign_in_over(None, job_id)


def _current_client_id_and_secret():
    """The (client_id, client_secret) pair from the currently-saved
    client_secret.json.enc, or (None, None) if none is saved -- used to
    filter _find_any_stored_youtube_token() so a stored token is only
    trusted when BOTH match what's active right now. client_id alone
    isn't enough: Google Cloud Console lets you reset just the secret
    string for an EXISTING client_id
    (keeping the same id) -- a stored token's embedded secret (baked in
    at the time it was issued, not re-read from the current file on
    refresh) goes stale the moment that happens even though its
    client_id still matches, and Google's own error in that case is
    specifically "invalid_client: the provided client secret is
    invalid" (client_id recognized, secret wrong) -- distinct from an
    unrecognized client_id, but just as fatal to a refresh attempt."""
    import secret_store
    import upload_dream
    path = _client_secret_enc_path()
    if not path.is_file():
        return None, None
    try:
        client_config = json.loads(secret_store.decrypt_text(path.read_bytes()))
        return upload_dream._client_id_and_secret(client_config)
    except Exception:
        return None, None


def _find_any_stored_youtube_token():
    """Any project's already-authorized token.json.enc whose OWN
    client_id AND client_secret both match the currently-saved
    client_secret.json -- a real prior upload already proved that exact
    client works for that project's channel, so there's no reason to
    demand a brand-new throwaway consent just to test the connection
    when a real, still-valid one is sitting right there. A token issued
    under a DIFFERENT (old/replaced/reset) client is deliberately
    skipped, not just tried-and-reported-as-failure -- it isn't a valid
    answer to "does the currently-saved client work" at all (see
    _current_client_id_and_secret()'s docstring for why both fields, not
    just client_id, have to match). Checked in list_existing_projects()
    order, first full match wins. Returns Credentials or None -- never
    raises (a corrupt/unreadable token for one project just means trying
    the next one, not failing the whole lookup)."""
    current_client_id, current_client_secret = _current_client_id_and_secret()
    if not current_client_id:
        return None
    import secret_store
    from google.oauth2.credentials import Credentials
    import upload_dream
    for project in ds.list_existing_projects():
        youtube_dir = ds.projects_root() / project / "_data" / "youtube"
        token_path = youtube_dir / "token.json.enc"
        secret_store.migrate_plaintext_if_present(youtube_dir / "token.json", token_path)
        if not token_path.is_file():
            continue
        try:
            info = json.loads(secret_store.decrypt_text(token_path.read_bytes()))
            if info.get("client_id") != current_client_id or info.get("client_secret") != current_client_secret:
                continue
            return Credentials.from_authorized_user_info(info, upload_dream.SCOPES)
        except Exception:
            continue
    return None


def h_youtube_client_secret_test(qs, body):
    """Body: {force: bool} -- force=False (the "Test connection" button,
    and the automatic check that runs whenever Settings/Upload loads)
    ONLY ever reuses credentials already sitting there, never opens a
    browser itself: (1) the persisted test session
    (_load_youtube_test_creds, survives a server restart), (2) any
    project's own already-authorized token.json.enc from a real prior
    upload whose client_id/secret still match
    (_find_any_stored_youtube_token()) -- promoted into the same
    persisted cache once found, so it's not re-derived every call. If
    NEITHER exists, this returns an immediate "not verified" result --
    it does NOT fall through to starting a browser consent flow, since
    opening Settings with no cached session must never silently start a
    real OAuth flow server-side -- the auto-check must never have that
    side effect, only an explicit Reauthorize click should. force=True
    (the "Reauthorize" button) is the only path that ever starts one,
    always demanding a fresh consent and skipping the cache entirely.

    Any browser consent flow that does start only ever runs as ONE job
    at a time: concurrent calls while one is already in flight (clicking
    Test connection while Reauthorize's job hadn't finished yet would
    otherwise independently start a SECOND browser window) reuse that
    same job_id instead of starting another."""
    import upload_dream
    force = bool(body.get("force"))
    creds = None
    if not force:
        creds = _load_youtube_test_creds()
        if creds is None:
            creds = _find_any_stored_youtube_token()
            if creds is not None:
                _save_youtube_test_creds(creds)
        if creds is not None:
            try:
                result = upload_dream.query_channel(creds)
                return {"ok": True, "immediate": True, "channel_title": result["channel_title"]}
            except Exception as e:
                return {"ok": False, "immediate": True, "error": str(e)}
        # Nothing cached/stored to reuse, and this call didn't ask for a
        # fresh consent -- report "not verified" without ever touching
        # run_local_server()/opening a browser.
        return {"ok": False, "immediate": True, "needs_sign_in": True,
                "error": "Not signed in with this file yet."}
    # Reserve the job slot ATOMICALLY inside the lock -- checking-then-
    # setting _YOUTUBE_AUTH_JOBS as two separate steps (even both
    # individually lock-guarded) still races: two near-simultaneous
    # requests can both see "nothing in flight" before either has
    # actually recorded its own job_id, so both would start a job
    # anyway. Registering the JOBS entry and _YOUTUBE_AUTH_JOBS
    # together in one locked block, before the thread even starts,
    # closes that window.
    with JOBS_LOCK:
        in_flight = _YOUTUBE_AUTH_JOBS.get(None)
        if in_flight and JOBS.get(in_flight, {}).get("status") in ("queued", "running"):
            return {"immediate": False, "job_id": in_flight}
        job_id = uuid.uuid4().hex[:12]
        JOBS[job_id] = {"status": "queued", "log": [], "error": None,
                         "project": None, "kind": "youtube_client_secret_test", "numbers": None}
        _YOUTUBE_AUTH_JOBS[None] = job_id
    threading.Thread(target=_run_job, args=(job_id, _authorize_and_test_job, job_id, body.get("origin")),
                      daemon=True).start()
    return {"immediate": False, "job_id": job_id}


def h_youtube_project_channel_status(qs, body):
    """This project's channel connection, verified with a real API call --
    distinct from h_youtube_client_secret_test, which only proves the
    shared app credentials work for SOME channel, not that it's the
    channel THIS project's upload_template.json actually expects. Each
    project has its own handle, so each Upload page confirms it can
    reach that specific handle. What matters is a successful, matching
    API call -- NOT whether this project's own token.json.enc file
    already exists (see check_project_channel's docstring): a valid
    reusable session gets the same live verification, and is adopted as
    this project's own once confirmed to reach the right channel."""
    import upload_dream
    _project_from_qs(qs)
    template, _template_error = ds.load_upload_template()
    expected_handle = (template or {}).get("channel_handle")
    youtube_dir = ds.DATA_DIR / "youtube"
    status = upload_dream.check_project_channel(youtube_dir, expected_handle)
    _HEALTH.pop(f"youtube:{ds.PROJECT_DIR.name}", None)  # what the light remembers may be out of date now
    return status


def _connect_project_channel_job(youtube_dir, job_id, project, expected_handle, origin=None):
    """Runs in the background job thread -- generates a Google consent
    URL and BLOCKS waiting for the human to paste back the redirected URL,
    same reason _authorize_and_test_job can't run inline (see that
    function's docstring for the full mechanism). Always opens a REAL
    fresh consent screen for this exact project
    (finish_project_channel_connect never silently reuses another
    project's token, unlike get_authenticated_service's own fallback) --
    this is the explicit "no, let me pick the right channel myself"
    action."""
    import upload_dream
    try:
        flow, code = _google_consent(job_id, origin)
        result = upload_dream.finish_project_channel_connect(flow, code, youtube_dir, expected_handle)
        print(f"Connected as channel: {result['channel_title']} "
              f"({result.get('channel_handle') or 'no handle set on this channel'})")
    finally:
        _sign_in_over(project, job_id)


def h_youtube_project_channel_connect(qs, body):
    """Body: {project}. Same single-flight job pattern as
    h_youtube_client_secret_test's force=True path (one browser consent
    window at a time per project, concurrent clicks reuse the in-flight
    job_id) -- see that function's docstring for the race this guards
    against."""
    project = _project_from_body(body)
    youtube_dir = ds.DATA_DIR / "youtube"
    template, _template_error = ds.load_upload_template()
    expected_handle = (template or {}).get("channel_handle")
    with JOBS_LOCK:
        in_flight = _YOUTUBE_AUTH_JOBS.get(project)
        if in_flight and JOBS.get(in_flight, {}).get("status") in ("queued", "running"):
            return {"immediate": False, "job_id": in_flight}
        job_id = uuid.uuid4().hex[:12]
        JOBS[job_id] = {"status": "queued", "log": [], "error": None,
                         "project": project, "kind": "youtube_project_channel_connect", "numbers": None}
        _YOUTUBE_AUTH_JOBS[project] = job_id
    threading.Thread(target=_run_job, args=(job_id, _connect_project_channel_job, youtube_dir, job_id,
                                            project, expected_handle, body.get("origin")), daemon=True).start()
    return {"immediate": False, "job_id": job_id}


def h_youtube_oauth_submit(qs, body):
    """Body: {redirected_url}. After Reauthorize/Connect channel opens
    the consent URL in the human's OWN browser (possibly on a different
    machine than this server) and they click Allow, Google redirects
    that browser to upload_dream._LOOPBACK_REDIRECT_URI -- nothing is
    listening there (see that constant's docstring), so the page fails
    to load, but the browser's address bar still shows the full URL with
    the authorization code in its query string. This is where the human
    pastes that URL back: entirely over this app's own already-open
    connection (this page, this request), no separate callback server,
    no Google Cloud Console changes, works identically whether their
    browser is on this machine or a completely different one."""
    raw = (body.get("redirected_url") or "").strip()
    _google_answer(urllib.parse.parse_qs(urllib.parse.urlparse(raw).query))
    return {"ok": True}


# Shown in the tab Google returns to. It asks the job how it went, since the
# channel is only checked after this page is there.
_SIGN_IN_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><meta name="referrer" content="no-referrer">
<title>YouTube sign-in</title><style>:root{color-scheme:light dark}body{font:16px/1.5 system-ui,sans-serif;max-width:30rem;margin:20vh auto 0;padding:0 1.25rem;text-align:center}h1{font-size:1.35rem}</style></head>
<body><h1 id="t" role="status">__TITLE__</h1><p id="p">__TEXT__</p><script>
const job = '__JOB__';
history.replaceState(null, '', location.pathname);
async function look() {
  let j;
  try { j = await (await fetch('/api/job/' + job)).json(); } catch (e) { setTimeout(look, 1500); return; }
  if (j.status === 'done') {
    document.getElementById('t').textContent = (/Connected as channel: (.*)/.exec(j.log) || ['', 'YouTube'])[1] + ' is connected';
    document.getElementById('p').textContent = 'You can close this tab and go back to Dream Pipeline.';
  } else if (j.status === 'failed' || j.error) {
    document.getElementById('t').textContent = 'Not connected';
    document.getElementById('p').textContent = j.error || 'Try again in Dream Pipeline.';
  } else setTimeout(look, 800);
}
if (job) look();
</script></body></html>"""


def _sign_in_page(q):
    import html
    try:
        job, title, text = _google_answer(q), "Checking the channel", "This takes a few seconds."
    except ValueError as e:
        job, title, text = "", "Not connected", str(e)
    return (_SIGN_IN_PAGE.replace("__TITLE__", title).replace("__TEXT__", html.escape(text)).replace("__JOB__", job))


def _token_enc_path():
    return ds.DATA_DIR / "youtube" / "token.json.enc"


def h_youtube_token_status(qs, body):
    import secret_store
    _project_from_qs(qs)
    plaintext = ds.DATA_DIR / "youtube" / "token.json"
    secret_store.migrate_plaintext_if_present(plaintext, _token_enc_path())
    present, decryptable, reason = secret_store.decrypt_status(_token_enc_path())
    return {"present": present, "decryptable": decryptable, "reason": reason}


def h_youtube_token_clear(qs, body):
    _project_from_body(body)
    _token_enc_path().unlink(missing_ok=True)
    return {"ok": True}


def h_youtube_analytics_status(qs, body):
    """Cheap status-only read (fetched_at + counts) for anything that just
    needs to know whether/when the cache was last pulled without pulling
    the whole cache body -- currently unused by the tab itself (which reads
    the full cache via h_youtube_analytics_get anyway) but kept as a light
    endpoint other views could check without paying for the full payload."""
    _project_from_qs(qs)
    import youtube_analytics
    cache = youtube_analytics.load_cache(ds.DATA_DIR / "youtube")
    return {"fetched_at": cache.get("fetched_at"), "date_range": cache.get("date_range"),
            "video_count": len(cache.get("videos") or [])}


def h_youtube_analytics_get(qs, body):
    """Pure local-file read -- NEVER touches the network. This is what the
    Analytics tab calls on open/reload/project-switch; only the Refresh
    button (h_youtube_analytics_refresh) is allowed to pull from YouTube."""
    _project_from_qs(qs)
    import youtube_analytics
    return _with_numbers_summary(youtube_analytics.load_cache(ds.DATA_DIR / "youtube"))


def _with_numbers_summary(cache):
    """Adds the Numbers page's summary (stay rate, same-age views, medians
    per group) to a cache read. Worked out on every read rather than
    stored, so a cache from an older version gets the new figures it can
    support straight away, and the Tale numbers follow index.json."""
    import youtube_analytics
    index = ds.load_json(ds.DATA_DIR / "index.json", [])
    judge_by = ds.judge_best_by()
    return {**cache, "summary": youtube_analytics.summary_from_index(cache, index),
            "judge_best_by": judge_by,
            "ai_review_current": youtube_analytics.review_is_current(cache, judge_by)}


def h_youtube_analytics_refresh(qs, body):
    """The only handler that calls the YouTube Analytics API -- fired
    exclusively by the Refresh button's onclick, never automatically.
    Pulls stats for the WHOLE channel (not just videos this project's own
    index.json has a recorded id for -- index.json only started recording
    youtube_video_id partway through this channel's history, so early
    uploads have no local join key). Style correlation only covers
    whichever of those channel videos DO have a matching index.json entry
    with a workflow recorded -- the rest still show in the raw stats/
    leaderboards, just without a style bucket."""
    _project_from_body(body)
    import youtube_analytics
    template, _template_error = ds.load_upload_template()
    expected_handle = (template or {}).get("channel_handle")
    youtube_dir = ds.DATA_DIR / "youtube"

    index = ds.load_json(ds.DATA_DIR / "index.json", [])
    video_id_to_workflow = {e["youtube_video_id"]: e["workflow"]
                             for e in index if e.get("youtube_video_id") and e.get("workflow")}

    existing = youtube_analytics.load_cache(youtube_dir)
    videos = youtube_analytics.fetch_channel_analytics(youtube_dir, expected_handle,
                                                       previous_videos=existing.get("videos"))
    if not videos:
        raise ValueError("no videos found on this channel")
    correlation = youtube_analytics.build_style_correlation(videos, video_id_to_workflow)
    daily_trend = youtube_analytics.fetch_daily_trend(youtube_dir, existing.get("daily_trend") or [], expected_handle)

    cache = {
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "date_range": {"start": youtube_analytics._EARLIEST_POSSIBLE_DATE,
                        "end": time.strftime("%Y-%m-%d")},
        "videos": videos,
        "correlation": correlation,
        "daily_trend": daily_trend,
        "ai_review": existing.get("ai_review"),  # preserved -- a stats refresh shouldn't wipe it
    }
    youtube_analytics.save_cache(youtube_dir, cache)
    return _with_numbers_summary(cache)


def h_youtube_analytics_get_trend_range(qs, body):
    """Body: {project, start, end} ("YYYY-MM-DD" each) -- the trend chart's
    "Get data for this period" action. Fetches only whatever calendar days
    in that range aren't already cached (see
    youtube_analytics.ensure_daily_trend_range), so picking a period and
    clicking this is safe to do repeatedly without re-pulling data that's
    already there."""
    _project_from_body(body)
    import youtube_analytics
    from datetime import datetime as _datetime
    start = _datetime.strptime(body["start"], "%Y-%m-%d").date()
    end = _datetime.strptime(body["end"], "%Y-%m-%d").date()
    if start > end:
        raise ValueError("start date must be before end date")
    template, _template_error = ds.load_upload_template()
    expected_handle = (template or {}).get("channel_handle")
    youtube_dir = ds.DATA_DIR / "youtube"
    cache = youtube_analytics.load_cache(youtube_dir)
    merged = youtube_analytics.ensure_daily_trend_range(
        youtube_dir, cache.get("daily_trend") or [], start, end, expected_handle)
    cache["daily_trend"] = merged
    # fetched_at intentionally left untouched -- it marks a full video-
    # stats Refresh, not a trend-only pull; the GUI gates leaderboards/
    # correlation on it separately from the trend chart itself.
    youtube_analytics.save_cache(youtube_dir, cache)
    return {"daily_trend": merged}


def h_judge_best_by(qs, body):
    """The AI review card's "Judge best by" choice. Saving it makes no AI
    call: it only says whether the saved review still matches."""
    _project_from_body(body)
    import youtube_analytics
    ds.set_judge_best_by(body.get("judge_by"))
    cache = youtube_analytics.load_cache(ds.DATA_DIR / "youtube")
    return {"judge_best_by": ds.judge_best_by(),
            "ai_review_current": youtube_analytics.review_is_current(cache, ds.judge_best_by())}


def h_youtube_analytics_ai_review(qs, body):
    """Fired only by the "Get AI Review" button. Requires a prior
    successful Refresh (fetched_at set) -- there's nothing to review yet
    otherwise."""
    project = _project_from_body(body)
    import youtube_analytics
    youtube_dir = ds.DATA_DIR / "youtube"
    cache = youtube_analytics.load_cache(youtube_dir)
    if not cache.get("fetched_at"):
        raise ValueError("no analytics data yet -- click Refresh first")
    ai_review = youtube_analytics.run_ai_review(_with_numbers_summary(cache), project, ds.judge_best_by())
    cache["ai_review"] = ai_review
    youtube_analytics.save_cache(youtube_dir, cache)
    return ai_review


# The workflows videos are made with: those saved in ComfyUI, see
# _add_workflow.

def _workflow_file_path(filename):
    # A name only, never a path from the client.
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError(f"invalid workflow filename: {filename!r}")
    path = ds.workflow_file(filename)
    if not path.exists():
        raise ValueError(f"{filename} not found in the pipeline folder")
    return path


def h_workflow_files_list(qs, body):
    return {"workflows": [{**w, "ready": True} for w in ds.workflow_choices()], "default": ds.settings_default_workflow()["id"]}


def h_comfy_library(qs, body):
    """What the connected ComfyUI has: its version and card, the workflows
    saved in it and its model files. fresh=1 asks again instead of using the last answer."""
    import comfy_catalog as cc
    base, fresh = ds.load_config()["comfyui_url"], qs.get("fresh", [""])[0] == "1"
    if fresh:
        cc.forget()
    out = {"about": cc.about(base), "workflows": [], "models": {}, "problems": []}
    # An older ComfyUI can lack one of these and still have the other.
    for key, read in (("workflows", cc.workflows), ("models", cc.models)):
        try:
            out[key] = read(base)
        except cc.ComfyError as e:
            out["problems"].append(str(e))
    return out


def _comfy_workflow_state(base, name, script=None, fresh=False):
    """(what a workflow needs, its prompt, how it is filled in). The last
    two are None when it can't be used, with the reason in "problem"."""
    import comfy_catalog as cc
    import comfy_wiring as cw
    out = {**cc.needs(base, name, fresh), "problem": None, "left_out": []}
    if out["missing_nodes"]:
        return out, None, None
    types, found = cc.node_types(base), None
    try:
        prompt, out["left_out"] = cc.convert(cc.template(base, name), types)
        try:
            prompt, found = cw.fit(prompt, types, script)
            found["notes"] = out.get("notes", []) + found["notes"]
        except cc.ComfyError as e:
            out["problem"] = str(e)
    except cc.ComfyError as e:
        out["problem"] = str(e)
        return out, None, None
    # Only what is used counts: a workflow can name a model for a step that
    # is switched off, and can use one it doesn't name.
    used = {str(v).replace("\\", "/").rsplit("/", 1)[-1].lower() for n in prompt.values() for v in n["inputs"].values()}
    if found:
        out["models"] = [m for m in out["models"] if m["there"] or m["name"].lower() in used]
    named = {m["name"].lower() for m in out["models"]}
    out["models"] += [{"name": f, "folder": "", "url": None, "there": False} for f in cc.absent_files(prompt, types)
                      if f.replace("\\", "/").rsplit("/", 1)[-1].lower() not in named]
    out["ready"] = all(m["there"] for m in out["models"])
    return out, prompt, found


def h_comfy_template(qs, body):
    """What one saved workflow still needs, and whether this tool can use it.
    fresh=1 looks at ComfyUI's models again, after installing some."""
    import comfy_catalog as cc
    import comfy_wiring as cw
    base, name = ds.load_config()["comfyui_url"], qs.get("name", [""])[0]
    if qs.get("raw", [""])[0] == "1":
        # What ComfyUI gave, to see why a workflow is refused.
        types, workflow = cc.node_types(base), cc.template(base, name)
        graphs = [workflow] + ((workflow.get("definitions") or {}).get("subgraphs") or [])
        used = {n.get("type") for g in graphs for n in g.get("nodes") or []}
        return {"template": workflow, "types": {k: v for k, v in types.items() if k in used}}
    out, _, found = _comfy_workflow_state(base, name, fresh=qs.get("fresh", [""])[0] == "1")
    if found:
        most = cw.longest(found["wiring"]) if found["wiring"] else None
        slots = ds.workflow_slots(found["kind"], found["wiring"])
        out.update(kind=found["kind"], label=ds.slots_label(slots), notes=found["notes"], texts=found["texts"],
                   longest=most if most is not None and most < 60 else None)
    return out


def _add_workflow(listed, script=None):
    """The file a saved workflow is kept in, once ComfyUI has all it needs:
    its prompt is kept here, so later changes in ComfyUI don't change a
    video that uses it. None when it has to be asked which text is the
    script."""
    name = listed["name"]
    out, prompt, found = _comfy_workflow_state(ds.load_config()["comfyui_url"], name, script)
    if out["problem"]:
        raise ValueError(out["problem"])
    if not found or not out["ready"] or found["wiring"] is None:
        return None
    kind = found["kind"]
    entry = {"type": kind, "active": False, **found["wiring"], "title": listed["title"], "notes": found["notes"],
             "template": name}
    # Not the workflow's own name alone: it can hold another kind's letters.
    stem = f"workflow_api_template_{re.sub('(?i)t2v|i2v|fml', '', re.sub(r'[^A-Za-z0-9.-]+', '_', name)).replace('..', '.')}_{kind}"
    registry, filename, text, n = ds.load_custom_workflows(), f"{stem}.json", json.dumps(prompt, indent=1), 2
    # Another version of it can be in use by videos: that one stays as it is.
    # Two names can also come out as the same file name.
    while filename in registry and not registry[filename].get("untested") and not (
            ds.workflow_file(filename).exists() and ds.workflow_file(filename).read_text(encoding="utf-8") == text
            and registry[filename].get("positive") == entry.get("positive") and registry[filename].get("template") == name):
        filename, n = f"{stem}_{n}.json", n + 1
    (ds.WORKFLOWS_DIR / filename).write_text(text, encoding="utf-8")
    entry["active"] = bool((registry.get(filename) or {}).get("active"))
    registry[filename] = entry
    ds.save_custom_workflows(registry)
    return filename


def _find_workflow_settings():
    """The Advanced settings of workflows taken in before this tool looked
    for them. Done from the file kept here, so nobody has to add them again;
    a ComfyUI that is off is asked again at the next look."""
    import comfy_catalog as cc
    import comfy_wiring as cw
    waiting = [f for f, e in ds.load_custom_workflows().items() if e.get("fit") and e.get("controls_version") != cw.CONTROLS_VERSION]
    if not waiting or not _FINDING.acquire(blocking=False):
        return
    try:
        types = cc.node_types(ds.load_config()["comfyui_url"])
        found = {}
        for filename in waiting:
            try:
                prompt = json.loads(ds.workflow_file(filename).read_text(encoding="utf-8"))
                found[filename] = cw.controls(prompt, types, ds.load_custom_workflows()[filename])
            except (KeyError, OSError, ValueError):
                pass        # an add-on or the file is gone: it can't render either
        registry = ds.load_custom_workflows()
        for filename, controls in found.items():
            if filename in registry:
                registry[filename].update(controls=controls, controls_version=cw.CONTROLS_VERSION)
        ds.save_custom_workflows(registry)
    except cc.ComfyError:
        pass
    finally:
        _FINDING.release()


_FINDING = threading.Lock()


def _comfy_workflow_info(base, listed):
    """One saved workflow for the list in Settings. One this tool can't use
    is listed too, with the reason: it is the user's own, so they'd look for it."""
    import comfy_catalog as cc
    import comfy_wiring as cw
    info = {"name": listed["name"], "title": listed["title"], "model": listed["model"], "file": None, "takes": None, "ready": False, "missing": [], "addons": [],
            "notes": [], "texts": [], "longest": None, "problem": None}
    if listed["problem"]:
        return {**info, "problem": listed["problem"]}
    try:
        out, _, found = _comfy_workflow_state(base, listed["name"])
    except cc.ComfyError as e:
        return {**info, "problem": str(e)}
    except Exception as e:              # one odd file doesn't stop the rest
        print(f"[web_ui] workflow {listed['name']}: {type(e).__name__}: {e}")
        return {**info, "problem": "This tool couldn't read it."}
    if out["clips"]:
        return {**info, "problem": "It starts from a video or a sound, and this tool has none to send."}
    if out["paid"]:
        return {**info, "problem": "It uses a paid service. That needs a Comfy key, and this tool can't send one yet."}
    packs = {}
    for node in out["missing_nodes"]:
        pack = (out.get("addons") or {}).get(node)
        packs.setdefault(pack or node, []).append(node)
    info["addons"] = [{"name": name, "nodes": nodes} for name, nodes in packs.items()]
    info["missing"] = [{k: m[k] for k in ("name", "folder", "url")} for m in out["models"] if not m["there"]]
    if not found:
        return {**info, "problem": None if info["addons"] else out["problem"]}
    longest = cw.longest(found["wiring"]) if found["wiring"] else None
    return {**info, "takes": list(ds.workflow_slots(found["kind"], found["wiring"])), "notes": found["notes"],
            "ready": not (info["addons"] or info["missing"]), "texts": found["texts"] if found["wiring"] is None else [],
            "longest": longest if longest is not None and longest < 60 else None}


def h_video_workflows(qs, body):
    """Looks at the workflows saved in ComfyUI and takes each one that is
    complete: those are what the menus offer. The rest say what is missing.
    While none is complete nothing changes. Body: {template, script} for one
    where it had to be asked which text is the script."""
    import comfy_catalog as cc
    base = ds.load_config()["comfyui_url"]
    cc.forget()
    listed, rows, files = cc.workflows(base), [], []
    kept = ds.load_config().get("video_workflows") or []
    for one in listed:
        row = _comfy_workflow_info(base, one)
        rows.append(row)
        if not row["ready"]:
            continue
        asked = body.get("script") if one["name"] == body.get("template") else None
        registry = ds.load_custom_workflows()
        if row["texts"] and not asked:      # answered before, or not yet
            mine = [f for f in kept if (registry.get(f) or {}).get("template") == one["name"]]
        else:
            try:
                mine = list(filter(None, [_add_workflow(one, asked)]))
            except ValueError as e:
                if asked:
                    raise
                row.update(ready=False, problem=str(e))
                continue
        row["file"] = mine[0] if mine else None
        files += mine
    if files:
        before, registry = ds.settings_default_workflow(), ds.load_custom_workflows()
        ds.save_config({"video_workflows": files})
        if before["id"] not in files:
            # The same one after a change in ComfyUI, else one that takes the same pictures.
            was = (registry.get(before["id"]) or {}).get("template")
            new = [w for w in ds.workflow_choices() if w["id"] in files]
            same_file = [w for w in new if was and registry[w["id"]].get("template").partition(cc.OPTION)[0] == was.partition(cc.OPTION)[0]]
            ds.save_config({"default_workflow_id": next(
                (w["id"] for w in new if was and registry[w["id"]].get("template") == was),
                next((w["id"] for w in same_file + new if w["slots"] == before["slots"]), new[0]["id"]))})
    return {"workflows": rows}


def _check_template_files(filename, title):
    """A workflow is picked as the default: its models can be gone since."""
    import comfy_catalog as cc
    base = ds.load_config()["comfyui_url"]
    cc.forget()
    types = cc.node_types(base)
    prompt = json.loads(_workflow_file_path(filename).read_text(encoding="utf-8"))
    gone = sorted({n["class_type"] for n in prompt.values()} - set(types)) or cc.absent_files(prompt, types)
    if gone:
        raise ValueError(f"{title} can't be used: ComfyUI no longer has {', '.join(gone)}.")


def h_workflow_files_default(qs, body):
    """The workflow new videos start with, for every project that doesn't
    choose its own. Videos that have a script keep theirs."""
    filename = body.get("filename") or ""
    found = ds.workflow_choice(filename)
    if found is None:
        entry = ds.load_custom_workflows().get(filename) or {}
        raise ValueError(f"{entry.get('title') or filename} is no longer in this tool.")
    if (ds.load_custom_workflows().get(filename) or {}).get("fit"):
        _check_template_files(filename, found["title"])
    ds.save_config({"default_workflow_id": filename})
    return {"ok": True}


def h_workflow_targets(qs, body):
    """Which videos "Use for all unapproved" would change. Changes nothing."""
    _project_from_qs(qs)
    return ds.workflow_targets(qs.get("workflow_id", [""])[0])


def h_workflow_apply(qs, body):
    """Gives the videos that aren't approved one workflow. Body: {project,
    workflow_id, numbers}: numbers as the human was shown them, so one that
    was approved or uploaded since is left alone."""
    project = _project_from_body(body)
    workflow_id = body.get("workflow_id") or ""
    found, seconds = ds.workflow_choice(workflow_id), ds.creative_fields()["duration_s"]
    if found and found.get("max_s") and seconds and found["max_s"] < 0.75 * seconds:
        raise ValueError(f"{found['title']} makes up to {int(found['max_s'])} seconds, and these videos take {seconds}.")
    with JOBS_LOCK:
        busy = {n for j in JOBS.values() if j["project"] == project and j["status"] in ("queued", "running")
                for n in j.get("numbers") or []}
    now = set(ds.workflow_targets(workflow_id)["change"])
    asked = [n for n in body.get("numbers") or [] if n in now]
    out = ds.use_workflow(workflow_id, [n for n in asked if n not in busy])
    out["failed"] += [{"number": n, "error": "a job is working on it"} for n in asked if n in busy]
    return {**out, "again": ds.workflow_targets(workflow_id)["again"]}


def _job_subject(job):
    """What a job is making, in words, for the message on every page: the
    video it is at (or its only one), and the workflow."""
    numbers = job.get("numbers") or []
    number = job.get("current_number")
    if number is None and len(numbers) == 1:
        number = numbers[0]
    if number is None or not job.get("project"):
        return None
    # By its own path: the job's project isn't always the one being looked at.
    data = ds.projects_root() / job["project"] / "_data"
    spec = ds.load_json(data / f"spec_{number:03d}.json", {})
    workflow = ds.chosen_workflow(spec) if job["kind"] in ("generate", "rework") and spec.get("workflow") else None
    return {"number": number, "title": spec.get("title") or "",
            "workflow": workflow["title"] if workflow else ""}


# A render far behind its workflow's usual time, or without a step for this
# long, is pointed out. Until December 2026 one stood at 0% for 41 minutes and
# others took 30 minutes instead of 5, without a word.
_SLOW_FACTOR = 2
_NO_STEP_S = 600
_SLOW_HELP = ("Another program may be using the graphics card. Close it, or restart ComfyUI. "
              "A lower Frames at a time in the workflow's settings can help too.")


def _minutes(seconds):
    return f"{seconds / 60:.0f} min" if seconds >= 570 else f"{seconds / 60:.1f} min".replace(".0 ", " ")


def _slow_note(job):
    """What to say about a render that takes much longer than usual, or None."""
    started = job.get("number_started_at")
    if job["status"] != "running" or job["kind"] not in ("generate", "rework", "feedback-rework") or not started \
            or job.get("cancelled") or job.get("stage") == "waiting for ComfyUI":
        return None
    with _COMFYUI_PROGRESS_LOCK:
        moved = _COMFYUI_LAST_PROGRESS["moved_at"]
    if moved and time.time() - max(moved, started) > _NO_STEP_S:
        return f"No progress for {_minutes(time.time() - max(moved, started))}. {_SLOW_HELP}"
    took = time.time() - started
    data = ds.projects_root() / job["project"] / "_data"
    usual = ds.usual_render_seconds(data, ds.load_json(data / f"spec_{job['current_number']:03d}.json", {}))
    if usual and took > _SLOW_FACTOR * usual:
        return f"Slower than usual: {_minutes(took)} so far, usually {_minutes(usual)}. {_SLOW_HELP}"
    return None


def h_job(qs, body, job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise ValueError("unknown job id")
    result = {k: v for k, v in job.items() if not k.startswith("comfy_")}
    result["log"] = "\n".join(job["log"])
    if job.get("started_at") is not None:
        result["elapsed_s"] = int(time.time() - job["started_at"])
    result.update(_comfyui_progress())
    try:
        result["subject"] = _job_subject(job)
    except Exception as e:      # only words: never in the way of the job's own status
        print(f"[web_ui] job {job_id}: {type(e).__name__}: {e}")
        result["subject"] = None
    try:
        result["slow"] = _slow_note(job)
    except Exception as e:      # the same
        print(f"[web_ui] job {job_id}: {type(e).__name__}: {e}")
        result["slow"] = None
    return result


def h_active_jobs(qs, body):
    """Any job (queued/running) for this project, so the frontend can
    resume showing a live render's progress after a page reload instead of
    just losing track of it. A render keeps going server-side regardless
    of the browser tab (it's a subprocess of the WEB SERVER process, not
    the tab), but reloading the page resets all the JS-side job-tracking
    state with no way to find that job again -- otherwise it would look
    to a human like refreshing had killed the render, when it hadn't;
    there was just no UI for "a job is already running, reconnect to
    it." comfyui is what ComfyUI is on now, in whichever project (see
    _comfyui_work). kind is included so the frontend only auto-resumes the ones it
    knows how to render a progress panel for (video-gen jobs --
    "generate"/"rework"/"feedback-rework"), not e.g. a spec-write job.
    """
    project = _project_from_qs(qs)
    with JOBS_LOCK:
        jobs = [{"job_id": jid, "kind": j["kind"], "numbers": j["numbers"]}
                for jid, j in JOBS.items()
                if j["project"] == project and j["status"] in ("queued", "running")]
        work = _comfyui_work()
    if work:
        spec = ds.load_json(ds.projects_root() / work["project"] / "_data" / f"spec_{work['number'] or 0:03d}.json", {})
        work["title"] = spec.get("title") or ""
    return {"jobs": jobs, "comfyui": work}


# --- Connection light ---------------------------------------------------
#
# Whether the GPU machine and the YouTube sign-in work, asked by every open
# page about once a minute. Remembered here so that many pages, or an
# impatient tap, never turn into many requests.

_HEALTH = {}
_HEALTH_LOCKS = {}
_HEALTH_LOCK = threading.Lock()
COMFYUI_CHECK_S = 15
YOUTUBE_CHECK_S = 6 * 3600


def _remembered(key, max_age_s, check, force):
    """The last result of check(previous result) if it is recent enough,
    else a new one. One that could not tell ("unknown") is only kept for a
    minute. "since" is when the present state was first seen."""
    asked = time.time()
    with _HEALTH_LOCK:
        lock = _HEALTH_LOCKS.setdefault(key, threading.Lock())
    with lock:  # whoever asks meanwhile shares the answer
        last = _HEALTH.get(key)
        if last and last["state"] == "unknown":
            max_age_s = min(max_age_s, 60)
        if last and last["at"] > (asked if force else asked - max_age_s):
            return last
        result = check(last)
        same = last and last["state"] == result["state"]
        _HEALTH[key] = {**result, "at": time.time(), "since": last["since"] if same else int(time.time())}
        return _HEALTH[key]


def _check_comfyui(last):
    import generate_dream
    url = ds.load_config()["comfyui_url"]
    for attempt in (1, 2):
        try:
            # Looks on the same ports a render does, so the light can't be
            # red for a ComfyUI that a render would find.
            return {"state": "ok", "url": generate_dream.probe_comfyui()}
        except Exception as e:
            error = str(e)
        if last and last["state"] == "down":
            break
        if attempt == 1:
            time.sleep(1)  # a busy ComfyUI misses one now and then
    return {"state": "down", "url": url, "detail": error}


def _check_youtube(data_dir):
    try:
        import upload_dream
        return {"state": upload_dream.sign_in_state(data_dir / "youtube")}
    except Exception as e:
        return {"state": "unknown", "detail": f"{type(e).__name__}: {e}"}


def h_health(qs, body):
    """{"comfyui": {"state": "ok"/"down", "since", ...}, "youtube": the same
    with "ok"/"expired"/"not_connected"/"unknown", or null without a
    project}. ?force=1 asks again now; ?only=comfyui leaves YouTube out.

    Asked in the background by every open page, so it must not switch the
    tool to another project the way opening one does (a render may be
    running in it)."""
    force = qs.get("force", [""])[0] == "1"
    out = {"comfyui": {**_remembered("comfyui", COMFYUI_CHECK_S, _check_comfyui, force),
                       "still_busy_since": _STILL_BUSY["since"]}, "youtube": None}
    if qs.get("project", [""])[0] and qs.get("only", [""])[0] != "comfyui":
        folder = ds._validate_project_folder_name(qs["project"][0])
        out["youtube"] = _remembered(f"youtube:{folder.name}", YOUTUBE_CHECK_S,
                                     lambda last: _check_youtube(folder / "_data"), force)
    return out


ROUTES = {
    ("GET", "/api/projects"): h_projects,
    ("GET", "/api/status"): h_status,
    ("POST", "/api/new-project"): h_new_project,
    ("GET", "/api/youtube/import"): h_youtube_import_preview,
    ("POST", "/api/youtube/import"): h_youtube_import,
    ("GET", "/api/channel-setup"): h_channel_setup_get,
    ("POST", "/api/channel-setup/premise"): h_channel_setup_premise,
    ("POST", "/api/channel-setup/apply"): h_channel_setup_apply,
    ("POST", "/api/project/rename"): h_project_rename,
    ("POST", "/api/project/delete"): h_project_delete,
    ("POST", "/api/concepts"): h_concepts,
    ("GET", "/api/clips"): h_clips_get,
    ("POST", "/api/clips/watch"): h_clips_watch,
    ("POST", "/api/clips/ideas"): h_clips_ideas,
    ("POST", "/api/clips/guides"): h_clips_guides,
    ("POST", "/api/youtube/look"): h_youtube_look,
    ("GET", "/api/youtube/look"): h_youtube_look_get,
    ("POST", "/api/manage/rewrite"): h_rewrite,
    ("GET", "/api/manage/rewrite"): h_rewrite_get,
    ("POST", "/api/manage/rewrite/choose"): h_rewrite_choose,
    ("POST", "/api/youtube/top"): h_youtube_top,
    ("GET", "/api/concepts/trend-availability"): h_concepts_trend_availability,
    ("POST", "/api/generate"): lambda qs, body: h_generate_or_rework(qs, body, False),
    ("POST", "/api/rework"): lambda qs, body: h_generate_or_rework(qs, body, True),
    ("POST", "/api/manage/preview-feedback"): h_preview_feedback,
    ("POST", "/api/manage/accept-feedback"): h_accept_feedback,
    ("GET", "/api/manage/feedback-queue-status"): h_feedback_queue_status,
    ("GET", "/api/active-jobs"): h_active_jobs,
    ("GET", "/api/upload/last"): h_last_upload,
    ("GET", "/api/health"): h_health,
    ("POST", "/api/upload"): h_upload,
    ("POST", "/api/upload/rename-video"): h_upload_rename_video,
    ("POST", "/api/upload/update-metadata"): h_upload_update_metadata,
    ("POST", "/api/upload/schedule-retry"): h_schedule_upload_retry,
    ("POST", "/api/upload/cancel-retry"): h_cancel_upload_retry,
    ("GET", "/api/upload/retry-status"): h_upload_retry_status,
    ("POST", "/api/upload/dismiss-retry-result"): h_dismiss_upload_retry_result,
    ("GET", "/api/videos"): h_videos,
    ("POST", "/api/videos/move"): h_move_video,
    ("POST", "/api/videos/delete"): h_delete_video,
    ("POST", "/api/videos/delete-current"): h_delete_current_video,
    ("POST", "/api/videos/remove-local"): h_remove_local_video,
    ("POST", "/api/youtube-link"): h_youtube_link,
    ("POST", "/api/youtube-links/backfill"): h_youtube_links_backfill,
    ("POST", "/api/videos/reserve/restore"): h_restore_reserve,
    ("POST", "/api/videos/reserve/delete"): h_delete_reserve,
    ("POST", "/api/videos/renumber"): h_renumber_video,
    ("GET", "/api/videos/renumber-positions"): h_renumber_positions,
    ("GET", "/api/numbers"): h_plan_numbers,
    ("POST", "/api/numbers/swap"): h_swap_numbers,
    ("GET", "/api/youtube/compare"): h_compare_with_youtube,
    ("POST", "/api/youtube/compare/sync"): h_sync_with_youtube,
    ("POST", "/api/youtube/renumber"): h_renumber_on_youtube,
    ("POST", "/api/videos/retitle"): h_retitle_video,
    ("GET", "/api/videos/check"): h_check_video_list,
    ("POST", "/api/videos/sync"): h_sync_video_list,
    ("GET", "/api/upload-template"): h_upload_template_get,
    ("POST", "/api/upload-template"): h_upload_template_save,
    ("GET", "/api/youtube/client-secret-status"): h_youtube_client_secret_status,
    ("POST", "/api/youtube/client-secret"): h_youtube_client_secret_save,
    ("POST", "/api/youtube/client-secret/clear"): h_youtube_client_secret_clear,
    ("POST", "/api/youtube/client-secret/test"): h_youtube_client_secret_test,
    ("GET", "/api/gemini/key-status"): h_gemini_key_status,
    ("POST", "/api/gemini/key"): h_gemini_key_save,
    ("POST", "/api/gemini/key/clear"): h_gemini_key_clear,
    ("POST", "/api/gemini/toggle"): h_gemini_toggle,
    ("POST", "/api/gemini/key/test"): h_gemini_key_test,
    ("GET", "/api/gemini/models"): h_gemini_models,
    ("GET", "/api/gemini/text-models"): h_gemini_text_models,
    ("GET", "/api/youtube/token-status"): h_youtube_token_status,
    ("POST", "/api/youtube/token/clear"): h_youtube_token_clear,
    ("GET", "/api/youtube/project-channel-status"): h_youtube_project_channel_status,
    ("POST", "/api/youtube/project-channel-connect"): h_youtube_project_channel_connect,
    ("POST", "/api/youtube/oauth/submit"): h_youtube_oauth_submit,
    ("GET", "/api/youtube/analytics-status"): h_youtube_analytics_status,
    ("GET", "/api/youtube/analytics"): h_youtube_analytics_get,
    ("POST", "/api/youtube/analytics-refresh"): h_youtube_analytics_refresh,
    ("POST", "/api/youtube/analytics-trend-range"): h_youtube_analytics_get_trend_range,
    ("POST", "/api/youtube/analytics-ai-review"): h_youtube_analytics_ai_review,
    ("POST", "/api/youtube/judge-best-by"): h_judge_best_by,
    ("GET", "/api/manage-rows"): h_manage_rows,
    ("GET", "/api/manage/title-change"): h_title_change,
    ("POST", "/api/manage/spec"): h_spec_row_save,
    ("POST", "/api/manage/write-scripts"): h_write_scripts,
    ("POST", "/api/manage/switch-format"): h_switch_format,
    ("POST", "/api/manage/clear-content"): h_manage_clear_content,
    ("POST", "/api/manage/keyframes"): h_keyframes_row_save,
    ("POST", "/api/manage/image"): h_image_upload,
    ("POST", "/api/manage/generate-keyframe-image"): h_manage_generate_keyframe_image,
    ("POST", "/api/manage/draft-keyframe-prompts"): h_draft_keyframe_prompts,
    ("POST", "/api/manage/clear-staged-image"): h_manage_clear_staged_image,
    ("GET", "/api/manage/earlier-pictures"): h_manage_earlier_pictures,
    ("POST", "/api/manage/use-earlier-picture"): h_manage_use_earlier_picture,
    ("POST", "/api/manage/delete-earlier-picture"): h_manage_delete_earlier_picture,
    ("POST", "/api/manage/delete-image"): h_manage_delete_image,
    ("POST", "/api/manage/rename-image"): h_manage_rename_image,
    ("POST", "/api/manage/copy-image"): h_manage_copy_image,
    ("POST", "/api/manage/guide-strengths"): h_manage_guide_strengths_save,
    ("POST", "/api/manage/workflow-settings"): h_manage_workflow_settings_save,
    ("GET", "/api/creative-fields"): h_creative_fields_get,
    ("GET", "/api/creative-page"): h_creative_page_get,
    ("POST", "/api/creative-page"): h_creative_page_save,
    ("POST", "/api/creative-page/draft"): h_creative_page_draft,
    ("GET", "/api/concept-list"): h_concept_list_get,
    ("POST", "/api/concept-list/replace"): h_concept_list_replace,
    ("POST", "/api/concept-list/idea"): h_concept_list_idea,
    ("POST", "/api/concept-list/move"): h_concept_list_move,
    ("POST", "/api/concept-list/remove"): h_concept_list_remove,
    ("GET", "/api/golden-rules"): h_golden_rules_get,
    ("GET", "/api/script-checks"): h_script_checks,
    ("POST", "/api/golden-rules/discuss"): h_golden_rules_discuss,
    ("POST", "/api/chat"): h_chat,
    ("POST", "/api/chat/confirm-action"): h_chat_confirm_action,
    ("GET", "/api/config"): h_config_get,
    ("POST", "/api/config"): h_config_save,
    ("POST", "/api/config/reset"): h_config_reset,
    ("GET", "/api/config/ollama-models"): h_config_ollama_models,
    ("GET", "/api/dependencies"): h_dependencies,
    ("GET", "/api/local-addresses"): h_local_addresses,
    ("GET", "/api/test-all-connections"): h_test_all_connections,
    ("GET", "/api/models-missing"): h_models_missing,
    ("GET", "/api/workflow-files"): h_workflow_files_list,
    ("GET", "/api/comfy/library"): h_comfy_library,
    ("GET", "/api/comfy/template"): h_comfy_template,
    ("POST", "/api/video-workflows"): h_video_workflows,
    ("GET", "/api/workflow-apply"): h_workflow_targets,
    ("POST", "/api/workflow-apply"): h_workflow_apply,
    ("POST", "/api/workflow-files/default"): h_workflow_files_default,
}


_STILLS = {}
_STILLS_LOCK = threading.Lock()


def video_still(path, second, width):
    """The frame at `second` (or the last one before the end) as JPEG bytes,
    `width` wide. Kept in memory until the video file changes."""
    info = path.stat()
    key = (str(path), info.st_mtime_ns, info.st_size, second, width)
    with _STILLS_LOCK:
        if key in _STILLS:
            return _STILLS[key]
    import av   # as in generate_dream: only needed once there is a video
    frame = None
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            if frame.time is None or frame.time >= second:
                break
        if frame is None:
            raise ValueError("no picture in this video")
        image = frame.to_image()
    image.thumbnail((width, width * 4))
    out = io.BytesIO()
    image.convert("RGB").save(out, "JPEG", quality=82)
    with _STILLS_LOCK:
        while len(_STILLS) >= 400:
            _STILLS.pop(next(iter(_STILLS)))
        _STILLS[key] = out.getvalue()
    return out.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # quiet -- the job log panel is the real output surface

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_media(self, project, location, folder, filename, reserve=False):
        """Stream a render's video file with HTTP Range support -- a plain
        200 response works for playback but not seeking; browsers issue
        Range requests once the <video> element's scrubber is dragged, and
        without a 206 response seeking silently fails/reloads from zero.
        reserve: filename is the id of a video kept in the folder's
        reserve instead of a file in the folder itself."""
        try:
            ds.resolve_project_globals(urllib.parse.unquote(project))
            resolve = ds.resolve_reserve_file if reserve else ds.resolve_media_file
            path = resolve(urllib.parse.unquote(folder), location, urllib.parse.unquote(filename))
        except Exception:
            self.send_response(404)
            self.end_headers()
            return
        file_size = path.stat().st_size
        ctype = "video/mp4" if path.suffix.lower() == ".mp4" else "application/octet-stream"
        range_header = self.headers.get("Range")
        start, end = 0, file_size - 1
        status = 200
        if range_header:
            m = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else file_size - 1
                else:
                    start = max(0, file_size - int(m.group(2)))
                    end = file_size - 1
                end = min(end, file_size - 1)
                status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionAbortedError):
                    return
                remaining -= len(chunk)


    def _serve_slot_image(self, project, number, workflow, slot):
        """A manage-table image slot's current thumbnail -- small files,
        no Range support needed (unlike video). Uses the LENIENT resolver
        (shows whatever's actually in this slot, even if the other fml2v
        slots aren't a complete triple) -- resolve_slot_image's strict
        all-or-nothing rule is for render-readiness, not for what a
        human editing this row should be able to see."""
        try:
            ds.resolve_project_globals(urllib.parse.unquote(project))
            path = ds.shown_picture(int(number), urllib.parse.unquote(slot))
            if path is None:
                raise FileNotFoundError
        except Exception:
            self.send_response(404)
            self.end_headers()
            return
        self._send_picture(path)

    def _serve_earlier_picture(self, project, number, slot, picture_id):
        """One of a slot's earlier pictures, see ds.keep_earlier_picture."""
        try:
            ds.resolve_project_globals(urllib.parse.unquote(project))
            path = ds.earlier_picture_path(int(number), urllib.parse.unquote(slot), urllib.parse.unquote(picture_id))
        except (Exception, SystemExit):
            self.send_response(404)
            self.end_headers()
            return
        self._send_picture(path)

    def _serve_still(self, project, location, folder, filename, second, width):
        """One frame of a video as a small picture, for the list and for the
        player before it plays. Both used to be a paused <video>: Chrome on
        Android runs only a few at a time and mixed up or blanked the rest."""
        try:
            ds.resolve_project_globals(urllib.parse.unquote(project))
            path = ds.resolve_media_file(urllib.parse.unquote(folder), location, urllib.parse.unquote(filename))
            data = video_still(path, second, width)
        except (Exception, SystemExit):
            self.send_response(404)
            self.end_headers()
            return
        # The address holds the render time, so this one never changes.
        self._send_picture_bytes(data, "image/jpeg", "private, max-age=31536000, immutable")

    def _send_picture(self, path):
        ext = path.suffix.lower().lstrip(".")
        self._send_picture_bytes(path.read_bytes(), "image/jpeg" if ext == "jpg" else f"image/{ext}", "no-store")

    def _send_picture_bytes(self, data, ctype, cache):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _serve_static(self, name):
        """The GUI's stylesheets (_pipeline/static/theme.css, app.css,
        help.css) -- read from disk on every request, same reasoning as
        /help: hand-edited files, so a change shows on reload without a
        server restart. The route regex in _dispatch (a bare .css
        filename, no separators) is the whole traversal defense; nothing
        else under _pipeline/ is reachable through this."""
        path = ds.PIPELINE_DIR / "static" / name
        if not path.is_file():
            self.send_response(404)
            self.end_headers()
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/css; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _serve_help_picture(self, name):
        """One of Help's screenshots. A retaken picture keeps its name, so
        a browser that kept one for a day showed the old screen after an
        update. Instead it asks each time, with the date of its copy, and
        an unchanged picture is a short 304 instead of the file again."""
        path = ds.PIPELINE_DIR / "help" / name
        if not path.is_file():
            self.send_response(404)
            self.end_headers()
            return
        changed = int(path.stat().st_mtime)
        try:
            kept = email.utils.parsedate_to_datetime(self.headers.get("If-Modified-Since", "")).timestamp()
        except (TypeError, ValueError):
            kept = None
        if kept is not None and kept >= changed:
            self.send_response(304)
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/webp")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Last-Modified", email.utils.formatdate(changed, usegmt=True))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    @staticmethod
    def _scrub_secret_text(text):
        # Unlike the explicit HTTPError branch below, this catch-all
        # stringifies whatever exception object it gets,
        # and some of those (URLError wrapping a failed Gemini/YouTube request,
        # an AttributeError from a malformed API response) can carry the
        # original request URL -- which may still contain a key=/token=
        # query-string fragment -- inside str(e). Strip those before they ever
        # reach the browser.
        return re.sub(r'(?i)\b(key|token|api_key|access_token|refresh_token)=[^&\s"\']+', r'\1=***', text)

    def _dispatch(self, method):
        # See the comment above _LOOPBACK_HOSTS for what these checks
        # defend against and why the Host pin is opt-in.
        request_host = _hostname_of(self.headers.get("Host"))
        allowed = _allowed_hosts()
        if allowed is not None and request_host not in allowed:
            self._send_json({"error": "Host header isn't in DREAM_PIPELINE_ALLOWED_HOSTS -- add the "
                                      "name you type into the browser to that setting, or unset it"}, 403)
            return
        if method == "POST":
            origin = self.headers.get("Origin")
            if origin:
                origin_host = _hostname_of(origin)
                same_site = bool(origin_host) and (origin_host == request_host
                                                   or (allowed is not None and origin_host in allowed))
                if not same_site:
                    self._send_json({"error": "cross-origin request refused"}, 403)
                    return
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        body = {}
        if method == "POST":
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length > MAX_BODY_BYTES:
                self._send_json({"error": "request body too large"}, 413)
                return
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json({"error": "invalid JSON body"}, 400)
                return

        m = re.match(r"^/api/job/([a-f0-9]+)$", parsed.path)
        if method == "GET" and m:
            try:
                self._send_json(h_job(qs, body, m.group(1)))
            except ValueError as e:
                self._send_json({"error": str(e)}, 404)
            return

        m = re.match(r"^/api/job/([a-f0-9]+)/cancel$", parsed.path)
        if method == "POST" and m:
            try:
                self._send_json(h_cancel_job(qs, body, m.group(1)))
            except ValueError as e:
                self._send_json({"error": str(e)}, 404)
            return

        m = re.match(r"^/media/([^/]+)/(active|reviewed)/([^/]+)/([^/]+)$", parsed.path)
        if method == "GET" and m:
            self._serve_media(*m.groups())
            return

        m = re.match(r"^/reserve-media/([^/]+)/(active|reviewed)/([^/]+)/([^/]+)$", parsed.path)
        if method == "GET" and m:
            self._serve_media(*m.groups(), reserve=True)
            return

        m = re.match(r"^/still/([^/]+)/(active|reviewed)/([^/]+)/([^/]+)/(list|player)$", parsed.path)
        if method == "GET" and m:
            self._serve_still(*m.groups()[:4], *((2.0, 96) if m.group(5) == "list" else (0.0, 512)))
            return

        m = re.match(r"^/slot-image/([^/]+)/(\d+)/([^/]+)/([^/]+)$", parsed.path)
        if method == "GET" and m:
            self._serve_slot_image(*m.groups())
            return

        m = re.match(r"^/earlier-picture/([^/]+)/(\d+)/([^/]+)/([^/]+)$", parsed.path)
        if method == "GET" and m:
            self._serve_earlier_picture(*m.groups())
            return

        if parsed.path == "/" and method == "GET":
            page = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            # Asked for again each time: a phone kept the page of the version before.
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(page)
            return

        if parsed.path == "/youtube-sign-in" and method == "GET":   # upload_dream.RETURN_PATH
            page = _sign_in_page(qs).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(page)
            return

        m = re.match(r"^/static/([a-z0-9_-]+\.css)$", parsed.path)
        if method == "GET" and m:
            self._serve_static(m.group(1))
            return

        # Help's screenshots, _pipeline/help/<name>-light|dark.webp. A bare
        # file name, as for /static/, is the whole traversal defence.
        m = re.match(r"^/help/([a-z0-9-]+\.webp)$", parsed.path)
        if method == "GET" and m:
            self._serve_help_picture(m.group(1))
            return

        if parsed.path == "/help" and method == "GET":
            # Read from disk fresh each time (not embedded like INDEX_HTML)
            # so editing help.html directly takes effect without a server
            # restart -- it's documentation, expected to be hand-edited.
            help_path = ds.PIPELINE_DIR / "help.html"
            if not help_path.exists():
                self.send_response(404)
                self.end_headers()
                return
            page = help_path.read_text(encoding="utf-8").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return

        handler = ROUTES.get((method, parsed.path))
        if handler is None:
            self._send_json({"error": f"no route for {method} {parsed.path}"}, 404)
            return
        try:
            self._send_json(handler(qs, body))
        except (ValueError, KeyError) as e:
            self._send_json({"error": str(e)}, 400)
        except SystemExit as e:
            self._send_json({"error": str(e)}, 422)
        except Exception as e:
            msg = self._scrub_secret_text(f"{type(e).__name__}: {e}")
            self._send_json({"error": msg}, 500)

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")


def serve(port=8420, host="127.0.0.1", initial_project=None):
    # host defaults to localhost-only, matching the no-auth trust model
    # this GUI was built for. A container passes host="0.0.0.0" itself
    # (see dream_step.py's --host) since it's already network-isolated
    # by Docker; a bare install should never need to change this.
    global _BOUND_HOST
    _BOUND_HOST = host
    server = ThreadingHTTPServer((host, port), Handler)
    display_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    url = f"http://{display_host}:{port}/"
    if initial_project:
        url += f"?project={urllib.parse.quote(initial_project)}"
    print(f"[web_ui] serving on {url} (bound to {host})")
    threading.Thread(target=_comfyui_progress_listener, daemon=True).start()
    threading.Thread(target=_find_workflow_settings, daemon=True).start()
    if host == "127.0.0.1":
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web_ui] shutting down")


INDEX_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><title>Dream Pipeline</title>
<meta name="theme-color" media="(prefers-color-scheme: light)" content="#f6f7f9"><meta name="theme-color" media="(prefers-color-scheme: dark)" content="#14161a">
<link rel="stylesheet" href="/static/theme.css"><link rel="stylesheet" href="/static/app.css"></head>
<body>
<div class="app-header">
  <h1>Dream Pipeline <span class="muted" style="font-size:0.55em;font-weight:normal;vertical-align:middle" title="Semantic versioning (MAJOR.MINOR.PATCH) -- bump PATCH for fixes, MINOR for new features, MAJOR for breaking changes. Bump this by hand in web_ui.py whenever the UI changes; it exists so a running instance can be confirmed against what was actually just published, since Docker doesn't refresh a container just because a new image was pushed.">v1.46.0</span></h1>
  <button type="button" id="health-light" class="health-light"><span class="health-dot"></span><span class="health-label">Checking...</span></button>
  <div class="w-auto row header-tools">
    <button onclick="openHelp()">Help</button>
    <button onclick="openSettings()">Settings</button>
  </div>
</div>
<div id="health-banner" role="status"></div>
<div id="settings-modal" class="modal-overlay st-overlay" style="display:none" onclick="closeSettingsOnOverlay(event)" onkeydown="if (event.key === 'Escape') closeSettings()">
  <div class="modal-card st-card" role="dialog" aria-modal="true" aria-labelledby="st-title" onclick="event.stopPropagation()">
    <div class="st-head">
      <div class="st-head-text"><h2 id="st-title" tabindex="-1">Settings</h2><span>For every project on this tool</span></div>
      <button type="button" class="st-close" aria-label="Close settings" onclick="closeSettings()"><svg aria-hidden="true" width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 4l10 10M14 4L4 14"/></svg></button>
    </div>
    <div id="settings-card-body"></div>
  </div>
</div>
<div class="layout">
  <div id="app"></div>
  <div id="sidebar" class="sidebar"></div>
</div>
<div id="sidebar-tabs">
  <button id="sidebar-tab-project" class="sidebar-toggle" onclick="setPhonePane('app')">Project</button>
  <button id="sidebar-tab-videos" class="sidebar-toggle" onclick="selectSidebarTab('videos')">Videos</button>
  <button id="sidebar-tab-chat" class="sidebar-toggle" onclick="selectSidebarTab('chat')">Chat</button>
</div>
<nav id="main-nav" aria-label="Main"></nav>
<script>
function setTheme(name) {
  document.documentElement.setAttribute('data-theme', name);
  localStorage.setItem('theme', name);
}
(function initTheme() {
  const saved = localStorage.getItem('theme') || 'ocean';
  setTheme(saved);
})();

const app = document.getElementById('app');
const sidebar = document.getElementById('sidebar');
// player: speed, loop and sound carry over from one video to the next, so a
// review pass at half speed (or muted) stays that way. noteOpen: the note box
// under the video (the player's Note button), closed again on every new video.
let state = { project: null, status: null, videos: [], fsFeedbackReview: null,
              player: { rate: 1, loop: true, muted: false, volume: 1 }, noteOpen: false };

async function api(method, path, body) {
  const opts = { method };
  if (body !== undefined) { opts.headers = {'Content-Type': 'application/json'}; opts.body = JSON.stringify(body); }
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

// Settings: ComfyUI/Ollama endpoints + which models to use, in one place
// instead of hardcoded localhost URLs scattered through the code -- lets
// this whole pipeline move to another machine, or point at a remote
// ComfyUI/Ollama, by editing config here instead of the code. Global to
// the tool, not per-project, so it's reachable from the header regardless
// of whether a project is selected.
function openSettings() {
  const modal = document.getElementById('settings-modal');
  stOpener = document.activeElement;
  stUserTouched = false;
  stAutoOpened = false;
  modal.style.display = 'flex';
  modal.querySelector('.st-card').scrollTop = 0;   // the sheet scrolls, not the overlay
  const loaded = loadSettingsForm();
  document.getElementById('st-title').focus({ preventScroll: true });
  return loaded;
}
function closeSettings() {
  loadClips();    // watching videos may have been turned on or off
  document.getElementById('settings-modal').style.display = 'none';
  if (stOpener && stOpener.isConnected && stOpener.focus) stOpener.focus({ preventScroll: true });
  stOpener = null;
  showChangedWorkflows();
}
function closeSettingsOnOverlay(ev) {
  if (ev.target.id === 'settings-modal') closeSettings();
}

async function loadSettingsForm() {
  const body = document.getElementById('settings-card-body');
  body.innerHTML = '<div class="muted">loading...</div>';
  try {
    // settingsFormHtml's local-only sections (Ollama executable, ComfyUI
    // install path) gate on _isLocalHost, which needs localMachineAddresses
    // populated first -- awaited here so the very first Settings open
    // already has real LAN-IP awareness, not just literal localhost.
    const [config] = await Promise.all([api('GET', '/api/config'), loadLocalAddresses()]);
    state.stCheckedAt = null;
    state.stModelFiles = null;
    state.stOllamaModels = null;
    state.stGeminiKey = null;
    state.stYoutubeLoaded = false;
    stInit();
    body.innerHTML = settingsFormHtml(config);
    loadInlineDepsStatus();
    loadYoutubeClientSecretStatus();
    loadGeminiKeyStatus();
    updateCreativeBackendUI();
    updateVisionBackendUI();
    loadWorkflowFilesSection();
    // Populate the Creative/Vision model dropdowns with the live Ollama
    // list right away, since nothing else in this form needs a click to
    // show current data. The button stays for after editing the Ollama
    // URL field, which this auto-run (fired against the URL already
    // saved in config.json) can't know about yet.
    refreshOllamaModels();
  } catch (e) {
    body.innerHTML = `<pre>ERROR: ${e.message}</pre>`;
  }
}

// Reads the file entirely in the browser (FileReader) and holds its
// text in memory only -- never shown on screen (a raw OAuth client
// secret is sensitive enough that even a local paste box displaying it
// is worth avoiding), never touches anything but this page and the
// /api/youtube/client-secret POST body itself.
let pendingClientSecretContent = null;
let youtubeClientSecretPresent = false;
// null = not checked yet / currently checking, true = last auto-test
// passed, false = last auto-test failed. Drives the single button's
// state below -- deliberately re-derived from a REAL test result, not
// just "a file is saved", so "present but broken" (e.g. a reset secret)
// correctly shows Reauthorize instead of a false Test state.
let youtubeAutoTestResult = null;

// Shared badge styling for every yes/no status pill in this section --
// green for OK, red (already used elsewhere via var(--danger)) for
// anything else. okBadge(false) covers MISSING/FAILED/NOT VERIFIED/
// error alike; only the label text differs per call site.
function okBadge(ok, label, detail) {
  return `<span class="badge ${ok ? 'badge-ok' : 'badge-danger'}"${detail ? ` title="${esc(detail)}"` : ''}>${esc(label)}</span>`;
}

// Settings' own section-header status pills are strictly OK or NOK,
// never a varied label like MISSING/BROKEN/SAVED/DISABLED -- with the
// actual reason as the pill's own hover title= (positive framing on OK:
// what it's actually providing; negative on NOK: why it's broken/
// unconfigured and what to do). One pill per section, positioned in its
// own <h4> -- never duplicated in the body below.
//
// critical=false renders a failing check amber (badge-warn) instead of
// red -- for a genuinely OPTIONAL piece (Gemini, YouTube: the pipeline
// runs end to end on local Ollama/ComfyUI without either), "not
// configured yet" is a normal, expected state, not a problem needing
// attention the way an unreachable Ollama/ComfyUI (which the tool
// cannot function without) actually is.
function settingsPill(ok, detail, critical) {
  if (ok) return okBadge(true, 'OK', detail);
  const cls = critical === false ? 'badge-warn' : 'badge-danger';
  return `<span class="badge ${cls}"${detail ? ` title="${esc(detail)}"` : ''}>NOK</span>`;
}

// Same spinner used by the boot-time dependency modal (see
// startCheckingCountdown) -- a pill/status area that just sits on its
// OLD state for up to several seconds while a fresh check runs in the
// background reads as frozen, same complaint that prompted the modal's
// own fix. Every Settings recheck path (URL badges, Test all
// connections, Refresh models/model files) shows this the moment it
// starts, not just the eventual result.
function checkingPillHtml(seconds) {
  return `<span class="badge"><span class="mf-spinner"></span>Checking${seconds ? ` (up to ${seconds}s)` : ''}...</span>`;
}

// Every Gemini-flavored option in the form (a <select>'s own "Gemini"
// choice, or a whole field like Keyframe generation's image model) only
// makes sense once a working key is actually saved -- showing them
// beforehand just invites picking an option that can't do anything yet.
// Driven by state.geminiEnabled (set wherever loadGeminiKeyStatus/
// saveGeminiKey/clearGeminiKey resolve), so this re-runs every time
// that changes, not just once at Settings open.
function updateGeminiOptionsVisibility() {
  const authed = !!state.geminiEnabled;
  ['cfg-vision-backend', 'cfg-creative-backend'].forEach(id => {
    const sel = document.getElementById(id);
    const opt = sel && sel.querySelector('option[value="gemini"]');
    if (opt) opt.style.display = authed ? '' : 'none';
    // A saved "gemini" choice that's currently unauthenticated
    // (key removed/disabled) would otherwise leave the select showing
    // a hidden option with nothing else selected -- fall back to the
    // one remaining visible choice so the UI never shows a blank/
    // orphaned selection.
    if (!authed && sel && sel.value === 'gemini') sel.value = 'ollama';
  });
  const kfSel = document.getElementById('cfg-kf-backend');
  if (kfSel) {
    kfSel.querySelector('option[value="all_gemini"]').style.display = authed ? '' : 'none';
    if (!authed) kfSel.value = 'all_local';
  }
  const kfModelWrap = document.getElementById('kf-gemini-model-wrap');
  if (kfModelWrap) kfModelWrap.style.display = kfSel && kfSel.value === 'all_gemini' ? '' : 'none';
  // Re-sync each section's own ollama/gemini sub-panel visibility now
  // that a "gemini" selection may have just been force-reset to ollama
  // above.
  updateVisionBackendUI();
  updateCreativeBackendUI();
}

// Real machine addresses (hostname + every local IP, e.g. a LAN address
// like 192.168.1.20), fetched once and cached -- see /api/local-addresses
// (ds.local_machine_addresses). Populated by loadLocalAddresses() below;
// starts empty so the very first render (before that resolves) falls
// back to the plain localhost/127.0.0.1/::1 literals in _isLocalHost,
// same as before this existed.
let localMachineAddresses = new Set();
async function loadLocalAddresses() {
  try {
    const data = await api('GET', '/api/local-addresses');
    localMachineAddresses = new Set(data.addresses);
  } catch (e) { /* best-effort -- literal localhost/127.0.0.1/::1 still work */ }
}

// Hostname classification (localhost/127.0.0.1/::1, OR this machine's
// own real hostname/LAN IP via localMachineAddresses = local, anything
// else = remote) -- no network call of its own, so still instant. Used
// to hide Settings fields that only make sense when this app itself can
// reach/manage the service directly (an executable path, an install
// path) -- none of those apply to a service running on a genuinely
// different machine, since this process has no way to launch or locate
// it locally. A literal-string-only check would treat a setup pointing
// ollama_url/comfyui_url at the machine's own LAN IP (common for a
// config meant to be portable/shared) as "remote", hiding the "appears
// to be installed -- start it?" offer even when it's genuinely
// installed right here -- so localMachineAddresses is checked too.
function _isLocalHost(url) {
  try {
    const h = new URL(url).hostname.toLowerCase();
    return h === 'localhost' || h === '127.0.0.1' || h === '::1' || h === '' || localMachineAddresses.has(h);
  } catch (e) {
    return true;
  }
}

// Same "hide the input once something's saved" pattern as the YouTube
// client_secret section -- the API key field + Save button only show
// when NO key is saved yet; once one is, only Test/Remove/Enable-
// Disable are shown, and Remove is what brings the input back.
function setGeminiKeyInputVisible(visible) {
  const inputSection = document.getElementById('gemini-key-input-section');
  const saveBtn = document.getElementById('gemini-key-save-btn');
  const removeBtn = document.getElementById('gemini-key-remove-btn');
  const replaceBtn = document.getElementById('gemini-key-replace-btn');
  if (inputSection) inputSection.style.display = visible ? '' : 'none';
  if (saveBtn) saveBtn.style.display = visible ? '' : 'none';
  if (removeBtn) removeBtn.style.display = visible ? 'none' : '';
  if (replaceBtn) replaceBtn.style.display = visible ? 'none' : '';
}

// Same GET as loadGeminiKeyStatus but with no dependency on Settings'
// own DOM (that one early-returns when Settings isn't open) -- used by
// the dependency-check modal, which can appear before Settings has ever
// been opened, to know whether "Gemini chosen and authenticated"
// already satisfies the Ollama row.
async function fetchGeminiEnabledStatus() {
  try {
    const data = await api('GET', '/api/gemini/key-status');
    state.geminiEnabled = data.present && data.enabled;
  } catch (e) { state.geminiEnabled = false; }
  return state.geminiEnabled;
}

async function loadGeminiKeyStatus() {
  const el = document.getElementById('gemini-key-status');
  if (!el) return;
  try {
    const data = await api('GET', '/api/gemini/key-status');
    state.geminiEnabled = data.present && data.enabled;
    state.stGeminiKey = { present: data.present, enabled: data.enabled, decryptable: data.decryptable, usage: data.monthly_call_count };
    const onRow = document.getElementById('st-gemini-on-row');
    if (onRow) onRow.hidden = !data.present || data.decryptable === false;
    const onSwitch = document.getElementById('st-gemini-on');
    if (onSwitch) onSwitch.checked = !!data.enabled;
    updateGeminiOptionsVisibility();
    // A present-but-undecryptable key (see secret_store.decrypt_status --
    // this is exactly what happens post a Windows->Linux port: the .enc
    // file survives the copy, the machine-local encryption key it needs
    // does not) must show the input field so the user can actually fix
    // it by re-entering the key -- a !data.present-only condition would
    // trap the user behind a green "ENABLED" badge with no visible way
    // to re-add anything short of first clicking Remove.
    setGeminiKeyInputVisible(!data.present || data.decryptable === false);
    const h4Badge = document.getElementById('gemini-h4-badge');
    // Ollama and Gemini substitute for each other (see
    // updateOllamaGeminiCriticality's own comment) -- critical here is
    // dynamic (!state.ollamaReachable), not hardcoded false, so this
    // badge reads as a real problem exactly when Ollama ALSO isn't
    // working, not on its own.
    if (data.present && data.decryptable === false) {
      el.innerHTML = `A key is saved but can't be read on this machine (${esc(data.reason || 'no reason given')}). Enter it again below.`;
      state.geminiBadgeDetail = `The saved key can't be read on this machine (${data.reason || 'no reason given'}). Enter it again.`;
      if (h4Badge) h4Badge.innerHTML = settingsPill(false, state.geminiBadgeDetail, !state.ollamaReachable);
      setInputFieldStatus('gemini-key-input', false, !state.ollamaReachable);
      state.geminiVerified = false;
    } else if (!data.present) {
      el.innerHTML = '';
      state.geminiBadgeDetail = 'No key saved. Optional while Ollama works: either one can write and check pictures.';
      if (h4Badge) h4Badge.innerHTML = settingsPill(false, state.geminiBadgeDetail, !state.ollamaReachable);
      // Field always matches its own pill, even the default/nothing-
      // saved state -- per explicit direction 2026-08-16: "the cell
      // should match the pill color at all times it is visible".
      setInputFieldStatus('gemini-key-input', false, !state.ollamaReachable);
      state.geminiVerified = false;
    } else if (!data.enabled) {
      // Disabled by choice (paused, not broken) -- same amber as the
      // pill it's paired with, not neutral.
      el.innerHTML = 'Key saved. Gemini is off.';
      state.geminiBadgeDetail = 'Gemini is off. Turn on Use Gemini to use it again.';
      if (h4Badge) h4Badge.innerHTML = settingsPill(false, state.geminiBadgeDetail, !state.ollamaReachable);
      setInputFieldStatus('gemini-key-input', false, !state.ollamaReachable);
      state.geminiVerified = false;
    } else {
      // Present AND enabled -- looks usable, but "saved" is not the same
      // claim as "actually works" (a garbage/fake key can land here and
      // still show green if unchecked). Neither the pill nor the field
      // glows green until refreshAllGeminiModels() below actually proves
      // it with a real API call -- this is a genuine "checking" state,
      // not yet a verdict.
      el.innerHTML = 'Key saved. Checking it...';
      if (h4Badge) h4Badge.innerHTML = checkingPillHtml();
      setInputFieldStatus('gemini-key-input', null);
    }
    // Auto-refresh every Gemini model dropdown whenever a key is already
    // enabled -- same reasoning as Ollama's models auto-populating on
    // Settings open (refreshOllamaModels' own call site): no reason to
    // make a human click Refresh manually just to see what's already
    // there. This is ALSO the real connectivity proof the pill/field
    // color above waits on (see applyGeminiVerifiedStatus).
    if (data.present && data.enabled) refreshAllGeminiModels();
    else updateOllamaGeminiCriticality();
    // Shown next to the Pay guard's own monthly limit field -- the
    // count this app's own local counter has recorded so far this
    // calendar month (see gemini_image.monthly_call_count's docstring:
    // a call count, not a real API/billing check -- only counts what
    // THIS tool made, resets if usage.json is ever deleted).
    const usageEl = document.getElementById('gemini-usage-count');
    if (usageEl) usageEl.textContent = `${data.monthly_call_count} made so far this month.`;
    updateOllamaGeminiCriticality();
  } catch (e) {
    el.textContent = 'ERROR: ' + e.message;
  }
}

// Every Gemini action below reports its result through the SAME h4 OK/
// NOK pill + field-ok/field-error glow every other field on this page
// already uses (setFieldStatus) -- per explicit direction 2026-08-16:
// "the status should always be in the ok nok pill, error is always on
// rollover of the pill, the cell should be color coordinated to the
// pill". No separate inline "FAILED <message>" line -- that duplicated
// exactly what the pill's own hover title= already communicates.
// `critical` defaults to the usual "Ollama covers it" amber logic, but
// Save/Test below override it to true (always red) -- per explicit
// direction 2026-08-16: "if the user adds a key and it isnt validated
// this should change to red since the user is intentionally trying to
// load it but its failing and is now an error". A key that was simply
// never entered is a normal optional state (amber); a key someone just
// actively tried to save/test and watched fail is a real, immediate
// error regardless of whether Ollama happens to be fine right now.
function setGeminiFieldStatus(ok, detail, critical) {
  setFieldStatus('gemini-h4-badge', 'gemini-key-input', ok, detail,
    critical !== undefined ? critical : !state.ollamaReachable);
}

async function toggleGeminiEnabled(enabled) {
  try {
    await api('POST', '/api/gemini/toggle', { enabled });
    loadGeminiKeyStatus();
  } catch (e) { setGeminiFieldStatus(false, e.message); }
}

async function saveGeminiKey() {
  const input = document.getElementById('gemini-key-input');
  const content = input.value.trim();
  if (!content) { setGeminiFieldStatus(false, 'Type or paste a key first.', true); return; }
  // Save now includes a real (free, unbilled) validation call server-
  // side -- see h_gemini_key_save's own docstring -- so this takes a
  // moment longer than a plain write.
  const h4Badge = document.getElementById('gemini-h4-badge');
  if (h4Badge) h4Badge.innerHTML = checkingPillHtml();
  try {
    await api('POST', '/api/gemini/key', { content });
    input.value = '';
    state.geminiEnabled = true;
    loadGeminiKeyStatus();
  } catch (e) { setGeminiFieldStatus(false, e.message, true); }
}

async function clearGeminiKey() {
  try {
    await api('POST', '/api/gemini/key/clear', {});
    state.geminiEnabled = false;
    loadGeminiKeyStatus();
  } catch (e) { setGeminiFieldStatus(false, e.message); }
}

// Lightweight connectivity/auth check -- lists visible models
// (list_image_models' same read-only, unbilled metadata call "Refresh
// models" already uses) rather than generating a real image, so
// testing a key costs nothing. Tests whatever's currently typed in the
// input if non-empty (so a key can be verified BEFORE saving it),
// otherwise the already-saved key. IMPORTANT caveat, surfaced directly
// in the result text below: this passing does NOT prove image
// generation itself will work -- listing models is free even without
// billing, but actually generating an image requires a billing account
// linked to the project: a fresh key/project with no billing linked
// lists models fine, but every actual generateContent call returns a
// hard 0-quota error.
async function testGeminiKey() {
  const input = document.getElementById('gemini-key-input');
  const content = input.value.trim();
  const h4Badge = document.getElementById('gemini-h4-badge');
  if (h4Badge) h4Badge.innerHTML = checkingPillHtml();
  try {
    const data = await api('POST', '/api/gemini/key/test', content ? { content } : {});
    setGeminiFieldStatus(true, `Key works. ${data.models.length} picture models can be used.`);
    const statusEl = document.getElementById('gemini-key-status');
    if (statusEl) statusEl.textContent = `Key works. Drawing pictures also needs billing turned on for the key's Google project.`;
  } catch (e) {
    // An explicit Test click that fails is a real, immediate error --
    // always red, same reasoning as saveGeminiKey's own catch.
    setGeminiFieldStatus(false, e.message, true);
  }
}

function updateSpecTrendUI() {
  const cb = document.getElementById('cfg-spec-trend-mode');
  const row = document.getElementById('cfg-spec-trend-excerpts-row');
  if (cb && row) row.style.display = cb.checked ? '' : 'none';
}

function updateCreativeBackendUI() {
  const sel = document.getElementById('cfg-creative-backend');
  if (!sel) return;
  const backend = sel.value;
  ['ollama', 'gemini'].forEach(b => {
    const el = document.getElementById(`creative-backend-${b}`);
    if (el) el.style.display = (b === backend) ? '' : 'none';
  });
  const note = document.getElementById('creative-backend-gemini-note');
  if (note) note.style.display = (backend === 'gemini') ? '' : 'none';
}

// Vision QC has its own independent backend picker but no dedicated
// key/model UI of its own -- picking Gemini just reuses whatever key
// Creative writing's own section already has saved (see
// dream_step._vision_query's own docstring), so this toggle only needs
// to show/hide the right sub-section, not refresh any model list itself
// -- the Gemini section's own single "Refresh models" button already
// populates every Gemini dropdown across all roles at once. Concept
// research has no backend/model UI of its own at all -- it always
// follows Creative model's own backend and model directly, since
// research feeds straight into writing and letting them diverge would
// just add a decision with no real payoff.
function updateVisionBackendUI() {
  const sel = document.getElementById('cfg-vision-backend');
  if (!sel) return;
  const backend = sel.value;
  ['ollama', 'gemini'].forEach(b => {
    const el = document.getElementById(`vision-backend-${b}`);
    if (el) el.style.display = (b === backend) ? '' : 'none';
  });
}

// ONE button in the Gemini section populates every Gemini model dropdown
// across all roles (Creative writing, Vision QC, Keyframe image
// generation -- Concept research reuses Creative writing's own model,
// see updateVisionBackendUI's comment) -- they all list from the SAME
// underlying API/key, just two different endpoints (image models vs.
// everything else), so this fires both once and fans the results out to
// every <select>, instead of a separate "Refresh models" click needed
// per section (four buttons for one shared key is real friction).
async function refreshAllGeminiModels() {
  const status = document.getElementById('gemini-models-status');
  if (status) status.textContent = 'checking...';
  const applyTo = (selectId, data) => {
    const sel = document.getElementById(selectId);
    if (!sel || !data || !data.ok) return;
    const current = sel.value;
    const match = findModelMatch(data.models, current);
    sel.innerHTML = data.models.map(m => `<option value="${esc(m)}" ${m === match ? 'selected' : ''}>${esc(m)}</option>`).join('');
    if (current && !match) {
      sel.insertAdjacentHTML('afterbegin', `<option value="${esc(current)}" selected>${esc(current)} (not found, kept)</option>`);
    }
  };
  try {
    const [imageData, textData] = await Promise.all([
      api('GET', '/api/gemini/models'),
      api('GET', '/api/gemini/text-models'),
    ]);
    applyTo('cfg-gemini-model', imageData);
    applyTo('cfg-gemini-text-model', textData);
    applyTo('cfg-gemini-vision-model', textData);
    // Either endpoint actually returning a real model list IS the proof
    // the key genuinely works (not just "something is saved") -- the
    // status must be based on the actual connection, not go green for a
    // fake/unusable key. image-models specifically needs billing linked
    // (see testGeminiKey's own docstring) so it can legitimately fail on
    // an otherwise-valid key -- text succeeding alone is still real
    // proof, and vice versa.
    applyGeminiVerifiedStatus(imageData.ok || textData.ok);
    if (!status) return;
    if (!imageData.ok && !textData.ok) {
      status.textContent = `Couldn't list the models: ${imageData.error || textData.error}`;
      return;
    }
    // The two calls can fail independently (e.g. the image endpoint
    // specifically needs billing linked -- see testGeminiKey's own
    // docstring), so silently only reporting the half that succeeded
    // would leave the Keyframe section's Image model dropdown stuck on
    // "(none set)" with no visible explanation why.
    const parts = [];
    if (imageData.ok) parts.push(`${imageData.models.length} picture models`);
    else parts.push(`no picture models (${imageData.error})`);
    if (textData.ok) parts.push(`${textData.models.length} others`);
    else parts.push(`no other models (${textData.error})`);
    status.textContent = `${parts.join(' and ')} to choose from.`;
  } catch (e) {
    applyGeminiVerifiedStatus(false);
    if (status) status.textContent = 'ERROR: ' + e.message;
  }
}

// The real "is Gemini actually usable right now" verdict -- separate
// from data.present/data.enabled (which only mean "saved" and "not
// paused"), set here from a genuine API call result, never from
// presence alone. Drives both the h4 badge and the key input field's
// glow, plus (via updateOllamaGeminiCriticality) whether Gemini counts
// as a working substitute for Ollama.
function applyGeminiVerifiedStatus(verified) {
  state.geminiVerified = verified;
  setInputFieldStatus('gemini-key-input', verified, !state.ollamaReachable);
  const h4Badge = document.getElementById('gemini-h4-badge');
  if (h4Badge) {
    state.geminiBadgeDetail = verified
      ? undefined
      : 'The last check failed. Tap Test to see why.';
    h4Badge.innerHTML = settingsPill(verified, state.geminiBadgeDetail, !state.ollamaReachable);
  }
  // loadGeminiKeyStatus sets this line to "...verifying..." while
  // refreshAllGeminiModels() is in flight, so it must be explicitly
  // replaced once verification finishes -- otherwise the pill/field
  // update correctly above but the text line stays stuck on
  // "verifying..." forever, looking hung even on a fully successful check.
  const statusEl = document.getElementById('gemini-key-status');
  if (statusEl && statusEl.textContent.includes('Checking it...')) {
    statusEl.textContent = verified ? 'Key saved and working.' : 'Key saved, but the last check failed.';
  }
  updateOllamaGeminiCriticality();
}

async function loadYoutubeClientSecretStatus() {
  const el = document.getElementById('yt-client-secret-status');
  if (!el) return;
  try {
    const data = await api('GET', '/api/youtube/client-secret-status');
    youtubeClientSecretPresent = data.present;
    state.stYoutubeLoaded = true;
    const h4Badge = document.getElementById('youtube-h4-badge');
    if (!data.present) {
      youtubeAutoTestResult = null;
      el.innerHTML = '';
      if (h4Badge) h4Badge.innerHTML = settingsPill(false,
        'No file saved. It is needed only to upload.', false);
      updateYoutubeSaveButtonState();
      // Field always matches its own pill, even the default/nothing-
      // saved state -- per explicit direction 2026-08-16.
      setInputFieldStatus('yt-client-secret-file', false, false);
      return;
    }
    // Undecryptable (e.g. right after copying this project to a new
    // machine -- see secret_store.decrypt_status) is a local, immediate
    // answer, worth surfacing before the live connection test below even
    // starts (that test would just fail on the same underlying cause,
    // slower and less clearly).
    if (data.decryptable === false) {
      youtubeAutoTestResult = null;
      el.innerHTML = `client_secret.json is saved but can't be read on this machine (${esc(data.reason || 'no reason given')}).`;
      if (h4Badge) h4Badge.innerHTML = settingsPill(false,
        `The saved file can't be read on this machine (${data.reason || 'no reason given'}). Choose it again.`, false);
      updateYoutubeSaveButtonState();
      setInputFieldStatus('yt-client-secret-file', false, false);
      return;
    }
    el.innerHTML = 'client_secret.json is saved. Checking it...';
    // Not marked OK yet -- present+decryptable only means "saved", not
    // "actually connects" (same reasoning as Gemini's own
    // applyGeminiVerifiedStatus). autoTestYoutubeConnection below is
    // what sets the real verdict once the live test actually resolves.
    if (h4Badge) h4Badge.innerHTML = checkingPillHtml();
    updateYoutubeSaveButtonState();
    await autoTestYoutubeConnection(el);
  } catch (e) {
    el.textContent = 'ERROR: ' + e.message;
  }
}

// Runs the same non-forcing check "Test connection" uses (cache first,
// no browser popup unless nothing valid exists anywhere yet -- and even
// then this auto-check never itself pops a browser; a job_id response
// here is just treated as "not verified", surfaced via the Reauthorize
// button rather than auto-opening a consent window a human didn't
// explicitly ask for). Called automatically whenever Settings or the
// Upload tab loads and a client_secret is present, per explicit
// requirement -- updates youtubeAutoTestResult and, if a status element
// is given, the ONE status pill for this whole section (single source
// of truth -- no separate result line alongside it).
async function autoTestYoutubeConnection(statusEl) {
  const h4Badge = document.getElementById('youtube-h4-badge');
  try {
    const data = await api('POST', '/api/youtube/client-secret/test', {});
    if (data.needs_sign_in) {
      if (statusEl) statusEl.textContent = 'File saved. Tap Sign in to finish.';
      showYoutubeNeedsSignIn();
      return;
    }
    state.stYoutubeSignIn = false;
    youtubeAutoTestResult = !!data.immediate && !!data.ok;
    if (statusEl) {
      // One pill for this whole section -- the h4 badge below -- not a
      // second one embedded in this text line too: every other Settings
      // section shows plain text here, e.g. Gemini's "a key is saved --
      // connected".
      statusEl.innerHTML = data.immediate
        ? (data.ok
            ? `client_secret.json is saved and works (channel ${esc(data.channel_title)}).`
            : `client_secret.json is saved, but the check failed: ${esc(data.error)}`)
        : 'client_secret.json is saved. Tap Sign in to finish.';
    }
    // The h4 badge follows this SAME real result, rather than a
    // premature green "saved" verdict set before this test even ran,
    // which would disagree with a FAILED result shown right below it.
    // "Not verified" is still a real NOK state (amber, not a confirmed
    // red failure) -- the field matches it exactly like every other
    // state, visible at all times.
    if (data.immediate) {
      if (h4Badge) h4Badge.innerHTML = settingsPill(data.ok,
        data.ok ? undefined : `The check failed: ${data.error}`, false);
      setInputFieldStatus('yt-client-secret-file', data.ok, false);
    } else {
      if (h4Badge) h4Badge.innerHTML = settingsPill(false, 'Not signed in yet. Tap Sign in.', false);
      setInputFieldStatus('yt-client-secret-file', false, false);
    }
  } catch (e) {
    youtubeAutoTestResult = false;
    if (statusEl) statusEl.textContent = 'ERROR: ' + e.message;
    if (h4Badge) h4Badge.innerHTML = settingsPill(false, e.message, false);
    setInputFieldStatus('yt-client-secret-file', false, false);
  }
  updateYoutubeSaveButtonState();
}

// One button, three states, purely derived from real checked state (not
// just "is something saved"): no client_secret saved -> Save; saved and
// the automatic test actually passed -> Test connection (quick re-check,
// reuses the cached/persisted session); saved but not currently passing
// (never verified, or verified and failing) -> Reauthorize (forces a
// fresh consent). Loading a new file always overrides to Save, even if
// a different client was already saved and working.
function showYoutubeNeedsSignIn() {
  youtubeAutoTestResult = null;
  state.stYoutubeLoaded = state.stYoutubeSignIn = true;
  const h4Badge = document.getElementById('youtube-h4-badge');
  if (h4Badge) h4Badge.innerHTML = settingsPill(false, undefined, false);
  setInputFieldStatus('yt-client-secret-file', false, false);
  updateYoutubeSaveButtonState();
}

function updateYoutubeSaveButtonState() {
  const btn = document.getElementById('yt-client-secret-save-btn');
  if (!btn) return;
  // Save is shown only with a file chosen and not saved yet.
  // While Google's own button is there, a second one would only confuse.
  btn.hidden = !pendingClientSecretContent
    && (!youtubeClientSecretPresent || !!document.querySelector('#yt-client-secret-status .pb-oauth'));
  if (pendingClientSecretContent || !youtubeClientSecretPresent) {
    btn.textContent = 'Save';
    btn.onclick = saveYoutubeClientSecret;
  } else if (youtubeAutoTestResult === true) {
    btn.textContent = 'Test';
    btn.onclick = testYoutubeConnection;
  } else {
    btn.textContent = 'Sign in';
    btn.onclick = () => startYoutubeReauthorize(false);
  }
}

function loadYoutubeClientSecretFile(input) {
  const file = input.files && input.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    pendingClientSecretContent = reader.result;
    document.getElementById('yt-client-secret-loaded').textContent =
      `${file.name} chosen. Tap Save to keep it.`;
    input.value = ''; // don't keep the file selection lingering in the picker
    updateYoutubeSaveButtonState();
  };
  reader.onerror = () => alert('Could not read that file: ' + reader.error);
  reader.readAsText(file);
}

// Every function below updates ONE pill -- #yt-client-secret-status in
// Settings, and (when present) #yt-upload-client-status on the Upload
// tab, kept in sync with it -- never a separate result line alongside.
function _youtubeStatusEls() {
  return [document.getElementById('yt-client-secret-status'), document.getElementById('yt-upload-client-status')]
    .filter(Boolean);
}
function setYoutubeStatus(html) {
  _youtubeStatusEls().forEach(el => { el.innerHTML = html; });
}

async function saveYoutubeClientSecret() {
  const content = (pendingClientSecretContent || '').trim();
  if (!content) { alert('Choose the client_secret.json file first.'); return; }
  setYoutubeStatus('Saving...');
  try {
    await api('POST', '/api/youtube/client-secret', { content, origin: location.origin });
    pendingClientSecretContent = null;
    document.getElementById('yt-client-secret-loaded').textContent = '';
    // Straight to the sign-in. The check that runs when Settings opens was
    // started here too, and reported "failed" over the sign-in link because
    // nobody had signed in yet.
    youtubeClientSecretPresent = true;
    showYoutubeNeedsSignIn();
    setYoutubeStatus('File saved. Getting the Google sign-in…');
    startYoutubeReauthorize(true);
  } catch (e) {
    setYoutubeStatus(`ERROR: ${esc(e.message)}`);
    // An explicit Save click that fails is a real, immediate error --
    // always red, same reasoning as Gemini's saveGeminiKey/testGeminiKey
    // (2026-08-16: "the user is intentionally trying to load it but its
    // failing and is now an error").
    const h4Badge = document.getElementById('youtube-h4-badge');
    if (h4Badge) h4Badge.innerHTML = settingsPill(false, e.message, true);
    setInputFieldStatus('yt-client-secret-file', false, true);
  }
}

async function clearYoutubeClientSecret() {
  if (!await confirmModal('Remove the saved client_secret.json? Every project then has to sign in to YouTube again before its next upload.', 'Remove')) return;
  try {
    await api('POST', '/api/youtube/client-secret/clear', {});
    // A stale "Loaded x.json -- click Save..." message would survive a
    // Remove click otherwise -- clear the pending upload too, since it
    // no longer describes anything actually true.
    pendingClientSecretContent = null;
    const loadedEl = document.getElementById('yt-client-secret-loaded');
    if (loadedEl) loadedEl.textContent = '';
    loadYoutubeClientSecretStatus();
  } catch (e) { alert(e.message); }
}

// Always forces a fresh browser consent (the Save/Reauthorize button's
// action) -- unlike testYoutubeConnection() below, which reuses a
// cached session when one exists. Runs as a background job (like the
// ComfyUI/model-download jobs) since the request would otherwise hang
// until the "Allow" click happens.
async function startYoutubeReauthorize(afterSave) {
  try {
    const data = await api('POST', '/api/youtube/client-secret/test', { force: true, origin: location.origin });
    // force:true always returns a job_id (never an immediate cached
    // result) -- see h_youtube_client_secret_test()'s docstring.
    pollYoutubeClientSecretTest(data.job_id, afterSave);
  } catch (e) {
    setYoutubeStatus(`ERROR: ${esc(e.message)}`);
  }
}

// auth_returns: Google comes back to this tool by itself, and the job then
// ends. Otherwise the address it ended on has to be pasted.
function googleSignInHtml(job, jobId, channel) {
  const go = `<a class="pb-oauth-go" href="${esc(job.auth_url)}" target="_blank" rel="noopener">Sign in with Google</a>`;
  const open = `It opens in a new tab. ${channel ? `Choose <b>${esc(channel)}</b> and allow` : 'Allow'} access.`;
  if (job.auth_returns) return `<div class="pb-oauth">${go}<p class="cp-help">${open} This page then updates by itself.</p></div>`;
  return `<div class="pb-oauth">${go}
        <p class="cp-help">${open} The page it ends on won't load: copy its address and paste it here.</p>
        <input type="text" class="yt-oauth-paste-input" placeholder="The address it ended on" autocapitalize="off" spellcheck="false">
        <button type="button" onclick="submitYoutubeOauthCode(this, '${jobId}')">Connect</button>
        <span class="yt-oauth-paste-result"></span></div>`;
}

// Shared by both YouTube auth jobs (client-secret test/reauthorize and
// project-channel connect) -- once job.auth_url appears, renders a link
// + paste-back input ONCE (guarded by the .yt-oauth-paste-input check)
// so repeat polls don't wipe out whatever the human has already typed.
// btn.previousElementSibling/nextElementSibling (not a global id lookup)
// is what lets this work correctly even though setYoutubeStatus can
// write the identical HTML into two separate DOM elements at once
// (Settings' pill and the Upload tab's pill) -- a plain id would collide
// between them and getElementById would always resolve to the same one
// regardless of which is actually visible.
async function submitYoutubeOauthCode(btn, jobId) {
  const input = btn.previousElementSibling;
  const resultEl = btn.nextElementSibling;
  if (!input || !input.value || !input.value.trim()) return;
  btn.disabled = true;
  try {
    await api('POST', '/api/youtube/oauth/submit', { redirected_url: input.value.trim() });
    if (resultEl) resultEl.textContent = ' submitted -- verifying...';
    input.disabled = true;
  } catch (e) {
    btn.disabled = false;
    if (resultEl) resultEl.textContent = ' ERROR: ' + e.message;
  }
}

async function pollYoutubeClientSecretTest(jobId, afterSave) {
  if (!_youtubeStatusEls().length) return; // settings/upload tab closed
  try {
    const job = await api('GET', `/api/job/${jobId}`);
    if (job.status === 'done') {
      const channelLine = job.log.split('\n').find(l => l.startsWith('Connected as channel:')) || 'Connected.';
      // A successful Reauthorize (or Test connection's fallback) just
      // produced a real working session -- this is now THE status, not
      // a separate "result" alongside whatever the pill said before.
      youtubeAutoTestResult = true;
      state.stYoutubeSignIn = false;
      setYoutubeStatus(`${esc(channelLine.replace('Connected as channel:', 'The file works. Signed in as'))}. To move a project to this file, open Publish in it and tap Reconnect.`);
      const h4Badge = document.getElementById('youtube-h4-badge');
      if (h4Badge) h4Badge.innerHTML = settingsPill(true, undefined, false);
      setInputFieldStatus('yt-client-secret-file', true, false);
      updateYoutubeSaveButtonState();
      return;
    }
    if (job.status === 'failed') {
      youtubeAutoTestResult = false;
      state.stYoutubeSignIn = false;
      setYoutubeStatus(`ERROR: ${esc(job.error || 'unknown error')}`);
      const h4Badge = document.getElementById('youtube-h4-badge');
      if (h4Badge) h4Badge.innerHTML = settingsPill(false, job.error || 'unknown error', true);
      setInputFieldStatus('yt-client-secret-file', false, true);
      updateYoutubeSaveButtonState();
      return;
    }
    // job.auth_url is set by the job as soon as it builds the consent
    // URL (see _authorize_and_test_job) -- a real link the human opens
    // THEMSELVES in their own browser; nothing here ever tries to
    // auto-launch a browser server-side (that's exactly what fails on a
    // headless machine). After clicking Allow there, Google redirects to
    // a page that fails to load -- the human pastes that page's address
    // bar URL into the input this renders, which is what actually
    // delivers the code back to this job (see h_youtube_oauth_submit).
    if (job.auth_url && !_youtubeStatusEls().some(el => el.querySelector('.pb-oauth'))) {
      setYoutubeStatus(googleSignInHtml(job, jobId));
      updateYoutubeSaveButtonState();
    } else if (!job.auth_url) {
      setYoutubeStatus('Getting the Google sign-in…');
    }
    setTimeout(() => pollYoutubeClientSecretTest(jobId, afterSave), 1500);
  } catch (e) {
    setYoutubeStatus(`ERROR: ${esc(e.message)}`);
  }
}

// The "Test connection" button's action -- a quick pass/fail popup for
// the fast (cached) path. Reuses the cached session from the last Save/
// Reauthorize (no browser popup) when one exists; only falls back to a
// fresh consent flow when there's nothing cached yet to reuse -- routed
// through the SAME inline poller Reauthorize uses (pollYoutubeClient
// SecretTest) rather than a separate alert-only poller, so it gets the
// same "click here to authorize manually" link if the browser doesn't
// open on its own (an alert() can't contain a clickable link).
async function testYoutubeConnection() {
  try {
    const data = await api('POST', '/api/youtube/client-secret/test', {});
    if (data.immediate) {
      alert(data.ok ? `Success -- connected as channel: ${data.channel_title}` : `Failed: ${data.error}`);
      return;
    }
    pollYoutubeClientSecretTest(data.job_id, false);
  } catch (e) {
    alert('Failed: ' + e.message);
  }
}

// The /api/dependencies data, surfaced right at the section it's actually
// about: one at-a-glance pill in the section's own title (badgeElId),
// and the field itself "glows" its status color (fieldElId) -- instead
// of a separate always-visible status line that either gets cut off or
// (if left to wrap) pushes everything below it down. Full detail lives
// in both elements' hover title=.
function setFieldStatus(badgeElId, fieldElId, found, detail, critical) {
  const badgeEl = document.getElementById(badgeElId);
  if (badgeEl) badgeEl.innerHTML = settingsPill(found, detail, critical);
  const fieldEl = document.getElementById(fieldElId);
  if (fieldEl) {
    fieldEl.classList.remove('field-ok', 'field-error', 'field-warn');
    // Matches settingsPill's own red-vs-amber split exactly -- a
    // non-critical NOK (critical === false) is badge-warn (amber), so
    // the field glows the same amber, never a red that disagrees with
    // its own pill right next to it.
    fieldEl.classList.add(found ? 'field-ok' : (critical === false ? 'field-warn' : 'field-error'));
  }
}

// Same field-ok/field-error/field-warn glow as setFieldStatus, extended
// to Gemini's key input and YouTube's client_secret file input -- per
// explicit direction 2026-08-16: "lets add the cell color to gemini and
// youtube also" / "the cell should be color coordinated to the pill".
// ok=null clears all three classes (a genuinely neutral state -- nothing
// saved yet, or a real check hasn't run/resolved either way -- must not
// falsely glow red, e.g. an empty key field before anything's ever been
// saved). `critical` (default true) picks field-error (red) vs
// field-warn (amber) on ok===false, matching whatever the sibling pill
// itself is showing -- never disagree with it.
function setInputFieldStatus(elId, ok, critical) {
  const el = document.getElementById(elId);
  if (!el) return;
  el.classList.remove('field-ok', 'field-error', 'field-warn');
  if (ok === true) el.classList.add('field-ok');
  else if (ok === false) el.classList.add(critical === false ? 'field-warn' : 'field-error');
}

// A plain Download link/button for whichever service isn't reachable --
// this lives in Settings (not the dependency-check popup) so the option
// to fix an unreachable service by installing it doesn't vanish
// entirely.
function downloadWrapHtml(r) {
  if (!r || !r.install_url) return '';
  // A link that looks like a button: a <button> inside an <a> is not valid
  // and some phones open neither.
  const name = r.service_key === 'comfyui' ? 'ComfyUI' : r.service_key === 'ollama' ? 'Ollama' : r.name;
  return `<div class="st-buttons"><a class="st-file-btn" href="${esc(r.install_url)}" target="_blank" rel="noopener">Not installed? Download ${esc(name)}</a></div>`;
}

// Ollama and Gemini are substitutes for each other (Creative writing,
// Vision QC, and Concept research can each run on either) -- per
// explicit direction 2026-08-16: "these can be either one or the other
// or both... make one optional but one critical" means the PAIR is
// critical (at least one must actually work), not either one
// individually. Neither service's own badge should read as a hard
// failure while the other one is fine. ComfyUI has no substitute, so it
// stays unconditionally critical on its own.
function updateOllamaGeminiCriticality() {
  const ollamaOk = !!state.ollamaReachable;
  // state.geminiVerified (a real API call actually succeeded), not
  // state.geminiEnabled (only means "saved and not paused") -- per
  // explicit direction 2026-08-16: a fake/broken key must never count
  // as a working substitute for Ollama just because it's "enabled".
  const geminiOk = !!state.geminiVerified;
  const ollamaBadge = document.getElementById('ollama-h4-badge');
  if (ollamaBadge && !ollamaOk && state.ollamaNote !== undefined) {
    ollamaBadge.innerHTML = settingsPill(false, state.ollamaNote, !geminiOk);
    // The field's own color must be re-synced too -- this function can
    // change the badge's red-vs-amber criticality (e.g. Gemini just
    // became verified, so Ollama's own NOK just turned from critical
    // red to substitutable amber) well after checkOllamaStatus first
    // set the field, and the two must never drift apart.
    setInputFieldStatus('cfg-ollama-url', false, !geminiOk);
  }
  const geminiBadge = document.getElementById('gemini-h4-badge');
  if (geminiBadge && !geminiOk && state.geminiBadgeDetail !== undefined) {
    geminiBadge.innerHTML = settingsPill(false, state.geminiBadgeDetail, !ollamaOk);
    setInputFieldStatus('gemini-key-input', false, !ollamaOk);
  }
}

// Ollama and ComfyUI each check independently (separate /api/dependencies
// ?service=... calls, see ds.check_dependencies' own services param), so
// editing/refreshing just one URL doesn't re-probe BOTH services and
// re-run ComfyUI's own (much heavier) model-file check when only
// Ollama's URL changed.
async function checkOllamaStatus() {
  const badge = document.getElementById('ollama-h4-badge');
  const countdownId = badge ? startCheckingCountdown(badge, 6) : null;
  try {
    const [data] = await Promise.all([api('GET', '/api/dependencies?service=ollama'), fetchGeminiEnabledStatus()]);
    if (countdownId) clearInterval(countdownId);
    const ollama = data.results.find(r => r.name === 'Ollama service');
    if (ollama) {
      state.ollamaReachable = ollama.found;
      state.ollamaNote = ollama.note;
      setFieldStatus('ollama-h4-badge', 'cfg-ollama-url', ollama.found,
        ollama.found ? 'Answering.' : ollama.note,
        !state.geminiVerified);
      const wrap = document.getElementById('ollama-download-wrap');
      if (wrap) wrap.innerHTML = ollama.found ? '' : downloadWrapHtml(ollama);
      // Auto-populate the model dropdowns the moment Ollama is confirmed
      // reachable -- per explicit direction 2026-08-16: "when ai
      // endpoints are loaded the model refresh should be done
      // automatically", same as Gemini's own key-status check already
      // does (see loadGeminiKeyStatus's refreshAllGeminiModels() call).
      if (ollama.found) refreshOllamaModels();
    }
    updateOllamaGeminiCriticality();
  } catch (e) {
    if (countdownId) clearInterval(countdownId);
    // Into the pill, so the row says the check failed instead of
    // "Checking..." for ever.
    if (badge) badge.innerHTML = settingsPill(false, `The check failed: ${e.message}`);
  }
}

async function checkComfyuiStatus() {
  const badge = document.getElementById('comfyui-h4-badge');
  const countdownId = badge ? startCheckingCountdown(badge, 6) : null;
  try {
    const data = await api('GET', '/api/dependencies?service=comfyui');
    if (countdownId) clearInterval(countdownId);
    const comfyuiSvc = data.results.find(r => r.name === 'ComfyUI service');
    if (comfyuiSvc) {
      setFieldStatus('comfyui-h4-badge', 'cfg-comfyui-url', comfyuiSvc.found,
        comfyuiSvc.found ? 'Answering.' : comfyuiSvc.note);
      const wrap = document.getElementById('comfyui-download-wrap');
      if (wrap) wrap.innerHTML = comfyuiSvc.found ? '' : downloadWrapHtml(comfyuiSvc);
    }
    if (comfyuiSvc && comfyuiSvc.found) {
      loadModelsStatus();
    } else {
      // Model presence comes entirely from ComfyUI's own live
      // /object_info API -- there's nothing meaningful to check (or
      // show a stale/misleading result for) until it's actually
      // reachable, so this skips the call rather than firing one that
      // can only fail.
      const el = document.getElementById('cfg-models-status');
      if (el) el.innerHTML = '<span class="muted">Model files are checked once ComfyUI answers.</span>';
    }
  } catch (e) {
    if (countdownId) clearInterval(countdownId);
    if (badge) badge.innerHTML = settingsPill(false, `The check failed: ${e.message}`);
  }
}

// Settings-open entry point -- both services, run concurrently (each
// still its own independent request/countdown/DOM update, just fired
// together here rather than sharing one combined call).
function loadInlineDepsStatus() {
  checkOllamaStatus();
  checkComfyuiStatus();
}

// Separate from loadInlineDepsStatus's /api/dependencies pass (which only
// reports a found/missing summary count for the "ComfyUI models" badge) --
// this hits /api/models-missing for the actual per-file list, needed here
// to size the "Download missing models" button's own status text.
async function loadModelsStatus(force) {
  const el = document.getElementById('cfg-models-status');
  if (!el) return;
  // Button THEN status text, same order and wording verb as Ollama's own
  // "Refresh models" row -- one consistent convention for every such
  // row in the form.
  const recheckBtn = '<button type="button" onclick="loadModelsStatus(true)">Check files again</button>';
  if (force) el.innerHTML = `<div class="row">${recheckBtn}${checkingPillHtml()}</div>`;
  try {
    const data = await api('GET', `/api/models-missing${force ? '?force=1' : ''}`);
    state.stModelFiles = data.reason ? null : { total: data.total, missing: data.missing.length };
    // Model-file completeness now always comes from ComfyUI's own live
    // API (comfyui_url), local or remote -- no more "set a local path
    // first" gate, since the check itself never needed one (per
    // explicit direction 2026-08-15).
    //
    // data.reason set is a hard error (e.g. genuinely can't reach
    // ComfyUI at all, local or remote) -- there is no trustworthy
    // cached result to fall back on, so this renders distinctly RED
    // with the concrete reason instead of the softer "showing last
    // confirmed result" framing below, which would wrongly imply the
    // cached "0 missing" is still probably fine.
    if (data.reason) {
      el.innerHTML = `<div class="row">${recheckBtn}<span class="muted">${esc(data.reason)}</span></div>`;
      return;
    }
    // stale=True (no reason set) means the last rebuild attempt couldn't
    // reach ComfyUI at all -- this is the LAST successfully-confirmed
    // result, not a fresh one. Shown plainly with its own age and a
    // Retry action rather than silently presented as current -- a human
    // decides whether to trust it, not the code.
    const staleNote = data.stale ? `<div class="my-3 muted">
      ComfyUI didn't answer, so this is the last result
      ${data.checked_at ? `from ${new Date(data.checked_at * 1000).toLocaleString()}` : '(there is none yet)'}.
      <button type="button" onclick="loadModelsStatus(true)">Try again</button></div>` : '';
    if (!data.missing.length) {
      // stale here means "cached 0-missing, but couldn't reconfirm right
      // now" -- an unverifiable claim, must not render as a confident
      // green badge.
      el.innerHTML = `<div class="row">${recheckBtn}<span class="muted">All ${data.total} model files are there.</span></div>${staleNote}`;
      return;
    }
    const totalGb = data.missing.reduce((sum, m) => sum + (m.size_gb || 0), 0);
    // No local-path-based auto-download of any kind (removed 2026-08-16,
    // per explicit direction: "all checks should be done via api... we
    // also need the download buttons") -- every missing file gets a real
    // Download link (known source) or a Search link (unknown source),
    // same "open the browser, place it yourself" pattern as Ollama/
    // ComfyUI's own Download buttons above, instead of trying to write
    // to a local folder this process may not actually be able to see.
    const list = data.missing.map(m => `<li>${esc(m.filename)} <span class="muted">(models/${esc(m.target_dir || '?')}/${m.size_gb ? `, ~${m.size_gb} GB` : ''})</span>
      ${m.direct_url ? `<a href="${esc(m.direct_url)}" target="_blank" rel="noopener"><button type="button">Download</button></a>`
        : (m.search_url ? `<a href="${esc(m.search_url)}" target="_blank" rel="noopener"><button type="button">Search HuggingFace</button></a>` : '')}
      </li>`).join('');
    el.innerHTML = `<div class="row">${recheckBtn}` +
      `<span class="muted">${data.missing.length} of ${data.total} model files are missing` +
      (totalGb ? ` (about ${totalGb.toFixed(1)} GB)` : '') +
      `.</span></div>${staleNote}
      <ul style="margin:0.4rem 0 0; padding-left:1.2rem">${list}</ul>
      <div class="mt-3 muted">Check that each download is the right file before you put it in the
        folder shown, on the machine that runs ComfyUI.</div>`;
  } catch (e) {
    el.innerHTML = `<pre>ERROR: ${e.message}</pre>`;
  }
}

// Settings (v1.14.0): one row per setting, in four groups, each row saying
// what it is set to and whether it works. Tapping a row opens it and
// closes the one open before, so the whole page fits about one phone
// screen when closed. The ids and handlers inside are the ones the checks
// above always filled in; their OK/NOK pills (the *-h4-badge spans) are
// kept, hidden, and stSync reads them to write each row's line.
const ST_TIPS = {
  comfyui: 'Where ComfyUI runs. It draws the pictures and renders the videos.',
  ollama: 'Where Ollama runs. It runs AI models on your own machine, for free.',
  gemini: "Google's online AI, billed per call. Off: nothing goes to Gemini and the key stays saved.",
  limit: 'Stops Gemini pictures for the rest of the month at this number. Pictures are then drawn locally.',
  youtube: 'The file from Google that lets this tool upload. Each project then signs in to its own channel on Publish.',
  writing: 'Writes ideas, titles, scripts and prompts, and answers in Chat. Chat can use another model there.',
  trend: "Ideas and scripts borrow style from the channel's best titles and tags. The idea itself stays as it is.",
  excerpts: "Also reads those videos' scripts, when they're still on disk.",
  vision: "Looks at each video's pictures before it is rendered.",
  pictures: "Draws the pictures a video starts from. One picture can be drawn by the other: pick it next to Generate now.",
};
const ST_THEMES = [['ocean', 'Ocean', '#2f6db5'], ['forest', 'Forest', '#2f9e59'], ['sunset', 'Sunset', '#e2703a'],
                   ['grape', 'Grape', '#8a4fe2'], ['rose', 'Rose', '#e2437a'], ['slate', 'Slate', '#546e7a']];
const ST_NAMES = { comfyui: 'ComfyUI', ollama: 'Ollama', gemini: 'Gemini', youtube: 'YouTube app file' };

function stQ(key, label) {
  return `<button type="button" class="cp-q" data-st="tip" aria-expanded="false" aria-controls="st-tip-${key}" aria-label="What ${esc(label)} is for"><span aria-hidden="true">?</span></button>`;
}
function stTip(key) { return `<p class="cp-tip" id="st-tip-${key}" hidden>${esc(ST_TIPS[key])}</p>`; }
function stLabel(forId, text, tip) {
  return `<div class="cp-label-row"><label class="cp-label" for="${forId}">${text}</label>${tip ? stQ(tip, text) : ''}</div>${tip ? stTip(tip) : ''}`;
}
function stSwitch(id, label, checked, onchange, tip, extra = '') {
  return `<div class="st-switch-row"${extra}><label class="cp-label" for="${id}">${label}</label>${tip ? stQ(tip, label) : ''}
    <input type="checkbox" role="switch" class="pb-switch" id="${id}" ${checked ? 'checked' : ''} onchange="${onchange}"></div>${tip ? stTip(tip) : ''}`;
}
// Two choices as two buttons, for a phone: the <select> stays (hidden) as
// the value the checks and autosave already read, and stSyncSegments keeps
// the buttons in step with it, including a Gemini choice hidden until a
// key works.
const ST_SERVICES = { ollama: 'Ollama · free', gemini: 'Gemini · billed', all_local: 'ComfyUI · free', all_gemini: 'Gemini · billed', same: 'Same as writing', off: 'Off' };
function stSeg(selectId, labelId, values = ['ollama', 'gemini']) {
  return `<div class="st-seg" role="group" aria-labelledby="${labelId}" data-st-seg="${selectId}">
    ${values.map(v => `<button type="button" data-st-val="${v}" aria-pressed="false">${ST_SERVICES[v]}</button>`).join('')}</div>`;
}
function stRow(key, name, body, dot) {
  return `<details class="st-row${dot ? ' st-has-dot' : ''}" id="st-row-${key}" data-st-row="${key}">
    <summary><span class="st-row-main"><span class="st-row-name">${name}</span>
      <span class="st-row-sum">${dot ? '<span class="st-dot" aria-hidden="true"></span>' : ''}<span id="st-sum-${key}">&nbsp;</span></span></span>
      <svg class="st-chev" aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 6l4 4 4-4"/></svg></summary>
    <div class="st-row-body">${body}</div></details>`;
}
function stHelpLink(anchor, text) {
  return `<a href="/help#${anchor}" class="st-help-link" data-st-help="${anchor}">Help: ${text}</a>`;
}

function settingsFormHtml(config) {
  const modelOption = (id, current, cfgKey) =>
    `<select id="${id}"${cfgKey ? ` onchange="autoSaveField(this,'${cfgKey}')"` : ''}>${current ? `<option value="${esc(current)}" selected>${esc(current)}</option>` : '<option value="">(none set)</option>'}</select>`;
  const backendSelect = (id, value, onchange, options = [['ollama', 'Ollama'], ['gemini', 'Gemini']]) => `<select id="${id}" hidden onchange="${onchange}">
      ${options.map(([v, label], i) => `<option value="${v}" ${v === value || (!i && !options.some(o => o[0] === value)) ? 'selected' : ''}>${label}</option>`).join('')}</select>`;
  const theme = localStorage.getItem('theme') || 'ocean';
  const button = (label, onclick, extra = '') => `<button type="button" onclick="${onclick}"${extra}>${label}</button>`;
  return `
    <section class="st-status" id="st-status" data-state="checking" aria-live="polite">
      <span class="st-dot" aria-hidden="true"></span>
      <span class="st-status-text"><b id="st-status-title">Checking connections...</b><span id="st-status-line"></span></span>
      ${button('Check again', 'stCheckAll()')}
    </section>

    <section class="cp-card st-group" aria-labelledby="st-g-conn">
      <h3 class="cp-h" id="st-g-conn">Connections</h3>
      ${stRow('comfyui', 'ComfyUI', `<span id="comfyui-h4-badge" hidden></span>
        ${stLabel('cfg-comfyui-url', 'Address', 'comfyui')}
        <div class="st-inline"><input id="cfg-comfyui-url" inputmode="url" autocomplete="off" value="${esc(config.comfyui_url)}" onchange="autoSaveField(this,'comfyui_url')">${button('Check', 'checkComfyuiStatus()')}</div>
        <p class="st-detail" id="st-detail-comfyui" hidden></p>
        <div id="comfyui-download-wrap"></div>
        <div id="cfg-models-status" class="st-files"></div>
        <p class="cp-help">An address outside your network gets your prompts and pictures.</p>
        ${stHelpLink('setup-comfyui', 'connect ComfyUI')}`, true)}
      ${stRow('ollama', 'Ollama', `<span id="ollama-h4-badge" hidden></span>
        ${stLabel('cfg-ollama-url', 'Address', 'ollama')}
        <div class="st-inline"><input id="cfg-ollama-url" inputmode="url" autocomplete="off" value="${esc(config.ollama_url)}" onchange="autoSaveField(this,'ollama_url')">${button('Check', 'checkOllamaStatus()')}</div>
        <p class="st-detail" id="st-detail-ollama" hidden></p>
        <div id="ollama-download-wrap"></div>
        <p id="settings-models-status" class="cp-help"></p>
        <p class="cp-help">An address outside your network gets your prompts and pictures.</p>`, true)}
      ${stRow('gemini', 'Gemini', `<span id="gemini-h4-badge" hidden></span>
        ${stSwitch('st-gemini-on', 'Use Gemini', true, 'toggleGeminiEnabled(this.checked)', 'gemini', ' id="st-gemini-on-row" hidden')}
        <p id="gemini-key-status" class="st-line">Checking...</p>
        <p class="st-detail" id="st-detail-gemini" hidden></p>
        <div id="gemini-key-input-section" class="cp-field">
          <label class="cp-label" for="gemini-key-input">API key</label>
          <input type="password" id="gemini-key-input" placeholder="AIza..." autocomplete="off"></div>
        <div class="st-buttons">
          ${button('Save key', 'saveGeminiKey()', ' id="gemini-key-save-btn" class="btn-primary"')}
          ${button('Test', 'testGeminiKey()')}
          ${button('Replace key', 'stReplaceGeminiKey()', ' id="gemini-key-replace-btn"')}
          ${button('Remove', 'clearGeminiKey()', ' id="gemini-key-remove-btn" class="st-danger"')}
        </div>
        <p id="gemini-models-status" class="cp-help"></p>
        ${stSwitch('cfg-gemini-pay-guard-enabled', 'Spend limit', config.gemini_pay_guard_enabled, "autoSaveField(this,'gemini_pay_guard_enabled','checkbox')", 'limit')}
        <div class="st-inline-num"><input type="number" id="cfg-gemini-pay-guard-limit" min="1" aria-label="Gemini pictures a month" value="${esc(config.gemini_pay_guard_monthly_limit)}" onchange="autoSaveField(this,'gemini_pay_guard_monthly_limit','int')"><span>pictures a month</span></div>
        <p id="gemini-usage-count" class="cp-help"></p>
        ${stHelpLink('setup-gemini', 'get a Gemini key')}`, true)}
      ${stRow('youtube', 'YouTube app file', `<span id="youtube-h4-badge" hidden></span>
        <div class="cp-label-row"><p id="yt-client-secret-status" class="st-line">Checking...</p>${stQ('youtube', 'the YouTube app file')}</div>${stTip('youtube')}
        <p class="st-detail" id="st-detail-youtube" hidden></p>
        <div class="st-buttons">
          <label class="st-file-btn"><span id="st-yt-file-label">Choose the file</span><input type="file" id="yt-client-secret-file" accept=".json,application/json" onchange="loadYoutubeClientSecretFile(this)"></label>
          ${button('Save', 'saveYoutubeClientSecret()', ' id="yt-client-secret-save-btn"')}
          ${button('Remove', 'clearYoutubeClientSecret()', ' id="yt-client-secret-remove-btn" class="st-danger"')}
        </div>
        <p id="yt-client-secret-loaded" class="cp-help"></p>
        ${/^(localhost|127\.0\.0\.1)$/.test(location.hostname) ? '' : `<p class="cp-help">With a "Web application" file, Google comes back here by itself. Give it this address: <code class="st-address">${esc(location.origin)}/youtube-sign-in</code></p>`}
        ${stHelpLink('setup-youtube', 'get the file from Google')}`, true)}
    </section>

    <section class="cp-card st-group" aria-labelledby="st-g-ai">
      <h3 class="cp-h" id="st-g-ai">AI services</h3>
      ${stRow('writing', 'Write with', `
        <div class="cp-label-row"><span class="cp-label" id="st-l-writing">Written by</span>${stQ('writing', 'Write with')}</div>${stTip('writing')}
        ${backendSelect('cfg-creative-backend', config.creative_backend, "updateCreativeBackendUI(); autoSaveField(this,'creative_backend')")}
        ${stSeg('cfg-creative-backend', 'st-l-writing')}
        <div id="creative-backend-ollama" class="cp-field"><label class="cp-label" for="cfg-creative-model">Model</label>${modelOption('cfg-creative-model', config.creative_model, 'creative_model')}</div>
        <div id="creative-backend-gemini" class="cp-field" style="display:none"><label class="cp-label" for="cfg-gemini-text-model">Model</label>${modelOption('cfg-gemini-text-model', config.gemini_text_model, 'gemini_text_model')}</div>
        <div class="cp-label-row"><span class="cp-label" id="st-l-vision">Pictures checked by</span>${stQ('vision', 'Pictures checked by')}</div>${stTip('vision')}
        ${backendSelect('cfg-vision-backend', config.vision_backend, "updateVisionBackendUI(); autoSaveField(this,'vision_backend')", [['same', 'Same'], ['ollama', 'Ollama'], ['gemini', 'Gemini']])}
        ${stSeg('cfg-vision-backend', 'st-l-vision', ['same', 'ollama', 'gemini'])}
        <div id="vision-backend-ollama" class="cp-field"><label class="cp-label" for="cfg-vision-model">Model</label>${modelOption('cfg-vision-model', config.vision_model, 'vision_model')}</div>
        <div id="vision-backend-gemini" class="cp-field" style="display:none"><label class="cp-label" for="cfg-gemini-vision-model">Model</label>${modelOption('cfg-gemini-vision-model', config.gemini_vision_model, 'gemini_vision_model')}</div>
        <p class="cp-help">Pick a model that can see pictures.</p>
        ${stSwitch('cfg-spec-trend-mode', 'Learn from top videos', config.spec_trend_mode_enabled, "autoSaveField(this,'spec_trend_mode_enabled','checkbox'); updateSpecTrendUI();", 'trend')}
        <div id="cfg-spec-trend-excerpts-row" class="st-sub"${config.spec_trend_mode_enabled ? '' : ' style="display:none"'}>
          ${stSwitch('cfg-spec-trend-excerpts', 'Include their scripts', config.spec_trend_include_script_excerpts, "autoSaveField(this,'spec_trend_include_script_excerpts','checkbox')", 'excerpts')}</div>`, true)}
      ${stRow('pictures', 'Draw with', `
        <div class="cp-label-row"><span class="cp-label" id="st-l-pictures">Drawn by</span>${stQ('pictures', 'Draw with')}</div>${stTip('pictures')}
        ${backendSelect('cfg-kf-backend', config.kf_backend, "updateGeminiOptionsVisibility(); autoSaveField(this,'kf_backend')", [['all_local', 'ComfyUI'], ['all_gemini', 'Gemini']])}
        ${stSeg('cfg-kf-backend', 'st-l-pictures', ['all_local', 'all_gemini'])}
        <div id="kf-gemini-model-wrap" class="cp-field" style="display:none"><label class="cp-label" for="cfg-gemini-model">Model</label>${modelOption('cfg-gemini-model', config.gemini_model, 'gemini_model')}</div>`, true)}
      ${stRow('workflows', 'Render with', `
        <div id="workflow-files-section">loading...</div>`, true)}
    </section>

    <section class="cp-card st-group" aria-labelledby="st-g-vid">
      <h3 class="cp-h" id="st-g-vid">Videos</h3>
      ${stRow('reserve', 'Previous renders kept', `
        <div class="st-inline-num"><input id="cfg-reserve-limit" type="number" min="0" max="20" aria-label="Previous renders kept per video" value="${esc(config.reserve_limit)}" onchange="autoSaveField(this,'reserve_limit','int')"><span>per video</span></div>
        <p class="cp-help">A re-render keeps the old video, so you can go back to it. 0 keeps none.</p>`)}
      ${stRow('gpu', 'Wait for the GPU', `
        <div class="st-inline-num"><input id="cfg-stop-timeout" type="number" min="1" aria-label="Seconds to wait for the GPU" value="${esc(config.graceful_stop_timeout_s)}" onchange="autoSaveField(this,'graceful_stop_timeout_s','int')"><span>seconds</span></div>
        <p class="cp-help">Before each render, Ollama and ComfyUI are asked to free the GPU. The render waits up to this long.</p>`)}
    </section>

    <section class="cp-card st-group" aria-labelledby="st-g-tool">
      <h3 class="cp-h" id="st-g-tool">This tool</h3>
      ${stRow('theme', 'Colour', `
        <div class="st-themes" role="group" aria-label="Colour">
          ${ST_THEMES.map(([v, name, color]) => `<button type="button" data-st-theme="${v}" aria-pressed="${v === theme}"><span class="st-swatch" style="background:${color}" aria-hidden="true"></span>${name}</button>`).join('')}
        </div>
        <p class="cp-help">Light or dark follows this device's setting.</p>`)}
      ${stRow('folder', 'Projects folder', `
        <input id="cfg-projects-root" aria-label="Projects folder" value="${esc(config.projects_root)}" placeholder="Next to the tool (${esc(config.pipeline_dir_parent || '')})" onchange="autoSaveField(this,'projects_root')">
        <p class="cp-help">Where new projects are made. Changing it doesn't move the ones you have.</p>`)}
      <div class="st-reset">
        ${button('Reset settings', 'resetSettingsToDefaults()', ' class="st-danger"')}
        <p class="cp-help">Back to the defaults. The Gemini key and the YouTube file stay.</p>
      </div>
    </section>`;
}

// What each connection row says, from its pill (ok, warn, bad, or still
// checking) and the counts the checks leave in state. warn is a part that
// is optional and not set up, or not needed while another part covers it;
// only bad counts as a problem in the status card.
function stPill(id) {
  const pill = document.getElementById(id)?.firstElementChild;
  if (!pill) return { s: 'checking' };
  const detail = pill.getAttribute('title') || '';
  if (pill.classList.contains('badge-ok')) return { s: 'ok', detail };
  if (pill.classList.contains('badge-warn')) return { s: 'warn', detail };
  if (pill.classList.contains('badge-danger')) return { s: 'bad', detail };
  return { s: 'checking' };
}
function stConnection(key) {
  const checking = { state: 'checking', summary: 'Checking...' };
  if (key === 'comfyui') {
    const p = stPill('comfyui-h4-badge'), files = state.stModelFiles;
    if (p.s === 'checking') return checking;
    if (p.s !== 'ok') return { state: 'bad', summary: 'Not answering', title: 'ComfyUI not answering', detail: p.detail };
    if (files && files.missing) return { state: 'bad', summary: `${files.missing} of ${files.total} model files missing`, title: 'ComfyUI is missing model files' };
    return { state: 'ok', summary: files ? `Answering · all ${files.total} model files` : 'Answering' };
  }
  if (key === 'ollama') {
    const p = stPill('ollama-h4-badge'), n = state.stOllamaModels;
    if (p.s === 'checking') return checking;
    if (p.s === 'ok') return { state: 'ok', summary: n ? `Answering · ${n} models` : 'Answering' };
    if (p.s === 'warn') return { state: 'warn', summary: 'Not answering · Gemini can stand in', detail: p.detail };
    return { state: 'bad', summary: 'Not answering', title: 'Ollama not answering', detail: p.detail };
  }
  if (key === 'gemini') {
    const p = stPill('gemini-h4-badge'), k = state.stGeminiKey;
    if (!k) return checking;
    const off = p.s === 'bad' ? 'bad' : 'warn';
    if (!k.present) return { state: off, summary: 'No key saved', title: 'No AI to write with', detail: p.detail };
    if (k.decryptable === false) return { state: off, summary: "Key can't be read here", title: "The Gemini key can't be read", detail: p.detail };
    if (!k.enabled) return { state: off, summary: 'Off · key kept', title: 'No AI to write with', detail: p.detail };
    if (p.s === 'checking') return checking;
    if (p.s === 'ok') return { state: 'ok', summary: `Key works · ${k.usage || 0} pictures this month` };
    return { state: 'bad', summary: 'Key not working', title: 'The Gemini key is not working', detail: p.detail };
  }
  const p = stPill('youtube-h4-badge');
  if (!state.stYoutubeLoaded) return checking;
  if (!youtubeClientSecretPresent) return { state: 'warn', summary: 'No file saved', detail: p.detail };
  if (p.s === 'checking') return checking;
  if (state.stYoutubeSignIn) return { state: 'warn', summary: 'Saved · sign in to finish', detail: p.detail };
  if (p.s === 'ok') return { state: 'ok', summary: 'Saved · used by every project' };
  return { state: 'bad', summary: 'Not working', title: 'The YouTube app file is not working', detail: p.detail };
}

// The card at the top: what needs fixing first, else that all is well.
function stStatusCard(rows, checkedAt) {
  const bad = Object.entries(rows).filter(([, c]) => c.state === 'bad');
  if (bad.length === 1) return { state: 'bad', title: bad[0][1].title, line: bad[0][1].detail || 'Open its row below to fix it.', first: bad[0][0] };
  if (bad.length) return { state: 'bad', title: `${bad.length} connections need you`, line: `${bad.map(([k]) => ST_NAMES[k]).join(', ')}. Open each row below.`, first: bad[0][0] };
  if (Object.values(rows).some(c => c.state === 'checking')) return { state: 'checking', title: 'Checking connections...', line: '' };
  return { state: 'ok', title: 'All connected',
           line: checkedAt ? `Checked at ${checkedAt.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })}` : '' };
}

function stSetText(id, text) {
  const el = typeof id === 'string' ? document.getElementById(id) : id;
  if (el && el.textContent !== text) el.textContent = text;
}

function stSyncSegments() {
  document.querySelectorAll('#settings-card-body [data-st-seg]').forEach(seg => {
    const sel = document.getElementById(seg.dataset.stSeg);
    if (!sel) return;
    seg.querySelectorAll('[data-st-val]').forEach(b => {
      const opt = sel.querySelector(`option[value="${b.dataset.stVal}"]`);
      const off = !opt || opt.style.display === 'none';
      if (b.disabled !== off) b.disabled = off;
      stSetText(b, off ? 'Gemini · add a key' : ST_SERVICES[b.dataset.stVal]);
      const pressed = String(sel.value === b.dataset.stVal);
      if (b.getAttribute('aria-pressed') !== pressed) b.setAttribute('aria-pressed', pressed);
    });
  });
}

function stSelectedText(id) {
  const sel = document.getElementById(id);
  return sel && sel.value ? sel.value : 'no model set';
}

let stSyncQueued = false;
function stSyncSoon() {
  if (stSyncQueued) return;
  stSyncQueued = true;
  setTimeout(() => { stSyncQueued = false; stSync(); }, 30);
}

let stUserTouched = false, stAutoOpened = false, stOpener = null;

function stSync() {
  const body = document.getElementById('settings-card-body');
  if (!body || !body.querySelector('.st-row')) return;
  const rows = {};
  for (const key of ['comfyui', 'ollama', 'gemini', 'youtube']) {
    const c = rows[key] = stConnection(key);
    const row = document.getElementById(`st-row-${key}`);
    if (row && row.dataset.state !== c.state) row.dataset.state = c.state;
    stSetText(`st-sum-${key}`, c.summary);
    const detail = document.getElementById(`st-detail-${key}`);
    const show = c.state !== 'ok' && c.state !== 'checking' && !!c.detail;
    if (detail) { if (detail.hidden === show) detail.hidden = !show; stSetText(detail, show ? c.detail : ''); }
  }
  if (!Object.values(rows).some(c => c.state === 'checking') && !state.stCheckedAt) state.stCheckedAt = new Date();
  const card = stStatusCard(rows, state.stCheckedAt);
  const cardEl = document.getElementById('st-status');
  if (cardEl && cardEl.dataset.state !== card.state) cardEl.dataset.state = card.state;
  stSetText('st-status-title', card.title);
  stSetText('st-status-line', card.line);
  // Opened at what is broken, once per opening and once every check is
  // back (Gemini counts as broken only while Ollama is unknown or down),
  // unless a row was tapped first: the app opens Settings by itself when
  // something it needs is down.
  const settled = !Object.values(rows).some(c => c.state === 'checking');
  if (card.first && settled && !stUserTouched && !stAutoOpened) {
    stAutoOpened = true;
    const row = document.getElementById(`st-row-${card.first}`);
    if (row && !row.open) row.open = true;
  }

  const backendLine = (backendId, ollamaModel, geminiModel) => {
    const sel = document.getElementById(backendId);
    return sel && sel.value === 'gemini' ? `Gemini · ${stSelectedText(geminiModel)}` : `Ollama · ${stSelectedText(ollamaModel)}`;
  };
  // Each service row: who does it, and whether that one works (the state of
  // its connection above).
  const service = (key, connection, summary) => {
    const c = rows[connection], row = document.getElementById(`st-row-${key}`), works = c.state === 'ok' || c.state === 'checking';
    const st = c.state === 'warn' ? 'bad' : c.state;
    if (row && row.dataset.state !== st) row.dataset.state = st;
    stSetText(`st-sum-${key}`, works ? summary : `${ST_NAMES[connection]} doesn't work: see Connections`);
  };
  const value = id => (document.getElementById(id) || {}).value;
  service('writing', value('cfg-creative-backend') === 'gemini' ? 'gemini' : 'ollama',
    backendLine('cfg-creative-backend', 'cfg-creative-model', 'cfg-gemini-text-model'));
  const drawsGemini = value('cfg-kf-backend') === 'all_gemini';
  service('pictures', drawsGemini ? 'gemini' : 'comfyui', drawsGemini ? `Gemini · ${stSelectedText('cfg-gemini-model')}` : 'ComfyUI');
  const wfDefault = workflowFilesData && workflowFilesData.workflows.find(w => w.id === workflowFilesData.default);
  service('workflows', 'comfyui', wfDefault ? `ComfyUI · ${wfName(wfDefault)}` : 'Checking...');
  const reserve = parseInt((document.getElementById('cfg-reserve-limit') || {}).value, 10) || 0;
  stSetText('st-sum-reserve', reserve ? `${reserve} per video` : 'None, turned off');
  stSetText('st-sum-gpu', `Up to ${(document.getElementById('cfg-stop-timeout') || {}).value || 0} seconds`);
  const theme = localStorage.getItem('theme') || 'ocean';
  stSetText('st-sum-theme', `${(ST_THEMES.find(t => t[0] === theme) || ST_THEMES[0])[1]} · this device only`);
  body.querySelectorAll('[data-st-theme]').forEach(b => {
    const on = String(b.dataset.stTheme === theme);
    if (b.getAttribute('aria-pressed') !== on) b.setAttribute('aria-pressed', on);
  });
  stSetText('st-sum-folder', (document.getElementById('cfg-projects-root') || {}).value || 'Next to the tool');
  stSetText('st-yt-file-label', youtubeClientSecretPresent ? 'Replace the file' : 'Choose the file');
  const ytRemove = document.getElementById('yt-client-secret-remove-btn');
  if (ytRemove && ytRemove.hidden !== !youtubeClientSecretPresent) ytRemove.hidden = !youtubeClientSecretPresent;
  stSyncSegments();
}

// Wired once: the body is kept and only its contents change, on each opening.
function stInit() {
  const body = document.getElementById('settings-card-body');
  if (!body || body.dataset.stInit) return;
  body.dataset.stInit = '1';
  new MutationObserver(stSyncSoon).observe(body, { subtree: true, childList: true, attributes: true, characterData: true });
  body.addEventListener('change', stSyncSoon);
  body.addEventListener('input', stSyncSoon);
  wfInit(body);
  // One row open at a time. toggle does not bubble, so it is caught on the way down.
  body.addEventListener('toggle', (ev) => {
    const row = ev.target;
    if (!row.matches || !row.matches('details.st-row') || !row.open) return;
    body.querySelectorAll('details.st-row[open]').forEach(other => { if (other !== row) other.open = false; });
    if (stUserTouched) row.scrollIntoView({ block: 'nearest' });
    if (row.dataset.stRow === 'workflows' && !vm.data && !vm.busy) vmLoad();
  }, true);
  body.addEventListener('click', (ev) => {
    if (ev.target.closest('summary')) stUserTouched = true;
    const tip = ev.target.closest('[data-st="tip"]');
    if (tip) { stToggleTip(tip); return; }
    const seg = ev.target.closest('[data-st-val]');
    if (seg && !seg.disabled) {
      const sel = document.getElementById(seg.closest('[data-st-seg]').dataset.stSeg);
      if (sel && sel.value !== seg.dataset.stVal) { sel.value = seg.dataset.stVal; sel.dispatchEvent(new Event('change', { bubbles: true })); }
      stSyncSegments();
      return;
    }
    const swatch = ev.target.closest('[data-st-theme]');
    if (swatch) { setTheme(swatch.dataset.stTheme); stSync(); return; }
    const help = ev.target.closest('[data-st-help]');
    if (help) { ev.preventDefault(); closeSettings(); openHelp(help.dataset.stHelp); }
  });
}

function stToggleTip(btn) {
  const tip = document.getElementById(btn.getAttribute('aria-controls'));
  const show = !!tip && tip.hidden;
  document.querySelectorAll('#settings-card-body .cp-tip').forEach(t => { t.hidden = true; });
  document.querySelectorAll('#settings-card-body .cp-q').forEach(q => q.setAttribute('aria-expanded', 'false'));
  if (show) { tip.hidden = false; btn.setAttribute('aria-expanded', 'true'); }
}

function stCheckAll() {
  state.stCheckedAt = null;
  state.stModelFiles = null;
  loadInlineDepsStatus();
  loadGeminiKeyStatus();
  loadYoutubeClientSecretStatus();
  stSyncSoon();
}

function stReplaceGeminiKey() {
  setGeminiKeyInputVisible(true);
  const input = document.getElementById('gemini-key-input');
  if (input) input.focus();
}

// Video workflows: those saved in ComfyUI, under their names there. A
// workflow decides which pictures a video takes. Settings picks the default,
// by model, and says what the one picked needs. Each video can switch.
let workflowFilesData = null;

// Also used by the Creative tab and a video's page.
const wfName = w => w.title;
const wfTooLong = (w, seconds) => w.max_s && seconds && w.max_s < 0.75 * seconds;
function wfOptionsHtml(list, value, seconds) {
  const known = list.some(w => w.id === value);
  list = list.filter(w => w.offered || w.id === value);
  return (value && !known ? `<option value="${esc(value)}" selected>No longer in this tool</option>` : '') +
    list.map(w => `<option value="${esc(w.id)}"${w.id === value ? ' selected' : ''}${wfTooLong(w, seconds) && w.id !== value ? ' disabled' : ''}>${esc(wfName(w))}${
      wfTooLong(w, seconds) ? ` (up to ${Math.floor(w.max_s)} s)` : ''}</option>`).join('');
}

async function loadWorkflowFilesSection() {
  const el = document.getElementById('workflow-files-section');
  if (!el) return;
  try {
    workflowFilesData = await api('GET', '/api/workflow-files');
    if (!vm.busy) { vm.look = ''; vm.said = ''; }
    renderWorkflowFilesSection();
  } catch (e) {
    el.innerHTML = `<p class="cp-help">${esc(e.message)}</p>`;
  }
}

function renderWorkflowFilesSection() {
  const el = document.getElementById('workflow-files-section');
  if (!el || !workflowFilesData) return;
  el.innerHTML = vmHtml();
  stSync();
}

// look: the workflow picked while it can't be the default yet.
const vm = { data: null, busy: false, look: '', said: '' };
const vmShown = () => vm.data && (vm.data.workflows.find(t => t.name === vm.look)
  || vm.data.workflows.find(t => t.file && t.file === workflowFilesData.default));

// Asks ComfyUI again each time, so what was just saved or installed counts.
async function vmLoad(more = {}) {
  vm.busy = true; vm.said = '';
  renderWorkflowFilesSection();
  try {
    vm.data = await api('POST', '/api/video-workflows', more);
    workflowFilesData = await api('GET', '/api/workflow-files');
    wfChanged = true;
    await vmUse();
  } catch (e) { vm.said = e.message; }
  vm.busy = false;
  renderWorkflowFilesSection();
}

async function vmPick(name) {
  vm.look = name; vm.busy = true; vm.said = '';
  renderWorkflowFilesSection();
  try { await vmUse(); }
  catch (e) { vm.said = e.message; }
  vm.busy = false;
  renderWorkflowFilesSection();
}

// The one picked becomes the default as soon as it is complete.
async function vmUse() {
  const t = vmShown();
  if (!t || !t.file || t.file === workflowFilesData.default) return;
  await api('POST', '/api/workflow-files/default', { filename: t.file });
  workflowFilesData.default = t.file;
  wfChanged = true;
}

function vmHtml() {
  const rows = vm.data ? vm.data.workflows : [], t = vmShown(), off = vm.busy ? ' disabled' : '';
  const note = vm.busy ? 'Asking ComfyUI...' : vm.said
    || (vm.data && !rows.length ? 'No video workflows are saved in ComfyUI. Save one there, then press Check again.' : '');
  const menu = (id, label, options) => `<label class="cp-field"><span class="cp-label">${label}</span><select id="${id}"${off}>${t ? '' : '<option value="">Choose one</option>'}${
    options.map(([value, text, on]) => `<option value="${esc(value)}"${on ? ' selected' : ''}>${esc(text)}</option>`).join('')}</select></label>`;
  return `${rows.length ? menu('vm-model', 'Default model', [...new Set(rows.map(r => r.model))].map(m => [m, m, t && m === t.model])) : ''}
    ${t ? menu('vm-workflow', 'Default workflow', rows.filter(r => r.model === t.model).map(r => [r.name, r.title, r === t])) : ''}
    <p class="cp-help" role="status"${note ? '' : ' hidden'}>${esc(note)}</p>
    ${t && !vm.busy ? vmStatusHtml(t) : ''}
    <div class="st-buttons"><button type="button" data-vm="again"${off}>Check again</button>${
      state.project && projectKind() === 'make' && t && t.file && t.file === workflowFilesData.default
        ? `<button type="button" data-vm="apply"${off}>Use for all unapproved ${esc(videoLabel(true))}</button>` : ''}</div>`;
}

// Gives every video that isn't approved the default workflow, then opens
// the ones that already have a video, to render them again together.
async function vmApply() {
  const t = vmShown(), project = state.project, id = t.file;
  const query = `project=${encodeURIComponent(project)}&workflow_id=${encodeURIComponent(id)}`;
  let found;
  try { found = await api('GET', `/api/workflow-apply?${query}`); }
  catch (e) { vm.said = e.message; renderWorkflowFilesSection(); return; }
  if (!found.change.length && !found.again.length) {
    vm.said = `Every unapproved ${videoLabel()} in ${project} already uses it.`;
    renderWorkflowFilesSection();
    return;
  }
  const count = n => `${n} ${videoLabel(n !== 1)}`;
  const again = found.again.length ? `${found.change.length ? 'Next, you' : 'You'} can render ${numberRanges(found.again)} again. ` : '';
  if (!await confirmModal(found.change.length
    ? `Use ${t.title} for ${count(found.change.length)} in ${project}: ${numberRanges(found.change)}?\n\n${again}Nothing is rendered yet.`
    : `Every unapproved ${videoLabel()} already uses ${t.title}. ${again}Nothing is rendered yet.`,
    found.change.length ? 'Use it' : 'Review them')) return;
  // Typed changes on an open page would put the old workflow back when saved.
  if (!await leaveTaleOk()) return;
  let done = { changed: [], failed: [], undescribed: [], again: found.again };
  if (found.change.length) {
    vm.busy = true; renderWorkflowFilesSection();
    try { done = await api('POST', '/api/workflow-apply', { project, workflow_id: id, numbers: found.change }); }
    catch (e) { vm.busy = false; vm.said = e.message; renderWorkflowFilesSection(); return; }
    vm.busy = false;
  }
  const said = [done.changed.length ? `${count(done.changed.length)} changed.` : '',
    done.undescribed.length ? `${numberRanges(done.undescribed)} still ${done.undescribed.length === 1 ? 'needs' : 'need'} picture prompts.` : '',
    ...done.failed.map(f => `#${f.number} was not changed: ${f.error}`)].filter(Boolean).join('\n');
  vm.said = said.replace(/\n/g, ' ');
  renderWorkflowFilesSection();
  if (state.project !== project) return;
  // Read again: the open list and page still show the old workflow.
  if (state.tales) { state.tales.open = null; state.tales.rows = null; }
  state.manageRows = null;
  if (!done.again.length) {
    if (state.view === 'tales') await renderTalesView();
    return;
  }
  wfChanged = false;
  closeSettings();
  if (state.view === 'tales') await renderTalesView();
  else await goToPlace('tales');
  if (done.failed.length || done.undescribed.length) alert(said);
  if (state.view === 'tales' && state.tales && state.tales.rows) await openRenderReview(done.again);
}

// Another model starts with a workflow that takes the same pictures as the
// one before, if it has one.
function vmPickModel(model) {
  const was = vmShown(), of = vm.data.workflows.filter(t => t.model === model);
  const best = t => (t.file ? 2 : 0) + (was && String(t.takes) === String(was.takes) ? 1 : 0);
  if (of.length) vmPick(of.reduce((a, b) => best(b) > best(a) ? b : a).name);
}

const VM_TAKES = { '': 'Makes the video from the script alone.', image: 'Starts from a first picture.', 'first,last': 'Uses a first and a last picture.',
  'first,middle,last': 'Uses a first, a middle and a last picture.' };
// What the picked workflow is, or what it still needs, with the links the
// workflow gives. Installing is done in ComfyUI itself, on its own machine:
// over the network it doesn't allow it.
function vmStatusHtml(t) {
  const needs = t.addons.length || t.missing.length, choose = !t.problem && !needs && !t.file;
  const state = t.problem ? "Can't be used" : needs ? 'Requires:' : choose ? 'Needs a choice' : 'Installed';
  const facts = [t.problem, t.takes ? VM_TAKES[t.takes.join(',')] : '', t.longest ? `Makes up to ${Math.floor(t.longest)} seconds.` : '', ...t.notes].filter(Boolean);
  const now = workflowFilesData.workflows.find(w => w.id === workflowFilesData.default);
  return `<div class="cl-install" id="vm-status"><p class="cp-label">${state}</p>
    ${needs ? `<ul class="cl-files">${t.addons.map(a => `<li><span class="cl-file">${esc(a.name)}</span> <span class="cl-where">add-on, in ComfyUI's Manager · for ${esc(a.nodes.join(', '))}</span></li>`).join('')}${
      t.missing.map(f => `<li>${f.url ? `<a class="cl-file" href="${esc(f.url)}" target="_blank" rel="noopener">${esc(f.name)}</a>` : `<span class="cl-file">${esc(f.name)}</span>`}
      <span class="cl-where">${[f.folder ? `models/${esc(f.folder)}` : '', f.url ? '' : 'the workflow gives no link'].filter(Boolean).join(' · ')}</span></li>`).join('')}</ul>` : ''}
    ${facts.length ? `<p class="cp-help">${facts.map(esc).join(' ')}</p>` : ''}
    ${choose ? `<fieldset class="cl-texts"><legend class="cp-label">Which text is the script?</legend>
      ${t.texts.map((x, i) => `<label><input type="radio" name="vm-text" value="${esc(x.id)}"${i ? '' : ' checked'}><span><b>${esc(x.title)}</b> ${esc(x.text || '(empty)')}</span></label>`).join('')}</fieldset>
      <button type="button" class="btn-primary" data-vm="use">Use it</button>` : ''}
    ${!t.file && now ? `<p class="cp-help">New videos still use ${esc(wfName(now))}.</p>` : ''}</div>`;
}

// The page behind Settings shows the new list and default. What was typed
// there stays: then only its menus get the new list.
let wfChanged = false;
async function showChangedWorkflows() {
  if (!wfChanged || !state.project) return;
  wfChanged = false;
  const typed = (state.view === 'tales' && (document.querySelector('#tale-page [data-tale-idea]') || (state.manageRows || []).some(row => {
    const tr = document.querySelector(`#manage-table-wrap tr[data-number="${row.number}"]`);
    return tr && rowHasUnsavedChanges(row, tr);
  }))) || (state.view === 'creative' && creativePageChanges());
  if (!typed) {
    if (state.view === 'tales') renderTalesView();
    if (state.view === 'creative') loadCreativeEditor();
    return;
  }
  try { takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=1`)); }
  catch (e) { return; }
  document.querySelectorAll('.mf-type, .mf-wf-pick').forEach(el => { el.innerHTML = wfOptionsHtml(workflowList(), el.value, state.videoSeconds); });
}

function wfInit(body) {
  body.addEventListener('click', ev => {
    const act = ev.target.closest('[data-vm]');
    if (act) {
      if (act.dataset.vm === 'again') vmLoad();
      if (act.dataset.vm === 'apply') vmApply();
      if (act.dataset.vm === 'use') vmLoad({ template: vmShown().name, script: body.querySelector('input[name="vm-text"]:checked').value });
    }
  });

  body.addEventListener('change', ev => {
    const el = ev.target;
    if (el.id === 'vm-workflow') vmPick(el.value);
    if (el.id === 'vm-model' && el.value) vmPickModel(el.value);
  });
}

// Merged with the old dependencies-only checkDependencies() (removed --
// /api/test-all-connections already returns every dependency row PLUS
// Gemini/YouTube, so one button/section covers both instead of two
// separate checks a user had to run and cross-reference.
async function refreshOllamaModels() {
  const url = document.getElementById('cfg-ollama-url').value.trim();
  const status = document.getElementById('settings-models-status');
  // Backend is hard-bounded to ~6s (see h_config_ollama_models).
  status.innerHTML = checkingPillHtml(6);
  try {
    const data = await api('GET', `/api/config/ollama-models?url=${encodeURIComponent(url)}`);
    // The row's own red box already says Ollama isn't answering, and why.
    if (!data.ok) { state.stOllamaModels = null; status.textContent = ''; return; }
    state.stOllamaModels = data.models.length;
    status.textContent = `${data.models.length} models to choose from under AI.`;
    // NOT calling checkOllamaStatus()/loadInlineDepsStatus() here --
    // this function is now itself called FROM checkOllamaStatus() the
    // moment Ollama is confirmed reachable (auto-refresh, 2026-08-16),
    // so doing so would recurse. The manual "Refresh models" button is
    // hidden until already connected (see checkOllamaStatus), so by the
    // time a human can click it the badge is already accurate -- this
    // call succeeding just confirms what's already shown, nothing stale
    // to fix here anymore.
    ['cfg-creative-model', 'cfg-vision-model'].forEach(id => {
      const sel = document.getElementById(id);
      if (!sel) return;
      const current = sel.value;
      const match = findModelMatch(data.models, current);
      sel.innerHTML = data.models.map(m => `<option value="${esc(m)}" ${m === match ? 'selected' : ''}>${esc(m)}</option>`).join('');
      if (current && !match) {
        sel.insertAdjacentHTML('afterbegin', `<option value="${esc(current)}" selected>${esc(current)} (not found, kept)</option>`);
      }
    });
  } catch (e) {
    status.textContent = 'ERROR: ' + e.message;
  }
}

// Every Settings field saves itself the moment it changes (blur/Enter
// for text/number fields, immediately for checkboxes/selects) instead
// of requiring a separate scroll-to-bottom "Save" click -- per explicit
// direction 2026-08-16. `kind` picks how to read the element's value:
// 'checkbox' (.checked), 'int' (parseInt, 0 if invalid), or the default
// plain trimmed string. Flashes the field's own border green (reusing
// .field-ok, the same "this is confirmed good" styling the OK/NOK
// dependency checks already use) rather than one shared status line,
// since several fields can realistically be edited in quick succession
// and a single line can only ever describe the most recent one.
async function autoSaveField(el, cfgKey, kind) {
  let value;
  if (kind === 'checkbox') value = el.checked;
  else if (kind === 'int') value = parseInt(el.value, 10) || 0;
  else value = el.value.trim();
  try {
    await api('POST', '/api/config', { [cfgKey]: value });
    // ollama_url/comfyui_url get their OWN real, persistent color from
    // checkOllamaStatus/checkComfyuiStatus below (a live connectivity
    // check) -- the generic "flash field-ok for 900ms then blindly
    // remove it" feedback used for every other field is not just
    // redundant here, it's actively harmful: if the real check resolves
    // and sets field-ok BEFORE the blind 900ms timeout fires, that
    // timeout then strips the class it never added, silently reverting a
    // correctly-green field back to no color at all while the pill right
    // next to it still says OK. Skip the flash entirely for these two;
    // let the real check be the only thing that ever touches their color.
    if (cfgKey === 'ollama_url') {
      checkOllamaStatus();
    } else if (cfgKey === 'comfyui_url') {
      checkComfyuiStatus();
    } else {
      el.classList.add('field-ok');
      setTimeout(() => el.classList.remove('field-ok'), 900);
    }
    if (document.getElementById('chat-model')) renderChatCard();
  } catch (e) {
    alert(e.message);
  }
}

async function resetSettingsToDefaults() {
  const ok = await confirmModal('Reset all settings to their defaults? Addresses, models and choices go back to how they started. The Gemini key and the YouTube file stay.', 'Reset');
  if (!ok) return;
  try {
    await api('POST', '/api/config/reset', {});
    await loadSettingsForm();
  } catch (e) { alert(e.message); }
}

function esc(s) {
  return (s === null || s === undefined ? '' : String(s))
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// Replaces native confirm() for every destructive/impactful action in this
// app (video-gen overwrite, permanent delete, clearing saved credentials),
// since this app is regularly driven through an automated browser tool
// that silently auto-rejects native confirm()/alert() dialogs (returns
// false immediately, no visible prompt at all) -- with a native confirm(),
// every one of those buttons would look completely dead ("nothing
// happens") with no error, no dialog, nothing to click through, because
// the click handler's own confirm() call would silently fail before the
// real action ever ran. A custom in-page modal isn't a native dialog, so
// it isn't affected by that at all, and reads better in a normal browser
// too. Returns a Promise<boolean> -- callers do `if (!await confirmModal(...)) return;`.
function confirmModal(message, okLabel = 'Continue') {
  return new Promise((resolve) => {
    const overlay = document.createElement('div');
    overlay.className = 'mf-confirm-overlay';
    overlay.innerHTML = `
      <div class="card mf-confirm-card">
        <p class="mf-confirm-message">${esc(message)}</p>
        <div class="row row-end">
          <button type="button" id="confirm-modal-cancel">Cancel</button>
          <button type="button" id="confirm-modal-ok" class="btn-primary">${esc(okLabel)}</button>
        </div>
      </div>`;
    document.body.appendChild(overlay);
    const finish = (result) => { overlay.remove(); resolve(result); };
    overlay.querySelector('#confirm-modal-ok').onclick = () => finish(true);
    overlay.querySelector('#confirm-modal-cancel').onclick = () => finish(false);
    overlay.onclick = (ev) => { if (ev.target === overlay) finish(false); };
  });
}

// The overwrite prompt: confirmModal plus the choice to keep the current
// video. Says what each answer costs before anything renders -- above all
// when the reserve is full and keeping this one drops the oldest.
// videos: the selected rows' current videos. Resolves to null (cancelled)
// or { keep }.
function renderConfirmModal(message, videos, limit) {
  return new Promise((resolve) => {
    const overlay = document.createElement('div');
    overlay.className = 'mf-confirm-overlay';
    const one = videos.length === 1;
    overlay.innerHTML = `
      <div class="card mf-confirm-card">
        <p class="mf-confirm-message">${esc(message)}</p>
        <label class="row mf-confirm-option">
          <input type="checkbox" id="render-keep" class="w-auto" checked>
          Keep the current video${one ? '' : 's'} in reserve
        </label>
        <p id="render-keep-note" class="mf-choice-note"></p>
        <div class="mt-5 row row-end">
          <button type="button" id="render-cancel">Cancel</button>
          <button type="button" id="render-ok" class="btn-primary">Render</button>
        </div>
      </div>`;
    document.body.appendChild(overlay);
    const box = overlay.querySelector('#render-keep');
    const note = overlay.querySelector('#render-keep-note');
    const full = videos.filter(v => v.reserve.length >= limit);
    const describe = () => {
      if (!box.checked) {
        note.textContent = `The current video${one ? ' is' : 's are'} gone for good once the new render succeeds.`;
      } else if (full.length) {
        // More than one when the number in Settings was lowered since.
        note.textContent = full.map(v => `#${v.number}'s reserve is full (${limit}). When the new render succeeds, the one there longest is ` +
          `removed for good: rendered ${v.reserve.slice(limit - 1).map(r => fmtWhen(r.rendered_at)).join('; ')}.`).join('\n') +
          '\n\nTo keep it, remove another one first (on the Tale\'s page, Reserve under its video) or raise the number in Settings.';
      } else {
        note.textContent = `You can play or restore ${one ? 'it' : 'them'} on ${one ? `#${videos[0].number}'s page` : 'each Tale\'s page'}, under the video (Reserve). ` +
          (one ? `#${videos[0].number} then has ${videos[0].reserve.length + 1} of ${limit} in reserve.` : `Each Tale keeps up to ${limit}.`);
      }
      note.classList.toggle('is-warn', !box.checked || full.length > 0);
    };
    describe();
    box.addEventListener('change', describe);
    const finish = (result) => { overlay.remove(); resolve(result); };
    overlay.querySelector('#render-ok').onclick = () => finish({ keep: box.checked });
    overlay.querySelector('#render-cancel').onclick = () => finish(null);
    overlay.onclick = (ev) => { if (ev.target === overlay) finish(null); };
  });
}

// Same overlay/card structure as confirmModal, with one button: for a
// message that stops an action rather than asking to go ahead.
function noticeModal(message, closeLabel = 'Close') {
  return new Promise((resolve) => {
    const overlay = document.createElement('div');
    overlay.className = 'mf-confirm-overlay';
    overlay.innerHTML = `
      <div class="card mf-confirm-card">
        <p class="mf-confirm-message">${esc(message)}</p>
        <div class="row row-end">
          <button type="button" id="notice-modal-close" class="btn-primary">${esc(closeLabel)}</button>
        </div>
      </div>`;
    document.body.appendChild(overlay);
    const finish = () => { overlay.remove(); resolve(); };
    overlay.querySelector('#notice-modal-close').onclick = finish;
    overlay.onclick = (ev) => { if (ev.target === overlay) finish(); };
  });
}

// Same overlay/card structure as confirmModal, with a free-text input --
// used by the small (non-fullscreen) player's "Provide feedback" action.
// Fullscreen has its OWN feedback path (the Review mode toggle + inline
// box, see buildFsOverlayHtml) rather than this, since a modal appended
// to document.body renders outside the fullscreened element's subtree
// and would be invisible while actually fullscreen -- not a concern
// here, since this is only ever opened from the small player. Resolves
// the typed (trimmed) text, or null on Cancel/empty submit/clicking
// outside.
function promptModal(message, placeholder, initialValue) {
  return new Promise((resolve) => {
    const overlay = document.createElement('div');
    overlay.className = 'mf-confirm-overlay';
    overlay.innerHTML = `
      <div class="card mf-confirm-card">
        <p class="mf-confirm-message">${esc(message)}</p>
        <textarea id="prompt-modal-input" rows="3" class="w-full" spellcheck="true" placeholder="${esc(placeholder || '')}"></textarea>
        <div class="mt-5 row row-end">
          <button type="button" id="prompt-modal-cancel">Cancel</button>
          <button type="button" id="prompt-modal-ok" class="btn-primary">Submit</button>
        </div>
      </div>`;
    document.body.appendChild(overlay);
    const input = overlay.querySelector('#prompt-modal-input');
    if (initialValue != null) { input.value = initialValue; input.rows = 1; input.select(); }
    input.focus();
    const finish = (result) => { overlay.remove(); resolve(result); };
    const submit = () => { const v = input.value.trim(); finish(v || null); };
    overlay.querySelector('#prompt-modal-ok').onclick = submit;
    overlay.querySelector('#prompt-modal-cancel').onclick = () => finish(null);
    overlay.onclick = (ev) => { if (ev.target === overlay) finish(null); };
    input.addEventListener('keydown', (ev) => onFeedbackTextareaKeydown(ev, submit));
  });
}

// A question with more answers than yes or no. answers: [{ label, value,
// primary, danger }] in the order shown, after Cancel. Resolves to the chosen
// value, or null for Cancel and for a tap outside.
function choiceModal(message, answers) {
  return new Promise((resolve) => {
    const overlay = document.createElement('div');
    overlay.className = 'mf-confirm-overlay';
    overlay.innerHTML = `
      <div class="card mf-confirm-card">
        <p class="mf-confirm-message">${esc(message)}</p>
        <div class="row row-end ${answers.length > 1 ? 'mf-choices' : ''}">
          <button type="button">Cancel</button>
          ${answers.map(a => `<button type="button" class="${a.primary ? 'btn-primary' : a.danger ? 'btn-danger' : ''}">${esc(a.label)}</button>`).join('')}
        </div>
      </div>`;
    document.body.appendChild(overlay);
    const finish = (result) => { overlay.remove(); resolve(result); };
    overlay.querySelectorAll('button').forEach((b, i) => { b.onclick = () => finish(i ? answers[i - 1].value : null); });
    overlay.onclick = (ev) => { if (ev.target === overlay) finish(null); };
  });
}

// A configured model name (e.g. "gemma4") and Ollama's actual tag for it
// (e.g. "gemma4:12b") can differ by tag suffix alone, so an exact-string
// match against the live /api/tags list would silently fail: nothing
// gets marked `selected` and the browser defaults to the first option
// alphabetically instead of the actually-configured model. Matches
// exact first, then by base name (before any ':') so a bare tag in
// config still finds its live-list entry.
function findModelMatch(models, configured) {
  if (!configured) return null;
  if (models.includes(configured)) return configured;
  const base = configured.split(':')[0];
  return models.find(m => m.split(':')[0] === base) || null;
}

function fmtRanges(nums) {
  if (!nums || !nums.length) return 'none';
  nums = [...nums].sort((a,b) => a-b);
  const parts = []; let start = nums[0], prev = nums[0];
  for (const n of nums.slice(1)) {
    if (n === prev + 1) { prev = n; continue; }
    parts.push(start === prev ? `${start}` : `${start}-${prev}`);
    start = prev = n;
  }
  parts.push(start === prev ? `${start}` : `${start}-${prev}`);
  return parts.join(', ');
}

async function renderProjectList() {
  const { projects } = await api('GET', '/api/projects');
  const params = new URLSearchParams(location.search);
  // An explicit ?project= in the URL wins (lets a bookmark/link target a
  // specific project); otherwise fall back to whichever project was open
  // last time, so a restart/reload lands back where you left off instead
  // of back at the picker every time.
  const pre = params.get('project') || localStorage.getItem('lastProject');
  // Names can contain apostrophes/quotes -- data-project-name (read via
  // the delegated listener below) instead of string-embedding into an
  // onclick="...('...')" handler, same reasoning/fix as the video-folder
  // apostrophe bug (see renderListCard's item()).
  const manageRow = name => `
    <div class="row" style="justify-content:space-between;align-items:center;padding:0.3rem 0;border-bottom:1px solid var(--border-soft)">
      <span>${esc(name)}</span>
      <span class="w-auto gap-4 row">
        <button type="button" data-project-action="rename" data-project-name="${esc(name)}">Rename</button>
        <button type="button" data-project-action="delete" data-project-name="${esc(name)}">Delete</button>
      </span>
    </div>`;
  app.innerHTML = `
    <nav class="breadcrumb" id="nav"><a class="active" onclick="renderProjectList()">Projects</a></nav>
    <div class="card"><h2>Projects</h2>
    <label>Choose a project
      <select id="project-select" onchange="this.value && selectProject(this.value)">
        <option value="">Choose...</option>
        ${projects.map(p => `<option value="${esc(p)}"${p === state.cameFrom ? ' selected' : ''}>${esc(p)}</option>`).join('')}
      </select>
    </label>
    ${state.cameFrom && projects.includes(state.cameFrom) ? `<button class="btn-primary" id="project-back" data-project="${esc(state.cameFrom)}">Back to ${esc(state.cameFrom)}</button>` : ''}
    <button onclick="showNewProject()">+ New project</button>
    ${projects.length ? `
    <h3 class="mt-15">Manage projects</h3>
    <div id="project-manage-list">${projects.map(manageRow).join('')}</div>` : ''}
  </div>`;
  sidebar.innerHTML = '';
  sidebar.classList.remove('collapsed');
  setPhonePane('app');
  positionSidebarToggle();
  if (pre && projects.includes(pre)) selectProject(pre);
}

app.addEventListener('click', (ev) => {
  const back = ev.target.closest('#project-back');
  if (back) { selectProject(back.dataset.project); return; }
  const btn = ev.target.closest('button[data-project-action]');
  if (!btn) return;
  const name = btn.dataset.projectName;
  if (btn.dataset.projectAction === 'rename') showRenameProject(name);
  else if (btn.dataset.projectAction === 'delete') deleteProjectFlow(name);
});

function showRenameProject(oldName) {
  const overlay = document.createElement('div');
  overlay.className = 'mf-confirm-overlay';
  overlay.innerHTML = `
    <div class="card mf-confirm-card">
      <p class="mf-confirm-message">Rename project "${esc(oldName)}" to:</p>
      <input type="text" id="rename-project-input" autocomplete="off">
      <div class="row row-end">
        <button type="button" id="rename-project-cancel">Cancel</button>
        <button type="button" id="rename-project-ok" class="btn-primary">Rename</button>
      </div>
    </div>`;
  document.body.appendChild(overlay);
  const input = overlay.querySelector('#rename-project-input');
  input.value = oldName;
  input.focus();
  input.select();
  const close = () => overlay.remove();
  overlay.querySelector('#rename-project-cancel').onclick = close;
  overlay.onclick = (ev) => { if (ev.target === overlay) close(); };
  overlay.querySelector('#rename-project-ok').onclick = async () => {
    const newName = input.value.trim();
    if (!newName || newName === oldName) { close(); return; }
    try {
      await api('POST', '/api/project/rename', { old_name: oldName, new_name: newName });
      close();
      if (state.project === oldName) { state.project = newName; localStorage.setItem('lastProject', newName); }
      renderProjectList();
    } catch (e) { alert(e.message); }
  };
}

// Deleting a project is irreversible and destroys everything in it
// (specs, renders, upload history, per-project YouTube credentials) --
// a plain yes/no confirmModal isn't enough friction for that, so this
// demands the exact project name typed before "Delete forever" enables,
// same reasoning as e.g. GitHub's repo-delete confirmation.
function confirmModalTyped(message, requiredText, confirmLabel) {
  return new Promise((resolve) => {
    const overlay = document.createElement('div');
    overlay.className = 'mf-confirm-overlay';
    overlay.innerHTML = `
      <div class="card mf-confirm-card">
        <p class="mf-confirm-message">${esc(message)}</p>
        <label>Type "${esc(requiredText)}" to confirm
          <input type="text" id="confirm-modal-typed-input" autocomplete="off">
        </label>
        <div class="row row-end">
          <button type="button" id="confirm-modal-cancel">Cancel</button>
          <button type="button" id="confirm-modal-ok" class="btn-primary" disabled>${esc(confirmLabel || 'Continue')}</button>
        </div>
      </div>`;
    document.body.appendChild(overlay);
    const input = overlay.querySelector('#confirm-modal-typed-input');
    const okBtn = overlay.querySelector('#confirm-modal-ok');
    input.addEventListener('input', () => { okBtn.disabled = input.value !== requiredText; });
    const finish = (result) => { overlay.remove(); resolve(result); };
    okBtn.onclick = () => finish(true);
    overlay.querySelector('#confirm-modal-cancel').onclick = () => finish(false);
    overlay.onclick = (ev) => { if (ev.target === overlay) finish(false); };
    input.focus();
  });
}

async function deleteProjectFlow(name) {
  const ok = await confirmModalTyped(
    `Permanently delete project "${name}"? This removes EVERYTHING -- every spec, render, ` +
    `upload record, and credential for this project. This cannot be undone.`,
    name, 'Delete forever');
  if (!ok) return;
  try {
    await api('POST', '/api/project/delete', { name });
    if (state.project === name) { state.project = null; localStorage.removeItem('lastProject'); }
    renderProjectList();
  } catch (e) { alert(e.message); }
}

function goToProjectList() {
  localStorage.removeItem('lastProject');
  // Shown as the choice on the picker, with a way straight back to it.
  state.cameFrom = state.project || state.cameFrom || null;
  state.project = null;
  state.view = null;
  document.body.classList.remove('new-shell', 'chat-open');
  renderMainNav();
  // renderProjectList() re-reads location.search's own ?project= on
  // EVERY call (so a bookmark/link can target a project directly) --
  // but this is a single-page app, nothing ever navigates the browser
  // URL itself, so ?project=X would otherwise stay in the address bar
  // for the rest of the session, making clicking "Projects" (this
  // function) immediately re-select the same project right back, with
  // no way to ever actually land on the picker. Clear it from the URL
  // here (no page reload, just the address bar) so the next
  // renderProjectList() call has nothing left to auto-select from.
  history.replaceState(null, '', location.pathname);
  renderProjectList();
}

async function selectProject(name) {
  state.project = name;
  state.tales = null;
  state.schedule = undefined;
  document.body.classList.remove('chat-open');
  localStorage.setItem('lastProject', name);
  state.status = await api('GET', `/api/status?project=${encodeURIComponent(name)}`);
  renderMenu();
  renderSidebar();
  checkHealth();
}

// Videos and Chat are two SEPARATE tabs on the same dock, not one panel
// with a nested toggle -- #sidebar-tabs (a fixed, always-vertical button
// stack outside this skeleton, positioned by positionSidebarToggle) picks
// which one is showing. Clicking the already-open tab collapses the
// panel; clicking the other tab switches content without needing a
// separate expand step.
async function renderSidebar() {
  if (!state.project) { sidebar.innerHTML = ''; sidebar.classList.remove('collapsed'); setPhonePane('app'); return; }
  // New layout: the videos are on each Tale's page, so the panel is Chat
  // or nothing. Called after every move, delete or render: Tales catch up.
  if (inNewShell()) {
    sidebar.classList.remove('collapsed');
    if (document.body.classList.contains('chat-open')) {
      if (!document.getElementById('chat-card')) {
        sidebar.innerHTML = `
          <div class="sidebar-resize-handle" onmousedown="startSidebarResize(event)" title="Drag to resize"></div>
          <div class="card" id="chat-card"></div>`;
        renderChatCard();
      }
    } else if (sidebar.innerHTML) sidebar.innerHTML = '';
    refreshTales();
    return;
  }
  if (state.sidebarCollapsed === undefined) state.sidebarCollapsed = localStorage.getItem('sidebarCollapsed') === '1';
  if (!state.sidebarActiveTab) state.sidebarActiveTab = localStorage.getItem('sidebarActiveTab') || 'videos';
  updateSidebarTabButtons();

  if (state.sidebarActiveTab === 'chat') {
    sidebar.innerHTML = `
      <div class="sidebar-resize-handle" onmousedown="startSidebarResize(event)" title="Drag to resize"></div>
      <div class="card" id="chat-card"></div>`;
    renderChatCard();
  } else {
    sidebar.innerHTML = `
      <div class="sidebar-resize-handle" onmousedown="startSidebarResize(event)" title="Drag to resize"></div>
      <div class="card sidebar-player" id="sidebar-player-card"></div>
      <div class="card sidebar-list-card" id="sidebar-list-card"></div>`;
    state.selected = null;
    state.playerHtml = null;
    if (!state.mediaTab) state.mediaTab = 'active';
    if (state.mediaFilter === undefined) state.mediaFilter = '';
    renderPlayerCard();
    state.reservePlaying = null;
    await reloadVideos();
  }
  positionSidebarToggle();
}

// A phone has no room for the app and the side panel next to each other,
// and stacked, the videos started two screens down. So it shows one at a
// time: the tab stack becomes a bar at the bottom (Project / Videos /
// Chat) and this picks which is on screen. Must match app.css's phone
// block. On a wide window data-pane is set but nothing reads it.
const phoneLayout = window.matchMedia('(max-width: 900px)');
const phonePaneScroll = { app: 0, panel: 0 };
function setPhonePane(pane) {
  const current = document.body.dataset.pane || 'app';
  if (pane !== current) {
    if (phoneLayout.matches) {
      phonePaneScroll[current] = window.scrollY;
      const video = document.querySelector('#player video');
      if (video) video.pause();   // hidden, it would keep talking
    }
    document.body.dataset.pane = pane;
    if (phoneLayout.matches) window.scrollTo(0, phonePaneScroll[pane]);
  }
  updateSidebarTabButtons();
  if (inNewShell()) renderMainNav();
}

function selectSidebarTab(tab) {
  if (phoneLayout.matches) {
    // Switching back must not reload the panel: that would stop the video
    // and throw away a half-written note.
    const same = state.sidebarActiveTab === tab && sidebar.innerHTML;
    state.sidebarActiveTab = tab;
    localStorage.setItem('sidebarActiveTab', tab);
    setPhonePane('panel');
    if (!same) renderSidebar();
    return;
  }
  if (!state.sidebarCollapsed && state.sidebarActiveTab === tab) {
    state.sidebarCollapsed = true;
  } else {
    state.sidebarCollapsed = false;
    state.sidebarActiveTab = tab;
  }
  localStorage.setItem('sidebarCollapsed', state.sidebarCollapsed ? '1' : '0');
  localStorage.setItem('sidebarActiveTab', state.sidebarActiveTab);
  renderSidebar();
}

function updateSidebarTabButtons() {
  const videosBtn = document.getElementById('sidebar-tab-videos');
  const chatBtn = document.getElementById('sidebar-tab-chat');
  if (!videosBtn || !chatBtn) return;
  const onPhone = phoneLayout.matches;
  const showActive = state.project && (onPhone ? document.body.dataset.pane === 'panel' : !state.sidebarCollapsed);
  document.getElementById('sidebar-tab-project').classList.toggle('active', onPhone && !showActive);
  sidebar.classList.toggle('collapsed', !!state.project && !onPhone && !!state.sidebarCollapsed);
  videosBtn.classList.toggle('active', showActive && state.sidebarActiveTab === 'videos');
  chatBtn.classList.toggle('active', showActive && state.sidebarActiveTab === 'chat');
}

// The tab stack's position is computed from the sidebar's actual rendered
// box, not assumed from a fixed 340px width -- necessary now that the
// panel is user-resizable (a hardcoded width would drift out of sync the
// moment someone drags the resize handle). Sits just outside the
// sidebar's left edge, flush against its border, in both states.
function positionSidebarToggle() {
  const stack = document.getElementById('sidebar-tabs');
  if (!stack || !state.project) { if (stack) stack.style.display = 'none'; return; }
  stack.style.display = '';
  // A phone's bar sits where app.css puts it.
  if (phoneLayout.matches) { stack.style.top = stack.style.left = ''; return; }
  const rect = sidebar.getBoundingClientRect();
  stack.style.top = `${Math.max(rect.top, 80)}px`;
  stack.style.left = `${Math.max(rect.left - stack.offsetWidth, 0)}px`;
}

new ResizeObserver(() => positionSidebarToggle()).observe(sidebar);
window.addEventListener('scroll', () => positionSidebarToggle(), { passive: true });
window.addEventListener('resize', () => positionSidebarToggle());
phoneLayout.addEventListener('change', () => { updateSidebarTabButtons(); positionSidebarToggle(); if (inNewShell()) renderMainNav(); });
// Belt-and-suspenders for the drag-resize handle specifically: a native
// CSS resize drag ends with mouseup, so this catches the final size even
// in a context where ResizeObserver doesn't fire promptly (confirmed).
document.addEventListener('mouseup', () => positionSidebarToggle());

// Custom drag-to-resize from the LEFT border -- native CSS `resize` only
// offers a bottom-right-corner handle that grows the box's RIGHT edge,
// which is wrong for a panel docked at the right side of the layout (its
// right edge is the viewport boundary; the edge that should move under
// drag is the left one, against the manage table). Width increases as the
// pointer moves left (mirrors dragging the left edge further left).
let sidebarResizeStartX = null, sidebarResizeStartWidth = null;
function startSidebarResize(ev) {
  ev.preventDefault();
  sidebarResizeStartX = ev.clientX;
  sidebarResizeStartWidth = sidebar.getBoundingClientRect().width;
  document.body.style.cursor = 'ew-resize';
  document.body.style.userSelect = 'none';
  document.addEventListener('mousemove', onSidebarResizeMove);
  document.addEventListener('mouseup', stopSidebarResize, { once: true });
}
function onSidebarResizeMove(ev) {
  if (sidebarResizeStartX === null) return;
  const delta = sidebarResizeStartX - ev.clientX;
  const newWidth = Math.min(640, Math.max(260, sidebarResizeStartWidth + delta));
  sidebar.style.width = `${newWidth}px`;
  positionSidebarToggle();
}
function stopSidebarResize() {
  sidebarResizeStartX = null;
  document.body.style.cursor = '';
  document.body.style.userSelect = '';
  document.removeEventListener('mousemove', onSidebarResizeMove);
}
// Belt-and-suspenders for the drag-resize handle specifically: a native
// CSS resize drag ends with mouseup, so this catches the final size even
// in a context where ResizeObserver doesn't fire promptly (confirmed).
document.addEventListener('mouseup', () => positionSidebarToggle());

// Same active/reviewed + title/number filtering renderListCard uses, in
// selection order -- shared so the fullscreen prev/next overlay steps
// through exactly the list the user sees in the sidebar, not the raw
// unfiltered /api/videos response.
function filteredVideoList() {
  const videos = state.videos || [];
  const filterText = (state.mediaFilter || '').trim().toLowerCase();
  return videos.filter(v => v.location === state.mediaTab)
    .filter(v => !filterText || v.title.toLowerCase().includes(filterText) ||
                 String(v.number ?? '').includes(filterText));
}

function playAdjacentVideo(dir) {
  const sel = state.selected;
  if (!sel) return;
  const list = filteredVideoList();
  const idx = list.findIndex(v => v.folder === sel.folder && v.location === sel.location);
  if (idx === -1) return;
  const next = list[idx + dir];
  if (!next) return;
  state.selected = { folder: next.folder, location: next.location, video_file: next.video_file };
  renderListCard();
  if (next.video_file) playVideo(next.folder, next.location, next.video_file);
  else { state.playerHtml = null; renderPlayerCard(); }
}

// Safari on an iPhone can't put a page element in full screen, only a
// bare <video>, which loses Prev/Next and the note box. There the player
// covers the page instead (.is-full, same look as :fullscreen). So does any
// browser that refuses full screen (the desktop app's own browser does):
// the button used to do nothing at all there. Covering the page adds a
// history entry, so the phone's back gesture closes it instead of leaving
// the tool.
function isPlayerFull(wrap) {
  return !!wrap && (document.fullscreenElement === wrap || wrap.classList.contains('is-full'));
}
function coverPageWithPlayer(wrap) {
  wrap.classList.add('is-full');
  document.body.classList.add('player-is-full');
  history.pushState({ playerFull: true }, '');
  syncPlayerBar(); pokePlayer();
}
function enterPlayerFull() {
  const wrap = document.getElementById('player-fs-wrap');
  if (!wrap) return;
  if (!wrap.requestFullscreen) { coverPageWithPlayer(wrap); return; }
  // The desktop app's browser neither grants nor refuses: the request
  // stays unanswered (seen 19 Dec 2026). So cover the page after 1 s too.
  let settled = false;
  const fallback = () => { if (!settled && !document.fullscreenElement) { settled = true; coverPageWithPlayer(wrap); } };
  const timer = setTimeout(fallback, 1000);
  wrap.requestFullscreen()
    .then(() => { clearTimeout(timer); settled = true; syncPlayerBar(); pokePlayer(); })
    .catch(() => { clearTimeout(timer); fallback(); });
}
function uncoverPage() {
  const wrap = document.getElementById('player-fs-wrap');
  if (wrap) wrap.classList.remove('is-full', 'pl-idle');
  document.body.classList.remove('player-is-full');
  syncPlayerBar();
  if (inNewShell()) setTimeout(followPlayerToTale, 0);
}
function exitPlayerFull() {
  state.player.turnedFull = false;  // closed by hand: turning back leaves it closed
  const covered = document.body.classList.contains('player-is-full');
  uncoverPage();
  if (covered && history.state && history.state.playerFull) history.back();
  if (document.fullscreenElement && document.exitFullscreen) document.exitFullscreen().catch(() => {});
}
window.addEventListener('popstate', () => { if (document.body.classList.contains('player-is-full')) uncoverPage(); });
// A reload while covered keeps that history entry, with no covered player
// to go with it: drop its mark, or the next Close steps back onto it.
if (history.state && history.state.playerFull) history.replaceState(null, '');

// ---- Player controls ---------------------------------------------------
// The tool's own control bar, always there once a video is loaded: the
// browser's bar had no frame step or slow motion (every fault on #141-144
// was found by stepping through frames outside the tool), and its full
// screen button took the bare <video> without Prev/Next. Renders are 24 fps
// (generate_dream.py's "fps" for every workflow), so one frame is 1/24 s.
const PLAYER_FPS = 24;
const PLAYER_RATES = [1, 0.5, 0.25];
const PLAYER_RATE_LABEL = { 1: '1&times;', 0.5: '&frac12;&times;', 0.25: '&frac14;&times;' };
const PL_SVG = (paths, fill) => `<svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true" ${fill
  ? 'fill="currentColor"' : 'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'}>${paths}</svg>`;
const PL_ICON = {
  play: PL_SVG('<path d="M7 4.5v15l13-7.5z"/>', true),
  pause: PL_SVG('<rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/>', true),
  back: PL_SVG('<path d="M17 5 9 12l8 7z"/><path d="M6 5v14"/>'),
  fwd: PL_SVG('<path d="m7 5 8 7-8 7z"/><path d="M18 5v14"/>'),
  loop: PL_SVG('<path d="m17 2 4 4-4 4"/><path d="M3 11v-1a4 4 0 0 1 4-4h14"/><path d="m7 22-4-4 4-4"/><path d="M21 13v1a4 4 0 0 1-4 4H3"/>'),
  note: PL_SVG('<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><path d="M8 9h8"/><path d="M8 13h5"/>'),
  full: PL_SVG('<path d="M8 3H5a2 2 0 0 0-2 2v3"/><path d="M21 8V5a2 2 0 0 0-2-2h-3"/><path d="M3 16v3a2 2 0 0 0 2 2h3"/><path d="M16 21h3a2 2 0 0 0 2-2v-3"/>'),
  unfull: PL_SVG('<path d="M8 3v3a2 2 0 0 1-2 2H3"/><path d="M21 8h-3a2 2 0 0 1-2-2V3"/><path d="M3 16h3a2 2 0 0 1 2 2v3"/><path d="M16 21v-3a2 2 0 0 1 2-2h3"/>'),
  up: PL_SVG('<path d="m18 15-6-6-6 6"/>'),
  down: PL_SVG('<path d="m6 9 6 6 6-6"/>'),
  close: PL_SVG('<path d="M18 6 6 18"/><path d="m6 6 12 12"/>'),
  sound: PL_SVG('<path d="M11 5 6 9H2v6h4l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M19 5a10 10 0 0 1 0 14"/>'),
  muted: PL_SVG('<path d="M11 5 6 9H2v6h4l5 4z"/><path d="m22 9-6 6"/><path d="m16 9 6 6"/>'),
};

// "0:14.2" -- tenths, since two frames 1/24 s apart must not read the same.
function fmtPlayerTime(t) {
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
}
function playerFrame(t) { return Math.floor(t * PLAYER_FPS + 1e-6) + 1; }
function playerVideo() { return document.querySelector('#player video'); }

// Called after every render of #player: binds the new <video> once and
// gives it the speed and loop chosen for the last one.
function bindPlayer() {
  const video = playerVideo();
  if (video && !video.dataset.bound) {
    video.dataset.bound = '1';
    video.defaultPlaybackRate = video.playbackRate = state.player.rate;
    video.loop = state.player.loop;
    video.muted = state.player.muted;
    video.volume = state.player.volume;
    for (const e of ['timeupdate', 'seeked', 'loadedmetadata', 'durationchange', 'volumechange']) video.addEventListener(e, syncPlayerBar);
    video.addEventListener('play', () => { syncPlayerBar(); pokePlayer(); });
    video.addEventListener('pause', () => { syncPlayerBar(); pokePlayer(); });
  }
  syncPlayerBar();
}

// Draws a button's icon only when it changes. The bar is synced about four
// times a second while a video plays, and an icon replaced between the press
// and the release takes the click with it: 9 of 25 presses on Pause did
// nothing (measured 26 Dec 2026).
function setPlayerIcon(button, html) {
  if (button.dataset.icon === html) return;
  button.dataset.icon = html;
  button.innerHTML = html;
}

// The slider under a finger or the mouse now: only that one is left alone while
// the video plays on. It used to be the one with the focus, which a slider keeps
// after it is let go, so its knob stood still until something else was clicked.
let playerHeld = null;
for (const e of ['pointerdown', 'touchstart']) {
  document.addEventListener(e, ev => { playerHeld = ev.target.closest && ev.target.closest('#pl-range, #pl-volume'); }, { capture: true, passive: true });
}
function releasePlayerSlider(ev) {
  // A touch the browser takes over is cancelled as a pointer while the finger
  // is still down; its own touchend follows.
  if (!playerHeld || (ev.type === 'pointercancel' && ev.pointerType === 'touch')) return;
  playerHeld = null;
  syncPlayerBar();
}
for (const e of ['pointerup', 'pointercancel', 'touchend', 'touchcancel', 'blur']) window.addEventListener(e, releasePlayerSlider);

// Writes the video's state into the bar in place: re-rendering the bar
// would cost nothing, but re-rendering #player restarts the video.
function syncPlayerBar() {
  const video = playerVideo();
  const wrap = document.getElementById('player-fs-wrap');
  if (!video || !wrap) return;
  const dur = isFinite(video.duration) ? video.duration : 0, t = video.currentTime || 0;
  const range = document.getElementById('pl-range');
  if (range && playerHeld !== range) { range.max = String(dur); range.value = String(t); }
  const fill = document.getElementById('pl-fill');
  if (fill) fill.style.width = dur ? `${Math.min(100, (t / dur) * 100)}%` : '0';
  const time = document.getElementById('pl-time');
  if (time) time.textContent = `${fmtPlayerTime(t)} \u00b7 f${playerFrame(t)}`;
  const durEl = document.getElementById('pl-dur');
  if (durEl) durEl.textContent = fmtPlayerTime(dur);
  const play = document.getElementById('pl-play');
  if (play) {
    setPlayerIcon(play, video.paused ? PL_ICON.play : PL_ICON.pause);
    play.setAttribute('aria-label', video.paused ? 'Play' : 'Pause');
    play.title = `${video.paused ? 'Play' : 'Pause'} (Space)`;
  }
  const rate = document.getElementById('pl-rate');
  if (rate) { setPlayerIcon(rate, PLAYER_RATE_LABEL[state.player.rate]); rate.classList.toggle('pl-on', state.player.rate !== 1); }
  const loop = document.getElementById('pl-loop');
  if (loop) loop.setAttribute('aria-pressed', String(state.player.loop));
  const silent = video.muted || video.volume === 0;
  const mute = document.getElementById('pl-mute');
  if (mute) {
    setPlayerIcon(mute, silent ? PL_ICON.muted : PL_ICON.sound);
    const label = playerSoundSlides() ? 'Volume' : (silent ? 'Sound on' : 'Mute');
    mute.setAttribute('aria-label', label);
    mute.title = `${label} (M)`;
  }
  const volume = document.getElementById('pl-volume');
  if (volume && playerHeld !== volume) volume.value = String(silent ? 0 : video.volume);
  const full = document.getElementById('pl-full');
  if (full) {
    const isFull = isPlayerFull(wrap);
    setPlayerIcon(full, isFull ? PL_ICON.unfull : PL_ICON.full);
    full.setAttribute('aria-label', isFull ? 'Close full screen' : 'Full screen');
    full.title = `${isFull ? 'Close full screen' : 'Full screen'} (F)`;
  }
  wrap.classList.toggle('pl-playing', !video.paused);
}

// Where the bars lie over the picture (a phone on its side) they fade 2.5 s
// after the last touch while the video plays; any touch, key or mouse move
// brings them back. Never while paused or writing a note. Elsewhere full
// screen stacks them around the picture and they stay.
let playerIdleTimer = null;
// Only a phone on its side lays the bars over the picture (app.css, same
// query), so only there do they fade. Turning the phone brings them back.
const playerOverlay = window.matchMedia('(orientation: landscape) and (max-height: 560px)');
// Turning the phone on its side with a video loaded opens full screen, and
// turning it back closes what the turn opened: sideways the small player's
// video is capped at 48% of a 375 px high screen, about 180 px (phone check
// of v1.5.2). Touch screens only, as a short window on a computer is no
// turn; and only while the player is on screen, not from the Project pane.
playerOverlay.addEventListener('change', () => {
  const wrap = document.getElementById('player-fs-wrap');
  if (playerOverlay.matches) {
    if (playerTouch.matches && wrap && state.playerHtml && !isPlayerFull(wrap) && wrap.getClientRects().length) {
      enterPlayerFull();
      state.player.turnedFull = true;
    }
  } else if (state.player.turnedFull) {
    state.player.turnedFull = false;
    if (isPlayerFull(wrap)) exitPlayerFull();
  }
  pokePlayer();
});
function pokePlayer() {
  const wrap = document.getElementById('player-fs-wrap');
  if (!wrap) return;
  wrap.classList.remove('pl-idle');
  clearTimeout(playerIdleTimer);
  playerIdleTimer = setTimeout(() => {
    const w = document.getElementById('player-fs-wrap'), v = playerVideo();
    if (w && v && isPlayerFull(w) && playerOverlay.matches && !v.paused && !state.noteOpen) w.classList.add('pl-idle');
  }, 2500);
}

function togglePlayerPlay() {
  const video = playerVideo();
  if (!video) return;
  if (video.paused) video.play().catch(() => {}); else video.pause();
}
function stepPlayer(seconds) {
  const video = playerVideo();
  if (!video) return;
  video.pause();
  const end = isFinite(video.duration) ? video.duration - 0.001 : Infinity;
  video.currentTime = Math.max(0, Math.min(end, video.currentTime + seconds));
  syncPlayerBar();
}
function cyclePlayerRate() {
  const i = PLAYER_RATES.indexOf(state.player.rate);
  state.player.rate = PLAYER_RATES[(i + 1) % PLAYER_RATES.length];
  const video = playerVideo();
  if (video) video.defaultPlaybackRate = video.playbackRate = state.player.rate;
  syncPlayerBar();
}
// On a touch screen the speaker opens the volume slider (there is no
// hover to open it, and a tap that only muted left no way to set the
// level: phone check of v1.5.2); dragging it to the bottom mutes. Safari on
// an iPhone keeps a video's volume at 1 whatever a page sets, so there the
// slider would do nothing and the speaker stays a mute button. Tested, not
// guessed from the browser's name.
const PLAYER_CAN_SET_VOLUME = (() => {
  try { const v = document.createElement('video'); v.volume = 0.5; return v.volume === 0.5; } catch (e) { return false; }
})();
const playerTouch = window.matchMedia('(hover: none)');
function playerSoundSlides() { return playerTouch.matches && PLAYER_CAN_SET_VOLUME; }
function onPlayerSoundButton() {
  if (!playerSoundSlides()) { togglePlayerMute(); return; }
  const box = document.querySelector('.pl-sound');
  if (!box) return;
  const open = box.classList.toggle('pl-sound-open');
  document.getElementById('pl-mute').setAttribute('aria-expanded', String(open));
}
document.addEventListener('pointerdown', (ev) => {
  const open = document.querySelector('.pl-sound.pl-sound-open');
  if (open && !ev.target.closest('.pl-sound')) {
    open.classList.remove('pl-sound-open');
    document.getElementById('pl-mute').setAttribute('aria-expanded', 'false');
  }
});
// Unmuting at volume 0 would still be silent, so it comes back at full.
function togglePlayerMute() {
  state.player.muted = !state.player.muted;
  if (!state.player.muted && state.player.volume === 0) state.player.volume = 1;
  const video = playerVideo();
  if (video) { video.muted = state.player.muted; video.volume = state.player.volume; }
  syncPlayerBar();
}
function setPlayerVolume(value) {
  state.player.volume = value;
  state.player.muted = value === 0;
  const video = playerVideo();
  if (video) { video.volume = value; video.muted = state.player.muted; }
  syncPlayerBar();
}
function togglePlayerLoop() {
  state.player.loop = !state.player.loop;
  const video = playerVideo();
  if (video) video.loop = state.player.loop;
  syncPlayerBar();
}
// The note starts with the moment it is about, so the rewrite (and you,
// later) know which frame "the tail grows out of its face" means.
function openPlayerNote() {
  const video = playerVideo();
  if (!video) return;
  video.pause();
  const t = video.currentTime || 0;
  state.noteOpen = true;
  state.fsFeedbackReview = null;
  updateFsOverlay();
  const input = document.getElementById('fs-feedback-input');
  if (input) {
    input.value = `At ${fmtPlayerTime(t)} (frame ${playerFrame(t)}): `;
    input.focus();
    input.selectionStart = input.selectionEnd = input.value.length;
  }
}
function closePlayerNote() {
  state.noteOpen = false;
  state.fsFeedbackReview = null;
  updateFsOverlay();
  pokePlayer();
}

// Keys while the player has the focus (a click anywhere in it gives it the
// focus). Not while typing a note: those keys are letters there.
const PLAYER_KEYS = {
  ' ': togglePlayerPlay, k: togglePlayerPlay,
  arrowleft: () => stepPlayer(-1 / PLAYER_FPS), ',': () => stepPlayer(-1 / PLAYER_FPS),
  arrowright: () => stepPlayer(1 / PLAYER_FPS), '.': () => stepPlayer(1 / PLAYER_FPS),
  j: () => stepPlayer(-1), l: () => stepPlayer(1),
  arrowup: () => playAdjacentVideo(-1), arrowdown: () => playAdjacentVideo(1),
  f: () => (isPlayerFull(document.getElementById('player-fs-wrap')) ? exitPlayerFull() : enterPlayerFull()),
  n: openPlayerNote, m: togglePlayerMute,
};
function onPlayerKeydown(ev) {
  if (!ev.target.closest || !ev.target.closest('#player-fs-wrap')) return;
  if (ev.target.matches('textarea, input:not([type=range])') || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const act = PLAYER_KEYS[ev.key.toLowerCase()];
  if (!act) return;
  ev.preventDefault();
  act();
  pokePlayer();
}

// Swipe up or down on the video in full screen for the next or previous
// video, as in Shorts. A tap plays or pauses; in full screen, a tap while
// the bars are hidden only brings them back.
let playerPointer = null, playerSwipedAt = 0;
function onPlayerPointerDown(ev) {
  if (!ev.target.closest('#player')) return;
  playerPointer = { x: ev.clientX, y: ev.clientY };
}
function onPlayerPointerUp(ev) {
  const start = playerPointer;
  playerPointer = null;
  if (!start) return;
  const dx = ev.clientX - start.x, dy = ev.clientY - start.y;
  const wrap = document.getElementById('player-fs-wrap');
  if (isPlayerFull(wrap) && Math.abs(dy) > 60 && Math.abs(dy) > Math.abs(dx)) {
    playerSwipedAt = Date.now();
    playAdjacentVideo(dy < 0 ? 1 : -1);
  }
}
// A tap always plays or pauses, also while the bars have faded: a review
// taps to stop AT this moment, and a first tap that only brought the bars
// back made every pause take two (phone check of v1.5.0). Pausing brings
// the bars back anyway.
function onPlayerVideoClick() {
  if (Date.now() - playerSwipedAt < 400) return;
  const video = playerVideo();
  const willPlay = !!video && video.paused;
  togglePlayerPlay();
  pokePlayer();
  if (video) flashPlayerTap(willPlay ? PL_ICON.play : PL_ICON.pause);
}
// The play or pause icon in the middle of the picture for a moment: held,
// then a 200 ms fade. Opacity only, nothing moves.
function flashPlayerTap(icon) {
  const box = document.getElementById('player');
  if (!box) return;
  let tap = box.querySelector('.pl-tap');
  if (!tap) { tap = document.createElement('div'); tap.className = 'pl-tap'; tap.setAttribute('aria-hidden', 'true'); box.appendChild(tap); }
  tap.innerHTML = icon;
  if (tap.animate) tap.animate([{ opacity: 1 }, { opacity: 1, offset: 0.4 }, { opacity: 0 }], { duration: 350, easing: 'ease-out' });
}

// The <video> has no browser controls, but a browser shortcut can still
// put the bare <video> in full screen, without the tool's bar. Then move
// full screen to the wrapper instead. Leaving full screen by the browser's
// own way (Esc) also has to bring the bars back and swap the bar's icon.
document.addEventListener('fullscreenchange', () => {
  const fsEl = document.fullscreenElement;
  const video = document.querySelector('#player video');
  if (fsEl && video && fsEl === video) {
    document.exitFullscreen().then(() => {
      const wrap = document.getElementById('player-fs-wrap');
      if (wrap && wrap.requestFullscreen) wrap.requestFullscreen().catch(() => {});
    }).catch(() => {});
  }
  const wrap = document.getElementById('player-fs-wrap');
  if (wrap && !isPlayerFull(wrap)) wrap.classList.remove('pl-idle');
  syncPlayerBar();
});

// The player's top line, control bar, note box and status, shared by
// renderPlayerCard (full render, and its in-place-during-fullscreen
// branch) and updateFsOverlay (the lightweight path used when only these
// changed -- e.g. opening the note box -- and the video itself must NOT be
// touched, or the browser restarts/rebuffers it from scratch). Kept as its
// own function purely so those two callers can't drift out of sync.
// The same top line and bar serve the small player and full screen; CSS
// stacks them around the video in full screen and shows the close button
// and Approve there. Delete stays out of full screen: it cannot be undone.
function buildFsOverlayHtml() {
  const sel = state.selected;
  const list = sel ? filteredVideoList() : [];
  const idx = sel ? list.findIndex(v => v.folder === sel.folder && v.location === sel.location) : -1;
  const v = selectedVideo();
  const has = !!(sel && state.playerHtml);
  const name = v ? `${v.number != null ? '#' + v.number + ' ' : ''}${esc(v.title)}` : (sel ? esc(sel.folder) : '');
  const topLine = has ? `
    <div class="pl-top">
      <button type="button" class="pl-btn pl-close" data-action="fs-exit" aria-label="Close full screen" title="Close full screen (Esc)">${PL_ICON.close}</button>
      <div class="pl-title">
        <div class="pl-name">${name}</div>
        <div class="pl-pos">${idx + 1} of ${list.length}${state.reservePlaying ? ' &middot; an earlier take' : ''}</div>
      </div>
      ${sel.location === 'active' ? '<button type="button" class="pl-approve" data-action="fs-move" title="Moves it to Reviewed and plays the next video. Nothing is uploaded.">Approve</button>' : ''}
      <button type="button" class="pl-btn" data-action="fs-prev" ${idx <= 0 ? 'disabled' : ''} aria-label="Previous video" title="Previous video (&uarr;)">${PL_ICON.up}</button>
      <button type="button" class="pl-btn" data-action="fs-next" ${idx === -1 || idx >= list.length - 1 ? 'disabled' : ''} aria-label="Next video" title="Next video (&darr;)">${PL_ICON.down}</button>
    </div>` : '';
  // The buttons' icons and labels are filled in by syncPlayerBar, which
  // runs on every change of the video's state.
  const bar = has ? `
    <div class="pl-bar">
      <div class="pl-scrub-row">
        <span class="pl-time" id="pl-time"></span>
        <div class="pl-scrub">
          <div class="pl-rail"></div><div class="pl-fill" id="pl-fill"></div>
          <input type="range" id="pl-range" min="0" max="0" step="${(1 / PLAYER_FPS).toFixed(4)}" value="0" aria-label="Position in the video">
        </div>
        <span class="pl-dur" id="pl-dur"></span>
        <span class="pl-sound">
          <button type="button" class="pl-btn pl-mute" id="pl-mute" data-action="pl-mute" aria-label="Mute">${PL_ICON.sound}</button>
          <input type="range" class="pl-volume" id="pl-volume" min="0" max="1" step="0.05" value="1" aria-label="Volume">
        </span>
      </div>
      <div class="pl-buttons">
        <div class="pl-group">
          <button type="button" class="pl-btn" data-action="pl-back" aria-label="One frame back" title="One frame back (&larr;)">${PL_ICON.back}</button>
          <button type="button" class="pl-btn pl-play" id="pl-play" data-action="pl-play" aria-label="Play">${PL_ICON.play}</button>
          <button type="button" class="pl-btn" data-action="pl-fwd" aria-label="One frame forward" title="One frame forward (&rarr;)">${PL_ICON.fwd}</button>
        </div>
        <div class="pl-group">
          <button type="button" class="pl-btn" id="pl-rate" data-action="pl-rate" aria-label="Speed" title="Speed: 1&times;, &frac12;&times;, &frac14;&times;">1&times;</button>
          <button type="button" class="pl-btn" id="pl-loop" data-action="pl-loop" aria-pressed="true" aria-label="Loop" title="Loop">${PL_ICON.loop}</button>
          <button type="button" class="pl-btn" data-action="pl-note" aria-label="Note at this moment" title="Note at this moment (N)">${PL_ICON.note}</button>
          <button type="button" class="pl-btn" id="pl-full" data-action="pl-full" aria-label="Full screen">${PL_ICON.full}</button>
        </div>
      </div>
    </div>` : '';
  // The note box: opened by the bar's Note button (openPlayerNote), in the
  // small player and in full screen alike -- a modal can't be used, since
  // confirmModal/promptModal append to document.body, outside the
  // fullscreened element's subtree, where the Fullscreen API won't paint
  // it. Until 1.5.0 it hid behind a "Review mode" switch in full screen
  // only; the controls needing a mode first was the complaint.
  // Branches on state.fsFeedbackReview: null shows the plain note
  // textarea (the starting point); set shows the propose/accept/
  // retry/refine loop -- see runInlineFeedbackPreview/
  // acceptInlineFeedback. feedbackChatLogHtml renders the actual
  // scrollable conversation (summary/model per attempt, or a spinner
  // while generating), shared with the modal version so the two can't
  // drift out of sync with each other. A single-line overlay strip
  // wasn't enough room once there's a multi-sentence summary AND
  // buttons AND a refine box all at once -- this is a proper (if
  // compact) chat panel instead, scrolling within its own bounded
  // height rather than fighting the video/controls for space.
  // Direct children of .player-fs-feedback (a column flex container --
  // see its own CSS) instead of an extra row-inside-column wrapper div,
  // which was fragile: a plain-flex nested layout collapsed to a tiny
  // unstyled corner blob during the very first "generating" render
  // (confirmed via screenshot) instead of the intended full-width panel.
  const fsReviewActionsHtml = (state.fsFeedbackReview && !state.fsFeedbackReview.generating) ? `
    <div class="gap-3 row">
      <button data-action="fs-review-retry" type="button">Try again</button>
      <button data-action="fs-review-accept" type="button" class="btn-primary" ${state.fsFeedbackReview.content ? '' : 'disabled'}
              title="${state.fsFeedbackReview.content ? 'Write this revision and queue its render' : 'Nothing to accept yet -- this was advice, not a proposed change. Reply below (e.g. \'do that\') to actually request the revision, then Accept.'}">Accept</button>
    </div>` : '';
  const feedbackReviewBody = state.fsFeedbackReview ? `
      <div class="chat-log" id="fs-review-chat-log">${feedbackChatLogHtml(state.fsFeedbackReview, fsReviewActionsHtml)}</div>
      ${!state.fsFeedbackReview.generating ? `
        <div class="gap-3 items-start row">
          <textarea id="fs-review-refine-input" rows="2" class="flex-1 text-sm" spellcheck="true"
                    onkeydown="onFeedbackTextareaKeydown(event, submitInlineRefine)"
                    placeholder="${state.fsFeedbackReview.kind === 'advice' ? 'Reply -- e.g. \'do that\' to have it make the change...' : 'Not quite -- add more direction and try again...'}"></textarea>
          <button data-action="fs-review-refine" type="button">${state.fsFeedbackReview.kind === 'advice' ? 'Reply' : 'Refine'}</button>
        </div>` : ''}`
    : `
      <textarea id="fs-feedback-input" rows="2" class="text-sm" spellcheck="true"
                onkeydown="onFeedbackTextareaKeydown(event, submitInlineFeedback)"
                placeholder="What is wrong at this moment? The AI will propose a revision for you to review before anything renders."></textarea>
      <div class="pl-note-actions">
        <button type="button" class="pl-text-btn" data-action="pl-note-cancel">Close</button>
        <button type="button" class="btn-primary" data-action="fs-feedback-submit" title="Ask the AI to propose a revision -- nothing renders until you review and Accept it.">Send</button>
      </div>`;
  const feedbackInline = (has && state.noteOpen) ? `
    <div class="player-fs-feedback" id="fs-feedback-inline">
      <div class="pl-note-head"><span>Note on this video</span>
        ${state.fsFeedbackReview ? `<button type="button" class="pl-text-btn" data-action="pl-note-cancel" ${state.fsFeedbackReview.generating ? 'disabled' : ''}>Close</button>` : ''}</div>
      ${feedbackReviewBody}</div>` : '';
  // Empty/hidden placeholder, filled in and shown/hidden by
  // pollFeedbackQueueOnce() -- a corner overlay ON the video (see
  // .player-status-overlay's own CSS comment), kept inside
  // player-fs-wrap (not the manage row below) so it's visible during
  // fullscreen too, and NOT gated to the note box like feedbackInline
  // above -- render status is worth showing with the box closed.
  const feedbackBanner = '<div id="feedback-queue-banner" class="player-status-overlay"></div>';
  return { topLine, bar, feedbackInline, feedbackBanner };
}

// Patches ONLY the overlay elements (top line, control bar, note box,
// status banner) inside player-fs-wrap, in place -- never touches #player,
// so the <video> element is never recreated and playback isn't
// interrupted. Used for changes that don't involve a different video, like
// opening the note box; renderPlayerCard's own in-place-fullscreen branch
// (below) additionally updates #player for the cases where the video
// itself DID change (Prev/Next).
function updateFsOverlay() {
  const wrap = document.getElementById('player-fs-wrap');
  if (!wrap) return;
  const { topLine, bar, feedbackInline, feedbackBanner } = buildFsOverlayHtml();
  const swap = (selector, html, place) => {
    const el = wrap.querySelector(selector);
    if (el) el.outerHTML = html || '';
    else if (html) place(html);
  };
  swap('.pl-top', topLine, html => wrap.insertAdjacentHTML('afterbegin', html));
  swap('.pl-bar', bar, html => document.getElementById('player').insertAdjacentHTML('afterend', html));
  swap('#fs-feedback-inline', feedbackInline, html => (wrap.querySelector('.pl-bar') || document.getElementById('player')).insertAdjacentHTML('afterend', html));
  if (!wrap.querySelector('#feedback-queue-banner')) wrap.insertAdjacentHTML('beforeend', feedbackBanner);
  syncPlayerBar();
}

// "18 Dec, 22:40" in the viewer's own time zone.
function fmtWhen(iso) {
  return iso ? new Date(iso).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }) : 'unknown date';
}

// What a video was made with: its workflow, model and seeds. Older videos
// have no record of the first two, and then nothing is said.
function madeByHtml(v) {
  const by = (v && v.made_by) || {}, models = by.models || [];
  return [by.workflow && `Workflow: ${esc(by.workflow)}`,
          models.length && `Model${models.length > 1 ? 's' : ''}: ${models.map(esc).join(', ')}`,
          v && v.seeds && `Seeds: ${v.seeds.map(n => esc(String(n))).join(', ')}`]
    .filter(Boolean).map(line => `<div class="muted text-sm made-by">${line}</div>`).join('');
}

// The reserve (dream_step.stage_reserve onwards): earlier videos of this
// Tale that a re-render replaced. The current one heads the list, so
// "which am I watching" and "what would come back" are answered in one place.
function reserveHtml(v) {
  if (!v || !(v.reserve || []).length) return '';
  const playing = state.reservePlaying;
  const row = (id, when, made, buttons) => `
    <li class="reserve-item${(playing || '') === id ? ' selected' : ''}">
      <div class="reserve-what">
        <div>${id ? 'Rendered' : 'Current, rendered'} ${esc(when)}</div>
        ${madeByHtml(made)}
      </div>
      <div class="row">${buttons}</div>
    </li>`;
  return `
    <section class="reserve" aria-label="Reserve">
      <h4>Reserve <span class="muted">${v.reserve.length} kept</span></h4>
      <ul>
        ${row('', fmtWhen(v.rendered_at), v, playing ? '<button data-action="reserve-current">Play</button>' : '')}
        ${v.reserve.map(r => row(r.id, fmtWhen(r.rendered_at), r, `
          <button data-action="reserve-play" data-id="${esc(r.id)}">Play</button>
          <button data-action="reserve-restore" data-id="${esc(r.id)}">Restore</button>
          <button data-action="reserve-delete" data-id="${esc(r.id)}" aria-label="Remove the video rendered ${esc(fmtWhen(r.rendered_at))}">Remove</button>`)).join('')}
      </ul>
    </section>`;
}

// An uploaded Tale's page: the player shows the server's copy. Delete stays
// where it always is, under the video, but deletes only that copy (the
// script and the record stay); YouTube keeps the video.
function selectedTaleUploaded() {
  const v = selectedVideo();
  if (!v || state.view !== 'tales' || !inNewShell() || !state.tales || !state.tales.rows) return false;
  const row = state.tales.rows.find(r => r.number === v.number);
  return !!row && taleStage(row) === 'published';
}

function renderPlayerCard() {
  const sel = state.selected;
  const manage = sel && selectedTaleUploaded()
    ? `<div class="mt-5 row"><span class="flex-1"></span>
        <button data-action="remove-local" class="btn-danger" title="Deletes the copy on the server. YouTube keeps the video.">Delete server copy</button>
      </div>
      <p class="muted text-sm mt-3 tp-source">Playing the copy on the server. The video is also on YouTube.</p>`
    : sel ? `
    <div class="mt-5 row">
      ${sel.location === 'active'
        ? '<button data-action="move" class="btn-primary" title="Moves it to Reviewed. Nothing is uploaded.">Approve</button>'
        : '<button data-action="move" title="Moves it back to Active, to be watched again">Back to Active</button>'}
      ${selectedVideo() && selectedVideo().number_owner ? `<button data-action="retitle" title="Same Tale, corrected title: rename this video to the row's title">Rename</button>
      <button data-action="renumber" title="The row now holds another idea: give this video a row with no video, or a new row at the end">Renumber</button>` : ''}
      <span class="flex-1"></span>
      <button data-action="delete" class="btn-danger">Delete</button>
    </div>
    ${selectedVideo() && selectedVideo().number_owner ? `<p class="muted text-sm">#${selectedVideo().number}'s row is now titled ${esc(selectedVideo().number_owner)}, so this video can't be uploaded or rendered again under it. Rename it if it is the same Tale with a corrected title; Renumber it if the row now holds another idea.</p>` : ''}
    ${selectedVideo() && !(selectedVideo().reserve || []).length ? madeByHtml(selectedVideo()) : ''}
    ${reserveHtml(selectedVideo())}` : '';
  const { topLine, bar, feedbackInline, feedbackBanner } = buildFsOverlayHtml();

  // Replacing player-fs-wrap's own innerHTML (or its parent's, which
  // destroys and recreates this exact node) immediately exits
  // fullscreen -- the Fullscreen API ends the instant its element
  // leaves the DOM, even briefly. While actually fullscreen, update
  // only player-fs-wrap's CONTENTS in place (same live node, never
  // replaced) instead of re-rendering the whole card -- this is what
  // lets prev/next/move stay in fullscreen instead of silently kicking
  // the user out on every click. The h3/manage row outside
  // player-fs-wrap aren't visible during fullscreen anyway (the
  // Fullscreen API only renders the fullscreened element's own
  // subtree), so nothing is lost by leaving them untouched here.
  const wrap = document.getElementById('player-fs-wrap');
  // A row with no video file has nothing to show full screen, and no bar
  // to close it with: leave full screen and render the card as usual.
  if (isPlayerFull(wrap) && !state.playerHtml) exitPlayerFull();
  else if (isPlayerFull(wrap)) {
    document.getElementById('player').innerHTML = state.playerHtml;
    updateFsOverlay();
    bindPlayer();
    // Navigating Prev/Next while actually fullscreen goes through THIS
    // branch, not the full-render one below (which already calls this)
    // -- without it, the status overlay would keep showing the PREVIOUS
    // video's status for up to 3s (or never start polling at all, if it
    // had gone idle) instead of immediately reflecting whatever's now
    // on screen.
    pollFeedbackQueueOnce();
    return;
  }

  document.getElementById('sidebar-player-card').innerHTML = `
    ${state.playerHtml ? '' : '<h3>Player</h3>'}
    <div class="player-fs-wrap${state.playerHtml ? ' has-video' : ''}" id="player-fs-wrap" ${state.playerHtml ? 'tabindex="0" aria-label="Video player"' : ''}>
      ${topLine}
      <div id="player">${state.playerHtml || '<div class="muted">select a video below to play</div>'}</div>
      ${bar}
      ${feedbackInline}
      ${feedbackBanner}
    </div>
    ${manage}`;
  bindPlayer();
  pollFeedbackQueueOnce();
}

// Tabbed Active/Reviewed list in a fixed-height scroll region with a
// filter box -- a straight stacked list of every render (a couple hundred
// once a project's been going a while), each with its own Move/Delete
// pair, made the whole page balloon and buried the controls that actually
// mattered under noise. Each row is just a title now -- click it to select
// (and play); Move/Delete (in the player card) act on whichever one is
// currently selected, so they exist once instead of once per row.
function renderListCard() {
  const videos = state.videos || [];
  const counts = { active: 0, reviewed: 0 };
  for (const v of videos) counts[v.location]++;
  const filterText = state.mediaFilter.trim().toLowerCase();
  const list = videos.filter(v => v.location === state.mediaTab)
    .filter(v => !filterText || v.title.toLowerCase().includes(filterText) ||
                 String(v.number ?? '').includes(filterText));
  const sel = state.selected;

  // Folder/file names can contain apostrophes ("Loris's"), which
  // encodeURIComponent does NOT escape -- embedding them straight into an
  // inline onclick="...('...')" attribute string breaks out of the quotes
  // and corrupts the handler. data-* attributes + one delegated listener
  // (below) sidestep the whole quoting problem instead.
  const item = v => `
    <div class="video-item${sel && sel.folder === v.folder && sel.location === v.location ? ' selected' : ''}"
         data-folder="${esc(v.folder)}" data-location="${v.location}" data-video="${esc(v.video_file || '')}">
      <div class="video-title">${v.number != null ? '#' + v.number + ' ' : ''}${esc(v.title)}</div>
      ${v.video_file ? '' : '<div class="muted">no video file</div>'}
      ${v.number_owner ? `<div class="muted text-sm">#${v.number} is now ${esc(v.number_owner)}</div>` : ''}
    </div>`;

  const listCard = document.getElementById('sidebar-list-card');
  if (!listCard) return;   // the new layout has no list: Tales is the list
  listCard.innerHTML = `
    <div class="row" id="media-tabs">
      <button class="${state.mediaTab === 'active' ? 'active' : ''}" data-tab="active">Active (${counts.active || 0})</button>
      <button class="${state.mediaTab === 'reviewed' ? 'active' : ''}" data-tab="reviewed">Reviewed (${counts.reviewed || 0})</button>
    </div>
    <input id="media-filter" placeholder="Filter by title or number" value="${esc(state.mediaFilter)}">
    <div class="video-list">${list.length ? list.map(item).join('') : '<div class="muted">none</div>'}</div>
    <div class="mt-5 row"><button data-action="check-list" title="Compare the tool's list of rendered videos with the videos really in Active and Reviewed, and fix what is out of step">Check video list</button></div>`;
}

// Help chat -- its own sidebar tab (see selectSidebarTab), not nested
// under the video panel. The agent can read/discuss/draft everything in
// the tool (spec content, Creative fields, golden rules, video list) and
// can save reversible content edits (Creative fields, golden rules)
// directly -- see chat_with_agent's CHAT_BASE_TOOLS in dream_step.py.
// Destructive/expensive actions (deleting a video, starting a render)
// are never executed from a tool call itself: the tool only registers a
// pending_action token (see h_chat's propose_* closures in web_ui.py),
// surfaced here as an explicit Confirm/Cancel choice -- confirmChatAction
// below is the only path that actually runs one. Spec-field "proposals"
// are the oldest/lowest-risk case of the same idea: they only ever
// populate the matching row's cells after an explicit Apply click, never
// written to disk directly -- the Manage tab's own primary button
// (already the only thing that writes specs) is still required
// afterward, same as any other edit.
if (state.chatHistory === undefined) state.chatHistory = [];

async function renderChatCard() {
  const el = document.getElementById('chat-card');
  if (!el) return;
  el.innerHTML = `
    <h3>Chat</h3>
    <div class="mb-4 row">
      <select id="chat-model-name" class="w-auto" aria-label="Chat with" onchange="state.chatPick = this.value"></select>
    </div>
    <div id="chat-log" class="chat-log"></div>
    <div class="mt-4 items-start row">
      <textarea id="chat-input" rows="2" placeholder="Ask about the tool, or ask it to draft fields for a number already loaded in the table..." class="flex-1" onkeydown="onChatInputKeydown(event)"></textarea>
      <button id="chat-send-btn" class="btn-primary" onclick="sendChatMessage()">Send</button>
    </div>`;
  renderChatLog();
  onChatBackendChange();
}

// Starts with whoever writes (Settings, Write with). Another one holds
// while the page is open.
async function onChatBackendChange() {
  const sel = document.getElementById('chat-model-name');
  sel.innerHTML = '<option value="">Loading models...</option>';
  try {
    const [config, key] = await Promise.all([api('GET', '/api/config'), api('GET', '/api/gemini/key-status').catch(() => ({}))]);
    const data = await api('GET', `/api/config/ollama-models?url=${encodeURIComponent(config.ollama_url)}`);
    const local = data.ok && data.models.length ? data.models : [config.creative_model].filter(Boolean);
    const gemini = key.present && key.enabled ? [config.gemini_text_model || ''] : [];
    const options = [...gemini.map(m => [`gemini:${m}`, `Gemini (billed)${m ? ` · ${m}` : ''}`]), ...local.map(m => [`ollama:${m}`, `Ollama · ${m}`])];
    const wanted = state.chatPick || (config.creative_backend === 'gemini' && gemini.length ? options[0][0]
      : `ollama:${findModelMatch(local, config.creative_model) || local[0] || ''}`);
    sel.innerHTML = options.map(([v, label]) => `<option value="${esc(v)}"${v === wanted ? ' selected' : ''}>${esc(label)}</option>`).join('')
      || '<option value="">No AI set up</option>';
  } catch (e) {
    sel.innerHTML = '<option value="">Could not load models</option>';
  }
}

function onChatInputKeydown(ev) {
  if (ev.key === 'Enter' && !ev.shiftKey) {
    ev.preventDefault();
    sendChatMessage();
  }
}

function renderChatLog() {
  const log = document.getElementById('chat-log');
  if (!log) return;
  log.innerHTML = state.chatHistory.map((m, i) => {
    if (m.role === 'user') return `<div class="chat-msg chat-user">${esc(m.text)}</div>`;
    const proposals = m.proposals || [];
    const proposalsHtml = proposals.length ? `
      <div class="chat-proposals">
        <div class="muted">Proposed changes:</div>
        <ul>${proposals.map(p => `<li>#${esc(p.number)} <strong>${esc(p.field)}</strong>: ${esc(String(p.value || '').slice(0, 70))}${String(p.value || '').length > 70 ? '…' : ''}</li>`).join('')}</ul>
        <button onclick="applyChatProposals(${i})">Apply to table</button>
      </div>` : '';
    // pendingAction: a destructive/expensive action the AI proposed on
    // THIS message -- resolved (confirmed/cancelled) clears it so old
    // messages in the log don't keep showing a stale, already-decided
    // Confirm button (see confirmChatAction/cancelChatAction below).
    const pa = m.pendingAction;
    const pendingHtml = pa && !pa.resolved ? `
      <div class="chat-proposals" style="border-color:var(--warning, #c8860a)">
        <div class="muted">${esc(pa.description)}</div>
        <div class="mt-3 gap-4 row">
          <button onclick="cancelChatAction(${i})">Cancel</button>
          <button class="btn-primary" onclick="confirmChatAction(${i})">Confirm</button>
        </div>
      </div>` : (pa && pa.resolved ? `<div class="mt-3 muted">${esc(pa.resolved)}</div>` : '');
    return `<div class="chat-msg chat-assistant">${esc(m.text)}${proposalsHtml}${pendingHtml}</div>`;
  }).join('');
  log.scrollTop = log.scrollHeight;
}

async function confirmChatAction(msgIndex) {
  const msg = state.chatHistory[msgIndex];
  const pa = msg && msg.pendingAction;
  if (!pa || pa.resolved) return;
  try {
    const result = await api('POST', '/api/chat/confirm-action', { project: state.project, token: pa.token });
    pa.resolved = result.message || 'Done.';
  } catch (e) {
    pa.resolved = 'ERROR: ' + e.message;
  }
  renderChatLog();
}

function cancelChatAction(msgIndex) {
  const msg = state.chatHistory[msgIndex];
  const pa = msg && msg.pendingAction;
  if (!pa || pa.resolved) return;
  pa.resolved = 'Cancelled.';
  renderChatLog();
}

async function sendChatMessage() {
  const input = document.getElementById('chat-input');
  const text = input.value.trim();
  if (!text) return;
  const picked = document.getElementById('chat-model-name').value, at = picked.indexOf(':');
  const model = picked.slice(0, Math.max(at, 0)), modelName = picked.slice(at + 1);
  const historyForRequest = state.chatHistory.map(m => ({ role: m.role, text: m.text }));
  state.chatHistory.push({ role: 'user', text });
  input.value = '';
  renderChatLog();
  const sendBtn = document.getElementById('chat-send-btn');
  sendBtn.disabled = true;
  sendBtn.textContent = '...';
  try {
    const numbers = (state.manageRows || []).map(r => r.number).join(',');
    const data = await api('POST', '/api/chat', {
      project: state.project, message: text, history: historyForRequest, model, model_name: modelName, numbers,
    });
    state.chatHistory.push({ role: 'assistant', text: data.reply, proposals: data.proposals || [],
                              pendingAction: data.pending_action || null });
  } catch (e) {
    state.chatHistory.push({ role: 'assistant', text: 'ERROR: ' + e.message, proposals: [] });
  }
  sendBtn.disabled = false;
  sendBtn.textContent = 'Send';
  renderChatLog();
}

// Applies one message's proposals into the manage table's live cells --
// exactly as if the human had typed them. Nothing here writes to disk;
// the Manage tab's own primary button (Auto-generate missing content /
// Render video, see updateManagePrimaryButton) is still the only path
// that does.
function applyChatProposals(msgIndex) {
  const msg = state.chatHistory[msgIndex];
  if (!msg || !msg.proposals) return;
  let applied = 0;
  const skipped = [];
  msg.proposals.forEach(p => {
    const tr = document.querySelector(`tr[data-number="${p.number}"]`);
    if (!tr) { skipped.push(`#${p.number} (not loaded in the table)`); return; }
    if (applyFieldToRow(tr, p.field, p.value)) applied++;
    else skipped.push(`#${p.number} ${p.field}`);
  });
  updateManagePrimaryButton();
  updateManageRevertButtons();
  alert(`Applied ${applied} field(s) into the table.${skipped.length ? '\n\nSkipped: ' + skipped.join(', ') : ''}\n\nReview the changes in the table below, then click the button under it to save.`);
}

function applyFieldToRow(tr, field, value) {
  value = value == null ? '' : String(value);
  if (field === 'tags' || field === 'negative_prompt') {
    const container = tr.querySelector(`.mf-tags-pills[data-field="${field}"]`);
    if (!container) return false;
    const input = container.querySelector('.mf-tags-input');
    container.querySelectorAll('.mf-tag-pill').forEach(p => p.remove());
    const items = value.split(',').map(t => t.trim()).filter(Boolean);
    input.insertAdjacentHTML('beforebegin', items.map(tagPillHtml).join(''));
    return true;
  }
  if (field === 'type') {
    const sel = tr.querySelector('.mf-type');
    // A workflow, or only a type (the chat): the one it has, the default, or
    // the one the menus offer for that type.
    if (!sel) return false;
    const of = [sel.value, state.defaultWorkflow, ...[...workflowList()].sort((a, b) => b.offered - a.offered).map(w => w.id)];
    const id = workflowById(value) ? value : of.find(x => (workflowById(x) || {}).type === value);
    if (!id) return false;
    sel.value = id;
    renderManageRowSlots(parseInt(tr.dataset.number, 10));
    return true;
  }
  const td = tr.querySelector(`td[data-field="${field}"]`);
  if (!td) return false;
  td.dataset.value = value;
  td.innerHTML = manageCellPreviewHtml(value, field);
  return true;
}

function onMediaClick(ev) {
  const tabBtn = ev.target.closest('button[data-tab]');
  if (tabBtn) { state.mediaTab = tabBtn.dataset.tab; renderListCard(); return; }
  const actionBtn = ev.target.closest('button[data-action]');
  if (actionBtn) {
    const action = actionBtn.dataset.action;
    if (action === 'move') moveVideo(state.selected.folder, state.selected.location);
    else if (action === 'fs-move') approveInFull();
    else if (action === 'delete') deleteVideo(state.selected.folder, state.selected.location);
    else if (action === 'remove-local') removeLocalVideo(selectedVideo().number);
    else if (action === 'renumber') renumberVideo(state.selected.folder, state.selected.location);
    else if (action === 'retitle') retitleVideo(state.selected.folder, state.selected.location);
    else if (action === 'check-list') checkVideoList();
    else if (action === 'reserve-current') playVideo(state.selected.folder, state.selected.location, state.selected.video_file);
    else if (action === 'reserve-play') playVideo(state.selected.folder, state.selected.location, state.selected.video_file, actionBtn.dataset.id);
    else if (action === 'reserve-restore') restoreReserve(actionBtn.dataset.id);
    else if (action === 'reserve-delete') removeReserve(actionBtn.dataset.id);
    // The player's own bar. pokePlayer: any press brings the bars back
    // in full screen and restarts their 2.5 s fade.
    else if (action === 'pl-play') { togglePlayerPlay(); pokePlayer(); }
    else if (action === 'pl-back') { stepPlayer(-1 / PLAYER_FPS); pokePlayer(); }
    else if (action === 'pl-fwd') { stepPlayer(1 / PLAYER_FPS); pokePlayer(); }
    else if (action === 'pl-rate') { cyclePlayerRate(); pokePlayer(); }
    else if (action === 'pl-loop') { togglePlayerLoop(); pokePlayer(); }
    else if (action === 'pl-mute') { onPlayerSoundButton(); pokePlayer(); }
    else if (action === 'pl-note') openPlayerNote();
    else if (action === 'pl-note-cancel') closePlayerNote();
    else if (action === 'pl-full') { if (isPlayerFull(document.getElementById('player-fs-wrap'))) exitPlayerFull(); else enterPlayerFull(); }
    else if (action === 'fs-feedback-submit') submitInlineFeedback();
    else if (action === 'fs-review-retry') runInlineFeedbackPreview(state.fsFeedbackReview.note, null);
    else if (action === 'fs-review-refine') submitInlineRefine();
    else if (action === 'fs-review-accept') acceptInlineFeedback();
    else if (action === 'fs-exit') exitPlayerFull();
    else if (action === 'fs-prev') playAdjacentVideo(-1);
    else if (action === 'fs-next') playAdjacentVideo(1);
    return;
  }
  if (ev.target.closest('#player video')) { onPlayerVideoClick(); return; }
  const row = ev.target.closest('.video-item');
  if (!row) return;
  const folder = row.dataset.folder, location = row.dataset.location, video = row.dataset.video;
  state.selected = { folder, location, video_file: video };
  renderListCard(); // just to move the "selected" highlight -- player card handled below
  if (video) playVideo(folder, location, video);
  else { state.playerHtml = null; state.reservePlaying = null; renderPlayerCard(); }
  // The player is above the list on a phone, so it can be off screen.
  if (phoneLayout.matches) window.scrollTo(0, 0);
}
// The player sits in the side panel (classic layout) or on a Tale's page.
const onTaleVideo = handler => ev => { if (ev.target.closest && ev.target.closest('#tale-page .tp-video')) handler(ev); };
sidebar.addEventListener('click', onMediaClick);
app.addEventListener('click', onTaleVideo(onMediaClick));
for (const [type, handler] of [['keydown', onPlayerKeydown], ['pointerdown', onPlayerPointerDown], ['pointerup', onPlayerPointerUp],
                                ['pointermove', (ev) => { if (ev.pointerType === 'mouse' && ev.target.closest('#player-fs-wrap.is-full, #player-fs-wrap:fullscreen')) pokePlayer(); }]]) {
  sidebar.addEventListener(type, handler);
  app.addEventListener(type, onTaleVideo(handler));
}

function onMediaInput(ev) {
  if (ev.target.id === 'pl-volume') { setPlayerVolume(Number(ev.target.value)); pokePlayer(); return; }
  if (ev.target.id === 'pl-range') {
    const video = playerVideo();
    if (video) video.currentTime = Number(ev.target.value);
    syncPlayerBar(); pokePlayer();
    return;
  }
  if (ev.target.id !== 'media-filter') return;
  state.mediaFilter = ev.target.value;
  const pos = ev.target.selectionStart;
  renderListCard();
  const filterInput = document.getElementById('media-filter');
  filterInput.focus();
  filterInput.selectionStart = filterInput.selectionEnd = pos;
}
sidebar.addEventListener('input', onMediaInput);
app.addEventListener('input', onTaleVideo(onMediaInput));

// reserveId: play a video kept in this one's reserve instead.
function playVideo(folder, location, filename, reserveId = null, autoplay = true) {
  // A stale review (or an in-progress "generating...") from whatever
  // video was showing before must not carry over onto this new one --
  // same reasoning the old plain textarea had for clearing itself on
  // navigation, just now covering the whole propose/accept state.
  state.fsFeedbackReview = null;
  state.noteOpen = false;
  state.reservePlaying = reserveId;
  // The same address holds another video after a re-render or a Restore;
  // without the render time in it the browser can replay the old one.
  const v = (state.videos || []).find(x => x.folder === folder && x.location === location);
  const src = `/${reserveId ? 'reserve-media' : 'media'}/${encodeURIComponent(state.project)}/${location}/${encodeURIComponent(folder)}/` +
    (reserveId ? encodeURIComponent(reserveId) : `${encodeURIComponent(filename)}?t=${encodeURIComponent((v && v.rendered_at) || '')}`);
  // No browser controls: the tool's own bar (buildFsOverlayHtml) has frame
  // steps and slow motion, and its full screen keeps Prev/Next.
  const still = v && !reserveId ? ` poster="${videoStill(v, 'player')}"` : '';
  state.playerHtml = `<video ${autoplay ? 'autoplay ' : ''}playsinline${still} preload="auto" src="${src}"></video>`;
  renderPlayerCard();
}

async function moveVideo(folder, location) {
  const to = location === 'active' ? 'reviewed' : 'active';
  // Approving locks the text: what was typed and not saved would be stuck.
  if (to === 'reviewed' && !await leaveTaleOk()) return;
  try {
    const moved = await api('POST', '/api/videos/move', { project: state.project, folder, from: location, to });
    state.selected = null;
    state.playerHtml = null;
    renderSidebar();
    const n = state.view === 'tales' && state.tales && Number.isInteger(state.tales.open) ? state.tales.open : null;
    if (n) { await reloadVideos(); await reloadTaleRow(n); }
    if (moved.script_back) await noticeModal(scriptBackText(moved.script_back));
  } catch (e) { alert(e.message); }
}
// One frame of a video as a picture (_serve_still).
const videoStill = (v, size) => `/still/${encodeURIComponent(state.project)}/${v.location}/${encodeURIComponent(v.folder)}/${encodeURIComponent(v.video_file)}/${size}?t=${encodeURIComponent(v.rendered_at || '')}`;
// A frame's picture. The stamp changes with the picture; without one the
// time makes sure it is asked for again.
function slotPicture(row, number, workflow, slot) {
  const stamp = ((row || {}).picture_stamps || {})[slot];
  return `/slot-image/${encodeURIComponent(state.project)}/${number}/${workflow}/${slot}?t=${encodeURIComponent(stamp || Date.now())}`;
}
// Said once, when approving found a newer script or pictures (own_script_back).
const scriptBackText = back => `Approved. This ${videoLabel()} had ${back.includes('script') ? 'a newer script' : 'newer pictures'}, so the tool put back the ${back.join(' and ')} it was made with.`;

// Approve from full screen: a review pass is watch, approve, next. So it
// moves the video and plays the next one in the list, staying in full
// screen; moveVideo rebuilds the side panel, which would throw away the
// full-screen element and end full screen with it.
async function approveInFull() {
  const sel = state.selected;
  if (!sel || sel.location !== 'active') return;
  const list = filteredVideoList();
  const idx = list.findIndex(v => v.folder === sel.folder && v.location === sel.location);
  const next = list[idx + 1] || list[idx - 1] || null;
  try {
    const done = await api('POST', '/api/videos/move', { project: state.project, folder: sel.folder, from: 'active', to: 'reviewed' });
    if (done.script_back) alert(scriptBackText(done.script_back));
  } catch (e) { alert(e.message); return; }
  const moved = (state.videos || []).find(v => v.folder === sel.folder && v.location === 'active');
  if (moved) moved.location = 'reviewed';
  refreshStatusCounts();
  if (next && next.video_file) {
    state.selected = { folder: next.folder, location: next.location, video_file: next.video_file };
    renderListCard();
    playVideo(next.folder, next.location, next.video_file);
  } else {
    exitPlayerFull();
    state.selected = null;
    state.playerHtml = null;
    renderSidebar();
    // The page behind it is this video's, now locked. Typed text stays.
    const n = state.view === 'tales' && state.tales && state.tales.open;
    if (n && moved && n === moved.number && !manageEditedNumbers().length) { await reloadVideos(); await reloadTaleRow(n); }
  }
}

function selectedVideo() {
  const sel = state.selected;
  return sel ? (state.videos || []).find(x => x.folder === sel.folder && x.location === sel.location) : null;
}

// Renumber (dream_step.renumber_media_folder): only offered for a video
// whose number was given to another Tale after it was rendered. The
// suggested number is the first one after it with no video, which is
// what fills a gap in the publishing order; the server re-checks every
// rule (no video there, never uploaded) and keeps the script it replaces.
// The page-foot counts after a change to the video list. Only those two
// lines, not renderMenu: that rebuilds the whole page and would throw
// away unsaved edits in the Manage table.
async function refreshStatusCounts() {
  try {
    const s = state.status = await api('GET', `/api/status?project=${encodeURIComponent(state.project)}`);
    const counts = document.getElementById('status-counts');
    if (counts) counts.textContent = `specs: ${fmtRanges(s.specced)} | rendered: ${fmtRanges(s.rendered)} | uploaded: ${fmtRanges(s.uploaded)}`;
    const list = document.getElementById('concept-list-stats');
    if (list) list.textContent = `${s.concept_list_path} (${s.concept_list_total} entries, ${s.concept_list_remaining} remaining)`;
  } catch (e) { /* the next full render shows them */ }
}

// Renumber: the user picks where the video goes -- a row with no video,
// whose script it replaces, or a new row at the end of the plan -- and
// the note under the picker says which before anything moves
// (dream_step.renumber_positions lists them; the server checks again).
async function renumberVideo(folder, location) {
  const v = selectedVideo();
  if (!v) return;
  let pos;
  try {
    pos = await api('GET', `/api/videos/renumber-positions?project=${encodeURIComponent(state.project)}` +
      `&folder=${encodeURIComponent(folder)}&location=${encodeURIComponent(location)}`);
  } catch (e) { alert(e.message); return; }
  const number = await renumberPositionModal(v, pos);
  if (number == null) return;
  try {
    const r = await api('POST', '/api/videos/renumber', { project: state.project, folder, location, number });
    state.selected = { folder: r.folder, location: r.location, video_file: `${r.folder}.mp4` };
    state.playerHtml = null;
    renderSidebar();
    await refreshStatusCounts();
    await noticeModal(`"${v.title}" is now #${r.number}.` + (r.added_at_end
      ? ' It was added at the end of the plan.'
      : r.replaced_spec ? ` Row #${r.number}'s old script, ${r.replaced_title}, is kept as _data/replaced/${r.replaced_spec}.` : ''));
  } catch (e) { alert(e.message); }
}

function renumberPositionModal(v, pos) {
  return new Promise((resolve) => {
    const overlay = document.createElement('div');
    overlay.className = 'mf-confirm-overlay';
    const rowOptions = pos.rows.map(r =>
      `<option value="${r.number}"${r.blocked ? ' disabled' : ''}>#${r.number} ${esc(r.title || '(no title)')}${r.blocked ? ` (${esc(r.blocked)})` : ''}</option>`).join('');
    overlay.innerHTML = `
      <div class="card mf-confirm-card">
        <p class="mf-confirm-message">${esc(`#${v.number} now belongs to ${v.number_owner}. Choose a number for "${v.title}".`)}</p>
        <label for="renumber-position">New number</label>
        <select id="renumber-position" class="w-full">
          ${pos.rows.length ? `<optgroup label="Replace the script of a row with no video">${rowOptions}</optgroup>` : ''}
          <optgroup label="Add a new row at the end of the plan">
            <option value="${pos.end}">#${pos.end}, after #${pos.end - 1}</option>
          </optgroup>
        </select>
        <p id="renumber-note" class="mf-choice-note"></p>
        <div class="mt-5 row row-end">
          <button type="button" id="renumber-cancel">Cancel</button>
          <button type="button" id="renumber-ok" class="btn-primary"></button>
        </div>
      </div>`;
    document.body.appendChild(overlay);
    const select = overlay.querySelector('#renumber-position');
    const note = overlay.querySelector('#renumber-note');
    const ok = overlay.querySelector('#renumber-ok');
    select.value = String(pos.suggested);
    const describe = () => {
      const n = Number(select.value);
      const row = pos.rows.find(r => r.number === n);
      const moves = `The video and its files are renamed to #${n}, and its own script, read from its .txt file, becomes row #${n}'s. Nothing is uploaded.`;
      if (row) {
        note.textContent = `This replaces row #${n}'s script, ${row.title || '(no title)'}. That idea leaves the plan; a copy of its script is kept in _data/replaced/.\n\n${moves}`;
        note.classList.add('is-warn');
        ok.textContent = `Replace #${n}`;
      } else {
        note.textContent = `This adds #${n} as a new row at the end of the plan. No script is replaced; the plan grows by one Tale.\n\n${moves}`;
        note.classList.remove('is-warn');
        ok.textContent = `Add as #${n}`;
      }
    };
    describe();
    select.addEventListener('change', describe);
    const finish = (result) => { overlay.remove(); resolve(result); };
    ok.onclick = () => finish(Number(select.value));
    overlay.querySelector('#renumber-cancel').onclick = () => finish(null);
    overlay.onclick = (ev) => { if (ev.target === overlay) finish(null); };
    select.focus();
  });
}

// After the selected video's reserve changed: new list, same selection.
async function reloadVideos() {
  const data = await api('GET', `/api/videos?project=${encodeURIComponent(state.project)}`);
  state.videos = data.videos;
  state.reserveLimit = data.reserve_limit;
  if (document.getElementById('sidebar-list-card')) renderListCard();
}

async function restoreReserve(id) {
  const v = selectedVideo();
  const take = v && v.reserve.find(r => r.id === id);
  if (!take) return;
  const back = take.has_pictures
    ? 'Its script, pictures, weights and seeds go back into Manage with it, so the next render carries on from this one.'
    : 'It was rendered before the tool kept pictures and weights with a video, so only its script and seeds go back into Manage with it. The pictures there stay as they are now.';
  if (!await confirmModal(`Restore the video of #${v.number} rendered ${fmtWhen(take.rendered_at)}?\n\n` +
      `It becomes the current video. ${back}\n\nThe current video takes its place in the reserve, so you can ` +
      `switch back. Title, description and tags stay as they are.`, 'Restore')) return;
  try {
    await api('POST', '/api/videos/reserve/restore', { project: state.project, folder: v.folder, location: v.location, id });
    await showRestoredVideo(v.number);
  } catch (e) { alert(e.message); }
}

// After an earlier video became the current one: play it, and show what
// came back with it.
async function showRestoredVideo(number) {
  await reloadVideos();
  const now = selectedVideo();
  if (now) { state.selected.video_file = now.video_file; playVideo(now.folder, now.location, now.video_file); }
  // Manage still shows the script and pictures of the video just replaced.
  if ((state.manageRows || []).some(r => r.number === number) && document.getElementById('manage-table-wrap')) {
    if (manageEditedNumbers().length) {
      await noticeModal(`Restored. Manage still shows #${number}'s previous script, because you have unsaved ` +
        `edits there. Save or drop them, then load the rows again before you render.`);
    } else await loadManageTable();
  }
}

async function removeReserve(id) {
  const v = selectedVideo();
  const take = v && v.reserve.find(r => r.id === id);
  if (!take) return;
  if (!await confirmModal(`Remove the video of #${v.number} rendered ${fmtWhen(take.rendered_at)} from the reserve?\n\n` +
      `The current video is not touched. This cannot be undone.`, 'Remove')) return;
  try {
    await api('POST', '/api/videos/reserve/delete', { project: state.project, folder: v.folder, location: v.location, id });
    await reloadVideos();
    if (state.reservePlaying === id) playVideo(v.folder, v.location, v.video_file);
    else renderPlayerCard();
  } catch (e) { alert(e.message); }
}

async function retitleVideo(folder, location) {
  const v = selectedVideo();
  if (!v) return;
  if (!await confirmModal(`Rename "${v.title}" to #${v.number}'s title, "${v.number_owner}"?\n\n` +
      `Only if this video is that Tale and its title was corrected. If #${v.number} now holds a ` +
      `different idea, use Renumber instead.`, 'Rename')) return;
  try {
    const r = await api('POST', '/api/videos/retitle', { project: state.project, folder, location });
    state.selected = { folder: r.folder, location: r.location, video_file: `${r.folder}.mp4` };
    state.playerHtml = null;
    renderSidebar();
  } catch (e) { alert(e.message); }
}

// Check video list (dream_step.check_video_list / sync_video_list): the
// list of rendered videos that status, Manage and upload read can drift
// from the folders on disk. Fixes only what is safe (lines with no video,
// videos with no line) and only on confirm; the rest names the Videos
// action that settles it.
async function checkVideoList() {
  let r;
  try { r = await api('GET', `/api/videos/check?project=${encodeURIComponent(state.project)}`); }
  catch (e) { alert(e.message); return; }
  const out = [];
  if (r.listed_no_video.length)
    out.push(`- Listed as rendered, but no video: #${fmtRanges(r.listed_no_video.map(x => x.number))}. Fix: remove these lines.`);
  if (r.video_no_line.length)
    out.push(`- Videos with no line in the list: ${r.video_no_line.map(x => x.folder).join(', ')}. Fix: add their lines.`);
  const later = [];
  r.number_taken.forEach(x => later.push(`- ${x.folder} (${x.location === 'active' ? 'Active' : 'Reviewed'}): #${x.number}'s row is now ${x.owner}. Open #${x.number}'s page to Rename or Renumber it.`));
  r.same_name_twice.forEach(x => later.push(`- ${x.folder} is in both Active and Reviewed. Delete the one you don't want.`));
  r.uploaded_no_video.forEach(x => later.push(`- #${x.number} ${x.title} is on YouTube but its video file is gone. Its line stays: it holds the YouTube link.`));
  if (!out.length && !later.length) { await noticeModal('The video list matches the videos in Active and Reviewed.'); return; }
  const text = (out.length ? `Out of step, and safe to fix:\n${out.join('\n')}\n\nA copy of the old list is kept. Nothing on YouTube changes.` : 'Nothing here can be fixed automatically.') +
    (later.length ? `\n\nNeeds your choice:\n${later.join('\n')}` : '');
  if (!r.fixable) { await noticeModal(text); return; }
  if (!await confirmModal(text, `Fix ${r.fixable} line${r.fixable === 1 ? '' : 's'}`)) return;
  try {
    const done = await api('POST', '/api/videos/sync', { project: state.project });
    await noticeModal(`Fixed ${done.changed} line${done.changed === 1 ? '' : 's'}.` + (done.kept ? ` The old list is kept as _data/replaced/${done.kept}.` : ''));
    renderSidebar();
    await refreshStatusCounts();
  } catch (e) { alert(e.message); }
}

// Deletes the version being watched, or everything. With earlier versions
// kept it always asks which: one yes to "delete" took all of them.
async function deleteVideo(folder, location) {
  const v = (state.videos || []).find(x => x.folder === folder && x.location === location);
  const earlier = (v && v.reserve) || [];
  if (earlier.length) {
    const watched = earlier.find(r => r.id === state.reservePlaying);
    const what = watched
      ? `This version, rendered ${fmtWhen(watched.rendered_at)}, is an earlier one. The current video stays.`
      : `This version was rendered ${fmtWhen(v.rendered_at)}. The one before it, rendered ${fmtWhen(earlier[0].rendered_at)}, ` +
        `comes back with ${earlier[0].has_pictures ? 'its script and pictures' : 'its script'}.`;
    const answer = await choiceModal(`Delete #${v.number}: this version or all of them?\n\n${what}\n\n` +
      `Deleting all ${earlier.length + 1} versions keeps only the script and the pictures.\n\nNeither can be undone.`, [
      { label: `Delete all ${earlier.length + 1} versions`, value: 'all', danger: true },
      { label: 'Delete this version', value: 'one', primary: true }]);
    if (!answer) return;
    try {
      if (answer === 'one' && watched) {
        playVideo(folder, location, v.video_file);   // first, so the one that goes is no longer being read
        await api('POST', '/api/videos/reserve/delete', { project: state.project, folder, location, id: watched.id });
        await reloadVideos();
        renderPlayerCard();
        return;
      }
      if (answer === 'one') {
        await api('POST', '/api/videos/delete-current', { project: state.project, folder, location, rendered_at: v.rendered_at });
        await showRestoredVideo(v.number);
        return;
      }
      await deleteWholeVideo(folder, location);
    } catch (e) { alert(e.message); }
    return;
  }
  const label = v && v.number != null ? `#${v.number} "${folder}"` : `"${folder}"`;
  const where = location === 'active' ? 'Active' : 'Reviewed';
  const hasVideo = v && v.video_file ? `its video file (${v.video_file})` : 'no video file';
  if (!await confirmModal(`Permanently delete ${label} from ${where}?\n\nThis removes the whole folder -- ${hasVideo}, its .txt sidecar, and any reference images inside it. This cannot be undone.`)) return;
  try { await deleteWholeVideo(folder, location); } catch (e) { alert(e.message); }
}

async function deleteWholeVideo(folder, location) {
  await api('POST', '/api/videos/delete', { project: state.project, folder, location });
  state.selected = null;
  state.playerHtml = null;
  renderSidebar();
}

// Renders JUST the review text (summary/model, or a generating spinner,
// or an error) -- shared between the player's note box
// (buildFsOverlayHtml) and the golden-rules modal, since both show the exact same review STATE shape
// ({generating}/{error}/{content, summary, model}), just wrapped in
// different surrounding markup (a modal card vs an overlay bar).
// actionsHtml (Try again/Accept -- built by each caller, since the
// button data-action values differ between the modal and fullscreen
// versions) renders INSIDE the LATEST assistant bubble specifically,
// not as a separate row below the whole log -- keeps the actions
// visually attached to the response they act on, especially once the
// log has scrolled past earlier turns.
function feedbackChatLogHtml(review, actionsHtml) {
  const history = review.history || [];
  const bubbles = history.map((msg, i) => {
    const isLastAssistant = !review.generating && msg.role === 'assistant' && i === history.length - 1;
    return `
    <div class="chat-msg ${msg.role === 'user' ? 'chat-user' : 'chat-assistant'}${msg.isError ? ' text-danger' : ''}">${esc(msg.text)}${msg.model ? `<div class="muted" style="font-size:0.8em;margin-top:0.2rem">via ${esc(msg.model)}</div>` : ''}${msg.diffHtml || ''}${isLastAssistant && actionsHtml ? actionsHtml : ''}</div>`;
  }).join('');
  const generatingBubble = review.generating
    ? `<div class="chat-msg chat-assistant"><span class="mf-spinner"></span>Asking the AI to revise this...</div>` : '';
  return bubbles + generatingBubble;
}

// Keeps a chat-log panel scrolled to its latest message -- called after
// every render of either the modal's or fullscreen's chat log, since a
// fresh innerHTML replace resets scrollTop to 0 otherwise, and the
// whole point of a chat-style history is reading top-to-bottom with the
// newest turn visible without having to scroll down for it every time.
function scrollFeedbackChatToBottom(id) {
  const el = document.getElementById(id);
  if (el) el.scrollTop = el.scrollHeight;
}

// Shared tail of both the small-player and fullscreen "accept" paths --
// updates the corner status overlay and makes sure the recurring poll
// (which is what actually keeps that overlay, and the Manage tab's
// render panel, current) is running.
function announceFeedbackQueued(queuedPosition) {
  setFeedbackStatusOverlay(queuedPosition <= 1
    ? `Reworking this video from feedback...`
    : `Queued for rework (${queuedPosition - 1} ahead)...`);
  startFeedbackPolling();
}

// The note box's Send -- reads #fs-feedback-input (see buildFsOverlayHtml's
// comment on feedbackInline for why it is not a modal) and starts the
// propose step -- see runInlineFeedbackPreview/acceptInlineFeedback for the
// rest of that loop.
async function submitInlineFeedback() {
  const sel = state.selected;
  if (!sel) return;
  const v = (state.videos || []).find(x => x.folder === sel.folder && x.location === sel.location);
  if (!v || v.number == null) {
    alert('This folder name doesn\'t match the expected "<label> #<number> <title>" pattern, so it has no number to give feedback against.');
    return;
  }
  const input = document.getElementById('fs-feedback-input');
  const note = input ? input.value.trim() : '';
  if (!note) { if (input) input.focus(); return; }
  await runInlineFeedbackPreview(note, note, v.number);
}

// Extracted from the "Refine"/"Reply" button's own click handler so
// the Enter-to-send keydown binding (see onFeedbackTextareaKeydown) can
// call the exact same logic instead of duplicating it.
function submitInlineRefine() {
  const refineInput = document.getElementById('fs-review-refine-input');
  const extra = (refineInput?.value || '').trim();
  if (!extra) return;
  if (refineInput) refineInput.value = '';
  runInlineFeedbackPreview(`${state.fsFeedbackReview.note}\n\nAdditional direction: ${extra}`, extra);
}

// Shared Enter-to-send / Shift+Enter-for-newline binding for every
// feedback textarea (fullscreen's note/refine boxes, the small
// player's modal equivalents) -- same convention the Concepts chat box
// already uses (onChatInputKeydown), applied consistently here instead
// of promptModal's old Cmd/Ctrl+Enter-only binding.
function onFeedbackTextareaKeydown(ev, fn) {
  if (ev.key === 'Enter' && !ev.shiftKey) {
    ev.preventDefault();
    fn();
  }
}

// Generates (or regenerates, for Try again/Refine) a proposal into
// state.fsFeedbackReview and re-renders JUST the overlay elements
// (updateFsOverlay, not renderPlayerCard -- see that function's own
// comment on why #player must stay untouched here).
//
// apiNote is the full text actually sent to preview-feedback (for a
// refine, the ORIGINAL note plus the new direction folded in -- the
// model needs the whole picture every time, not just the latest
// addition). displayNote is what shows up as a new chat bubble --
// null skips adding one (Try again: same note, nothing new to show).
// number is only passed on the FIRST call (from submitInlineFeedback);
// retry/refine reuse whatever's already in state.fsFeedbackReview.number.
async function runInlineFeedbackPreview(apiNote, displayNote, number) {
  const num = number != null ? number : (state.fsFeedbackReview && state.fsFeedbackReview.number);
  if (num == null) return;
  const history = (state.fsFeedbackReview && state.fsFeedbackReview.history) || [];
  if (displayNote) history.push({ role: 'user', text: displayNote });
  state.fsFeedbackReview = { generating: true, note: apiNote, number: num, history };
  updateFsOverlay();
  scrollFeedbackChatToBottom('fs-review-chat-log');
  try {
    const result = await api('POST', '/api/manage/preview-feedback', { project: state.project, number: num, note: apiNote });
    // "advice": a question/discussion, not a change request -- there's
    // no content to accept, just an answer to read. Reply below (e.g.
    // "do that") to actually request a revision.
    const bubbleText = result.kind === 'advice' ? result.text
      : (result.change_summary || 'The AI proposed a revision.');
    history.push({ role: 'assistant', text: bubbleText, model: result.model });
    state.fsFeedbackReview = { note: apiNote, number: num, kind: result.kind, content: result.content, model: result.model, history };
  } catch (e) {
    history.push({ role: 'assistant', text: e.message, isError: true });
    state.fsFeedbackReview = { note: apiNote, number: num, error: e.message, history };
  }
  updateFsOverlay();
  scrollFeedbackChatToBottom('fs-review-chat-log');
}

async function acceptInlineFeedback() {
  const review = state.fsFeedbackReview;
  if (!review || !review.content) return;
  try {
    const result = await api('POST', '/api/manage/accept-feedback',
      { project: state.project, number: review.number, content: review.content });
    // Accepted: the note has done its job, so the box closes.
    state.fsFeedbackReview = null;
    state.noteOpen = false;
    updateFsOverlay();
    announceFeedbackQueued(result.queued_position);
  } catch (e) { alert(e.message); }
}

// Shows/hides the corner status overlay (see .player-status-overlay's
// CSS comment) -- a null/empty text hides it, anything else shows it.
// A tiny helper mainly so announceFeedbackQueued's immediate optimistic
// update (before the first poll lands) and pollFeedbackQueueOnce's own
// per-poll update share the exact same show/hide behavior.
function setFeedbackStatusOverlay(text) {
  const el = document.getElementById('feedback-queue-banner');
  if (!el) return;
  el.textContent = text || '';
  el.style.display = text ? 'block' : 'none';
}

let feedbackPollTimer = null;
let feedbackLastResultSeen = null;

function startFeedbackPolling() {
  if (feedbackPollTimer) return;
  feedbackPollTimer = setInterval(pollFeedbackQueueOnce, 3000);
}

// Resolves state.selected to its video-list entry's number, the same
// lookup deleteVideo and submitInlineFeedback use -- pollFeedbackQueueOnce's
// own "is the currently-viewed video involved in the feedback queue"
// check needs this same number.
function selectedVideoNumber() {
  const sel = state.selected;
  if (!sel) return null;
  const v = (state.videos || []).find(x => x.folder === sel.folder && x.location === sel.location);
  return v ? v.number : null;
}

// Polls the feedback queue's status (see h_feedback_queue_status) and
// keeps the player card's corner overlay current -- this is what lets a
// human keep reviewing OTHER videos while a feedback rework runs in the
// background, instead of the review flow blocking on it. Scoped to
// whatever video is CURRENTLY on screen: shows "rendering" only if
// that's status.current, "queued, position N" only if it's somewhere in
// status.queued_numbers, and nothing at all otherwise -- switching to a
// different video mid-rework shows THAT video's own status (if any), not
// a banner still talking about the one you navigated away from. When a
// queued item finishes, refreshes the video list (a completed rework
// changes the file on disk either way), and if the human is still
// looking at the video that just finished, reloads the player so they
// see the new render without a manual reload.
async function pollFeedbackQueueOnce() {
  let status;
  try { status = await api('GET', '/api/manage/feedback-queue-status'); }
  catch (e) { return; }
  const myNumber = selectedVideoNumber();
  if (myNumber == null) {
    setFeedbackStatusOverlay(null);
  } else if (status.current && status.current.number === myNumber) {
    setFeedbackStatusOverlay(`Reworking this video from feedback...`);
  } else {
    const queuePos = (status.queued_numbers || []).indexOf(myNumber);
    setFeedbackStatusOverlay(queuePos === -1 ? null : `Queued for rework (position ${queuePos + 1})...`);
  }
  // Picks up the Manage tab's usual render-progress panel for this job
  // if that tab happens to be loaded right now (no-ops entirely if not --
  // see resumeActiveVideoGenJob's own null-checks) -- without this, that
  // panel only ever discovered an in-progress feedback rework at the
  // moment the Manage table was (re)loaded, not while this poll is
  // already running in the background from elsewhere in the app.
  resumeActiveVideoGenJob();
  const resultChanged = status.last_result &&
    JSON.stringify(status.last_result) !== JSON.stringify(feedbackLastResultSeen);
  if (resultChanged) {
    feedbackLastResultSeen = status.last_result;
    if (!status.last_result.ok) {
      alert(`Feedback rework for #${status.last_result.number} failed: ${status.last_result.detail || 'see server log'}`);
    }
    try {
      const data = await api('GET', `/api/videos?project=${encodeURIComponent(state.project)}`);
      state.videos = data.videos;
      const sel = state.selected;
      const selVid = sel ? state.videos.find(x => x.folder === sel.folder && x.location === sel.location) : null;
      if (selVid && selVid.number === status.last_result.number && selVid.video_file) {
        playVideo(selVid.folder, selVid.location, selVid.video_file);
      }
      renderListCard();
    } catch (e) { /* best-effort refresh */ }
  }
  if (!status.current && !status.queue_length && feedbackPollTimer) {
    clearInterval(feedbackPollTimer);
    feedbackPollTimer = null;
  } else if ((status.current || status.queue_length) && !feedbackPollTimer) {
    // Discovered an already-active queue (e.g. this call came from a
    // fresh page load/project switch, not from just having submitted
    // something) -- pick up the recurring poll rather than only ever
    // checking once.
    startFeedbackPolling();
  }
}

const VIEWS = [
  { key: 'creative', label: 'Creative', always: true, title: 'Creative', body: () => creativeEditorForm() },
  { key: 'manage', label: 'Manage', always: true, title: 'Manage', body: () => manageForm() },
  { key: 'upload', label: 'Upload', when: s => s.rendered_not_uploaded.length || s.upload_template_error || state.channelAsked === state.project, title: 'Upload to YouTube', body: () => uploadForm() },
  // Gated on youtube_authorized (a real OAuth token existing -- see
  // h_status), NOT on this project's own upload history. The tab queries
  // YouTube directly (fetch_channel_analytics pulls the whole channel's
  // own uploads playlist, not local index.json records) once Refresh is
  // clicked, so this works even on a fresh install/new machine with zero
  // local render history, as long as SOME working YouTube session exists.
  // Gating on s.uploaded.length instead would make the tab vanish
  // whenever local project data is lost, even though the real
  // channel/videos still exist on YouTube.
  { key: 'analytics', label: 'Analytics', when: s => s.youtube_authorized, title: 'YouTube Analytics', body: () => analyticsForm() },
];
// Help is NOT a VIEWS entry -- it's reachable only via the header's "Help"
// button (top-right, always visible), not a breadcrumb crumb. openHelp()
// below still fills the main content area rather than opening a new tab,
// by swapping just the .card body directly instead of going through
// renderMenu/VIEWS -- so the breadcrumb keeps showing whatever it already
// showed (Manage/Upload), with no "Help" crumb added to it.

// Header "Help" button: fills the main content area (breadcrumb and
// app-header's Settings/Theme buttons stay untouched, since only the
// .card body is replaced) -- falls back to a new tab if no project is
// loaded yet (no #app card exists to fill in that state).
function openHelp(part) {
  state.helpPart = typeof part === 'string' ? part : '';
  if (state.project && !isClassicLayout()) { goToPlace('help'); return; }
  const src = helpSrc();
  const card = document.querySelector('#app .card');
  if (!card) {
    window.open(src, '_blank');
    return;
  }
  card.innerHTML = `<h3>Help</h3>
    <iframe src="${src}" style="width:100%; height:78vh; border:none; border-radius:var(--radius-sm); background:var(--bg)"></iframe>`;
}
// /help, at the part asked for once (a Settings row's Help link), then plain.
function helpSrc() {
  const part = state.helpPart;
  state.helpPart = '';
  return part ? `/help#${encodeURIComponent(part)}` : '/help';
}

function renderMenu(activeKey) {
  const s = state.status;
  if (!isClassicLayout()) {
    document.body.classList.add('new-shell');
    if (!activeKey || !NEW_PLACES.has(activeKey)) activeKey = 'tales';
    state.view = activeKey;
    renderMainNav();
    if (activeKey === 'tales') { renderTalesView(); return; }
    if (activeKey === 'ideas') { renderIdeasView(); return; }
    if (activeKey === 'help') {
      app.innerHTML = `<div class="card place-card"><h2 class="place-title">Help</h2>
        <iframe src="${helpSrc()}" title="Help" style="width:100%; height:78vh; border:none; border-radius:var(--radius-sm); background:var(--bg)"></iframe></div>`;
      return;
    }
    const view = VIEWS.find(v => v.key === activeKey);
    const title = { analytics: 'Numbers', upload: 'Publish', creative: 'Creative' }[activeKey];
    const scrollY = window.scrollY;
    // Creative's and Publish's sections are cards of their own, on the page.
    app.innerHTML = `<div class="card place-card${activeKey === 'creative' || activeKey === 'upload' ? ' place-bare' : ''}"><h2 class="place-title">${title}</h2>${view.body(s)}</div><div id="results"></div>`;
    window.scrollTo(0, scrollY);
    if (activeKey === 'upload') loadUploadTab(scrollY);
    if (activeKey === 'creative') loadCreativeEditor();
    if (activeKey === 'analytics') loadAnalyticsTab();
    return;
  }
  document.body.classList.remove('new-shell', 'chat-open');
  renderMainNav();
  const visible = VIEWS.filter(v => v.always || v.when(s));
  // Manage is the default landing tab regardless of VIEWS' display
  // order (Creative is listed first for the breadcrumb, but that's a
  // display-order choice, not a "land here first" one).
  if (!activeKey || !visible.some(v => v.key === activeKey)) {
    activeKey = visible.some(v => v.key === 'manage') ? 'manage' : visible[0].key;
  }
  const active = visible.find(v => v.key === activeKey);
  state.view = activeKey;
  const crumbLink = v => `<a class="${v.key === activeKey ? 'active' : ''}" onclick="renderMenu('${v.key}')">${v.label}${v.key === 'upload' && s.upload_template_error ? ' &#9888;' : ''}</a>`;

  const crumbs = [
    `<a onclick="goToProjectList()">Projects</a>`,
    `<span class="crumb-current">${esc(state.project)}</span>`,
    ...visible.map(crumbLink),
    `<a class="crumb-layout" onclick="setLayout('new')" title="Tales, one page per Tale">New layout</a>`,
  ];
  // renderMenu replaces the ENTIRE #app innerHTML -- called after every
  // upload/render/save action to refresh state.status into the summary
  // line, not just on tab switches. Wholesale-replacing the DOM this way
  // momentarily shrinks the page's scroll height (old content gone,
  // new content not laid out yet), and the browser clamps the current
  // scroll position down to fit -- same root cause, same fix, as
  // loadManageTable's identical scrollY capture/restore around its own
  // innerHTML replace. Without this, e.g. finishing an upload job while
  // scrolled down mid-page snapped the view back to the very top.
  const scrollY = window.scrollY;
  app.innerHTML = `
    <nav class="breadcrumb" id="nav">${crumbs.join('<span class="crumb-sep">/</span>')}</nav>
    <div class="card"><h3>${active.title}</h3>${active.body(s)}</div>
    <div id="results"></div>
    <div class="muted" style="margin-top:1.5em">
      <span id="status-counts">specs: ${fmtRanges(s.specced)} | rendered: ${fmtRanges(s.rendered)} | uploaded: ${fmtRanges(s.uploaded)}</span><br>
      master list: <span id="concept-list-stats">${s.concept_list_path} (${s.concept_list_total} entries, ${s.concept_list_remaining} remaining)</span>
      <button type="button" style="font-size:0.75em;padding:0.15rem 0.5rem;margin-left:0.4rem" onclick="openConceptListModal()">Manage</button>
    </div>`;
  window.scrollTo(0, scrollY);
  // Passing scrollY through here matters -- these loaders fill their
  // real content in ASYNCHRONOUSLY, after the restore just above already
  // ran against the still-short placeholder. Without threading the
  // ORIGINAL value through, each loader's own "restore after real
  // content lands" would capture window.scrollY fresh at that point --
  // but by then it's already been clamped down by the restore above, so
  // it would just be preserving the wrong (already-corrupted) position
  // instead of the one from before any of this started.
  if (activeKey === 'upload') loadUploadTab(scrollY);
  if (activeKey === 'manage' && localStorage.getItem(manageNumbersKey())) loadManageTable(scrollY);
  if (activeKey === 'creative') loadCreativeEditor();
  if (activeKey === 'analytics') loadAnalyticsTab();
}

// ---- The Tales layout (v1.6.0) ----------------------------------------
// Manage showed every field of every loaded Tale at once (673 controls for
// 15 Tales) and the side panel held the videos, so one Tale's script,
// pictures and video were in three places. The new layout has four places
// (Tales, Numbers, Publish, Chat) and More. Tales opens on what needs you,
// then the plan; a Tale's page holds everything about it. Manage and the
// side panel are still there as the classic layout (More > Classic
// layout), kept until the new one has proved itself.
const NEW_PLACES = new Set(['tales', 'ideas', 'analytics', 'upload', 'creative', 'help']);
function isClassicLayout() { return localStorage.getItem('layout') === 'classic'; }
function inNewShell() { return document.body.classList.contains('new-shell'); }
function setLayout(mode) {
  if (mode === 'classic') localStorage.setItem('layout', 'classic'); else localStorage.removeItem('layout');
  closeMoreMenu();
  document.body.classList.remove('chat-open');
  setPhonePane('app');
  renderMenu();
  renderSidebar();
  window.scrollTo(0, 0);
}

const NAV_ICON = {
  tales: '<path d="M4 6h16M4 12h16M4 18h10"/>',
  ideas: '<path d="M9 18h6M10 21h4M8.5 15a6 6 0 1 1 7 0c-.6.5-1 1.2-1 2v.5h-5V17c0-.8-.4-1.5-1-2z"/>',
  analytics: '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
  upload: '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/>',
  chat: '<path d="M21 12a8 8 0 0 1-11.8 7L4 20l1-4.6A8 8 0 1 1 21 12z"/>',
  more: '<circle cx="5" cy="12" r="1"/><circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/>',
};
const navSvg = key => `<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${NAV_ICON[key]}</svg>`;

// The rail on a wide window, the bar at the bottom on a phone: the same
// buttons, placed by app.css.
function renderMainNav() {
  const nav = document.getElementById('main-nav');
  if (!state.project || isClassicLayout()) { nav.innerHTML = ''; return; }
  const chatOpen = document.body.classList.contains('chat-open');
  const onPhone = phoneLayout.matches;
  const chatShown = chatOpen && (!onPhone || document.body.dataset.pane === 'panel');
  // Tales is the project's own tab, on a phone and on a wide window
  // alike: its icon is the project's initials, and Tales again on its
  // own list opens the projects (see the click handler below).
  const place = (key, label) => {
    const current = state.view === key && !chatShown;
    const icon = key === 'tales'
      ? `<span class="nav-project" aria-hidden="true">${esc(projectInitials(state.project))}</span>` : navSvg(key);
    const name = key === 'tales' ? ` aria-label="${label}, ${esc(state.project)}"` : '';
    return `<button type="button" class="nav-item" data-nav="${key}"${name}${current ? ' aria-current="page"' : ''}>${icon}<span>${label}</span></button>`;
  };
  // On a phone Chat is under More: five buttons is what the bar holds.
  const chatInMore = onPhone && ideasHere();
  const moreCurrent = (!chatShown && (state.view === 'creative' || state.view === 'help')) || (chatShown && chatInMore);
  nav.innerHTML = `
    ${place('tales', esc(videoLabel(true)))}${ideasHere() ? place('ideas', 'Ideas') : ''}${place('analytics', 'Numbers')}${place('upload', 'Publish')}
    ${chatInMore ? '' : `<button type="button" class="nav-item" data-nav="chat" aria-pressed="${chatShown}">${navSvg('chat')}<span>Chat</span></button>`}
    <span class="nav-gap"></span>
    <button type="button" class="nav-item" data-nav="more" aria-haspopup="menu" aria-expanded="false"${moreCurrent ? ' aria-current="page"' : ''}>${navSvg('more')}<span>More</span></button>`;
}

document.getElementById('main-nav').addEventListener('click', (ev) => {
  const btn = ev.target.closest('[data-nav]');
  if (!btn) return;
  const key = btn.dataset.nav;
  if (key === 'more') { toggleMoreMenu(btn); return; }
  // Tales again on its own list: the projects. On a phone a Tale's page
  // covers the list, so there it first goes back to the list (goToPlace).
  if (key === 'tales' && state.view === 'tales' && document.body.dataset.pane !== 'panel'
      && !(phoneLayout.matches && state.tales && state.tales.open)) { toggleProjectSwitcher(btn); return; }
  closeMoreMenu();
  if (key === 'chat') { toggleChat(); return; }
  goToPlace(key);
});

// The projects, to switch between them with one tap: from Tales tapped on
// its own list, and from More > Switch project. Its last row leads to the Projects page, to start, rename or
// delete one. Uses the More menu's look and its closing (outside click,
// Escape); on a phone it is the same sheet over the bar (app.css).
async function toggleProjectSwitcher(btn) {
  if (document.getElementById('more-menu')) { closeMoreMenu(); return; }
  let projects;
  try { ({ projects } = await api('GET', '/api/projects')); } catch (e) { alert(e.message); return; }
  const menu = document.createElement('div');
  menu.id = 'more-menu';
  menu.className = 'more-menu project-switcher';
  menu.setAttribute('role', 'menu');
  menu.setAttribute('aria-label', 'Switch project');
  menu.innerHTML = projects.map(p => {
    const here = p === state.project;
    return `<button type="button" role="menuitem" data-more="switch" data-switch-to="${esc(p)}"${here ? ' aria-current="true"' : ''}>
      <span>${esc(p)}</span>${here ? '<span class="more-hint">Open now</span>' : ''}</button>`;
  }).join('') + `<hr><button type="button" role="menuitem" data-more="manage-projects"><span>Manage projects</span><span class="more-hint">New, rename, delete</span></button>`;
  document.body.appendChild(menu);
  btn.setAttribute('aria-expanded', 'true');
  if (!phoneLayout.matches) {
    const at = btn.getBoundingClientRect();
    menu.style.left = `${at.right + 8}px`;
    if (btn.dataset.nav === 'more') {
      // Where the More menu was, so it reads as the next step of it.
      menu.style.bottom = `${Math.max(8, window.innerHeight - at.bottom)}px`;
      menu.style.transformOrigin = 'bottom left';
    } else {
      menu.style.top = `${at.top}px`;
      menu.style.bottom = 'auto';
    }
  }
  (menu.querySelector('[aria-current]') || menu.querySelector('button')).focus({ preventScroll: true });
}

// The rail's top button: which project this is, at a glance, and the way
// to another one. "DreamCatchAi" -> "DC", "Animal Talk Demo" -> "AT".
function projectInitials(name) {
  const s = String(name || '').trim();
  const caps = s.match(/[A-Z0-9]/g) || [];
  const words = s.split(/[\s_-]+/).filter(Boolean);
  const pick = words.length > 1 ? words.map(w => w[0]) : (caps.length > 1 ? caps : [s[0] || '?']);
  return pick.slice(0, 2).join('').toUpperCase();
}

async function goToPlace(key) {
  if (key === 'tales' && state.view === 'tales' && !(phoneLayout.matches && document.body.dataset.pane === 'panel')) {
    // Tales again from a Tale's page on a phone: back to the list.
    if (phoneLayout.matches && state.tales && state.tales.open) await closeTale();
    return;
  }
  if (!await leaveTaleOk()) return;
  setPhonePane('app');
  renderMenu(key);
  renderMainNav();
  window.scrollTo(0, 0);
}

// Chat: the side panel on the right of a wide window, a screen of its own
// on a phone (the same element, see setPhonePane).
function toggleChat() {
  const onPhone = phoneLayout.matches;
  const open = document.body.classList.contains('chat-open');
  if (onPhone) {
    if (open && document.body.dataset.pane === 'panel') { setPhonePane('app'); renderMainNav(); return; }
    document.body.classList.add('chat-open');
    if (!document.getElementById('chat-card')) renderSidebar();
    setPhonePane('panel');
  } else if (open) {
    document.body.classList.remove('chat-open');
    renderSidebar();
  } else {
    document.body.classList.add('chat-open');
    renderSidebar();
  }
  renderMainNav();
}

// More: what is used now and then. A menu by the button on a wide window,
// a sheet from the bottom on a phone (app.css).
function toggleMoreMenu(btn) {
  if (document.getElementById('more-menu')) { closeMoreMenu(); return; }
  const menu = document.createElement('div');
  menu.id = 'more-menu';
  menu.className = 'more-menu';
  menu.setAttribute('role', 'menu');
  const item = (action, label, hint) => `<button type="button" role="menuitem" data-more="${action}"><span>${label}</span>${hint ? `<span class="more-hint">${hint}</span>` : ''}</button>`;
  menu.innerHTML = `
    ${phoneLayout.matches && ideasHere() ? item('chat', 'Chat', 'Ask the AI') : ''}
    ${item('creative', 'Creative', 'The channel, its videos and rules')}
    ${item('settings', 'Settings', 'Connections, AI, videos, colour')}
    ${item('help', 'Help')}
    <hr>
    ${item('projects', 'Switch project', esc(state.project))}
    ${item('classic', 'Classic layout', 'Manage and the side panel, as before')}`;
  document.body.appendChild(menu);
  btn.setAttribute('aria-expanded', 'true');
  if (!phoneLayout.matches) {
    const at = btn.getBoundingClientRect();
    menu.style.left = `${at.right + 8}px`;
    menu.style.bottom = `${Math.max(8, window.innerHeight - at.bottom)}px`;
  }
  menu.querySelector('button').focus({ preventScroll: true });
}
function closeMoreMenu() {
  const menu = document.getElementById('more-menu');
  if (!menu) return;
  menu.remove();
  document.querySelectorAll('[data-nav="more"], [data-nav="tales"][aria-expanded]').forEach(b => b.setAttribute('aria-expanded', 'false'));
}
document.addEventListener('click', async (ev) => {
  const menu = document.getElementById('more-menu');
  if (!menu) return;
  const item = ev.target.closest('[data-more]');
  if (!item) { if (!ev.target.closest('#more-menu, [data-nav="more"], [data-nav="tales"]')) closeMoreMenu(); return; }
  const action = item.dataset.more;
  closeMoreMenu();
  if (action === 'projects') { toggleProjectSwitcher(document.querySelector('[data-nav="more"]')); return; }
  if (action === 'switch') {
    const to = item.dataset.switchTo;
    if (to === state.project || !await leaveTaleOk()) return;
    state.cameFrom = state.project;
    history.replaceState(null, '', location.pathname);
    await selectProject(to);
    return;
  }
  if (action === 'chat') { toggleChat(); return; }
  if (action === 'settings') { openSettings(); return; }
  if (action === 'classic') { setLayout('classic'); return; }
  if (!await leaveTaleOk()) return;
  if (action === 'manage-projects') { document.body.classList.remove('chat-open'); goToProjectList(); return; }
  goToPlace(action);
});
document.addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape' && document.getElementById('more-menu')) { closeMoreMenu(); const b = document.querySelector('[data-nav="more"]'); if (b) b.focus(); }
});

// ---- Tales: what needs you, then the plan ------------------------------
// Stages, in the order a Tale goes through them. step: how far along the
// four-part bar on its page (Script, Video, Watch, Publish) it is.
const TALE_STAGES = {
  empty:     { label: 'Empty',     step: 0, cls: 'st-empty' },
  idea:      { label: 'Idea',      step: 0, cls: 'st-idea' },
  script:    { label: 'Script',    step: 0, cls: 'st-script' },
  render:    { label: 'To render', step: 1, cls: 'st-render' },
  watch:     { label: 'To watch',  step: 2, cls: 'st-watch' },
  ready:     { label: 'Approved',  step: 3, cls: 'st-ready' },
  published: { label: 'Uploaded',  step: 4, cls: 'st-published' },
};
const TALE_STEPS = ['Script', 'Video', 'Watch', 'Publish'];
const TALE_FILTERS = [['todo', 'To do'], ['render', 'To render'], ['idea', 'Ideas'], ['published', 'Uploaded'], ['all', 'All']];

// What this project calls its videos (its episode label: Tale, Dream,
// Video...), and whether it makes them or manages a channel's videos.
// A project that only manages a channel's videos plans none.
function ideasHere() { return projectKind() !== 'manage'; }
function projectKind() { return (state.status && state.status.kind) || 'make'; }
function videoLabel(plural) {
  const one = ((state.status && state.status.episode_label) || 'Tale').trim() || 'Tale';
  return plural ? (/s$/i.test(one) ? one : one + 's') : one;
}
// A managed channel has nothing to write or render: one list, newest first.
function taleFilters() { return projectKind() === 'manage' ? [] : TALE_FILTERS; }

// The newest video for a Tale: Active before Reviewed, since a re-render
// waiting to be watched is the one that matters.
function taleVideo(n) {
  const vids = (state.videos || []).filter(v => v.number === n && v.video_file);
  return vids.find(v => v.location === 'active') || vids.find(v => v.location === 'reviewed') || null;
}

// What the plan row for n says about it. /api/videos, not status, decides
// whether there is a video (status overstates what is rendered).
function taleStage(row) {
  const v = taleVideo(row.number);
  const uploaded = row.uploaded || ((state.status || {}).uploaded || []).includes(row.number);
  if (uploaded) return 'published';
  if (v && v.location === 'reviewed') return 'ready';
  if (v && v.location === 'active') return 'watch';
  // Its idea was removed: the number stays in the plan until a new idea fills it.
  if (row.empty_slot) return 'empty';
  if (!row.exists) return 'idea';
  const fields = ['title', 'premise', 'positive_prompt', 'description', 'tags'];
  if (fields.some(f => !String(row[f] || '').trim())) return 'script';
  return 'render';
}

// A concept-list idea carries "Tale #198: Title -- premise" as its title.
function taleTitle(row) {
  if (row.empty_slot) return 'Needs an idea';
  const t = String(row.title || '').replace(/^Tale #\d+:\s*/, '');
  // Every title the same way, without "Dream #91 " in front: the list
  // shows the number already, and YouTube gets it added on upload.
  const label = videoLabel().replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const shown = (row.exists ? t : t.split(/\s+[\u2014-]\s+/)[0])
    .replace(new RegExp('^\\s*' + label + '\\s*#\\s*\\d+\\s*[:.\\-\u2013\u2014]?\\s*', 'i'), '');
  return shown || t;
}

// Publish date of number n from the upload template's schedule, as
// upload_dream.compute_schedule_date counts it: the anchor date, then one
// slot per number on the chosen weekdays. null without a schedule.
function talePublishDate(n) {
  const own = state.tales && state.tales.rows && (state.tales.rows.find(r => r.number === n) || {}).published_at;
  if (own) { const d = new Date(own); if (!isNaN(d)) return d; }
  const cache = state.scheduleCache || (state.scheduleCache = {});
  if (cache[n]) return cache[n];
  const d = scheduleDate(state.schedule, n);
  if (d) cache[n] = d;
  return d;
}
// The same count for any schedule, so Publish settings can show the date
// a change would give before it is saved.
function scheduleDate(sch, n) {
  if (!sch || sch.enabled === false || !sch.anchor_date || n < (sch.anchor_number || 1)) return null;
  const days = new Set((sch.days_of_week || []).map(d => ['sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday'].indexOf(String(d).trim().toLowerCase())));
  if (!days.size || days.has(-1)) return null;
  const [y, m, dd] = sch.anchor_date.split('-').map(Number);
  const d = new Date(Date.UTC(y, m - 1, dd));
  let count = 0, index = n - (sch.anchor_number || 1);
  for (let guard = 0; guard < 4000; guard++) {
    if (days.has(d.getUTCDay())) { if (count === index) return new Date(d); count++; }
    d.setUTCDate(d.getUTCDate() + 1);
  }
  return null;
}
function fmtTaleDate(n, long) {
  const d = talePublishDate(n);
  if (!d) return '';
  const opts = long ? { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' } : { day: 'numeric', month: 'short', timeZone: 'UTC' };
  return d.toLocaleDateString('en-GB', opts);
}

async function loadSchedule() {
  try {
    const data = await api('GET', `/api/upload-template?project=${encodeURIComponent(state.project)}`);
    const t = data.template || {};
    state.schedule = t.schedule || null;
  } catch (e) { state.schedule = null; }
  state.scheduleCache = {};
}

// The plan: every Tale from a week before the first one not yet uploaded,
// to the last script, then the next ten ideas from the concept list.
function tableRange() {
  const s = state.status || {};
  const uploaded = new Set(s.uploaded || []);
  const specced = (s.specced || []).slice().sort((a, b) => a - b);
  const open = specced.filter(n => !uploaded.has(n));
  const last = specced.length ? specced[specced.length - 1] : 0;
  const first = open.length ? open[0] : last + 1;
  const from = Math.max(1, first - 7);
  const to = Math.max(last, from) + Math.min(s.concept_list_remaining || 0, 10);
  return to >= from ? `${from}-${to}` : String(from);
}

// Import from YouTube: shows what it would add, asks, then adds it.
// Reading the channel writes nothing; YouTube itself is never changed.
async function importFromChannel(btn) {
  let h = null;
  try { h = health; } catch (e) { h = null; }
  if (!h || !h.youtube || h.youtube.state !== 'ok') {
    if (await choiceModal('Connect this project to its YouTube channel first.', [{ label: 'Connect YouTube', value: true, primary: true }])) reconnectYoutube();
    return;
  }
  const label = btn.textContent;
  btn.disabled = true;
  btn.textContent = 'Reading the channel...';
  try {
    const plan = await api('GET', `/api/youtube/import?project=${encodeURIComponent(state.project)}`);
    const n = plan.new.length;
    if (!n) { await noticeModal(`Nothing new: all ${plan.found} videos on ${plan.channel} are here.`); return; }
    const first = plan.new[0].number, last = plan.new[n - 1].number;
    const ok = await confirmModal(`Add ${n} video${n === 1 ? '' : 's'} from ${plan.channel} as #${first}${n > 1 ? `-${last}` : ''}, oldest first? Nothing on YouTube changes.`, 'Import');
    if (!ok) return;
    btn.textContent = 'Importing...';
    await api('POST', '/api/youtube/import', { project: state.project });
    state.status = await api('GET', `/api/status?project=${encodeURIComponent(state.project)}`);
    state.tales = null;
    renderTalesView();
  } catch (e) {
    await noticeModal(`Not imported: ${e.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = label;
  }
}

// An empty list says why. A channel just set up has all its videos
// uploaded and nothing planned: "To do" is rightly empty, so it points to
// them and to Add ideas below instead of a bare "Nothing here".
function taleListEmptyHtml(managing) {
  const t = state.tales;
  if (managing) return '<div class="muted tl-pad">No videos yet. Import them from YouTube.</div>';
  const uploaded = (t.rows || []).filter(r => taleStage(r) === 'published').length;
  if (t.filter === 'todo' && !t.query && uploaded) {
    return `<div class="tl-pad tl-empty-plan"><span class="muted">Nothing planned yet. Add ideas to plan the next ${esc(videoLabel(true))}.</span>
      <button type="button" data-tl-filter="published">Show the ${uploaded} uploaded</button></div>`;
  }
  return '<div class="muted tl-pad">Nothing here.</div>';
}

async function renderTalesView() {
  if (!state.tales || state.tales.project !== state.project) {
    state.tales = { project: state.project, rows: null, filter: projectKind() === 'manage' ? 'all' : 'todo', query: '', open: null, details: false };
  }
  app.innerHTML = `
    <div class="tales" id="tales" data-open="${state.tales.open && phoneLayout.matches ? '1' : '0'}">
      <section class="tales-list" aria-label="${esc(videoLabel(true))}">
        <div class="tl-head"><h2>${esc(videoLabel(true))}</h2><span class="muted">${esc(state.project)}</span></div>
        <label class="tl-search"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
          <input type="search" id="tl-search" placeholder="Find a ${esc(videoLabel())} by number or title" aria-label="Find a ${esc(videoLabel())}" value="${esc(state.tales.query)}"></label>
        <div class="tl-filters" id="tl-filters" role="group" aria-label="Show"></div>
        <div class="tl-body" id="tl-body"><div class="muted tl-pad">Loading the plan...</div></div>
      </section>
      <section class="tale-page" id="tale-page" aria-label="${esc(videoLabel())}"></section>
    </div>`;
  // The review page heads each block "<label> #N" in CSS (app.css).
  document.getElementById('tales').style.setProperty('--unit-label', `"${videoLabel().replace(/["\\]/g, '')} #"`);
  renderTaleFilters();
  try {
    const [rows] = await Promise.all([
      api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=${encodeURIComponent(tableRange())}`),
      reloadVideos(),
      state.schedule === undefined ? loadSchedule() : null,
    ]);
    if (state.view !== 'tales' || !document.getElementById('tales')) return;
    takeWorkflows(rows);
    state.tales.rows = rows.rows.filter(r => r.exists || r.from_concept_list || r.uploaded);
    state.tales.olderLoaded = state.tales.olderDone = false;   // the recent rows only: fetch the older ones again
    resumeWriteJobs();
  } catch (e) {
    document.getElementById('tl-body').innerHTML = `<pre>ERROR: ${esc(e.message)}</pre>`;
    return;
  }
  renderTalesList();
  loadOlderTales();
  // A wide window always shows a Tale beside the list: the one you had
  // open, else the first that needs you, else the first still to do.
  if (!phoneLayout.matches || state.tales.open) {
    const rows = state.tales.rows;
    const keep = state.tales.open && rows.find(r => r.number === state.tales.open);
    // A Tale asked for from elsewhere (the Numbers list): opened here if
    // it is among the recent rows, else by loadOlderTales once it arrives.
    const want = state.tales.want && rows.find(r => r.number === state.tales.want);
    if (want) state.tales.want = null;
    // Still on its way: holding the page beats flashing another Tale first.
    const waiting = state.tales.want && !want;
    const pick = waiting ? null : want || keep || taleNeeds()[0]?.row || rows.find(r => taleStage(r) !== 'published') || rows[0];
    if (waiting) document.getElementById('tale-page').innerHTML = `<div class="tp-empty muted">Opening #${state.tales.want}...</div>`;
    else if (pick) openTale(pick.number, { push: false, scroll: false });
    else document.getElementById('tale-page').innerHTML = `<div class="tp-empty muted">No ${esc(videoLabel(true))} yet. Add some on the Ideas page.</div>`;
  }
}

// The first load covers the plan: from a week before the first Tale not
// yet uploaded. Everything older is uploaded and only matters to the
// Uploaded and All filters and to a search, so it follows in the
// background rather than holding up the list (all 200 rows are 0.7 MB).
// Before this, Uploaded counted 7 of the channel's 140.
async function loadOlderTales() {
  const t = state.tales;
  const from = Number(tableRange().split('-')[0]);
  if (from <= 1 && t) {
    t.olderDone = true;   // nothing older: a Tale still wanted has no row
    if (t.want && t.rows && !t.rows.some(r => r.number === t.want)) taleWantMissing(t);
  }
  if (!t || !t.rows || t.olderLoaded || from <= 1) return;
  t.olderLoaded = true;
  try {
    const res = takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=1-${from - 1}`));
    if (state.tales !== t || !t.rows) return;
    const have = new Set(t.rows.map(r => r.number));
    t.rows = res.rows.filter(r => (r.exists || r.from_concept_list || r.uploaded) && !have.has(r.number)).concat(t.rows);
    t.olderDone = true;
    if (state.view === 'tales' && document.getElementById('tales')) {
      renderTalesList();
      if (t.want && t.rows.some(r => r.number === t.want)) { const n = t.want; t.want = null; openTale(n); }
      else if (t.want) taleWantMissing(t);
    }
  } catch (e) {
    t.olderLoaded = false;   // try again on the next visit
  }
}

function conceptListLeftText() {
  const s = state.status || {};
  const empty = s.concept_list_empty || 0;
  const left = Math.max(0, (s.concept_list_remaining || 0) - empty);
  return esc(`${left} left in the concept list${empty ? `, ${empty} empty` : ''}`);
}

// Due soon: an idea that goes out within two weeks still needs its
// script, its video and a look.
const IDEA_DUE_DAYS = 14;
// Ideas still to come: a past date has gone out already (or been missed),
// so writing for it now helps nobody.
function upcomingIdeas() {
  const today = new Date(); today.setUTCHours(0, 0, 0, 0);
  return ((state.tales && state.tales.rows) || []).filter(r => {
    if (taleStage(r) !== 'idea') return false;
    const d = talePublishDate(r.number);
    return !d || d >= today;
  });
}
// What Select's All ticks: every row the list shows. Ideas include empty
// slots (New ideas fills them). Each action asks first and says how many,
// so ticking all is never a cost by itself.
function pickableNumbers() {
  const t = state.tales;
  const stages = t.filter === 'idea' ? ['idea', 'empty'] : [t.filter];
  return t.rows.filter(r => stages.includes(taleStage(r))).map(r => r.number);
}
// The ticked ideas that have one: an empty slot has nothing to write from.
function writableNumbers() {
  const t = state.tales;
  return [...(t.pick || [])].filter(n => { const r = t.rows.find(x => x.number === n); return r && !r.empty_slot; })
    .sort((a, b) => a - b);
}
function ideasDueSoon() {
  const soon = Date.now() + IDEA_DUE_DAYS * 864e5;
  return upcomingIdeas().filter(r => { const d = talePublishDate(r.number); return d && d.getTime() <= soon; }).map(r => r.number);
}

// What needs you, most urgent first. Tales to render are one line, not
// fifteen: they go as a batch.
function taleNeeds() {
  const rows = (state.tales && state.tales.rows) || [];
  const out = [];
  for (const r of rows) {
    const st = taleStage(r);
    if (st === 'watch') out.push({ row: r, text: 'Watch the new video', order: 0 });
    else if (st === 'script') out.push({ row: r, text: 'Finish the script', order: 1 });
  }
  out.sort((a, b) => a.order - b.order || a.row.number - b.row.number);
  const toRender = rows.filter(r => taleStage(r) === 'render');
  if (toRender.length) out.push({ group: 'render', text: `${toRender.length} ${videoLabel(toRender.length !== 1)} ready to render`, sub: fmtRanges(toRender.map(r => r.number)), order: 2 });
  const due = ideasDueSoon();
  if (due.length) out.push({ group: 'write', text: `${due.length} idea${due.length === 1 ? '' : 's'} due within ${IDEA_DUE_DAYS} days, no script`, sub: fmtRanges(due), order: 1.5 });
  const empty = rows.filter(r => taleStage(r) === 'empty');
  if (empty.length) out.push({ group: 'empty', text: `${empty.length} empty slot${empty.length === 1 ? '' : 's'}, need${empty.length === 1 ? 's' : ''} an idea`, sub: fmtRanges(empty.map(r => r.number)), order: 1.4 });
  const approved = rows.filter(r => taleStage(r) === 'ready');
  if (approved.length) out.push({ group: 'upload', text: `${approved.length} approved, ready to upload`, sub: fmtRanges(approved.map(r => r.number)), order: 3 });
  return out;
}

function renderTaleFilters() {
  const el = document.getElementById('tl-filters');
  if (!el) return;
  const rows = (state.tales && state.tales.rows) || [];
  const inFilter = (st, key) => st === key || (key === 'idea' && st === 'empty');
  const count = key => key === 'all' ? rows.length : key === 'todo' ? rows.filter(r => taleStage(r) !== 'published').length : rows.filter(r => inFilter(taleStage(r), key)).length;
  el.hidden = !taleFilters().length;
  el.innerHTML = taleFilters().map(([key, label]) => `<button type="button" class="chip" data-tl-filter="${key}" aria-pressed="${state.tales.filter === key}">${label}${rows.length ? ` <span class="chip-n">${count(key)}</span>` : ''}</button>`).join('');
}

function renderTalesList() {
  const body = document.getElementById('tl-body');
  if (!body || !state.tales || !state.tales.rows) return;
  renderTaleFilters();
  const t = state.tales, q = t.query.trim().toLowerCase();
  const rows = t.rows.filter(r => {
    const st = taleStage(r);
    if (t.filter === 'todo' && st === 'published') return false;
    if (!['todo', 'all'].includes(t.filter) && st !== t.filter && !(t.filter === 'idea' && st === 'empty')) return false;
    return !q || String(r.number).includes(q.replace('#', '')) || taleTitle(r).toLowerCase().includes(q);
  });
  const managing = projectKind() === 'manage';
  if (t.filter === 'published' || managing) rows.reverse();   // newest upload first
  const needs = q || managing ? [] : taleNeeds();
  const thumb = r => {
    const v = taleVideo(r.number);
    return v && v.video_file
      ? `<img class="tl-thumb" alt="" aria-hidden="true" src="${videoStill(v, 'list')}">`
      : '<span class="tl-thumb tl-thumb-empty" aria-hidden="true"></span>';
  };
  const needHtml = needs.length && t.filter !== 'published' ? `
    <h3 class="tl-section">Needs you <span class="chip-n">${needs.length}</span></h3>
    <div class="tl-needs">${needs.map(nd => nd.group ? `
      <button type="button" class="tl-need" data-tl-group="${nd.group}">
        <span class="tl-need-icon" aria-hidden="true">${navSvg(nd.group === 'upload' ? 'upload' : 'tales')}</span>
        <span class="tl-need-text"><strong>${esc(nd.text)}</strong><span class="muted">#${esc(nd.sub)}</span></span>
        <span class="tl-chevron" aria-hidden="true"></span>
      </button>` : `
      <button type="button" class="tl-need" data-tale="${nd.row.number}"${t.open === nd.row.number ? ' aria-current="true"' : ''}>
        ${thumb(nd.row)}
        <span class="tl-need-text"><strong>${esc(nd.text)}</strong><span class="muted">#${nd.row.number} ${esc(taleTitle(nd.row))}</span></span>
        <span class="tl-date muted">${esc(fmtTaleDate(nd.row.number))}</span>
      </button>`).join('')}</div>` : '';
  const nextIdea = t.rows.find(r => taleStage(r) === 'idea');
  // Several at once: render several from To render, write several from Ideas.
  const pickable = ['render', 'idea'].includes(t.filter);
  const writing = t.filter === 'idea';
  const picking = pickable && t.pick;
  const pickBtn = pickable && rows.length > (writing ? 0 : 1) && !q
    ? `<button type="button" class="tl-fill" data-tl-pick>${picking ? 'Cancel' : writing ? 'Select' : 'Render several'}</button>` : '';
  const noLink = t.filter === 'published' ? t.rows.filter(r => taleStage(r) === 'published' && !r.youtube_id).length : 0;
  const planNote = nextIdea && t.filter === 'todo' && !q ? `<span class="muted">next to write: #${nextIdea.number}</span>`
    : noLink && t.olderDone && !t.backfillNote ? `<button type="button" class="tl-fill" data-tl-backfill title="Copies each missing link from the YouTube numbers (Numbers tab). Links already recorded are kept.">Fill ${noLink} missing link${noLink === 1 ? '' : 's'}</button>` : '';
  const fillNote = t.filter === 'published' && t.backfillNote ? `<p class="tl-fill-note muted">${esc(t.backfillNote)}</p>` : '';
  const importHtml = managing && !q ? (t.rows.length ? `<div class="tl-import">
      <span class="tl-need-text"><strong>New on the channel?</strong><span class="muted">Adds the videos not here yet.</span></span>
      <button type="button" data-tl-import>Import from YouTube</button>
    </div>` : '') + `<div class="tl-import">
      <span class="tl-need-text"><strong>Set up from the channel</strong><span class="muted">Brings in its videos and numbers and suggests the settings, to make new videos here.</span></span>
      <button type="button" class="btn-primary" data-tl-setup>Set up</button>
    </div>` : '';
  const loaded = new Map([...body.querySelectorAll('img.tl-thumb')].map(v => [v.getAttribute('src'), v]));
  body.innerHTML = `${needHtml}${importHtml}
    <div class="tl-section-row"><h3 class="tl-section">${managing ? 'On YouTube' : t.filter === 'todo' ? 'The plan' : esc((TALE_FILTERS.find(f => f[0] === t.filter) || [, ''])[1])}</h3>${pickBtn || planNote}</div>${fillNote}
    ${t.ideaNote ? `<p class="tl-fill-note muted" role="status">${esc(t.ideaNote)}</p>` : ''}
    ${picking ? `<p class="tl-fill-note muted">${writing ? 'Tick one, several or All, then write their scripts, swap them for new ones, or remove them.' : `Tick the ${esc(videoLabel(true))} to render together. You read each script on the next page before anything starts.`}</p>` : ''}
    <div class="tl-rows">${rows.length ? rows.map(r => {
      const st = TALE_STAGES[taleStage(r)];
      if (picking) {
        const on = t.pick.has(r.number);
        return `<button type="button" class="tl-row tl-pickable" data-tl-pick-row="${r.number}" aria-pressed="${on}">
        <span class="tl-check" aria-hidden="true"></span>
        <span class="tl-num">#${r.number}</span>
        <span class="tl-date muted">${esc(fmtTaleDate(r.number))}</span>
        <span class="tl-title">${esc(taleTitle(r)) || '<span class="muted">(no title)</span>'}</span>
      </button>`;
      }
      return `<button type="button" class="tl-row" data-tale="${r.number}"${t.open === r.number ? ' aria-current="true"' : ''}>
        <span class="tl-num">#${r.number}</span>
        <span class="tl-date muted">${esc(fmtTaleDate(r.number))}</span>
        <span class="tl-title">${esc(taleTitle(r)) || '<span class="muted">(no title)</span>'}</span>
        <span class="pill ${st.cls}">${st === TALE_STAGES.published && !r.youtube_id ? 'No link' : st.label}</span>
      </button>`;
    }).join('') : taleListEmptyHtml(managing)}</div>
    ${picking ? `<div class="tl-pickbar${writing ? ' is-ideas' : ''}">
      <button type="button" data-tl-pick-all>${t.pick.size ? 'None' : `All ${pickableNumbers().length}`}</button>
      ${writing ? `<button type="button" data-tl-idea-new${t.pick.size ? '' : ' disabled'}>New ideas</button>
      <button type="button" class="tl-danger" data-tl-idea-remove${t.pick.size ? '' : ' disabled'}>Remove</button>` : ''}
      ${writing ? `<button type="button" class="btn-primary" data-tl-review${writableNumbers().length ? '' : ' disabled'}>Write ${writableNumbers().length || ''} script${writableNumbers().length === 1 ? '' : 's'}</button>`
        : `<button type="button" class="btn-primary" data-tl-review${t.pick.size ? '' : ' disabled'}>Review ${t.pick.size || ''} and render</button>`}
    </div>` : ''}
    ${managing ? '' : `<p class="tl-ideas"><button type="button" data-tl-ideas>Add ideas</button> <span class="muted">${conceptListLeftText()}</span></p>`}`;
  // A picture already loaded moves over to the new list: drawn afresh, every
  // one went blank for a moment whenever one video changed.
  body.querySelectorAll('img.tl-thumb').forEach(v => {
    const old = loaded.get(v.getAttribute('src'));
    if (old) { loaded.delete(v.getAttribute('src')); v.replaceWith(old); }
  });
}

app.addEventListener('input', (ev) => {
  if (ev.target.id !== 'tl-search') return;
  state.tales.query = ev.target.value;
  renderTalesList();
});
app.addEventListener('click', async (ev) => {
  const imp = ev.target.closest('[data-tl-import]');
  if (imp) { importFromChannel(imp); return; }
  if (ev.target.closest('[data-tl-ideas]')) { goToPlace('ideas'); return; }
  if (ev.target.closest('[data-tl-setup]')) { openChannelSetup(); return; }
  const f = ev.target.closest('[data-tl-filter]');
  if (f) { state.tales.filter = f.dataset.tlFilter; state.tales.pick = null; state.tales.ideaNote = ''; renderTalesList(); return; }
  const t = state.tales;
  if (ev.target.closest('[data-tl-pick]')) { t.pick = t.pick ? null : new Set(); renderTalesList(); return; }
  const pr = ev.target.closest('[data-tl-pick-row]');
  if (pr) {
    const n = Number(pr.dataset.tlPickRow);
    if (t.pick.has(n)) t.pick.delete(n); else t.pick.add(n);
    renderTalesList();
    return;
  }
  if (ev.target.closest('[data-tl-pick-all]')) {
    t.pick = new Set(t.pick.size ? [] : pickableNumbers());
    renderTalesList();
    return;
  }
  if (ev.target.closest('[data-tl-idea-remove]')) { removeIdeas([...t.pick].sort((a, b) => a - b)); return; }
  if (ev.target.closest('[data-tl-idea-new]')) { replaceIdeas([...t.pick].sort((a, b) => a - b)); return; }
  if (ev.target.closest('[data-tl-review]')) { openRenderReview(t.filter === 'idea' ? writableNumbers() : [...t.pick].sort((a, b) => a - b), t.filter === 'idea'); return; }
  const g = ev.target.closest('[data-tl-group]');
  if (g) {
    if (g.dataset.tlGroup === 'upload') goToPlace('upload');
    else if (g.dataset.tlGroup === 'empty') goToPlace('ideas');
    else if (g.dataset.tlGroup === 'write') { state.tales.filter = 'idea'; state.tales.pick = new Set(ideasDueSoon()); renderTalesList(); document.getElementById('tl-body').scrollTop = 0; }
    else { state.tales.filter = 'render'; state.tales.pick = new Set(); renderTalesList(); document.getElementById('tl-body').scrollTop = 0; }
    return;
  }
  const row = ev.target.closest('[data-tale]');
  if (row) { openTale(Number(row.dataset.tale)); return; }
  if (ev.target.closest('[data-tale-back]')) { closeTale(); return; }
  if (ev.target.closest('[data-tale-unlock]')) {
    const v = taleVideo(t.open);
    if (v) moveVideo(v.folder, v.location);
    return;
  }
  if (ev.target.closest('[data-tale-details]')) {
    state.tales.details = !state.tales.details;
    const page = document.getElementById('tale-page');
    page.classList.toggle('tp-show-details', !!state.tales.details);
    ev.target.closest('[data-tale-details]').setAttribute('aria-expanded', state.tales.details);
    const note = page.querySelector('.tp-fold-note');
    if (note) note.hidden = state.tales.details;
    return;
  }
  const tp = ev.target.closest('[data-tp]');
  if (tp) {
    const v = taleVideo(state.tales.open);
    if (tp.dataset.tp === 'approve' && v) moveVideo(v.folder, v.location);
    else if (tp.dataset.tp === 'publish') goToPlace('upload');
    else if (tp.dataset.tp === 'number') changeNumber(state.tales.open);
    else if (tp.dataset.tp === 'run') document.getElementById('manage-run-video-btn')?.click();
  }
});

app.addEventListener('submit', async (ev) => {
  const form = ev.target.closest('[data-tale-link]');
  if (!form) return;
  ev.preventDefault();
  const n = state.tales.open, row = state.tales.rows.find(r => r.number === n);
  if (!row) return;
  const btn = form.querySelector('button');
  btn.disabled = true;
  try {
    const res = await api('POST', '/api/youtube-link', { project: state.project, number: n, link: form.querySelector('input').value });
    row.youtube_id = res.youtube_id;
  } catch (e) {
    alert(`Not saved: ${e.message}`);
    btn.disabled = false;
    return;
  }
  form.closest('.tp-link-wrap').outerHTML = taleLinkHtml(row);
  refreshTaleHead(row);
  refreshTaleVideo(row);
  renderTalesList();
});
app.addEventListener('click', async (ev) => {
  const b = ev.target.closest('[data-tl-backfill]');
  if (!b) return;
  b.disabled = true;
  const t = state.tales;
  try {
    const res = await api('POST', '/api/youtube-links/backfill', { project: state.project });
    t.backfillNote = `Filled ${res.filled.length}.` + (res.missing.length
      ? ` Still without a link: ${numberRanges(res.missing)}. Scheduled videos only reach the Numbers tab once public; paste those by hand.` : '');
  } catch (e) {
    alert(`Not filled: ${e.message}`);
    b.disabled = false;
    return;
  }
  renderTalesView();   // reload every row with its new link
});

function setRowWorkflow(tr, id) {
  const sel = tr && tr.querySelector('.mf-type');
  if (!sel || sel.value === id) return;
  sel.value = id;
  sel.dispatchEvent(new Event('change', { bubbles: true }));
  const pick = tr.querySelector('.mf-wf-pick');   // drawn again with its slots
  if (pick) pick.focus();
}
app.addEventListener('change', ev => {
  const pick = ev.target.closest('#tale-page .mf-wf-pick');
  if (pick) setRowWorkflow(pick.closest('tr'), pick.value);
  const el = ev.target.closest('.wfs-video [data-wfs], .wfs-video [data-wfs-switch]');
  if (el) {
    const wf = rowWorkflow(el.closest('tr')), project = wfsOwn(wf, state.projectWorkflowSettings);
    if (el.dataset.wfs) saveVideoSetting(el, el.dataset.wfs, wfsTyped(wf, el, project));
    else saveVideoSetting(el, el.dataset.wfsSwitch, wfsSwitched(wf, el, project));
  }
});
app.addEventListener('toggle', ev => {
  if (!ev.target.matches || !ev.target.matches('.wfs-video') || !ev.target.isConnected) return;
  state.wfsOpen = { ...state.wfsOpen, [ev.target.closest('tr').dataset.number]: ev.target.open };
}, true);
app.addEventListener('click', ev => {
  const b = ev.target.closest('#tale-page [data-wf-reset]');
  if (b) setRowWorkflow(b.closest('tr'), state.defaultWorkflow);
  const back = ev.target.closest('.wfs-video [data-wfs-back]');
  if (back) saveVideoSetting(back, back.dataset.wfsBack, undefined);
});

// [1,2,3,7] -> "#1-#3, #7"
function numberRanges(nums) {
  const out = [];
  for (let i = 0; i < nums.length; i++) {
    let j = i;
    while (j + 1 < nums.length && nums[j + 1] === nums[j] + 1) j++;
    out.push(j > i ? `#${nums[i]}-#${nums[j]}` : `#${nums[i]}`);
    i = j;
  }
  return out.join(', ');
}

// An uploaded Tale's video files go; YouTube's copy is what plays after.
async function removeLocalVideo(n) {
  const row = state.tales.rows.find(r => r.number === n);
  if (!row || !row.youtube_id) return;
  const date = talePublishDate(n);
  const later = date && date > new Date();
  const ok = await confirmModal(`Delete #${n}'s copy on the server? YouTube keeps the video, and this page plays it from there.`
    + (later ? ` It goes public on ${fmtTaleDate(n, true)}; until then only you can play it, in YouTube Studio.` : '')
    + ' The script stays.', 'Delete server copy');
  if (!ok) return;
  try {
    await api('POST', '/api/videos/remove-local', { project: state.project, number: n });
  } catch (e) {
    alert(`Not removed: ${e.message}`);
    return;
  }
  await reloadVideos();
  if (state.tales.open !== n) return;
  refreshTaleHead(row);
  refreshTaleVideo(row);
}

// Unsaved edits on the open Tale: ask before they are thrown away.
async function leaveTaleOk() {
  if (state.view === 'creative' && creativePageChanges()
      && !await confirmModal('The Creative page has changes that are not saved. Leave without saving them?', 'Leave without saving')) return false;
  if (publishSettingsChanges()
      && !await confirmModal('The Publish settings have changes that are not saved. Leave without saving them?', 'Leave without saving')) return false;
  if (state.view !== 'tales' || !state.tales || !state.tales.open) return true;
  const ideaForm = document.querySelector('#tale-page [data-tale-idea]');
  const openRow = (state.manageRows || [])[0];
  if (ideaForm && openRow && openRow.concept && ['title', 'idea', 'line'].some(k => ideaForm.elements[k].value.trim() !== String(openRow.concept[k] || '').trim())
      && !await confirmModal(`The idea for #${openRow.number} has changes that are not saved. Leave without saving them?`, 'Leave without saving')) return false;
  const dirty = (state.manageRows || []).filter(row => {
    const tr = document.querySelector(`#manage-table-wrap tr[data-number="${row.number}"]`);
    return tr && rowHasUnsavedChanges(row, tr);
  }).map(r => r.number);
  if (!dirty.length) return true;
  return confirmModal(`${numberRanges(dirty)} ${dirty.length === 1 ? 'has' : 'have'} changes that are not saved. Leave without saving them?`, 'Leave without saving');
}

// opts.push: on a phone the page replaces the list, so it gets a history
// entry and the phone's back gesture returns to the list.
async function openTale(n, { push = true, scroll = true } = {}) {
  const t = state.tales;
  if (!t || !t.rows) return;
  if (t.open !== n && !await leaveTaleOk()) return;
  const row = t.rows.find(r => r.number === n);
  if (!row) return;
  const onPhone = phoneLayout.matches;
  if (onPhone && push && !(history.state && history.state.tale)) history.pushState({ tale: n }, '');
  else if (onPhone && push) history.replaceState({ tale: n }, '');
  // A Tale waiting to render opens with its text showing: the script is
  // read before Render, every time. Elsewhere it stays folded.
  if (t.open !== n) { t.details = taleStage(row) === 'render'; state.scriptAsText = false; }
  t.open = n;
  document.getElementById('tales').dataset.open = onPhone ? '1' : '0';
  document.querySelectorAll('#tl-body [data-tale]').forEach(b => {
    if (Number(b.dataset.tale) === n) b.setAttribute('aria-current', 'true'); else b.removeAttribute('aria-current');
  });
  renderTalePage(row);
  if (scroll) { if (onPhone) window.scrollTo(0, 0); else document.getElementById('tale-page').scrollIntoView({ block: 'nearest' }); }
}

async function closeTale() {
  if (!state.tales || !state.tales.open) return;
  if (!await leaveTaleOk()) return;
  if (history.state && history.state.tale) { history.back(); return; }   // popstate below does the rest
  showTalesList();
}
function showTalesList() {
  const el = document.getElementById('tales');
  if (!el || !phoneLayout.matches) return;
  const video = document.querySelector('#tale-page video');
  if (video) video.pause();
  state.tales.open = null;
  el.dataset.open = '0';
  document.getElementById('tale-page').innerHTML = '';
  state.manageRows = [];
  window.scrollTo(0, 0);
}
window.addEventListener('popstate', () => {
  if (document.body.classList.contains('player-is-full')) return;
  if (state.view === 'tales' && state.tales && state.tales.open && phoneLayout.matches && !(history.state && history.state.tale)) showTalesList();
});

// An empty slot has nothing to move, an imported video keeps the number
// the channel gave it, and once its date has passed a place is fixed.
function canChangeNumber(row) {
  return projectKind() !== 'manage' && !row.imported && !row.passed && taleStage(row) !== 'empty';
}

// Change number (dream_step.swap_numbers): the line under the header turns
// into "#166 to [New, or any number] Move". Any number whose date is
// still ahead will do, also one that is on YouTube.
async function changeNumber(n) {
  const meta = document.querySelector('#tale-page .tp-meta');
  if (!meta) return;
  let plan;   // the page may not have loaded every number
  try { plan = await api('GET', `/api/numbers?project=${encodeURIComponent(state.project)}`); }
  catch (e) { await noticeModal(e.message); return; }
  if (!meta.isConnected || state.tales.open !== n) return;
  const others = plan.rows.filter(r => r.number !== n && !r.imported && !r.passed);
  meta.innerHTML = `<form class="tp-move"><b>#${n}</b><span aria-hidden="true">&rarr;</span>
      <select aria-label="New number" required><option value="" disabled selected>Choose</option><option value="end">New (#${plan.end})</option>
        ${others.map(r => `<option value="${r.number}">#${r.number} ${esc(r.title || '(no idea yet)')}${r.uploaded ? ' (on YouTube)' : ''}</option>`).join('')}</select>
      <button type="submit" class="btn-primary">Move</button>
      <button type="button" class="tp-move-x" aria-label="Cancel" title="Cancel">&times;</button></form>`;
  const form = meta.firstElementChild;
  form.querySelector('select').focus();
  form.querySelector('.tp-move-x').onclick = () => {
    const row = state.tales.rows.find(r => r.number === n);
    if (row) refreshTaleHead(row);
  };
  form.onsubmit = ev => {
    ev.preventDefault();
    const to = form.querySelector('select').value;
    if (to) moveToNumber(plan.rows.find(r => r.number === n), to === 'end' ? null : plan.rows.find(r => r.number === Number(to)), plan.end);
  };
}

// What the move does, in a dialog, then the move. Nothing on YouTube
// changes now, so it says what will be asked at the upload.
async function moveToNumber(row, other, end) {
  if (!row || !await leaveTaleOk()) return;
  const n = row.number;
  const name = r => `#${r.number} ${r.title || '(no idea yet)'}`;
  const date = k => { const d = fmtTaleDate(k, true); return d ? ` (${d})` : ''; };
  const onYouTube = r => `${name(r)} is already on YouTube, and stays there as it is for now.`;
  let what, warn = '';
  if (!other) {
    what = `You will move ${name(row)} to a new number, #${end}${date(end)}. #${n} stays in the plan and needs a new idea.`;
    if (row.uploaded) warn = `${onYouTube(row)} When you upload another video as #${n}, you choose whether this one gets its new number there or is deleted.`;
  } else {
    what = `You will exchange ${name(row)} with ${name(other)}. This one gets #${other.number}${date(other.number)}, the other gets #${n}${date(n)}.`;
    if (row.uploaded && other.uploaded) warn = 'Both are already on YouTube, and keep their old numbers there for now. Compare with YouTube, on Publish, can exchange them there too.';
    else if (row.uploaded || other.uploaded) {
      const [up, down] = row.uploaded ? [row, other] : [other, row];
      warn = `${onYouTube(up)} When you upload ${name(down)}, you choose whether the uploaded video gets its new number there or is deleted.`;
    }
  }
  const answer = await pbSheet(other ? `Exchange #${n} and #${other.number}?` : `Move #${n} to #${end}?`,
    `<p class="tp-move-what">${esc(what)}</p>${warn ? `<p class="mf-choice-note is-warn">${esc(warn)}</p>` : ''}`,
    other ? 'Exchange' : 'Move');
  if (!answer) return;
  await releaseTalePlayer();
  try {
    const r = await api('POST', '/api/numbers/swap', { project: state.project, number: n, with: other ? other.number : null });
    // Every row and video is read again, and the page follows the video.
    await refreshStatusCounts();
    await reloadVideos();
    await reloadTalesRows();
    state.manageRows = [];   // the editor still holds the old number
    const at = r.numbers[1];
    if (state.tales.rows.some(x => x.number === at)) await openTale(at, { push: false });
    else state.tales.want = at;   // loadOlderTales opens it
  } catch (e) {
    const now = state.tales.rows.find(r => r.number === state.tales.open);
    if (now) refreshTaleVideo(now);
    await noticeModal(e.message);
  }
}

function taleHeadHtml(row) {
  const n = row.number, stage = taleStage(row), st = TALE_STAGES[stage];
  // An imported video has its own date and time, shown in this device's time zone.
  const own = row.published_at ? new Date(row.published_at) : null;
  const ownOk = own && !isNaN(own);
  const date = ownOk ? own.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric' }) : fmtTaleDate(n, true);
  const time = ownOk ? own.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })
    : state.schedule && state.schedule.time_of_day_local ? state.schedule.time_of_day_local.slice(0, 5) : '';
  const outWord = ownOk && own < new Date() ? 'went out' : 'goes out';
  const steps = TALE_STEPS.map((label, i) => `<li class="${i < st.step ? 'is-done' : i === st.step ? 'is-now' : ''}"${i === st.step ? ' aria-current="step"' : ''}><span class="tp-step-bar"></span><span>${label}</span></li>`).join('');
  // The one thing to do next, at the top. Script and render use the
  // editor's own button (it knows what is missing and asks first).
  const main = {
    watch: '<button type="button" class="btn-primary" data-tp="approve" title="Moves the video to Reviewed. Nothing is uploaded.">Approve video</button>',
    ready: '<button type="button" class="btn-primary" data-tp="publish">Go to Publish</button>',
    empty: '',   // the idea form below is the next step: nothing to write from yet
    published: row.youtube_id ? `<a class="tp-link-btn" href="https://youtu.be/${esc(row.youtube_id)}" target="_blank" rel="noopener">Open on YouTube</a>` : '',
  }[stage] ?? `<button type="button" class="btn-primary" data-tp="run">${stage === 'render' ? 'Render video' : 'Write the script'}</button>`;
  return `<header class="tp-head">
      <div class="tp-head-main">
        <div class="tp-meta">#${n}${canChangeNumber(row) ? ' <button type="button" class="pb-link tp-number" data-tp="number">Change number</button>' : ''}${date ? ` &middot; ${outWord} ${esc(date)}${time ? `, ${esc(time)}` : ''}` : ''}</div>
        <h2 class="tp-title">${esc(taleTitle(row)) || '(no title yet)'}</h2>
        ${String(row.premise || '').trim() && !(row.concept && (stage === 'idea' || stage === 'empty')) ? `<p class="tp-idea">${esc(row.premise.trim())}</p>` : ''}
      </div>
      <div class="tp-main-action">${main}</div>
      <ol class="tp-steps" aria-label="Stage: ${st.label}">${steps}</ol>
    </header>`;
}

function taleVideoHtml(row) {
  const stage = taleStage(row);
  const yt = /^[\w-]{6,20}$/.test(row.youtube_id || '') ? row.youtube_id : null;
  if (!taleVideo(row.number) && stage === 'published' && yt) {
    // youtube-nocookie: no YouTube cookies until the video is played.
    return `<section class="tp-video tp-yt" aria-label="Video">${navigator.onLine
      ? `<div class="tp-yt-frame"><iframe src="https://www.youtube-nocookie.com/embed/${yt}?playsinline=1&rel=0" title="#${row.number} on YouTube" allow="encrypted-media; picture-in-picture; fullscreen" allowfullscreen loading="lazy" referrerpolicy="strict-origin-when-cross-origin"></iframe></div>`
      : `<p class="muted m-0">Offline. This ${esc(videoLabel())} plays from YouTube once the tool can reach the internet.</p>`}
      <p class="muted tp-yt-note">From YouTube; no copy on the server.${talePublishDate(row.number) > new Date() ? ` Scheduled: plays here once public on ${esc(fmtTaleDate(row.number, true))}.` : ''} <a href="https://youtu.be/${yt}" target="_blank" rel="noopener">Open on YouTube</a></p>
    </section>`;
  }
  if (!taleVideo(row.number) && (stage === 'idea' || stage === 'empty') && row.concept) return taleIdeaHtml(row);
  return taleVideo(row.number)
    ? '<section class="tp-video card sidebar-player" id="sidebar-player-card" aria-label="Video"></section>'
    : `<section class="tp-video tp-novideo" aria-label="Video"><p class="muted m-0">${stage === 'idea' ? 'No script yet. Write the script, then render.' : stage === 'published' ? 'Uploaded, with no copy on the server. Add its YouTube link above to play it here.' : 'No video yet. It appears here once rendered.'}</p></section>`;
}

// An idea is edited and removed on its own page, as a script is: it goes
// back into the concept list on the same number. Removing it leaves the
// number empty (numbers are publish dates); the next ideas fill it.
function taleIdeaHtml(row) {
  const c = row.concept || {};
  const empty = taleStage(row) === 'empty';
  return `<form class="tp-video tp-idea-form" data-tale-idea aria-label="Idea">
      ${empty ? '<p class="muted m-0">No idea yet. Type one, or go to Ideas.</p>' : ''}
      <label>Title<input type="text" name="title" maxlength="120" value="${esc(c.title || '')}" required></label>
      <label>Idea<textarea name="idea" rows="3" required>${esc(c.idea || '')}</textarea></label>
      <label><span>Line <span class="muted">(optional)</span></span><textarea name="line" rows="2">${esc(c.line || '')}</textarea></label>
      <div class="tp-idea-actions">
        <button type="submit">Save idea</button>
        ${empty ? '' : '<button type="button" class="tp-idea-remove" data-tale-idea-remove>Remove idea</button>'}
      </div>
      ${row.idea_source ? `<p class="muted m-0 clip-from">From a clip: ${esc(row.idea_source.action)} <a href="${esc(row.idea_source.url)}" target="_blank" rel="noopener">Watch it at ${esc(row.idea_source.start)}</a></p>` : ''}
      <p class="tp-idea-msg muted" role="status"></p>
    </form>`;
}

// After an idea changes: its row again from the server, then the list
// and its page.
async function reloadTaleRow(n) {
  if (!state.tales || !state.tales.rows) return;
  const numbers = [].concat(n);
  const res = takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=${numbers.join(',')}`));
  const rows = state.tales.rows;
  for (const fresh of res.rows || []) {
    const i = rows.findIndex(r => r.number === fresh.number);
    if (i >= 0) rows[i] = fresh;
  }
  await refreshStatusCounts();
  renderTalesList();
  const open = (res.rows || []).find(r => r.number === state.tales.open);
  if (open) renderTalePage(open);
}

// Several ideas at once, from the Ideas list's ticks. Remove leaves each
// number empty; New ideas asks the AI for a new idea on each of the same
// numbers (billed), told the old ones were turned down.
async function removeIdeas(numbers) {
  const t = state.tales;
  if (!numbers.length) return;
  const list = fmtRanges(numbers);
  if (!await confirmModal(`Remove ${numbers.length} idea${numbers.length === 1 ? '' : 's'} (#${list})? The numbers stay in the plan, empty, until new ideas fill them. A copy is kept.`, 'Remove')) return;
  try {
    await api('POST', '/api/concept-list/remove', { project: state.project, numbers });
    t.pick = null;
    t.ideaNote = `Removed #${list}.`;
    await reloadTaleRow(numbers);
  } catch (e) {
    t.ideaNote = `Not removed: ${e.message}`;
    renderTalesList();
  }
}
async function replaceIdeas(numbers) {
  const t = state.tales;
  if (!numbers.length) return;
  const list = fmtRanges(numbers);
  if (!await confirmModal(`Swap ${numbers.length} idea${numbers.length === 1 ? '' : 's'} (#${list}) for ${numbers.length === 1 ? 'a new one' : 'new ones'}? The AI writes a new idea for ${numbers.length === 1 ? 'it' : 'each number'}. This is a billed request. A copy of the old ideas is kept.`, 'Get new ideas')) return;
  t.pick = null;
  t.ideaNote = `Writing new ideas for #${list}. This can take a minute or two.`;
  renderTalesList();
  try {
    const trends = document.getElementById('concepts-use-trends');
    await api('POST', '/api/concepts', { project: state.project, count: numbers.length, replace: numbers,
      use_trends: !!(trends && trends.checked),
      trend_projects: [...document.querySelectorAll('.concepts-trend-project:checked')].map(cb => cb.value) });
    t.ideaNote = `New ideas for #${list}.`;
    await reloadTaleRow(numbers);
  } catch (e) {
    t.ideaNote = `No new ideas: ${e.message}`;
    renderTalesList();
  }
}

app.addEventListener('submit', async (ev) => {
  const form = ev.target.closest('[data-tale-idea]');
  if (!form) return;
  ev.preventDefault();
  const n = state.tales.open, msg = form.querySelector('.tp-idea-msg');
  const btn = form.querySelector('button[type="submit"]');
  btn.disabled = true;
  try {
    await api('POST', '/api/concept-list/idea', { project: state.project, number: n,
      title: form.elements.title.value, idea: form.elements.idea.value, line: form.elements.line.value });
    await reloadTaleRow(n);
  } catch (e) {
    btn.disabled = false;
    msg.textContent = `Not saved: ${e.message}`;
  }
});
app.addEventListener('click', async (ev) => {
  if (!ev.target.closest('[data-tale-idea-remove]')) return;
  const n = state.tales.open;
  if (!await confirmModal(`Remove the idea for #${n}? #${n} stays in the plan, empty, until a new idea fills it. A copy is kept.`, 'Remove idea')) return;
  try {
    await api('POST', '/api/concept-list/remove', { project: state.project, number: n });
    await reloadTaleRow(n);
  } catch (e) {
    const msg = document.querySelector('#tale-page .tp-idea-msg');
    if (msg) msg.textContent = `Not removed: ${e.message}`;
  }
});

// Where an uploaded Tale is on YouTube. Uploads record it; older ones may
// not have it, and a person can paste or correct it here. A recorded link
// folds away behind "Change link"; an imported video's link came from the
// channel itself, so it has none to change.
function taleLinkHtml(row) {
  if (taleStage(row) !== 'published' || (row.imported && row.youtube_id)) return '';
  const form = `<form class="tp-link" data-tale-link>
      <label for="tp-link-input">YouTube link</label>
      <div class="tp-link-row">
        <input id="tp-link-input" type="text" inputmode="url" autocomplete="off" spellcheck="false" placeholder="Paste the video's link" value="${row.youtube_id ? `https://youtu.be/${esc(row.youtube_id)}` : ''}">
        <button type="submit">Save</button>
      </div>
      ${row.youtube_id ? '' : '<p class="muted tp-link-hint">No link recorded. Paste it from YouTube or Studio, or fill the missing ones from the Uploaded list.</p>'}
    </form>`;
  return `<div class="tp-link-wrap">${row.youtube_id ? `<details class="tp-link-edit"><summary>Change link</summary>${form}</details>` : form}</div>`;
}

// Several Tales to render together: each one's text in full, the tick to
// leave one out, and Manage's own Render button for every ticked row --
// the same saving, picture and replace questions as one Tale gets.
// write: the Tales are ideas. The page opens the same way, then asks to
// write their scripts with AI (the usual confirm), and shows them here to
// read before rendering.
async function openRenderReview(numbers, write = false) {
  const t = state.tales;
  if (!numbers.length || !await leaveTaleOk()) return;
  t.reviewNumbers = numbers;
  const rows = numbers.map(n => t.rows.find(r => r.number === n)).filter(Boolean);
  const onPhone = phoneLayout.matches;
  if (onPhone) history.pushState({ tale: 'review' }, '');
  t.open = 'review';
  t.details = true;
  document.getElementById('tales').dataset.open = onPhone ? '1' : '0';
  document.querySelectorAll('#tl-body [data-tale]').forEach(b => b.removeAttribute('aria-current'));
  const page = document.getElementById('tale-page');
  page.classList.add('tp-show-details', 'tp-review');
  page.innerHTML = `
    <div class="tp-top"><button type="button" class="tp-back" data-tale-back><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="m15 6-6 6 6 6"/></svg>${esc(videoLabel(true))}</button></div>
    <header class="tp-head"><div class="tp-head-main">
      <div class="tp-meta">${rows.length} ${esc(videoLabel(rows.length !== 1))}: ${esc(numberRanges(numbers))}</div>
      <h2 class="tp-title">${write ? 'Write scripts' : 'Review and render'}</h2>
    </div></header>
    <p class="tp-fold-note muted">${write ? 'Once the scripts are written, read them here, then render.' : `Read each script before rendering. Untick one to leave it out. Edits are saved when you render.`}</p>
    <div id="manage-table-wrap"></div>`;
  rows.forEach(r => manageOpenRows.add(r.number));
  state.manageRows = rows;
  renderManageTable();
  resumeActiveVideoGenJob();
  if (onPhone) window.scrollTo(0, 0); else page.scrollIntoView({ block: 'nearest' });
  if (write) handleManagePrimaryClick();
}

// Approved: the script and pictures stay the ones the video was made with
// (script_lock on the server, which refuses a change from anywhere else too).
function taleLockHtml(row) {
  if (taleStage(row) !== 'ready') return '';
  return `<div class="tp-locked" role="note"><p class="m-0">Approved, so the text and pictures are locked.</p><button type="button" data-tale-unlock>Move back to Active</button></div>`;
}

function renderTalePage(row) {
  document.getElementById('tale-page').classList.remove('tp-review');
  const page = document.getElementById('tale-page');
  const n = row.number;
  page.classList.toggle('tp-show-details', !!state.tales.details);
  // Uploaded: the YouTube text is what can still change, so it shows first
  // and the workflow and script fold away.
  const uploaded = taleStage(row) === 'published';
  page.classList.toggle('tp-uploaded', uploaded);
  // An empty slot has nothing to write or render from until it has an idea.
  page.classList.toggle('tp-empty-slot', taleStage(row) === 'empty');
  page.innerHTML = `
    <div class="tp-top"><button type="button" class="tp-back" data-tale-back><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="m15 6-6 6 6 6"/></svg>${esc(videoLabel(true))}</button></div>
    ${taleHeadHtml(row)}
    ${taleLinkHtml(row)}
    ${rewriteCardHtml(row)}
    <div class="tp-body">
      ${taleVideoHtml(row)}
      <div class="tp-edit">
        <div class="tp-edit-head"><h3>${uploaded ? 'On YouTube' : 'Workflow and text'}</h3>
          <button type="button" class="tp-details-toggle" data-tale-details aria-expanded="${!!state.tales.details}">${uploaded ? 'the workflow and script' : 'the generated text'}</button></div>
        <p class="tp-fold-note muted"${state.tales.details ? ' hidden' : ''}>${uploaded ? '' : 'Title, idea, script, description, tags and negative prompt are written by the model. Open them only to tweak.'}</p>
        ${taleLockHtml(row)}
        <fieldset class="tp-lock"${taleStage(row) === 'ready' ? ' disabled' : ''}><div id="manage-table-wrap"></div></fieldset>
      </div>
    </div>`;
  // The editor is Manage's own row, so saving, pictures and rendering work
  // exactly as they do there; app.css lays it out as a form.
  manageOpenRows.add(n);
  state.manageRows = [row];
  renderManageTable();
  resumeActiveVideoGenJob();
  loadRewrite();
  showTaleVideo();
  syncYouTubeUpdate();
}

// Update YouTube shows on an uploaded Tale's page while the YouTube
// sign-in works; otherwise a line says to reconnect.
function syncYouTubeUpdate() {
  const btn = document.getElementById('tp-yt-update');
  if (!btn) return;
  const page = document.getElementById('tale-page');
  const on = !!page && page.classList.contains('tp-uploaded') && !page.classList.contains('tp-review');
  // health is declared further down; before that line has run it can't be read yet.
  let h = null;
  try { h = health; } catch (e) { h = null; }
  const ok = !!(h && h.youtube && h.youtube.state === 'ok');
  btn.hidden = !(on && ok);
  const off = document.getElementById('tp-yt-offline');
  if (off) off.hidden = !(on && !ok && h && h.youtube);
}

// Saves any edits, then sends this Tale's title, description and tags to
// its video on YouTube (Update metadata: no re-upload, and the visibility
// and schedule stay as they are).
async function updateTaleOnYouTube() {
  const row = (state.manageRows || [])[0];
  if (!row) return;
  const n = row.number;
  if (!await confirmModal(`Update #${n}'s title, description and tags on YouTube? Its visibility and schedule stay as they are.`, 'Update YouTube')) return;
  if (manageEditedNumbers().includes(n)) {
    await saveManageText([n]);
    if (manageEditedNumbers().includes(n)) return;   // not saved: nothing is sent
  }
  const btn = document.getElementById('tp-yt-update');
  btn.disabled = true;
  const label = btn.textContent;
  btn.textContent = 'Updating...';
  const out = document.getElementById('manage-results');
  try {
    const data = await api('POST', '/api/upload/update-metadata', { project: state.project, numbers: String(n), reschedule: false });
    if (out) out.innerHTML = `<div class="card"><pre>${esc(data.log)}</pre></div>`;
  } catch (e) {
    if (out) out.innerHTML = `<div class="card"><pre>Not updated: ${esc(e.message)}</pre></div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = label;
  }
}

// Header and video again, the editor left alone: it may hold unsaved edits.
function refreshTaleHead(row) {
  const head = document.querySelector('#tale-page .tp-head');
  if (head) head.outerHTML = taleHeadHtml(row);
}
function refreshTaleVideo(row) {
  const old = document.querySelector('#tale-page .tp-video');
  if (!old) return;
  old.outerHTML = taleVideoHtml(row);
  showTaleVideo();
}

// The Tale's video in the player (Manage's side panel player, moved here).
// Prev/Next in full screen step through the same list as the panel did.
function showTaleVideo() {
  const t = state.tales;
  if (!t || !t.open) return;
  t.shownVideo = videoKey(taleVideo(t.open));
  if (!document.getElementById('sidebar-player-card')) return;
  const v = taleVideo(t.open);
  if (!v) return;
  state.mediaTab = v.location;
  state.mediaFilter = '';
  state.selected = { folder: v.folder, location: v.location, video_file: v.video_file };
  if (v.video_file) playVideo(v.folder, v.location, v.video_file, null, false);
  else { state.playerHtml = null; renderPlayerCard(); }
}

// After a move, delete, restore or render: the list's stages and the open
// Tale catch up. Called by renderSidebar in the new layout.
async function refreshTales() {
  if (state.view !== 'tales' || !state.tales || !document.getElementById('tales')) return;
  const wrap = document.getElementById('player-fs-wrap');
  if (isPlayerFull(wrap)) return;   // a review pass in full screen: catch up on leaving it
  await reloadVideos();
  renderTalesList();
  const row = state.tales.open && state.tales.rows.find(r => r.number === state.tales.open);
  if (row) { refreshTaleHead(row); refreshTaleVideo(row); }
}

// After a render: only the videos it made are fetched and drawn again. The
// rest of the list, the player and the editor stay as they are.
async function renderLanded(numbers, project) {
  const t = state.tales;
  if (!t || !t.rows || !numbers.length || project !== state.project || state.view !== 'tales' || !document.getElementById('tales')) return;
  const res = takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(project)}&numbers=${numbers.join(',')}`));
  if (state.tales !== t || project !== state.project) return;
  await reloadVideos();
  for (const fresh of res.rows || []) {
    const i = t.rows.findIndex(r => r.number === fresh.number);
    if (i >= 0) t.rows[i] = fresh;
  }
  if (isPlayerFull(document.getElementById('player-fs-wrap'))) return;   // caught up on leaving it
  renderTalesList();
  const row = numbers.includes(t.open) && t.rows.find(r => r.number === t.open);
  if (!row) return;
  refreshTaleHead(row);
  if (videoKey(taleVideo(t.open)) !== t.shownVideo) refreshTaleVideo(row);
}

const videoKey = v => v ? `${v.location}/${v.video_file}/${v.rendered_at}` : '';

// What changed while this page wasn't looking. A phone puts the page to
// sleep with the screen off, so a render could start and finish without it,
// and a picture drawn on another device was never noticed at all.
let catchingUp = false;
async function catchUp() {
  const t = state.tales, project = state.project;
  if (catchingUp || document.hidden || !t || !t.rows || state.view !== 'tales' || !inNewShell()) return;
  catchingUp = true;
  try {
    const keys = vids => new Map((vids || []).filter(v => v.video_file).map(v => [`${v.location}/${v.folder}`, [v.number, videoKey(v)]]));
    const then = keys(state.videos);
    const now = keys((await api('GET', `/api/videos?project=${encodeURIComponent(project)}`)).videos);
    const moved = new Set();
    for (const [a, b] of [[then, now], [now, then]]) {
      for (const [k, [n, key]] of a) if (n != null && (!b.has(k) || b.get(k)[1] !== key)) moved.add(n);
    }
    if (moved.size) await renderLanded([...moved], project);
    const shown = (state.manageRows || []).slice(0, 10);
    if (!shown.length || !document.getElementById('manage-table-wrap')) return;
    const res = await api('GET', `/api/manage-rows?project=${encodeURIComponent(project)}&numbers=${shown.map(r => r.number).join(',')}`);
    if (state.tales !== t || project !== state.project) return;
    const other = (a, b) => ['picture_stamps', 'title', 'positive_prompt'].some(k => JSON.stringify(a[k]) !== JSON.stringify(b[k]));
    const changed = shown.filter(row => { const f = (res.rows || []).find(r => r.number === row.number); return f && other(row, f); });
    if (!changed.length) return;
    // Text typed and not saved stays: then only the pictures change.
    const editing = manageEditedNumbers().length || document.activeElement?.closest?.('#manage-table-wrap');
    if (!editing) { await loadManageTable({ quiet: true }); return; }
    for (const row of changed) {
      row.picture_stamps = res.rows.find(r => r.number === row.number).picture_stamps;
      document.querySelectorAll(`#manage-table-wrap img[src*="/slot-image/${encodeURIComponent(project)}/${row.number}/"]`).forEach(img => {
        const [, workflow, slot] = img.getAttribute('src').match(/\/([^/]+)\/([^/?]+)\?/);
        img.src = slotPicture(row, row.number, workflow, slot);
      });
    }
  } catch (e) { /* the next look finds it */ } finally { catchingUp = false; }
}

// Prev/Next in full screen may have moved on to another Tale: on leaving
// full screen, show that Tale's page.
function followPlayerToTale() {
  if (state.view !== 'tales' || !state.tales || !state.tales.rows || !state.selected) return;
  if (isPlayerFull(document.getElementById('player-fs-wrap'))) return;
  const v = selectedVideo();
  if (v && v.number != null && v.number !== state.tales.open && state.tales.rows.some(r => r.number === v.number)) { openTale(v.number, { push: false }); return; }
  renderTalesList();
  const row = state.tales.rows.find(r => r.number === state.tales.open);
  if (row) refreshTaleHead(row);
}
document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement && inNewShell()) setTimeout(followPlayerToTale, 300); });

function uploadForm() {
  return `<div id="upload-tab-content"><div class="muted">loading upload template...</div></div>`;
}

// ---- Publish (v1.13.0) ------------------------------------------------
// What is ready to upload comes first, as videos to tick, each with the
// date it goes out, and the gaps between them that have no video yet;
// then what is on YouTube; then the settings, set once, as one line each,
// opened on a page of their own with one Save. Uploading is the same as
// before (runUploadNumbers): it still stops and asks about a renamed
// file, a video already on YouTube, or YouTube's daily upload limit. It
// used to start from a typed number range under the whole template.
const publishPage = { project: null, template: null, error: null, rows: [], picked: new Set(), view: 'main', saved: null, justSaved: false, channel: null, showResults: 0, mainScroll: 0, upload: null, following: null, logOpen: false };

const PB_CATEGORIES = [['1', 'Film & Animation'], ['2', 'Autos & Vehicles'], ['10', 'Music'], ['15', 'Pets & Animals'], ['17', 'Sports'],
  ['19', 'Travel & Events'], ['20', 'Gaming'], ['22', 'People & Blogs'], ['23', 'Comedy'], ['24', 'Entertainment'], ['25', 'News & Politics'],
  ['26', 'Howto & Style'], ['27', 'Education'], ['28', 'Science & Technology'], ['29', 'Nonprofits & Activism']];
const PB_LANGUAGES = [['en', 'English'], ['en-GB', 'English (UK)'], ['de', 'German'], ['fr', 'French'], ['es', 'Spanish'], ['it', 'Italian'],
  ['pt', 'Portuguese'], ['nl', 'Dutch'], ['pl', 'Polish'], ['sv', 'Swedish'], ['ja', 'Japanese'], ['ko', 'Korean'], ['zh', 'Chinese'], ['hi', 'Hindi'], ['ar', 'Arabic']];
const PB_DAYS = [['Monday', 'Mo'], ['Tuesday', 'Tu'], ['Wednesday', 'We'], ['Thursday', 'Th'], ['Friday', 'Fr'], ['Saturday', 'Sa'], ['Sunday', 'Su']];
// Run through humanizer, like the Creative page's.
const PB_TIPS = {
  channel: 'The YouTube channel this project uploads to. An upload to any other channel is refused.',
  days: 'The days a video goes out. Each one takes the next free day in number order.',
  time: 'When each video goes public, in the time zone beside it.',
  from: "The video and date the schedule starts from. Every later video's date is counted from here.",
  privacy: 'With no schedule, each video goes up at once with this privacy.',
  label: 'The word before the number in each title, as in Tale #12. Changing it renames nothing already uploaded.',
  category: "YouTube's category for every upload.",
  language: 'The language of the titles and descriptions.',
  kids: "YouTube's 'made for kids' setting, required by law. It turns off comments and personalised ads. Set it by what the videos are.",
  ai: "YouTube's label for realistic AI video. It's needed when a video shows a real person doing something they didn't, changes a real event, or shows a realistic scene that never happened.",
  footer: 'Added to the end of every description.',
  credit: 'Adds a line naming Dream Pipeline and the video model.',
  model: 'Leave it empty to name the model from the render workflow.',
  tags: "Added to every video's own tags. Viewers don't see them.",
};
const PB_LINKS = { kids: 'https://support.google.com/youtube/answer/9528076', ai: 'https://support.google.com/youtube/answer/14328491' };
// Each settings row on Publish opens the settings at its own part.
const PB_SECTIONS = { channel: 'pb-h-channel', schedule: 'pb-h-schedule', details: 'pb-h-details', description: 'pb-h-desc' };
// The header's height, for rows that stick just under it (the settings'
// way back): it is taller on a wide screen and grows with a phone's notch.
(() => {
  const head = document.querySelector('.app-header');
  if (!head) return;
  const set = () => document.documentElement.style.setProperty('--app-head', `${head.offsetHeight}px`);
  set();
  if (window.ResizeObserver) new ResizeObserver(set).observe(head);
})();
const PB_WARN = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9.5"/><path d="M12 7v6M12 16.5v.5"/></svg>';
const PB_BACK = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m15 6-6 6 6 6"/></svg>';

function pbTip(key) {
  const link = PB_LINKS[key] ? ` <a href="${PB_LINKS[key]}" target="_blank" rel="noopener">YouTube's rules</a>` : '';
  return `<p class="cp-tip" id="cp-tip-pb-${key}" hidden>${esc(PB_TIPS[key])}${link}</p>`;
}
function pbQ(key, label) { return cpQ(`pb-${key}`, label); }
function pbSchedule() { return (publishPage.template && publishPage.template.schedule) || null; }
function pbScheduleOn() { const s = pbSchedule(); return !!(s && s.enabled !== false); }
function pbTime(sch) { return String(((sch || pbSchedule()) || {}).time_of_day_local || '00:00').slice(0, 5); }
function pbDay(d) { return d ? d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' }) : ''; }
function pbWhen(n) { const d = talePublishDate(n); return d ? `${pbDay(d)}, ${pbTime()}` : ''; }
function pbNums(nums) {
  if (!nums.length) return '';
  const run = nums.every((n, i) => !i || n === nums[i - 1] + 1);
  return run && nums.length > 1 ? `#${nums[0]} to #${nums[nums.length - 1]}` : numberRanges(nums);
}
function pbTitle(n) {
  const row = publishPage.rows.find(r => r.number === n);
  return row ? taleTitle(row) : `${videoLabel()} #${n}`;
}

// Whether n's publish moment is still ahead, by the schedule's own clock.
function pbStillAhead(n, now = new Date()) {
  const own = (publishPage.rows.find(r => r.number === n) || {}).published_at;
  if (own) { const t = new Date(own); if (!isNaN(t)) return t > now; }
  const d = talePublishDate(n);
  if (!d) return false;
  const tz = (pbSchedule() || {}).timezone || 'UTC';
  let today, clock;
  try {
    today = new Intl.DateTimeFormat('en-CA', { timeZone: tz }).format(now);
    clock = new Intl.DateTimeFormat('en-GB', { timeZone: tz, hour: '2-digit', minute: '2-digit', hourCycle: 'h23' }).format(now);
  } catch (e) { today = now.toISOString().slice(0, 10); clock = now.toISOString().slice(11, 16); }
  const day = d.toISOString().slice(0, 10);
  return day > today || (day === today && clock < pbTime());
}

// The ready list: approved videos not on YouTube, in number order, with
// every gap between them (and before the first) that has no approved
// video, since a gap reaching its date breaks the run of dates.
function pbItems() {
  const uploaded = new Set((state.status || {}).uploaded || []);
  const nums = [...new Set((state.videos || []).filter(v => v.video_file && v.number != null).map(v => v.number))].filter(n => !uploaded.has(n));
  const ready = nums.filter(n => (taleVideo(n) || {}).location === 'reviewed').sort((a, b) => a - b);
  const watch = new Set(nums.filter(n => (taleVideo(n) || {}).location === 'active'));
  if (!ready.length) return { ready, items: [], uploaded };
  const below = [...uploaded].filter(n => n < ready[0]);
  const start = below.length ? Math.max(...below) + 1 : ready[0];
  const last = ready[ready.length - 1];
  const items = [];
  let gap = null;
  for (let n = start; n <= last; n++) {
    if (uploaded.has(n)) { gap = null; continue; }
    if (ready.includes(n)) { items.push({ kind: 'tale', n }); gap = null; continue; }
    const why = watch.has(n) ? 'watch' : 'none';
    if (gap && gap.why === why) gap.to = n;
    else { gap = { kind: 'gap', why, from: n, to: n }; items.push(gap); }
  }
  return { ready, items, uploaded, start, last };
}

function pbScheduleLine(t) {
  const s = (t && t.schedule) || {};
  if (s.enabled === false) return `Off. Videos go up ${(t.privacy_status || 'private')} at once`;
  const days = (s.days_of_week || []).map(d => String(d).trim().toLowerCase());
  const has = name => days.includes(name.toLowerCase());
  const which = PB_DAYS.every(([d]) => has(d)) ? 'Every day'
    : PB_DAYS.slice(0, 5).every(([d]) => has(d)) && !has('Saturday') && !has('Sunday') ? 'Weekdays'
    : PB_DAYS.filter(([d]) => has(d)).map(([d]) => d.slice(0, 3)).join(', ') || 'No days';
  const city = String(s.timezone || 'UTC').split('/').pop().replace(/_/g, ' ');
  return `${which} at ${pbTime(s)}, ${city} time`;
}
function pbDetailsLine(t) {
  const cat = (PB_CATEGORIES.find(([id]) => id === String(t.category_id)) || [, `Category ${t.category_id}`])[1];
  const lang = (PB_LANGUAGES.find(([c]) => c === t.default_language) || [, t.default_language || 'no language'])[1];
  return `${cat} · ${lang} · ${t.made_for_kids ? 'made for kids' : 'not for kids'} · AI label ${t.contains_synthetic_media ? 'on' : 'off'}`;
}
function pbDescriptionLine(t) {
  const tags = (t.default_tags || []).length;
  return [t.description_footer ? 'Footer' : 'No footer', t.credit_dream_pipeline === false ? 'no credit' : 'Dream Pipeline credit',
    tags ? `${tags} extra tag${tags === 1 ? '' : 's'}` : 'no extra tags'].join(' · ');
}

async function loadUploadTab(preservedScrollY) {
  const container = document.getElementById('upload-tab-content');
  if (!container) return;
  // renderMenu restores the scroll before this content arrives; restore
  // it again once it is in (see loadManageTable).
  const scrollY = preservedScrollY !== undefined ? preservedScrollY : window.scrollY;
  if (publishPage.project !== state.project) Object.assign(publishPage, { project: state.project, picked: new Set(), view: 'main', channel: null, upload: null, following: null });
  let tpl, rows;
  try {
    [tpl] = await Promise.all([api('GET', `/api/upload-template?project=${encodeURIComponent(state.project)}`), reloadVideos()]);
    publishPage.template = tpl.template || null;
    publishPage.error = tpl.error || null;
    state.schedule = (tpl.template && tpl.template.schedule) || null;
    state.scheduleCache = {};
    const { start, last } = pbItems();
    rows = start ? takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=${start}-${last}`)) : { rows: [] };
  } catch (e) {
    container.innerHTML = `<p class="cp-error">Could not load this page: ${esc(e.message)}</p>`;
    return;
  }
  if (!document.getElementById('upload-tab-content')) return;
  publishPage.rows = rows.rows || [];
  const toSettings = (state.connectOnLoad || publishPage.error) && publishPage.view !== 'settings';
  if (toSettings) publishPage.view = 'settings';
  renderPublish();
  // Just after an upload or an update, its log under the page is what to
  // see, not where the page was.
  if (publishPage.showResults > Date.now() - 30000) { publishPage.showResults = 0; pbShowResults(); } else window.scrollTo(0, toSettings ? 0 : scrollY);
  if (state.connectOnLoad) { state.connectOnLoad = false; startConnectProjectChannel(); } else loadProjectChannelStatus();
  refreshUploadRetryStatus();
  resumeUpload();
}

function renderPublish(keepSaved) {
  const container = document.getElementById('upload-tab-content');
  if (!container) return;
  const settings = publishPage.view === 'settings';
  const title = document.querySelector('.place-title');
  if (title) title.textContent = settings ? 'Publish settings' : 'Publish';
  container.innerHTML = settings ? publishSettingsHtml() : publishMainHtml();
  wirePublish(container);
  if (settings) {
    if (!keepSaved) publishPage.saved = pbCollect();
    pbsUpdateState();
    container.querySelectorAll('textarea.cp-grow').forEach(cpGrow);
  } else {
    publishPage.saved = null;
    paintUpload();
    pbUpdateBar();
  }
  if (publishPage.channel) pbShowChannel(publishPage.channel);
}

function publishMainHtml() {
  const t = publishPage.template || {};
  const { ready, items: planned, uploaded } = pbItems();
  // The ones already up stay in the list until the whole upload is done.
  const sent = uploadRuns() ? (publishPage.upload.uploads || []).filter(u => u.state === 'done' && !ready.includes(u.number)) : [];
  const items = [...planned, ...sent.map(u => ({ kind: 'tale', n: u.number }))].sort((a, b) => (a.n || a.from) - (b.n || b.from));
  const on = pbScheduleOn();
  const picked = ready.filter(n => publishPage.picked.has(n));
  const tale = n => `<label class="pb-tale"><input type="checkbox" data-pb-n="${n}"${picked.includes(n) ? ' checked' : ''}>
      <span class="pb-text"><span class="pb-title">${esc(pbTitle(n))}</span><span class="pb-when">#${n} · ${on ? `goes out ${esc(pbWhen(n))}` : `goes up ${esc(t.privacy_status || 'private')}`}</span><span class="pb-up-note" hidden></span></span><span class="pb-up-state"></span></label>`;
  const gap = g => {
    const label = g.from === g.to ? `#${g.from}` : g.to === g.from + 1 ? `#${g.from} and #${g.to}` : `#${g.from} to #${g.to}`;
    const d = on ? talePublishDate(g.from) : null;
    return `<div class="pb-gap">${PB_WARN}<span class="pb-text"><span class="pb-gap-title">${label}: ${g.why === 'watch' ? 'video to watch' : 'no video yet'}</span>${d ? `<span class="pb-when">#${g.from} goes out ${esc(pbDay(d))}.</span>` : ''}</span>
      <button type="button" class="pb-link" data-pb="open" data-n="${g.from}">Open</button></div>`;
  };
  const up = [...uploaded].sort((a, b) => a - b);
  const ahead = on ? up.filter(n => pbStillAhead(n)) : [];
  const out = up.filter(n => !ahead.includes(n));
  const stat = (n, words) => `<div class="pb-stat"><b>${n}</b><span>${words}</span></div>`;
  const row = (act, name, help) => `<button type="button" class="cp-row" data-pb="${act}"><span><b>${name}</b><span class="cp-help">${help}</span></span>${CP_NEXT}</button>`;
  const setRow = (section, id, name, value) => `<button type="button" class="cp-row" data-pb="settings" data-section="${section}"><span><b>${name}</b><span class="cp-help" id="${id}">${esc(value)}</span></span>${CP_NEXT}</button>`;
  const allOn = ready.length && picked.length === ready.length;
  return `
  <p class="cp-sub pb-sub"><span>${esc(state.project)}</span><span id="pb-channel-line"></span></p>
  <div class="cp pb">
    <div id="upload-retry-status" class="pb-retry"></div>
    <section class="cp-card cp-list" aria-labelledby="pb-h-ready">
      <div class="cp-head"><h3 class="cp-h" id="pb-h-ready">Ready to upload · ${ready.length}</h3>${ready.length > 1 ? `<button type="button" class="pb-link" data-pb="all">${allOn ? 'Select none' : 'Select all'}</button>` : ''}</div>
      <p class="cp-help">${ready.length ? `Approved and not on YouTube yet.${on ? ' Each one goes out on its date.' : ''}` : `Nothing approved yet. A video you approve in ${esc(videoLabel(true))} shows here.`}</p>
      ${items.length ? `<div class="pb-list">${items.map(it => it.kind === 'tale' ? tale(it.n) : gap(it)).join('')}</div>` : ''}
    </section>
    <section class="cp-card cp-list" aria-labelledby="pb-h-yt">
      <h3 class="cp-h" id="pb-h-yt">On YouTube</h3>
      ${up.length ? `<div class="pb-stats">${on ? stat(ahead.length, ahead.length ? `scheduled, ${esc(pbNums(ahead))}. Next: ${esc(pbDay(talePublishDate(ahead[0])))}` : 'scheduled') + stat(out.length, out.length ? `public, ${esc(pbNums(out))}` : 'public') : stat(up.length, `on YouTube, ${esc(pbNums(up))}`)}</div>
      ${row('details', 'Update details', 'Sends the title, description, tags and labels again. The video and its date stay.')}
      ${ahead.length ? row('move', "Move to the schedule's dates", 'Gives scheduled videos the dates the schedule gives now. Public videos stay.') : ''}`
      : '<p class="cp-help">Nothing uploaded yet.</p>'}
      ${row('compare', 'Compare with YouTube', 'Shows where the list here and the channel differ. Changes nothing.')}
    </section>
    <section class="cp-card cp-list" aria-labelledby="pb-h-set">
      <h3 class="cp-h" id="pb-h-set">Settings</h3>
      <p class="cp-help">Set once, used for every upload.</p>
      ${publishPage.error ? `<button type="button" class="cp-row" data-pb="settings"><span><b>Set up publishing</b><span class="cp-help">The channel, schedule and video details, set once.</span></span>${CP_NEXT}</button>` : `
      ${setRow('channel', 'pb-set-channel', 'Channel', t.channel_handle || 'Not set')}
      ${setRow('schedule', 'pb-set-schedule', 'Schedule', pbScheduleLine(t))}
      ${setRow('details', 'pb-set-details', 'Video details', pbDetailsLine(t))}
      ${setRow('description', 'pb-set-description', 'Description', pbDescriptionLine(t))}`}
    </section>
    <div class="cp-bar" id="pb-bar">
      <div class="pb-up" id="pb-up" hidden>
        <pre class="pb-up-log" id="pb-up-log" tabindex="0" aria-label="Upload log" hidden></pre>
        <div class="mf-progress-bar pb-up-bar" role="progressbar" aria-label="Upload" aria-valuemin="0" aria-valuemax="100"><div class="mf-progress-bar-fill"></div></div>
        <div class="pb-up-line">
          <span class="pb-text"><span class="pb-title" role="status"></span><span class="pb-when"></span></span>
          <button type="button" class="btn-primary" data-up="answer">Answer</button>
          <button type="button" data-up="log" aria-controls="pb-up-log">Log</button>
          <button type="button" data-up="close">Close</button>
        </div>
      </div>
      <div class="pb-bar-row" id="pb-bar-row"${ready.length ? '' : ' hidden'}>
        <span id="pb-bar-text" class="cp-bar-text" role="status"></span>
        <button type="button" class="btn-primary" data-pb="upload" id="pb-upload">Upload</button>
      </div>
    </div>
  </div>`;
}

function pbPicked() {
  const { ready } = pbItems();
  return ready.filter(n => publishPage.picked.has(n));
}

function pbUpdateBar() {
  const bar = document.getElementById('pb-bar-text');
  if (!bar) return;
  const picked = pbPicked();
  const k = picked.length;
  const shown = picked.slice(0, 6).map(n => `#${n}`).join(', ') + (k > 6 ? ` and ${k - 6} more` : '');
  bar.textContent = k ? `${k} ticked: ${shown}` : `Tick the ${videoLabel(true)} to upload.`;
  bar.classList.toggle('is-dirty', k > 0);
  const btn = document.getElementById('pb-upload');
  btn.textContent = k ? `Upload ${k}` : 'Upload';
  btn.disabled = !k || !!publishPage.error;
  const all = document.querySelector('[data-pb="all"]');
  if (all) all.textContent = k && k === pbItems().ready.length ? 'Select none' : 'Select all';
}

function wirePublish(container) {
  if (container.dataset.wired) return;
  container.dataset.wired = '1';
  container.addEventListener('change', ev => {
    const t = ev.target;
    if (t.dataset.pbN) {
      const n = Number(t.dataset.pbN);
      if (t.checked) publishPage.picked.add(n); else publishPage.picked.delete(n);
      pbUpdateBar();
      return;
    }
    if (t.id === 'pb-sch-on') {
      document.getElementById('pb-sch-fields').hidden = !t.checked;
      document.getElementById('pb-privacy-wrap').hidden = t.checked;
    }
    if (t.id === 'pb-credit') document.getElementById('pb-model-wrap').hidden = !t.checked;
    if (publishPage.view === 'settings') pbsUpdateState();
  });
  container.addEventListener('input', ev => {
    if (ev.target.classList.contains('cp-grow')) cpGrow(ev.target);
    if (publishPage.view === 'settings') pbsUpdateState();
  });
  container.addEventListener('keydown', ev => {
    if (ev.key === 'Escape' && container.querySelector('.cp-tip:not([hidden])')) {
      const open = container.querySelector('.cp-q[aria-expanded="true"]');
      cpToggleTip(open);
      open.focus();
    }
  });
  container.addEventListener('click', ev => {
    const day = ev.target.closest('.pb-day');
    if (day) { day.setAttribute('aria-pressed', day.getAttribute('aria-pressed') === 'true' ? 'false' : 'true'); pbsUpdateState(); return; }
    const tip = ev.target.closest('[data-cp="tip"]');
    if (tip) { cpToggleTip(tip); return; }
    const b = ev.target.closest('[data-pb]');
    if (!b) return;
    const act = b.dataset.pb;
    if (act === 'all') {
      const { ready } = pbItems();
      const all = ready.every(n => publishPage.picked.has(n));
      publishPage.picked = new Set(all ? [] : ready);
      container.querySelectorAll('input[data-pb-n]').forEach(i => { i.checked = !all; });
      pbUpdateBar();
    } else if (act === 'upload') pbConfirmUpload();
    else if (act === 'open') openTaleFromNumbers(Number(b.dataset.n));
    else if (act === 'details') pbChooseAndUpdate(false);
    else if (act === 'move') pbChooseAndUpdate(true);
    else if (act === 'compare') compareWithYouTube(b);
    else if (act === 'settings') pbOpenSettings(b.dataset.section);
    else if (act === 'back') pbBack();
    else if (act === 'save') pbsSave();
    else if (act === 'undo') pbsUndo();
  });
}

// A dialog on a wide screen, a sheet from the bottom on a phone (the same
// look as Creative's Draft with AI). read(overlay) returns the answer, or
// { error } to keep it open; null is Cancel.
function pbSheet(title, bodyHtml, okLabel, read, onInput) {
  return new Promise(resolve => {
    const opener = document.activeElement;
    const overlay = document.createElement('div');
    overlay.className = 'mf-confirm-overlay cp-sheet-wrap';
    overlay.innerHTML = `<div class="cp-sheet" role="dialog" aria-modal="true" aria-labelledby="pb-sheet-title">
      <span class="cp-grip" aria-hidden="true"></span>
      <h2 id="pb-sheet-title">${esc(title)}</h2>
      ${bodyHtml}
      <p class="cp-sheet-error" role="alert" hidden></p>
      <div class="cp-sheet-actions"><button type="button" data-act="cancel">Cancel</button><button type="button" class="btn-primary" data-act="ok">${esc(okLabel)}</button></div>
    </div>`;
    document.body.appendChild(overlay);
    const onKey = ev => { if (ev.key === 'Escape') done(null); };
    const done = value => {
      overlay.remove();
      document.removeEventListener('keydown', onKey);
      if (opener && opener.isConnected) opener.focus();
      resolve(value);
    };
    document.addEventListener('keydown', onKey);
    if (onInput) { overlay.addEventListener('input', () => onInput(overlay)); overlay.addEventListener('change', () => onInput(overlay)); onInput(overlay); }
    overlay.addEventListener('click', ev => {
      if (ev.target === overlay) { done(null); return; }
      const b = ev.target.closest('[data-act]');
      if (!b) return;
      if (b.dataset.act === 'cancel') { done(null); return; }
      const answer = read ? read(overlay) : true;
      if (answer && answer.error) {
        const err = overlay.querySelector('.cp-sheet-error');
        err.textContent = answer.error;
        err.hidden = false;
        return;
      }
      done(answer);
    });
    if (!phoneLayout.matches) overlay.querySelector('[data-act="ok"]').focus();
  });
}

async function pbConfirmUpload() {
  const picked = pbPicked();
  if (!picked.length || publishPage.error) return;
  const t = publishPage.template || {};
  const on = pbScheduleOn();
  const word = videoLabel(picked.length !== 1);
  const list = picked.map(n => `<li><span>#${n}</span><span>${esc(on ? pbWhen(n) : pbTitle(n))}</span></li>`).join('');
  const ok = await pbSheet(`Upload ${picked.length} ${word} to ${t.channel_handle || 'YouTube'}?`,
    `<ul class="pb-sheet-list">${list}</ul>
     <p class="cp-help">${on ? 'They go up private. YouTube makes each one public at its time.' : `They go up ${esc(t.privacy_status || 'private')} now.`}</p>`,
    `Upload ${picked.length}`);
  if (!ok) return;
  const bar = document.getElementById('pb-bar-text');
  const btn = document.getElementById('pb-upload');
  if (bar) bar.textContent = `Uploading ${pbNums(picked)}…`;
  if (btn) { btn.disabled = true; btn.innerHTML = '<span class="mf-spinner"></span>Uploading…'; }
  try {
    await runUploadNumbers(picked.join(','), false);
  } catch (e) {
    showResult(`<pre>ERROR: ${esc(e.message)}</pre>`);
    pbUpdateBar();
    pbShowResults();
  }
}

// ---- The upload on Publish: each video's state in the list, one bar and the log below ----
// It runs on the server (web_ui._start_upload), so it goes on when the page
// is closed, and is shown again when Publish is opened.
const UPLOAD_SAYS = { waiting: 'Waiting', checking: 'Checking', done: 'Uploaded', ask: 'Needs your answer', limit: 'Limit reached',
  failed: 'Not uploaded', stopped: 'Not uploaded' };
function uploadRuns(job = publishPage.upload) { return !!job && (job.status === 'queued' || job.status === 'running'); }
function uploadPart(u) { return u.state === 'sending' && u.total ? u.sent / u.total : ['waiting', 'checking', 'sending'].includes(u.state) ? 0 : 1; }
function uploadPercent(job) {
  const all = job.uploads || [];
  return all.length ? Math.floor(100 * all.reduce((sum, u) => sum + uploadPart(u), 0) / all.length) : 0;
}
function uploadState(u) { return u.state === 'sending' ? `${Math.floor(100 * uploadPart(u))}%` : UPLOAD_SAYS[u.state]; }
function uploadHeading(job) {
  const all = job.uploads || [], done = all.filter(u => u.state === 'done').length;
  if (uploadRuns(job)) {
    const at = all.findIndex(u => u.state === 'checking' || u.state === 'sending');
    return `Uploading ${at < 0 ? Math.min(done + 1, all.length || 1) : at + 1} of ${all.length || 1}`;
  }
  return done === all.length && done ? `Uploaded ${done}` : `Upload stopped · ${done} of ${all.length} uploaded`;
}
function uploadDetail(job) {
  const all = job.uploads || [], mb = n => (n / 1e6).toFixed(1);
  if (uploadRuns(job)) {
    const u = all.find(x => x.state === 'checking' || x.state === 'sending');
    const now = !u ? '' : u.total ? `#${u.number}, ${mb(u.sent)} of ${mb(u.total)} MB. ` : `#${u.number}, checking YouTube. `;
    return `${now}You can leave this page.`;
  }
  const u = all.find(x => ['failed', 'ask', 'limit'].includes(x.state));
  if (!u) return job.error || '';
  return u.state === 'ask' ? `#${u.number} needs your answer.` : u.state === 'limit' ? `YouTube's upload limit was reached at #${u.number}.`
    : `#${u.number} was not uploaded. ${u.note || ''}`.trim();
}
function uploadLog(job) { return `${job.log || ''}${job.error ? `\n${job.error}` : ''}`.replace(/\[dream_step\] (>>> )?/g, '').replace(/ via upload_dream\.py/g, '').trim(); }

function paintUpload() {
  const box = document.getElementById('pb-up'), job = publishPage.upload, runs = uploadRuns();
  if (!box) return;
  const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
  const ready = pbItems().ready.length;
  document.getElementById('pb-bar-row').hidden = runs || !ready;
  document.getElementById('pb-bar').hidden = !job && !ready;
  box.hidden = !job;
  const all = document.querySelector('[data-pb="all"]');
  if (all) all.hidden = runs;
  document.querySelectorAll('.pb-tale').forEach(row => {
    const n = Number(row.querySelector('input').dataset.pbN), u = job && (job.uploads || []).find(x => x.number === n);
    row.classList.toggle('is-locked', runs);
    row.querySelector('input').disabled = runs;
    const state = row.querySelector('.pb-up-state'), note = row.querySelector('.pb-up-note');
    state.dataset.state = u ? u.state : '';
    if (!u) state.textContent = '';
    else if (!u.url) put(state, uploadState(u));
    else if (!state.querySelector('a')) state.innerHTML = `<a href="${esc(u.url)}" target="_blank" rel="noopener" aria-label="Uploaded, open #${n} on YouTube">Uploaded</a>`;
    if (u && u.title) put(row.querySelector('.pb-title'), u.title);
    note.hidden = !(u && u.note);
    put(note, (u && u.note) || '');
  });
  if (!job) return;
  const pct = uploadPercent(job), bar = box.querySelector('.pb-up-bar');
  bar.hidden = !runs;
  bar.setAttribute('aria-valuenow', pct);
  bar.firstElementChild.style.width = `${pct}%`;
  put(box.querySelector('.pb-title'), uploadHeading(job));
  put(box.querySelector('.pb-when'), uploadDetail(job));
  const act = name => box.querySelector(`[data-up="${name}"]`), log = document.getElementById('pb-up-log');
  act('close').hidden = runs;
  act('answer').hidden = runs || !job.pending_confirmation;
  const showLog = open => {
    publishPage.logOpen = open;
    log.hidden = !open;
    act('log').setAttribute('aria-expanded', open);
    put(act('log'), open ? 'Hide log' : 'Log');
  };
  const wasOpen = !log.hidden;
  showLog(publishPage.logOpen);
  act('log').onclick = () => { showLog(!publishPage.logOpen); log.scrollTop = log.scrollHeight; };
  act('answer').onclick = () => askAboutUpload(publishPage.upload);
  act('close').onclick = () => {
    try { localStorage.setItem('uploadClosed', publishPage.upload.job_id); } catch (e) { /* it shows again next time */ }
    publishPage.upload = null;
    publishPage.logOpen = false;
    paintUpload();
  };
  const end = !wasOpen || log.scrollHeight - log.scrollTop - log.clientHeight < 30;
  put(log, uploadLog(job));
  if (end) log.scrollTop = log.scrollHeight;
}

// Shows a running upload until it ends, then what it asks, if anything.
async function followUpload(id) {
  if (publishPage.following === id) return;
  publishPage.following = id;
  const project = state.project, here = () => state.project === project && publishPage.following === id;
  for (;;) {
    try {
      const job = await api('GET', `/api/job/${id}`);
      if (!here()) return;
      publishPage.upload = { ...job, job_id: id };
    } catch (e) {
      if (!here()) return;
      if (!/unknown job/.test(e.message)) { await new Promise(r => setTimeout(r, 4000)); continue; }
      publishPage.upload = { ...(publishPage.upload || {}), job_id: id, status: 'failed', pending_confirmation: null,
        error: 'The server restarted, so the upload stopped. Compare with YouTube shows what arrived.' };
    }
    paintUpload();
    if (!uploadRuns()) break;
    await new Promise(r => setTimeout(r, 1000));
  }
  publishPage.following = null;
  const job = publishPage.upload;
  (job.uploads || []).forEach(u => { if (u.state === 'done') publishPage.picked.delete(u.number); });
  state.status = await api('GET', `/api/status?project=${encodeURIComponent(project)}`);
  // Somewhere else by now, or in the settings: it waits on Publish.
  if (state.project !== project || state.view !== 'upload' || publishPage.view !== 'main') return;
  renderMenu('upload');
  await askAboutUpload(job);
}

async function resumeUpload() {
  const project = state.project;
  if (publishPage.following) return;
  try {
    const { job_id: id } = await api('GET', `/api/upload/last?project=${encodeURIComponent(project)}`);
    let closed = null;
    try { closed = localStorage.getItem('uploadClosed'); } catch (e) { /* not remembered */ }
    if (!id || id === closed || (publishPage.upload || {}).job_id === id) return;
    const job = await api('GET', `/api/job/${id}`);
    if (state.project !== project || publishPage.following) return;
    publishPage.upload = { ...job, job_id: id };
    if (publishPage.view === 'main') renderPublish();
    if (uploadRuns(job)) await followUpload(id);
  } catch (e) { /* the next visit shows it */ }
}

// Compare with YouTube (dream_step.compare_with_youtube): what differs, in
// groups, each with what settles it. Only the list here is corrected from
// this dialog; YouTube is changed by the updates and uploads, which ask.
function ytCompareText(r) {
  const when = iso => iso ? fmtWhen(iso) : 'no date';
  const live = v => `"${v.title}" (${v.public ? 'public' : v.publish_at ? when(v.publish_at) : 'private'})`;
  const groups = [
    ['Marked uploaded here, but not on YouTube', r.gone.map(x => `#${x.number} ${x.title}`), 'Can be corrected here: they count as not uploaded again.'],
    ['Uploaded, and the link is missing here', r.no_link.filter(x => x.id).map(x => `#${x.number} ${x.title}`), 'Can be corrected here: found by number.'],
    ['Uploaded, but not found on YouTube by number', r.no_link.filter(x => !x.id).map(x => `#${x.number} ${x.title}`), 'Paste the link on its page.'],
    ['On YouTube under another number', r.renumbered.map(x => `#${x.number} ${x.title} is #${x.live_number} there` + (x.update ? '' : x.public ? ', and public, so its date can\'t change' : ', and its new date is past')), 'YouTube can get the new number and date from here, unless it says otherwise.'],
    ['Another title or date on YouTube', r.differs.map(x => x.title +
      (x.live_title !== x.title ? `. On YouTube: "${x.live_title}"` : '') +
      (x.want_publish_at ? `. Goes out ${when(x.want_publish_at)}, on YouTube ${when(x.publish_at)}` : '')), 'YouTube can get what is here.'],
    ['Several videos on YouTube with one number or date', r.doubled.map(vs => vs.map(live).join(' and ')), 'Delete the one you don\'t want in YouTube Studio, then compare again.'],
    ['On YouTube, not linked here', r.not_here.map(v => live(v) + (v.earlier_of ? `, an earlier video of #${v.earlier_of}` : '')), 'If you upload to its number or date, you are asked what to do with it.'],
  ].filter(([, list]) => list.length);
  return groups.map(([title, list, how]) => `${title} (${list.length}):\n${list.map(l => `- ${l}`).join('\n')}\n${how}`).join('\n\n');
}
async function compareWithYouTube(btn) {
  const help = btn.querySelector('.cp-help'), was = help.textContent;
  btn.disabled = true;
  help.textContent = 'Reading the channel…';
  let r;
  try { r = await api('GET', `/api/youtube/compare?project=${encodeURIComponent(state.project)}`); }
  catch (e) { await noticeModal(`YouTube could not be read, so nothing was compared.\n\n${e.message}`); return; }
  finally { btn.disabled = false; help.textContent = was; }
  const text = ytCompareText(r);
  if (!text) { await noticeModal(`The list here matches YouTube. ${r.checked} videos compared.`); return; }
  const send = [...r.renumbered, ...r.differs].filter(x => x.update).map(x => x.number).sort((a, b) => a - b);
  if (!r.fixable && !send.length) { await noticeModal(text); return; }
  if (!r.fixable) { if (await confirmModal(text, `Update ${send.length} on YouTube`)) await sendToYouTube(send, r); return; }
  if (!await confirmModal(text, `Correct ${r.fixable} here`)) return;
  try {
    const done = await api('POST', '/api/youtube/compare/sync', { project: state.project, gone: r.gone.map(x => x.number),
      links: Object.fromEntries(r.no_link.filter(x => x.id).map(x => [x.number, x.id])) });
    await refreshStatusCounts();
    renderMenu('upload');
    await noticeModal(`Corrected ${done.changed} here. Nothing on YouTube changed.`);
    if (send.length) await sendToYouTube(send, r);
  } catch (e) { await noticeModal(e.message); }
}

// Number, text and date of these videos, from here to YouTube.
async function sendToYouTube(numbers, r) {
  const lines = [...r.renumbered, ...r.differs].filter(x => numbers.includes(x.number)).map(x =>
    `- ${x.live_number ? `"${x.title}": #${x.live_number} becomes #${x.number}` : x.title}${x.want_publish_at ? `, goes out ${fmtWhen(x.want_publish_at)}` : ''}`);
  if (!await confirmModal(`Update ${numbers.length} on YouTube? The title, description and tags are sent too. Nothing is deleted or uploaded again.\n\n${lines.join('\n')}`, 'Update YouTube')) return;
  publishPage.showResults = Date.now();
  showResult('<span class="badge">working</span> updating YouTube…');
  pbShowResults();
  try { showResult(`<pre>${esc((await api('POST', '/api/youtube/renumber', { project: state.project, numbers })).log)}</pre>`); }
  catch (e) { showResult(`<pre>ERROR: ${esc(e.message)}</pre>`); }
  pbShowResults();
}

// The log of an upload or an update goes under the page; bring it into view.
function pbShowResults() {
  const r = document.getElementById('results');
  if (r && r.textContent.trim()) r.scrollIntoView({ block: 'start' });
}

// Update details, or move to the schedule's dates: choose which videos on
// YouTube, then send. Moving also sends the details again (upload_dream's
// --reschedule rides on --update-metadata).
async function pbChooseAndUpdate(move) {
  const up = [...new Set((state.status || {}).uploaded || [])].sort((a, b) => a - b);
  const ahead = pbScheduleOn() ? up.filter(n => pbStillAhead(n)) : [];
  const choices = [
    ahead.length && ['ahead', `Scheduled: ${pbNums(ahead)} (${ahead.length})`],
    !move && ['all', `All on YouTube (${up.length})`],
    ['range', 'These:'],
  ].filter(Boolean);
  const first = ahead.length ? ahead : up;
  const body = `<fieldset class="cp-field cp-set cp-ticks"><legend class="cp-label">Which videos</legend>
      ${choices.map(([v, label], i) => `<label><input type="radio" name="pb-which" value="${v}"${i ? '' : ' checked'}>${esc(label)}</label>`).join('')}
      <div class="pb-range"><label>#<input type="number" id="pb-r-from" min="1" inputmode="numeric" value="${first[0] || 1}" aria-label="From"></label>
        <span>to</span><label>#<input type="number" id="pb-r-to" min="1" inputmode="numeric" value="${first[first.length - 1] || 1}" aria-label="To"></label></div>
    </fieldset>
    <p class="cp-help">${move
      ? 'Each scheduled video moves to the date the schedule gives now, and its details are sent again. A public video stays as it is, and a date already past is skipped.'
      : 'Sends the title, description, tags and labels again. The video and its date stay.'} Each video uses 50 of the 10,000 API units YouTube allows a day.</p>`;
  const pick = overlay => {
    const which = overlay.querySelector('input[name="pb-which"]:checked').value;
    if (which === 'ahead') return ahead;
    if (which === 'all') return up;
    const from = Number(overlay.querySelector('#pb-r-from').value), to = Number(overlay.querySelector('#pb-r-to').value);
    return up.filter(n => n >= from && n <= to && (!move || ahead.includes(n)));
  };
  const verb = move ? 'Move' : 'Update';
  const nums = await pbSheet(move ? "Move to the schedule's dates" : 'Update details on YouTube', body, verb, overlay => {
    const list = pick(overlay);
    return list.length ? list : { error: move ? 'None of those is scheduled on YouTube.' : 'None of those is on YouTube.' };
  }, overlay => {
    const range = overlay.querySelector('input[name="pb-which"][value="range"]');
    overlay.querySelectorAll('.pb-range input').forEach(i => { i.onfocus = () => { range.checked = true; }; });
    const n = pick(overlay).length;
    overlay.querySelector('[data-act="ok"]').textContent = n ? `${verb} ${n}` : verb;
  });
  if (!nums) return;
  publishPage.showResults = Date.now();
  showResult(`<span class="badge">working</span> ${move ? 'moving' : 'updating'} ${esc(pbNums(nums))}…`);
  pbShowResults();
  try {
    const data = await api('POST', '/api/upload/update-metadata', { project: state.project, numbers: nums.join(','), reschedule: move });
    state.status = await api('GET', `/api/status?project=${encodeURIComponent(state.project)}`);
    renderMenu('upload');
    showResult(`<pre>${esc(data.log)}</pre>`);
  } catch (e) { showResult(`<pre>ERROR: ${esc(e.message)}</pre>`); }
  pbShowResults();
}

// ---- Publish settings: one page, one Save ----

function pbOpenSettings(section) {
  publishPage.mainScroll = window.scrollY;
  publishPage.view = 'settings';
  publishPage.justSaved = false;
  renderPublish();
  pbShowSection(section);
  loadProjectChannelStatus();
}

// The settings open at the part that was tapped, just below the header
// and the way back, with focus on its heading so a screen reader starts
// there too. The channel is the first part, so it opens at the top.
function pbShowSection(section) {
  const h = section !== 'channel' && document.getElementById(PB_SECTIONS[section] || '');
  if (!h) { window.scrollTo(0, 0); return; }
  h.closest('.cp-card').scrollIntoView({ block: 'start' });
  h.setAttribute('tabindex', '-1');
  h.focus({ preventScroll: true });
}

// Back to Publish where it was left, at the settings row that was tapped.
async function pbBack() {
  if (publishSettingsChanges() && !await confirmModal('The Publish settings have changes that are not saved. Leave without saving them?', 'Leave without saving')) return;
  publishPage.view = 'main';
  renderPublish();
  window.scrollTo(0, publishPage.mainScroll || 0);
}

function publishSettingsChanges() {
  if (state.view !== 'upload' || publishPage.view !== 'settings' || !publishPage.saved || !document.getElementById('pbs-save')) return 0;
  const now = pbCollect(), was = publishPage.saved;
  return Object.keys(was).filter(k => String(now[k]) !== String(was[k])).length;
}

function pbTimezones(current) {
  let zones = [];
  try { zones = Intl.supportedValuesOf('timeZone'); } catch (e) { zones = []; }
  if (current && !zones.includes(current)) zones = [current, ...zones];
  return zones;
}

function publishSettingsHtml() {
  const t = publishPage.template || {};
  const s = t.schedule || {};
  // A new project's schedule starts off, so its first uploads go up
  // private until the days and date are set.
  const on = !!t.schedule && s.enabled !== false;
  const days = (s.days_of_week || []).map(d => String(d).trim().toLowerCase());
  const zones = pbTimezones(s.timezone || 'Europe/Zurich');
  const cat = String(t.category_id || '24');
  const cats = PB_CATEGORIES.some(([id]) => id === cat) ? PB_CATEGORIES : [[cat, `Category ${cat}`], ...PB_CATEGORIES];
  const lang = t.default_language || 'en';
  const langs = PB_LANGUAGES.some(([c]) => c === lang) ? PB_LANGUAGES : [[lang, lang], ...PB_LANGUAGES];
  const opt = (v, label, sel) => `<option value="${esc(v)}"${String(v) === String(sel) ? ' selected' : ''}>${esc(label)}</option>`;
  const labelRow = (forId, label, key, extra = '') => `<div class="cp-label-row"><label class="cp-label" for="${forId}">${label}</label>${pbQ(key, label)}${extra}</div>${pbTip(key)}`;
  const sw = (id, label, key, checked) => `<div class="cp-field"><div class="cp-label-row pb-switch-row"><label class="cp-label" for="${id}">${label}</label>${pbQ(key, label)}
      <input type="checkbox" role="switch" class="pb-switch" id="${id}"${checked ? ' checked' : ''}></div>${pbTip(key)}</div>`;
  const credit = t.credit_dream_pipeline !== false;
  return `
  <div class="pb-backbar"><button type="button" class="pb-back" data-pb="back">${PB_BACK}Publish</button></div>
  <p class="cp-sub">${esc(state.project)} · used for every upload</p>
  <div class="cp pb">
    ${publishPage.error ? `<section class="cp-card cp-how" aria-labelledby="pb-h-setup">
      <h3 class="cp-how-h" id="pb-h-setup">Set up publishing</h3>
      <p class="cp-help">Fill these in once and save. Nothing goes to YouTube until you tick videos and upload them.</p>
      ${publishPage.template ? `<p class="cp-error">${esc(publishPage.error)}</p>` : ''}
    </section>` : ''}
    <section class="cp-card" aria-labelledby="pb-h-channel">
      <h3 class="cp-h" id="pb-h-channel">Channel</h3>
      <div id="yt-project-channel-status" class="pb-status" role="status">Checking the channel…</div>
      <div class="cp-field">${labelRow('pb-handle', 'Channel handle', 'channel')}
        <input id="pb-handle" value="${esc(t.channel_handle || (state.status || {}).channel_handle || '')}" placeholder="@yourchannel" autocapitalize="off" spellcheck="false" autocomplete="off"></div>
    </section>

    <section class="cp-card" aria-labelledby="pb-h-schedule">
      <div class="cp-head"><h3 class="cp-h" id="pb-h-schedule">Schedule</h3>
        <label class="pb-switch-label"><input type="checkbox" role="switch" class="pb-switch" id="pb-sch-on" aria-label="Schedule"${on ? ' checked' : ''}></label></div>
      <div id="pb-sch-fields" class="pb-stack"${on ? '' : ' hidden'}>
        <div class="cp-field" role="group" aria-labelledby="pb-days-label">
          <div class="cp-label-row"><span class="cp-label" id="pb-days-label">Goes out on</span>${pbQ('days', 'Goes out on')}</div>${pbTip('days')}
          <div class="pb-days">${PB_DAYS.map(([name, short]) => `<button type="button" class="pb-day" data-day="${name}" aria-pressed="${days.includes(name.toLowerCase())}" aria-label="${name}">${short}</button>`).join('')}</div>
        </div>
        <div class="pb-two">
          <div class="cp-field">${labelRow('pb-time', 'Time', 'time')}<input type="time" id="pb-time" step="60" value="${esc(pbTime(s))}"></div>
          <div class="cp-field"><div class="cp-label-row"><label class="cp-label" for="pb-tz">Time zone</label></div>
            ${zones.length ? `<select id="pb-tz">${zones.map(z => opt(z, z.replace(/_/g, ' '), s.timezone || 'Europe/Zurich')).join('')}</select>` : `<input id="pb-tz" value="${esc(s.timezone || 'Europe/Zurich')}">`}</div>
        </div>
        <div class="cp-field" role="group" aria-labelledby="pb-from-label">
          <div class="cp-label-row"><span class="cp-label" id="pb-from-label">Counts from</span>${pbQ('from', 'Counts from')}</div>${pbTip('from')}
          <div class="pb-from">#<input type="number" id="pb-anchor-n" min="1" inputmode="numeric" value="${esc(s.anchor_number ?? 1)}" aria-label="Number">on<input type="date" id="pb-anchor-date" value="${esc(s.anchor_date || '')}" aria-label="Date"></div>
        </div>
        <p class="pb-next" id="pb-next"></p>
      </div>
      <div class="cp-field" id="pb-privacy-wrap"${on ? ' hidden' : ''}>${labelRow('pb-privacy', 'Privacy', 'privacy')}
        <select id="pb-privacy">${[['private', 'Private'], ['unlisted', 'Unlisted'], ['public', 'Public']].map(([v, l]) => opt(v, l, t.privacy_status || 'private')).join('')}</select></div>
    </section>

    <section class="cp-card" aria-labelledby="pb-h-details">
      <h3 class="cp-h" id="pb-h-details">Video details</h3>
      <div class="cp-field">${labelRow('pb-label', 'Each video is called', 'label')}
        <input id="pb-label" value="${esc(t.episode_label || videoLabel())}" autocomplete="off"></div>
      <div class="pb-two">
        <div class="cp-field">${labelRow('pb-category', 'Category', 'category')}<select id="pb-category">${cats.map(([id, l]) => opt(id, l, cat)).join('')}</select></div>
        <div class="cp-field">${labelRow('pb-language', 'Language', 'language')}<select id="pb-language">${langs.map(([c, l]) => opt(c, l, lang)).join('')}</select></div>
      </div>
      ${sw('pb-kids', 'Made for kids', 'kids', t.made_for_kids)}
      ${sw('pb-ai', 'AI label', 'ai', t.contains_synthetic_media)}
    </section>

    <section class="cp-card cp-list" aria-labelledby="pb-h-desc">
      <h3 class="cp-h" id="pb-h-desc">Description</h3>
      <div class="cp-field">${labelRow('pb-footer', 'Footer', 'footer')}
        <textarea id="pb-footer" class="cp-grow" rows="3">${esc(t.description_footer || '')}</textarea></div>
      ${sw('pb-credit', 'Credit Dream Pipeline', 'credit', credit)}
      <div class="cp-field" id="pb-model-wrap"${credit ? '' : ' hidden'}>${labelRow('pb-model', 'Model in the credit', 'model')}
        <input id="pb-model" value="${esc(t.credit_model || '')}" placeholder="Found from the workflow" autocomplete="off"></div>
      <div class="cp-field">${labelRow('pb-tags', 'Extra tags', 'tags')}
        <input id="pb-tags" value="${esc((t.default_tags || []).join(', '))}" placeholder="Comma-separated" autocomplete="off"></div>
    </section>

    <div class="cp-bar" id="pbs-bar">
      <span id="pbs-bar-text" class="cp-bar-text" role="status"></span>
      <button type="button" data-pb="undo" id="pbs-undo" hidden>Undo</button>
      <button type="button" class="btn-primary" data-pb="save" id="pbs-save">Save</button>
    </div>
  </div>`;
}

// The settings as Save sends them (write_upload_template's fields). Fields
// the page doesn't show are sent as they are, so a save keeps them.
function pbCollect() {
  const q = id => document.getElementById(id);
  const t = publishPage.template || {};
  const time = (q('pb-time').value || '').slice(0, 5);
  return {
    channel_handle: q('pb-handle').value.trim(),
    episode_label: q('pb-label').value.trim(),
    category_id: q('pb-category').value,
    privacy_status: q('pb-privacy').value,
    default_language: q('pb-language').value,
    made_for_kids: q('pb-kids').checked,
    contains_synthetic_media: q('pb-ai').checked,
    description_footer: q('pb-footer').value,
    credit_dream_pipeline: q('pb-credit').checked,
    credit_model: q('pb-model').value.trim(),
    default_tags: q('pb-tags').value.split(',').map(s => s.trim()).filter(Boolean).join(', '),
    schedule_enabled: q('pb-sch-on').checked,
    schedule_anchor_number: q('pb-anchor-n').value.trim(),
    schedule_anchor_date: q('pb-anchor-date').value,
    schedule_days: [...document.querySelectorAll('.pb-day[aria-pressed="true"]')].map(b => b.dataset.day).join(', '),
    schedule_time_of_day: time ? `${time}:00` : '',
    schedule_timezone: q('pb-tz').value.trim(),
    embeddable: t.embeddable !== false,
    license: t.license || 'youtube',
  };
}

function pbsProblem(f) {
  if (!f.channel_handle) return 'Add the channel handle.';
  if (!f.episode_label) return 'Say what each video is called.';
  if (!f.schedule_enabled) return '';
  if (!f.schedule_days) return 'Pick at least one day.';
  if (!f.schedule_time_of_day) return 'Add the time.';
  if (!(Number(f.schedule_anchor_number) >= 1)) return 'The number it counts from must be 1 or more.';
  if (!/^\d{4}-\d{2}-\d{2}$/.test(f.schedule_anchor_date)) return 'Add the date it counts from.';
  if (!f.schedule_timezone) return 'Pick the time zone.';
  return '';
}

function pbsUpdateState() {
  if (!document.getElementById('pbs-save') || !publishPage.saved) return;
  const f = pbCollect();
  const problem = pbsProblem(f);
  const next = document.getElementById('pb-next');
  if (next) {
    const { ready, uploaded } = pbItems();
    const n = ready[0] || Math.max(0, ...uploaded) + 1;
    const sch = { enabled: true, anchor_number: Number(f.schedule_anchor_number), anchor_date: f.schedule_anchor_date,
      days_of_week: f.schedule_days.split(', ').filter(Boolean) };
    const d = problem ? null : scheduleDate(sch, n);
    next.textContent = d ? `Next to upload: #${n} goes out ${pbDay(d)} at ${f.schedule_time_of_day.slice(0, 5)}. Saving moves nothing already on YouTube.` : '';
    next.hidden = !d;
  }
  const n = publishSettingsChanges();
  const bar = document.getElementById('pbs-bar-text');
  bar.textContent = problem || (n ? `${n === 1 ? '1 change' : `${n} changes`} not saved` : publishPage.justSaved ? 'Saved just now' : publishPage.error ? 'Not saved yet' : 'All saved');
  bar.classList.toggle('is-bad', !!problem);
  bar.classList.toggle('is-dirty', !problem && n > 0);
  document.getElementById('pbs-undo').hidden = !n;
  document.getElementById('pbs-save').disabled = !!problem || !(n || publishPage.error);
}

async function pbsSave() {
  const btn = document.getElementById('pbs-save');
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  btn.textContent = 'Saving…';
  try {
    const data = await api('POST', '/api/upload-template', { project: state.project, fields: pbCollect() });
    publishPage.template = data.template;
    publishPage.error = null;
    state.schedule = data.template.schedule || null;
    state.scheduleCache = {};
    state.status = await api('GET', `/api/status?project=${encodeURIComponent(state.project)}`);
  } catch (e) {
    btn.textContent = 'Save';
    pbsUpdateState();
    const bar = document.getElementById('pbs-bar-text');
    bar.textContent = e.message;
    bar.classList.add('is-bad');
    return;
  }
  publishPage.justSaved = true;
  renderPublish();
}

async function pbsUndo() {
  const n = publishSettingsChanges();
  if (!n || !await confirmModal(`Undo ${n === 1 ? 'the change' : `all ${n} changes`} since the last save?`, 'Undo')) return;
  renderPublish();
}

window.addEventListener('beforeunload', ev => {
  if (publishSettingsChanges()) { ev.preventDefault(); ev.returnValue = ''; }
});

// ---- The project's own channel: checked with a real API call, so it
// proves this project reaches ITS channel, not just that some sign-in
// works. Shown in a line on Publish and in full on its settings. ----

async function loadProjectChannelStatus() {
  try {
    const data = await api('GET', `/api/youtube/project-channel-status?project=${encodeURIComponent(state.project)}`);
    publishPage.channel = data;
    pbShowChannel(data);
    checkHealth();   // the header's light must not say otherwise
  } catch (e) {
    const el = document.getElementById('yt-project-channel-status');
    if (el) el.textContent = `Could not check the channel: ${e.message}`;
  }
}

function pbChannelState(data) {
  const expected = data.expected_handle ? `@${String(data.expected_handle).replace(/^@/, '')}` : 'the channel';
  if (data.problem === 'unknown') return { cls: 'is-warn', text: `Not checked: ${data.error}`, short: 'not checked', act: 'Check again', fn: 'loadProjectChannelStatus()' };
  if (data.problem === 'expired') return { cls: 'is-bad', text: `Sign-in expired for ${expected}`, short: 'sign-in expired', act: 'Reconnect', fn: 'startConnectProjectChannel()' };
  if (data.connected && data.matches === false) return { cls: 'is-bad', text: `Signed in to @${String(data.channel_handle).replace(/^@/, '')}. This project needs ${expected}.`, short: 'signed in to another channel', act: 'Connect', fn: 'startConnectProjectChannel()' };
  if (!data.connected) return { cls: 'is-bad', text: `Not connected. It expects ${expected}.`, short: 'not connected', act: 'Connect', fn: 'startConnectProjectChannel()' };
  const actual = data.channel_handle ? `@${String(data.channel_handle).replace(/^@/, '')}` : data.channel_title;
  return { cls: 'is-ok', text: `${actual}, connected${data.channel_title && data.channel_title !== actual ? ` (${data.channel_title})` : ''}`, short: `${actual} connected`, act: 'Reconnect', fn: 'startConnectProjectChannel()' };
}

function pbShowChannel(data) {
  const c = pbChannelState(data);
  const line = document.getElementById('pb-channel-line');
  if (line) line.innerHTML = `<span class="pb-dot ${c.cls}" aria-hidden="true"></span>${esc(c.short)}${c.cls === 'is-ok' ? '' : ' · <button type="button" class="pb-link" data-pb="settings" data-section="channel">Fix</button>'}`;
  const row = document.getElementById('pb-set-channel');
  if (row) row.textContent = c.cls === 'is-ok' ? c.text : `${(publishPage.template || {}).channel_handle || 'Channel'} · ${c.short}`;
  const el = document.getElementById('yt-project-channel-status');
  if (el) renderProjectChannelStatus(el, data);
}

function renderProjectChannelStatus(el, data) {
  const c = pbChannelState(data);
  el.innerHTML = `<span class="pb-status-text"><span class="pb-dot ${c.cls}" aria-hidden="true"></span>${esc(c.text)}</span>
    <button type="button" onclick="${c.fn}">${c.act}</button>
    ${c.cls === 'is-bad' && c.act === 'Connect' ? '<span class="cp-help pb-status-note">Uses the YouTube key saved in Settings.</span>' : ''}`;
}

// Always opens a fresh consent for THIS project (finish_project_channel_
// connect never reuses another project's token). It runs as a job, since
// the request would otherwise hang until the person clicks Allow.
async function startConnectProjectChannel() {
  if (publishPage.view !== 'settings' && document.getElementById('upload-tab-content')) { publishPage.view = 'settings'; renderPublish(); window.scrollTo(0, 0); }
  const el = document.getElementById('yt-project-channel-status');
  try {
    const data = await api('POST', '/api/youtube/project-channel-connect', { project: state.project, origin: location.origin });
    pollConnectProjectChannel(data.job_id);
  } catch (e) {
    if (el) el.textContent = `Could not connect: ${e.message}`;
  }
}

async function pollConnectProjectChannel(jobId) {
  const el = document.getElementById('yt-project-channel-status');
  if (!el) return; // the page was left
  try {
    const job = await api('GET', `/api/job/${jobId}`);
    if (job.status === 'done') { await loadProjectChannelStatus(); return; }
    if (job.status === 'failed') {
      el.innerHTML = `<span class="pb-status-text"><span class="pb-dot is-bad" aria-hidden="true"></span>Not connected: ${esc(job.error || 'unknown error')}</span>
        <button type="button" onclick="startConnectProjectChannel()">Try again</button>`;
      return;
    }
    // The same paste-back as pollYoutubeClientSecretTest (see
    // submitYoutubeOauthCode), drawn once so a repeat poll doesn't wipe
    // what has been typed.
    if (job.auth_url && !el.querySelector('.pb-oauth')) {
      el.innerHTML = googleSignInHtml(job, jobId, (publishPage.template || {}).channel_handle);
    } else if (!job.auth_url) {
      el.textContent = 'Starting the sign-in…';
    }
    setTimeout(() => pollConnectProjectChannel(jobId), 1500);
  } catch (e) {
    el.textContent = `Could not connect: ${e.message}`;
  }
}

// ---------------------------------------------------------------------
// Manage table: one table for spec content, keyframe images/prompts, and
// video generation across a number range. Every field is directly
// editable and pre-loaded from real files -- nothing here is inferred
// from "why" a field changed, only WHETHER it changed (dirty-check
// against what was loaded) or the AI checkboxes were ticked. Video
// generation is a fully separate, explicit action (Render video) --
// never a side effect of editing spec/keyframe content.
// ---------------------------------------------------------------------

function workflowToType(workflow) {
  return { fp8_t2v: 't2v', i2v: 'i2v', fml2v: 'fml' }[workflow] || 't2v';
}

// "Need new ideas?": under Manage in the classic layout, under the plan in
// Tales.
function ideasCardHtml() {
  return `
    <div class="card">
      <h4>Need new ideas?</h4>
      <p class="mt-0 muted">
        Searches the web for what works in this genre and writes ideas in this project's style.
        They fill empty slots first, then go at the end of the plan. Takes a minute or two.
      </p>
      ${ideasAskHtml()}
      <label class="w-auto gap-4 mt-4 row" title="Uses the titles and tags of this channel's best videos to guide the ideas. Needs Numbers refreshed once.">
        <input type="checkbox" id="concepts-use-trends" class="w-auto" onchange="onConceptsTrendToggle(this)">
        Use performance trends (optional)
      </label>
      <div id="concepts-trend-panel"></div>
      <div id="concepts-result"></div>
    </div>`;
}

// How many, the button, and where the answer goes.
function ideasAskHtml() {
  // Empty slots first: coming from "1 empty slot", 1 is the number wanted.
  const empty = ((state.ideas && state.ideas.rows) || (state.tales && state.tales.rows) || []).filter(r => r.empty_slot).length;
  return `<div class="row">
        <label class="flex-1">How many <input id="concepts-count" type="number" min="1" value="${empty || 5}" class="w-6r"></label>
        <button class="btn-primary" id="concepts-go" onclick="requestMoreConcepts()">Research &amp; add ideas</button>
      </div>`;
}

// From a video: Gemini lists the clips of a YouTube video, the person ticks
// some, and each becomes a new idea of this project's own (clip_ideas.py).
// state.clips: the server's answer; state.clipUi: what this page is doing.
function clipUi() {
  if (!state.clipUi || state.clipUi.project !== state.project) state.clipUi = { project: state.project, link: '', find: '', video: null, picked: new Set(), busy: '', note: '' };
  return state.clipUi;
}
const clipList = () => {
  const lists = (state.clips && state.clips.lists) || [];
  return lists.find(x => x.video_id === clipUi().video) || lists[0] || null;
};

// Shown while Gemini has a key, and for clips already listed before.
const clipCardShown = () => {
  const c = state.clips;
  return !!c && c.project === state.project && (c.on || c.lists.length > 0);
};

function clipCardHtml() {
  const c = state.clips && state.clips.project === state.project ? state.clips : null, ui = clipUi();
  if (!c) return '';
  const list = clipList(), w = c.watching;
  const watch = c.on ? `
    <p class="muted mt-0">Gemini watches the video and lists its clips. Tick some, and each becomes a new idea in this project's style.</p>
    <form class="clip-form" data-clip-watch>
      <label for="clip-link">Link</label>
      <div class="clip-row"><input id="clip-link" type="text" inputmode="url" autocomplete="off" spellcheck="false" placeholder="https://youtu.be/..." value="${esc(ui.link)}">
        <button type="submit" class="btn-primary"${w && !w.error ? ' disabled' : ''}>Watch</button>
        <span class="muted clip-hint">One billed Gemini call</span></div>
    </form>` : '';
  const busy = w && !w.error ? `<p class="m-0 muted" role="status"><span class="mf-spinner"></span> Watching the video, ${Math.floor(w.seconds / 60)}:${String(w.seconds % 60).padStart(2, '0')}. Half an hour of video takes about 3 minutes. You can leave this page.</p>`
    : w ? `<p class="m-0 clip-error" role="alert">Not watched: ${esc(w.error)}</p>` : '';
  return `${watch}${busy}${list ? clipListHtml(c, list, ui) : ''}`;
}

function clipListHtml(c, list, ui) {
  const when = x => new Date(x.watched_at).toLocaleDateString(undefined, { day: 'numeric', month: 'short' });
  const name = x => `${x.clips.length} clip${x.clips.length === 1 ? '' : 's'}, watched ${when(x)}: ${x.clips[0].who}`;
  const n = ui.picked.size, full = n >= c.at_once;
  return `<div class="clip-lists">
    ${c.lists.length > 1 ? `<label for="clip-pick-video">Video</label><select id="clip-pick-video">${c.lists.map(x => `<option value="${esc(x.video_id)}"${x === list ? ' selected' : ''}>${esc(name(x))}</option>`).join('')}</select>` : `<p class="m-0"><strong>${esc(name(list))}</strong></p>`}
    <p class="muted m-0 clip-hint">Some descriptions are wrong. Open the clip before you use it.</p>
    <input id="clip-find" type="search" placeholder="Search the clips" aria-label="Search the clips" value="${esc(ui.find)}">
    <div class="clip-items" id="clip-items">${clipItemsHtml(list, ui, full)}</div>
    <div class="clip-foot">
      <button type="button" class="btn-primary" data-clip-ideas${n && !ui.busy ? '' : ' disabled'}>${ui.busy ? 'Writing...' : `Write ${n || ''} idea${n === 1 ? '' : 's'}`}</button>
      <span class="muted" role="status">${esc(ui.note || (full ? `${c.at_once} at once is the most.` : ''))}</span></div>
  </div>`;
}

function clipItemsHtml(list, ui, full) {
  const q = ui.find.trim().toLowerCase();
  const rows = list.clips.map((x, i) => [x, i]).filter(([x]) => !q || `${x.who} ${x.action} ${x.place}`.toLowerCase().includes(q));
  const more = x => [x.camera, x.place, x.sound && !/^nothing notable/i.test(x.sound) ? `Sound: ${x.sound}` : ''].filter(Boolean).join(' · ');
  return rows.map(([x, i]) => `<div class="clip-item">
      <input type="checkbox" id="clip-${i}" data-clip="${i}"${ui.picked.has(i) ? ' checked' : full ? ' disabled' : ''}>
      <label for="clip-${i}"><strong>${esc(x.who)}</strong>${x.used ? ' <span class="chip-n">used</span>' : ''}<span>${esc(x.action)}</span><span class="muted">${esc(more(x))}</span></label>
      <a href="${esc(x.url)}" target="_blank" rel="noopener" aria-label="Open the clip at ${esc(x.start)} on YouTube">${esc(x.start)}</a>
    </div>`).join('') || '<p class="muted m-0">No clip matches.</p>';
}

function drawClips() {
  const card = document.getElementById('clip-card');
  if (!card) return;
  // The list keeps its place and what is being typed keeps the cursor.
  const items = document.getElementById('clip-items'), top = items ? items.scrollTop : 0, focus = card.contains(document.activeElement) ? document.activeElement.id : '';
  const link = document.getElementById('clip-link');
  if (link) clipUi().link = link.value;
  card.innerHTML = clipCardHtml();
  if (document.getElementById('clip-items')) document.getElementById('clip-items').scrollTop = top;
  if (focus && document.getElementById(focus)) document.getElementById(focus).focus({ preventScroll: true });
}

let clipTimer = null;
async function loadClips() {
  clearTimeout(clipTimer);
  if (!state.project || state.view !== 'ideas') return;
  const project = state.project;
  let answer;
  try { answer = await api('GET', `/api/clips?project=${encodeURIComponent(project)}`); }
  catch (e) { answer = null; }
  if (state.project !== project) return;
  if (answer) {
    const before = state.clips && state.clips.project === project && state.clips.watching;
    state.clips = { ...answer, project };
    if (before && !before.error && !answer.watching) { Object.assign(clipUi(), { video: before.video_id, picked: new Set(), find: '', note: '' }); clipUi().link = ''; const l = document.getElementById('clip-link'); if (l) l.value = ''; }
    const ui = ideasUi(), g = answer.guides;
    if (ui.guiding && g && g.step === undefined) { ui.guiding = false; ui.guided = true; state.topVideos && state.topVideos.picked && state.topVideos.picked.clear(); loadWaitingIdeas(); }
    if (g && g.step !== undefined) ui.guiding = true;
    drawIdeaSources();
    drawClips();
    drawGuides();
  }
  const waiting = state.clips && ((state.clips.watching && !state.clips.watching.error) || (state.clips.guides && state.clips.guides.step !== undefined));
  if (waiting && state.view === 'ideas') clipTimer = setTimeout(loadClips, 5000);
}

app.addEventListener('submit', async (ev) => {
  if (!ev.target.closest('[data-clip-watch]')) return;
  ev.preventDefault();
  const link = document.getElementById('clip-link').value;
  try {
    await api('POST', '/api/clips/watch', { project: state.project, link });
  } catch (e) {
    if (state.clips) state.clips.watching = { error: e.message };
    drawClips();
    return;
  }
  loadClips();
});
app.addEventListener('input', (ev) => {
  if (ev.target.id !== 'clip-find') return;
  const ui = clipUi(), list = clipList();
  ui.find = ev.target.value;
  document.getElementById('clip-items').innerHTML = clipItemsHtml(list, ui, ui.picked.size >= state.clips.at_once);
});
app.addEventListener('change', (ev) => {
  const ui = clipUi();
  if (ev.target.id === 'clip-pick-video') { Object.assign(ui, { video: ev.target.value, picked: new Set(), find: '', note: '' }); drawClips(); return; }
  if (!ev.target.dataset || ev.target.dataset.clip === undefined) return;
  const i = Number(ev.target.dataset.clip);
  if (ev.target.checked) ui.picked.add(i); else ui.picked.delete(i);
  ui.note = '';
  drawClips();
});
app.addEventListener('click', async (ev) => {
  if (!ev.target.closest('[data-clip-ideas]')) return;
  const ui = clipUi(), list = clipList(), project = state.project;
  if (!ui.picked.size || ui.busy) return;
  ui.busy = 'ideas'; ui.note = 'This takes a minute or two.';
  drawClips();
  try {
    const res = await api('POST', '/api/clips/ideas', { project, video_id: list.video_id, clips: [...ui.picked] });
    ui.picked = new Set();
    ui.note = `Added as ${fmtRanges(res.numbers).split(',').map(x => '#' + x.trim()).join(', ')}. They are in the list below.`;
    if (state.project === project) { await refreshStatusCounts(); loadWaitingIdeas(); }
  } catch (e) {
    ui.note = `Not written: ${e.message}`;
  } finally {
    ui.busy = '';
    if (state.project === project) loadClips();
  }
});

// ---- Top videos on YouTube (v1.34.0, both pages v1.38.0) ----------------
// One search, shown on Ideas (tick some as guides) and on Numbers (beside
// this channel's own). Asked only by its button and kept only on this page:
// a reload forgets it (YouTube's 30-day rule, and the user's choice).
const TOP_SHOWN = [1, 5, 10, 25];
function topState() {
  if (!state.topVideos || state.topVideos.project !== state.project) {
    state.topVideos = { project: state.project, words: '', period: 'year', length: 'any', same: true, show: 5, picked: new Set(), playing: null };
  }
  return state.topVideos;
}
const topShown = () => (topState().videos || []).slice(0, topState().show);
const topPicked = () => (topState().videos || []).filter(v => topState().picked.has(v.video_id));
const topLength = s => s == null ? '' : s >= 3600 ? `${Math.floor(s / 3600)}:${String(Math.floor(s / 60) % 60).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}` : `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
const topDate = d => d ? new Date(d).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' }) : '';
const topGuides = () => !!(state.clips && state.clips.project === state.project && state.clips.on);

function topSearchHtml() {
  const t = topState();
  const opts = (list, on) => list.map(([v, label]) => `<option value="${v}"${v === on ? ' selected' : ''}>${label}</option>`).join('');
  return `<form class="tv-form" data-tv-search>
      <label class="tv-words">Words<input id="tv-words" type="search" maxlength="200" value="${esc(t.words)}"></label>
      <label>Published<select id="tv-period">${opts([['month', 'Past month'], ['year', 'Past year'], ['any', 'Any time']], t.period)}</select></label>
      <label>Length<select id="tv-length">${opts([['any', 'Any'], ['short', 'Under 4 min'], ['medium', '4 to 20 min'], ['long', 'Over 20 min']], t.length)}</select></label>
      <label class="tv-same"><input type="checkbox" id="tv-same"${t.same ? ' checked' : ''}> Same category as this channel</label>
      <button type="submit" class="btn-primary"${t.busy ? ' disabled' : ''}>${t.busy ? 'Searching...' : 'Search'}</button>
    </form>
    ${t.error ? `<p class="clip-error m-0" role="alert">Not found: ${esc(t.error)}</p>` : ''}
    ${t.videos && !t.videos.length ? '<p class="nb-note m-0">Nothing found. Try other words.</p>' : ''}
    ${t.videos && t.videos.length ? `<div class="tv-bar">
      <div class="tv-show" role="group" aria-label="Show top"><span class="muted">Show top</span>${TOP_SHOWN.map(n => `<button type="button" class="chip" data-tv-show="${n}" aria-pressed="${n === t.show}">${n}</button>`).join('')}</div>
      <div class="tv-do"><button type="button" data-tv-copy-all>Copy links</button><button type="button" data-tv-csv>Save as CSV</button></div>
    </div>` : ''}`;
}

// YouTube's own player, at least 200 px high and with nothing over it.
function topPlayerHtml(id) {
  return `<div class="tv-player"><iframe src="https://www.youtube-nocookie.com/embed/${esc(id)}?playsinline=1&rel=0&autoplay=1" title="Video on YouTube" allow="autoplay; encrypted-media; picture-in-picture; fullscreen" allowfullscreen referrerpolicy="strict-origin-when-cross-origin"></iframe></div>`;
}
const topNumbers = v => [v.views == null ? '' : `${nbNum(v.views)} views`, v.likes == null ? '' : `${nbNum(v.likes)} likes`, v.comments == null ? '' : `${nbNum(v.comments)} comments`].filter(Boolean).join(' · ');

function topListHtml() {
  const t = topState(), full = t.picked.size >= guidesMost(), forOne = ideasUi().forNumber;
  return `<ol class="tv-list">${topShown().map(v => `<li class="tv-item">
      ${topGuides() && !forOne ? `<input type="checkbox" data-tv-pick="${esc(v.video_id)}" aria-label="Use ${esc(v.title)} as a guide"${t.picked.has(v.video_id) ? ' checked' : full ? ' disabled' : ''}>` : ''}
      <button type="button" class="tv-thumb" data-tv-play="${esc(v.video_id)}" aria-expanded="${t.playing === v.video_id}" aria-label="Play ${esc(v.title)}">${v.thumbnail ? `<img src="${esc(v.thumbnail)}" alt="" loading="lazy">` : ''}</button>
      <div class="tv-text"><strong>${esc(v.title)}</strong>
        <span class="muted">${[esc(v.channel), topDate(v.published_at), topLength(v.seconds)].filter(Boolean).join(' · ')}</span>
        <span class="muted">${topNumbers(v)}</span></div>
      <div class="tv-do">${forOne ? `<button type="button" class="btn-primary" data-tv-for="${esc(v.url)}">Use for #${forOne}</button>` : `<button type="button" data-tv-copy="${esc(v.url)}">Copy link</button>`}</div>
      ${t.playing === v.video_id ? topPlayerHtml(v.video_id) : ''}
    </li>`).join('')}</ol><p class="nb-note m-0">From YouTube. Nothing here is saved.</p>`;
}

// This channel's most watched of the same period and length, from the
// numbers Refresh fetched. Public ones only.
function ownTop() {
  const t = topState(), days = { month: 30, year: 365 }[t.period], now = Date.now();
  const fits = { short: s => s < 240, medium: s => s >= 240 && s <= 1200, long: s => s > 1200 }[t.length];
  return ((state.analytics || {}).videos || []).filter(v => (!v.privacy_status || v.privacy_status === 'public') && v.published_at
      && (!days || now - Date.parse(v.published_at) <= days * 864e5) && (!fits || v.seconds == null || fits(v.seconds)))
    .sort((a, b) => (b.views || 0) - (a.views || 0)).slice(0, t.show);
}

function compareHtml() {
  const t = topState();
  const table = (list, ticks) => list.length ? `<div class="tc-table"><table class="nb-table">
      <thead><tr><th scope="col">Video</th><th scope="col">Length</th><th scope="col">Views</th><th scope="col">Likes</th><th scope="col">Comments</th></tr></thead>
      <tbody>${list.map(v => `<tr><th scope="row"><span class="tc-video">${ticks && topGuides() ? `<input type="checkbox" data-tv-pick="${esc(v.video_id)}" aria-label="Tick ${esc(v.title)}"${t.picked.has(v.video_id) ? ' checked' : t.picked.size >= guidesMost() ? ' disabled' : ''}>` : ''}<button type="button" class="tc-play" data-tv-play="${esc(v.video_id)}" aria-expanded="${t.playing === v.video_id}"><span aria-hidden="true">&#9654;</span> ${esc(v.title)}</button></span></th>
        <td>${topLength(v.seconds) || '&ndash;'}</td>${['views', 'likes', 'comments'].map(k => `<td>${v[k] == null ? '&ndash;' : nbNum(v[k])}</td>`).join('')}</tr>${t.playing === v.video_id ? `<tr><td colspan="5">${topPlayerHtml(v.video_id)}</td></tr>` : ''}`).join('')}</tbody></table></div>`
    : '<p class="nb-note">None in this period.</p>';
  const n = t.picked.size, look = t.look, running = look && look.step !== undefined, mine = ownTop()[0];
  const found = t.videos && t.videos.length;
  return `<div class="nb-card-head"><h3>Compare with the top videos on YouTube</h3></div>
    <p class="nb-note">The most watched of any channel, beside yours. Nothing here is saved.</p>
    ${topSearchHtml()}
    ${found ? `<div class="tc-two">
      <div><h4 class="nb-sub">Top ${t.show} on YouTube</h4>${table(topShown(), true)}</div>
      <div><h4 class="nb-sub">Your top ${t.show}, same period</h4>${table(ownTop(), false)}</div></div>` : ''}
    ${found && topGuides() ? `<div class="tc-foot"><div><strong>What do they do differently?</strong>
        <span class="muted">${n ? `Gemini watches the ${n} ticked${mine ? ' and your top one' : ''}: ${n + (mine ? 1 : 0)} billed call${n + (mine ? 1 : 0) === 1 ? '' : 's'}.` : 'Tick some videos first.'}</span></div>
      <div class="tv-do"><button type="button" data-tv-look${n && !running ? '' : ' disabled'}>${running ? `Watching ${look.step} of ${look.of}...` : 'Look closer'}</button>
        <button type="button" class="btn-primary" data-tv-guides${n ? '' : ' disabled'}>Use as guides</button></div></div>` : ''}
    ${look && look.error ? `<p class="clip-error m-0" role="alert">Not watched: ${esc(look.error)}</p>` : ''}
    ${look && look.result ? lookHtml(look.result) : ''}`;
}

function lookHtml(result) {
  const own = (state.analytics || {}).videos || [], top = topState().videos || [];
  const title = id => { const v = own.find(x => x.video_id === id); return v ? `Yours: ${v.title}` : (top.find(x => x.video_id === id) || {}).title || id; };
  return `<div class="tc-look">${result.map(x => `<section><h4 class="nb-sub">${esc(title(x.video_id))}</h4>${x.error ? `<p class="clip-error m-0">${esc(x.error)}</p>`
    : `<dl>${[['opening', 'Opening'], ['cuts', 'Cuts'], ['speech', 'Speech'], ['ending', 'Ending']].map(([k, label]) => `<div><dt>${label}</dt><dd>${esc(x[k])}</dd></div>`).join('')}</dl>`}</section>`).join('')}</div>
    <p class="nb-note m-0">What Gemini saw. It can be wrong in places.</p>`;
}

function drawTopVideos() {
  const card = document.getElementById('top-videos');
  if (card) card.innerHTML = state.view === 'ideas' ? topSearchHtml() + (topShown().length ? topListHtml() : '') : compareHtml();
  drawGuides();
}

let lookTimer = null;
async function loadLook() {
  clearTimeout(lookTimer);
  const t = topState();
  if (state.view !== 'analytics') return;
  try { t.look = (await api('GET', `/api/youtube/look?project=${encodeURIComponent(t.project)}`)).look; } catch (e) { return; }
  if (state.topVideos !== t || state.view !== 'analytics') return;
  drawTopVideos();
  if (t.look && t.look.step !== undefined) lookTimer = setTimeout(loadLook, 3000);
}

// A cell a spreadsheet would run as a formula is kept as text.
function topCsv(list) {
  const cell = v => { let s = v == null ? '' : String(v); if (typeof v === 'string' && /^[=+\-@\t\r]/.test(s)) s = `'${s}`; return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  return [['Place', 'Title', 'Channel', 'Published', 'Seconds', 'Views', 'Likes', 'Comments', 'Link'],
    ...list.map((v, i) => [i + 1, v.title, v.channel, (v.published_at || '').slice(0, 10), v.seconds, v.views, v.likes, v.comments, v.url])]
    .map(row => row.map(cell).join(',')).join('\r\n') + '\r\n';
}

app.addEventListener('submit', async (ev) => {
  if (!ev.target.closest('[data-tv-search]')) return;
  ev.preventDefault();
  const val = id => document.getElementById(id).value, t = topState();
  Object.assign(t, { words: val('tv-words').trim(), period: val('tv-period'), length: val('tv-length'), same: document.getElementById('tv-same').checked,
                     busy: true, error: '', videos: null, picked: new Set(), playing: null, look: null });
  drawTopVideos();
  try {
    t.videos = (await api('POST', '/api/youtube/top', { project: t.project, words: t.words, period: t.period, length: t.length, same_category: t.same })).videos;
  } catch (e) { t.error = e.message; }
  t.busy = false;
  if (state.topVideos === t) drawTopVideos();
});
app.addEventListener('change', (ev) => {
  const id = ev.target.dataset && ev.target.dataset.tvPick;
  if (!id) return;
  const t = topState();
  if (ev.target.checked) t.picked.add(id); else t.picked.delete(id);
  // A video that is playing goes on: only what depends on the ticks changes.
  if (t.playing) { drawGuides(); if (state.view === 'analytics') { t.playing = null; drawTopVideos(); } }
  else drawTopVideos();
  const again = document.querySelector(`[data-tv-pick="${CSS.escape(id)}"]`);
  if (again) again.focus({ preventScroll: true });
});
app.addEventListener('click', async (ev) => {
  const on = name => ev.target.closest(`[data-tv-${name}]`), t = topState();
  const copied = async (btn, text) => {
    const label = btn.textContent;
    try { await navigator.clipboard.writeText(text); btn.textContent = 'Copied'; } catch (e) { btn.textContent = 'Copy failed'; }
    setTimeout(() => { btn.textContent = label; }, 1500);
  };
  let el;
  if ((el = on('copy'))) copied(el, el.dataset.tvCopy);
  else if ((el = on('copy-all'))) copied(el, topShown().map(v => v.url).join('\n'));
  else if (on('csv')) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob(['\ufeff', topCsv(topShown())], { type: 'text/csv' }));
    a.download = `top-${topShown().length}-videos.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } else if ((el = on('show'))) {
    t.show = Number(el.dataset.tvShow);
    // A tick on a row no longer shown would be paid for unseen.
    t.picked = new Set(topShown().map(v => v.video_id).filter(id => t.picked.has(id)));
    drawTopVideos();
  } else if ((el = on('play'))) { t.playing = t.playing === el.dataset.tvPlay ? null : el.dataset.tvPlay; drawTopVideos(); }
  else if (on('guides')) { Object.assign(ideasUi(), { source: 'top', forNumber: null, guided: false }); goToPlace('ideas'); }
  else if ((el = on('for'))) {
    const n = ideasUi().forNumber;
    rewriteUi(n).mode = 'video'; rewriteUi(n).link = el.dataset.tvFor; rewriteUi(n).open = true;
    ideasUi().forNumber = null;
    openTaleFromNumbers(n);
  } else if (on('look')) {
    const mine = ownTop()[0];
    try {
      await api('POST', '/api/youtube/look', { project: t.project, links: [...topPicked().map(v => v.url), ...(mine ? [mine.video_id] : [])] });
    } catch (e) { t.look = { error: e.message }; drawTopVideos(); return; }
    loadLook();
  }
});

// ---- Ideas (v1.38.0) ------------------------------------------------------
// Where the ideas come from, what guides them, and the ideas waiting for a
// script. Until now this was folded away under the plan.
function ideasUi() {
  if (!state.ideas || state.ideas.project !== state.project) state.ideas = { project: state.project, source: 'web', rows: null, forNumber: null, guiding: false, guided: false };
  return state.ideas;
}
const guidesMost = () => (state.clips && state.clips.guides_at_once) || 5;
const IDEA_SOURCES = [
  ['web', 'The web', 'What works in this genre now'],
  ['top', 'Top videos on YouTube', 'Pick from the most watched'],
  ['link', 'A YouTube link', 'One video, clip by clip'],
  ['own', 'Your own best', 'More like what worked here'],
];
function ideaSourcesHtml() {
  const ui = ideasUi();
  return IDEA_SOURCES.filter(([key]) => key !== 'link' || clipCardShown()).map(([key, label, hint]) =>
    `<button type="button" class="id-source" data-id-source="${key}" aria-pressed="${ui.source === key}"><strong>${label}</strong><span class="muted">${hint}</span></button>`).join('');
}
function drawIdeaSources() {
  const el = document.getElementById('id-sources');
  const html = ideaSourcesHtml();
  if (el && el.innerHTML !== html) el.innerHTML = html;
}

function ideaPartHtml() {
  const ui = ideasUi();
  if (ui.source === 'top') return `<section class="card"><h3>2. ${ui.forNumber ? `Pick a video for #${ui.forNumber}` : 'Pick the guides'}</h3>
      ${ui.forNumber ? `<p class="mt-0"><button type="button" data-id-back>Back to #${ui.forNumber}</button></p>` : ''}
      <div id="top-videos"></div></section>
    ${ui.forNumber ? '' : '<section class="card" id="id-guides"></section>'}`;
  if (ui.source === 'link') return '<section class="card"><h3>2. Pick the clips</h3><div id="clip-card"></div></section>';
  const own = ui.source === 'own';
  return `<section class="card"><h3>2. Make the ideas</h3>
      <p class="mt-0 muted">${own ? "Uses the titles and tags of this channel's best videos, and searches the web." : 'Searches the web for what works in this genre.'} Ideas fill empty numbers first, then go at the end. Takes a minute or two.</p>
      ${ideasAskHtml()}
      ${own ? '<input type="checkbox" id="concepts-use-trends" checked hidden><div id="concepts-trend-panel"></div>' : ''}
      <div id="concepts-result"></div></section>`;
}

function renderIdeasView() {
  const scrollY = window.scrollY;
  app.innerHTML = `<div class="place-card card place-bare ideas-page"><h2 class="place-title">Ideas</h2>
      <p class="muted id-count" id="id-count"></p>
      <section class="card"><h3>1. Where should the ideas come from?</h3><div class="id-sources" id="id-sources">${ideaSourcesHtml()}</div></section>
      <div id="id-part"></div>
      <section class="card" id="id-waiting"></section></div>`;
  drawIdeaPart();
  window.scrollTo(0, scrollY);
  loadClips();
  loadWaitingIdeas();
}

function drawIdeaPart() {
  const part = document.getElementById('id-part');
  if (!part) return;
  part.innerHTML = ideaPartHtml();
  drawIdeaSources();
  drawTopVideos();
  drawClips();
  const own = document.getElementById('concepts-use-trends');
  if (own && ideasUi().source === 'own') {
    _conceptsTrendChecked = false;      // the panel it filled is gone
    onConceptsTrendToggle(own).then(() => { const go = document.getElementById('concepts-go'); if (go && ideasUi().source === 'own') go.disabled = !own.checked; });
  }
  drawWaitingIdeas();
}

// Step 3 for top videos: what will be watched, and what came of it.
function drawGuides() {
  const el = document.getElementById('id-guides');
  if (!el) return;
  const ui = ideasUi(), n = topPicked().length, work = state.clips && state.clips.guides, running = work && work.step !== undefined;
  const r = !running && ui.guided && work && work.result;
  const said = !running && ui.guided && work && work.error ? `<p class="clip-error m-0" role="alert">Not written: ${esc(work.error)}</p>` : r ? `<div role="status">
      ${r.numbers.length ? `<p class="m-0">Added as ${esc(fmtRanges(r.numbers).split(',').map(x => '#' + x.trim()).join(', '))}. They are in the list below.</p>` : ''}
      ${r.pick.length ? `<p class="m-0">${r.pick.length === 1 ? 'One video is' : `${r.pick.length} videos are`} many clips cut together. <button type="button" class="tl-fill" data-id-clips="${esc(r.pick[0])}">Pick from the clips</button></p>` : ''}
      ${r.failed.map(f => `<p class="clip-error m-0">Not watched: ${esc(f.error)}</p>`).join('')}</div>` : '';
  const off = state.clips && state.clips.project === state.project && !state.clips.on;
  el.innerHTML = `<h3>3. Make the ideas</h3>
    <div class="id-go"><span class="muted">${off ? 'Watching a video needs a Gemini key, in Settings, AI services.' : running ? `${work.step < work.of ? `Watching video ${work.step} of ${work.of - 1}` : 'Writing'}, ${topLength(work.seconds)}. You can leave this page.`
      : n ? `${n} video${n === 1 ? '' : 's'} ticked, one idea from each. Gemini watches each one: ${n} billed call${n === 1 ? '' : 's'}.` : `Tick up to ${guidesMost()} videos.`}</span>
      ${off ? '' : `<button type="button" class="btn-primary" data-id-guides${n && !running ? '' : ' disabled'}>${running ? 'Working...' : `Watch ${n || ''} and write ideas`}</button>`}</div>${said}`;
}

// The ideas without a script, and the empty numbers.
async function loadWaitingIdeas() {
  const ui = ideasUi();
  if (state.view !== 'ideas') return;
  try {
    const res = await api('GET', `/api/manage-rows?project=${encodeURIComponent(ui.project)}&numbers=${encodeURIComponent(tableRange())}`);
    ui.rows = takeWorkflows(res).rows.filter(r => r.from_concept_list && !r.exists && !r.uploaded || r.empty_slot);
    ui.rowsError = '';
  } catch (e) { ui.rowsError = e.message; }
  if (state.ideas === ui) drawWaitingIdeas();
}
function drawWaitingIdeas() {
  const el = document.getElementById('id-waiting'), ui = ideasUi();
  if (!el) return;
  const rows = ui.rows || [], empty = rows.filter(r => r.empty_slot).length, ideas = rows.length - empty;
  const count = document.getElementById('id-count');
  if (count) count.textContent = ui.rows ? `${ideas} waiting${empty ? `, ${empty} empty number${empty === 1 ? '' : 's'}` : ''}` : '';
  el.innerHTML = `<div class="nb-card-head"><h3>Waiting for a script</h3><div class="tv-do">
      ${ideas ? '<button type="button" data-id-write>Write scripts</button>' : ''}<button type="button" onclick="openConceptListModal()">Edit the list</button></div></div>
    ${ui.rowsError ? `<p class="clip-error m-0">${esc(ui.rowsError)}</p>` : !ui.rows ? '<p class="muted m-0">Loading...</p>' : rows.length ? `<div class="tl-rows">${rows.map(r => `<button type="button" class="tl-row" data-id-open="${r.number}">
        <span class="tl-num">#${r.number}</span><span class="tl-date muted">${esc(fmtTaleDate(r.number))}</span><span class="tl-title">${esc(taleTitle(r)) || '<span class="muted">(no title)</span>'}</span>
        <span class="pill ${r.empty_slot ? 'st-empty' : 'st-idea'}">${r.empty_slot ? 'Empty' : 'Idea'}</span></button>`).join('')}</div>` : '<p class="muted m-0">None. Make some above.</p>'}`;
}

app.addEventListener('click', async (ev) => {
  const on = name => ev.target.closest(`[data-id-${name}]`), ui = ideasUi();
  let el;
  if ((el = on('source'))) {
    if (ui.source === el.dataset.idSource) return;
    Object.assign(ui, { source: el.dataset.idSource, forNumber: null });
    drawIdeaPart();
    const again = document.querySelector(`[data-id-source="${ui.source}"]`);
    if (again) again.focus({ preventScroll: true });
  } else if ((el = on('clips'))) { Object.assign(clipUi(), { video: el.dataset.idClips, picked: new Set(), find: '', note: '' }); ui.source = 'link'; drawIdeaPart(); }
  else if (on('back')) { const n = ui.forNumber; ui.forNumber = null; openTaleFromNumbers(n); }
  else if ((el = on('open'))) openTaleFromNumbers(Number(el.dataset.idOpen));
  else if (on('write')) {
    await goToPlace('tales');
    if (state.tales) { state.tales.filter = 'idea'; state.tales.pick = new Set(); renderTalesList(); }
  } else if ((el = on('guides'))) {
    el.disabled = true;
    try { await api('POST', '/api/clips/guides', { project: ui.project, links: topPicked().map(v => v.url) }); Object.assign(ui, { guiding: true, guided: false }); }
    catch (e) { await noticeModal(e.message); }
    loadClips();
  }
});

// ---- Rewrite this video (v1.38.0) -----------------------------------------
// Another script beside the one there. Nothing changes until it is chosen,
// and choosing it renders nothing. Not for an approved or uploaded video.
function rewriteUi(n) {
  if (!state.rewrites || state.rewrites.project !== state.project) state.rewrites = { project: state.project };
  return state.rewrites[n] = state.rewrites[n] || { mode: 'joke', link: '', words: '', open: false, work: null, error: '' };
}
const canRewrite = row => !!String(row.positive_prompt || '').trim() && row.exists && ['script', 'render', 'watch'].includes(taleStage(row));

function rewriteCardHtml(row) {
  if (!canRewrite(row)) return '';
  return `<details class="card tp-rewrite" id="tp-rewrite"${rewriteUi(row.number).open ? ' open' : ''}><summary>Rewrite this ${esc(videoLabel())}</summary><div id="rw-body">${rewriteBodyHtml(row)}</div></details>`;
}
function rewriteBodyHtml(row) {
  const ui = rewriteUi(row.number), w = ui.work, busy = w && w.step !== undefined, made = w && w.result;
  const video = topGuides() || ui.canWatch;
  const modes = [['joke', 'New joke, same idea'], ...(video ? [['video', 'From a YouTube video']] : []), ['words', 'In my words']];
  const field = ui.mode === 'video' ? `<label for="rw-link">Link</label><div class="clip-row"><input id="rw-link" type="text" inputmode="url" autocomplete="off" spellcheck="false" placeholder="https://youtu.be/..." value="${esc(ui.link)}"><button type="button" data-rw-top>Pick from top videos</button></div>`
    : ui.mode === 'words' ? `<label for="rw-words">What to change</label><textarea id="rw-words" rows="3">${esc(ui.words)}</textarea>` : '';
  return `<p class="muted mt-0">The number, date and title stay. Your script stays until you choose the new one.</p>
    <div class="rw-modes" role="group" aria-label="How">${modes.map(([k, label]) => `<button type="button" class="chip" data-rw-mode="${k}" aria-pressed="${ui.mode === k}">${label}</button>`).join('')}</div>
    <form data-rw-form>${field}
      <div class="id-go"><span class="muted" role="status">${busy ? `${w.of > w.step ? 'Watching' : 'Writing'}, ${topLength(w.seconds)}. You can leave this page.` : ui.mode === 'video' ? 'One billed Gemini call to watch, then the writing.' : ''}</span>
      <button type="submit" class="${made ? '' : 'btn-primary'}"${busy ? ' disabled' : ''}>${busy ? 'Working...' : made ? 'Try again' : 'Write a new version'}</button></div></form>
    ${ui.error || (w && w.error) ? `<p class="clip-error m-0" role="alert">${esc(ui.error || `Not written: ${w.error}`)}</p>` : ''}
    ${made && made.kind === 'advice' ? `<p class="rw-advice">${esc(made.text)}</p>` : ''}
    ${made && made.script ? `<div class="tc-two rw-two"><div><h4 class="nb-sub">Now</h4><p>${esc(row.positive_prompt)}</p></div><div class="is-new"><h4 class="nb-sub">New version</h4><p>${esc(made.script)}</p></div></div>
      ${made.summary ? `<p class="muted m-0">${esc(made.summary)}</p>` : ''}
      <div class="tv-do rw-choose"><button type="button" data-rw-keep>Keep mine</button><button type="button" class="btn-primary" data-rw-use>Use the new version</button></div>` : ''}`;
}
const rewriteRow = () => state.tales && (state.tales.rows || []).find(r => r.number === state.tales.open);
function drawRewrite() {
  const body = document.getElementById('rw-body'), row = rewriteRow();
  if (!body || !row) return;
  const typing = body.contains(document.activeElement) ? document.activeElement.id : '';
  takeRewriteWords();
  body.innerHTML = rewriteBodyHtml(row);
  if (typing && document.getElementById(typing)) document.getElementById(typing).focus({ preventScroll: true });
}
function takeRewriteWords() {
  const row = rewriteRow(), link = document.getElementById('rw-link'), words = document.getElementById('rw-words');
  if (!row) return;
  if (link) rewriteUi(row.number).link = link.value;
  if (words) rewriteUi(row.number).words = words.value;
}
let rewriteTimer = null;
async function loadRewrite() {
  clearTimeout(rewriteTimer);
  const row = rewriteRow(), project = state.project;
  if (!row || !document.getElementById('rw-body')) return;
  const ui = rewriteUi(row.number);
  try {
    if (ui.canWatch === undefined) ui.canWatch = (await api('GET', `/api/clips?project=${encodeURIComponent(project)}`)).on;
    ui.work = (await api('GET', `/api/manage/rewrite?project=${encodeURIComponent(project)}&number=${row.number}`)).rewrite;
  } catch (e) { return; }
  if (state.project !== project || rewriteRow() !== row) return;
  if (ui.work && !ui.open) { ui.open = true; const d = document.getElementById('tp-rewrite'); if (d) d.open = true; }
  drawRewrite();
  if (ui.work && ui.work.step !== undefined) rewriteTimer = setTimeout(loadRewrite, 3000);
}
document.addEventListener('toggle', (ev) => {
  const row = ev.target.id === 'tp-rewrite' && rewriteRow();
  if (row) rewriteUi(row.number).open = ev.target.open;
}, true);
app.addEventListener('submit', async (ev) => {
  if (!ev.target.closest('[data-rw-form]')) return;
  ev.preventDefault();
  takeRewriteWords();
  const row = rewriteRow(), ui = rewriteUi(row.number);
  ui.error = '';
  try { await api('POST', '/api/manage/rewrite', { project: state.project, number: row.number, mode: ui.mode, link: ui.link, words: ui.words }); }
  catch (e) { ui.error = e.message; drawRewrite(); return; }
  loadRewrite();
});
app.addEventListener('click', async (ev) => {
  const on = name => ev.target.closest(`[data-rw-${name}]`), row = rewriteRow();
  if (!row || !ev.target.closest('#tp-rewrite')) return;
  const ui = rewriteUi(row.number), mode = on('mode');
  if (mode) { takeRewriteWords(); ui.mode = mode.dataset.rwMode; drawRewrite(); return; }
  if (on('top')) { takeRewriteWords(); if (!await leaveTaleOk()) return; Object.assign(ideasUi(), { source: 'top', forNumber: row.number }); goToPlace('ideas'); return; }
  const use = !!on('use');
  if (!use && !on('keep')) return;
  if (use && manageEditedNumbers().includes(row.number)
      && !await confirmModal(`#${row.number} has changes that are not saved. Replace them with the new version?`, 'Replace')) return;
  try { await api('POST', '/api/manage/rewrite/choose', { project: state.project, number: row.number, use }); }
  catch (e) { ui.error = e.message; drawRewrite(); return; }
  Object.assign(ui, { work: null, error: '', open: !use });
  if (use) await reloadTaleRow(row.number); else drawRewrite();
});

function manageNumbersKey() { return `manageNumbers:${state.project}`; }

function manageForm() {
  const savedNumbers = localStorage.getItem(manageNumbersKey()) || '';
  return `
    <div class="row">
      <label class="flex-1">Number(s) <span class="mf-help" title="'all' loads every row with a spec EXCEPT ones already moved to Reviewed -- those are done, and reloading them just brings back an old spec with nothing left to act on. A specific number or range (e.g. 83 or 1-5) always loads exactly what you typed, reviewed or not.">?</span> <input id="manage-numbers" placeholder="e.g. 83 or 1-5 or all" value="${esc(savedNumbers)}" onkeydown="if (event.key === 'Enter') loadManageTable()"></label>
      <button onclick="loadManageTable()" class="mt-9">Load</button>
    </div>
    <div id="manage-table-wrap"></div>
    ${ideasCardHtml()}`;
}

// Lazy -- only hits the network the first time the checkbox is actually
// ticked, not on every Manage tab render, since most idea-generation
// requests won't use trend mode.
let _conceptsTrendChecked = false;
async function onConceptsTrendToggle(cb) {
  const panel = document.getElementById('concepts-trend-panel');
  if (!cb.checked) { panel.innerHTML = ''; return; }
  if (_conceptsTrendChecked) return;
  panel.innerHTML = '<div class="muted">checking available performance data...</div>';
  try {
    const data = await api('GET', `/api/concepts/trend-availability?project=${encodeURIComponent(state.project)}`);
    _conceptsTrendChecked = true;
    if (!data.current_has_data && !data.other_projects_with_data.length) {
      panel.innerHTML = '<p class="muted">No performance data available yet for this or any other project -- refresh a project\'s Analytics tab first.</p>';
      cb.checked = false;
      return;
    }
    const currentNote = data.current_has_data ? '' :
      '<p class="muted">This project has no analytics data of its own yet -- only the other project(s) selected below will be used.</p>';
    // <details>/<summary> (same collapsed-by-default pattern manageSlotHtml
    // already uses for "Edit prompt") instead of a <select multiple> --
    // that stays permanently open showing several rows, which gets
    // unwieldy fast as the project count grows. Collapsed here shows just
    // a one-line summary; expanding reveals a scrollable checkbox list
    // capped at a fixed height so it never grows unbounded either.
    const checkboxes = data.other_projects_with_data.map(p => `
      <label class="w-auto gap-3 row">
        <input type="checkbox" class="w-auto concepts-trend-project" value="${esc(p)}" onchange="updateConceptsTrendSummary()">${esc(p)}
      </label>`).join('');
    panel.innerHTML = `${currentNote}${checkboxes ? `
      <details class="mt-3">
        <summary id="concepts-trend-summary" class="pointer">Also include best performers from... (none selected)</summary>
        <div style="display:flex;flex-direction:column;gap:0.3rem;margin-top:0.4rem;max-height:10rem;overflow-y:auto">${checkboxes}</div>
      </details>` : ''}`;
  } catch (e) {
    panel.innerHTML = `<p class="muted">Could not check performance data: ${esc(e.message)}</p>`;
    cb.checked = false;
  }
}

function updateConceptsTrendSummary() {
  const summary = document.getElementById('concepts-trend-summary');
  if (!summary) return;
  const checked = [...document.querySelectorAll('.concepts-trend-project:checked')].map(cb => cb.value);
  summary.textContent = checked.length
    ? `Also include best performers from... (${checked.length} selected)`
    : 'Also include best performers from... (none selected)';
}

async function requestMoreConcepts() {
  const count = parseInt(document.getElementById('concepts-count').value, 10) || 5;
  const useTrends = document.getElementById('concepts-use-trends')?.checked || false;
  const trendProjects = [...document.querySelectorAll('.concepts-trend-project:checked')].map(cb => cb.value);
  const result = document.getElementById('concepts-result');
  const go = document.getElementById('concepts-go');
  // One request at a time: a second tap would pay for a second batch.
  if (go) { go.disabled = true; go.textContent = 'Researching...'; }
  result.innerHTML = `<p class="m-0 muted" role="status"><span class="mf-spinner"></span> Finding ${count} idea${count === 1 ? '' : 's'}. This takes a minute or two.</p>`;
  try {
    const data = await api('POST', '/api/concepts', {
      project: state.project, count, use_trends: useTrends, trend_projects: trendProjects
    });
    const done = `Added ${data.count} idea${data.count === 1 ? '' : 's'}.`;
    state.status = await api('GET', `/api/status?project=${encodeURIComponent(state.project)}`);
    const out = document.getElementById('concepts-result');
    if (out) out.innerHTML = `<p class="m-0">${done}</p>`;
    loadWaitingIdeas();
  } catch (e) {
    result.innerHTML = `<pre>ERROR: ${esc(e.message)}</pre>`;
  } finally {
    const again = document.getElementById('concepts-go');
    if (again) { again.disabled = false; again.textContent = 'Research & add ideas'; }
  }
}

// The plan's rows again, as renderTalesView loads them, without redrawing
// the page around them: new ideas show where they landed.
async function reloadTalesRows() {
  const t = state.tales;
  if (!t || state.view !== 'tales' || !document.getElementById('tl-body')) return;
  const rows = takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=${encodeURIComponent(tableRange())}`));
  if (state.tales !== t) return;
  t.rows = rows.rows.filter(r => r.exists || r.from_concept_list || r.uploaded);
  t.olderLoaded = t.olderDone = false;
  renderTalesList();
  loadOlderTales();
}

// Remembers the last-loaded range (per project) and the table/single view
// choice in localStorage -- so switching tabs, reloading the page, or
// restarting the server doesn't drop back to an empty Manage tab every
// time, same as the last-selected-project persistence.
async function loadManageTable({ quiet = false } = {}) {
  // On a Tale's page there is no numbers box: the editor holds that Tale.
  const numbersInput = document.getElementById('manage-numbers');
  const taleMode = !numbersInput && state.view === 'tales' && !!(state.tales && state.tales.open);
  // The review page holds several Tales: reload all of them, not "review".
  const reviewing = taleMode && state.tales.open === 'review';
  const numbersStr = numbersInput ? numbersInput.value
    : reviewing ? (state.tales.reviewNumbers || []).join(',') : taleMode ? String(state.tales.open) : '';
  if (numbersInput) localStorage.setItem(manageNumbersKey(), numbersStr);
  const wrap = document.getElementById('manage-table-wrap');
  if (!numbersStr.trim()) { wrap.innerHTML = ''; return; }
  // The "loading..." placeholder below collapses this (often very tall)
  // table down to one line WHILE the fetch is in flight -- the page's
  // total scroll height shrinks along with it, and the browser clamps
  // the current scroll position down to fit that shorter page. It
  // doesn't un-clamp on its own once the real content grows the page
  // back out, which reads as "saving snaps me back to the top of the
  // page" (runManageSave calls this after every save).
  // Restoring the pre-collapse position once the real content is back
  // undoes that clamp; a no-op on the very first load, since scrollY is
  // already 0 then.
  const scrollY = window.scrollY;
  if (!quiet) wrap.innerHTML = '<div class="muted">loading...</div>';
  try {
    // Checked once, cached -- whether a Gemini key is saved and on. Not
    // re-checked on every table reload; Settings' own Save/Remove
    // flows already refresh this cache directly (see saveGeminiKey/
    // clearGeminiKey) so it can't go stale mid-session.
    if (state.geminiEnabled === undefined) {
      try {
        const keyStatus = await api('GET', '/api/gemini/key-status');
        state.geminiEnabled = !!keyStatus.present && !!keyStatus.enabled;
      } catch (e) { state.geminiEnabled = false; }
    }
    const data = takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=${encodeURIComponent(numbersStr)}`));
    state.manageRows = data.rows;
    if (taleMode) for (const row of data.rows) {
      const i = state.tales.rows.findIndex(r => r.number === row.number);
      if (i !== -1) state.tales.rows[i] = row;
      manageOpenRows.add(row.number);
    }
    renderManageTable();
    resumeActiveVideoGenJob();
    if (taleMode && data.rows[0]) { if (!reviewing) refreshTaleHead(data.rows[0]); renderTalesList(); }
    window.scrollTo(0, scrollY);
  } catch (e) { wrap.innerHTML = `<pre>ERROR: ${e.message}</pre>`; }
}

// A render keeps going server-side (it's a subprocess of the WEB SERVER
// process, not the browser tab) regardless of page reloads -- but before
// this, reloading lost all track of it: the JS-side job-tracking state
// just resets, with nothing checking whether a job was already in flight.
// Looked to a human like refreshing had killed the render, when it
// hadn't; there was just no "a job is already running, reconnect to it"
// path. Called after every table load (including the automatic one on
// page load, see the manage-tab restore above) so a still-running
// "Render video" job's progress panel reappears instead of vanishing.
async function resumeActiveVideoGenJob() {
  // Already tracking one (pollManageJobs sets this once its first response
  // lands, see below) -- skip, don't kick off a second parallel poll loop
  // for the same job(s). Needed now that this is called from BOTH
  // loadManageTable's own restore-on-load AND pollFeedbackQueueOnce's
  // recurring 3s tick (see that function's own call to this), not just
  // the original one-shot-on-load case.
  const existingBtn = document.getElementById('manage-run-video-btn');
  if (existingBtn && existingBtn.dataset.activeJobIds) return;
  let active;
  try {
    active = (await api('GET', `/api/active-jobs?project=${encodeURIComponent(state.project)}`)).jobs;
  } catch (e) { return; }
  // 'feedback-rework' included alongside the two ordinary render kinds --
  // a feedback-triggered rework (see _run_feedback_queue, web_ui.py)
  // uses the exact same _start_job/JOBS machinery, just under its own
  // kind, so without this it was invisible to the Manage tab's normal
  // render-progress panel: only the video player's own corner overlay
  // showed it, nothing did once you left fullscreen or switched tabs.
  active.filter(j => j.kind === 'picture').forEach(j => resumeDrawing(j.job_id, j.numbers[0]));
  const videoGenJobs = active.filter(j => j.kind === 'generate' || j.kind === 'rework' || j.kind === 'feedback-rework');
  if (!videoGenJobs.length) return;
  const btn = document.getElementById('manage-run-video-btn');
  if (btn) { btn.disabled = true; btn.textContent = 'Running...'; }
  pollManageJobs(videoGenJobs.map(j => j.job_id), btn, btn ? 'Render video' : null);
}

// Multiline fields (premise/positive_prompt/negative_prompt/description)
// render as a single-line, ellipsis-truncated preview by default -- click
// to expand into a resizable textarea, click away (blur) to collapse back.
// Keeps every row a uniform height so the table reads like a spreadsheet
// instead of a stack of unevenly-sized text boxes; only the ONE cell being
// edited grows, and expand/collapse only ever touches that single <td> so
// in-progress edits elsewhere on the table are never disturbed.
const MANAGE_MULTILINE_FIELDS = ['premise', 'positive_prompt', 'negative_prompt', 'description'];

// The Tale page's field help: one line on what the field is for.
const TALE_FIELD_HELP = {
  title: 'The title on YouTube.',
  premise: 'The premise or concept, in short.',
  positive_prompt: 'The timeline, action and narration, used as the positive prompt to guide video generation. Tap a part to edit it.',
  negative_prompt: 'The negative prompt: what video generation should leave out.',
  description: 'The description on YouTube.',
  tags: 'The tags on YouTube.',
  note: 'Optional direction for the AI when it writes the empty fields. Not saved.',
  workflow: 'Text to video, or key frames that visually guide the video.',
};
function taleFieldHelpHtml(field) {
  return state.view === 'tales' && inNewShell() && TALE_FIELD_HELP[field]
    ? `<span class="mf-help tp-field-help" title="${esc(TALE_FIELD_HELP[field])}">?</span>` : '';
}

function manageCellHtml(field, value) {
  return `<td class="mf-cell" data-field="${field}" data-value="${esc(value)}">${manageCellPreviewHtml(value, field)}</td>`;
}

function manageCellPreviewHtml(value, field) {
  const v = value || '';
  const hasContent = !!v.trim();
  const full = state.view === 'tales' && inNewShell();
  // A video's script reads as its parts, not one block of text.
  // Only the reading view changes: a tap still edits the plain text.
  const parsed = full && field === 'positive_prompt' && hasContent ? scriptPartsHtml(v) : '';
  const formatted = parsed && !state.scriptAsText;
  const preview = formatted ? parsed
    : hasContent ? esc(!full && v.length > 70 ? v.slice(0, 70) + '…' : v) : '<span class="muted">(empty)</span>';
  return `${taleFieldHelpHtml(field)}${parsed ? `<button type="button" class="mf-sc-toggle" onclick="toggleScriptView(event)">${formatted ? 'Show as text' : 'Show formatted'}</button>` : ''}<div class="mf-cell-row">
    <div class="mf-cell-preview${formatted ? ' sc-preview' : ''}"${formatted ? '' : ' onclick="expandManageCell(this)"'}>${preview}</div>
    ${hasContent ? `<button type="button" class="mf-cell-clear" onclick="clearManageCell(this, event)" title="Clear this field">&times;</button>` : ''}
  </div>${full && field === 'positive_prompt' && (formatted || !hasContent) ? '<button type="button" class="sc-add" onclick="addScriptSectionForm(this)">Add a section</button>' : ''}`;
}

// The script's own shape (golden rules, structure_action_timing):
//   [Scene Setup]: the place, light and look
//   [Timeline & Audio Sync]:
//   00:00-00:06:
//   - Video: what happens
//   - Audio: Voice A [tone]: the spoken line   (or a sound)
// -> { scene, beats: [{time, video, audio: [{voice, line}]}], extra }, or
// null when there are no timed beats (then it shows as plain text). Every
// part is {text, at: [line, start, end]}: where it sits in the script, so
// a tap edits just that part and every other character stays as written.
// Every non-empty line lands somewhere, so the formatted view hides nothing.
const SCRIPT_TIME = /^\[?(\d{1,2}:\d{2})\s*[-\u2013\u2014]\s*(\d{1,2}:\d{2})\]?\s*:?\s*(.*)$/;
function parseScript(text) {
  const out = { scene: [], beats: [], extra: [] };
  let beat = null, inScene = false, m;
  String(text || '').split('\n').forEach((raw, i) => {
    const line = raw.trim();
    if (!line) return;
    const end = raw.indexOf(line) + line.length;
    // A part that runs to the end of the line (every captured group here does).
    const tail = t => ({ text: t, at: [i, end - t.length, end] });
    if ((m = line.match(/^\[scene setup\]\s*:?\s*(.*)$/i) || line.match(/^scene setup\s*:\s*(.*)$/i))) {
      inScene = true; beat = null;
      if (m[1]) out.scene.push(tail(m[1]));
      return;
    }
    if (/^\[?timeline[^\]:]*\]?\s*:?\s*$/i.test(line)) { inScene = false; return; }
    if ((m = line.match(SCRIPT_TIME))) {
      inScene = false;
      const from = raw.indexOf(m[1]), to = raw.indexOf(m[2], from + m[1].length) + m[2].length;
      beat = { start: m[1], end: m[2], time: { text: raw.slice(from, to), at: [i, from, to] }, video: [], audio: [] };
      out.beats.push(beat);
      if (m[3]) beat.video.push(tail(m[3]));
      return;
    }
    if (beat) {
      const item = line.replace(/^[-*\u2022]\s*/, '');
      if ((m = item.match(/^video\s*:\s*(.*)$/i))) beat.video.push(tail(m[1]));
      else if ((m = item.match(/^audio\s*:\s*(.*)$/i))) beat.audio.push(parseScriptAudio(tail(m[1])));
      else beat.video.push(tail(item));
      return;
    }
    (inScene ? out.scene : out.extra).push(tail(line));
  });
  // #38-49 open with the scene but no [Scene Setup] tag: text before the
  // first beat is the scene then (beats take everything after it).
  if (!out.scene.length) { out.scene = out.extra; out.extra = []; }
  return out.beats.length ? out : null;
}
// part: the text after "Audio:". "Voice A [tone]: line" splits into the
// speaker and the line; anything else is a sound.
function parseScriptAudio(part) {
  const m = part.text.match(/^(voice\s+\w+)\s*(?:\[([^\]]*)\]|\(([^)]*)\))?\s*:\s*(.*)$/i);
  if (!m) return { voice: null, line: part };
  const [i, s, e] = part.at;
  const head = part.text.slice(0, part.text.length - m[4].length).replace(/\s*:\s*$/, '');
  // A quoted line is edited inside its quotes, which stay as they are.
  const q = m[4].match(/^(["\u201c])(.*)(["\u201d])$/);
  const line = q ? { text: q[2], at: [i, e - m[4].length + 1, e - 1], quoted: true } : { text: m[4], at: [i, e - m[4].length, e] };
  return { voice: { text: head, at: [i, s, s + head.length], name: m[1], tone: m[2] || m[3] || '' }, line };
}
// The formatted view of a script in any of the formats, or '' when it can't
// be told apart into parts (then it shows as plain text).
function scriptPartsHtml(text) {
  const kind = scriptFormatOf(text);
  if (kind === 'timeline') { const p = parseScript(text); return p ? scriptHtml(p) : ''; }
  return kind === 'screenplay' ? screenplayHtml(text) : paragraphHtml(text);
}
const scPart = (i, s, text, cls, inner) => `<p class="${cls} sc-part" data-at="${i},${s},${s + text.length}" tabindex="0">${inner || esc(text)}</p>`;
// No sections to show, so one box, with the spoken words standing out.
function paragraphHtml(text) {
  return `<div class="sc"><div class="sc-scene sc-flow">${text.split('\n').map((raw, i) => {
    const line = raw.trim();
    return line && scPart(i, raw.indexOf(line), line, 'sc-x',
      line.split(/("[^"]*"|\u201c[^\u201d]*\u201d)/).map((t, k) => k % 2 ? `<strong class="sc-quote">${esc(t)}</strong>` : esc(t)).join(''));
  }).join('')}</div></div>`;
}
// Heading and the first action (the look, the shot, who is in it) as the
// scene, then what happens, with each speaker and line in a box of its own.
function screenplayHtml(text) {
  const lines = text.split('\n'), first = [], rest = [];
  const next = i => { while (i < lines.length && !lines[i].trim()) i++; return i; };
  let acted = false;
  for (let i = next(0); i < lines.length; i = next(i + 1)) {
    const line = lines[i].trim(), at = lines[i].indexOf(line);
    if (/^[*#]*\s*(?:INT|EXT|I\/E)\b[.\/ ]/.test(line)) { (acted ? rest : first).push(scPart(i, at, line, 'sc-heading')); continue; }
    const cue = line.match(/^([A-Z][A-Z0-9 .'-]*?)\s*(?:\(([^()]*)\))?$/);
    if (cue) {
      let j = next(i + 1), how = cue[2] || '', aside = '';
      if (!how && j < lines.length && /^\([^()]*\)$/.test(lines[j].trim())) {
        aside = scPart(j, lines[j].indexOf('('), lines[j].trim(), 'sc-voice');
        j = next(j + 1);
      }
      const said = j < lines.length && lines[j].trim().match(/^["\u201c]([^"\u201c\u201d]*)["\u201d]$/);
      if (said) {
        const who = cue[1].charAt(0) + cue[1].slice(1).toLowerCase().replace(/^(oice )(\w)$/, (m, a, b) => a + b.toUpperCase());
        rest.push(`<div class="sc-say">${scPart(i, at, line, 'sc-voice', `${esc(who)}${how ? ` &middot; ${esc(how)}` : ''}`)}${aside}${
          scPart(j, lines[j].indexOf(said[1], lines[j].search(/["\u201c]/) + 1), said[1], 'sc-line', `&ldquo;${esc(said[1])}&rdquo;`)}</div>`);
        acted = true;
        i = j;
        continue;
      }
    }
    (acted ? rest : first).push(scPart(i, at, line, 'sc-x'));
    acted = true;
  }
  return `<div class="sc">${first.length ? `<div class="sc-scene"><span class="sc-k">Scene</span>${first.join('')}</div>` : ''}<div class="sc-body sc-play">${rest.join('')}</div></div>`;
}
function scriptHtml(p) {
  const at = part => ` data-at="${part.at.join(',')}" tabindex="0"`;
  const show = t => t.replace(/^0(\d:)/, '$1');
  const say = a => a.voice
    ? `<div class="sc-say"><span class="sc-voice sc-part"${at(a.voice)}>${esc(a.voice.name)}${a.voice.tone ? ` &middot; ${esc(a.voice.tone)}` : ''}</span><p class="sc-line sc-part"${at(a.line)}>${a.line.quoted ? `&ldquo;${esc(a.line.text)}&rdquo;` : esc(a.line.text)}</p></div>`
    : `<p class="sc-sound sc-part"${at(a.line)}>${esc(a.line.text)}</p>`;
  const lines = (parts, cls) => parts.map(x => `<p class="${cls} sc-part"${at(x)}>${esc(x.text)}</p>`).join('');
  return `<div class="sc">`
    + (p.extra.length ? `<div class="sc-extra">${lines(p.extra, 'sc-x')}</div>` : '')
    + (p.scene.length ? `<div class="sc-scene"><span class="sc-k">Scene</span>${lines(p.scene, 'sc-x')}</div>` : '')
    + `<ol class="sc-beats">${p.beats.map(b => `<li class="sc-beat"><span class="sc-time sc-part"${at(b.time)}>${show(b.start)}&ndash;${show(b.end)}</span><div class="sc-body">`
      // In the order written: a step can hold several actions and lines.
      + [...b.video.map(v => [v.at[0], lines([v], 'sc-video')]), ...b.audio.map(a => [a.line.at[0], say(a)])]
        .sort((x, y) => x[0] - y[0]).map(x => x[1]).join('') + '</div></li>').join('')}</ol></div>`;
}
// --- Adding and removing a section without knowing how the format is written.
// Timeline and screenplay only: a paragraph is one text, so it is just typed.
// A section is { seen, voice, who, how, words } and, in a timeline, from and
// to in seconds; voice is a speaker the script already has (see
// scriptSpeakers), or who and how describe a new one. All of these take and
// give the script's text, and throw a sentence the form can show.
const scClock = s => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
function scSeconds(text) {               // "6", "0:06" or "00:06"; null when it isn't a time
  const m = String(text).trim().match(/^(?:(\d{1,3}):)?(\d{1,4})$/);
  return m && !(m[1] && Number(m[2]) > 59) ? Number(m[1] || 0) * 60 + Number(m[2]) : null;
}
const scSentence = s => { const v = (s || '').replace(/\s+/g, ' ').trim(); return !v || /[.!?:,;\u2026]["'\u201d)]*$/.test(v) ? v : v + '.'; };
// Each speaker once, as the script writes them: { head, label }.
function scriptSpeakers(text, kind) {
  const found = new Map(), add = (head, label) => { if (!found.has(head)) found.set(head, label); };
  if (kind === 'timeline') {
    const p = parseScript(text);
    (p ? p.beats : []).forEach(b => b.audio.forEach(a => a.voice && add(a.voice.text, a.voice.name + (a.voice.tone ? ` \u00b7 ${a.voice.tone}` : ''))));
  } else scriptChunks(text).forEach(c => c.cue && add(c.cue, c.cue));
  return [...found].map(([head, label]) => ({ head, label }));
}
function scriptSpeakerHead(kind, sec, text) {
  if (sec.voice) return sec.voice;
  const how = (sec.how || '').replace(/[()[\]\n]/g, ' ').replace(/\s+/g, ' ').trim();
  const who = (sec.who || '').replace(/[()[\]:"\n]/g, ' ').replace(/\s+/g, ' ').trim().replace(/^the\s+/i, '');
  if (!who) throw new Error('Say who speaks.');
  if (kind === 'timeline') {
    const used = new Set(scriptSpeakers(text, kind).map(s => s.head.match(/^voice\s+(\w+)/i)[1].toUpperCase()));
    const letter = [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'].find(c => !used.has(c)) || 'Z';
    return `Voice ${letter} [${[who, how].filter(Boolean).join(', ')}]`;
  }
  return (who.toUpperCase().replace(/[^A-Z0-9 .'-]/g, '').replace(/^[^A-Z]+/, '').trim() || 'VOICE A') + (how ? ` (${how})` : '');
}
// Where a section can go in a screenplay: every action and spoken line, as
// { text, end, cue }.
function scriptChunks(text) {
  const out = [];
  for (const m of text.matchAll(/\S[^\n]*(?:\r?\n[^\S\n]*\S[^\n]*)*/g)) {
    const last = out[out.length - 1], lines = m[0].split('\n').map(l => l.trim());
    const cue = /^[A-Z][A-Z0-9 .'-]*?\s*(?:\([^()]*\))?$/.test(lines[0]) && !/^(?:INT|EXT|I\/E)\b[.\/ ]/.test(lines[0]) ? lines[0] : '';
    // A blank line between the name and the words: still one section.
    if (last && last.cue && last.open && /^["\u201c(]/.test(lines[0])) { Object.assign(last, { text: last.text + ' ' + m[0], end: m.index + m[0].length, open: false }); continue; }
    out.push({ text: m[0], end: m.index + m[0].length, cue, open: !!cue && lines.length === 1 });
  }
  return out;
}
const scriptHasScene = (text, kind) => kind === 'timeline' ? !!(parseScript(text) || { scene: [] }).scene.length : !!text.trim();
// The times a new step starts out with: what is left at the end, or the
// second half of the last step.
function scriptNextTimes(text, seconds) {
  const p = parseScript(text), last = p && p.beats[p.beats.length - 1];
  if (!last) return { from: 0, to: seconds };
  const s = scSeconds(last.start), e = scSeconds(last.end);
  return e < seconds ? { from: e, to: seconds } : { from: Math.min(e, s + Math.ceil((e - s) / 2)), to: e };
}
// after: the index in scriptChunks the section follows (not for a timeline,
// where the times say it). seconds: how long the video is.
function addScriptSection(text, kind, sec, seconds, after) {
  const seen = scSentence(sec.seen), scene = scSentence(sec.scene);
  const words = (sec.words || '').replace(/["\u201c\u201d]/g, "'").replace(/\s+/g, ' ').trim();
  if (!seen && !words) throw new Error(kind === 'timeline' ? 'Say what happens.' : 'Say what happens, or what is said.');
  const head = words ? scriptSpeakerHead(kind, sec, text) : '';
  if (kind !== 'timeline') {
    const parts = [seen, words && `${head}\n"${words}"`].filter(Boolean), gap = '\n\n';
    if (!text.trim()) return ['INT./EXT. SCENE', scene, ...parts].filter(Boolean).join(gap);
    const chunks = scriptChunks(text), at = (chunks[after] || chunks[chunks.length - 1]).end;
    const rest = text.slice(at).trim();
    return text.slice(0, at) + gap + parts.join(gap) + (rest ? gap + rest : '');
  }
  const { from, to } = sec;
  if (from == null || to == null) throw new Error('Write the times as minutes and seconds, such as 0:06.');
  if (from >= to) throw new Error('The end has to be after the start.');
  if (to > seconds) throw new Error(`The video ends at ${scClock(seconds).replace(/^0/, '')}.`);
  if (!seen) throw new Error('Say what happens.');
  // Every step needs both lines: without one, its sound lands in another step.
  const step = [`${scClock(from)}-${scClock(to)}:`, `- Video: ${seen}`, `- Audio: ${words ? `${head}: "${words}"` : 'No speech.'}`];
  const top = scene ? `[Scene Setup]: ${scene}\n\n` : '';
  if (!text.trim()) return `${top}[Timeline & Audio Sync]:\n${step.join('\n')}`;
  const p = parseScript(text), lines = text.split('\n');
  if (!p) throw new Error('This script has no times yet. Change its format first.');
  const beats = p.beats.map(b => ({ b, s: scSeconds(b.start), e: scSeconds(b.end) }));
  const inside = beats.find(x => x.s >= from && x.e <= to);
  if (inside) throw new Error(`There is already a step at ${inside.b.start.replace(/^0/, '')}\u2013${inside.b.end.replace(/^0/, '')}. Tap it to change it, or pick other times.`);
  // The steps around it make room.
  beats.forEach(x => {
    if (x.e <= from || x.s >= to) return;
    const [i, a, z] = x.b.time.at, s = x.s < from ? x.s : to, e = x.s < from ? from : x.e;
    lines[i] = lines[i].slice(0, a) + `${scClock(s)}-${scClock(e)}` + lines[i].slice(z);
  });
  const next = beats.find(x => x.s >= from);
  if (next) lines.splice(next.b.time.at[0], 0, ...step);
  else { while (lines.length && !lines[lines.length - 1].trim()) lines.pop(); lines.push(...step); }
  return top + lines.join('\n');
}
// Takes out the part on line i. what: 'step' (a time: the whole step goes and
// its neighbour gets the time), 'line' (words that are spoken) or 'text'.
function removeScriptPart(text, kind, i, what) {
  const lines = text.split('\n');
  if (kind === 'screenplay') {
    let from = i;
    if (what === 'line') {
      const up = k => { do k--; while (k >= 0 && !lines[k].trim()); return k; };
      from = up(i);
      if (/^\(/.test(lines[from].trim())) from = up(from);
    }
    lines.splice(from, i - from + 1);
    return lines.join('\n').replace(/\n(?:[^\S\n]*\n){2,}/g, '\n\n').trim();
  }
  const p = kind === 'timeline' && parseScript(text);
  const k = p ? p.beats.findIndex((b, n) => i >= b.time.at[0] && (n + 1 === p.beats.length || i < p.beats[n + 1].time.at[0])) : -1;
  if (k >= 0) {
    const b = p.beats[k], end = k + 1 < p.beats.length ? p.beats[k + 1].time.at[0] : lines.length;
    if (what === 'step') {
      const near = p.beats[k - 1] || p.beats[k + 1];
      if (near) {
        const [n, a, z] = near.time.at;
        lines[n] = lines[n].slice(0, a) + (k ? `${near.start}-${b.end}` : `${b.start}-${near.end}`) + lines[n].slice(z);
      }
      lines.splice(b.time.at[0], end - b.time.at[0]);
      return lines.join('\n');
    }
    // An action written on the time's own line: the time stays.
    if (i === b.time.at[0]) { lines[i] = lines[i].slice(0, b.time.at[2]) + ':'; return lines.join('\n'); }
    const audio = b.audio.some(a => a.line.at[0] === i);
    if (audio && b.audio.length === 1) { lines[i] = '- Audio: No speech.'; return lines.join('\n'); }
  } else if (/^\s*\[?scene setup\]?\s*:/i.test(lines[i]) && (lines[i + 1] || '').trim() && !/^\s*\[?timeline/i.test(lines[i + 1])) {
    lines[i] = lines[i].replace(/:.*$/, ':');      // more of the scene follows its label
    return lines.join('\n');
  }
  lines.splice(i, 1);
  return lines.join('\n');
}
// The form behind "Add a section": the fields follow the script's format.
function addScriptSectionForm(btn) {
  const td = btn.closest('td'), cell = td.closest('tr').querySelector('.tp-format');
  const text = td.dataset.value || '', kind = scriptFormatUsed(cell ? cell.dataset.format : '', text), timed = kind === 'timeline';
  const speakers = scriptSpeakers(text, kind), chunks = timed ? [] : scriptChunks(text), at = scriptNextTimes(timed ? text : '', state.videoSeconds);
  const short = s => { const v = s.replace(/\s+/g, ' '); return v.length > 60 ? v.slice(0, 60) + '\u2026' : v; };
  const clock = s => scClock(s).replace(/^0/, '');
  const overlay = document.createElement('div');
  overlay.className = 'mf-confirm-overlay';
  overlay.innerHTML = `<form class="card mf-confirm-card sc-form" role="dialog" aria-modal="true" aria-labelledby="sc-form-title" novalidate>
      <h2 id="sc-form-title">Add a section</h2>
      ${scriptHasScene(text, kind) ? '' : `<label>Scene${text.trim() ? ' (optional)' : ''}<textarea name="scene" rows="2" placeholder="Where it is and how it looks"></textarea></label>`}
      ${timed ? `<div class="sc-form-two"><label>From<input name="from" value="${clock(at.from)}" autocomplete="off"></label><label>To<input name="to" value="${clock(at.to)}" autocomplete="off"></label></div>` : ''}
      ${chunks.length > 1 ? `<label>After<select name="after">${chunks.map((c, i) => `<option value="${i}"${i === chunks.length - 1 ? ' selected' : ''}>${esc(short(c.text))}</option>`).join('')}</select></label>` : ''}
      <label>What happens<textarea name="seen" rows="3"></textarea></label>
      <label>Who speaks<select name="voice"><option value="">Nobody</option>${speakers.map((s, i) => `<option value="${i}">${esc(s.label)}</option>`).join('')}<option value="new">Someone new</option></select></label>
      <div class="sc-form-two" data-new hidden><label>Who<input name="who" placeholder="the owl" autocomplete="off"></label><label>Voice<input name="how" placeholder="low, slow voice" autocomplete="off"></label></div>
      <label data-words hidden>What they say<textarea name="words" rows="2"></textarea></label>
      <p class="sc-form-error" role="alert"></p>
      <div class="row row-end"><button type="button" data-cancel>Cancel</button><button type="submit" class="btn-primary">Add</button></div>
    </form>`;
  document.body.appendChild(overlay);
  const form = overlay.firstElementChild, f = form.elements, said = form.querySelector('.sc-form-error');
  const close = () => { overlay.remove(); const again = td.querySelector('.sc-add'); if (again) again.focus(); };
  f.voice.onchange = () => {
    form.querySelector('[data-words]').hidden = !f.voice.value;
    form.querySelector('[data-new]').hidden = f.voice.value !== 'new';
  };
  form.querySelector('[data-cancel]').onclick = close;
  overlay.addEventListener('keydown', ev => { if (ev.key === 'Escape') { ev.stopPropagation(); close(); } });
  form.onsubmit = ev => {
    ev.preventDefault();
    const v = f.voice.value;
    try {
      if (v && !f.words.value.trim()) throw new Error('Write what they say.');
      const next = addScriptSection(text, kind, {
        scene: f.scene ? f.scene.value : '', seen: f.seen.value, words: v ? f.words.value : '',
        voice: v && v !== 'new' ? speakers[v].head : '', who: f.who.value, how: f.how.value,
        from: timed ? scSeconds(f.from.value) : null, to: timed ? scSeconds(f.to.value) : null,
      }, state.videoSeconds, f.after ? Number(f.after.value) : undefined);
      setCellValue(td.closest('tr'), 'positive_prompt', next);
      updateManagePrimaryButton();
      updateManageRevertButtons();
      close();
    } catch (e) { said.textContent = e.message; }
  };
  (f.scene || f.seen).focus();
}
function toggleScriptView(ev) {
  ev.stopPropagation();
  state.scriptAsText = !state.scriptAsText;      // until another video is opened: formatted is the default
  document.querySelectorAll('#tale-page td[data-field="positive_prompt"]').forEach(td => {
    if (!td.querySelector('textarea')) td.innerHTML = manageCellPreviewHtml(td.dataset.value || '', 'positive_prompt');
  });
}
// One part of the formatted script, edited in place: the box holds that
// part's own text only (a time, an action, who speaks, a line). The full
// script is the Text view's. Enter or leaving the box keeps it, Escape
// drops it. Line breaks are taken out, so the script's shape stays.
// Emptying a part, or its Remove button, takes it out of the script.
function editScriptPart(el) {
  const td = el.closest('td');
  if (el.closest('fieldset:disabled') || el.closest('.tp-uploaded')) return;     // as expandManageCell
  const [i, s, e] = el.dataset.at.split(',').map(Number);
  const lines = (td.dataset.value || '').split('\n');
  if (!lines[i]) return;
  const ta = document.createElement('textarea');
  ta.className = 'sc-edit';
  ta.rows = 1;
  ta.value = lines[i].slice(s, e);
  ta.setAttribute('aria-label', 'Edit this part of the script');
  el.replaceChildren(ta);
  el.classList.add('sc-editing');
  const kind = scriptFormatOf(td.dataset.value), what = el.matches('.sc-time') ? 'step' : el.matches('.sc-line') ? 'line' : 'text';
  // Who speaks goes with what they say, and a paragraph is one part.
  const removable = kind !== 'paragraph' && !el.matches('.sc-voice, .sc-heading');
  if (removable) {
    const x = document.createElement('button');
    x.type = 'button';
    x.className = 'sc-remove';
    x.textContent = what === 'step' ? 'Remove this step' : 'Remove';
    x.addEventListener('pointerdown', ev => ev.preventDefault());       // or the box closes first and the tap is lost
    x.addEventListener('mousedown', ev => ev.preventDefault());
    x.addEventListener('click', ev => { ev.stopPropagation(); ta.value = ''; finish(true); });
    x.addEventListener('keydown', ev => ev.stopPropagation());
    el.append(x);
  }
  const fit = () => { ta.style.height = 'auto'; ta.style.height = ta.scrollHeight + 'px'; };
  fit();
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);
  let done = false;
  const finish = keep => {
    if (done) return;
    done = true;
    if (keep) {
      const text = ta.value.replace(/\s*\n\s*/g, ' ').trim();
      if (text) {
        lines[i] = lines[i].slice(0, s) + text + lines[i].slice(e);
        td.dataset.value = lines.join('\n');
      } else if (removable) td.dataset.value = removeScriptPart(td.dataset.value, kind, i, what);
    }
    td.innerHTML = manageCellPreviewHtml(td.dataset.value, 'positive_prompt');
    updateManagePrimaryButton();
  };
  ta.addEventListener('input', fit);
  el.addEventListener('focusout', ev => { if (!el.contains(ev.relatedTarget)) finish(true); });
  ta.addEventListener('keydown', ev => {
    if (ev.key === 'Enter' && !ev.shiftKey) { ev.preventDefault(); finish(true); }
    else if (ev.key === 'Escape') { ev.preventDefault(); finish(false); }
  });
  ta.addEventListener('click', ev => ev.stopPropagation());
}
app.addEventListener('click', ev => {
  const part = ev.target.closest('#tale-page .sc-part');
  if (part && !part.classList.contains('sc-editing')) editScriptPart(part);
});
app.addEventListener('keydown', ev => {
  if ((ev.key === 'Enter' || ev.key === ' ') && ev.target.matches && ev.target.matches('#tale-page .sc-part')) {
    ev.preventDefault();
    editScriptPart(ev.target);
  }
});

function clearManageCell(btn, ev) {
  ev.stopPropagation();
  const td = btn.closest('td');
  td.dataset.value = '';
  td.innerHTML = manageCellPreviewHtml('', td.dataset.field);
}

// YouTube-style tag input: each comma-separated item renders as a
// removable pill, with a trailing text box for adding more. Always "in
// edit mode" -- no separate expand/collapse state like the other cells,
// since a row of pills is already compact and readable on its own. Used
// for both Tags and Negative prompt -- both are really the same shape
// (a short comma-separated list), negative_prompt just happens to have
// longer individual terms. data-field on the pills container (not just
// the outer <td>) lets a row have more than one of these without them
// colliding when looking one up by field.
function manageTagsCellHtml(field, valueCsv, placeholder) {
  const items = (valueCsv || '').split(',').map(t => t.trim()).filter(Boolean);
  return `<td class="mf-cell" data-field="${field}">${taleFieldHelpHtml(field)}
    <div class="items-start nowrap gap-2 row">
      <div class="flex-auto min-w-0 mf-tags-pills" data-field="${field}" onclick="focusTagsInput(this, event)">
        ${items.map(tagPillHtml).join('')}
        <input class="mf-tags-input" placeholder="${esc(placeholder || 'add...')}"
               onkeydown="onTagsInputKeydown(event, this)" onpaste="onTagsInputPaste(event, this)"
               onblur="commitTagsInput(this)">
      </div>
      ${items.length ? `<button type="button" class="flex-none mf-cell-clear" title="Clear all" onclick="clearAllTagPills(this)">&times;</button>` : ''}
    </div>
  </td>`;
}

function clearAllTagPills(btn) {
  const container = btn.closest('td').querySelector('.mf-tags-pills');
  if (!container) return;
  container.querySelectorAll('.mf-tag-pill').forEach(p => p.remove());
  btn.remove();
}

function tagPillHtml(text) {
  return `<span class="mf-tag-pill" data-text="${esc(text)}">${esc(text)}<button type="button" class="mf-tag-remove" onclick="removeTagPill(this)" title="Remove tag">&times;</button></span>`;
}

function focusTagsInput(container, ev) {
  if (ev.target.closest('.mf-tag-remove')) return;
  container.querySelector('.mf-tags-input').focus();
}

function onTagsInputKeydown(ev, input) {
  if (ev.key === ',' || ev.key === 'Enter') {
    ev.preventDefault();
    addTagFromInput(input);
  } else if (ev.key === 'Backspace' && !input.value) {
    const pills = input.parentElement.querySelectorAll('.mf-tag-pill');
    if (pills.length) pills[pills.length - 1].remove();
  }
}

// Typing splits into pills one comma at a time via onTagsInputKeydown above,
// but a paste delivers the whole clipboard string as one 'input' event with
// no per-character keydowns -- confirmed it landed as a single pill with the
// commas stripped out (addTagFromInput strips literal commas from pill
// text) instead of one pill per item. Intercept paste specifically and
// split it ourselves; a single-value paste (no comma) still falls through
// to the input box normally.
function onTagsInputPaste(ev, input) {
  const text = (ev.clipboardData || window.clipboardData).getData('text');
  if (!text.includes(',')) return;
  ev.preventDefault();
  text.split(',').map(t => t.trim()).filter(Boolean).forEach(t => {
    input.insertAdjacentHTML('beforebegin', tagPillHtml(t));
  });
}

function commitTagsInput(input) {
  if (input.value.trim()) addTagFromInput(input);
}

function addTagFromInput(input) {
  const text = input.value.trim().replace(/,/g, '');
  input.value = '';
  if (!text) return;
  input.insertAdjacentHTML('beforebegin', tagPillHtml(text));
}

function removeTagPill(btn) {
  btn.closest('.mf-tag-pill').remove();
}

function getTagsValue(tr, field) {
  const container = tr.querySelector(`.mf-tags-pills[data-field="${field}"]`);
  if (!container) return '';
  return [...container.querySelectorAll('.mf-tag-pill')].map(p => p.dataset.text).join(',');
}

function expandManageCell(el) {
  // Approved: all of it is locked. Uploaded: only the script (script_lock on the server).
  if (el.closest('fieldset:disabled') || el.closest('.tp-uploaded td[data-field="positive_prompt"]')) return;
  const td = el.closest('td');
  td.innerHTML = `<textarea onblur="collapseManageCell(this)">${esc(td.dataset.value || '')}</textarea>`;
  const ta = td.querySelector('textarea');
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);
}

function collapseManageCell(textarea) {
  const td = textarea.closest('td');
  td.dataset.value = textarea.value;
  td.innerHTML = manageCellPreviewHtml(textarea.value, td.dataset.field);
}

function getCellValue(tr, field) {
  const td = tr.querySelector(`td[data-field="${field}"]`);
  const ta = td.querySelector('textarea');
  return ta ? ta.value : (td.dataset.value || '');
}

// Writes a field's value straight into the form (collapsed preview,
// same as a fresh row load) without touching disk -- used to restore a
// row's fields after a reload (e.g. deleteSlotImage's "save first" path).
function setCellValue(tr, field, value) {
  const td = tr.querySelector(`td[data-field="${field}"]`);
  if (!td) return;
  td.dataset.value = value || '';
  td.innerHTML = manageCellPreviewHtml(value || '', field);
}

function setTagsValue(tr, field, valueCsv) {
  const pills = tr.querySelector(`.mf-tags-pills[data-field="${field}"]`);
  const td = pills && pills.closest('td');
  if (!td) return;
  const placeholder = pills.querySelector('.mf-tags-input')?.placeholder || 'add...';
  td.outerHTML = manageTagsCellHtml(field, valueCsv, placeholder);
}

function setSlotPromptValue(tr, field, value) {
  const ta = [...tr.querySelectorAll('.mf-slot-prompt')].find(el => el.dataset.field === field);
  if (!ta) return;
  ta.value = value || '';
  // The textarea is collapsed behind a <details>/"Edit prompt" toggle
  // when an image already exists for this slot (see manageSlotHtml) --
  // auto-open it here so freshly K-generated text is actually visible
  // instead of silently landing somewhere collapsed.
  const details = ta.closest('details');
  if (details) details.open = true;
}

// Filters live INSIDE each header cell (Excel-style), not in a separate
// row below -- one sticky header row instead of two, and the header cells
// (which had empty space under the label anyway once every column got a
// fixed width) now actually use that space. The primary button (Auto-
// generate missing content/Render video) acts on rows that are BOTH
// selected (checkbox column) AND currently visible under any active
// filter -- see manageSelectedRows's own comment on why filtered-out
// rows are excluded even if their checkbox is still checked.
function renderManageTable() {
  const wrap = document.getElementById('manage-table-wrap');
  if (!state.manageRows || !state.manageRows.length) { wrap.innerHTML = '<div class="muted">no rows</div>'; return; }

  // Every header cell fills the same vertical space -- a real filter
  // where one makes sense, otherwise a placeholder line (.mf-th-filler)
  // instead of leaving it visibly empty under the label.
  const th = (label, hint, filterHtml) => `
    <th title="${esc(hint)}">
      <div class="mf-th-label">${label} <span class="mf-help" title="${esc(hint)}">?</span></div>
      ${filterHtml || '<div class="mf-th-filler"></div>'}
    </th>`;
  const textFilter = (col, placeholder) => `<input class="mf-filter" data-col="${col}" placeholder="${esc(placeholder || 'filter...')}">`;
  const typeFilter = `<select class="mf-filter" data-col="type">
    <option value="">any</option>${wfOptionsHtml(workflowList().map(w => ({ ...w, offered: true })), '')}
  </select>`;
  wrap.innerHTML = `
    <div class="manage-table-scroll"><table class="manage-table">
      <colgroup>
        <col class="mf-col-select"><col class="mf-col-num"><col class="mf-col-wide"><col class="mf-col-wide"><col class="mf-col-wide">
        <col class="mf-col-wide"><col class="mf-col-wide"><col class="mf-col-wide"><col class="mf-col-type">
        <col class="mf-col-wide"><col class="mf-col-images">
      </colgroup>
      <thead>
        <tr>
          <th title="Select which rows Auto-generate missing content / Render video act on.">
            <input type="checkbox" id="manage-select-all" ${manageAnyDeselected() ? '' : 'checked'}
                   onchange="toggleManageSelectAll(this.checked)">
          </th>
          ${th('#', 'Row number, plus status badges: new (no spec yet), from list (title/premise pre-filled from the master concept list), rendered, uploaded.', textFilter('number', 'filter #'))}
          ${th('Title', 'The video’s title. Type it directly and it’s saved verbatim; leave blank with "AI: spec" ticked to have it composed.', textFilter('title', 'filter title'))}
          ${th('Premise', 'A 1-2 sentence internal story summary -- context for the AI, not shown to viewers.', textFilter('premise'))}
          ${th('Positive prompt', 'Sent to the video model as its positive prompt: describe only what should be seen and heard, simply. No negatives here; they go in the negative prompt. Needs [Scene Setup]: and [Timeline & Audio Sync]: sections, at least 2 timestamped beats each with Video: and Audio: lines.', textFilter('positive_prompt'))}
          ${th('Negative prompt', 'What to avoid in the render. A sensible default is applied if left blank.', textFilter('negative_prompt'))}
          ${th('Description', 'Short public-facing summary used in the video’s upload description -- required, separate from Premise.', textFilter('description'))}
          ${th('Tags', 'Comma-separated, e.g. loris,pirate,treasure -- never a list/array.', textFilter('tags'))}
          <th title="Which render pipeline: t2v (text only), i2v (needs 1 reference image), fml (needs 3 keyframe images: first/middle/last).">
            <div class="mf-th-label">Workflow <span class="mf-help" title="What the video is made with. It decides which pictures it takes.">?</span></div>
            ${typeFilter}
            <div class="gap-2 mt-2 row">
              <select id="mf-bulk-type" class="flex-1 text-sm">
                ${wfOptionsHtml(workflowList(), state.defaultWorkflow, state.videoSeconds)}
              </select>
              <button type="button" style="font-size:0.75em;padding:0 0.4em" title="Set the workflow for every SELECTED row (checkbox column) to the value above. Doesn't save on its own -- click a button below (Save text / Auto-generate missing content / Render video) after."
                      onclick="applyBulkGraphType()">Set</button>
            </div>
          </th>
          ${th('AI direction', 'Optional creative direction for the AI, used whenever a blank field on this row is auto-composed.', textFilter('note'))}
          ${th('Image(s)', 'Reference image(s) for i2v/fml. Auto-generate missing content only writes the PROMPT text for a blank slot -- the actual image is generated during Render video itself. A slot with a prompt but no image yet already counts as ready. You can also upload your own image, type a description yourself, or draw one now with Generate.')}
        </tr>
      </thead>
      <tbody>${state.manageRows.map(manageRowHtml).join('')}</tbody>
    </table></div>
    <div class="my-5 row mf-actions">
      <div class="row mf-actions-main">
      <button id="manage-run-video-btn" class="btn-primary" onclick="handleManagePrimaryClick()">Render video</button>
      <span class="mf-help" id="manage-run-help" title="">?</span>
      <label class="w-auto gap-3 row mf-new-seed" id="manage-new-seed-label" title="Gives the next render new motion." hidden>
        <input type="checkbox" id="manage-new-seed" class="w-auto">New motion
      </label>
      <button id="manage-save-text-btn" style="display:none" onclick="saveManageText(manageEditedNumbers())"
              title="Saves your edits.">Save text</button>
      <button id="tp-yt-update" class="btn-primary" hidden onclick="updateTaleOnYouTube()"
              title="Sends the title, description and tags to YouTube.">Update YouTube</button>
      </div>
      <p id="tp-yt-offline" class="muted text-sm m-0" hidden>Reconnect YouTube to change the video there.</p>
      <button id="manage-clear-btn" class="btn-danger" onclick="runManageClearContent()">Clear script</button>
      <span class="mf-help" title="Deletes the script. The idea stays.">?</span>
    </div>
    <div id="manage-results"></div>`;
  updateManagePrimaryButton();
  updateManageRevertButtons();

  // The filter row's inputs live inside `wrap`'s innerHTML, which gets
  // rebuilt by every renderManageTable() call (e.g. after the primary
  // button's own generate/render reloads) -- a plain addEventListener
  // here would stack up a fresh duplicate listener on `wrap` (which
  // itself persists) each time this runs. Guard so the delegated
  // listener attaches exactly once.
  if (!wrap.dataset.filterBound) {
    wrap.addEventListener('input', (ev) => {
      if (ev.target.classList.contains('mf-filter')) applyManageFilters();
      updateManagePrimaryButton();
  updateManageRevertButtons();
    });
    wrap.addEventListener('change', (ev) => {
      if (ev.target.classList.contains('mf-filter')) applyManageFilters();
      updateManagePrimaryButton();
  updateManageRevertButtons();
    });
    wrap.dataset.filterBound = '1';
  }
}

// Tracks which row numbers the user has explicitly DESELECTED (rather
// than which are selected) so a brand-new number that shows up after a
// reload defaults to selected. loadManageTable() rebuilds the whole
// table's HTML from scratch after every Save/Render/etc, so if
// manageRowHtml hardcoded `checked` unconditionally on every row's
// checkbox, deselecting all but one row and then saving would silently
// re-select everything the instant the post-save reload ran, discarding
// the user's actual selection with no way to tell it had happened.
function manageIsDeselected(number) {
  return !!(state.manageDeselected && state.manageDeselected.has(number));
}

function manageAnyDeselected() {
  return !!(state.manageDeselected && state.manageDeselected.size > 0);
}

function setManageRowSelected(number, checked) {
  if (!state.manageDeselected) state.manageDeselected = new Set();
  if (checked) state.manageDeselected.delete(number);
  else state.manageDeselected.add(number);
}

function toggleManageSelectAll(checked) {
  document.querySelectorAll('#manage-table-wrap tbody .mf-select').forEach(cb => { cb.checked = checked; });
  if (!state.manageDeselected) state.manageDeselected = new Set();
  if (checked) {
    state.manageDeselected.clear();
  } else {
    (state.manageRows || []).forEach(r => state.manageDeselected.add(r.number));
  }
}

// Selected AND currently visible -- a filtered-out row's checkbox stays
// checked under the hood (applyManageFilters only toggles tr.style.display,
// see its own code), so without the display check here a hidden row
// would silently get swept into every bulk action even though the human
// can't currently see it's selected. Also naturally excludes unloaded
// rows, since state.manageRows only ever contains what's actually loaded.
function manageSelectedRows() {
  return state.manageRows.filter(r => {
    const tr = document.querySelector(`tr[data-number="${r.number}"]`);
    if (!tr || tr.style.display === 'none') return false;
    const cb = tr.querySelector('.mf-select');
    return cb && cb.checked;
  });
}

function applyManageFilters() {
  const filters = {};
  document.querySelectorAll('#manage-table-wrap .mf-filter').forEach(el => {
    filters[el.dataset.col] = el.value.trim().toLowerCase();
  });
  document.querySelectorAll('#manage-table-wrap tbody tr').forEach(tr => {
    const values = {
      number: tr.dataset.number,
      title: getCellValue(tr, 'title').toLowerCase(),
      premise: getCellValue(tr, 'premise').toLowerCase(),
      positive_prompt: getCellValue(tr, 'positive_prompt').toLowerCase(),
      negative_prompt: getTagsValue(tr, 'negative_prompt').toLowerCase(),
      description: getCellValue(tr, 'description').toLowerCase(),
      tags: getTagsValue(tr, 'tags').toLowerCase(),
      type: rowWorkflow(tr).id.toLowerCase(),
      note: getCellValue(tr, 'note').toLowerCase(),
    };
    const visible = Object.keys(filters).every(col => {
      if (!filters[col]) return true;
      return col === 'type' ? values[col] === filters[col] : (values[col] || '').includes(filters[col]);
    });
    tr.style.display = visible ? '' : 'none';
  });
}

// On a phone each row is a card that shows number and title until it is
// opened (app.css's phone block). Kept outside the rows so a reload after
// a save or a new picture doesn't close the one being worked on.
const manageOpenRows = new Set();
function setManageRowOpen(number, open) {
  if (open) manageOpenRows.add(number); else manageOpenRows.delete(number);
  const tr = document.querySelector(`#manage-table-wrap tr[data-number="${number}"]`);
  if (!tr) return;
  tr.classList.toggle('mf-open', open);
  const btn = tr.querySelector('.mf-row-toggle');
  btn.textContent = open ? 'Close' : 'Open';
  btn.setAttribute('aria-expanded', open);
}
// A tap anywhere on a closed card opens it; without this a tap on the
// title would start editing it. Capture phase, to run before the cell's
// own onclick.
document.addEventListener('click', (ev) => {
  if (!phoneLayout.matches) return;
  const tr = ev.target.closest('#manage-table-wrap tbody tr:not(.mf-open)');
  if (!tr || ev.target.closest('input, button, label')) return;
  ev.stopPropagation();
  setManageRowOpen(Number(tr.dataset.number), true);
}, true);

// How this video's script is laid out. The pill that is on is the format the
// script in the box is in, which is what gets sent to the video model. Another
// pill lays the same words out again (script_formats.py, no AI). With no script
// yet, the pills say how it will be written. data-format: that choice, "" for
// the Creative tab's. data-source: the script this one was made from, so going
// back brings its times back.
const scriptFormatById = id => (state.scriptFormats || []).find(f => f.id === id) || { id, label: '', help: '' };
function scriptFormatOf(text) {        // as script_formats.of_text
  const t = text || '';
  if (/\d{1,3}:\d{2}\s*[-\u2013\u2014]\s*\d{1,3}:\d{2}/.test(t)
      || /^[ \t*#]*(?:\[[^\]\n]{2,40}\][ \t]*:|\[?(?:scene setup|timeline\b[^\n:]{0,30})\]?[ \t*]*:|[-*][ \t]*(?:video|audio)[ \t]*:)/im.test(t)) return 'timeline';
  return /^[ \t*#]*(?:INT|EXT|I\/E)\b[.\/ ]/m.test(t) ? 'screenplay' : 'paragraph';
}
const scriptFormatUsed = (own, text) => (text || '').trim() ? scriptFormatOf(text) : own || state.projectScriptFormat;
// The top of the script's own box (app.css joins the two): its heading, then
// the formats as on Creative. It is a cell of its own because the script's is
// drawn again on every edit.
function scriptFormatCellHtml(row) {
  const own = row.script_format || '', used = scriptFormatUsed(own, row.positive_prompt);
  return `<td class="tp-format" data-format="${esc(own)}" data-source="${esc(row.script_source || '')}">${taleFieldHelpHtml('positive_prompt')}
    <div class="cp-chips cp-chips-wide" role="radiogroup" aria-label="Script format">
      ${(state.scriptFormats || []).map(f => `<label class="cp-chip"><input type="radio" name="tp-format-${row.number}" value="${esc(f.id)}"${f.id === used ? ' checked' : ''} onchange="pickScriptFormat(${row.number}, this.value)"><span>${esc(f.label)}</span></label>`).join('')}
    </div><p class="tp-format-note">${esc(scriptFormatById(used).help)}</p><p class="tp-format-said" role="status"></p></td>`;
}
// The pills follow the script: typing or pasting another layout turns its pill on.
function showScriptFormat(cell) {
  if (cell.dataset.busy) return;
  const used = scriptFormatUsed(cell.dataset.format, getCellValue(cell.closest('tr'), 'positive_prompt'));
  cell.querySelectorAll('input').forEach(p => { p.checked = p.value === used; });
  cell.querySelector('.tp-format-note').textContent = scriptFormatById(used).help;
}
async function pickScriptFormat(number, id) {
  const tr = document.querySelector(`tr[data-number="${number}"]`), cell = tr.querySelector('.tp-format');
  const text = getCellValue(tr, 'positive_prompt'), said = cell.querySelector('.tp-format-said');
  const own = id === state.projectScriptFormat ? '' : id;
  said.textContent = '';
  if (text.trim()) {
    cell.dataset.busy = '1';
    try {
      const r = await api('POST', '/api/manage/switch-format', { project: state.project, text, script_format: id, source: cell.dataset.source });
      if (!tr.isConnected) return;
      if (getCellValue(tr, 'positive_prompt') === text) {
        setCellValue(tr, 'positive_prompt', r.text);
        cell.dataset.source = r.source;
        cell.dataset.format = own;
      }
    } catch (e) { said.textContent = e.message; }
    delete cell.dataset.busy;
  } else cell.dataset.format = own;
  updateManagePrimaryButton();
  updateManageRevertButtons();
}

function manageRowHtml(row) {
  const n = row.number;
  const badges = `${!row.exists ? '<span class="badge">new</span>' : ''}${row.from_concept_list ? '<span class="badge" title="title/premise pre-filled from the master concept list">from list</span>' : ''}${row.rendered ? '<span class="badge">rendered</span>' : ''}${row.uploaded ? '<span class="badge">uploaded</span>' : ''}`;
  return `
    <tr data-number="${n}" class="${manageOpenRows.has(n) ? 'mf-open' : ''}">
      <td><input type="checkbox" class="mf-select" aria-label="Select #${n}" ${manageIsDeselected(n) ? '' : 'checked'}
                  onchange="setManageRowSelected(${n}, this.checked)"></td>
      <td>#${n}<br>${badges}<br>
        <button type="button" class="mf-save-text-btn" data-number="${n}" style="font-size:0.7em;padding:0 0.35em;margin-top:0.2rem;display:none" onclick="saveManageText([${n}])"
                title="Save what you typed in THIS row, exactly as it is. Never calls the AI and never renders.">Save text</button>
        <button type="button" class="mf-revert-btn" data-number="${n}" style="font-size:0.7em;padding:0 0.35em;margin-top:0.2rem;display:${state.manageRowSnapshots && state.manageRowSnapshots[n] ? '' : 'none'}" onclick="reloadManageRow(${n})"
                title="Reload just THIS row from what's actually saved on disk, discarding any unsaved edits to it -- other rows are untouched. Use this to back out of a generate/edit you didn't want, without losing work on other rows.">Revert row</button>
        <button type="button" class="mf-row-toggle" aria-expanded="${manageOpenRows.has(n)}" onclick="setManageRowOpen(${n}, !manageOpenRows.has(${n}))">${manageOpenRows.has(n) ? 'Close' : 'Open'}</button>
      </td>
      ${manageCellHtml('title', row.title)}
      ${manageCellHtml('premise', row.premise)}
      ${state.view === 'tales' && inNewShell() && !row.uploaded ? scriptFormatCellHtml(row) : ''}
      ${manageCellHtml('positive_prompt', row.positive_prompt)}
      ${manageTagsCellHtml('negative_prompt', row.negative_prompt, 'add term...')}
      ${manageCellHtml('description', row.description)}
      ${manageTagsCellHtml('tags', row.tags, 'add tag...')}
      <td><select class="mf-type" aria-label="Workflow" onchange="renderManageRowSlots(${n})">${wfOptionsHtml(workflowList(), row.workflow_id, state.videoSeconds)}</select></td>
      ${manageCellHtml('note', '')}
      <td class="mf-images">${manageSlotsHtml(row, workflowOfRow(row))}</td>
      ${state.view === 'tales' && inNewShell() ? '<td class="tp-group-head">On YouTube</td>' : ''}
    </tr>`;
}

function applyBulkGraphType() {
  const value = document.getElementById('mf-bulk-type').value;
  let applied = 0;
  document.querySelectorAll('#manage-table-wrap tbody tr').forEach(tr => {
    const cb = tr.querySelector('.mf-select');
    if (!cb || !cb.checked) return;
    if (applyFieldToRow(tr, 'type', value)) applied++;
  });
  alert(`Set the workflow to "${wfName(workflowById(value) || { title: value })}" on ${applied} selected row(s). Click the button below (Auto-generate missing content / Render video) to write it.`);
}

// The workflows this project can use, as the server listed them with the
// rows: each says which picture slots it takes (F60).
const workflowList = () => state.workflows || [];
const workflowById = id => workflowList().find(w => w.id === id);
function takeWorkflows(data) {
  state.workflows = data.workflows;
  state.defaultWorkflow = data.default_workflow_id;
  state.videoSeconds = data.duration_s;
  state.projectWorkflowSettings = data.workflow_settings;
  state.scriptFormats = data.script_formats || [];
  state.projectScriptFormat = data.script_format;
  state.drawWith = data.draw_with;
  return data;
}
// A row read again after a save replaces the old one in the list too, or a
// video opened a second time shows its text from before the save.
function keepFreshRow(row) {
  for (const rows of [state.manageRows, state.tales && state.tales.rows]) {
    const i = rows ? rows.findIndex(r => r.number === row.number) : -1;
    if (i >= 0) rows[i] = row;
  }
}
// One the tool no longer has still shows its pictures, by its family.
function workflowOfRow(row, id = row.workflow_id) {
  const type = workflowToType(row.workflow);
  return workflowById(id) || { id, type, workflow: row.workflow, label: '', title: '', weights: [],
    slots: { t2v: [], i2v: ['image'], fml: FML2V_SLOTS }[type] };
}
function rowWorkflow(tr) {
  const number = parseInt(tr.dataset.number, 10);
  const row = (state.manageRows || []).find(r => r.number === number) || { workflow: 'fp8_t2v' };
  return workflowOfRow(row, tr.querySelector('.mf-type').value);
}

// On a Tale's page the pictures sit in a Workflow frame with the menu that
// decides which there are, so the two live in one place. The menu only sets
// the row's own .mf-type select and fires its change, so unsaved-changes,
// Save and Render read it exactly as they do in Manage.
// How each type works, in view under the tabs (v1.13.4, the user: "1
// picture and 3 pictures are missing info about how they work"). Shown as
// text, not a tooltip: the user runs the tool from a phone.
const WORKFLOW_HOW = {
  i2v: 'One key frame guides the video: it starts from this picture. ' +
       "Draw it from its prompt or choose a file. If it's empty, it's drawn when you render.",
  fml: 'Three key frames guide the video: First (F), Middle (M) and Last (L). ' +
       'Weight sets how closely the video matches each picture. ' +
       'Draw F first: M and L are drawn from it. Empty pictures are drawn when you render.',
  two: 'Two key frames guide the video: it starts on First (F) and ends on Last (L). ' +
       'Draw F first: L is drawn from it. Empty pictures are drawn when you render.',
};
// A workflow's Advanced settings (F63), on the Creative tab for the project
// and on a video's page for that video: the ones the server found in the
// workflow (comfy_wiring.controls), each with the value in use. base is what
// holds without a value of its own here.
const WFS_GROUPS = [
  ['memory', 'Memory', 'Unpacks the video a few frames at a time to save GPU memory. It stays one video.'],
  ['lora', 'LoRAs', 'Add-ons to the model. Switch one off, or set how much it counts.'],
  ['model', 'Model', 'What draws the video.'],
  ['look', 'Look', 'How the video is drawn. Change one at a time, so you can see what it does.'],
];
const wfsShort = v => typeof v === 'number' ? String(Math.round(v * 10000) / 10000) : String(v);
const wfsOwn = (wf, kept) => (kept || {})[wf.settings_key] || {};
const wfsBase = (c, project) => (c.key in project ? project[c.key] : c.value);
// Rarely changed: folded under More.
const WFS_RARE = new Set(['audio_cfg', 'shift', 'img_compression', 'crf']);
// What each one does, by the name ComfyUI's steps give it (comfy_wiring.SETTINGS).
const WFS_TIPS = {
  temporal_size: 'How many frames are unpacked at once. Lower needs less GPU memory and takes a little longer.',
  temporal_overlap: 'How many frames one group shares with the next, so they blend. Raise it if brightness or detail jumps every few seconds.',
  tile_size: 'Each frame is unpacked in squares of this many pixels. Lower needs less GPU memory. Too low can show seams.',
  overlap: 'How many pixels neighbouring squares share. Raise it if you see seams.',
  unet_name: 'The file of the model that draws the video. A smaller one needs less GPU memory and can lose detail.',
  ckpt_name: 'The file of the model that draws the video. A smaller one needs less GPU memory and can lose detail.',
  steps: 'How many rounds of drawing the video gets. More takes longer and can add detail. Models called distilled are made for few.',
  cfg: 'How strictly the video follows the script. Too high looks harsh. At 1 the negative prompt does nothing. Models called distilled are made for 1.',
  video_cfg: 'How strictly the picture follows the script. Too high looks harsh. At 1 the negative prompt does nothing. Models called distilled are made for 1.',
  audio_cfg: 'How strictly voices and sounds follow the script. Models called distilled are made for 1.',
  guidance: 'How strictly the video follows the script. Too high looks harsh.',
  sampler_name: 'The method used to draw. Another one changes movement and detail, and not always for the better.',
  scheduler: 'How the steps are divided between rough shapes and fine detail.',
  shift: 'Higher spends more steps on overall shapes and movement, lower on fine detail.',
  img_compression: 'Roughens your pictures a little before they are used. Higher often gives more movement and follows the picture less.',
  crf: 'How much the finished file is compressed. Lower looks better and makes a bigger file.',
  strength: 'How closely the video keeps to your picture. Higher is closer, lower leaves more room to move.',
  guide: 'The video is drawn small first, then redrawn larger. On, the redraw follows this picture too, so small things keep their shape. It uses the same weight and moment.',
  lora: "A small add-on file that changes how the model draws. The slider sets how much it counts. The workflow doesn't say what each one does; look up its name to find out.",
};
const wfsQ = (id, label) => `<button type="button" class="cp-q wfs-q" data-wfs-q aria-expanded="false" aria-controls="${id}-tip" aria-label="What ${esc(label)} does"><span aria-hidden="true">?</span></button>`;
const wfsTip = (id, text) => `<p class="cp-tip wfs-tip" id="${id}-tip" hidden>${esc(text)}</p>`;
document.addEventListener('click', ev => {
  const q = ev.target.closest('[data-wfs-q]');
  if (!q) return;
  const tip = document.getElementById(q.getAttribute('aria-controls'));
  tip.hidden = !tip.hidden;
  q.setAttribute('aria-expanded', String(!tip.hidden));
});
// Every ? opens its text over the page (the popover layer), so nothing moves.
// The views only show and hide it; where it goes is decided here.
const tipQ = () => [...document.querySelectorAll('.cp-q[aria-expanded="true"]')];
const tipOf = q => document.getElementById(q.getAttribute('aria-controls'));
function tipClose(q) {
  const tip = tipOf(q);
  q.setAttribute('aria-expanded', 'false');
  if (tip) tip.hidden = true;
}
function tipPlace(q) {
  const tip = tipOf(q), at = q.getBoundingClientRect(), gap = 8;
  if (!tip || !at.width || at.bottom < 0 || at.top > innerHeight) { tipClose(q); return; }
  if (tip.showPopover) {
    tip.setAttribute('popover', 'manual');
    if (!tip.matches(':popover-open')) tip.showPopover();
  }
  const { width, height } = tip.getBoundingClientRect(), below = at.bottom + gap;
  tip.style.left = `${Math.max(12, Math.min(at.left + at.width / 2 - 28, document.documentElement.clientWidth - width - 12))}px`;
  tip.style.top = `${below + height > innerHeight - gap && at.top - gap - height > 0 ? at.top - gap - height : below}px`;
}
// Watched, not placed on the click: Settings keeps its clicks to itself.
new MutationObserver(changes => {
  const on = changes.map(c => c.target).filter(q => q.matches('.cp-q[aria-expanded="true"]')).pop();
  if (on) tipQ().forEach(q => (q === on ? tipPlace(q) : tipClose(q)));
}).observe(document.documentElement, { subtree: true, attributeFilter: ['aria-expanded'] });
window.addEventListener('click', ev => {
  if (!ev.target.closest('.cp-q, .cp-tip')) tipQ().forEach(tipClose);      // a tip can hold a link
}, true);
window.addEventListener('scroll', () => tipQ().forEach(tipPlace), { capture: true, passive: true });
window.addEventListener('resize', () => tipQ().forEach(tipPlace));
document.addEventListener('keydown', ev => {
  const q = ev.key === 'Escape' && document.activeElement.closest('[data-wfs-q][aria-expanded="true"]');
  if (q) { ev.stopPropagation(); tipClose(q); }
}, true);
// ComfyUI's step has the same four, in another order.
const WFS_MEMORY = ['temporal_size', 'temporal_overlap', 'tile_size', 'overlap'];
const wfsPlain = c => c.label.replace(/ \d+$/, '');
const WFS_UNDO = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>';

function wfSettingsHtml(wf, own, project, id, moreOpen) {
  const all = (wf.controls || []).map((c, i) => {
    const base = wfsBase(c, project || {}), value = c.key in own ? own[c.key] : base;
    return { ...c, id: `${id}-${i}`, base, now: value, changed: value !== base };
  });
  const back = c => c.changed
    ? `<button type="button" class="wfs-back" data-wfs-back="${esc(c.key)}" title="${project ? "Use the project's" : 'Use the default'}: ${esc(wfsShort(c.base))}" aria-label="${esc(c.label)}: back to ${esc(wfsShort(c.base))}">${WFS_UNDO}<span>${esc(wfsShort(c.base))}</span></button>` : '';
  const input = (c, label) => {
    const attrs = `id="${c.id}" data-wfs="${esc(c.key)}" class="wfs-in${c.changed ? ' is-changed' : ''}"${label ? ` aria-label="${esc(c.label)}"` : ''}`;
    if (c.choices) return `<select ${attrs} title="${esc(c.now)}">${c.choices.map(v => `<option value="${esc(v)}"${v === c.now ? ' selected' : ''}>${esc(v)}</option>`).join('')}</select>`;
    const step = c.step && !(c.whole && c.step > 1) ? c.step : c.whole ? 1 : 0.05;
    return `<input type="number" inputmode="decimal" ${attrs} value="${esc(wfsShort(c.now))}" step="${step}"${c.min !== undefined ? ` min="${c.min}"` : ''}${c.max !== undefined ? ` max="${c.max}"` : ''}>`;
  };
  const about = list => list[0].name === 'guide' ? WFS_TIPS.guide : `${WFS_TIPS[list[0].name] || ''} In ComfyUI: ${list[0].key.split('|')[1]}, set to ${list.map(c => wfsShort(c.value)).join(' and ')} in the workflow.`;
  const field = c => `<div class="wfs-field${c.group === 'model' || c.name === 'guide' ? ' is-full' : ''}"><div class="wfs-name"><label for="${c.id}">${esc(c.label)}</label>${back(c)}${wfsQ(c.id, c.label)}</div>${input(c)}${wfsTip(c.id, about([c]))}</div>`;
  // A LoRA: a switch, its file's name, and how strong it is.
  const lora = c => `<div class="wfs-lora${c.now === 0 ? ' is-off' : ''}">
      <div class="wfs-name"><input type="checkbox" role="switch" class="wfs-switch" id="${c.id}-on" data-wfs-switch="${esc(c.key)}"${c.now === 0 ? '' : ' checked'}><label for="${c.id}-on">${esc(c.label)}</label>${back(c)}</div>
      <div class="wfs-slide"><input type="range" data-wfs="${esc(c.key)}" id="${c.id}" min="${Math.min(0, c.min)}" max="${c.max}" step="0.05" value="${c.now}" aria-label="${esc(c.label)} strength"><output>${c.now === 0 ? 'Off' : Number(c.now).toFixed(2)}</output></div></div>`;
  // Two passes side by side: the same setting of each on one line.
  const look = list => {
    const names = [...new Set(list.map(wfsPlain))];
    const of = n => list.filter(c => wfsPlain(c) === n);
    if (!names.some(n => of(n).length === 2) || names.some(n => of(n).length > 2)) return `<div class="wfs-fields">${list.map(field).join('')}</div>`;
    return `<p class="wfs-help">This workflow draws in two passes, one after the other.</p><div class="wfs-passes"><span></span><span class="wfs-pass">Pass 1</span><span class="wfs-pass">Pass 2</span>${names.map(n =>
      `<div class="wfs-line"><span>${esc(n)}</span>${wfsQ(of(n)[0].id, n)}</div>${of(n).map(c => `<div class="wfs-cell${of(n).length === 1 ? ' is-both' : ''}">${input(c, true)}${back(c)}</div>`).join('')}${wfsTip(of(n)[0].id, about(of(n)))}`).join('')}</div>`;
  };
  const main = all.filter(c => !WFS_RARE.has(c.name)), rare = all.filter(c => WFS_RARE.has(c.name));
  const rareChanged = rare.filter(c => c.changed).length;
  return WFS_GROUPS.map(([key, name, help]) => {
    const list = main.filter(c => c.group === key).sort((a, b) => WFS_MEMORY.indexOf(a.name) - WFS_MEMORY.indexOf(b.name));
    if (!list.length) return '';
    const body = key === 'lora' ? list.map(lora).join('') : key === 'look' ? look(list.filter(c => c.name !== 'guide')) + list.filter(c => c.name === 'guide').map(field).join('') : `<div class="wfs-fields">${list.map(field).join('')}</div>`;
    return `<section class="wfs-group" aria-label="${name}"><h4>${name}${key === 'lora' ? wfsQ(`${id}-lora`, 'a LoRA') : ''}</h4>${key === 'lora' ? wfsTip(`${id}-lora`, WFS_TIPS.lora) : ''}${help ? `<p class="wfs-help">${help}</p>` : ''}${body}</section>`;
  }).join('') + (rare.length ? `<details class="wfs-more"${moreOpen || rareChanged ? ' open' : ''}><summary>More${rareChanged ? ` · ${rareChanged} changed` : ''}${CP_CHEVRON}</summary>
    <div class="wfs-fields">${rare.map(field).join('')}</div></details>` : '');
}
document.addEventListener('input', ev => {
  if (!ev.target.matches('.wfs-slide input')) return;
  const v = Number(ev.target.value);
  ev.target.nextElementSibling.textContent = v === 0 ? 'Off' : v.toFixed(2);
});
// Switched on again, a LoRA gets the strength it has without a change here.
function wfsSwitched(wf, el, project = {}) {
  const c = wf.controls.find(x => x.key === el.dataset.wfsSwitch), base = wfsBase(c, project);
  return el.checked ? (base === 0 ? c.value || 1 : undefined) : base === 0 ? undefined : 0;
}
// What was typed, or undefined when it says no more than what holds anyway.
function wfsTyped(wf, el, project = {}) {
  const c = wf.controls.find(x => x.key === el.dataset.wfs);
  const value = c.choices ? el.value : el.value.trim() === '' ? wfsBase(c, project) : Number(el.value);
  return value === wfsBase(c, project) ? undefined : value;
}
function wfsDetailsHtml(inner, wf, own, project, cls, open) {
  const changed = (wf.controls || []).filter(c => c.key in own && own[c.key] !== wfsBase(c, project || {}));
  const said = changed.map(c => `${c.label} ${c.group === 'lora' && own[c.key] === 0 ? 'off' : wfsShort(own[c.key])}`).join(', ');
  return `<details class="wfs ${cls}"${open ? ' open' : ''}><summary><span class="wfs-title"><b>Advanced</b>
    <span class="wfs-said">${changed.length ? esc(said) : project ? "Same as the project" : 'Defaults'}</span></span>
    ${changed.length ? `<span class="wfs-count">${changed.length} changed</span>` : ''}${CP_CHEVRON}</summary>
    <div class="wfs-body">${inner}</div></details>`;
}
function videoSettingsHtml(row, wf, moreOpen) {
  if (row.uploaded || !(row.positive_prompt || '').trim() || !(wf.controls || []).length) return '';
  const own = wfsOwn(wf, row.workflow_settings), project = wfsOwn(wf, state.projectWorkflowSettings);
  return wfsDetailsHtml(`<p class="wfs-help">For this video only. Saved as you change it, used by the next render.</p>
    <p class="wfs-error" role="alert" hidden></p>${wfSettingsHtml(wf, own, project, `wfs-${row.number}`, moreOpen)}`,
    wf, own, project, 'wfs-video', (state.wfsOpen || {})[row.number]);
}
async function saveVideoSetting(el, key, value) {
  const box = el.closest('.wfs-video'), tr = el.closest('tr'), number = parseInt(tr.dataset.number, 10);
  const row = (state.manageRows || []).find(r => r.number === number), wf = rowWorkflow(tr);
  const said = box.querySelector('.wfs-error');
  try {
    const { values } = await api('POST', '/api/manage/workflow-settings', { project: state.project, number, workflow_id: wf.id,
      values: { [key]: value === undefined ? null : value } });
    row.workflow_settings = { ...row.workflow_settings, [wf.settings_key]: values };
  } catch (e) {
    said.textContent = e.message;
    said.hidden = false;
    return;
  }
  // Only the list is drawn again: a prompt being typed beside it stays.
  if (!box.isConnected) return;
  const focus = document.activeElement && document.activeElement.id;
  box.outerHTML = videoSettingsHtml(row, wf, !!box.querySelector('.wfs-more[open]'));
  const again = focus && document.getElementById(focus);
  if (again) again.focus();
}

function manageSlotsHtml(row, wf) {
  const type = wf.type, how = type === 'fml' && wf.slots.length === 2 ? 'two' : type;
  if (!(state.view === 'tales' && inNewShell())) return manageSlotsInnerHtml(row, wf);
  const locked = !!row.uploaded;   // changing an uploaded Tale's type does nothing
  const own = !locked && wf.id !== state.defaultWorkflow;
  const tabs = `<div class="mf-wf-choice"><select class="mf-wf-pick" aria-label="Workflow"${locked ? ' disabled' : ''}>${wfOptionsHtml(workflowList(), wf.id, state.videoSeconds)}</select>
    ${own ? '<p class="mf-wf-none muted">This video only. <button type="button" class="mf-wf-reset" data-wf-reset>Use the default</button></p>' : ''}</div>`;
  const body = type === 't2v'
    ? '<p class="mf-wf-none muted">No pictures: the video is made from the script alone.</p>'
    : `<p class="mf-wf-none mf-wf-how muted">${WORKFLOW_HOW[how]}</p><div class="mf-wf-body mf-wf-${type}${how === 'two' ? ' mf-wf-two' : ''}">${manageSlotsInnerHtml(row, wf)}</div>`;
  return taleFieldHelpHtml('workflow') + tabs + (locked ? '<p class="mf-wf-none muted">Uploaded: the workflow is fixed.</p>' : '') + body + videoSettingsHtml(row, wf);
}

// Draw with: another service for the pictures drawn from here, until they are
// drawn. Only where there is a choice; what is set in Settings stays.
function drawWithHtml(number) {
  const d = state.drawWith || {}, pick = drawWithOf(number);
  if (!(d.choices || []).includes('gemini')) return '';
  return `<label class="mf-draw-with"><span>Draw with</span><select onchange="state.drawPick = { number: ${number}, by: this.value }; paintComfyWork()">
    ${d.choices.map(c => `<option value="${c}"${c === pick ? ' selected' : ''}>${c === 'gemini' ? 'Gemini (billed)' : 'ComfyUI'}${c === d.default ? ', the default' : ''}</option>`).join('')}</select></label>`;
}
// ComfyUI makes one thing at a time, for every video and project. While it is
// on something, each video's pictures say what, and drawing there is off.
let comfyWork = null;
const comfyWorkText = w => `${w.kind === 'video' ? 'rendering the video' : 'drawing a picture'} for #${w.number}${w.project === state.project ? '' : ` in ${w.project}`}`;
// The videos waiting behind it, numbers in a row as a range.
function comfyWaitingText() {
  const at = new Map();
  for (const w of (comfyWork || {}).waiting || []) at.set(w.project, (at.get(w.project) || []).concat(w.number));
  const list = [...at].map(([p, ns]) => `#${fmtRanges([...new Set(ns)].sort((a, b) => a - b))}${p === state.project ? '' : ` in ${p}`}`).join(', ');
  return list ? `Waiting: ${list}. ` : '';
}
function comfyWorkHtml() {
  setTimeout(paintComfyWork);
  return '<p class="mf-comfy-work" role="status" hidden></p>';
}
function paintComfyWork() {
  const w = comfyWork;
  document.querySelectorAll('.mf-comfy-work').forEach(note => {
    const tr = note.closest('tr[data-number]');
    if (!tr) return;
    const btn = note.parentElement.querySelector('.mf-generate-ticked-btn, .mf-generate-keyframe-btn');
    const on = !!w && drawWithOf(Number(tr.dataset.number)) !== 'gemini' && !(btn && btn.disabled && !btn.dataset.comfyOff);
    const text = on ? `ComfyUI is ${comfyWorkText(w)}. ${comfyWaitingText()}You can draw here when ${w.waiting.length ? "they're all" : "it's"} done.` : '';
    if (note.textContent !== text) note.textContent = text;
    note.hidden = !on;
    if (!btn) return;
    // Writing a prompt doesn't need ComfyUI, so that alone stays possible.
    const writes = tr.querySelector('.mf-write-tick:checked') && !tr.querySelector('.mf-gen-tick:checked') && btn.matches('.mf-generate-ticked-btn');
    if (on && !writes) { btn.disabled = true; btn.dataset.comfyOff = '1'; }
    else if (btn.dataset.comfyOff) { btn.disabled = false; delete btn.dataset.comfyOff; }
  });
  // A video has its own bar already (render-bar).
  if (w && w.kind === 'picture') {
    showJobBar({ id: 'draw-bar', state: 'running', title: `Drawing a picture for #${w.number}`, about: w.title,
      goTo: { project: w.project, number: w.number }, detail: `${comfyWaitingText()}You can leave this page.` });
  } else document.getElementById('draw-bar')?.remove();
}
document.addEventListener('change', ev => { if (ev.target.matches('.mf-gen-tick, .mf-write-tick')) paintComfyWork(); });

function drawWithOf(number) {
  const pick = state.drawPick, d = state.drawWith || {};
  return pick && pick.number === number && (d.choices || []).includes(pick.by) ? pick.by : d.default || 'local';
}

function manageSlotsInnerHtml(row, wf) {
  const type = wf.type;
  if (type === 't2v') return '<span class="muted">n/a</span>';
  // One picture per slot, and it is the one the next render uses
  // (2026-12-18, the human's rule): choosing or generating a picture
  // replaces it, so there is no separate "Current"/"New" pair to show --
  // see ds.replace_slot_image / resolve_slot_image_lenient.
  // Remove all pictures was here until v1.13.14: each picture has its own
  // remove button, and the user found it took more room than it saved.
  if (type === 'i2v') {
    return manageSlotHtml(row.number, 'i2v', 'image', row.image_status.single, row.i2v_prompt,
      'i2v_generate_image_prompt', undefined, (row.pictures || {}).image, wf);
  }
  // 2026-08-12: per-slot now, not row.image_status.triple -- that flag
  // is deliberately all-or-nothing (render-readiness), which used to
  // hide even a genuinely-existing 'middle'/'last' image the instant
  // 'first' got deleted, with no way to see or reuse them. slot_has_image
  // shows whatever's actually in each slot independently.
  const slotHas = row.slot_has_image || {};
  const guideStrengths = row.guide_strengths || {};
  // One "Generate now" below all three pictures, for whichever of F/M/L
  // are ticked under their pictures -- see generateTickedKeyframes.
  const generateBtn = `${drawWithHtml(row.number)}${comfyWorkHtml()}<button type="button" class="text-xs w-full mt-3 mf-generate-ticked-btn"
       onclick="generateTickedKeyframes(${row.number})"
       title="Writes the prompts and draws the frames you switched on, F first. Asks before it starts.">
       Generate now
     </button>`;
  return wf.slots.map(slot =>
    manageSlotHtml(row.number, 'fml2v', slot, !!slotHas[slot], row.fml_prompts[slot], slot,
      guideStrengths[slot], (row.pictures || {})[slot], wf)).join('') + generateBtn;
}

const FML2V_SLOTS = ['first', 'middle', 'last'];
const SLOT_LETTER = { first: 'F', middle: 'M', last: 'L' };
const SLOT_NAME = { image: 'picture', first: 'first picture (F)', middle: 'middle picture (M)', last: 'last picture (L)' };

// Who made a picture ("" for one from before that was recorded).
function pictureBy(info) {
  return { gemini: 'Drawn by Gemini', local: 'Drawn by ComfyUI', file: 'Your file' }[(info || {}).by] || '';
}

// picture: { info: what is recorded about the slot's picture, service: who
// draws the next one, earlier: how many are kept } -- see ds.get_manage_row.
// "Reference image", a tick under each picture (the user, 22 December):
// "if it is selected then all generations use that for the base, only one
// can be selected at a time, if none selected it uses either F or last
// render as available." Kept per Tale while the page is open, so drawing a
// frame doesn't clear it; only a frame with a picture can be the reference.
function refSlotOf(number, row) {
  const slot = (state.refSlot || {})[number];
  return slot && slotHasPicture(row, slot) ? slot : null;
}
function setRefSlot(number, slot, on) {
  state.refSlot = state.refSlot || {};
  state.refSlot[number] = on ? slot : null;
  document.querySelectorAll(`tr[data-number="${number}"] .mf-ref-tick`).forEach(el => {
    el.checked = on && el.dataset.slot === slot;
  });
}
// What Generate now draws a frame from (ds.keyframe_base_path): the ticked
// reference, else F for M and L, else the frame's own picture or its words.
function slotBaseFor(number, row, slot) {
  const ref = refSlotOf(number, row);
  if (ref) return ref === slot ? 'own' : ref;
  if (slot === 'first' || slot === 'image') return slotHasPicture(row, slot) ? 'own' : 'prompt';
  return 'first';
}

// Small line icons for a frame's corner buttons and its chips.
const MF_ICON = {
  history: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l3 2"/>',
  trash: '<path d="M4 7h16"/><path d="M10 11v6M14 11v6"/><path d="M6 7l1 13h10l1-13"/><path d="M9 7V4h6v3"/>',
  left: '<path d="m15 6-6 6 6 6"/>',
  right: '<path d="m9 6 6 6-6 6"/>',
  draw: '<path d="M12 3l1.8 4.7 4.7 1.8-4.7 1.8L12 16l-1.8-4.7-4.7-1.8 4.7-1.8z"/><path d="M19 15l.8 2.2 2.2.8-2.2.8L19 21l-.8-2.2-2.2-.8 2.2-.8z"/>',
  write: '<path d="M4 20h4L19 9l-4-4L4 16z"/><path d="m13.5 6.5 4 4"/>',
  pin: '<path d="M9 4h6l-1 5 3 3v2H7v-2l3-3z"/><path d="M12 14v6"/>',
  upload: '<path d="M12 16V4"/><path d="m7 9 5-5 5 5"/><path d="M5 20h14"/>',
};
const mfIcon = (key, size = 16) => `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${MF_ICON[key]}</svg>`;
const REF_NOTE = 'All new images will be generated from this reference.';
const fmtWeight = v => (v === '' || v === undefined || v === null) ? '' : String(Math.round(Number(v) * 100) / 100);

// On a phone the three pictures sit in one row and only one frame's
// settings show below them (v1.13.13, the user's mock-up choice): which
// one is kept per Tale while the page is open. F until another is tapped.
function selectedSlotOf(number) { return (state.selSlot || {})[number] || 'first'; }
function selectSlot(number, slot) {
  state.selSlot = state.selSlot || {};
  state.selSlot[number] = slot;
  document.querySelectorAll(`tr[data-number="${number}"] .mf-slot`).forEach(el => {
    el.classList.toggle('mf-sel', el.dataset.slot === slot);
  });
}
// A tap on a picture: on a phone it first shows that frame's settings;
// otherwise (or once shown) it opens the picture large.
function slotPictureClick(number, slot, el) {
  const slotEl = el.closest('.mf-slot');
  if (getComputedStyle(slotEl).display === 'contents' && !slotEl.classList.contains('mf-sel')) {
    selectSlot(number, slot);
    return;
  }
  const img = el.querySelector('img');
  if (img) enlargeSlotImage(img.src);
}

// One frame (v1.13.13, the user: "instead of use as. we could have an
// arrow on the image ... Previous image button could also appear on the
// image as an icon ... the X to delete could be an X or trash can top
// right of each image"). The picture carries its own buttons: previous
// images top left, remove top right, and arrows at the bottom corners
// that swap it with the frame beside it (rename_slot_image, which never
// overwrites). Under it: Draw, Write prompt and Reference as chips (still
// checkboxes, so Generate now reads them as before), the prompt, the
// weight as a slider and Choose a file.
function manageSlotHtml(number, workflow, slot, hasImage, promptValue, promptField, guideStrength, picture = {}, wf = { slots: [], weights: [] }) {
  const fml = workflow === 'fml2v';
  const row = (state.manageRows || []).find(r => r.number === number);
  const info = picture.info || {};
  // info.note: a picture the checks had doubts about, but the best there was.
  const doubt = info.note ? ` <button type="button" class="badge badge-warn" title="${esc(info.note)}">look closely</button>` : '';
  const name = fml ? `${{ first: 'First', middle: 'Middle', last: 'Last' }[slot]} (${SLOT_LETTER[slot]})` : 'Picture';
  const by = hasImage ? pictureBy(info) : '';
  const corner = (cls, icon, label, title, onclick, extra = '') =>
    `<button type="button" class="mf-pic-btn ${cls}" aria-label="${label}" title="${title}"
       onclick="event.stopPropagation(); ${onclick}">${mfIcon(icon)}${extra}</button>`;
  const at = wf.slots.indexOf(slot);
  const swap = dir => {
    const to = wf.slots[at + dir];
    return fml && hasImage && to
      ? corner(dir < 0 ? 'mf-pic-left' : 'mf-pic-right', dir < 0 ? 'left' : 'right', `Swap with ${SLOT_LETTER[to]}`,
          `Swaps this picture with ${SLOT_LETTER[to]}, previous images too`,
          `renameSlotImage(${number}, '${workflow}', '${slot}', '${to}')`)
      : '';
  };
  const history = picture.earlier
    ? corner('mf-pic-hist', 'history', `Previous images, ${picture.earlier}`, 'The pictures this frame had before',
        `openEarlierPictures(${number}, '${slot}')`, `<span>${picture.earlier}</span>`)
    : '';
  const remove = hasImage
    ? corner('mf-pic-del', 'trash', 'Remove this picture',
        'Takes this picture out. The next render draws a new one; this one is kept as a previous image.',
        `deleteSlotImage(${number}, '${slot}')`)
    : '';
  const status = row && taleStage(row) === 'ready' ? 'No picture kept' : (promptValue || '').trim()
    ? `The next render draws it with ${picture.service === 'gemini' ? 'Gemini (billed)' : 'ComfyUI'}`
    : 'No picture yet';
  // The marks and the Reference tag show what is switched on without
  // opening each frame (on a phone only one frame's chips are in view).
  const marks = fml
    ? `<span class="mf-pic-marks" aria-hidden="true"><i class="mf-mark-draw">${mfIcon('draw', 12)}</i><i class="mf-mark-write">${mfIcon('write', 12)}</i></span>
       <span class="mf-pic-ref" aria-hidden="true"><span class="mf-pic-ref-short">Reference</span><span class="mf-pic-ref-long">${REF_NOTE}</span></span>`
    : '';
  const pic = `<div class="mf-pic${hasImage ? '' : ' mf-pic-empty'}" onclick="slotPictureClick(${number}, '${slot}', this)">
      ${hasImage
        ? `<img src="${slotPicture(row, number, workflow, slot)}" alt="${SLOT_NAME[slot]}">`
        : `<span class="mf-pic-status">${status}</span>`}
      ${history}${remove}${swap(-1)}${swap(1)}${marks}
    </div>`;
  const chip = (cls, icon, label, title, attrs = '') =>
    `<label class="mf-chip" title="${title}"><input type="checkbox" class="${cls}" data-slot="${slot}"${attrs}>${mfIcon(icon, 15)}<span>${label}</span></label>`;
  // "Reference image" (the user, 22 December): "if it is selected then all
  // generations use that for the base, only one can be selected at a
  // time" -- see setRefSlot. Only a frame with a picture can be it.
  const isRef = hasImage && fml && refSlotOf(number, row) === slot;
  const writeChip = chip('mf-write-tick', 'write', 'Write prompt', 'AI writes this prompt from the script first');
  const chips = fml
    ? chip('mf-gen-tick', 'draw', 'Draw', 'Draws this frame when you press Generate now') + writeChip +
      (hasImage ? chip('mf-ref-tick', 'pin', 'Reference', REF_NOTE,
        `${isRef ? ' checked' : ''} onchange="setRefSlot(${number}, '${slot}', this.checked)"`) : '')
    : writeChip;
  // Said in words while it is on, not only in the tooltip: a phone has no
  // hover, and a first-time user can't guess what Reference does. Side
  // by side the sentence is on the picture itself, so it takes no room
  // (the user, 22 December: "maybe the text could appear on the image
  // itself"); on a phone the pictures are thumbnails, so they say just
  // Reference and this line is in the frame's settings below them.
  const refNote = fml ? `<p class="mf-ref-note">${REF_NOTE}</p>` : '';
  // The prompt box always exists, even with a picture: Write prompt fills
  // it, and a render reads it. Two lines until it is tapped.
  const prompt = `<textarea class="mf-slot-prompt" data-field="${promptField}" rows="2" aria-label="${name} prompt"
       placeholder="What this frame shows">${esc(promptValue)}</textarea>`;
  // Weight (2026-08-12): how strongly this frame anchors the video's
  // motion. Middle tends to need less than F and L, or the video
  // "freezes" on that pose. get_manage_row falls back to the workflow's
  // own defaults, so there is always a real value to move.
  const weight = wf.weights.includes(slot)
    ? `<label class="mf-weight" title="How closely the video matches this picture, 0 to 1"><span>Weight</span>
         <input type="range" min="0" max="1" step="0.05" value="${guideStrength}"
                aria-label="Weight: how closely the video matches this picture, 0 to 1"
                oninput="this.nextElementSibling.textContent = fmtWeight(this.value)"
                onchange="saveGuideStrength(${number}, '${slot}', this.value)"><output>${fmtWeight(guideStrength)}</output>
       </label>`
    : '';
  const file = `<label class="mf-file-btn" title="Choose a picture for this frame. It replaces the one in use, which is kept as a previous image.">
       <input type="file" accept="image/*" onchange="uploadSlotImage(${number}, '${slot}', this)">${mfIcon('upload', 15)}<span>Choose a file</span>
     </label>`;
  const copies = fml ? wf.slots.filter(s => s !== slot && slotHasPicture(row, s)).map(s =>
    `<button type="button" class="mf-copy-btn" title="Puts the picture of ${SLOT_LETTER[s]} here too. The one it replaces is kept as a previous image."
       onclick="copySlotImage(${number}, '${s}', '${slot}')">Copy ${SLOT_LETTER[s]}</button>`).join('') : '';
  // i2v has one frame, so it keeps its own button; fml2v frames are drawn
  // by the one Generate now under all three (generateTickedKeyframes).
  const generateNew = fml ? '' : `${comfyWorkHtml()}<button type="button" class="mf-generate-keyframe-btn"
       onclick="generateSlotKeyframeImage(${number}, '${slot}', '${workflowToType(workflow)}')"
       title="Draws a new picture from the prompt now. It replaces this one, which is kept as a previous image.">
       Generate new
     </button>`;
  const shown = selectedSlotOf(number);
  const sel = fml && (wf.slots.includes(shown) ? shown : 'first') === slot;
  return `
    <div class="mf-slot${sel ? ' mf-sel' : ''}" data-slot="${slot}">
      <div class="mf-frame-name"><span>${name}</span><span class="mf-by">${by}${doubt}</span></div>
      ${pic}
      <div class="mf-ctl">
        ${fml ? `<div class="mf-ctl-head"><b>${name}</b><span>${by}${doubt}</span></div>` : ''}
        <div class="mf-chips">${chips}</div>
        ${refNote}
        ${prompt}
        ${weight}
        ${fml ? '' : drawWithHtml(number)}
        <div class="mf-ctl-row">${file}${copies}${generateNew}</div>
      </div>
    </div>`;
}

async function saveGuideStrength(number, slot, value) {
  const strengths = {};
  strengths[slot] = parseFloat(value);
  try {
    await api('POST', '/api/manage/guide-strengths', { project: state.project, number, strengths });
  } catch (e) {
    alert('Failed to save weight: ' + e.message);
  }
}

function enlargeSlotImage(src) {
  const overlay = document.createElement('div');
  overlay.className = 'img-zoom-overlay';
  const img = document.createElement('img');
  img.src = src;
  overlay.appendChild(img);
  overlay.onclick = () => overlay.remove();
  document.addEventListener('keydown', function onEsc(e) {
    if (e.key === 'Escape') { overlay.remove(); document.removeEventListener('keydown', onEsc); }
  });
  document.body.appendChild(overlay);
}

// Takes a picture out of its slot, so the next render draws a new one. The
// picture is kept as a previous image (ds.delete_slot_image), and text typed but not
// saved yet stays in the form (renderManageRowSlots).
async function deleteSlotImage(number, slot) {
  if (!await confirmModal(`Remove the ${SLOT_NAME[slot]} of #${number}? The next render draws a new one. ` +
    `This one is kept as a previous image.`, 'Remove')) return;
  await removeSlotImages([{ number, slot }]);
}

async function removeSlotImages(items) {
  for (const { number, slot } of items) {
    try {
      await api('POST', '/api/manage/delete-image', { project: state.project, number, slot });
    } catch (e) { alert(`#${number}, ${SLOT_NAME[slot]}: ${e.message}`); }
  }
  for (const number of new Set(items.map(it => it.number))) {
    try { await refreshManageRow(number); } catch (e) { alert(e.message); }
  }
}

// The pictures a slot had before (ds.keep_earlier_picture), each shown next
// to the one in use: which is better is a question for the eye. Use and
// Delete sit under the previous picture and say so (the user, 22 December:
// "this menu is a little confusing, which will it delete?"). One that is
// put back changes places with the one in use, so nothing is lost by trying.
async function openEarlierPictures(number, slot) {
  const overlay = document.createElement('div');
  overlay.className = 'mf-confirm-overlay';
  const close = () => overlay.remove();
  overlay.onclick = (ev) => { if (ev.target === overlay) close(); };
  let pictures = [], chosen = 0;
  const post = async (path, id) => {
    try {
      await api('POST', path, { project: state.project, number, slot, id });
      await refreshManageRow(number);
      return true;
    } catch (e) { alert(e.message); return false; }
  };
  const caption = (title, info) => `<figcaption><strong>${title}</strong>
    <span>${[pictureBy(info), info.at ? fmtWhen(info.at) : ''].filter(Boolean).join(', ') || 'From before this was recorded'}</span>
    ${info.note ? `<span>${esc(info.note)}</span>` : ''}</figcaption>`;
  const address = p => `/earlier-picture/${encodeURIComponent(state.project)}/${number}/${slot}/${encodeURIComponent(p.id)}`;
  const draw = () => {
    const row = state.manageRows.find(r => r.number === number);
    const inUse = slotHasPicture(row, slot);
    const p = pictures[chosen];
    const strip = overlay.querySelector('.mf-earlier-strip');
    const scrolled = strip ? strip.scrollLeft : 0;
    overlay.innerHTML = `
      <div class="card mf-confirm-card mf-earlier" role="dialog" aria-label="Previous images">
        <h3>#${number}: ${SLOT_NAME[slot]}</h3>
        <div class="mf-compare">
          <figure>${inUse
            ? `<img src="/slot-image/${encodeURIComponent(state.project)}/${number}/${slot === 'image' ? 'i2v' : 'fml2v'}/${slot}?t=${Date.now()}" alt="The picture in use">
               ${caption('In use', ((row.pictures || {})[slot] || {}).info || {})}`
            : '<div class="mf-no-picture muted">No picture in use</div>'}</figure>
          <figure><img src="${address(p)}" alt="The previous image">
            ${caption(pictures.length > 1 ? `Previous, ${chosen + 1} of ${pictures.length}` : 'Previous', p)}
            ${p.prompt ? `<details><summary>The words it was drawn from</summary><p class="mf-confirm-message">${esc(p.prompt)}</p></details>` : ''}
            <div class="mf-earlier-actions">
              <button type="button" id="earlier-use" class="btn-primary" aria-label="Use the previous picture">Use</button>
              <button type="button" id="earlier-delete" aria-label="Delete the previous picture">Delete</button>
            </div></figure>
        </div>
        ${pictures.length > 1 ? `<div class="mf-earlier-strip">${pictures.map((q, i) =>
          `<button type="button" aria-pressed="${i === chosen}" aria-label="Previous image ${i + 1}"><img src="${address(q)}" alt=""></button>`).join('')}</div>` : ''}
        <div class="mt-5 row row-end">
          <button type="button" id="earlier-close">Close</button>
        </div>
      </div>`;
    overlay.querySelectorAll('.mf-earlier-strip button').forEach((b, i) => { b.onclick = () => { chosen = i; draw(); }; });
    if (scrolled) overlay.querySelector('.mf-earlier-strip').scrollLeft = scrolled;
    overlay.querySelector('#earlier-close').onclick = close;
    overlay.querySelector('#earlier-use').onclick = async () => {
      if (!await post('/api/manage/use-earlier-picture', p.id)) return;
      close();
      const results = document.getElementById('manage-results');
      if (results) results.innerHTML = `<pre>#${number}: the previous ${esc(SLOT_NAME[slot])} is back, and the next render uses it.${inUse ? ' The one it replaced is kept as a previous image.' : ''}</pre>`;
    };
    overlay.querySelector('#earlier-delete').onclick = async () => {
      if (!await confirmModal('Delete this previous image for good?', 'Delete')) return;
      if (await post('/api/manage/delete-earlier-picture', p.id)) await load();
    };
  };
  const load = async () => {
    try {
      pictures = (await api('GET', `/api/manage/earlier-pictures?project=${encodeURIComponent(state.project)}&number=${number}&slot=${slot}`)).pictures;
    } catch (e) { alert(e.message); close(); return; }
    if (!pictures.length) { close(); return; }
    chosen = Math.min(chosen, pictures.length - 1);
    draw();
    if (!overlay.isConnected) document.body.appendChild(overlay);
  };
  await load();
}

// The slots whose picture goes when this row's text is saved: drawn from
// other words than the ones typed now, and not a file the human chose. The
// same rule as ds._settle_changed_prompts, so it can be asked about first.
function slotsToRedraw(row, current) {
  const typed = current.type === 'i2v' ? { image: current.kfFields.i2v_generate_image_prompt }
    : current.type === 'fml' ? current.kfFields : {};
  return Object.keys(typed).filter(slot => {
    const before = ((slot === 'image' ? row.i2v_prompt : (row.fml_prompts || {})[slot]) || '').trim();
    const now = (typed[slot] || '').trim();
    const info = ((row.pictures || {})[slot] || {}).info || {};
    return before && now && before !== now && slotHasPicture(row, slot) &&
      info.by !== 'file' && (info.prompt || '').trim() !== now;
  });
}

// Asks before new words cost a slot its picture. Resolves to { number:
// [slots that keep their picture] }, or null for Cancel.
async function askAboutPictures(rows, when = 'the next render draws') {
  const affected = rows.map(row => {
    const tr = document.querySelector(`tr[data-number="${row.number}"]`);
    return { number: row.number, slots: tr ? slotsToRedraw(row, readManageRow(tr)) : [] };
  }).filter(a => a.slots.length);
  if (!affected.length) return {};
  const one = affected.reduce((n, a) => n + a.slots.length, 0) === 1;
  const which = affected.map(a => `#${a.number}: ${a.slots.map(s => SLOT_NAME[s]).join(', ')}`).join('\n');
  const answer = await choiceModal(
    `You changed the words ${one ? 'this picture was' : 'these pictures were'} drawn from.\n\n${which}\n\n` +
    `Redraw: ${when} ${one ? 'a new one' : 'new ones'}. ${one ? 'The one it has now is kept as a previous image' : 'The ones they have now are kept as previous images'}.\n\n` +
    `Keep: ${one ? 'the picture stays' : 'the pictures stay'} in use, with the new words.`,
    [{ label: one ? 'Keep picture' : 'Keep pictures', value: 'keep' }, { label: 'Redraw', value: 'redraw', primary: true }]);
  if (!answer) return null;
  return Object.fromEntries(affected.map(a => [a.number, answer === 'keep' ? a.slots : []]));
}

// A new title on a video that exists already: asks what happens to that
// video and its earlier versions. {number: 'rename' | 'move' | 'delete'}
// for the save to carry out, or null when cancelled.
async function askAboutTitles(rows) {
  const answers = {};
  for (const row of rows) {
    const tr = document.querySelector(`tr[data-number="${row.number}"]`);
    const title = tr ? readManageRow(tr).fields.title.trim() : (row.title || '').trim();
    if (title === (row.title || '').trim()) continue;
    let q;
    try {
      q = (await api('GET', `/api/manage/title-change?project=${encodeURIComponent(state.project)}&number=${row.number}&title=${encodeURIComponent(title)}`)).question;
    } catch (e) { await noticeModal(e.message); return null; }
    if (!q) continue;
    const them = q.earlier ? `the video and its ${q.earlier} earlier version${q.earlier === 1 ? '' : 's'}` : 'the video';
    const Them = them.charAt(0).toUpperCase() + them.slice(1), get = q.earlier ? 'get' : 'gets', move = q.earlier ? 'move' : 'moves';
    const options = [
      ['rename', 'Rename', `Same video. ${Them} ${get} the new title.`],
      ['move', `Move to #${q.end}`, `New video. ${Them} ${move} to #${q.end} with the old script and pictures.`],
      ['delete', 'Delete', `New video. Deletes ${them}. This can't be undone.`],
    ];
    const chosen = overlay => (overlay.querySelector('input[name="title-choice"]:checked') || {}).value;
    const answer = await pbSheet(`What happens to the current video of #${q.number}?`,
      `<p class="tp-move-what">${title ? `New title: <b>${esc(title)}</b><br>Now: ${esc(q.old_title)}` : `AI will write a new title. Now: ${esc(q.old_title)}`}</p>
       <fieldset class="cp-field cp-set tp-title-choice" aria-label="What happens to it">
         ${options.map(([v, label, what]) => `<label class="np-kind-opt"><input type="radio" name="title-choice" value="${v}"${q.refused[v] ? ' disabled' : ''}><span><b>${esc(label)}</b><span class="muted text-sm">${esc(q.refused[v] ? `Not possible: ${q.refused[v]}` : what)}</span></span></label>`).join('')}
       </fieldset>`,
      'Continue', overlay => chosen(overlay) || { error: 'Choose one.' }, overlay => {
        const ok = overlay.querySelector('[data-act="ok"]'), v = chosen(overlay);
        overlay.querySelector('.cp-sheet-error').hidden = true;
        ok.textContent = { rename: 'Rename', move: 'Move', delete: 'Delete' }[v] || 'Continue';
        ok.classList.toggle('btn-danger', v === 'delete');
        ok.classList.toggle('btn-primary', v !== 'delete');
      });
    if (!answer) return null;
    answers[row.number] = answer;
  }
  // Windows won't rename a folder while its video is open in the player.
  if (Object.keys(answers).length) await releaseTalePlayer();
  return answers;
}

async function releaseTalePlayer() {
  const playing = document.querySelector('#tale-page video');
  if (!playing) return;
  playing.pause(); playing.removeAttribute('src'); playing.load();
  await new Promise(done => setTimeout(done, 300));
}

// A new video starts without the old one's pictures, so only the others
// are asked about them.
const sameVideo = (rows, titles) => rows.filter(r => !['move', 'delete'].includes(titles[r.number]));

// What the save did with them, for its result line.
function titleChoicesText(titles, saved) {
  return Object.entries(titles).filter(([n]) => saved.includes(Number(n))).map(([n, did]) => {
    if (did === 'rename') return `The video of #${n} has the new title.`;
    return did === 'delete' ? `The old video of #${n} was deleted.` : `The old video of #${n} moved to the end of the plan.`;
  }).join(' ');
}

// The page, the list and the videos after a save that renamed, moved or
// deleted some.
async function showTitleChoices(titles) {
  const numbers = Object.keys(titles).map(Number);
  if (!numbers.length) return;
  // Undoing the save would write the old script back beside its own video.
  numbers.forEach(n => { if (titles[n] !== 'rename') delete state.manageRowSnapshots[n]; });
  updateManageRevertButtons();
  await refreshStatusCounts();
  await reloadVideos();
  await reloadTalesRows();
  const row = state.tales && state.tales.rows && state.tales.rows.find(r => r.number === state.tales.open);
  if (row && numbers.includes(row.number)) { refreshTaleHead(row); refreshTaleVideo(row); }
}

// Reassigns an already-existing fml2v keyframe image to a DIFFERENT
// slot -- e.g. reusing a 'middle' pose that already matches the new
// story's 'first' beat instead of spending a fresh AI image generation
// on a pose that already exists. Swaps with whatever's currently in the
// target slot (never overwrites/loses it) -- see rename_slot_image's own
// docstring. No confirmation needed: unlike delete, nothing is
// destroyed, and running it again swaps back.
async function renameSlotImage(number, workflow, fromSlot, toSlot) {
  try {
    await api('POST', '/api/manage/rename-image', { project: state.project, number, workflow, from_slot: fromSlot, to_slot: toSlot });
    if ((state.selSlot || {})[number] === fromSlot || (!(state.selSlot || {})[number] && fromSlot === 'first')) {
      state.selSlot = state.selSlot || {};
      state.selSlot[number] = toSlot;
    }
    // The Reference is a picture, so it moves with it.
    const ref = (state.refSlot || {})[number];
    if (ref === fromSlot || ref === toSlot) state.refSlot[number] = ref === fromSlot ? toSlot : fromSlot;
    const data = takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=${number}`));
    keepFreshRow(data.rows[0]);
    renderManageRowSlots(number);
  } catch (e) { alert(e.message); }
}

async function copySlotImage(number, fromSlot, toSlot) {
  try {
    await api('POST', '/api/manage/copy-image', { project: state.project, number, from_slot: fromSlot, to_slot: toSlot });
    await refreshManageRow(number);
  } catch (e) { alert(e.message); }
}

// The log of the pictures being drawn, under the buttons where a render's is.
// The page names each drawing's job itself (drawings.start()), since the answer
// only comes when the picture is there. Several in one go share a card.
const watchedDrawings = new Set();
function watchDrawings(number, ids = []) {
  let over = false;
  const show = async (note = '') => {
    // One that was refused, or drawn by another service, has no job.
    const jobs = (await Promise.all(ids.map(id => api('GET', `/api/job/${id}`).catch(() => null)))).filter(Boolean);
    // Another video may be open by now.
    if (jobs.length && (note || !over) && document.querySelector(`tr[data-number="${number}"]`)) showJobsCard(jobs, note);
    return jobs;
  };
  ids.forEach(id => watchedDrawings.add(id));
  (async () => {
    while (!over) {
      await show();
      await new Promise(r => setTimeout(r, 2000));
    }
  })();
  return {
    show,
    start() {
      const id = Array.from({ length: 12 }, () => Math.floor(Math.random() * 16).toString(16)).join('');
      ids.push(id);
      watchedDrawings.add(id);
      return id;
    },
    async end(note) { over = true; return (await show(note)).length > 0; },
  };
}
// One started before this page was loaded, or on another device.
async function resumeDrawing(id, number) {
  if (watchedDrawings.has(id)) return;
  const drawings = watchDrawings(number, [id]);
  for (;;) {
    await new Promise(r => setTimeout(r, 2000));
    let job;
    try { job = await api('GET', `/api/job/${id}`); } catch (e) { continue; }
    if (job.status !== 'queued' && job.status !== 'running') break;
  }
  await drawings.end(' ');
  if (document.querySelector(`tr[data-number="${number}"]`)) await refreshManageRow(number);
}

// Draws from the slot's own prompt with the service picked in Draw with
// (Settings' own unless changed there). Always the LIVE (possibly unsaved) textarea value. The result
// replaces the slot's picture. i2v's single slot only -- fml2v rows use
// generateTickedKeyframes.
async function generateSlotKeyframeImage(number, slot, type) {
  const tr = document.querySelector(`tr[data-number="${number}"]`);
  const liveTextarea = tr.querySelector(`.mf-slot[data-slot="${slot}"] .mf-slot-prompt`);
  const write = !!tr.querySelector(`.mf-slot[data-slot="${slot}"] .mf-write-tick:checked`);
  if (!write && !(liveTextarea && liveTextarea.value.trim())) {
    alert('Type a prompt for the picture first, or switch on Write prompt.'); return;
  }
  const row = (state.manageRows || []).find(r => r.number === number);
  const base = slotBaseFor(number, row, slot), by = drawWithOf(number);
  if (write || slotHasPicture(row, slot)) {
    const ok = await confirmModal(
      (write ? 'The AI writes the prompt from the script first. Save keeps it.\n\n' : '') +
      `This will generate a new picture for #${number}, using ${drawServiceText(by)}, ` +
      `from ${base === 'own' ? 'this picture' : 'the prompt only'}. ` +
      (slotHasPicture(row, slot) ? 'The current one is kept as a previous image. ' : '') + 'Continue?');
    if (!ok) return;
  }
  const btn = tr.querySelector(`.mf-slot[data-slot="${slot}"] .mf-generate-keyframe-btn`);
  if (!await comfyuiReadyFor(by, btn)) return;
  if (btn) { btn.disabled = true; btn.textContent = write ? 'Writing the prompt...' : 'Generating...'; }
  const drawings = watchDrawings(number);
  try {
    if (write && !await writeSlotPrompts(number, [slot])) return;
    if (btn) btn.textContent = 'Generating...';
    const promptText = tr.querySelector(`.mf-slot[data-slot="${slot}"] .mf-slot-prompt`).value.trim();
    await api('POST', '/api/manage/generate-keyframe-image', {
      project: state.project, number, type, slot, prompt_text: promptText, base, draw_with: by, job_id: drawings.start(),
    });
    state.drawPick = null;
    const data = takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=${number}`));
    keepFreshRow(data.rows[0]);
    renderManageRowSlots(number);
    const results = document.getElementById('manage-results'), said = `#${number}: new picture drawn. The next render uses it.`;
    if (!await drawings.end(said) && results) results.innerHTML = `<pre>${said}</pre>`;
  } catch (e) {
    await drawings.end(' ');
    alert(e.message);
  } finally {
    drawings.end();
    if (btn && btn.isConnected) { btn.disabled = false; btn.textContent = 'Generate new'; }
  }
}

// Keeps whatever is typed (saved or not) in the slot prompts across the
// re-render -- a new picture landing must not wipe an edit the human
// hasn't saved yet, least of all mid-way through a Generate now run.
function renderManageRowSlots(number) {
  const row = (state.manageRows || []).find(r => r.number === number);
  const tr = document.querySelector(`tr[data-number="${number}"]`);
  const typed = {};
  tr.querySelectorAll('.mf-images .mf-slot-prompt').forEach(el => { typed[el.dataset.field] = el.value; });
  tr.querySelector('.mf-images').innerHTML = manageSlotsHtml(row, rowWorkflow(tr));
  tr.querySelectorAll('.mf-images .mf-slot-prompt').forEach(el => {
    if (el.dataset.field in typed) el.value = typed[el.dataset.field];
  });
}

async function refreshManageRow(number) {
  const data = takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=${number}`));
  keepFreshRow(data.rows[0]);
  renderManageRowSlots(number);
}

function slotHasPicture(row, slot) {
  if (!row) return false;
  return slot === 'image' ? !!(row.image_status || {}).single : !!(row.slot_has_image || {})[slot];
}

// Said up front, because Gemini is billed per picture.
function drawServiceText(by) { return by === 'gemini' ? 'Gemini (billed per picture)' : 'ComfyUI'; }

// Drawing with ComfyUI only makes sense when it answers.
async function comfyuiReadyFor(by, btn) {
  return by === 'gemini' || await comfyuiReady('Drawing waits 20 seconds for it, then gives up.', btn);
}

// "Generate now" (2026-12-18, the human's design): tick F, M and/or L
// under their pictures, then this generates them in order, F first --
// M and L are drawn from F when they have no picture of their own, so F
// must exist before them; ticking M or L with no F picture and F not
// ticked is refused with a notice. Each frame is drawn from its own current picture when it has
// one (see ds.generate_keyframe_image_to_slot) and the result replaces
// that picture. One request per frame, so each new picture shows as
// soon as it lands.
async function generateTickedKeyframes(number) {
  const tr = document.querySelector(`tr[data-number="${number}"]`);
  const row = (state.manageRows || []).find(r => r.number === number);
  const tickedOf = cls => new Set([...tr.querySelectorAll(`.${cls}:checked`)].map(el => el.dataset.slot));
  const ticked = tickedOf('mf-gen-tick');
  const toWrite = FML2V_SLOTS.filter(s => tickedOf('mf-write-tick').has(s));
  if (!ticked.size && !toWrite.length) { alert('Switch on Draw or Write prompt for F, M or L first.'); return; }
  // A blocker, not something to fix silently (the human's rule): with no
  // F picture and F not ticked, nothing runs until they tick F too or
  // generate F on its own first.
  if (ticked.size && !ticked.has('first') && !slotHasPicture(row, 'first')) {
    await noticeModal('You must first generate the F frame.\n\n' +
      'Close this, then switch on Draw for F as well, or draw F on its own first.');
    return;
  }
  const lines = [], by = drawWithOf(number);
  const slots = FML2V_SLOTS.filter(s => ticked.has(s));
  const promptOf = slot => {
    const textarea = tr.querySelector(`.mf-slot[data-slot="${slot}"] .mf-slot-prompt`);
    return textarea ? textarea.value.trim() : '';
  };
  for (const slot of slots) {
    if (!toWrite.includes(slot) && !promptOf(slot)) {
      alert(`Type a prompt for ${SLOT_LETTER[slot]} first (in the box under its picture), or switch on its Write prompt.`);
      return;
    }
  }
  const letters = list => list.map(s => SLOT_LETTER[s]).join(', ');
  const bases = {};
  for (const slot of slots) bases[slot] = slotBaseFor(number, row, slot);
  const fromText = s => ({ own: 'its own picture', prompt: 'its prompt only', first: 'F', middle: 'M', last: 'L' })[bases[s]];
  if (toWrite.length) {
    const replacing = toWrite.filter(s => promptOf(s));
    lines.push(`The AI writes the ${toWrite.length > 1 ? 'prompts' : 'prompt'} for ${letters(toWrite)} from the script` +
      (replacing.length ? `, replacing the words in ${letters(replacing)}` : '') + '. Save keeps them.');
  }
  if (slots.length) {
    lines.push(`${toWrite.length ? 'Then you' : 'You'} will generate ${slots.length > 1 ? 'frames' : 'frame'} ${letters(slots)}, ` +
      `using ${drawServiceText(by)}: ${slots.map(s => `${SLOT_LETTER[s]} from ${fromText(s)}`).join(', ')}.`);
  }
  const overwritten = slots.filter(s => slotHasPicture(row, s));
  if (overwritten.length) {
    lines.push(`This will overwrite the current ${overwritten.length > 1 ? 'images' : 'image'} ` +
      `for ${letters(overwritten)}. ${overwritten.length > 1 ? 'They are kept as previous images' : 'It is kept as a previous image'}.`);
  }
  lines.push('Click Proceed, or Cancel to go back.');
  if (!(await confirmModal(lines.join('\n\n'), 'Proceed'))) return;
  if (slots.length && !await comfyuiReadyFor(by, tr.querySelector('.mf-generate-ticked-btn'))) return;
  if (toWrite.length) {
    const btn = tr.querySelector('.mf-generate-ticked-btn');
    if (btn) { btn.disabled = true; btn.textContent = `Writing ${toWrite.length > 1 ? 'prompts' : 'the prompt'} for ${letters(toWrite)}...`; }
    const ok = await writeSlotPrompts(number, toWrite);
    if (btn) { btn.disabled = false; btn.textContent = 'Generate now'; }
    if (!ok) return;
    tr.querySelectorAll('.mf-write-tick:checked').forEach(el => { el.checked = false; });
    if (!slots.length) return;
  }
  const prompts = {};
  for (const slot of slots) prompts[slot] = promptOf(slot);
  const results = document.getElementById('manage-results');
  // Re-rendering after each frame replaces the button and the ticks, so
  // the button is looked up again each time.
  const showProgress = (text) => {
    const btn = tr.querySelector('.mf-generate-ticked-btn');
    if (btn) { btn.disabled = true; btn.textContent = text; }
  };
  const done = [], drawings = watchDrawings(number);
  try {
    for (let i = 0; i < slots.length; i++) {
      showProgress(`Generating ${SLOT_LETTER[slots[i]]} (${i + 1} of ${slots.length})...`);
      await api('POST', '/api/manage/generate-keyframe-image', {
        project: state.project, number, type: 'fml', slot: slots[i], prompt_text: prompts[slots[i]], base: bases[slots[i]], draw_with: by,
        job_id: drawings.start(),
      });
      done.push(slots[i]);
      await refreshManageRow(number);
      // keep the not-yet-done frames ticked, so the run reads as one
      slots.slice(i + 1).forEach(s => {
        const tick = tr.querySelector(`.mf-gen-tick[data-slot="${s}"]`);
        if (tick) tick.checked = true;
      });
    }
    state.drawPick = null;
    const said = `#${number}: ${letters(done)} drawn. The next render uses ${done.length > 1 ? 'them' : 'it'}.`;
    if (!await drawings.end(said) && results) results.innerHTML = `<pre>${said}</pre>`;
  } catch (e) {
    await drawings.end(' ');
    alert(`#${number}: generating ${SLOT_LETTER[slots[done.length]]} failed` +
      (done.length ? ` (${letters(done)} done)` : '') + `.\n\n${e.message}`);
    try { await refreshManageRow(number); } catch (_) { /* keep the alert's message */ }
  }
}

// Write prompt ticks, 2026-12-22, the user: "Add another tick box next to
// Generate F, M, L for Write Prompt. If it is selected, when a user clicks
// generate now it will write the prompt first then gen the frame." One AI
// call for all the ticked frames, so their prompts fit each other; the
// other boxes' words go along too. The words go into the prompt boxes and
// are not saved: Save keeps them. Returns false when it failed.
async function writeSlotPrompts(number, slots) {
  const tr = document.querySelector(`tr[data-number="${number}"]`);
  const wf = rowWorkflow(tr);
  const slotOf = el => el.dataset.field === 'i2v_generate_image_prompt' ? 'image' : el.dataset.field;
  const fields = {};
  tr.querySelectorAll('.mf-images .mf-slot-prompt').forEach(el => { fields[slotOf(el)] = el.value; });
  try {
    const r = await api('POST', '/api/manage/draft-keyframe-prompts', {
      project: state.project, number, type: wf.type, workflow_id: wf.id, slots, fields,
    });
    // The slots may have been drawn again meanwhile: look the boxes up anew.
    tr.querySelectorAll('.mf-images .mf-slot-prompt').forEach(el => {
      const slot = slotOf(el);
      if (!(slot in r.prompts)) return;
      el.value = r.prompts[slot];
      const details = el.closest('details');
      if (details) details.open = true;
      el.dispatchEvent(new Event('input', { bubbles: true }));
    });
    return true;
  } catch (e) {
    alert(`#${number}: writing the prompt failed.\n\n${e.message}`);
    return false;
  }
}

async function uploadSlotImage(number, slot, input) {
  const file = input.files[0];
  if (!file) return;
  await uploadSlotImageFile(number, slot, file);
  renderManageRowSlots(number);
}

// Uploading is instant and non-destructive (unlike spec/keyframe writes)
// -- refreshes just this row from disk right away rather than waiting
// for the primary button's own generate/render cycle.
function uploadSlotImageFile(number, slot, file) {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = async () => {
      const base64 = reader.result.split(',')[1];
      try {
        await api('POST', '/api/manage/image', {
          project: state.project, number, slot, filename: file.name, data_base64: base64,
        });
        const data = takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=${number}`));
        keepFreshRow(data.rows[0]);
      } catch (e) { alert(e.message); }
      resolve();
    };
    reader.readAsDataURL(file);
  });
}

function readManageRow(tr) {
  const number = parseInt(tr.dataset.number, 10);
  const wf = rowWorkflow(tr), type = wf.type;
  const fields = {
    title: getCellValue(tr, 'title'),
    premise: getCellValue(tr, 'premise'),
    positive_prompt: getCellValue(tr, 'positive_prompt'),
    negative_prompt: getTagsValue(tr, 'negative_prompt'),
    description: getCellValue(tr, 'description'),
    tags: getTagsValue(tr, 'tags'),
  };
  const note = getCellValue(tr, 'note').trim();
  const kfFields = {};
  tr.querySelectorAll('.mf-slot-prompt').forEach(el => { kfFields[el.dataset.field] = el.value; });
  const format = tr.querySelector('.tp-format');       // only on a video's own page
  return { number, type, workflow_id: wf.id, slots: wf.slots, fields, note, kfFields, script_format: format ? format.dataset.format : undefined,
           script_source: format ? format.dataset.source : undefined };
}

// Strict "differs from what's on disk" -- used for the unsaved-changes
// warning (rowHasUnsavedChanges), which should only fire when the human
// actually typed something, not just because a field happens to be
// blank. See specNeedsSave for the broader check Save itself uses.
// negative_prompt/tags round-trip through the pill-based tags UI
// (getTagsValue), which joins with a bare ',' -- the saved spec's own
// text almost always has ', ' (a space after each comma, however it
// was originally written/AI-composed), so a naive string compare
// reported EVERY row with a real negative_prompt/tags list as "dirty"
// even when nothing had actually changed, which meant a row could
// never reach specNeedsSave===false and the primary button could never
// reach "Render video" no matter how complete the content actually was
// (confirmed live, 2026-08-19: a freshly regenerated fml row with every
// field filled in still evaluated as dirty solely because of this).
// Comparing as normalized comma-lists (split/trim/rejoin) instead of
// raw strings treats ", " and "," as identical, which they are.
function normalizedTagList(s) {
  return (s || '').split(',').map(t => t.trim()).filter(Boolean).join(',');
}

function specFieldsDirty(row, current) {
  if (!row.exists) return true;
  if (row.workflow_id !== current.workflow_id) return true;
  if (current.script_format !== undefined && (row.script_format || '') !== current.script_format) return true;
  const orig = { title: row.title, premise: row.premise, positive_prompt: row.positive_prompt,
                 negative_prompt: row.negative_prompt, description: row.description, tags: row.tags };
  const listFields = new Set(['negative_prompt', 'tags']);
  return Object.keys(orig).some(k => {
    const a = orig[k] || '', b = current.fields[k] || '';
    return listFields.has(k) ? normalizedTagList(a) !== normalizedTagList(b) : a !== b;
  });
}

function kfFieldsDirty(row, current) {
  if (current.type === 'i2v') return (row.i2v_prompt || '') !== (current.kfFields.i2v_generate_image_prompt || '');
  if (current.type === 'fml') return current.slots.some(k => (row.fml_prompts[k] || '') !== (current.kfFields[k] || ''));
  return false;
}

// Whether a required spec field is still genuinely blank -- distinct
// from "dirty" (edited but filled in). Used both by specNeedsSave (any
// blank field means Save must reach the server, to auto-compose it) and
// by the primary button's label logic (only an ACTUALLY missing field
// should call itself "Auto-generate missing content" -- an edited-but-
// complete row still needs saving before it can render, but nothing
// about that save is "generating missing content").
function specHasMissingContent(current) {
  return Object.values(current.fields).some(v => !(v || '').trim());
}

// Broader than specFieldsDirty -- also true when a required field is
// still blank, even if that exactly matches what's on disk, so Save
// reaches the server to auto-compose it (see write_row_spec's own
// field-locking: blank fields are always AI-composed now, no chip).
function specNeedsSave(row, current) {
  if (specFieldsDirty(row, current)) return true;
  return specHasMissingContent(current);
}

// Same idea as specHasMissingContent, for keyframes -- a blank slot
// only counts as missing if it ALSO has no image yet (an image alone
// already satisfies the workflow, see write_row_keyframes's own
// "already satisfied" early return).
function kfHasMissingContent(row, current) {
  if (current.type === 'i2v') {
    return !(current.kfFields.i2v_generate_image_prompt || '').trim() && !row.image_status.single;
  }
  if (current.type === 'fml') {
    const slotHas = row.slot_has_image || {};
    return current.slots.some(k => !(current.kfFields[k] || '').trim() && !slotHas[k]);
  }
  return false;
}

// Same idea as specNeedsSave, but a blank keyframe slot only needs
// saving if it ALSO has no image yet -- an image alone already
// satisfies the workflow (see write_row_keyframes's own "already
// satisfied, nothing new to record" early return).
function kfNeedsSave(row, current) {
  if (kfFieldsDirty(row, current)) return true;
  return kfHasMissingContent(row, current);
}

// One-level undo, keyed by row number -- captures the row's state
// immediately before a save actually overwrites it. Deliberately lives
// INSIDE saveManageRowContent, the one function every save path in this
// tool funnels through -- the Auto-generate button's loop, and (per
// explicit requirement) any future path too, so the exact same
// mechanism covers a human typing content directly, clearing one field
// (the × button) then auto-generating just that field, or applying
// AI-chat-proposed content then saving -- there's no separate "chat
// save" or "clear-field save" code path to individually wire up, they
// all end up here. See reloadManageRow for how this gets used.
if (state.manageRowSnapshots === undefined) state.manageRowSnapshots = {};

// "Auto-generate missing content" mode of the primary button -- writes
// exactly what's currently in the form to spec_{number}.json, verbatim,
// EXCEPT any still-blank required field, which the server auto-composes
// via AI (see write_row_spec/write_row_keyframes). No manual on/off
// switch and no separate preview step -- review the result after it
// saves, or edit and generate again.
// Writes exactly one row's current form fields. Returns a results array
// (0-2 lines: spec/keyframes) rather than printing anywhere itself, so
// every caller can fold it into its own results display.
// keepPictures: the slots whose picture stays although its words changed
// (askAboutPictures; every caller asks first). titleChoice: askAboutTitles.
async function saveManageRowContent(row, tr, keepPictures = [], titleChoice = null) {
  const results = [];
  const current = readManageRow(tr);
  if (specNeedsSave(row, current) || kfNeedsSave(row, current)) {
    // Snapshot BEFORE any write happens, whatever this row actually
    // was a moment ago -- one level of undo, refreshed on every save.
    state.manageRowSnapshots[row.number] = row;
  }
  if (specNeedsSave(row, current)) {
    try {
      const r = await api('POST', '/api/manage/spec', {
        project: state.project, number: current.number, type: current.type, workflow_id: current.workflow_id,
        fields: current.fields, note: current.note, verbose: true, script_format: current.script_format, script_source: current.script_source,
        title_choice: titleChoice,
      });
      results.push({ ok: r.ok, what: `#${current.number} script`, log: r.log || '' });
      if (!r.ok && titleChoice) return results;   // the pictures would go to the old video
    } catch (e) { results.push({ ok: false, what: `#${current.number} script`, log: e.message }); }
  }
  if (current.type !== 't2v') {
    // kfNeedsSave: text actually changed from what's on disk, OR a slot
    // is still blank with no image to satisfy it either.
    if (kfNeedsSave(row, current)) {
      try {
        const r = await api('POST', '/api/manage/keyframes', {
          project: state.project, number: current.number, type: current.type, workflow_id: current.workflow_id,
          fields: current.kfFields, verbose: true, keep_pictures: keepPictures,
        });
        results.push({ ok: r.ok, what: `#${current.number} pictures`, log: r.log || '' });
      } catch (e) { results.push({ ok: false, what: `#${current.number} pictures`, log: e.message }); }
    }
  }
  return results;
}

// Whether this row's form currently has ANY edit not yet written to
// disk -- used to warn before an action that would reload the row from
// disk and silently discard them, and to decide the Revert button's
// visibility.
function rowHasUnsavedChanges(row, tr) {
  const current = readManageRow(tr);
  if (!row.exists) {
    // specFieldsDirty always reports "dirty" for a row with nothing on
    // disk yet (so Save/Auto-generate still fires for it), even when
    // the form matches EXACTLY what's already showing -- a never-
    // generated row still gets concept-list-suggested title/premise/etc
    // pre-filled into its fields, so "blank" is the wrong baseline to
    // diff against here. Compare against the row's own suggested
    // values instead, same field-by-field diff specFieldsDirty uses for
    // an existing row, just without its exists-gate -- only true if the
    // user actually changed something away from what's showing.
    const orig = { title: row.title, premise: row.premise, positive_prompt: row.positive_prompt,
                   negative_prompt: row.negative_prompt, description: row.description, tags: row.tags };
    const listFields = new Set(['negative_prompt', 'tags']);
    const specTouched = Object.keys(orig).some(k => {
      const a = orig[k] || '', b = current.fields[k] || '';
      return listFields.has(k) ? normalizedTagList(a) !== normalizedTagList(b) : a !== b;
    });
    return specTouched || kfFieldsDirty(row, current);
  }
  return specFieldsDirty(row, current) || kfFieldsDirty(row, current);
}

// "Revert row" -- picks the right action for whatever state this row
// is ACTUALLY in, so it works the same way no matter which path got
// content into the form: typed directly, chat-proposed then applied,
// a field cleared then auto-generated, or generated wholesale --
// there's exactly one thing worth reverting at any given moment, this
// just figures out which:
//   - unsaved edits sitting in the form (dirty vs disk) -> discard
//     them, reload from disk (nothing on disk has changed).
//   - form matches disk, but a save happened earlier in this session
//     (see saveManageRowContent's snapshot) -> undo THAT save, writing
//     the previous content back to disk.
//   - neither -> nothing to revert.
// Every OTHER row's own in-progress edits are completely untouched
// either way -- this only ever replaces this one <tr>'s DOM node.
async function reloadManageRow(number) {
  const tr = document.querySelector(`tr[data-number="${number}"]`);
  if (!tr) return;
  const row = state.manageRows.find(r => r.number === number);
  const dirty = row && rowHasUnsavedChanges(row, tr);
  const snapshot = state.manageRowSnapshots && state.manageRowSnapshots[number];

  if (dirty) {
    if (!await confirmModal(
      `Revert #${number} to what's actually saved on disk right now? Unsaved edits to THIS row ` +
      `are discarded -- other rows are not affected.`)) return;
    await reloadManageRowFromDisk(number, tr);
    return;
  }
  if (snapshot) {
    if (!await confirmModal(
      `Undo the last save for #${number} and restore what it had before that? This writes the ` +
      `PREVIOUS content back to disk -- other rows are not affected.`)) return;
    await restoreManageRowSnapshot(number, snapshot, tr);
    return;
  }
  alert(`Nothing to revert for #${number} -- the form already matches what's saved on disk, and ` +
        `no earlier version has been recorded yet this session.`);
}

async function reloadManageRowFromDisk(number, tr) {
  try {
    const data = takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=${number}`));
    const freshRow = data.rows[0];
    keepFreshRow(freshRow);
    tr.outerHTML = manageRowHtml(freshRow);
    updateManagePrimaryButton();
  updateManageRevertButtons();
  } catch (e) { alert(e.message); }
}

// Writes a snapshot's content back to disk via the SAME endpoints every
// other save uses (verbatim -- a snapshot is always a fully-formed
// prior row, so there's nothing left blank for the server to AI-fill),
// then reloads from disk and clears the snapshot -- one level of undo,
// not a full history; restoring again later needs a NEW save to have
// happened first.
//
// snapshot.exists === false means this row never had a spec before the
// save being undone -- e.g. the very first Auto-generate on a brand-new
// row. Writing an all-blank fields object through /api/manage/spec
// would NOT restore emptiness; write_row_spec treats blank fields as
// "please AI-compose these," so it would just trigger ANOTHER
// generation instead of actually undoing the first one. The real
// "undo" for that case is Clear content (wipes the spec back to
// genuinely nothing), not a save.
async function restoreManageRowSnapshot(number, snapshot, tr) {
  try {
    if (!snapshot.exists) {
      await api('POST', '/api/manage/clear-content', { project: state.project, numbers: [number] });
    } else {
      const wf = workflowOfRow(snapshot), type = wf.type;
      const fields = { title: snapshot.title, premise: snapshot.premise, positive_prompt: snapshot.positive_prompt,
                        negative_prompt: snapshot.negative_prompt, description: snapshot.description, tags: snapshot.tags };
      // text_only: an undo must never be answered with a fresh AI draft.
      const post = async (path, postFields) => {
        const r = await api('POST', path, { project: state.project, number, type, workflow_id: (workflowById(wf.id) || {}).id, fields: postFields, note: '', text_only: true, script_format: snapshot.script_format, script_source: snapshot.script_source,
          title_choice: 'rename',   // an undo is the same video
          keep_pictures: ['image', ...FML2V_SLOTS] });
        if (!r.ok) throw new Error(r.log);
      };
      await post('/api/manage/spec', fields);
      // Only when the undone save really changed them. An undo brings
      // words back; it never takes a picture out of its slot.
      const now = state.manageRows.find(r => r.number === number);
      const kfFields = type === 'i2v' ? { i2v_generate_image_prompt: snapshot.i2v_prompt } : Object.fromEntries(wf.slots.map(s => [s, snapshot.fml_prompts[s]]));
      const hadPrompts = Object.values(kfFields).every(v => (v || '').trim());
      if (type !== 't2v' && hadPrompts && kfFieldsDirty(now, { type, slots: wf.slots, kfFields })) {
        await post('/api/manage/keyframes', kfFields);
      }
    }
  } catch (e) { alert(`Could not restore #${number}: ${e.message}`); return; }
  delete state.manageRowSnapshots[number];
  await reloadManageRowFromDisk(number, tr);
}

async function runManageSave(selected) {
  const titles = await askAboutTitles(selected);
  if (!titles) return;
  const keep = await askAboutPictures(sameVideo(selected, titles));
  if (!keep) return;
  const btn = document.getElementById('manage-run-video-btn');
  // Several rows: one job on the server, followed by the status bar
  // (trackWriteJob), so it keeps going if the page closes and shows how
  // far it is. One row stays a plain request, as before.
  if (selected.length > 1) {
    const rows = [];
    for (const row of selected) {
      const current = readManageRow(document.querySelector(`tr[data-number="${row.number}"]`));
      const spec = specNeedsSave(row, current);
      const keyframes = current.type !== 't2v' && kfNeedsSave(row, current);
      if (!spec && !keyframes) continue;
      if (!titles[row.number]) state.manageRowSnapshots[row.number] = row;
      rows.push({ number: current.number, title_choice: titles[row.number], type: current.type, workflow_id: current.workflow_id, fields: current.fields, note: current.note,
        script_format: current.script_format, script_source: current.script_source, spec, keyframes, kf_fields: current.kfFields, keep_pictures: keep[row.number] || [] });
    }
    if (!rows.length) {
      document.getElementById('manage-results').innerHTML = '<div class="card"><pre>Nothing changed -- no rows needed a save.</pre></div>';
      return;
    }
    try {
      const job = await api('POST', '/api/manage/write-scripts', { project: state.project, rows });
      trackWriteJob(job.job_id, job.numbers, state.project);
    } catch (e) {
      showJobBar({ state: 'failed', title: 'Scripts not started', detail: e.message });
    }
    return;
  }
  btn.disabled = true;
  const originalLabel = btn.textContent;
  btn.textContent = 'Generating...';
  document.getElementById('manage-results').innerHTML =
    `<div class="card"><span class="mf-spinner"></span><span class="badge">working</span> writing #${selected[0].number}...</div>`;
  const results = [];
  try {
    for (const row of selected) {
      const tr = document.querySelector(`tr[data-number="${row.number}"]`);
      results.push(...await saveManageRowContent(row, tr, keep[row.number], titles[row.number]));
    }
  } finally {
    btn.disabled = false;
    btn.textContent = originalLabel;
  }
  // loadManageTable() rebuilds the whole wrap (including #manage-results
  // AND the primary button, re-evaluated fresh against the just-saved
  // content -- see updateManagePrimaryButton at the end of
  // renderManageTable) from fresh disk state -- set the summary message
  // AFTER that reload, not before, or the reload immediately wipes it.
  await showTitleChoices(titles);
  await loadManageTable();
  const resultsEl = document.getElementById('manage-results');
  if (resultsEl) resultsEl.innerHTML = saveResultsHtml(results);
  state.status = await api('GET', `/api/status?project=${encodeURIComponent(state.project)}`);
}

// The status bar: what is running in the background, then how it ended.
// On every page (it sits above the bottom bar on a phone), so leaving the
// page that started it doesn't hide it. One bar per job, newest on top.
// goTo is the video it is about ({project, number}): a click on the bar
// opens that page, which is what its one arrow says. The dash folds the bars of running work into small
// discs, also after a reload; how a job ended always shows in full.
const jobBarsFolded = () => localStorage.getItem('jobBarsFolded') === '1';
function foldJobBars(on, id) {
  localStorage.setItem('jobBarsFolded', on ? '1' : '0');
  document.querySelectorAll('.job-bar.is-running').forEach(bar => showJobBar(bar.shown));
  const next = document.getElementById(id).querySelector(on ? '.job-bar-disc' : '.job-bar-fold');
  if (next) next.focus({ preventScroll: true });
}

function showJobBar(shown) {
  const { id = 'job-bar', state: st, title, about = '', detail = '', goTo = null, closable = st !== 'running' } = shown;
  let wrap = document.getElementById('job-bars');
  if (!wrap) {
    wrap = document.createElement('div'); wrap.id = 'job-bars'; document.body.appendChild(wrap);
    // On a phone the bars float over the end of the page: the page gets that
    // much longer (app.css), so the last video in a list can still be reached.
    new ResizeObserver(() => document.body.style.setProperty('--job-bars', wrap.offsetHeight ? `${wrap.offsetHeight + 12}px` : '0px')).observe(wrap);
  }
  let bar = document.getElementById(id);
  if (!bar) {
    bar = document.createElement('div'); bar.id = id; wrap.prepend(bar);
    // On the bar itself: what is in it is drawn again every few seconds.
    bar.addEventListener('click', ev => {
      if (ev.target.closest('.job-bar-close')) { bar.remove(); return; }
      if (ev.target.closest('.job-bar-fold')) { foldJobBars(true, bar.id); return; }
      if (ev.target.closest('.job-bar-disc')) { foldJobBars(false, bar.id); return; }
      if (bar.goTo) openJobPage(bar);
    });
  }
  const focused = bar.contains(document.activeElement) && document.activeElement.className;
  bar.goTo = goTo;
  bar.shown = shown;
  if (st === 'running' && jobBarsFolded()) {
    // Drawn once and then only relabelled, so the ring turns without a jerk.
    if (!bar.querySelector('.job-bar-disc')) {
      bar.className = 'job-bar is-running is-folded';
      bar.removeAttribute('role');
      bar.innerHTML = '<button type="button" class="job-bar-disc"><span class="job-bar-ring" aria-hidden="true"></span><span class="job-bar-num" aria-hidden="true"></span></button>';
    }
    const disc = bar.querySelector('.job-bar-disc');
    disc.title = title;
    disc.setAttribute('aria-label', `${title}. Show more`);
    disc.querySelector('.job-bar-num').textContent = goTo ? goTo.number : '';
    return;
  }
  bar.className = `job-bar is-${st}${goTo ? ' job-bar-link' : ''}`;
  bar.setAttribute('role', 'status');
  bar.innerHTML = `${st === 'running' ? '<span class="mf-spinner job-bar-spin" aria-hidden="true"></span>' : `<span class="job-bar-icon" aria-hidden="true">${st === 'done' ? '&#10003;' : '!'}</span>`}
    <${goTo ? 'button type="button"' : 'span'} class="job-bar-text"><strong>${esc(title)}</strong>${[].concat(about).filter(Boolean).map(line => `<span class="job-bar-about">${esc(line)}</span>`).join('')}${detail ? `<span>${esc(detail)}</span>` : ''}</${goTo ? 'button' : 'span'}>
    ${goTo ? '<svg class="job-bar-go" aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M6 4l4 4-4 4"/></svg>' : ''}
    ${st === 'running' ? '<button type="button" class="job-bar-fold" aria-label="Make smaller" title="Make smaller"><svg aria-hidden="true" width="18" height="18" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8h8"/></svg></button>' : ''}
    ${closable ? '<button type="button" class="job-bar-close" aria-label="Close">&times;</button>' : ''}`;
  if (focused) { const again = [...bar.querySelectorAll('button')].find(b => b.className === focused); if (again) again.focus({ preventScroll: true }); }
}

// Opens the page of the video a job bar is about. A bar that said how it ended has done its work then.
async function openJobPage(bar) {
  const { project, number } = bar.goTo, ended = !bar.classList.contains('is-running');
  const settingsOpen = document.getElementById('settings-modal').style.display !== 'none';
  if (settingsOpen) closeSettings();
  if (project && project !== state.project) {
    if (!await leaveTaleOk()) return;
    await selectProject(project);
  }
  if (state.view === 'tales' && state.tales && state.tales.rows && state.tales.rows.some(r => r.number === number)) {
    setPhonePane('app');
    // Already there: only back to its top, so nothing typed is lost.
    if (state.tales.open === number) (phoneLayout.matches ? document.body : document.getElementById('tale-page')).scrollIntoView({ block: 'start' });
    else await openTale(number);
    if (state.tales.open !== number) return;
  } else await openTaleFromNumbers(number);
  if (ended) bar.remove();
}

const trackedWriteJobs = new Set();
// Follows a script-writing job to the end: "2 of 5 done, now #94", then
// which were written and which failed, and why. The Tales list and the
// open page reload as each one lands.
async function trackWriteJob(jobId, numbers, project) {
  if (trackedWriteJobs.has(jobId)) return;
  trackedWriteJobs.add(jobId);
  const id = `job-bar-${jobId}`, total = numbers.length;
  let seen = 0;
  for (;;) {
    let job;
    try { job = await api('GET', `/api/job/${jobId}`); } catch (e) { await new Promise(r => setTimeout(r, 4000)); continue; }
    const results = job.results || [];
    if (results.length > seen && state.project === project && state.tales && state.tales.rows) {
      seen = results.length;
      try { await reloadTaleRow(numbers); } catch (e) { /* the next one catches up */ }
    }
    if (job.status === 'queued' || job.status === 'running') {
      showJobBar({ id, state: 'running', title: `Writing scripts: ${results.length} of ${total} done`,
        about: job.current_number ? `Now #${job.current_number} ${(job.subject || {}).title || ''}` : '',
        goTo: { project, number: job.current_number || numbers[0] }, detail: 'You can leave this page.' });
      await new Promise(r => setTimeout(r, 2000));
      continue;
    }
    const ok = results.filter(r => r.ok).map(r => r.number);
    const bad = results.filter(r => !r.ok);
    const left = numbers.filter(n => !results.some(r => r.number === n));
    // The same reason once, for all the numbers it hit, first sentence only.
    const reasons = new Map();
    for (const r of bad) {
      const text = String(r.error || 'failed').replace(/^#\d+:\s*/, '').split('\n')[0].split(' -- ')[0].split(/(?<=[.!?])\s/)[0];
      reasons.set(text, (reasons.get(text) || []).concat(r.number));
    }
    const why = [...reasons].map(([text, ns]) => `#${fmtRanges(ns)}: ${text}`)
      .concat(left.length ? [`#${fmtRanges(left)} not written (${job.error || 'stopped'}).`] : []).join(' ');
    showJobBar({ id, state: bad.length || left.length ? (ok.length ? 'partial' : 'failed') : 'done',
      title: ok.length === total ? `Scripts written for #${fmtRanges(ok)}`
        : `${ok.length} of ${total} scripts written${ok.length ? ` (#${fmtRanges(ok)})` : ''}`,
      goTo: { project, number: numbers[0] }, detail: why });
    if (state.project === project) {
      try { await reloadTaleRow(numbers); } catch (e) { /* shown on the next visit */ }
      if (state.tales && state.tales.open === 'review' && document.getElementById('manage-table-wrap')) loadManageTable();
    }
    trackedWriteJobs.delete(jobId);
    return;
  }
}

// A write started earlier (another page load, another device) is followed
// again: the bar comes back with where it is.
async function resumeWriteJobs() {
  if (!state.project) return;
  try {
    const now = await api('GET', `/api/active-jobs?project=${encodeURIComponent(state.project)}`), active = now.jobs;
    comfyWork = now.comfyui;
    paintComfyWork();
    active.filter(j => j.kind === 'write').forEach(j => trackWriteJob(j.job_id, j.numbers, state.project));
    const renders = active.filter(j => j.kind === 'generate' || j.kind === 'rework').map(j => j.job_id);
    if (renders.length) followRenderJobs(renders);
  } catch (e) { /* tried again on the next load */ }
}

// A render's own status bar, like the one for writing: which number, how
// long, how far the current stage is, and how it ended. Built from the
// render jobs' status (Render video starts a generate and a rework job).
function renderBarFrom(jobs) {
  const isActive = j => j.status === 'queued' || j.status === 'running';
  const active = jobs.filter(isActive);
  const failed = jobs.filter(j => j.status === 'failed');
  const nums = [...new Set(jobs.flatMap(j => j.numbers || []))].sort((a, b) => a - b);
  const which = nums.length ? `#${fmtRanges(nums)}` : 'the video';
  // The job that is at it now; when all ended, the first.
  const at = jobs.find(j => isActive(j) && j.subject) || jobs.find(j => j.subject) || {};
  const subject = at.subject || {};
  const goTo = nums.length ? { project: (jobs[0] || {}).project, number: subject.number || nums[0] } : null;
  const title = nums.length === 1 ? subject.title || '' : '';
  if (active.length) {
    const cur = jobs.map(j => j.current_number).find(n => n !== undefined && n !== null);
    const el = jobs.find(j => j.elapsed_s !== undefined && j.elapsed_s !== null);
    const time = el ? `, ${Math.floor(el.elapsed_s / 60)}:${String(el.elapsed_s % 60).padStart(2, '0')}` : '';
    const pj = jobs.find(j => j.comfyui === 'rendering' && j.percent !== undefined && j.percent !== null);
    const step = active.some(j => j.stage === 'waiting for ComfyUI') ? 'Waiting for the video server. '
      : pj ? `This stage ${pj.percent}% done. ` : jobs.some(j => j.node) ? 'Rendering. ' : active.every(j => j.status === 'queued') ? 'Queued. ' : 'Starting. ';
    const slow = active.map(j => j.slow).find(Boolean);
    showJobBar({ id: 'render-bar', state: 'running', title: `Rendering ${cur !== undefined ? `#${cur}` : which}${time}`,
      about: [subject.title, subject.workflow], goTo, detail: `${slow ? `${slow} ` : step}${comfyWaitingText()}${slow ? '' : 'You can leave this page.'}` });
  } else if (failed.some(j => j.error === 'Cancelled by user')) {
    showJobBar({ id: 'render-bar', state: 'failed', title: `Render of ${which} cancelled`, about: title, goTo });
  } else if (failed.length) {
    const why = failed.map(j => j.error).filter(Boolean).join(' ').split('\n')[0];
    showJobBar({ id: 'render-bar', state: 'failed', title: `Render of ${which} failed`, about: title, goTo, detail: why || 'Its page shows the log.' });
  } else {
    showJobBar({ id: 'render-bar', state: 'done', title: `${which} rendered`, about: title, goTo, detail: 'Watch it, then approve it.' });
  }
}

// Follows renders started earlier or somewhere else, for the bar only.
const followedRenders = new Set();
async function followRenderJobs(ids) {
  if (ids.every(id => followedRenders.has(id))) return;
  ids.forEach(id => followedRenders.add(id));
  let jobs;
  for (;;) {
    try { jobs = await Promise.all(ids.map(id => api('GET', `/api/job/${id}`))); }
    catch (e) { await new Promise(r => setTimeout(r, 4000)); continue; }
    renderBarFrom(jobs);
    if (!jobs.some(j => j.status === 'queued' || j.status === 'running')) break;
    await new Promise(r => setTimeout(r, 3000));
  }
  try { await renderLanded(jobs.flatMap(j => j.numbers || []), (jobs[0] || {}).project); } catch (e) { /* the next load shows it */ }
}

// While a render runs, the buttons that would start another one or wipe
// its script are off. The top Render video button would have cancelled it.
function setRenderBusy(on) {
  const clear = document.getElementById('manage-clear-btn');
  if (clear) clear.disabled = on;
  document.querySelectorAll('[data-tp="run"]').forEach(b => {
    if (on && !b.dataset.label) b.dataset.label = b.textContent;
    b.disabled = on;
    b.textContent = on ? 'Rendering...' : (b.dataset.label || b.textContent);
    if (!on) delete b.dataset.label;
  });
}

// Whether ANY row in the selection has a genuinely blank required field
// -- the primary button's whole decision: "Auto-generate missing
// content" (true here) vs "Render video" (false -- nothing left to
// fill in, though there may still be an unsaved edit to a field that's
// already filled in; runManageVideoGen saves that itself before
// rendering). That distinction matters because an edited-but-complete
// selection must NOT say "Auto-generate missing content" -- nothing is
// actually missing, and nothing will actually be AI-composed.
function manageSelectionHasMissingContent(selected) {
  return selected.some(row => {
    const tr = document.querySelector(`tr[data-number="${row.number}"]`);
    if (!tr) return false;
    const current = readManageRow(tr);
    return specHasMissingContent(current) || kfHasMissingContent(row, current);
  });
}

// Recomputes the primary button's label/mode from the CURRENT selection
// and form state -- called after every table (re)render and, via the
// delegated input/change listener in renderManageTable, after every
// checkbox toggle, filter change, or cell edit, so it never shows a
// stale mode. Never overrides an active-job Cancel state (pollManageJobs
// owns the button entirely while a job is running -- see its own
// dataset.activeJobIds check).
//
// Shows/hides each row's own "Revert row" button based on whether
// there's actually anything to revert right now -- per explicit
// feedback, a visible button that just alerts "nothing to revert" is
// worse than no button at all. Recomputed on the same triggers as
// updateManagePrimaryButton (every table render, every checkbox/filter/
// cell-edit event) so it never shows a stale state -- e.g. right after
// a fresh Auto-generate it appears (a snapshot now exists), and right
// after Revert restores/reloads it disappears again (nothing left to
// undo until the next save).
//
// "Save text" follows the same rule, minus the snapshot: it's only there
// while something typed is still unsaved.
function updateManageRevertButtons() {
  const edited = new Set(manageEditedNumbers());
  document.querySelectorAll('.mf-revert-btn').forEach(btn => {
    const number = parseInt(btn.dataset.number, 10);
    const hasSnapshot = !!(state.manageRowSnapshots && state.manageRowSnapshots[number]);
    btn.style.display = (edited.has(number) || hasSnapshot) ? '' : 'none';
  });
  document.querySelectorAll('.mf-save-text-btn').forEach(btn => {
    btn.style.display = edited.has(parseInt(btn.dataset.number, 10)) ? '' : 'none';
  });
  const saveAll = document.getElementById('manage-save-text-btn');
  if (saveAll) {
    saveAll.style.display = edited.size ? '' : 'none';
    saveAll.textContent = edited.size > 1 ? `Save text (${edited.size} rows)` : 'Save text';
  }
}

// Every loaded row with typed, unsaved edits -- ticked or not, filtered
// out or not. The checkboxes choose what gets generated or rendered; text
// someone typed should never be left behind because a box wasn't ticked.
function manageEditedNumbers() {
  return (state.manageRows || []).filter(r => {
    const tr = document.querySelector(`tr[data-number="${r.number}"]`);
    return tr && rowHasUnsavedChanges(r, tr);
  }).map(r => r.number);
}

// "Save text" -- writes what's typed and does nothing else: no AI call
// (text_only makes the server refuse a blank field rather than compose
// it) and no render. Before this existed the only way to save a complete
// row was Render video, so fixing a typo in a description meant
// re-rendering the video.
//
// Leaves the row's DOM alone instead of reloading the table, so the
// scroll position and any "AI direction" note stay put.
async function saveManageText(numbers) {
  const jobs = numbers.map(number => {
    const row = state.manageRows.find(r => r.number === number);
    const current = readManageRow(document.querySelector(`tr[data-number="${number}"]`));
    return { number, row, current, kfDirty: kfFieldsDirty(row, current) };
  });
  // Neither of these is obvious from a button called "Save text".
  const titles = await askAboutTitles(jobs.map(j => j.row));
  if (!titles) return;
  const keep = await askAboutPictures(sameVideo(jobs.map(j => j.row), titles));
  if (!keep) return;

  const buttons = [...document.querySelectorAll('.mf-save-text-btn, #manage-save-text-btn')];
  buttons.forEach(b => { b.disabled = true; });
  const saved = [], failed = [];
  try {
    for (const { number, row, current, kfDirty } of jobs) {
      const body = { project: state.project, number, type: current.type, workflow_id: current.workflow_id, text_only: true };
      let error = '', wrote = false;
      try {
        if (specFieldsDirty(row, current)) {
          const r = await api('POST', '/api/manage/spec', { ...body, fields: current.fields, note: '', script_format: current.script_format, script_source: current.script_source, title_choice: titles[number] });
          if (r.ok) wrote = true; else error = r.log;
        }
        if (!error && kfDirty) {
          const r = await api('POST', '/api/manage/keyframes', { ...body, fields: current.kfFields, keep_pictures: keep[number] || [] });
          if (r.ok) wrote = true; else error = r.log;
        }
        if (wrote) {
          state.manageRowSnapshots[number] = row;
          const data = takeWorkflows(await api('GET', `/api/manage-rows?project=${encodeURIComponent(state.project)}&numbers=${number}`));
          keepFreshRow(data.rows[0]);
          if (kfDirty && !error) renderManageRowSlots(number);
        }
      } catch (e) { error = e.message; }
      if (error) failed.push(error.replace(/^\[dream_step\] /gm, '').trim());
      else saved.push(number);
    }
  } finally {
    buttons.forEach(b => { b.disabled = false; });
    updateManagePrimaryButton();
    updateManageRevertButtons();
  }
  await showTitleChoices(titles);
  const onYouTube = saved.filter(n => state.manageRows.find(r => r.number === n).uploaded);
  document.getElementById('manage-results').innerHTML = `<div class="card">
    ${saved.length ? `<div>Saved #${fmtRanges(saved)}. Nothing was rendered and the AI was not used. ${esc(titleChoicesText(titles, saved))}</div>` : ''}
    ${onYouTube.length ? `<div class="muted mt-2">#${fmtRanges(onYouTube)} ${onYouTube.length === 1 ? 'is' : 'are'} already on YouTube. ${document.getElementById('tp-yt-update') && !document.getElementById('tp-yt-update').hidden ? 'Update YouTube sends the change there.' : 'To change the text there too, use Update metadata in the Upload tab.'}</div>` : ''}
    ${failed.map(f => `<div class="mt-2">${esc(f)}</div>`).join('')}
  </div>`;
}

function updateManagePrimaryButton() {
  const btn = document.getElementById('manage-run-video-btn');
  document.querySelectorAll('#tale-page .tp-format').forEach(showScriptFormat);
  if (!btn || btn.dataset.activeJobIds) return;
  try {
    const selected = manageSelectedRows();
    // Empty selection reads as "render" (the neutral/default label,
    // matches this button's pre-consolidation default) rather than
    // "generate" -- selected.length===0 short-circuiting to that would
    // be a misleading label for a state where clicking it just alerts
    // "no rows selected" anyway.
    //
    // Only a genuinely MISSING field earns the "generate" label -- a
    // row that's fully filled in but has an unsaved manual edit still
    // reads as "render" here; runManageVideoGen saves any such dirty
    // rows itself before it actually renders (nothing there needs AI
    // generation, so there's nothing wrong with folding that save
    // silently into the render click instead of making the human do it
    // as a separate step first).
    const mode = (selected.length > 0 && manageSelectionHasMissingContent(selected)) ? 'generate' : 'render';
    btn.dataset.mode = mode;
    btn.textContent = mode === 'render' ? 'Render video' : 'Auto-generate missing content';
    // Its help says what a tap does now, not both modes.
    const help = document.getElementById('manage-run-help');
    if (help) help.title = mode === 'render'
      ? 'Renders the current video.'
      : 'Writes the empty fields with AI.';
    // New motion only changes a re-render, so it shows only when one of
    // the selected Tales already has a video.
    const seed = document.getElementById('manage-new-seed-label');
    if (seed) seed.hidden = !(mode === 'render' && selected.some(r => r.rendered));
  } catch (e) {
    // Never leave the button silently stuck on a stale label if this
    // throws for some row shape not anticipated here -- surface it in
    // the console so it's actually diagnosable instead of just "the
    // button didn't update and nobody knows why."
    console.error('updateManagePrimaryButton failed:', e);
  }
}

// The one button does triple duty: "Auto-generate missing content" or
// "Render video" depending on manageSelectionHasMissingContent (see
// updateManagePrimaryButton), or "Cancel" while a job it started is
// active (pollManageJobs flips its text/data-active-job-ids while
// active) -- dispatches to whichever action actually applies right now
// instead of separate buttons for each.
async function handleManagePrimaryClick() {
  const btn = document.getElementById('manage-run-video-btn');
  if (btn.dataset.activeJobIds) { await cancelVideoGenJobs(); return; }
  const selected = manageSelectedRows();
  if (!selected.length) { alert('No rows selected (untick the header checkbox to deselect all, or tick at least one row).'); return; }
  if (btn.dataset.mode === 'generate') {
    const numbers = fmtRanges(selected.map(r => r.number));
    if (!await confirmModal(`Write the empty fields of #${numbers} with AI? Filled fields stay as they are.`)) return;
    await runManageSave(selected);
  } else {
    await runManageVideoGen(selected);
  }
}

async function cancelVideoGenJobs() {
  const btn = document.getElementById('manage-run-video-btn');
  const jobIds = JSON.parse(btn.dataset.activeJobIds || '[]');
  if (!jobIds.length) return;
  btn.disabled = true;
  btn.textContent = 'Cancelling...';
  // pollManageJobs's own already-running poll loop picks up the resulting
  // failed/"Cancelled by user" status on its next tick (within 2s) and
  // restores the button from there -- nothing else to do here.
  await Promise.all(jobIds.map(id => api('POST', `/api/job/${id}/cancel`, {}).catch(() => {})));
}

// What a render draws before it films, and by whom: every slot that will be
// without a picture once the typed words are saved.
function picturesDrawnFirst(rows, keep) {
  return rows.map(row => {
    const current = readManageRow(document.querySelector(`tr[data-number="${row.number}"]`));
    const slots = current.slots;
    const going = slotsToRedraw(row, current).filter(s => !(keep[row.number] || []).includes(s));
    const missing = slots.filter(s => going.includes(s) || !slotHasPicture(row, s));
    if (!missing.length) return '';
    return `#${row.number} gets ${missing.length === 1 ? `a new ${SLOT_NAME[missing[0]]}` : `new pictures (${missing.map(s => SLOT_LETTER[s]).join(', ')})`} first, ` +
      `drawn with ${drawServiceText((state.drawWith || {}).default)}.`;
  }).filter(Boolean).join('\n');
}

async function runManageVideoGen(selected) {
  const numbers = selected.map(r => r.number);
  // Render reads the spec/keyframes actually saved on disk, not the
  // live form -- so a row that's fully filled in but has an unsaved
  // manual edit needs that edit written to disk before rendering can
  // possibly pick it up. Rather than making the human do that as its
  // own separate click (this button already only reaches this branch
  // once manageSelectionHasMissingContent is false, so nothing here
  // needs AI generation -- any save triggered below is a plain,
  // verbatim write of what's already in the form), fold it silently
  // into this same click. saveManageRowContent no-ops per row when
  // that row doesn't actually need it, so this is a harmless no-op
  // for rows with nothing to save.
  const dirtyNumbers = selected.filter(r => {
    const tr = document.querySelector(`tr[data-number="${r.number}"]`);
    return tr && rowHasUnsavedChanges(r, tr);
  }).map(r => r.number);
  // Always confirms what's about to happen, not just the destructive
  // (re-render) case -- explicit requirement: "On click a prompt for
  // what will be done and accept / cancel," for every render, not only
  // ones that overwrite something.
  if (!await comfyuiReady('A render waits up to 10 minutes for it, and carries on when it is back.',
                          document.getElementById('manage-run-video-btn'))) return;
  const titles = await askAboutTitles(selected);
  if (!titles) return;
  const keep = await askAboutPictures(sameVideo(selected, titles), 'this render draws');
  if (!keep) return;
  const alreadyRendered = sameVideo(selected, titles).filter(r => r.rendered).map(r => r.number);
  const saveNote = dirtyNumbers.length
    ? ` (unsaved edits to #${fmtRanges(dirtyNumbers)} are saved first)`
    : '';
  const newSeed = !!document.getElementById('manage-new-seed')?.checked;
  const seedNote = newSeed
    ? 'New seeds, so the motion will differ.'
    : 'Same seeds, so only your changes differ (tick New motion for different motion).';
  const firstTime = numbers.filter(n => !alreadyRendered.includes(n));
  const draws = picturesDrawnFirst(selected, keep);
  const message = (alreadyRendered.length
    ? `Render #${fmtRanges(alreadyRendered)} again${saveNote}? The new video replaces the current one. ${seedNote}` +
      (firstTime.length ? `\n\n#${fmtRanges(firstTime)} ${firstTime.length === 1 ? 'renders' : 'render'} for the first time.` : '')
    : `Render video for #${fmtRanges(numbers)}${saveNote}? This starts real GPU rendering. Continue?`) +
    (draws ? `\n\n${draws}` : '');
  // Asked fresh: the reserve may have changed since the page loaded. Only
  // videos a render will really replace (Active, with a file) can be kept.
  let replaced = [], limit = 0;
  if (alreadyRendered.length) {
    try {
      const data = await api('GET', `/api/videos?project=${encodeURIComponent(state.project)}`);
      limit = data.reserve_limit;
      replaced = data.videos.filter(v => v.location === 'active' && v.video_file && alreadyRendered.includes(v.number));
    } catch (e) { alert(e.message); return; }
  }
  let keepReserve = false;
  if (replaced.length && limit) {
    const answer = await renderConfirmModal(message, replaced, limit);
    if (!answer) return;
    keepReserve = answer.keep;
  } else if (!await confirmModal(message)) return;
  const btn = document.getElementById('manage-run-video-btn');
  btn.disabled = true;
  const originalLabel = btn.textContent;
  if (dirtyNumbers.length) {
    btn.textContent = 'Saving...';
    for (const number of dirtyNumbers) {
      const row = selected.find(r => r.number === number);
      const tr = document.querySelector(`tr[data-number="${number}"]`);
      let failed;
      try { failed = (await saveManageRowContent(row, tr, keep[number], titles[number])).filter(r => !r.ok).map(r => r.log).join('\n'); }
      catch (e) { failed = e.message; }
      if (failed) {
        btn.disabled = false;
        btn.textContent = originalLabel;
        alert(`Saving #${number} failed, render was not started: ${failed}`);
        return;
      }
    }
    await showTitleChoices(titles);
  }
  btn.textContent = 'Starting...';
  document.getElementById('manage-results').innerHTML =
    `<div class="card"><span class="mf-spinner"></span><span class="badge">working</span> starting render(s)...</div>`;
  const numbersStr = numbers.join(',');
  // New videos and re-renders are two jobs; each route takes the numbers
  // that are its own and answers without a job when there are none.
  const jobIds = [], refused = [];
  for (const [route, options] of [['generate', {}], ['rework', { new_seed: newSeed, keep_reserve: keepReserve }]]) {
    try {
      const { job_id } = await api('POST', `/api/${route}`, { project: state.project, numbers: numbersStr, type: '', ...options });
      if (job_id) jobIds.push(job_id);
    } catch (e) { refused.push(e.message); }
  }
  if (refused.length || !jobIds.length) alert(refused.join('\n') || `Nothing was started: #${fmtRanges(numbers)} has no script to render.`);
  if (!jobIds.length) {
    document.getElementById('manage-results').innerHTML = '';
    btn.disabled = false;
    btn.textContent = originalLabel;
    return;
  }
  // One render at a time: a forgotten tick would quietly re-roll the next take too.
  const seedBox = document.getElementById('manage-new-seed');
  if (seedBox) seedBox.checked = false;
  pollManageJobs(jobIds, btn, originalLabel);
}

// "Clear content" -- wipes spec content for the selected+visible rows
// back to blank, ready for a completely fresh generation next time
// "Auto-generate missing content" runs on them. Never touches an
// already-rendered video (see clear_spec_content's own docstring) --
// always confirms first regardless, since it's still discarding
// whatever content is currently there.
async function runManageClearContent() {
  const selected = manageSelectedRows();
  if (!selected.length) { alert('No rows selected (untick the header checkbox to deselect all, or tick at least one row).'); return; }
  const numbers = selected.map(r => r.number);
  if (!await confirmModal(
    `Delete the script of #${fmtRanges(numbers)}? The idea stays, so the script can be written again. ` +
    `Videos are not touched. A copy of the old script is kept, and the pictures are kept as previous images.`)) return;
  const btn = document.getElementById('manage-clear-btn');
  btn.disabled = true;
  const originalLabel = btn.textContent;
  btn.textContent = 'Clearing...';
  try {
    await api('POST', '/api/manage/clear-content', { project: state.project, numbers });
    // Any save-snapshot recorded for these rows is now stale (it would just re-clear an
    // already-blank row if used, which is exactly the "Revert row stays
    // visible but doing nothing" bug this fixes), so drop it here too.
    if (state.manageRowSnapshots) {
      numbers.forEach(n => { delete state.manageRowSnapshots[n]; });
    }
  } catch (e) {
    alert(e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = originalLabel;
  }
  await loadManageTable();
}

// Why a job failed, in front of its raw log: the job's own error, which
// dream_step words for a human (RenderFailed, SystemExit). Where the fix is
// one tap away, the tap is offered; otherwise the way to the Tale.
function renderFailureCallout(log, error) {
  // Two jobs run for one click (generate and rework), so a reason can come twice.
  const reasons = [...new Set(error.split('\n').map(l => l.replace(/^\[\w+\] /, '').trim()).filter(Boolean))];
  const said = log.split('\n').filter(l => l.includes('] >>> ')).map(l => l.replace(/^.*?\] >>>\s*/, '').trim());
  const cancelled = reasons.length > 0 && reasons.every(r => r === 'Cancelled by user');
  let lines = reasons;
  if (cancelled) {
    lines = said.filter(l => l.startsWith('cancelled.')).map(l => 'C' + l.slice(1));
    if (!lines.length) lines = ['Cancelled.'];
  } else if (reasons.every(r => r.startsWith('See log above'))) {
    lines = said.length ? said : log.split('\n').filter(l => l.trim() && !l.includes('] [comfyui] ')).slice(-1);
  }
  const text = lines.join(' ');
  const fault = /(^|was not rendered: )[A-Z]\w*(Error|Exception): /.test(text)
    ? '<div class="mt-4">This looks like a fault in the tool, not in your input. The log below says where.</div>' : '';
  const numberMatch = text.match(/#(\d+)/);
  const number = numberMatch ? parseInt(numberMatch[1], 10) : null;
  const actions = [];
  if (number !== null && /no keyframe images found|no first image found/.test(text)) {
    actions.push(`<button type="button" onclick="generateKeyframesForRow(${number})">Describe them with AI</button>`);
  }
  if (!cancelled && number !== null) {
    actions.push(`<button type="button" onclick="jumpToManageRow(${number})">Go to #${number}</button>`);
  }
  return `<div class="mf-failure-callout">
    ${lines.map(l => `<div>${esc(l)}</div>`).join('<hr style="margin:0.4rem 0;border-color:var(--border-soft)">')}
    ${fault}
    ${actions.length ? `<div class="mt-5 row">${actions.join('')}</div>` : ''}
  </div>`;
}

// What a save did: the outcome, and the log folded under it. The log holds
// everything sent to the AI and its answers, so it is there after a failure
// without asking for it beforehand.
function saveResultsHtml(results) {
  if (!results.length) return '<div class="card">Nothing changed.</div>';
  const failed = results.filter(r => !r.ok);
  const log = results.map(r => r.log).filter(Boolean).join('\n\n');
  return `<div class="card">
    <div class="row"><span class="badge ${failed.length ? 'badge-danger' : 'badge-ok'}">${failed.length ? 'failed' : 'done'}</span>
      <span class="muted">${esc((failed.length ? failed : results).map(r => r.what).join(', '))}</span></div>
    ${failed.length ? renderFailureCallout(failed.map(r => r.log).join('\n'), 'See log above') : ''}
    ${logHtml(log)}
  </div>`;
}

function logHtml(text, open = false) {
  return text ? `<details class="mf-log"${open ? ' open' : ''}><summary>Log</summary><pre>${esc(text)}</pre></details>` : '';
}

// Scrolls a manage-table row into view and briefly highlights it -- the
// generic fallback action every failure callout can offer even when
// there's no one-click fix, since "go look here" is still real help.
function jumpToManageRow(number) {
  const tr = document.querySelector(`tr[data-number="${number}"]`);
  if (!tr) { alert(`#${number} isn't currently loaded in the table above -- load it first.`); return; }
  if (phoneLayout.matches) setManageRowOpen(number, true);
  tr.scrollIntoView({behavior: 'smooth', block: phoneLayout.matches ? 'start' : 'center'});
  tr.classList.add('mf-row-flash');
  setTimeout(() => tr.classList.remove('mf-row-flash'), 2000);
}

// The concrete "yes, do it" action behind the most common guided refusal
// (missing fml2v keyframe prompts / i2v image prompt) -- saves just this
// one row directly, which auto-composes the missing keyframe prompt(s)
// since they're blank (see write_row_keyframes), so a human doesn't have
// to find and click through the UI by hand after already having been
// told exactly what's needed.
async function generateKeyframesForRow(number) {
  const tr = document.querySelector(`tr[data-number="${number}"]`);
  if (!tr) { alert(`#${number} isn't currently loaded in the table above -- load it first.`); return; }
  tr.scrollIntoView({behavior: 'smooth', block: 'center'});
  const row = state.manageRows.find(r => r.number === number);
  if (!row) return;
  const titles = await askAboutTitles([row]);
  if (!titles) return;
  const keep = await askAboutPictures(sameVideo([row], titles));
  if (!keep) return;
  const results = await saveManageRowContent(row, tr, keep[number], titles[number]);
  await showTitleChoices(titles);
  await loadManageTable();
  const resultsEl = document.getElementById('manage-results');
  if (resultsEl) resultsEl.innerHTML = saveResultsHtml(results);
}

// One combined card/log instead of one per job (generate + rework are
// dispatched separately since each only picks up the numbers valid for
// it, but that's an implementation detail -- showing two boxes side by
// side, often with one empty, just looked like noise). A spinner stands
// in for "still going" instead of only text, and the log is one
// continuously-scrolling <pre> that grows as new lines arrive.
function showJobsCard(jobs, note = '') {
  const active = jobs.filter(j => j.status === 'queued' || j.status === 'running');
  const failed = jobs.filter(j => j.status === 'failed');
  const overallStatus = active.length ? (active.some(j => j.status === 'running') ? 'running' : 'queued')
    : failed.length ? 'failed' : 'done';
  // ComfyUI is one shared global resource, not one per job -- when
  // "Render video" dispatches both /api/generate and /api/rework for the
  // same numbers (each self-filters to what it applies to, see
  // h_generate_or_rework), both jobs' /api/job polls report the SAME
  // ComfyUI queue state, which without dedup showed as the identical
  // line twice, joined by " | ".
  //
  // percent/step here is the CURRENT node's own local progress (e.g. the
  // base sampler's 6/8) -- exactly what ComfyUI's own console shows for
  // whatever it's doing right now, nothing more. Tried computing a
  // whole-graph percent from finished-node-count instead; confirmed wrong
  // (2026-08-08, real render): the i2v graph has ~47 nodes but only 2 do
  // any real work (the two sampler stages) -- the other ~45 are instant
  // loaders/math/primitives that all finish in the first second, so
  // finished/total shot to ~95%+ immediately and sat there for the whole
  // multi-minute render. Labeled "current stage" here, not "overall", so
  // it resetting per stage (same as ComfyUI's own display does) isn't
  // mistaken for the render restarting -- elapsedText below is what
  // actually answers "how far in am I," monotonically.
  // j.stage: which GRAPH is actually queued right now (drawing a picture,
  // or making the video, with the workflow's name) --
  // see _LiveLog.write()'s "[generate_dream] stage: ..." parsing. Pulled
  // out to ONE shared value (not embedded per-job before the dedup below)
  // -- "Render video" dispatches both a generate AND a rework job for the
  // same numbers (see the comment above), and only the one actually doing
  // something ever sets a stage; embedding it inline made the otherwise-
  // identical comfy strings differ by just this, so the same status
  // printed twice instead of deduping into one line.
  const stage = jobs.map(j => j.stage).find(Boolean);
  // current_number: which Tale in a multi-number batch is actually being
  // worked on right now (see _LiveLog.write()'s "[dream_step] rendering
  // #N via render_dream.py" parsing) -- j.numbers is the whole batch and
  // doesn't change as it works through them, so without this the status
  // line couldn't say which one was in flight.
  const currentNumber = jobs.map(j => j.current_number).find(n => n !== undefined && n !== null);
  const numberText = currentNumber !== undefined ? `#${currentNumber}: ` : '';
  const comfy = [...new Set(jobs.map(j => {
    if (!j.comfyui || j.comfyui === 'idle' || j.comfyui === 'unknown') return '';
    const step = j.percent !== undefined ? `${j.percent}% (step ${j.step} of ${j.total_steps})` : '';
    const now = j.comfyui === 'rendering' ? [j.node, step].filter(Boolean).join(', ') : '';
    const what = stage ? stage[0].toUpperCase() + stage.slice(1) : `ComfyUI: ${j.comfyui}`;
    return `${numberText}${what}.${now ? ` Now: ${now}.` : ''}${j.queue_pending ? ` ${j.queue_pending} queued.` : ''}`;
  }).filter(Boolean))].join(' | ');
  // While ComfyUI is down its own status is "unknown", which shows nothing.
  const waiting = active.some(j => j.stage === 'waiting for ComfyUI')
    ? 'ComfyUI is not answering. Waiting for it, then this carries on.' : '';
  // Two jobs at once both hear the one ComfyUI: its lines come from the first.
  // Pictures are drawn one after another, so the same line twice was said twice.
  const comfyLine = l => l.includes('] [comfyui] ') && l.replace(/^\[[\d:]+\] /, '');
  const heard = new Set();
  const combinedLog = jobs.map(j => {
    const lines = (j.log || '').split('\n').filter(l => j.kind === 'picture' || !heard.has(comfyLine(l)));
    lines.map(comfyLine).filter(Boolean).forEach(l => heard.add(l));
    return lines.join('\n');
  }).filter(Boolean).join('\n');
  const combinedError = jobs.map(j => j.error).filter(Boolean).join('\n');
  const spinner = active.length ? '<span class="mf-spinner"></span>' : '';
  const slow = active.map(j => j.slow).find(Boolean);
  const elapsedJob = jobs.find(j => j.elapsed_s !== undefined && j.elapsed_s !== null);
  const elapsedText = elapsedJob
    ? `${Math.floor(elapsedJob.elapsed_s / 60)}m ${elapsedJob.elapsed_s % 60}s elapsed` : '';
  // Percent-filled for the CURRENT STAGE once we have a real step/max from
  // ComfyUI (honest now that it's labeled "current stage", not "overall" --
  // see the whole-graph-percent postmortem above); indeterminate only as a
  // fallback before the first progress_state event arrives (e.g. still in
  // the model-loading phase, nothing to show a real percent for yet).
  const percentJob = jobs.find(j => j.comfyui === 'rendering' && j.percent !== undefined);
  const progressBar = percentJob
    ? `<div class="mf-progress-bar"><div class="mf-progress-bar-fill" style="width:${percentJob.percent}%"></div></div>`
    : (active.length && jobs.some(j => j.comfyui === 'rendering')
        ? `<div class="mf-indeterminate-bar"><div></div></div>` : '');
  const statusBadgeClass = overallStatus === 'done' ? 'badge-ok'
    : overallStatus === 'failed' ? 'badge-danger' : 'badge-warn';
  const failureCallout = overallStatus === 'failed' ? renderFailureCallout(combinedLog, combinedError) : '';
  const resultsEl = document.getElementById('manage-results');
  const isOpen = !!(resultsEl && resultsEl.querySelector('details.mf-log[open]'));
  const logBlock = logHtml(combinedLog + (combinedError ? `\n\nERROR:\n${combinedError}` : ''), isOpen);
  const html = `<div class="card">
    <div class="row">${spinner}<span class="badge ${statusBadgeClass}">${esc(overallStatus)}</span>${waiting || comfy ? `<span class="muted">${esc(waiting || comfy)}</span>` : ''}${elapsedText ? `<span class="muted">${esc(elapsedText)}</span>` : ''}</div>
    ${progressBar}
    ${slow ? `<p class="mf-slow" role="status">${esc(slow)}</p>` : ''}
    ${note.trim() ? `<p>${esc(note)}</p>` : ''}
    ${failureCallout}
    ${logBlock}
  </div>`;
  applyResultsHtmlFollowingLogTail(resultsEl, html);
  return html;
}

async function pollManageJobs(jobIds, btn, originalLabel) {
  const jobs = await Promise.all(jobIds.map(id => api('GET', `/api/job/${id}`)));
  const active = jobs.filter(j => j.status === 'queued' || j.status === 'running');
  // The button's text follows the job at every poll -- setting it once
  // ("Starting...") and never touching it again would be misleading for
  // renders that run minutes, since it would keep saying "Starting..."
  // long after ComfyUI is actually rendering.
  //
  // While active, the button is a real Cancel button, so there's a way
  // to stop a render short of killing processes by hand outside the
  // tool. Enabled (not disabled) and the active job ids are stashed on the
  // button itself (data-active-job-ids) for handleManagePrimaryClick to
  // find; cleared once the job leaves the active set below.
  if (btn && active.length) {
    btn.disabled = false;
    btn.textContent = 'Cancel';
    btn.classList.remove('btn-primary');
    btn.classList.add('btn-danger');
    // jobs and jobIds are parallel arrays (Promise.all preserves order,
    // see the jobIds.map(...) call above) -- index-match instead of an
    // object-identity lookup.
    btn.dataset.activeJobIds = JSON.stringify(
      jobIds.filter((id, i) => jobs[i].status === 'queued' || jobs[i].status === 'running'));
  }
  const rendering = jobs.some(j => j.kind === 'generate' || j.kind === 'rework');
  if (rendering) { renderBarFrom(jobs); setRenderBusy(active.length > 0); }
  const html = showJobsCard(jobs);
  if (active.length) {
    setTimeout(() => pollManageJobs(jobIds, btn, originalLabel), 2000);
  } else {
    if (btn) {
      btn.disabled = false; btn.textContent = originalLabel; delete btn.dataset.activeJobIds;
      btn.classList.remove('btn-danger'); btn.classList.add('btn-primary');
    }
    await refreshStatusCounts();
    const numbers = jobs.flatMap(j => j.numbers || []);
    const open = state.tales && state.tales.open;
    if (state.view === 'tales' && inNewShell()) {
      try { await renderLanded(numbers, (jobs[0] || {}).project); } catch (e) { /* the next load shows it */ }
      // The editor shows what the render drew, unless it is another video's
      // by now, or holds an edit not saved yet.
      if (!document.getElementById('manage-table-wrap') || manageEditedNumbers().length
          || (open !== 'review' && !numbers.includes(open))) return;
      await loadManageTable({ quiet: true });
    } else {
      renderSidebar();
      // loadManageTable() rebuilds #manage-results too -- reapply the final
      // job outcome after the reload so it isn't wiped by it.
      await loadManageTable();
    }
    const finalEl = document.getElementById('manage-results');
    applyResultsHtmlFollowingLogTail(finalEl, html);
  }
}

// The log follows its newest line. A click into it, or scrolling up, holds it
// still for reading and copying; a click outside, or scrolling back down,
// goes on with the newest line.
const logHold = {pre: null, clicked: false, text: null};
const logAtEnd = pre => pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
function holdLog(pre, clicked) {
  if (logHold.pre !== pre) Object.assign(logHold, {pre, clicked: false, text: null});
  logHold.clicked = logHold.clicked || clicked;
  pre.parentElement.classList.add('held');
}
function releaseLog() {
  const {pre, text} = logHold;
  Object.assign(logHold, {pre: null, clicked: false, text: null});
  if (!pre) return;
  pre.parentElement.classList.remove('held');
  if (text !== null) pre.textContent = text;
  pre.scrollTop = pre.scrollHeight;
}
document.addEventListener('pointerdown', e => {
  const pre = e.target.closest && e.target.closest('details.mf-log > pre');
  if (pre) holdLog(pre, true); else releaseLog();
}, true);
// Neither of these bubbles, so they are caught on the way down.
document.addEventListener('scroll', e => {
  const pre = e.target;
  if (!pre.matches || !pre.matches('details.mf-log > pre') || !pre.clientHeight) return;
  if (!logAtEnd(pre)) holdLog(pre, false);
  else if (logHold.pre === pre && !logHold.clicked) releaseLog();
}, true);
document.addEventListener('toggle', e => {
  const pre = e.target.matches && e.target.matches('details.mf-log[open]') && e.target.querySelector('pre');
  if (pre && logHold.pre !== pre) pre.scrollTop = pre.scrollHeight;
}, true);

// Every poll brings the whole card again. The log's box stays the same one:
// a new box starts at its top, and loses what is selected in it.
function applyResultsHtmlFollowingLogTail(container, html) {
  if (!container) return;
  const fresh = document.createElement('div');
  fresh.innerHTML = html;
  const log = container.querySelector('details.mf-log');
  const next = fresh.querySelector('details.mf-log');
  if (!log || !next) {
    if (log && logHold.pre && log.contains(logHold.pre)) releaseLog();
    container.innerHTML = html;
    const pre = container.querySelector('details.mf-log > pre');
    if (pre) pre.scrollTop = pre.scrollHeight;
    return;
  }
  const card = log.parentElement;
  [...card.childNodes].forEach(n => { if (n !== log) n.remove(); });
  let above = true;
  for (const n of [...next.parentElement.childNodes]) {
    if (n === next) above = false;
    else if (above) card.insertBefore(n, log);
    else card.append(n);
  }
  const pre = log.querySelector('pre');
  const text = next.querySelector('pre').textContent;
  if (logHold.pre === pre) { logHold.text = text; return; }
  if (pre.textContent !== text) pre.textContent = text;
  pre.scrollTop = pre.scrollHeight;
}

function showResult(html) {
  document.getElementById('results').innerHTML = `<div class="card">${html}</div>`;
}

// Split out of the upload call (pbConfirmUpload) so a resolved stop (a confirmed rename, a
// resend, a metadata-only push) can resume the rest of the batch by
// re-calling this. Always resumes with pending_confirmation's own
// "remaining_numbers" (see do_upload's docstring), NEVER the original
// numbersStr again -- numbers before the stopping point may have
// already succeeded in an earlier call and are now published, so
// resuming the full original list would immediately re-trigger an
// "already published" stop on each of them right back.
async function runUploadNumbers(numbersStr, force, answers) {
  const { job_id: id } = await api('POST', '/api/upload', { project: state.project, numbers: numbersStr, force, answers });
  const results = document.getElementById('results');
  if (results) results.innerHTML = '';    // an answered question
  await followUpload(id);
}

// What the upload stopped to ask (do_upload's pending_confirmation).
async function askAboutUpload(job) {
  const pc = job.pending_confirmation;
  if (!pc) return;
  if (pc.conflict) { await handleUploadConflict(pc, job.force); return; }
  // These answer under the page.
  publishPage.showResults = Date.now();
  if (pc.diagnose) await handleUploadMismatch(pc);
  else if (pc.already_published) handleUploadAlreadyPublished(pc);
  else if (pc.upload_limit) handleUploadLimit(pc);
  pbShowResults();
}

// YouTube's own account-level upload cap, not a failure of this tool
// (see do_upload's own comment) -- offers retry-now (hits the same
// wall immediately if the cap hasn't actually lifted, but harmless to
// try) or scheduling an unattended auto-retry after a human-chosen
// delay. Never schedules anything on its own.
function handleUploadLimit(pc) {
  const remaining = pc.remaining_numbers.join(',');
  document.getElementById('results').innerHTML = `<div class="card">
    <p>#${pc.number} hit YouTube's upload limit. Not a failure of this tool -- ${esc(pc.upload_limit.error)}</p>
    <div class="gap-5 items-center row">
      <button onclick="runUploadNumbers('${remaining}', false)">Try again now</button>
      <label class="inline-flex items-center gap-3">Auto-retry in
        <input type="number" id="upload-retry-hours" value="24" min="1" style="width:4em"> hours</label>
      <button onclick="scheduleUploadRetry('${remaining}')">Schedule auto-retry</button>
    </div></div>`;
}

async function scheduleUploadRetry(remainingStr) {
  const hours = document.getElementById('upload-retry-hours').value;
  const numbers = remainingStr.split(',').map(Number);
  await api('POST', '/api/upload/schedule-retry', { project: state.project, numbers, hours });
  await refreshUploadRetryStatus();
}

async function cancelUploadRetry() {
  if (!await confirmModal('Cancel the scheduled auto-retry? Nothing will resume automatically until you upload again manually.')) return;
  await api('POST', '/api/upload/cancel-retry', { project: state.project });
  await refreshUploadRetryStatus();
}

async function dismissUploadRetryResult() {
  await api('POST', '/api/upload/dismiss-retry-result', { project: state.project });
  await refreshUploadRetryStatus();
}

// Called after loadUploadTab's own content is in place, and after
// scheduling/cancelling/dismissing -- keeps the banner in sync without
// requiring a full tab reload each time.
async function refreshUploadRetryStatus() {
  const el = document.getElementById('upload-retry-status');
  if (!el) return;
  let status;
  try { status = await api('GET', `/api/upload/retry-status?project=${encodeURIComponent(state.project)}`); }
  catch (e) { el.innerHTML = ''; return; }
  const parts = [];
  if (status.pending) {
    const when = new Date(status.pending.resume_at).toLocaleString();
    parts.push(`<div class="card">Auto-retry scheduled for #${status.pending.numbers.join(',')} at ${esc(when)}. ` +
      `<button onclick="cancelUploadRetry()">Cancel</button></div>`);
  }
  if (status.last_result) {
    const when = new Date(status.last_result.ran_at).toLocaleString();
    const outcomeText = {
      done: 'completed', needs_attention: 'stopped -- needs your input (open Upload to resolve)',
      limit_again: 'hit the same limit again (schedule still active)',
    }[status.last_result.outcome] || status.last_result.outcome;
    parts.push(`<div class="card">Last auto-retry (${esc(when)}): ${esc(outcomeText)}. ` +
      `<button onclick="dismissUploadRetryResult()">Dismiss</button><pre>${esc(status.last_result.log)}</pre></div>`);
  }
  el.innerHTML = parts.join('');
}

async function handleUploadMismatch(pc) {
  const d = pc.diagnose;
  const remaining = pc.remaining_numbers.join(',');

  if (d.status === 'mismatch') {
    // The one case safe to offer an automatic fix for -- exactly one
    // .mp4 sits in the expected folder, just under a different name, so
    // there's no ambiguity about which file is meant. Never renamed
    // silently; always asks first (per explicit requirement).
    const ok = await confirmModal(
      `#${pc.number}'s expected video file "${d.expected}" was not found in ${d.folder} -- ` +
      `"${d.found}" was found there instead. Rename "${d.found}" to "${d.expected}" and continue ` +
      `uploading (starting from #${pc.number})?`);
    if (ok) {
      const renamed = await api('POST', '/api/upload/rename-video', { project: state.project, number: pc.number });
      if (renamed.status !== 'ok') {
        showResult(`<pre>Rename did not go through as expected: ` +
          `${esc(JSON.stringify(renamed))}\n${esc(renamed.log || '')}</pre>`);
        return;
      }
      await runUploadNumbers(remaining, false);
    } else {
      showResult(`<pre>The video for #${pc.number} is missing and may need to ` +
        `be regenerated. Address by moving video "${d.found}" out of the Reviewed folder and ` +
        `reworking, or uploading the correct video to ${d.folder}/${d.expected}.</pre>`);
    }
  } else if (d.status === 'ambiguous') {
    // 2+ candidate files -- NOT safe to auto-pick one, so this only
    // ever informs, never offers a rename.
    showResult(`<pre>Multiple video files found in ${d.folder} for #${pc.number}, ` +
      `none named "${d.expected}": ${d.candidates.join(', ')}. Resolve manually by keeping only the ` +
      `correct one, named "${d.expected}", then try uploading again.</pre>`);
  }
}

// Another video on YouTube holds the number's place (dream_step.
// upload_conflicts). Nothing is chosen beforehand: one of the answers
// deletes a video for good.
async function handleUploadConflict(pc, force) {
  const n = pc.number, them = pc.conflict, one = them.length === 1;
  const rest = pc.remaining_numbers.filter(k => k !== n);
  const it = one ? 'it' : 'them';
  const out = them.find(c => c.gone_out);
  if (out) {
    const text = `#${n} was not uploaded. "${out.title}" has its place on YouTube and has already gone out, so it can't be replaced.`;
    if (!rest.length) await noticeModal(text);
    else if (await confirmModal(text, 'Go on with the others')) await runUploadNumbers(rest.join(','), force);
    return;
  }
  const list = them.map(c => `<li><span><a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.title)}</a></span>
    <span>${c.publish_at ? esc(fmtWhen(c.publish_at)) : 'private'}${c.here ? `, now #${c.here} here` : ''}</span></li>`).join('');
  const lost = them.filter(c => !c.local_copy).length;
  const warn = "This can't be undone." +
    (lost ? ` The server has no copy of ${one ? 'it' : `${lost} of them`}.` : ' The server keeps its copy.');
  const canRenumber = them.every(c => c.new_date);
  const choices = [
    canRenumber && ['renumber', `Give ${it} the new number and date: ${them.map(c => `#${c.here}, ${fmtWhen(c.new_date)}`).join(' and ')}`],
    ['delete', `Delete ${it} from YouTube and put #${n} there`],
    ['skip', `Leave ${it} there and don't upload #${n}`],
  ].filter(Boolean);
  const labels = { renumber: 'Renumber and upload', delete: 'Delete and replace', skip: rest.length ? 'Skip and go on' : 'Don\'t upload' };
  const chosen = overlay => (overlay.querySelector('input[name="uc"]:checked') || {}).value;
  const action = await pbSheet(`#${n}'s place on YouTube is taken`,
    `<ul class="pb-sheet-list">${list}</ul>
     <fieldset class="cp-field cp-set cp-ticks"><legend class="cp-label">What should happen to ${it}?</legend>
       ${choices.map(([v, label]) => `<label><input type="radio" name="uc" value="${v}">${esc(label)}</label>`).join('')}
     </fieldset>
     <p class="mf-choice-note is-warn" id="uc-warn" hidden>${esc(warn)}</p>`,
    'Continue', overlay => chosen(overlay) || { error: 'Choose one.' }, overlay => {
      overlay.querySelector('#uc-warn').hidden = chosen(overlay) !== 'delete';
      overlay.querySelector('.cp-sheet-error').hidden = true;
      overlay.querySelector('[data-act="ok"]').textContent = labels[chosen(overlay)] || 'Continue';
    });
  if (!action) return;   // the log says where it stopped
  if (action === 'skip') {
    if (rest.length) await runUploadNumbers(rest.join(','), force);
    return;
  }
  await runUploadNumbers(pc.remaining_numbers.join(','), force, { [n]: { action, ids: them.map(c => c.id) } });
}

// The reactive choice for a number Upload found already published --
// no upfront "force" checkbox to predict in advance; plain Upload just
// stops here and asks. resendUpload/metadataOnlyUpload are the two
// buttons rendered into the results panel below.
async function handleUploadAlreadyPublished(pc) {
  const remaining = pc.remaining_numbers.join(',');
  const ap = pc.already_published;
  document.getElementById('results').innerHTML = `<div class="card">
    <p>#${pc.number} already exists at <a href="${esc(ap.url)}" target="_blank">${esc(ap.url)}</a>.</p>
    <div class="gap-5 row">
      ${ap.gone_out ? '' : `<button onclick="resendUpload('${remaining}')">Resend (file + metadata)</button>`}
      <button onclick="metadataOnlyUpload(${pc.number}, '${remaining}')">Metadata only</button>
    </div></div>`;
}

async function resendUpload(remainingStr) {
  // Genuinely deletes the currently-live video before uploading the
  // replacement -- a real, irreversible destructive action, always
  // confirmed, same as every other destructive action in this app
  // (Clear content, delete project, ...).
  if (!await confirmModal(
    `Resend #${remainingStr}? The current file and details are uploaded, then any of these already on YouTube ` +
    `is deleted there. This can't be undone.`)) return;
  try {
    await runUploadNumbers(remainingStr, true);
  } catch (e) { showResult(`<pre>ERROR: ${e.message}</pre>`); }
}

async function metadataOnlyUpload(number, remainingStr) {
  showResult('<span class="badge">working</span> updating metadata...');
  try {
    const data = await api('POST', '/api/upload/update-metadata', {
      project: state.project, numbers: String(number),
    });
    // Continue the rest of the batch (everything after this number)
    // the same way a confirmed rename does -- this one's resolved, on
    // to whatever's left.
    const rest = remainingStr.split(',').map(Number).filter(n => n !== number);
    if (rest.length) {
      await runUploadNumbers(rest.join(','), false);
    } else {
      state.status = await api('GET', `/api/status?project=${encodeURIComponent(state.project)}`);
      renderMenu('upload');
      showResult(`<pre>${esc(data.log)}</pre>`);
    }
  } catch (e) { showResult(`<pre>ERROR: ${e.message}</pre>`); }
}

// Two kinds of project: one that makes its videos here (ideas, scripts,
// rendering, on a schedule), and one that looks after a channel's videos
// made elsewhere, starting from the channel itself.
function showNewProject() {
  app.innerHTML = `<div class="card np-card"><h2>New project</h2>
    <div class="np-kind" role="radiogroup" aria-label="How the project starts">
      <label class="np-kind-opt"><input type="radio" name="np-kind" value="make" checked>
        <span><strong>Start a channel</strong><span class="muted">A new series, set up from scratch.</span></span></label>
      <label class="np-kind-opt"><input type="radio" name="np-kind" value="manage">
        <span><strong>Start from a channel</strong><span class="muted">Brings in its videos and numbers, then suggests the settings.</span></span></label>
    </div>
    <label>YouTube channel <input id="np-channel_handle" placeholder="youtube.com/@yourchannel or @yourchannel" autocapitalize="off" spellcheck="false"></label>
    <label><span id="np-name-label">Name</span> <input id="np-name"></label>
    <div class="np-make">
      <label>What to call each video <input id="np-episode_label" placeholder="Tale, Dream, Episode..."></label>
      <label>First upload date <input id="np-schedule_anchor_date" type="date"></label>
      <label>Days it publishes on (comma-separated) <input id="np-schedule_days" placeholder="Monday, Thursday"></label>
    </div>
    <div class="row gap-5">
      <button class="btn-primary" id="np-create" onclick="submitNewProject()">Create</button>
      <button onclick="renderProjectList()">Cancel</button>
    </div></div>`;
  const sync = () => {
    const channel = app.querySelector('input[name="np-kind"]:checked').value === 'manage';
    app.querySelector('.np-make').hidden = channel;
    document.getElementById('np-name').placeholder = channel ? "The channel's name" : '';
    document.getElementById('np-name-label').textContent = channel ? 'Name (optional)' : 'Name';
    document.getElementById('np-create').textContent = channel ? 'Continue' : 'Create';
  };
  app.querySelectorAll('input[name="np-kind"]').forEach(r => r.addEventListener('change', sync));
}
async function submitNewProject() {
  const kind = app.querySelector('input[name="np-kind"]:checked').value;
  const body = { kind };
  for (const id of ['name','channel_handle','episode_label','schedule_anchor_date','schedule_days']) {
    body[id] = document.getElementById(`np-${id}`).value.trim();
  }
  if (kind === 'manage') {
    // Only the channel is asked for: the name, the video name and the
    // schedule are worked out from the channel on the setup page, where
    // they can be changed before anything else is written.
    // Left blank, the project takes the channel's name once setup has read
    // it; until then the folder is called after the handle.
    const handle = (body.channel_handle.match(/@([\w.-]+)/) || [, body.channel_handle.replace(/^@/, '')])[1];
    body.name_from_channel = !body.name;
    body.name = body.name || handle;
    body.episode_label = 'Video';
    delete body.schedule_anchor_date; delete body.schedule_days;
  }
  try {
    await api('POST', '/api/new-project', body);
  } catch (e) { await noticeModal(e.message); return; }
  if (kind === 'manage') {
    await selectProject(body.name);
    openChannelSetup();
    return;
  }
  state.pendingNewProject = body.name;
  showCreativeDraftStep();
}

// ---- Set up from the channel (v1.10.0) -------------------------------------
// A project that starts from a channel asks only for its link. This page
// then brings in the videos, fetches their numbers and drafts a premise
// from the best of them, and shows every setting it worked out with the
// reason for it. Nothing beyond the import and the numbers is written
// until Set up project, and any field can be changed or redrafted first.
// Each step can run again safely (the import adds only what is new), so
// the page picks up where it left off.
const CS_STEPS = [
  ['connect', 'Connect YouTube'],
  ['import', 'Bring in the videos'],
  ['numbers', 'Fetch their numbers'],
  ['premise', 'Draft the premise'],
];

async function openChannelSetup() {
  if (!await leaveTaleOk()) return;
  setPhonePane('app');
  state.view = 'setup';
  renderMainNav();
  state.setup = { project: state.project, busy: null, error: null, done: {} };
  app.innerHTML = `<div class="card place-card cs-card" id="cs"><div class="muted">Loading...</div></div>`;
  window.scrollTo(0, 0);
  await loadChannelSetup();
}

async function loadChannelSetup() {
  const st = state.setup;
  // The sign-in is the new project's own: the light may still show the
  // project open before this one.
  const [proposal, analytics] = await Promise.all([
    checkHealth().then(() => api('GET', `/api/channel-setup?project=${encodeURIComponent(state.project)}`)),
    api('GET', `/api/youtube/analytics?project=${encodeURIComponent(state.project)}`).catch(() => ({})),
  ]);
  if (state.setup !== st) return;
  st.proposal = proposal;
  let h = null;
  try { h = health; } catch (e) { h = null; }
  st.done = {
    connect: !!(h && h.youtube && h.youtube.state === 'ok'),
    import: proposal.imported > 0,
    numbers: !!analytics.fetched_at,
    premise: !!proposal.draft,
  };
  if (!st.form) st.form = channelSetupForm(proposal);
  renderChannelSetup();
}

function channelSetupForm(p) {
  const f = p.fields || {}, d = p.draft || {};
  return {
    name: f.name || state.project, episode_label: f.episode_label || 'Video', make_videos: true,
    anchor_number: f.anchor_number || 1, anchor_date: f.anchor_date || '', days_of_week: f.days_of_week || [],
    time_of_day: f.time_of_day || '15:00', credit_dream_pipeline: true,
    premise: d.premise || '', genre: d.genre || '', style1: d.style1 || '', style2: d.style2 || '',
  };
}

function renderChannelSetup() {
  const st = state.setup, el = document.getElementById('cs');
  if (!st || !el) return;
  const p = st.proposal || {};
  const todo = CS_STEPS.filter(([k]) => !st.done[k]);
  const steps = CS_STEPS.map(([k, label]) => {
    const now = st.busy === k, done = st.done[k];
    const note = k === 'import' && done ? `${p.imported} videos` : k === 'premise' && done && p.draft ? `best ${p.draft.based_on} by ${p.draft.best_by.startsWith('stay') ? 'stay rate' : 'views'}` : '';
    return `<li class="cs-step${done ? ' is-done' : ''}${now ? ' is-now' : ''}">
      <span class="cs-dot" aria-hidden="true"></span><span>${label}</span>${note ? `<span class="muted">${esc(note)}</span>` : ''}${now ? '<span class="muted">working...</span>' : ''}</li>`;
  }).join('');
  const start = todo.length ? `
    <p class="cs-note">${st.done.connect ? '' : 'Connect first: the rest reads the channel. '}Reads the channel and asks the AI for a premise once. Nothing on YouTube changes.</p>
    ${st.error ? `<p class="cs-error">${esc(st.error)}</p>` : ''}
    <button type="button" class="btn-primary cs-go" data-cs-run ${st.busy ? 'disabled' : ''}>${!st.done.connect ? 'Connect YouTube' : st.busy ? 'Working...' : st.error ? 'Try again' : Object.values(st.done).some(Boolean) ? 'Continue' : 'Start'}</button>` : '';
  el.innerHTML = `
    <h2 class="place-title">Set up from ${esc(p.channel || 'the channel')}</h2>
    <ol class="cs-steps">${steps}</ol>${start}
    ${st.done.import ? channelSetupReviewHtml() : ''}`;
}

function csField(label, why, control) {
  return `<div class="cs-field"><label>${label}${control}</label>${why ? `<span class="cs-why">${esc(why)}</span>` : ''}</div>`;
}

function channelSetupReviewHtml() {
  const st = state.setup, p = st.proposal || {}, why = p.why || {}, f = st.form, d = p.draft || {};
  const days = WEEKDAY_NAMES.map(day => `<button type="button" class="chip" data-cs-day="${day}" aria-pressed="${f.days_of_week.includes(day)}">${day.slice(0, 3)}</button>`).join('');
  const make = f.make_videos ? `
    <div class="cs-group">
      ${csField('First number and its date', why.anchor, `<span class="cs-pair"><input type="number" min="1" data-cs="anchor_number" value="${esc(f.anchor_number)}"><input type="date" data-cs="anchor_date" value="${esc(f.anchor_date)}"></span>`)}
      <div class="cs-field"><span class="cs-label">Days it publishes on</span><div class="cs-days" role="group" aria-label="Days it publishes on">${days}</div><span class="cs-why">${esc(why.days_of_week || '')}</span></div>
      ${csField(`Time (${esc(p.timezone || 'Europe/Zurich')})`, why.time_of_day, `<input type="time" data-cs="time_of_day" value="${esc(f.time_of_day)}">`)}
      <label class="cs-check"><input type="checkbox" data-cs="credit_dream_pipeline" ${f.credit_dream_pipeline ? 'checked' : ''}> Credit Dream Pipeline in new videos' descriptions</label>
    </div>
    <div class="cs-group">
      ${csField('Premise', d.premise ? `From the ${d.based_on} videos with the best ${d.best_by.startsWith('stay') ? 'stay rate' : 'views'}` : 'Not drafted yet', `<textarea rows="5" data-cs="premise">${esc(f.premise)}</textarea>`)}
      ${(d.whats_working || []).length ? `<details class="cs-working"><summary>What it found works</summary><ul>${d.whats_working.map(w => `<li>${esc(w)}</li>`).join('')}</ul></details>` : ''}
      <div class="cs-trio">
        ${csField('Genre', '', `<input data-cs="genre" value="${esc(f.genre)}">`)}
        ${csField('Style', '', `<input data-cs="style1" value="${esc(f.style1)}">`)}
        ${csField('Second style', '', `<input data-cs="style2" value="${esc(f.style2)}">`)}
      </div>
      <div class="cs-redraft">
        <textarea rows="2" id="cs-comment" placeholder="What to change in the premise"></textarea>
        <button type="button" data-cs-redraft ${st.done.numbers ? '' : 'disabled title="Fetch the numbers first"'}>${d.premise ? 'Redraft' : 'Draft'}</button>
      </div>
    </div>` : '';
  return `<div class="cs-review">
    <h3>What the project will use</h3>
    <div class="cs-group">
      ${csField('Name', why.name, `<input data-cs="name" value="${esc(f.name)}">`)}
      ${csField('What to call each video', why.episode_label, `<input data-cs="episode_label" value="${esc(f.episode_label)}">`)}
      <label class="cs-check"><input type="checkbox" data-cs="make_videos" ${f.make_videos ? 'checked' : ''}> Make new videos here too</label>
    </div>
    ${make}
    ${st.applyError ? `<p class="cs-error">${esc(st.applyError)}</p>` : ''}
    <div class="cs-actions"><button type="button" data-cs-later>Not now</button><button type="button" class="btn-primary" data-cs-apply>Set up project</button></div>
  </div>`;
}

const WEEKDAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];

// Runs the steps not done yet, in order, stopping at the first that fails.
async function runChannelSetup() {
  const st = state.setup;
  if (!st.done.connect) { reconnectYoutube(); return; }
  st.error = null;
  const steps = {
    import: () => api('POST', '/api/youtube/import', { project: state.project }),
    numbers: () => api('POST', '/api/youtube/analytics-refresh', { project: state.project }),
    premise: () => api('POST', '/api/channel-setup/premise', { project: state.project }),
  };
  for (const [k] of CS_STEPS.slice(1)) {
    if (st.done[k]) continue;
    st.busy = k;
    renderChannelSetup();
    try {
      await steps[k]();
    } catch (e) {
      if (state.setup !== st) return;
      st.busy = null;
      st.error = `${CS_STEPS.find(x => x[0] === k)[1]} didn't work: ${e.message}`;
      renderChannelSetup();
      return;
    }
    if (state.setup !== st) return;
    st.done[k] = true;
    // Later steps and the form build on what this one found.
    st.proposal = await api('GET', `/api/channel-setup?project=${encodeURIComponent(state.project)}`);
    const fresh = channelSetupForm(st.proposal);
    if (k === 'import') { const keep = st.form && st.form.premise; st.form = { ...fresh, premise: keep || fresh.premise }; }
    if (k === 'premise') Object.assign(st.form, { premise: fresh.premise, genre: fresh.genre, style1: fresh.style1, style2: fresh.style2 });
  }
  st.busy = null;
  state.status = await api('GET', `/api/status?project=${encodeURIComponent(state.project)}`);
  renderChannelSetup();
}

async function redraftPremise(btn) {
  const st = state.setup;
  const comment = (document.getElementById('cs-comment').value || '').trim();
  btn.disabled = true; btn.textContent = 'Drafting...';
  try {
    const d = await api('POST', '/api/channel-setup/premise', { project: state.project, comment });
    st.proposal.draft = d;
    Object.assign(st.form, { premise: d.premise, genre: d.genre, style1: d.style1, style2: d.style2 });
    st.done.premise = true;
  } catch (e) {
    st.error = `The premise wasn't drafted: ${e.message}`;
  }
  renderChannelSetup();
}

async function applyChannelSetup(btn) {
  const st = state.setup;
  st.applyError = null;
  btn.disabled = true; btn.textContent = 'Setting up...';
  try {
    const res = await api('POST', '/api/channel-setup/apply', { project: state.project, ...st.form });
    state.setup = null;
    await selectProject(res.name);
  } catch (e) {
    st.applyError = e.message;
    renderChannelSetup();
  }
}

app.addEventListener('input', ev => {
  const k = ev.target.dataset && ev.target.dataset.cs;
  if (!k || !state.setup || !state.setup.form) return;
  const f = state.setup.form;
  f[k] = ev.target.type === 'checkbox' ? ev.target.checked : ev.target.value;
  if (k === 'make_videos') renderChannelSetup();
});
app.addEventListener('click', ev => {
  if (!state.setup || !ev.target.closest('#cs')) return;
  const day = ev.target.closest('[data-cs-day]');
  if (day) {
    const f = state.setup.form, d = day.dataset.csDay;
    f.days_of_week = f.days_of_week.includes(d) ? f.days_of_week.filter(x => x !== d) : WEEKDAY_NAMES.filter(x => x === d || f.days_of_week.includes(x));
    day.setAttribute('aria-pressed', f.days_of_week.includes(d));
    return;
  }
  if (ev.target.closest('[data-cs-run]')) { runChannelSetup(); return; }
  const re = ev.target.closest('[data-cs-redraft]');
  if (re) { redraftPremise(re); return; }
  const ap = ev.target.closest('[data-cs-apply]');
  if (ap) { applyChannelSetup(ap); return; }
  if (ev.target.closest('[data-cs-later]')) { state.setup = null; goToPlace('tales'); }
});

// Shared responsive-Save-button feedback -- a form's Save button
// (the concept list's) routes its actual save
// call through this instead of a silent success/alert()-only failure:
// disables mid-flight ("Saving..."), then flashes .btn-success (green,
// "Saved") or .btn-danger (red, "Save failed", hover for the real
// error) for a couple seconds before reverting to normal -- the button
// itself is the status signal, consistent with the golden-rules Accept
// button's own state-flip pattern.
async function withSaveButtonFeedback(btn, fn) {
  if (!btn) { await fn(); return; }
  const originalLabel = btn.textContent;
  const baseClass = btn.className.replace(/\bbtn-(primary|success|danger)\b/g, '').trim();
  btn.disabled = true;
  btn.textContent = 'Saving...';
  btn.title = '';
  let error = null;
  try {
    await fn();
  } catch (e) {
    error = e;
  }
  btn.className = `${baseClass} ${error ? 'btn-danger' : 'btn-success'}`.trim();
  btn.textContent = error ? 'Save failed' : 'Saved ✓';
  if (error) btn.title = error.message;
  setTimeout(() => {
    btn.disabled = false;
    btn.className = `${baseClass} btn-primary`.trim();
    btn.textContent = originalLabel;
    btn.title = '';
  }, 2000);
  if (error) throw error;
}

// A new project's setup is its Creative page, with the draft open.
function showCreativeDraftStep() {
  const name = state.pendingNewProject;
  app.innerHTML = `<div class="card place-card place-bare"><h2 class="place-title">Set up ${esc(name)}</h2>${creativeEditorForm()}</div>`;
  loadCreativeEditor(name, true).then(() => { if (document.getElementById('cp-save')) openCreativeDraft(); });
}

function creativeEditorForm() {
  return `<div id="creative-editor-content"><p class="muted">Loading…</p></div>`;
}

// YouTube Analytics -- manual pull only. loadAnalyticsTab() (called once
// from renderMenu when this tab is opened) hits GET /api/youtube/analytics,
// which is a pure local-file cache read -- it NEVER touches YouTube's API.
// The only thing that calls the network is refreshAnalytics(), fired
// exclusively by the Refresh button's onclick. Re-opening the tab,
// switching projects, or reloading the page must never re-trigger a pull.
function analyticsForm() {
  return `<div id="analytics-tab-content"><div class="muted">loading cached analytics...</div></div>`;
}

async function loadAnalyticsTab() {
  const container = document.getElementById('analytics-tab-content');
  if (!container) return;
  try {
    state.analytics = await api('GET', `/api/youtube/analytics?project=${encodeURIComponent(state.project)}`);
  } catch (e) {
    container.innerHTML = `<pre>ERROR loading analytics: ${esc(e.message)}</pre>`;
    return;
  }
  renderAnalyticsTab();
}

// ---- Numbers (v1.10.0) ---------------------------------------------------
// The page leads with stay rate (YouTube Studio's "Stayed to watch":
// engaged views / views), the measure this channel is judged by, then
// views in each Tale's first 7 and 30 days so Tales are compared at the
// same age. Every figure is a median over public videos only and says how
// many videos are behind it; groups under summary.min_group_size are
// shown greyed and sorted last, because a tag on one video is an anecdote.
// All of it is worked out on the server (youtube_analytics.
// build_numbers_summary) from the cache, so nothing here does arithmetic
// that a test can't see.
if (state.numbersSort === undefined) state.numbersSort = 'stay';
if (state.numbersShowAll === undefined) state.numbersShowAll = false;

const NUMBERS_STALE_HOURS = 48;
const NUMBERS_FEW_VIEWS = 30;
const nbPct = x => x == null ? '' : `${(x * 100).toFixed(1)}%`;
const nbNum = x => x == null ? '' : Math.round(x).toLocaleString();

function numbersFreshHtml(fetchedAt) {
  if (!fetchedAt) return `<span class="nb-fresh is-stale">Not fetched yet. Refresh to get this channel's numbers.</span>`;
  const when = new Date(fetchedAt);
  const hours = (Date.now() - when.getTime()) / 3600000;
  const ago = hours < 1 ? 'just now' : hours < 48 ? `${Math.floor(hours)} h ago` : `${Math.floor(hours / 24)} days ago`;
  const text = when.toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
  return `<span class="nb-fresh${hours > NUMBERS_STALE_HOURS ? ' is-stale' : ''}">Refreshed ${esc(text)} <span class="muted">&middot; ${ago}</span></span>`;
}

function numbersTile(label, value, sub, help) {
  return `<div class="nb-tile"><span class="nb-tile-label">${label}${help ? ` <span class="mf-help" title="${esc(help)}">?</span>` : ''}</span>
    <strong class="nb-tile-value">${value === '' ? '&ndash;' : value}</strong><span class="nb-tile-sub">${sub}</span></div>`;
}

function numbersOf(n, label) { return n ? `median of ${n} ${esc(n === 1 ? videoLabel() : videoLabel(true))}` : label; }

function numbersTilesHtml(sm, videos) {
  const h = sm.headline || {};
  const [w1, w2] = sm.windows || [7, 30];
  const scheduled = (videos || []).filter(v => v.privacy_status && v.privacy_status !== 'public').length;
  return `<div class="nb-tiles">
    ${numbersTile('Stay rate', nbPct(h.stay_rate), h.stay_rate_count
      ? `median of ${h.stay_rate_count} with ${sm.stay_min_views || NUMBERS_FEW_VIEWS}+ views` : 'Refresh to fetch',
      `Viewers who stayed to watch, out of all views. Counts ${esc(videoLabel(true))} with ${sm.stay_min_views || NUMBERS_FEW_VIEWS} or more views.`)}
    ${numbersTile(`${w1}-day views`, nbNum(h[`views_d${w1}`]), numbersOf(h[`views_d${w1}_count`], 'None old enough yet'), `Views in each video's first ${w1} days.`)}
    ${numbersTile(`${w2}-day views`, nbNum(h[`views_d${w2}`]), numbersOf(h[`views_d${w2}_count`], 'None old enough yet'), `Views in each video's first ${w2} days.`)}
    ${numbersTile('Public', nbNum(h.count), scheduled ? `${scheduled} more scheduled` : 'none scheduled')}
  </div>`;
}

const NUMBERS_SORTS = [
  ['stay', 'Stay rate', t => t.stay_rate],
  ['d7', '7 days', t => t.views_d7],
  ['views', 'Views', t => t.views],
  ['new', 'Newest', t => t.published ? Date.parse(t.published) : null],
];

function numbersTalesHtml(sm) {
  const tales = sm.tales || [];
  if (!tales.length) return '';
  const [, , key] = NUMBERS_SORTS.find(s => s[0] === state.numbersSort) || NUMBERS_SORTS[0];
  // Unknown values sort last whichever way: a Tale with no stay rate yet
  // is not the worst one. Below NUMBERS_FEW_VIEWS a stay rate swings on a
  // handful of viewers, so on the stay-rate sort those Tales follow the rest.
  const few = t => state.numbersSort === 'stay' && t.views < NUMBERS_FEW_VIEWS;
  const sorted = tales.slice().sort((a, b) => (few(a) - few(b)) || ((key(b) ?? -Infinity) - (key(a) ?? -Infinity)));
  const shown = state.numbersShowAll ? sorted : sorted.slice(0, 10);
  const median = (sm.headline || {}).stay_rate;
  const row = t => {
    const date = t.published ? new Date(t.published + 'T12:00:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'short' }) : '';
    const meta = [date, `${nbNum(t.views)} views`, t.likes ? `${nbNum(t.likes)} likes` : ''].filter(Boolean).join(' &middot; ');
    const tone = t.views < NUMBERS_FEW_VIEWS ? ' is-few' : t.stay_rate == null || median == null ? '' : t.stay_rate >= median ? ' is-up' : ' is-down';
    const stayTip = t.views < NUMBERS_FEW_VIEWS ? ` title="Under ${NUMBERS_FEW_VIEWS} views: too few to trust"` : '';
    const open = t.number != null ? `data-nb-tale="${t.number}" data-nb-video="${esc(t.video_id)}"` : `data-nb-yt="${esc(t.video_id)}"`;
    return `<button type="button" class="nb-row" ${open}>
      <span class="nb-num">${t.number != null ? '#' + t.number : ''}</span>
      <span class="nb-main"><span class="nb-title">${esc(t.title.replace(/^\S+ #\d+\s*/, '') || t.title)}</span><span class="nb-meta">${meta}</span></span>
      <span class="nb-figs"><span class="nb-stay${tone}"${stayTip}>${nbPct(t.stay_rate) || '&ndash;'}</span><span class="nb-d7">${t.views_d7 == null ? '' : `${nbNum(t.views_d7)} in 7 days`}</span></span>
    </button>`;
  };
  return `<section class="card nb-card">
    <div class="nb-card-head"><h3>${esc(videoLabel(true))}</h3>
      <div class="nb-sorts" role="group" aria-label="Sort by">${NUMBERS_SORTS.map(([k, label]) =>
        `<button type="button" class="chip" data-nb-sort="${k}" aria-pressed="${k === state.numbersSort}">${label}</button>`).join('')}</div></div>
    <div class="nb-list">${shown.map(row).join('')}</div>
    ${sorted.length > 10 ? `<button type="button" class="nb-more" data-nb-all>${state.numbersShowAll ? 'Show the top 10' : `Show all ${sorted.length}`}</button>` : ''}
  </section>`;
}

function numbersGroupTable(rows, label, minSize) {
  if (!rows || !rows.length) return `<p class="nb-note">Nothing to compare yet.</p>`;
  // Groups big enough to compare are the table; the rest fold away under
  // it, since a long list of one-video tags buries the few that count.
  const table = list => `<div class="nb-table-wrap"><table class="nb-table">
    <thead><tr><th scope="col">${label}</th><th scope="col">${esc(videoLabel(true))}</th><th scope="col">Stay rate</th><th scope="col">7 days</th><th scope="col">Views</th></tr></thead>
    <tbody>${list.map(g => `<tr class="${g.enough ? '' : 'is-few'}">
      <th scope="row">${esc(g.name)}</th><td>${g.count}</td><td${g.stay_enough === false && g.stay_rate != null ? ` class="is-few" title="From ${g.stay_rate_count} with enough views: too few to trust"` : ''}>${nbPct(g.stay_rate) || '&ndash;'}</td>
      <td>${nbNum(g.views_d7) || '&ndash;'}</td><td>${nbNum(g.views)}</td></tr>`).join('')}</tbody>
  </table></div>`;
  const enough = rows.filter(g => g.enough), few = rows.filter(g => !g.enough);
  return (enough.length ? table(enough) : `<p class="nb-note">None with ${minSize} or more yet.</p>`) +
    (few.length ? `<details class="nb-few"><summary>${few.length} with fewer than ${minSize}</summary>${table(few)}</details>` : '');
}

function numbersGroupsHtml(sm) {
  const min = sm.min_group_size || 5;
  const left = (sm.left_out_tags || []).length ? ` Tags on nearly every video are left out: ${esc(sm.left_out_tags.join(', '))}.` : '';
  return `<section class="card nb-card">
    <div class="nb-card-head"><h3>What works</h3></div>
    <p class="nb-note">Medians over groups of ${min} or more ${esc(videoLabel(true))}.${left}</p>
    <h4 class="nb-sub">By workflow</h4>${numbersGroupTable(sm.by_workflow, 'Workflow', min)}
    <h4 class="nb-sub">By tag</h4>${numbersGroupTable(sm.by_tag, 'Tag', min)}
  </section>`;
}

function renderAnalyticsTab() {
  const container = document.getElementById('analytics-tab-content');
  if (!container) return;
  const a = state.analytics || {};
  const hasData = !!a.fetched_at;
  const dailyTrend = a.daily_trend || [];
  const sm = a.summary || {};
  container.innerHTML = `
    <div class="nb-head">
      ${numbersFreshHtml(a.fetched_at)}
      <button id="analytics-refresh-btn" type="button" onclick="refreshAnalytics()">Refresh</button>
    </div>
    <div id="analytics-refresh-error"></div>
    ${hasData ? numbersTilesHtml(sm, a.videos) : ''}
    ${dailyTrend.length ? numbersDailyHtml(a) : ''}
    ${hasData ? numbersTalesHtml(sm)
      + '<div class="nb-charts">' + nbChartCard('age', 'First 30 days', `Views so far, by day since upload. Each gridline is ten times the one below. The newest ${esc(videoLabel())} is in bold.`)
      + nbChartCard('scatter', 'Stay rate and views', `One dot per ${esc(videoLabel())} with ${NUMBERS_FEW_VIEWS} or more views. Dashed lines are the medians.`)
      + nbChartCard('bynumber', 'Stay rate over time', `Dots are single ${esc(videoLabel(true))}; the line is the median of each 7 in a row.`)
      + '</div>' + numbersGroupsHtml(sm) : ''}
    ${hasData ? analyticsAiReviewHtml(a.ai_review, hasData, a.ai_review_current, a.judge_best_by) : ''}
    <section class="card nb-card" id="top-videos">${compareHtml()}</section>
    <p class="nb-note">Views, likes and comments are live. Stay rate, the first-days figures and the charts come from YouTube's reports, 1 to 3 days behind.
      <span class="mf-help" title="Live counts match Studio to the minute. Reports are YouTube's day-by-day figures; the last 3 days can still change. The two are never added together.">?</span></p>`;
  drawNumbersCharts();
}

// One click handler for the page instead of an onclick per row: the list
// is redrawn on every sort.
document.addEventListener('click', ev => {
  const el = ev.target.closest('[data-nb-sort], [data-nb-all], [data-nb-tale], [data-nb-yt]');
  if (!el || !el.closest('#analytics-tab-content')) return;
  if (el.dataset.nbSort) { state.numbersSort = el.dataset.nbSort; renderAnalyticsTab(); return; }
  if ('nbAll' in el.dataset) { state.numbersShowAll = !state.numbersShowAll; renderAnalyticsTab(); return; }
  if (el.dataset.nbTale) { openTaleFromNumbers(Number(el.dataset.nbTale), el.dataset.nbVideo); return; }
  if (el.dataset.nbYt) window.open(`https://youtu.be/${el.dataset.nbYt}`, '_blank', 'noopener');
});

// A Tale's page from the Numbers list. The Tales view reloads its rows on
// the way in, so the Tale is handed over as `want` and opened by the view
// itself once its row is there (renderTalesView, or loadOlderTales for an
// older one), instead of racing that reload from here.
async function openTaleFromNumbers(n, videoId) {
  if (!state.tales || state.tales.project !== state.project) {
    state.tales = { project: state.project, rows: null, filter: projectKind() === 'manage' ? 'all' : 'todo', query: '', open: null, details: false };
  }
  state.tales.want = n;
  state.tales.wantVideo = videoId || null;
  state.tales.open = n;
  await goToPlace('tales');
}

// Every row is loaded and the Tale asked for isn't among them: an early
// upload the project never had a row for. Says so and offers YouTube.
async function taleWantMissing(t) {
  const n = t.want, videoId = t.wantVideo;
  t.want = t.wantVideo = null;
  const label = videoLabel();
  if (!videoId) { noticeModal(`${label} #${n} has no page in this project.`); return; }
  if (await choiceModal(`${label} #${n} has no page in this project.`, [{ label: 'Open on YouTube', value: true, primary: true }])) {
    window.open(`https://youtu.be/${videoId}`, '_blank', 'noopener');
  }
}

// ---- Charts (v1.10.0) ------------------------------------------------------
// Four charts, each for a question the list can't answer at a glance: how
// the channel does day by day, how a new Tale compares with the others at
// the same age, whether views and staying go together, and whether staying
// is going up. Plain SVG drawn at the width each chart actually gets
// (measured once the page is written, again on resize), so the text keeps
// its size on a phone instead of shrinking with a fixed viewBox. The
// figures for a tap or hover show under the chart, not over it, so a
// finger never covers them; a picked Tale has a button to open it.
const NB_CHART_H = 220;
const NB_PAD = { l: 42, r: 14, t: 12, b: 26 };
const NB_PROVISIONAL_DAYS = 3;   // the feed's last days still change (youtube_analytics._TREND_REFETCH_TAIL_DAYS)
const NB_DAY_SPANS = [[28, '28 days'], [90, '90 days'], [0, 'All']];
const nbCharts = {};

function nbShort(v) {
  if (v >= 1e6) return `${+(v / 1e6).toFixed(v < 1e7 ? 1 : 0)}M`;
  if (v >= 1e3) return `${+(v / 1e3).toFixed(v < 1e4 ? 1 : 0)}k`;
  return String(Math.round(v));
}
function nbDay(dateStr, weekday) {
  const d = new Date(dateStr + 'T00:00:00Z');
  return d.toLocaleDateString(undefined, { timeZone: 'UTC', day: 'numeric', month: 'short', ...(weekday ? { weekday: 'short' } : {}) });
}
function nbMedian(xs) {
  const s = xs.filter(x => x != null).sort((a, b) => a - b);
  if (!s.length) return null;
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
// Rounds a maximum up to 1, 2 or 5 times a power of ten, for even ticks.
function nbNice(max) {
  const p = Math.pow(10, Math.floor(Math.log10(Math.max(max, 1e-9))));
  return [1, 2, 5, 10].map(k => k * p).find(v => v >= max);
}
function nbLinear(d0, d1, r0, r1) { const k = (r1 - r0) / ((d1 - d0) || 1); return v => r0 + (v - d0) * k; }
// Views are heavy-tailed (a few Tales hold most of them), so view axes are
// logarithmic: every gridline is ten times the one below. The axis starts
// at the power of ten under the smallest figure, so no room goes to values
// nobody has.
function nbLogFloor(values) {
  const low = Math.min(...values.filter(v => v > 0), 1e12);
  return low === 1e12 ? 1 : Math.pow(10, Math.floor(Math.log10(low)));
}
function nbLog(lo, max, r0, r1) {
  const a = Math.log10(lo), b = Math.ceil(Math.log10(Math.max(max, lo * 10)) - 1e-9);
  return v => r0 + ((Math.log10(Math.max(v, lo)) - a) / (b - a)) * (r1 - r0);
}
function nbLogTicks(lo, max) {
  const out = [];
  for (let v = lo; v <= Math.max(max, lo * 10) * 1.0001; v *= 10) out.push(v);
  return out;
}
function nbGrid(W, ticks, y, fmt) {
  return ticks.map(v => `<line class="nb-grid" x1="${NB_PAD.l}" x2="${W - NB_PAD.r}" y1="${y(v).toFixed(1)}" y2="${y(v).toFixed(1)}"/>
    <text class="nb-axis" x="${NB_PAD.l - 6}" y="${(y(v) + 4).toFixed(1)}" text-anchor="end">${fmt(v)}</text>`).join('');
}
function nbXLabels(items) {
  return items.map(([x, label, anchor]) => `<text class="nb-axis" x="${x.toFixed(1)}" y="${NB_CHART_H - 8}" text-anchor="${anchor || 'middle'}">${esc(label)}</text>`).join('');
}
function nbPath(pts) {
  return pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('');
}
function nbOpenBtn(t) {
  return t && t.number ? `<button type="button" class="nb-tip-open" data-nb-tale="${t.number}" data-nb-video="${esc(t.video_id || '')}">Open #${t.number}</button>` : '';
}
function nbTaleTip(t) {
  // YouTube titles often start "Tale #17": the number is already shown.
  const title = (t.title || '').replace(/^\s*\S+\s+#\d+\b[:.\s-]*/, '');
  return `<span><strong>#${t.number || '?'}</strong> ${esc(title || t.title)}</span>
    <span class="muted">${nbNum(t.views)} views${t.stay_rate != null ? ` &middot; ${nbPct(t.stay_rate)} stayed` : ''}</span>${nbOpenBtn(t)}`;
}
// Tales with a stay rate worth reading: under 30 views it swings on a
// handful of people.
function nbStayTales(sm) {
  return (sm.tales || []).filter(t => t.stay_rate != null && (t.views || 0) >= NUMBERS_FEW_VIEWS);
}

function nbChartCard(id, title, note, head, foot) {
  return `<section class="card nb-card">
    <div class="nb-card-head"><h3>${title}</h3>${head || ''}</div>
    ${note ? `<p class="nb-note">${note}</p>` : ''}
    <div class="nb-chart" data-nb-chart="${id}"></div>
    <div class="nb-tip" data-nb-tip="${id}" aria-live="polite"></div>${foot || ''}
  </section>`;
}

function numbersDailyHtml(a) {
  const trend = a.daily_trend || [];
  if (!trend.length) return '';
  const span = state.numbersDays == null ? 28 : state.numbersDays;
  const chips = NB_DAY_SPANS.map(([d, l]) => `<button type="button" class="chip" data-nb-days="${d}" aria-pressed="${d === span}">${l}</button>`).join('');
  const today = new Date().toISOString().slice(0, 10);
  const minDate = trend[0].date;
  return nbChartCard('daily', 'Daily views', 'Bars are each day&rsquo;s views; the line is the 7-day average. Pale bars can still change.',
    `<div class="nb-sorts" role="group" aria-label="Days shown">${chips}</div>`, `
    ${nbSinceReportingHtml(trend)}
    <details class="nb-range"><summary>Load other dates</summary>
      <div class="nb-range-body">
        <label>From <input type="date" id="analytics-range-from" min="${esc(minDate)}" max="${today}"></label>
        <label>To <input type="date" id="analytics-range-to" min="${esc(minDate)}" max="${today}"></label>
        <button type="button" id="analytics-range-btn" onclick="loadAnalyticsRange()">Load</button>
      </div></details>`);
}

// The chart can only show YouTube's day-by-day feed, which ends 1 to 3
// days back. The live counters already include what came after; that is
// shown as its own figure, never drawn as if it were a day.
function nbSinceReportingHtml(trend) {
  const videos = (state.analytics || {}).videos || [];
  if (!videos.some(v => v.counts_source === 'live')) return '';
  const gap = videos.reduce((t, v) => t + (v.views || 0) - (v.views_reported || 0), 0);
  if (gap <= 0) return '';
  return `<p class="nb-note">+${nbNum(gap)} views since ${esc(nbDay(trend[trend.length - 1].date))}, not on a day yet.</p>`;
}

function nbDrawDaily(W) {
  const all = ((state.analytics || {}).daily_trend || []).slice().sort((x, y) => x.date < y.date ? -1 : 1);
  const span = state.numbersDays == null ? 28 : state.numbersDays;
  const rows = all.map((r, i) => {
    const win = all.slice(Math.max(0, i - 6), i + 1);
    return { date: r.date, views: r.views || 0, avg: i >= 6 ? win.reduce((t, x) => t + (x.views || 0), 0) / 7 : null };
  }).slice(span ? -span : 0);
  if (!rows.length) return null;
  const lastProv = new Date(Date.now() - (NB_PROVISIONAL_DAYS - 1) * 864e5).toISOString().slice(0, 10);
  const top = nbNice(Math.max(...rows.map(r => Math.max(r.views, r.avg || 0)), 1));
  const y = nbLinear(0, top, NB_CHART_H - NB_PAD.b, NB_PAD.t);
  const band = (W - NB_PAD.l - NB_PAD.r) / rows.length;
  const gap = band > 5 ? 2 : 0;
  const cx = i => NB_PAD.l + band * (i + 0.5);
  const bars = rows.map((r, i) => {
    const h = Math.max(0, y(0) - y(r.views));
    return `<rect class="nb-bar${r.date >= lastProv ? ' is-prov' : ''}" x="${(cx(i) - band / 2 + gap / 2).toFixed(1)}" y="${(y(0) - h).toFixed(1)}" width="${Math.max(band - gap, 1).toFixed(1)}" height="${h.toFixed(1)}" rx="${band > 8 ? 2 : 0}"/>`;
  }).join('');
  const avgPts = rows.map((r, i) => r.avg == null ? null : [cx(i), y(r.avg)]).filter(Boolean);
  const ticks = [0, top / 2, top];
  const svg = `${nbGrid(W, ticks, y, nbShort)}${bars}
    ${avgPts.length > 1 ? `<path class="nb-line-fg" d="${nbPath(avgPts)}"/>` : ''}
    ${nbXLabels([[cx(0), nbDay(rows[0].date), 'start'], [cx(rows.length - 1), nbDay(rows[rows.length - 1].date), 'end']])}`;
  const points = rows.map((r, i) => ({ x: cx(i), y: y(r.views),
    tip: `<span><strong>${esc(nbDay(r.date, true))}</strong> ${nbNum(r.views)} views</span><span class="muted">${r.avg != null ? `7-day average ${nbNum(r.avg)}` : ''}${r.date >= lastProv ? ' &middot; can still change' : ''}</span>` }));
  return { svg, points, mode: 'x', label: `Daily views, ${rows.length} days`, hint: 'Tap a bar for its day.' };
}

function nbDrawAge(W) {
  const sm = (state.analytics || {}).summary || {};
  const tales = (sm.tales || []).filter(t => (t.views_curve || []).length);
  if (tales.length < 2) return null;
  const days = Math.max(...tales.map(t => t.views_curve.length));
  const median = [];
  for (let i = 0; i < days; i++) {
    const vals = tales.filter(t => t.views_curve.length > i).map(t => t.views_curve[i]);
    median.push(vals.length >= (sm.min_group_size || 5) ? { v: nbMedian(vals), n: vals.length } : null);
  }
  const newest = tales.filter(t => t.views_curve.length >= 2).sort((p, q) => (p.published || '') < (q.published || '') ? 1 : -1)[0];
  const max = Math.max(...tales.map(t => t.views_curve[t.views_curve.length - 1]), 1);
  const lo = nbLogFloor(tales.map(t => t.views_curve[0]));
  const x = nbLinear(1, Math.max(days, 2), NB_PAD.l, W - NB_PAD.r - 34);
  const y = nbLog(lo, max, NB_CHART_H - NB_PAD.b, NB_PAD.t);
  const line = c => nbPath(c.map((v, i) => [x(i + 1), y(v)]));
  const others = tales.filter(t => t !== newest).map(t => `<path class="nb-line-faint" d="${line(t.views_curve)}"/>`).join('');
  const medPts = median.map((m, i) => m && [x(i + 1), y(m.v)]).filter(Boolean);
  // Direct labels at each line's end, nudged apart when they would touch.
  let labels = '';
  const ends = [];
  if (medPts.length > 1) ends.push({ x: medPts[medPts.length - 1][0], y: medPts[medPts.length - 1][1], text: 'Median', cls: 'nb-label-accent' });
  if (newest) ends.push({ x: x(newest.views_curve.length), y: y(newest.views_curve[newest.views_curve.length - 1]), text: `#${newest.number || '?'}`, cls: 'nb-label' });
  if (ends.length === 2 && Math.abs(ends[0].y - ends[1].y) < 14) {
    const up = ends[0].y <= ends[1].y ? 0 : 1;
    ends[up].y -= 7; ends[1 - up].y += 7;
  }
  ends.forEach(e => { labels += `<text class="${e.cls}" x="${(e.x + 5).toFixed(1)}" y="${(e.y + 4).toFixed(1)}">${esc(e.text)}</text>`; });
  const dayTicks = [1, 10, 20, 30].filter(d => d <= days);
  const svg = `${nbGrid(W, nbLogTicks(lo, max), y, nbShort)}${others}
    ${medPts.length > 1 ? `<path class="nb-line-accent" d="${nbPath(medPts)}"/>` : ''}
    ${newest ? `<path class="nb-line-fg" d="${line(newest.views_curve)}"/>` : ''}${labels}
    ${nbXLabels(dayTicks.map((d, i) => [x(d), `day ${d}`, i ? 'middle' : 'start']))}`;
  const points = Array.from({ length: days }, (_, i) => {
    const m = median[i], nv = newest && newest.views_curve[i];
    return { x: x(i + 1), y: m ? y(m.v) : NB_PAD.t,
      tip: `<span><strong>Day ${i + 1}</strong>${m ? ` median ${nbNum(m.v)} views` : ''}</span>
        <span class="muted">${newest && nv != null ? `#${newest.number || '?'}: ${nbNum(nv)}` : ''}${m ? ` &middot; ${m.n} ${esc(videoLabel(true))} this old` : ''}</span>${newest && nv != null ? nbOpenBtn(newest) : ''}` };
  });
  return { svg, points, mode: 'x', label: `Views by day since upload for ${tales.length} ${videoLabel(true)}`, hint: 'Tap a day for its figures.' };
}

function nbStayAxis(tales) {
  const top = Math.min(1, nbNice(Math.max(...tales.map(t => t.stay_rate), 0.1)));
  return { top, ticks: [0, top / 2, top], y: nbLinear(0, top, NB_CHART_H - NB_PAD.b, NB_PAD.t) };
}

function nbDrawScatter(W) {
  const tales = nbStayTales((state.analytics || {}).summary || {});
  if (tales.length < 3) return null;
  const maxV = Math.max(...tales.map(t => t.views));
  const lo = nbLogFloor(tales.map(t => t.views));
  const x = nbLog(lo, maxV, NB_PAD.l + 6, W - NB_PAD.r - 6);
  const { ticks, y } = nbStayAxis(tales);
  const mv = nbMedian(tales.map(t => t.views)), ms = nbMedian(tales.map(t => t.stay_rate));
  const xTicks = nbLogTicks(lo, maxV);
  const dots = tales.map(t => `<circle class="nb-dot" cx="${x(t.views).toFixed(1)}" cy="${y(t.stay_rate).toFixed(1)}" r="4.5"/>`).join('');
  const svg = `${nbGrid(W, ticks, y, v => `${Math.round(v * 100)}%`)}
    <line class="nb-median" x1="${x(mv).toFixed(1)}" x2="${x(mv).toFixed(1)}" y1="${NB_PAD.t}" y2="${NB_CHART_H - NB_PAD.b}"/>
    <line class="nb-median" x1="${NB_PAD.l}" x2="${W - NB_PAD.r}" y1="${y(ms).toFixed(1)}" y2="${y(ms).toFixed(1)}"/>
    ${dots}${nbXLabels(xTicks.map(v => [x(v), `${nbShort(v)} views`, 'middle']).slice(-4))}`;
  const points = tales.map(t => ({ x: x(t.views), y: y(t.stay_rate), tip: nbTaleTip(t) }));
  return { svg, points, mode: 'xy', label: `Stay rate against views for ${tales.length} ${videoLabel(true)}`, hint: 'Tap a dot for its ' + esc(videoLabel()) + '.' };
}

function nbDrawByNumber(W) {
  const tales = nbStayTales((state.analytics || {}).summary || {}).filter(t => t.number).sort((p, q) => p.number - q.number);
  if (tales.length < 3) return null;
  const x = nbLinear(tales[0].number, tales[tales.length - 1].number, NB_PAD.l + 4, W - NB_PAD.r - 4);
  const { ticks, y } = nbStayAxis(tales);
  // Median of each run of 7 in a row, drawn once a full run exists.
  const roll = tales.map((t, i) => i >= 6 ? [x(t.number), y(nbMedian(tales.slice(i - 6, i + 1).map(r => r.stay_rate)))] : null).filter(Boolean);
  const dots = tales.map(t => `<circle class="nb-dot-faint" cx="${x(t.number).toFixed(1)}" cy="${y(t.stay_rate).toFixed(1)}" r="3.5"/>`).join('');
  const first = tales[0].number, last = tales[tales.length - 1].number;
  const svg = `${nbGrid(W, ticks, y, v => `${Math.round(v * 100)}%`)}${dots}
    ${roll.length > 1 ? `<path class="nb-line-accent" d="${nbPath(roll)}"/>` : ''}
    ${nbXLabels([[x(first), `#${first}`, 'start'], [x(last), `#${last}`, 'end']])}`;
  const points = tales.map(t => ({ x: x(t.number), y: y(t.stay_rate), tip: nbTaleTip(t) }));
  return { svg, points, mode: 'xy', label: `Stay rate by number for ${tales.length} ${videoLabel(true)}`, hint: 'Tap a dot for its ' + esc(videoLabel()) + '.' };
}

const NB_DRAW = { daily: nbDrawDaily, age: nbDrawAge, scatter: nbDrawScatter, bynumber: nbDrawByNumber };

function drawNumbersCharts() {
  document.querySelectorAll('[data-nb-chart]').forEach(el => {
    const id = el.dataset.nbChart;
    const W = Math.max(Math.floor(el.clientWidth), 240);
    const chart = NB_DRAW[id](W);
    const tip = document.querySelector(`[data-nb-tip="${id}"]`);
    if (!chart) {
      el.innerHTML = `<p class="nb-note">Not enough ${esc(videoLabel(true))} with figures yet.</p>`;
      if (tip) tip.innerHTML = '';
      delete nbCharts[id];
      return;
    }
    nbCharts[id] = { ...chart, W };
    el.innerHTML = `<svg viewBox="0 0 ${W} ${NB_CHART_H}" width="${W}" height="${NB_CHART_H}" role="img" aria-label="${esc(chart.label)}">${chart.svg}<g class="nb-mark"></g></svg>`;
    if (tip) tip.innerHTML = `<span class="muted">${chart.hint}</span>`;
  });
}

// Nearest bar or day across (mode x), or nearest dot within reach (mode
// xy). The reach is generous because the dot is under a finger.
function nbPick(el, ev) {
  const id = el.dataset.nbChart, chart = nbCharts[id];
  if (!chart) return;
  const box = el.querySelector('svg').getBoundingClientRect();
  const px = (ev.clientX - box.left) * chart.W / box.width, py = (ev.clientY - box.top) * NB_CHART_H / box.height;
  let best = null, bestD = Infinity;
  chart.points.forEach(p => {
    const d = chart.mode === 'x' ? Math.abs(p.x - px) : Math.hypot(p.x - px, p.y - py);
    if (d < bestD) { best = p; bestD = d; }
  });
  if (chart.mode === 'xy' && bestD > 28) best = null;
  const mark = el.querySelector('.nb-mark'), tip = document.querySelector(`[data-nb-tip="${id}"]`);
  if (!best) { mark.innerHTML = ''; if (tip) tip.innerHTML = `<span class="muted">${chart.hint}</span>`; return; }
  mark.innerHTML = chart.mode === 'x'
    ? `<line class="nb-cross" x1="${best.x.toFixed(1)}" x2="${best.x.toFixed(1)}" y1="${NB_PAD.t}" y2="${NB_CHART_H - NB_PAD.b}"/>`
    : `<circle class="nb-ring" cx="${best.x.toFixed(1)}" cy="${best.y.toFixed(1)}" r="8"/>`;
  if (tip) tip.innerHTML = best.tip;
}

document.addEventListener('pointermove', ev => {
  if (ev.pointerType !== 'mouse') return;
  const el = ev.target.closest && ev.target.closest('[data-nb-chart]');
  if (el) nbPick(el, ev);
});
document.addEventListener('click', ev => {
  const el = ev.target.closest('[data-nb-chart]');
  if (el) { nbPick(el, ev); return; }
  const span = ev.target.closest('[data-nb-days]');
  if (span && span.closest('#analytics-tab-content')) {
    state.numbersDays = Number(span.dataset.nbDays);
    span.parentElement.querySelectorAll('[data-nb-days]').forEach(c => c.setAttribute('aria-pressed', c === span));
    drawNumbersCharts();
    return;
  }
  const judge = ev.target.closest('[data-nb-judge]');
  if (judge && state.analytics) setJudgeBestBy(judge.dataset.nbJudge);
});

// Saving the choice makes no AI call; the card only says whether the
// saved review still matches it.
async function setJudgeBestBy(value) {
  const card = document.getElementById('nb-review-card');
  try {
    const r = await api('POST', '/api/youtube/judge-best-by', { project: state.project, judge_by: value });
    state.analytics.judge_best_by = r.judge_best_by;
    state.analytics.ai_review_current = r.ai_review_current;
    if (card) card.outerHTML = analyticsAiReviewHtml(state.analytics.ai_review, true, r.ai_review_current, r.judge_best_by);
  } catch (e) {
    const bodyEl = document.getElementById('analytics-ai-review-body');
    if (bodyEl) bodyEl.insertAdjacentHTML('afterbegin', `<pre>ERROR: ${esc(e.message)}</pre>`);
  }
}
let nbResizeTimer = null;
window.addEventListener('resize', () => {
  clearTimeout(nbResizeTimer);
  nbResizeTimer = setTimeout(() => { if (document.querySelector('[data-nb-chart]')) drawNumbersCharts(); }, 150);
});

// What "best" means for this project: the AI review, Add ideas and
// script writing all pick the channel's best videos this way.
const NB_JUDGE = [['stay', 'Stay rate', 'Videos most viewers kept watching'],
  ['reach', 'Reach', 'Most views in the first 7 days'],
  ['both', 'Both', 'Both lists, and where they disagree']];
const nbJudgeName = v => ({ stay: 'stay rate', reach: 'reach' })[v] || 'stay rate and reach';

function analyticsAiReviewHtml(review, hasData, current, judge) {
  judge = judge || 'both';
  return `<section class="card nb-card" id="nb-review-card" data-review-current="${current ? 1 : 0}">
    <div class="nb-card-head"><h3>AI review</h3>
      <button id="analytics-ai-review-btn" type="button" onclick="runAiReview()" ${hasData ? '' : 'disabled title="Refresh first"'}>${review ? 'Review again' : 'Get AI review'}</button>
    </div>
    <div class="nb-judge"><span class="nb-judge-label" id="nb-judge-label">Judge best by</span>
      <div class="nb-sorts" role="group" aria-labelledby="nb-judge-label">${NB_JUDGE.map(([v, label, tip]) =>
        `<button type="button" class="chip" data-nb-judge="${v}" aria-pressed="${judge === v}" title="${tip}">${label}</button>`).join('')}</div>
    </div>
    <div id="analytics-ai-review-body">${review ? analyticsAiReviewBodyHtml(review, current, judge) : '<p class="nb-note">Reads these numbers and suggests what to try next. Add ideas uses it when performance trends is on.</p>'}</div>
  </section>`;
}

// The review is saved here and reused by Add ideas and script writing
// (performance trends), so the page says whether it still matches the
// numbers: a new review costs an AI call, and one is only worth making
// after a Refresh.
function analyticsAiReviewBodyHtml(review, current, judge) {
  const when = review.generated_at ? new Date(review.generated_at).toLocaleString('en-GB',
    { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }) : '';
  const note = current
    ? `Made ${esc(when)} from these numbers. Add ideas and script writing use it when performance trends is on.`
    : !review.judged_by
      // Reviews from before v1.10.4 say nothing about how they judged.
      ? `Made ${esc(when)}, before the choice below existed. Add ideas with performance trends makes a new review first.`
      : review.judged_by !== (judge || 'both')
        ? `Made ${esc(when)}, judged by ${esc(nbJudgeName(review.judged_by))}. Add ideas with performance trends makes a new review first.`
        : `Made ${esc(when)}. The numbers were refreshed after it. Add ideas with performance trends makes a new review first.`;
  return `<p class="nb-note nb-review-when${current ? '' : ' is-stale'}">${note}</p>
    <p>${esc(review.summary || '')}</p>
    <div><strong>What's working</strong><ul>${(review.whats_working || []).map(s => `<li>${esc(s)}</li>`).join('')}</ul></div>
    <div><strong>Suggestions</strong><ul>${(review.suggestions || []).map(s => `<li>${esc(s)}</li>`).join('')}</ul></div>`;
}

async function refreshAnalytics() {
  const btn = document.getElementById('analytics-refresh-btn');
  const errEl = document.getElementById('analytics-refresh-error');
  if (btn) { btn.disabled = true; btn.textContent = 'Refreshing...'; }
  if (errEl) errEl.innerHTML = '';
  try {
    state.analytics = await api('POST', '/api/youtube/analytics-refresh', { project: state.project });
    renderAnalyticsTab();
  } catch (e) {
    if (btn) { btn.disabled = false; btn.textContent = 'Refresh'; }
    if (errEl) errEl.innerHTML = `<pre>ERROR: ${esc(e.message)}</pre>`;
  }
}

// The trend card's "Load other dates": only fills those days of the
// trend, and leaves the per-video figures as they were.
async function loadAnalyticsRange() {
  const fromEl = document.getElementById('analytics-range-from');
  const toEl = document.getElementById('analytics-range-to');
  const btn = document.getElementById('analytics-range-btn');
  const errEl = document.getElementById('analytics-refresh-error');
  if (!fromEl.value || !toEl.value) { fromEl.focus(); return; }
  if (btn) { btn.disabled = true; btn.textContent = 'Loading...'; }
  try {
    const result = await api('POST', '/api/youtube/analytics-trend-range',
      { project: state.project, start: fromEl.value, end: toEl.value });
    if (!state.analytics) state.analytics = { fetched_at: null, videos: [], correlation: {}, daily_trend: [], ai_review: null };
    state.analytics.daily_trend = result.daily_trend;
    renderAnalyticsTab();
  } catch (e) {
    if (btn) { btn.disabled = false; btn.textContent = 'Load'; }
    if (errEl) errEl.innerHTML = `<pre>ERROR: ${esc(e.message)}</pre>`;
  }
}

async function runAiReview() {
  const btn = document.getElementById('analytics-ai-review-btn');
  const bodyEl = document.getElementById('analytics-ai-review-body');
  if (btn) { btn.disabled = true; btn.textContent = 'Reviewing...'; }
  if (bodyEl) bodyEl.innerHTML = '<div class="muted">Reviewing the numbers...</div>';
  try {
    const review = await api('POST', '/api/youtube/analytics-ai-review', { project: state.project });
    if (state.analytics) { state.analytics.ai_review = review; state.analytics.ai_review_current = true; }
    if (bodyEl) bodyEl.innerHTML = analyticsAiReviewBodyHtml(review, true, state.analytics?.judge_best_by);
  } catch (e) {
    if (bodyEl) bodyEl.innerHTML = `<pre>ERROR: ${esc(e.message)}</pre>`;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = state.analytics?.ai_review ? 'Review again' : 'Get AI review'; }
  }
}

// ---- The Creative tab (v1.12.0) ------------------------------------------
// One page with one Save: the channel (genre, looks, what every idea must
// have), the video (length, picture size, 3-picture weights) and the
// project's rules. Until v1.12.0 the fields and the rules had a Save each,
// and saving the fields reloaded the page and lost rule edits not saved
// yet. Nothing here is used until Save, AI drafts and checks included.
// The page keeps the project it was opened for: a new project's setup is
// this page too, and state.pendingNewProject used to stay set after it,
// so a later Save on another project's page wrote the new one's files.
const creativePage = { data: null, project: null, onboarding: false, saved: null, note: '', sentence: '', justSaved: false, lastLength: 24, emptyReasons: {} };
const CP_WEIGHTS = [['first', 'First'], ['middle', 'Middle'], ['last', 'Last']];
// Default workflow (F60): what a new Tale starts with. Only the pictures it
// has a weight for show one.
function cpWorkflow(id) {
  const d = creativePage.data;
  return (d.workflows || []).find(w => w.id === (id || d.settings_workflow_id)) || { title: '', weights: [], slots: [] };
}
const CP_CHEVRON = '<svg class="cp-chev" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>';
const CP_NEXT = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg>';
const CP_CROSS = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg>';
const CP_MAX_LOOKS = 6;
// Browsers that size a text box to its text themselves need no script.
const CP_SIZES_ITSELF = window.CSS && CSS.supports && CSS.supports('field-sizing', 'content');

function fmtLength(s) {
  s = Math.round(Number(s) || 0);
  if (s < 60) return `${s} s`;
  const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), sec = s % 60;
  return [h && `${h} h`, m && `${m} min`, sec && `${sec} s`].filter(Boolean).join(' ');
}

// A chip's label: short enough for a phone's row of five.
function cpChipLabel(s) {
  return s < 60 ? `${s} s` : s % 3600 === 0 ? `${s / 3600} h` : s % 60 === 0 ? `${s / 60} min` : fmtLength(s);
}

function cpWords(text) {
  const t = (text || '').trim();
  return t ? t.split(/\s+/).length : 0;
}

function cpSizeLabel(r) {
  const [w, h] = r.split('x').map(Number);
  return `${w} × ${h} · ${w < h ? 'tall' : w > h ? 'wide' : 'square'}${r === '512x896' ? ', tested' : ''}`;
}

// Text boxes show all their text: a rule is read whole, not through a
// three-line window.
function cpGrow(ta) {
  if (CP_SIZES_ITSELF || !ta.offsetParent) return;
  ta.style.height = 'auto';
  ta.style.height = `${ta.scrollHeight + 2}px`;
}

// A look is a sentence and is shown whole; it stays one line, as
// CREATIVE.md keeps each look on a line of its own.
function cpLookRow(value, i) {
  return `<div class="cp-look"><textarea class="cp-grow cp-one-line" rows="1" aria-label="Look ${i + 1}" placeholder="How the videos look">${esc(value)}</textarea>
    <button type="button" class="cp-icon" data-cp="remove-look" aria-label="Remove look ${i + 1}">${CP_CROSS}</button></div>`;
}

function cpLooksTidy() {
  const rows = [...document.querySelectorAll('#cp-looks .cp-look')];
  rows.forEach((row, i) => {
    row.querySelector('textarea').setAttribute('aria-label', `Look ${i + 1}`);
    const x = row.querySelector('[data-cp="remove-look"]');
    x.setAttribute('aria-label', `Remove look ${i + 1}`);
    x.hidden = rows.length === 1;
  });
  const add = document.querySelector('[data-cp="add-look"]');
  if (add) add.hidden = rows.length >= CP_MAX_LOOKS;
}

// What each field does, in a few words (v1.13.0, run through humanizer).
// A rule's help comes from its hint in golden_rules_sections.json, which
// the AI draft reads too, so the two never say different things.
const CP_TIPS = {
  genre: 'The kind of channel in a word or two, such as comedy or cooking. Sent with every idea and script.',
  jokes: 'For funny channels. Before each script the AI thinks of six jokes, picks one, and writes the script around it. That is two more short requests per script, billed if you write with Gemini. Until you change it, it follows the genre.',
  format: 'How each script is laid out for the video model. If a video mixes up the order or the voices, another format may help. It applies to scripts written from now on. A script you already have can be switched on its video\'s page.',
  looks: 'How the videos look. Each video gets one at random. Sent with every idea, script and picture description.',
  directive: "What each idea needs, such as one animal and one problem it can't fix. Sent with every idea and script. If empty, ideas follow only the genre and rules.",
  length: 'How long each video is. Scripts are timed to it, and each finished video is checked against it.',
  size: 'Width and height of the video in pixels. Tall suits Shorts. Bigger takes longer to render.',
  frames: 'What a new Tale is made with. It decides which pictures a Tale takes, and writing its script also writes their prompts. A Tale can use another one.',
  weights: 'How closely a video keeps to each picture. Higher is closer. Not sent to the AI. A Tale can set its own.',
};
const CP_USES = [['ideas', 'ideas'], ['scripts', 'scripts'], ['pictures', 'picture descriptions']];

function cpRuleTip(def) {
  const uses = CP_USES.filter(([k]) => (def.uses || []).includes(k)).map(([, words]) => words);
  const sent = uses.length ? ` Sent with ${uses.length > 1 ? `${uses.slice(0, -1).join(', ')} and ${uses[uses.length - 1]}` : uses[0]}.` : '';
  return `${def.hint}${sent}${def.if_empty ? ` ${def.if_empty}` : ''}`;
}

// A ? beside a label opens a few words under it; one is open at a time.
// A tap shows it, so it works on a phone, where a hover tooltip can't.
function cpQ(key, label) {
  return `<button type="button" class="cp-q" data-cp="tip" aria-expanded="false" aria-controls="cp-tip-${esc(key)}" aria-label="What ${esc(label)} is for"><span aria-hidden="true">?</span></button>`;
}
function cpTip(key, text) {
  return `<p class="cp-tip" id="cp-tip-${esc(key)}" hidden>${esc(text)}</p>`;
}
function cpToggleTip(btn) {
  const tip = document.getElementById(btn.getAttribute('aria-controls'));
  const show = !!tip && tip.hidden;
  document.querySelectorAll('#creative-editor-content .cp-tip').forEach(t => { t.hidden = true; });
  document.querySelectorAll('#creative-editor-content .cp-q').forEach(q => q.setAttribute('aria-expanded', 'false'));
  if (show) { tip.hidden = false; btn.setAttribute('aria-expanded', 'true'); }
}

// A closed rule shows its start, or why it is empty: empty sends nothing,
// and a draft that left it empty says why.
function cpRulePreview(key, text) {
  const reason = (creativePage.emptyReasons || {})[key];
  if (text.trim()) return { text, cls: '' };
  return reason ? { text: `Left empty by the draft: ${reason}`, cls: 'is-reason' } : { text: 'Empty, so nothing is sent.', cls: 'is-empty' };
}

function cpRuleHtml(def, text) {
  const p = cpRulePreview(def.key, text);
  return `<div class="cp-rule-wrap">
  <details class="cp-rule" data-key="${esc(def.key)}">
    <summary>
      <span class="cp-rule-main"><span class="cp-rule-label">${esc(def.label)}</span><span class="cp-rule-preview ${p.cls}">${esc(p.text)}</span></span>
      <span class="cp-rule-count">${cpWords(text)} w</span>${CP_CHEVRON}
    </summary>
    <div class="cp-rule-body">
      <textarea id="gr-${esc(def.key)}" data-gr-key="${esc(def.key)}" class="cp-grow" rows="3" aria-label="${esc(def.label)}" placeholder="${esc(def.hint)}">${esc(text)}</textarea>
    </div>
  </details>
  ${cpQ(`rule-${def.key}`, def.label)}${cpTip(`rule-${def.key}`, cpRuleTip(def))}
  </div>`;
}

function creativePageHtml(d) {
  const presets = (d.duration_options || []).map(Number);
  const len = Number(d.duration_s) || 24;
  const lenCustom = !presets.includes(len);
  const sizes = d.resolution_options || [];
  const sizeCustom = !sizes.includes(d.resolution);
  const defs = d.section_defs || [];
  const looks = d.styles && d.styles.length ? d.styles : [''];
  const w = d.guide_strengths || {};
  const unit = (k, label, value, name) => `<label class="cp-num"><input id="cp-len-${k}" type="number" inputmode="numeric" min="0" step="1" value="${value}" aria-label="${name}"><span aria-hidden="true">${label}</span></label>`;
  return `
  <p class="cp-sub">${esc(creativePage.project)} · ${creativePage.onboarding ? 'new project' : 'sent with every idea and script'}</p>
  <div class="cp">
    ${creativePage.onboarding ? `<section class="cp-card cp-how" aria-labelledby="cp-h-how">
      <h3 class="cp-how-h" id="cp-h-how">How this page works</h3>
      <ol class="cp-how-steps">
        <li>Describe the channel in a sentence or two, and the AI drafts this page.</li>
        <li>Read each part. Tap <span class="cp-q-glyph">?</span> to see what it does.</li>
        <li>Save. Every idea and script follows this page from then on.</li>
      </ol>
    </section>` : ''}
    <section class="cp-card" aria-labelledby="cp-h-channel">
      <h3 class="cp-h" id="cp-h-channel">The channel</h3>
      <div class="cp-field">
        <div class="cp-label-row"><label class="cp-label" for="cp-genre">Genre</label>${cpQ('genre', 'Genre')}</div>${cpTip('genre', CP_TIPS.genre)}
        <input id="cp-genre" value="${esc(d.genre || '')}" list="cp-genre-options" autocomplete="off"></div>
      <div class="cp-field">
        <div class="cp-label-row"><label class="cp-label" for="cp-jokes">Find the joke first</label>${cpQ('jokes', 'Find the joke first')}<input type="checkbox" role="switch" class="pb-switch cp-switch" id="cp-jokes"${d.jokes ? ' checked' : ''} oninput="creativePage.jokesSet = true"></div>${cpTip('jokes', CP_TIPS.jokes)}
        <div id="cp-shapes" class="cp-shapes" role="group" aria-labelledby="cp-shapes-label"${d.jokes ? '' : ' hidden'}>
          <span class="cp-label cp-shapes-label" id="cp-shapes-label">Kinds of joke</span>
          ${(d.joke_shapes || []).map(s => `<label class="cp-shape"><input type="checkbox" value="${esc(s.id)}"${s.on ? ' checked' : ''}><span><b>${esc(s.label)}</b><span class="cp-help">${esc(s.help)}</span></span></label>`).join('')}
          <p class="cp-help cp-shapes-none" id="cp-shapes-none" hidden>Leave at least one on.</p>
          <details class="cp-method"><summary>What the AI is told about jokes</summary><ul>${(d.joke_method || []).map(m => `<li>${esc(m)}</li>`).join('')}</ul></details>
        </div>
      </div>
      <datalist id="cp-genre-options">${(d.genre_options || []).map(g => `<option value="${esc(g)}">`).join('')}</datalist>
      <div class="cp-field" role="group" aria-labelledby="cp-looks-label">
        <div class="cp-label-row"><span class="cp-label" id="cp-looks-label">Looks</span>${cpQ('looks', 'Looks')}</div>${cpTip('looks', CP_TIPS.looks)}
        <div id="cp-looks" class="cp-looks">${looks.map(cpLookRow).join('')}</div>
        <button type="button" class="cp-add" data-cp="add-look">+ Add a look</button>
      </div>
      <div class="cp-field">
        <div class="cp-label-row"><label class="cp-label" for="cp-directive">Every idea must have</label>${cpQ('directive', 'Every idea must have')}<span class="cp-optional">Optional</span></div>${cpTip('directive', CP_TIPS.directive)}
        <textarea id="cp-directive" class="cp-grow" rows="3">${esc(d.concept_directive || '')}</textarea></div>
    </section>

    <section class="cp-card" aria-labelledby="cp-h-video">
      <h3 class="cp-h" id="cp-h-video">Video</h3>
      <div class="cp-field" role="radiogroup" aria-labelledby="cp-len-label">
        <div class="cp-label-row"><span class="cp-label" id="cp-len-label">Length</span>${cpQ('length', 'Length')}</div>${cpTip('length', CP_TIPS.length)}
        <div class="cp-chips">
          ${presets.map(v => `<label class="cp-chip"><input type="radio" name="cp-length" value="${v}"${!lenCustom && v === len ? ' checked' : ''}><span>${cpChipLabel(v)}</span></label>`).join('')}
          <label class="cp-chip"><input type="radio" name="cp-length" value="custom"${lenCustom ? ' checked' : ''}><span>Custom</span></label>
        </div>
        <div class="cp-custom" id="cp-len-custom"${lenCustom ? '' : ' hidden'}>
          ${unit('h', 'h', Math.floor(len / 3600), 'Hours')}${unit('m', 'min', Math.floor(len % 3600 / 60), 'Minutes')}${unit('s', 's', len % 60, 'Seconds')}
          <span id="cp-len-sum" class="cp-len-sum"></span>
        </div>
        <span class="cp-help" id="cp-long-note" hidden>The whole video is one render, so a long one needs a GPU or ComfyUI service that can render that length.</span>
      </div>
      <div class="cp-field" role="radiogroup" aria-labelledby="cp-format-label" aria-describedby="cp-format-help">
        <div class="cp-label-row"><span class="cp-label" id="cp-format-label">Script format</span>${cpQ('format', 'Script format')}</div>${cpTip('format', CP_TIPS.format)}
        <div class="cp-chips cp-chips-wide">
          ${(d.script_formats || []).map(f => `<label class="cp-chip"><input type="radio" name="cp-format" value="${esc(f.id)}"${f.id === d.script_format ? ' checked' : ''}><span>${esc(f.label)}</span></label>`).join('')}
        </div>
        <span class="cp-help" id="cp-format-help"></span>
      </div>
      <div class="cp-field">
        <div class="cp-label-row"><label class="cp-label" for="cp-size">Picture size</label>${cpQ('size', 'Picture size')}</div>${cpTip('size', CP_TIPS.size)}
        <select id="cp-size">${sizes.map(r => `<option value="${esc(r)}"${r === d.resolution ? ' selected' : ''}>${esc(cpSizeLabel(r))}</option>`).join('')}<option value="custom"${sizeCustom ? ' selected' : ''}>Custom</option></select></div>
      <label class="cp-field" id="cp-size-custom-wrap"${sizeCustom ? '' : ' hidden'}><span class="cp-label">Width x height, in pixels</span>
        <input id="cp-size-custom" value="${sizeCustom ? esc(d.resolution || '') : ''}" placeholder="1440x2560" autocomplete="off" spellcheck="false"></label>
      <div class="cp-field">
        <div class="cp-label-row"><label class="cp-label" for="cp-workflow">Default workflow</label>${cpQ('frames', 'Default workflow')}</div>${cpTip('frames', CP_TIPS.frames)}
        <select id="cp-workflow"><option value="">Same as Settings: ${esc(wfName(cpWorkflow('')))}</option>${wfOptionsHtml(d.workflows || [], d.default_workflow_id, d.duration_s)}</select>
        <p class="cp-help" id="cp-workflow-note" hidden></p>
      </div>
      <div id="cp-advanced"></div>
      <div class="cp-field" role="group" aria-labelledby="cp-w-label" id="cp-weights"${cpWorkflow(d.default_workflow_id).weights.length ? '' : ' hidden'}>
        <div class="cp-label-row"><span class="cp-label" id="cp-w-label">Picture weights</span>${cpQ('weights', 'Picture weights')}</div>${cpTip('weights', CP_TIPS.weights)}
        ${CP_WEIGHTS.map(([k, label]) => `<label class="cp-weight" data-cp-weight="${k}"><span>${label}</span>
          <input type="range" id="cp-w-${k}" min="0" max="1" step="0.05" value="${Number(w[k])}" aria-label="${label} picture weight">
          <output id="cp-w-${k}-out" for="cp-w-${k}">${Number(w[k]).toFixed(2)}</output></label>`).join('')}
      </div>
    </section>

    <section class="cp-card cp-list" aria-labelledby="cp-h-rules">
      <div class="cp-head"><h3 class="cp-h" id="cp-h-rules">Rules</h3><span id="gr-word-count" class="cp-pill"></span></div>
      <p class="cp-help">What ideas and scripts follow. Each rule is optional, and an empty one sends nothing.</p>
      <div id="gr-fields" class="cp-rules">${defs.map(def => cpRuleHtml(def, (d.sections || {})[def.key] || '')).join('')}</div>
    </section>

    <section class="cp-card cp-list cp-ai" aria-labelledby="cp-h-ai">
      <h3 class="cp-h" id="cp-h-ai">AI help</h3>
      <button type="button" class="cp-row" data-cp="draft"><span><b>Draft from a sentence</b><span class="cp-help">Fills what you tick. You check, then save.</span></span>${CP_NEXT}</button>
      <button type="button" class="cp-row" data-cp="check"><span><b>Check the rules</b><span class="cp-help">Finds rules that clash or are missing.</span></span>${CP_NEXT}</button>
    </section>

    <div class="cp-bar" id="cp-bar">
      <span id="cp-bar-text" class="cp-bar-text" role="status"></span>
      ${creativePage.onboarding ? '<button type="button" data-cp="skip">Skip for now</button>' : ''}
      <button type="button" data-cp="undo" id="cp-undo" hidden>Undo</button>
      <button type="button" class="btn-primary" data-cp="save" id="cp-save">Save</button>
    </div>
  </div>`;
}

async function loadCreativeEditor(project, onboarding) {
  const container = document.getElementById('creative-editor-content');
  if (!container) return;
  creativePage.project = project || state.project;
  creativePage.onboarding = !!onboarding;
  creativePage.note = '';
  creativePage.justSaved = false;
  let data;
  try {
    data = await api('GET', `/api/creative-page?project=${encodeURIComponent(creativePage.project)}`);
  } catch (e) {
    container.innerHTML = `<p class="cp-error">Could not load this page: ${esc(e.message)}</p>`;
    return;
  }
  renderCreativePage(data);
}

// keep: after a save or an undo, the rules that were open stay open.
function renderCreativePage(d, keep) {
  const container = document.getElementById('creative-editor-content');
  if (!container) return;
  const open = keep ? [...container.querySelectorAll('details.cp-rule[open]')].map(el => el.dataset.key) : [];
  const advanced = keep && !!container.querySelector('.wfs-project[open]');
  creativePage.data = d;
  creativePage.emptyReasons = {};
  creativePage.settings = JSON.parse(JSON.stringify(d.workflow_settings || {}));
  creativePage.advancedFor = null;
  creativePage.jokesSet = false;
  creativePage.lastLength = Number(d.duration_s) || 24;
  window.__grWordLimit = d.word_limit || 1000;
  window.__grSectionDefs = d.section_defs || [];
  container.innerHTML = creativePageHtml(d);
  container.querySelectorAll('details.cp-rule').forEach(el => { el.open = open.includes(el.dataset.key); });
  cpLooksTidy();
  container.querySelectorAll('textarea.cp-grow').forEach(cpGrow);
  creativePage.saved = cpCollect();
  wireCreativePage(container);
  updateCreativeState();
  if (advanced && container.querySelector('.wfs-project')) container.querySelector('.wfs-project').open = true;
}

function wireCreativePage(container) {
  if (container.dataset.wired) return;
  container.dataset.wired = '1';
  container.addEventListener('input', ev => {
    const t = ev.target;
    if (t.classList.contains('cp-one-line') && /\n/.test(t.value)) t.value = t.value.replace(/\s*\n\s*/g, ' ');
    // Typed in: the draft's reason for leaving it empty no longer applies.
    if (t.dataset.grKey && creativePage.emptyReasons) delete creativePage.emptyReasons[t.dataset.grKey];
    if (t.classList.contains('cp-grow')) cpGrow(t);
    updateCreativeState();
  });
  container.addEventListener('keydown', ev => {
    if (ev.key === 'Enter' && ev.target.classList.contains('cp-one-line')) ev.preventDefault();
    if (ev.key === 'Escape' && container.querySelector('.cp-tip:not([hidden])')) {
      const open = container.querySelector('.cp-q[aria-expanded="true"]');
      cpToggleTip(open);
      open.focus();
    }
  });
  container.addEventListener('change', ev => {
    const t = ev.target;
    if (t.name === 'cp-length') {
      const box = document.getElementById('cp-len-custom');
      box.hidden = t.value !== 'custom';
      if (!box.hidden) {
        // Custom starts from the length picked last, to change from there.
        const s = creativePage.lastLength;
        document.getElementById('cp-len-h').value = Math.floor(s / 3600);
        document.getElementById('cp-len-m').value = Math.floor(s % 3600 / 60);
        document.getElementById('cp-len-s').value = s % 60;
        document.getElementById('cp-len-m').focus();
      }
    }
    if (t.dataset.wfs) cpSetSetting(t.dataset.wfs, wfsTyped(cpWorkflow(document.getElementById('cp-workflow').value), t));
    if (t.dataset.wfsSwitch) cpSetSetting(t.dataset.wfsSwitch, wfsSwitched(cpWorkflow(document.getElementById('cp-workflow').value), t));
    if (t.id === 'cp-size') {
      const wrap = document.getElementById('cp-size-custom-wrap');
      wrap.hidden = t.value !== 'custom';
      if (!wrap.hidden) document.getElementById('cp-size-custom').focus();
    }
    updateCreativeState();
  });
  // toggle does not bubble: listen on the way down.
  container.addEventListener('toggle', ev => {
    if (ev.target.matches && ev.target.matches('details.cp-rule') && ev.target.open) ev.target.querySelectorAll('textarea').forEach(cpGrow);
  }, true);
  container.addEventListener('click', ev => {
    const back = ev.target.closest('[data-wfs-back]');
    if (back) { cpSetSetting(back.dataset.wfsBack, undefined); updateCreativeState(); return; }
    const b = ev.target.closest('[data-cp]');
    if (!b) return;
    const act = b.dataset.cp;
    if (act === 'tip') { cpToggleTip(b); return; }
    if (act === 'add-look') {
      const list = document.getElementById('cp-looks');
      list.insertAdjacentHTML('beforeend', cpLookRow('', list.children.length));
      cpLooksTidy();
      list.lastElementChild.querySelector('textarea').focus();
      updateCreativeState();
    } else if (act === 'remove-look') {
      const row = b.closest('.cp-look');
      const next = row.nextElementSibling || row.previousElementSibling;
      row.remove();
      cpLooksTidy();
      if (next) next.querySelector('textarea').focus();
      updateCreativeState();
    } else if (act === 'save') saveCreativePage();
    else if (act === 'undo') undoCreativePage();
    else if (act === 'skip') skipCreativeSetup();
    else if (act === 'draft') openCreativeDraft();
    else if (act === 'check') checkCreativeRules();
  });
}

function collectGoldenRulesSections() {
  const sections = {};
  document.querySelectorAll('#gr-fields textarea[data-gr-key]').forEach(ta => {
    sections[ta.dataset.grKey] = ta.value;
  });
  return sections;
}

// The page as it is now, in the shape Save sends.
function cpCollect() {
  const root = document.getElementById('creative-editor-content');
  const q = sel => root.querySelector(sel);
  const pick = q('input[name="cp-length"]:checked');
  let duration_s;
  if (!pick || pick.value === 'custom') {
    const n = id => Math.max(0, Math.floor(Number(q(id).value) || 0));
    duration_s = n('#cp-len-h') * 3600 + n('#cp-len-m') * 60 + n('#cp-len-s');
  } else {
    duration_s = Number(pick.value);
  }
  const size = q('#cp-size').value;
  return {
    fields: {
      genre: q('#cp-genre').value.trim(),
      jokes: q('#cp-jokes').checked,
      joke_shapes_off: [...root.querySelectorAll('#cp-shapes input:not(:checked)')].map(el => el.value),
      styles: [...root.querySelectorAll('#cp-looks textarea')].map(t => t.value.replace(/\s+/g, ' ').trim()).filter(Boolean),
      concept_directive: q('#cp-directive').value,
      duration_s,
      resolution: size === 'custom' ? q('#cp-size-custom').value.trim() : size,
      default_workflow_id: q('#cp-workflow').value,
      script_format: (q('input[name="cp-format"]:checked') || {}).value,
    },
    sections: collectGoldenRulesSections(),
    guide_strengths: Object.fromEntries(CP_WEIGHTS.map(([k]) => [k, Number(q(`#cp-w-${k}`).value)])),
    workflow_settings: JSON.parse(JSON.stringify(creativePage.settings)),
  };
}

function cpSettingPairs(now, was) {
  return [...new Set([...Object.keys(now), ...Object.keys(was)])].flatMap(name => {
    const a = now[name] || {}, b = was[name] || {};
    return [...new Set([...Object.keys(a), ...Object.keys(b)])].map(k => [a[k], b[k]]);
  });
}

// The Advanced settings of the workflow picked above. Drawn again when that
// changes or a value does, not while one is being typed.
function cpDrawAdvanced(force) {
  const box = document.getElementById('cp-advanced'), wf = cpWorkflow(document.getElementById('cp-workflow').value);
  if (!force && creativePage.advancedFor === wf.id) return;
  creativePage.advancedFor = wf.id;
  const open = !!box.querySelector('.wfs-project[open]'), more = !!box.querySelector('.wfs-more[open]'), focus = document.activeElement && document.activeElement.id;
  const own = wfsOwn(wf, creativePage.settings);
  box.innerHTML = !(wf.controls || []).length ? '' : wfsDetailsHtml(
    `<p class="wfs-help">For every video of this project made with ${esc(wfName(wf))}. A video can have its own on its page.</p>${wfSettingsHtml(wf, own, null, 'cp-wfs', more)}`,
    wf, own, null, 'wfs-project', open);
  const again = focus && box.querySelector(`#${CSS.escape(focus)}`);
  if (again) again.focus();
}
function cpSetSetting(key, value) {
  const wf = cpWorkflow(document.getElementById('cp-workflow').value);
  const own = { ...wfsOwn(wf, creativePage.settings) };
  if (value === undefined) delete own[key]; else own[key] = value;
  creativePage.settings[wf.settings_key] = own;
  cpDrawAdvanced(true);
}

// How many things differ from the last save: each field, each weight and
// each rule counts once.
function cpChanges(now, was) {
  const f = now.fields, g = was.fields;
  const pairs = [
    [f.genre, g.genre], [f.jokes, g.jokes], [f.joke_shapes_off.join('|'), g.joke_shapes_off.join('|')], [f.styles.join('\n'), g.styles.join('\n')],
    [f.concept_directive.trim(), g.concept_directive.trim()],
    [f.duration_s, g.duration_s], [f.resolution, g.resolution], [f.default_workflow_id, g.default_workflow_id],
    [f.script_format, g.script_format],
    ...CP_WEIGHTS.map(([k]) => [now.guide_strengths[k], was.guide_strengths[k]]),
    ...cpSettingPairs(now.workflow_settings, was.workflow_settings),
    ...Object.keys(was.sections).map(k => [(now.sections[k] || '').trim(), (was.sections[k] || '').trim()]),
  ];
  return pairs.filter(([a, b]) => String(a) !== String(b)).length;
}

function creativePageChanges() {
  if (!document.getElementById('cp-save') || !creativePage.saved) return 0;
  return cpChanges(cpCollect(), creativePage.saved);
}

function cpSavedText() {
  if (creativePage.onboarding) return 'Starting settings';
  if (creativePage.justSaved) return 'Saved just now';
  const at = creativePage.data && creativePage.data.saved_at;
  if (!at) return 'Not saved yet';
  const when = new Date(at * 1000);
  return when.toDateString() === new Date().toDateString() ? 'All saved today'
    : `All saved · ${when.toLocaleDateString(undefined, { day: 'numeric', month: 'short' })}`;
}

// The bar, the counts and the notes, from what is on the page now.
function updateCreativeState() {
  const root = document.getElementById('creative-editor-content');
  if (!root || !creativePage.saved || !document.getElementById('cp-save')) return;
  const d = creativePage.data;
  // A project that never set the switch has it follow the genre being typed.
  if (d.jokes_follow_genre && !creativePage.jokesSet) {
    const genre = document.getElementById('cp-genre').value.toLowerCase();
    document.getElementById('cp-jokes').checked = (d.funny_genres || []).some(w => genre.includes(w));
  }
  const now = cpCollect();
  document.getElementById('cp-shapes').hidden = !now.fields.jokes;
  document.getElementById('cp-shapes-none').hidden = !!root.querySelector('#cp-shapes input:checked');
  CP_WEIGHTS.forEach(([k]) => { document.getElementById(`cp-w-${k}-out`).textContent = now.guide_strengths[k].toFixed(2); });
  const wf = cpWorkflow(now.fields.default_workflow_id), wfNote = document.getElementById('cp-workflow-note');
  cpDrawAdvanced();
  document.getElementById('cp-weights').hidden = !wf.weights.length;
  root.querySelectorAll('[data-cp-weight]').forEach(el => { el.hidden = !wf.weights.includes(el.dataset.cpWeight); });
  document.getElementById('cp-format-help').textContent = ((d.script_formats || []).find(f => f.id === now.fields.script_format) || {}).help || '';
  wfNote.hidden = !wfTooLong(wf, now.fields.duration_s);
  wfNote.textContent = wfNote.hidden ? '' : `It makes up to ${Math.floor(wf.max_s)} s, and this project's videos are ${now.fields.duration_s} s. Pick another one.`;
  const len = now.fields.duration_s;
  const maxLen = d.max_duration_s || 43200;
  if (!root.querySelector('input[name="cp-length"][value="custom"]:checked') && len) creativePage.lastLength = len;
  document.getElementById('cp-len-sum').textContent = len ? `= ${fmtLength(len)}` : '';
  document.getElementById('cp-long-note').hidden = !(len > 60);

  const defs = d.section_defs || [];
  let words = 0, filled = 0;
  defs.forEach(def => {
    const text = now.sections[def.key] || '';
    const n = cpWords(text);
    words += n;
    if (n) filled++;
    const el = root.querySelector(`details.cp-rule[data-key="${def.key}"]`);
    if (!el) return;
    el.querySelector('.cp-rule-count').textContent = `${n} w`;
    const preview = el.querySelector('.cp-rule-preview');
    const p = cpRulePreview(def.key, text);
    preview.textContent = p.text;
    preview.className = `cp-rule-preview ${p.cls}`;
  });
  const limit = d.word_limit || 1000;
  const pill = document.getElementById('gr-word-count');
  pill.textContent = words > limit ? `${words} / ${limit} words, ${words - limit} too many` : `${filled} of ${defs.length} · ${words} / ${limit} words`;
  pill.classList.toggle('is-bad', words > limit);

  const problem = !now.fields.genre ? 'Add a genre.'
    : !now.fields.styles.length ? 'Add a look.'
    : !(len >= 1 && len <= maxLen) ? `Length must be between 1 second and ${maxLen / 3600} hours.`
    : !/^\s*\d+\s*[x×]\s*\d+\s*$/i.test(now.fields.resolution) ? 'Picture size must be width x height, for example 512x896.'
    : words > limit ? `Cut ${words - limit} words from the rules.` : '';
  const n = cpChanges(now, creativePage.saved);
  const bar = document.getElementById('cp-bar-text');
  // After a draft the bar says what to do next, not how many changes.
  const text = problem || (n ? creativePage.note || `${n === 1 ? '1 change' : `${n} changes`} not saved` : cpSavedText());
  if (bar.textContent !== text) bar.textContent = text;
  bar.classList.toggle('is-bad', !!problem);
  bar.classList.toggle('is-dirty', !problem && n > 0);
  document.getElementById('cp-undo').hidden = !n;
  document.getElementById('cp-save').disabled = !!problem || !(n || creativePage.onboarding);
}

async function saveCreativePage() {
  const btn = document.getElementById('cp-save');
  if (!btn || btn.disabled) return;
  const body = { project: creativePage.project, ...cpCollect() };
  btn.disabled = true;
  btn.textContent = 'Saving…';
  let data;
  try {
    data = await api('POST', '/api/creative-page', body);
  } catch (e) {
    btn.textContent = 'Save';
    updateCreativeState();
    const bar = document.getElementById('cp-bar-text');
    bar.textContent = e.message;
    bar.classList.add('is-bad');
    return;
  }
  creativePage.note = '';
  if (creativePage.onboarding) { await finishCreativeSetup(); return; }
  creativePage.justSaved = true;
  renderCreativePage(data, true);
}

async function undoCreativePage() {
  const n = creativePageChanges();
  if (!n || !await confirmModal(`Undo ${n === 1 ? 'the change' : `all ${n} changes`} since the last save?`, 'Undo')) return;
  creativePage.note = '';
  renderCreativePage(creativePage.data, true);
}

async function finishCreativeSetup() {
  const name = creativePage.project;
  state.pendingNewProject = null;
  creativePage.onboarding = false;
  creativePage.saved = null;
  await selectProject(name);
}

async function skipCreativeSetup() {
  const n = creativePageChanges();
  if (n && !await confirmModal(`Skip without saving ${n === 1 ? 'the change' : `the ${n} changes`}? The project keeps the settings it started with.`, 'Skip')) return;
  await finishCreativeSetup();
}

window.addEventListener('beforeunload', ev => {
  if (creativePageChanges()) { ev.preventDefault(); ev.returnValue = ''; }
});

// Draft from a sentence: one AI call fills the ticked parts of the form.
function openCreativeDraft() {
  const d = creativePage.data;
  if (!d || document.getElementById('cp-draft')) return;
  const opener = document.activeElement;
  const overlay = document.createElement('div');
  overlay.className = 'mf-confirm-overlay cp-sheet-wrap';
  overlay.id = 'cp-draft';
  const call = d.backend === 'gemini' ? 'One Gemini call.' : 'One call to the local model.';
  overlay.innerHTML = `
    <div class="cp-sheet" role="dialog" aria-modal="true" aria-labelledby="cp-draft-title">
      <span class="cp-grip" aria-hidden="true"></span>
      <div class="cp-field">
        <h2 id="cp-draft-title">Draft with AI</h2>
        <p class="cp-help">Say what the channel is. The AI fills the form; nothing is used until you save.</p>
      </div>
      <label class="cp-field"><span class="cp-label">The channel in a sentence or two</span>
        <textarea id="cp-draft-sentence" rows="4" placeholder="Proud animals with one real habit, a deadpan voice-over, and something that always fights back.">${esc(creativePage.sentence)}</textarea></label>
      <fieldset class="cp-field cp-set cp-ticks"><legend class="cp-label">Fill in</legend>
        <label><input type="checkbox" value="channel" checked>Genre and looks</label>
        <label><input type="checkbox" value="directive" checked>Every idea must have</label>
        <label><input type="checkbox" value="rules" checked>The ${(d.section_defs || []).length} rules</label>
      </fieldset>
      <p class="cp-help">${call} What you tick is replaced in the form.</p>
      <p class="cp-sheet-error" role="alert" hidden></p>
      <div class="cp-sheet-actions"><button type="button" data-act="cancel">Cancel</button><button type="button" class="btn-primary" data-act="draft">Draft</button></div>
    </div>`;
  document.body.appendChild(overlay);
  let busy = false;
  const onKey = ev => { if (ev.key === 'Escape') close(); };
  const close = () => {
    if (busy) return;
    overlay.remove();
    document.removeEventListener('keydown', onKey);
    if (opener && opener.isConnected) opener.focus();
  };
  document.addEventListener('keydown', onKey);
  overlay.addEventListener('click', async ev => {
    if (ev.target === overlay) { close(); return; }
    const btn = ev.target.closest('[data-act]');
    if (!btn) return;
    if (btn.dataset.act === 'cancel') { close(); return; }
    const parts = [...overlay.querySelectorAll('.cp-ticks input:checked')].map(i => i.value);
    const err = overlay.querySelector('.cp-sheet-error');
    if (!parts.length) { err.textContent = 'Tick at least one part.'; err.hidden = false; return; }
    const cancel = overlay.querySelector('[data-act="cancel"]');
    creativePage.sentence = overlay.querySelector('#cp-draft-sentence').value.trim();
    busy = true;
    btn.disabled = cancel.disabled = true;
    btn.innerHTML = '<span class="mf-spinner"></span>Drafting…';
    err.hidden = true;
    try {
      const now = cpCollect();
      const draft = await api('POST', '/api/creative-page/draft', {
        project: creativePage.project, sentence: creativePage.sentence, parts,
        current: { ...now.fields, sections: now.sections },
      });
      busy = false;
      close();
      applyCreativeDraft(draft);
    } catch (e) {
      busy = false;
      btn.disabled = cancel.disabled = false;
      btn.textContent = 'Draft';
      err.textContent = e.message;
      err.hidden = false;
    }
  });
  // On a phone the keyboard would cover the sheet before it is read.
  if (!phoneLayout.matches) overlay.querySelector('#cp-draft-sentence').focus();
}

// An empty answer for a part leaves what the form has.
function applyCreativeDraft(draft) {
  const root = document.getElementById('creative-editor-content');
  if (!root || !document.getElementById('cp-save')) return;
  if (draft.genre) root.querySelector('#cp-genre').value = draft.genre;
  if (draft.styles && draft.styles.length) {
    root.querySelector('#cp-looks').innerHTML = draft.styles.slice(0, CP_MAX_LOOKS).map(cpLookRow).join('');
    cpLooksTidy();
    root.querySelectorAll('#cp-looks textarea').forEach(cpGrow);
  }
  if (draft.concept_directive) {
    const ta = root.querySelector('#cp-directive');
    ta.value = draft.concept_directive;
    cpGrow(ta);
  }
  // A rule the draft left empty with a reason is cleared, and says why;
  // one left empty without a reason is a missing answer and keeps its text.
  if (draft.sections) creativePage.emptyReasons = {};
  Object.entries(draft.sections || {}).forEach(([key, text]) => {
    const ta = document.getElementById(`gr-${key}`);
    const reason = (draft.empty_reasons || {})[key];
    if (!ta) return;
    if (text) ta.value = text;
    else if (reason) { ta.value = ''; creativePage.emptyReasons[key] = reason; }
    cpGrow(ta);
  });
  creativePage.note = 'Draft filled in. Read each part, then save.';
  updateCreativeState();
}

function checkCreativeRules() {
  goldenRulesReviewModal({ start: 'Check these rules. Do any clash with each other or with the script layout, and is anything missing that a video needs?' });
}

// "Review with AI" opens a propose/discuss/accept conversation, same
// shape as the video-review feedback flow (the player's note box):
// the AI proposes a rewrite (whole set or, on request, just specific
// sections -- see discuss_golden_rules's docstring), the human can push
// back and iterate, and only Accept actually writes anything -- reusing
// feedbackChatLogHtml/scrollFeedbackChatToBottom/onFeedbackTextareaKeydown
// since the interaction shape is identical, just against golden_rules.md
// sections instead of a spec's fields.
// Plain listing of what's actually saved right now -- shown as the
// modal's opening bubble with NO AI call, per explicit feedback: the
// human should see the actual current content and be asked what they
// want changed, not have the AI immediately propose a rewrite of
// everything on open.
function goldenRulesCurrentSummaryHtml() {
  const defs = window.__grSectionDefs || [];
  const sections = collectGoldenRulesSections();
  return defs.map(d => {
    const val = (sections[d.key] || '').trim();
    const shown = val ? (val.length > 220 ? val.slice(0, 220) + '…' : val) : null;
    return `<div class="mt-3"><strong>${esc(d.label)}:</strong> ${shown ? esc(shown) : '<span class="muted">(empty)</span>'}</div>`;
  }).join('');
}

// Renders a before/after block for each section a proposal actually
// changed, one Accept button PER section (not one blanket accept for
// everything) -- per explicit feedback, since a multi-section proposal
// should let the human take some changes and leave others. Accept sits
// at the BOTTOM of its own block (after the human has read the diff,
// not before) and turns green in place once clicked -- the button IS
// the status signal, no separate banner needed. msgIndex/acceptedKeys
// let an already-accepted section render its button in the applied
// state on re-render. Fed into feedbackChatLogHtml's msg.diffHtml
// passthrough.
// A proposal message's section keys that both (a) actually differ from
// beforeSections -- the model sometimes returns a key it didn't really
// change -- and (b) aren't accepted yet. The one source both the
// "Accept all (N)" count and acceptAllInMessage's actual work list pull
// from, so the number shown always matches what clicking it does.
function goldenRulesPendingKeys(msg) {
  if (!msg || !msg.proposedSections) return [];
  const before = msg.beforeSections || {};
  const accepted = msg.acceptedKeys || {};
  return Object.keys(msg.proposedSections).filter(key =>
    !accepted[key] && (before[key] || '').trim() !== (msg.proposedSections[key] || '').trim());
}

function goldenRulesDiffHtml(before, proposed, msgIndex, acceptedKeys) {
  const defs = window.__grSectionDefs || [];
  const labelFor = key => (defs.find(d => d.key === key) || {}).label || key;
  acceptedKeys = acceptedKeys || {};
  return Object.keys(proposed || {}).map(key => {
    const oldVal = (before[key] || '').trim();
    const newVal = (proposed[key] || '').trim();
    if (oldVal === newVal) return '';
    const applied = acceptedKeys[key];
    return `
      <div class="card" style="margin-top:0.4rem;padding:0.5rem;font-size:0.85em">
        <div class="fw-600">${esc(labelFor(key))}</div>
        <div class="mt-3 muted">Current:</div>
        <div style="white-space:pre-wrap;opacity:0.65;text-decoration:line-through">${esc(oldVal || '(empty)')}</div>
        <div class="mt-3 muted">Proposed:</div>
        <div class="pre-wrap">${esc(newVal || '(empty)')}</div>
        <div class="mt-5 justify-end row">
          <button type="button" class="flex-none w-auto gr-diff-accept-btn ${applied ? 'btn-success' : 'btn-primary'}"
                 
                  data-msg-index="${msgIndex}" data-key="${esc(key)}" ${applied ? 'disabled' : ''}>${applied ? 'Accepted ✓' : 'Accept'}</button>
        </div>
      </div>`;
  }).join('');
}

// opts.start: the first question, asked as soon as it opens ("Check the
// rules"). Accepted changes go into the page, which saves them.
function goldenRulesReviewModal(opts = {}) {
  return new Promise((resolve) => {
    const overlay = document.createElement('div');
    overlay.className = 'mf-confirm-overlay';
    document.body.appendChild(overlay);
    // Opening bubble is a static summary, not an AI call -- see
    // goldenRulesCurrentSummaryHtml's own comment.
    let review = {
      generating: false, appliedAny: false,
      history: [{ role: 'assistant', text: 'These are the rules as they are on the page.',
                  diffHtml: goldenRulesCurrentSummaryHtml(), isStaticSummary: true }],
    };
    const render = () => {
      // Diff blocks are recomputed fresh every render from each
      // message's own stored proposedSections/acceptedKeys (not baked
      // once at push-time) so an Accept click's effect (button ->
      // "Accepted ✓") shows up immediately on re-render.
      review.history.forEach((msg, i) => {
        if (msg.proposedSections) {
          msg.diffHtml = goldenRulesDiffHtml(msg.beforeSections, msg.proposedSections, i, msg.acceptedKeys || {});
        }
      });
      // "Accept all" only applies to the LAST assistant message's own
      // still-pending sections (same scope "Try again" already uses) --
      // each individual Accept button next to it stays the way to take
      // some sections and leave others. Uses the same "actually differs
      // from beforeSections" filter goldenRulesDiffHtml applies when
      // deciding which blocks to even render -- a key the model
      // returned but left unchanged from the current value must not
      // count here either, or the count won't match what's visible.
      const lastAssistantIdx = review.history.map(m => m.role).lastIndexOf('assistant');
      const lastAssistant = lastAssistantIdx >= 0 ? review.history[lastAssistantIdx] : null;
      const pendingKeys = lastAssistant ? goldenRulesPendingKeys(lastAssistant) : [];
      const pendingCount = pendingKeys.length;
      const canRetry = !review.generating && review.lastMessage;
      const actionsHtml = canRetry ? `
        <div class="mt-4 gap-3 row">
          <button type="button" id="gr-modal-retry">Try again</button>
          ${pendingCount > 0 ? `<button type="button" id="gr-modal-accept-all" class="btn-primary">Accept all (${pendingCount})</button>` : ''}
        </div>` : '';
      overlay.innerHTML = `
        <div class="card mf-confirm-card">
          <p class="mf-confirm-message">Check the rules</p>
          <p class="text-sm muted">An accepted change goes into the page. Save there to keep it.</p>
          <div class="chat-log" id="gr-modal-chat-log">${feedbackChatLogHtml(review, actionsHtml)}</div>
          ${!review.generating ? `
            <div class="mt-5 row row-end">
              <button type="button" id="gr-modal-close" class="btn-primary">Close</button>
            </div>
            <div class="mt-5 items-start gap-3 row">
              <textarea id="gr-modal-reply" rows="2" class="flex-1" spellcheck="true"
                placeholder="e.g. 'just tighten the tone section', 'why is anatomy so long?', 'do that'..."></textarea>
              <button type="button" id="gr-modal-reply-btn" class="btn-primary">Send</button>
            </div>` : ''}
        </div>`;
      scrollFeedbackChatToBottom('gr-modal-chat-log');
      overlay.querySelectorAll('.gr-diff-accept-btn').forEach(btn => {
        btn.onclick = () => acceptOneSection(parseInt(btn.dataset.msgIndex, 10), btn.dataset.key);
      });
      if (review.generating) return;
      overlay.querySelector('#gr-modal-close').onclick = () => { overlay.remove(); resolve(review.appliedAny); };
      const retryBtn = overlay.querySelector('#gr-modal-retry');
      if (retryBtn) retryBtn.onclick = () => generate(review.lastMessage, null);
      const acceptAllBtn = overlay.querySelector('#gr-modal-accept-all');
      if (acceptAllBtn) acceptAllBtn.onclick = () => acceptAllInMessage(lastAssistantIdx);
      const doReply = () => {
        const input = overlay.querySelector('#gr-modal-reply');
        const msg = input.value.trim();
        if (!msg) return;
        generate(msg, msg);
      };
      overlay.querySelector('#gr-modal-reply-btn').onclick = doReply;
      overlay.querySelector('#gr-modal-reply').addEventListener('keydown', (ev) => onFeedbackTextareaKeydown(ev, doReply));
    };
    // apiMessage is always sent; displayMessage is null for "Try again"
    // (same request resent, nothing new to show as a user bubble).
    const generate = async (apiMessage, displayMessage) => {
      const history = review.history;
      if (displayMessage) history.push({ role: 'user', text: displayMessage });
      const beforeSections = collectGoldenRulesSections();
      review = { generating: true, history, appliedAny: review.appliedAny, lastMessage: apiMessage };
      render();
      const project = creativePage.project || state.project;
      try {
        const apiHistory = history.filter(h => !h.isStaticSummary).map(h => ({ role: h.role, content: h.text }));
        const result = await api('POST', '/api/golden-rules/discuss', {
          project, sections: beforeSections, message: apiMessage, history: apiHistory,
        });
        const bubbleText = result.kind === 'advice' ? result.text : (result.change_summary || 'The AI proposed changes.');
        const hasSections = result.kind === 'proposal' && result.sections && Object.keys(result.sections).length;
        history.push({
          role: 'assistant', text: bubbleText, model: result.model,
          beforeSections: hasSections ? beforeSections : null,
          proposedSections: hasSections ? result.sections : null,
          acceptedKeys: {},
        });
      } catch (e) {
        history.push({ role: 'assistant', text: e.message, isError: true });
      }
      review = { generating: false, history, appliedAny: review.appliedAny, lastMessage: apiMessage };
      render();
    };
    // Shared by both the per-section Accept button and Accept all --
    // applies+saves whichever keys are passed, marking each accepted in
    // place (the button itself turning green IS the status signal now,
    // no separate banner -- see goldenRulesDiffHtml).
    const acceptKeysInMessage = async (msgIndex, keys) => {
      const msg = review.history[msgIndex];
      if (!msg || !msg.proposedSections || !keys.length) return;
      keys.forEach(key => {
        const ta = document.getElementById(`gr-${key}`);
        if (!ta) return;
        ta.value = msg.proposedSections[key] || '';
        const rule = ta.closest('details');
        if (rule) rule.open = true;
        cpGrow(ta);
      });
      updateCreativeState();
      msg.acceptedKeys = { ...(msg.acceptedKeys || {}) };
      keys.forEach(key => { msg.acceptedKeys[key] = true; });
      review.appliedAny = true;
      render();
    };
    const acceptOneSection = (msgIndex, key) => acceptKeysInMessage(msgIndex, [key]);
    const acceptAllInMessage = (msgIndex) => {
      acceptKeysInMessage(msgIndex, goldenRulesPendingKeys(review.history[msgIndex]));
    };
    overlay.onclick = (ev) => { if (ev.target === overlay && !review.generating) { overlay.remove(); resolve(review.appliedAny); } };
    render();
    if (opts.start) generate(opts.start, opts.start);
  });
}

// Master concept-list management -- lets a human review/rewrite raw
// ideas from concepts.md directly, per explicit request ("how can i
// manage the master concept list, say i want to delete some ideas").
// Deliberately edit-in-place only, no delete: these numbers become the
// actual video/upload numbers once specced, uploaded strictly in
// order, so removing an entry would leave a permanent gap in a
// sequence where gaps genuinely matter -- if an idea isn't wanted,
// type a different one over it instead, keeping the numbering dense
// with no renumbering ever needed. Defaults to hiding already-specced
// entries (a toggle shows them) since editing concepts.md text has no
// effect on a spec/video that already exists -- see
// replace_concept_entry's own docstring for why that's safe.
// The one exception: an idea on a number a video imported from the
// channel holds (DreamCatchAi's first ideas landed on #1-#5) can never
// be made there, so it can be moved to the end of the plan or removed;
// neither leaves a gap. Those always show, with their own buttons.
async function openConceptListModal() {
  const overlay = document.createElement('div');
  overlay.className = 'mf-confirm-overlay';
  document.body.appendChild(overlay);
  let entries = [];
  let showUsed = false;
  let conceptListChanged = false;
  // Moved ideas belong in the Tales list's Ideas: reload it on close.
  const close = async () => {
    overlay.remove();
    if (!conceptListChanged) return;
    // The Tales list's range and "left in the concept list" come from status.
    await refreshStatusCounts();
    if (state.view === 'tales') renderTalesView();
  };
  const render = (loading) => {
    const stray = entries.filter(e => e.taken_by);
    const visible = entries.filter(e => e.taken_by || showUsed || !e.has_spec);
    const removable = e => !e.taken_by && !e.empty && !e.published && !e.has_video;
    const rows = visible.map(e => e.taken_by ? `
      <tr class="cl-stray">
        <td>#${e.number} <span class="badge badge-warn" title="${esc(e.taken_by)} already went out as #${e.number}">taken</span></td>
        <td>${esc(e.raw)}</td>
        <td class="cl-actions"><button type="button" class="cl-move" data-number="${e.number}">Move to end</button>
          <button type="button" class="cl-remove" data-number="${e.number}">Remove</button></td>
      </tr>` : `
      <tr>
        <td>#${e.number}${e.has_spec ? ' <span class="badge badge-ok" title="A spec already exists for this number -- editing this list entry has no effect on it.">used</span>' : ''}</td>
        <td>
          <input type="text" class="w-full cl-raw" data-number="${e.number}" value="${esc(e.raw)}"${e.empty ? ' placeholder="Empty: type an idea"' : ''}>
        </td>
        <td class="cl-actions"><button type="button" class="cl-save" data-number="${e.number}">Save</button>${removable(e)
          ? `<button type="button" class="cl-remove" data-number="${e.number}">Remove</button>` : ''}</td>
      </tr>`).join('');
    overlay.innerHTML = `
      <div class="max-w-44r card mf-confirm-card">
        <p class="mf-confirm-message">Manage concept list</p>
        <p class="text-sm muted">Ideas from concepts.md, one per number. Numbers are publish
          dates, so removing an idea leaves its number empty until a new idea fills it.</p>
        ${stray.length ? `<div class="cl-stray-note"><p class="text-sm">${stray.length === 1 ? '1 idea sits' : `${stray.length} ideas sit`}
          on numbers your channel's videos already use, so ${stray.length === 1 ? 'it' : 'they'} can't be made there.
          Move ${stray.length === 1 ? 'it' : 'them'} to the end of the plan, or remove ${stray.length === 1 ? 'it' : 'them'}.</p>
          ${stray.length > 1 ? `<button type="button" id="cl-move-all">Move all ${stray.length} to the end</button>` : ''}</div>` : ''}
        <label class="items-center gap-4 row"><input type="checkbox" id="cl-show-used" ${showUsed ? 'checked' : ''}> Show already-specced entries too</label>
        ${loading ? '<p class="muted"><span class="mf-spinner"></span>Loading...</p>' : (visible.length ? `
        <div style="max-height:50vh;overflow-y:auto;margin-top:0.4rem">
          <table class="w-full">
            <thead><tr><th>#</th><th>Idea</th><th></th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>` : `<p class="muted">${entries.length ? 'Nothing to show (all entries are already specced -- check the box above to see them).' : 'No concept-list entries for this project yet.'}</p>`)}
        <div class="mt-8 row row-end">
          <button type="button" id="cl-close" class="btn-primary">Close</button>
        </div>
      </div>`;
    overlay.querySelector('#cl-close').onclick = close;
    overlay.querySelector('#cl-show-used').onchange = (ev) => { showUsed = ev.target.checked; render(false); };
    if (loading) return;
    const act = async (btn, path, body) => {
      btn.disabled = true;
      try {
        await api('POST', path, { project: state.project, ...body });
        await load();
        conceptListChanged = true;
      } catch (e) {
        btn.disabled = false;
        alert(e.message);
      }
    };
    const moveAll = overlay.querySelector('#cl-move-all');
    if (moveAll) moveAll.onclick = () => act(moveAll, '/api/concept-list/move', { numbers: stray.map(e => e.number) });
    overlay.querySelectorAll('.cl-move').forEach(btn => {
      btn.onclick = () => act(btn, '/api/concept-list/move', { numbers: [Number(btn.dataset.number)] });
    });
    overlay.querySelectorAll('.cl-remove').forEach(btn => {
      btn.onclick = () => {
        const e = entries.find(x => x.number === Number(btn.dataset.number));
        const msg = e.taken_by ? `Remove idea #${e.number}, "${e.title}"? A copy of the list is kept.`
          : `Remove idea #${e.number}, "${e.title}"? #${e.number} stays in the plan, empty, until a new idea fills it.${e.has_spec ? ' Its script goes too.' : ''} A copy is kept.`;
        if (confirm(msg)) {
          act(btn, '/api/concept-list/remove', { number: e.number });
        }
      };
    });
    overlay.querySelectorAll('.cl-save').forEach(btn => {
      btn.onclick = async () => {
        const number = parseInt(btn.dataset.number, 10);
        const input = overlay.querySelector(`.cl-raw[data-number="${number}"]`);
        const text = input.value.trim();
        if (!text) { alert('Cannot save an empty idea -- type a replacement or leave the original text.'); return; }
        try {
          await withSaveButtonFeedback(btn, () =>
            api('POST', '/api/concept-list/replace', { project: state.project, number, text }));
          const e = entries.find(x => x.number === number);
          if (e) e.raw = text;
        } catch (e) { /* button itself already shows the failure */ }
      };
    });
  };
  const load = async () => {
    render(true);
    try {
      const data = await api('GET', `/api/concept-list?project=${encodeURIComponent(state.project)}`);
      entries = data.entries || [];
    } catch (e) {
      overlay.innerHTML = `<div class="card mf-confirm-card"><pre>ERROR: ${esc(e.message)}</pre>
        <div class="row row-end"><button type="button" onclick="this.closest('.mf-confirm-overlay').remove()" class="btn-primary">Close</button></div></div>`;
      return;
    }
    render(false);
  };
  overlay.onclick = (ev) => { if (ev.target === overlay) close(); };
  await load();
}

// ---------------------------------------------------------------------
// Boot-time dependency check -- runs once on page load (in parallel with
// the normal project list, never blocking it). No separate dependency
// popup of its own (removed 2026-08-16, per explicit direction: "force
// the settings window to popup if the services are not available...
// saves on code and provides the user an opportunity to make their
// settings on first load but also review if something fails") -- when
// anything needs attention, this just opens Settings directly, which
// already shows the same per-field OK/NOK badges (with the same
// checking-spinner treatment, see loadInlineDepsStatus), URL fields, and
// the Gemini authentication section -- one surface instead of two
// duplicating most of the same information and actions.
function depNeedsAttention(r, config) {
  const status = r.status || (r.found ? 'ok' : 'error');
  if (status === 'ok') return false;
  // A non-critical "undefined" (an optional backend simply not
  // configured, e.g. Ollama when everything's set to Gemini instead) is
  // expected, not a problem -- only surfaced quietly in Settings' own
  // amber badge, never as a reason to force Settings open.
  if (r.name === 'Ollama service' && config && config.creative_backend === 'gemini' && state.geminiEnabled) return false;
  if (status === 'undefined') return !!r.critical;
  return true;
}

async function checkDependenciesOnBoot() {
  try {
    const [data, config] = await Promise.all(
      [api('GET', '/api/dependencies'), api('GET', '/api/config'), loadLocalAddresses(), fetchGeminiEnabledStatus()]);
    if (data.results.some(r => depNeedsAttention(r, config))) openSettings();
  } catch (e) {
    // The check itself failing (e.g. web server not fully up yet) should
    // never block the app from loading.
  }
}

// A spinner + counting-down seconds figure, not just static "Checking..."
// text -- a button that LOOKS the same for 10 straight seconds reads as
// frozen even with accurate wording next to it. The number counting down
// is itself the proof the page is still alive and doing something,
// independent of the words.
function startCheckingCountdown(btn, seconds) {
  let remaining = seconds;
  const render = () => { btn.innerHTML = `<span class="mf-spinner"></span>Checking (up to ${remaining}s)...`; };
  render();
  const id = setInterval(() => {
    remaining -= 1;
    if (remaining <= 0) { clearInterval(id); btn.innerHTML = `<span class="mf-spinner"></span>Still checking...`; return; }
    render();
  }, 1000);
  return id;
}

// Every ".mf-help" ? icon carries its real explanation only in a title=
// attribute, which is invisible to keyboard users (no hover) and to most
// screen readers (title is announced inconsistently, if at all). Rather
// than hand-editing every literal occurrence across the file (settings
// tooltips, table column hints, etc. -- dozens, and most are rebuilt via
// innerHTML swaps at runtime), a MutationObserver enhances every one as
// it appears: tabindex so Tab/Shift+Tab can reach it, aria-label so a
// screen reader announces the same text a sighted hovering user sees.
function enhanceHelpIcon(el) {
  if (el.hasAttribute('tabindex')) return;
  el.setAttribute('tabindex', '0');
  el.setAttribute('role', 'button');
  const t = el.getAttribute('title');
  if (t) el.setAttribute('aria-label', t);
}
document.querySelectorAll('.mf-help').forEach(enhanceHelpIcon);
new MutationObserver((mutations) => {
  for (const m of mutations) {
    for (const node of m.addedNodes) {
      if (node.nodeType !== 1) continue;
      if (node.matches && node.matches('.mf-help')) enhanceHelpIcon(node);
      node.querySelectorAll && node.querySelectorAll('.mf-help').forEach(enhanceHelpIcon);
    }
  }
}).observe(document.body, { childList: true, subtree: true });

// The same explanation on a tap or click: a title= only shows on hover,
// which a phone doesn't have. Also for status pills, whose detail lives in
// their title= too, and for the trend chart's day columns.
let helpBubble = null;
function closeHelpBubble() { if (helpBubble) { helpBubble.remove(); helpBubble = null; } }
document.addEventListener('click', (ev) => {
  if (helpBubble && helpBubble.contains(ev.target)) return;   // its links
  const el = ev.target.closest('.mf-help[title], .badge[title], .health-light, svg rect');
  const chartTitle = el && el.querySelector('title');
  const text = el && (chartTitle ? chartTitle.textContent : el.title);
  const light = el && el.matches('.health-light');
  const reopen = el && !(helpBubble && helpBubble.anchor === el);
  closeHelpBubble();
  if (!reopen || !(light || (text && typeof text === 'string'))) return;
  ev.preventDefault();   // inside a <label> it would also toggle the field
  ev.stopPropagation();
  helpBubble = document.createElement('div');
  helpBubble.className = 'help-bubble';
  helpBubble.setAttribute('role', 'status');
  // Upload's notes end with the address of YouTube's own page.
  helpBubble.innerHTML = light ? healthDetailsHtml()
    : esc(text).replace(/https?:\/\/[^\s<]+[^\s<.,)]/g, u => `<a href="${u}" target="_blank" rel="noopener">${u}</a>`);
  helpBubble.anchor = el;
  document.body.appendChild(helpBubble);
  const at = chartTitle ? new DOMRect(ev.clientX, ev.clientY, 0, 0) : el.getBoundingClientRect(), box = helpBubble.getBoundingClientRect();
  const below = at.bottom + 8 + box.height < window.innerHeight;
  helpBubble.style.top = `${Math.max(8, below ? at.bottom + 8 : at.top - 8 - box.height)}px`;
  helpBubble.style.left = `${Math.max(8, Math.min(at.left, document.documentElement.clientWidth - box.width - 8))}px`;
}, true);
document.addEventListener('keydown', (ev) => {
  // Real full screen ends on Esc by itself; the page-covering player
  // (iPhone, or where full screen is refused) needs telling.
  if (ev.key === 'Escape' && document.body.classList.contains('player-is-full')) exitPlayerFull();
  if (ev.key === 'Escape') closeHelpBubble();
  else if ((ev.key === 'Enter' || ev.key === ' ') && ev.target.matches && ev.target.matches('.mf-help')) { ev.preventDefault(); ev.target.click(); }
});
window.addEventListener('scroll', (ev) => { if (ev.target !== helpBubble) closeHelpBubble(); }, { passive: true, capture: true });

// ---- Connection light ------------------------------------------------
// Whether the GPU machine (ComfyUI) and the project's YouTube sign-in work
// (h_health), asked once a minute while the page is on screen. The light is
// always in view; a banner says in words what is broken and offers the fix.
const HEALTH_EVERY_MS = 60000;
let health = null, healthAt = 0, healthMissed = 0;

async function checkHealth({ force = false, only = '' } = {}) {
  const project = state.project;
  const query = new URLSearchParams({ ...(project ? { project } : {}), ...(force ? { force: '1' } : {}), ...(only ? { only } : {}) });
  try {
    const answer = await api('GET', `/api/health?${query}`);
    if (project !== state.project) return;   // another project was opened meanwhile
    if (only) answer.youtube = health && health.youtube;
    health = answer;
    healthMissed = 0;
  } catch (e) {
    healthMissed += 1;
  }
  healthAt = Date.now();
  renderHealth();
}

// One entry per thing that is not as it should be, worst first. banner:
// false for what only the light's details mention.
function healthProblems() {
  if (healthMissed > 1) {
    return [{ key: 'tool', short: 'Tool not answering', text: 'Dream Pipeline is not answering. It may be restarting, or this device is offline.',
              button: '<button type="button" onclick="checkHealthNow(this)">Check again</button>' }];
  }
  const out = [], h = health || {};
  if (h.comfyui && h.comfyui.state === 'down') {
    out.push({ key: `comfyui ${h.comfyui.since}`, short: 'ComfyUI not answering',
               text: `ComfyUI (the GPU machine) has not answered since ${sinceText(h.comfyui.since)}. Drawing and rendering wait for it.`,
               button: '<button type="button" onclick="checkHealthNow(this)">Check again</button>' });
  }
  if (h.comfyui && h.comfyui.state === 'ok' && h.comfyui.still_busy_since) {
    out.push({ key: `busy ${h.comfyui.still_busy_since}`, short: 'ComfyUI still busy',
               text: `ComfyUI is still working on the render cancelled at ${sinceText(h.comfyui.still_busy_since)}. New renders wait behind it. If it doesn't end, restart ComfyUI.`,
               button: '<button type="button" onclick="checkHealthNow(this)">Check again</button>' });
  }
  if (h.youtube && h.youtube.state === 'expired') {
    out.push({ key: 'youtube', short: 'YouTube sign-in expired',
               text: 'The YouTube sign-in has expired. Uploads fail and the numbers stand still until you reconnect.',
               button: '<button type="button" class="btn-primary" onclick="reconnectYoutube()">Reconnect</button>' });
  }
  return out;
}

function sinceText(seconds) {
  const at = new Date(seconds * 1000);
  return at.toDateString() === new Date().toDateString()
    ? at.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' }) : fmtWhen(at.toISOString());
}

function renderHealth() {
  syncYouTubeUpdate();
  const problems = healthProblems();
  const light = document.getElementById('health-light');
  light.classList.toggle('is-bad', problems.length > 0);
  light.classList.toggle('is-ok', !problems.length && !!health);
  const label = problems.length > 1 ? `${problems.length} problems`
    : problems.length ? problems[0].short : health ? 'Connected' : 'Checking...';
  light.querySelector('.health-label').textContent = label;
  light.setAttribute('aria-label', `Connections: ${label}`);
  if (helpBubble && helpBubble.anchor === light) helpBubble.innerHTML = healthDetailsHtml();
  // A hidden banner comes back when the same thing breaks again later.
  const hidden = sessionStorage.getItem('healthHidden') || '';
  const show = problems.filter(p => !hidden.split('|').includes(p.key));
  const html = show.map(p => `<div class="health-banner"><span>${esc(p.text)}</span>
    <span class="row">${p.button}<button type="button" onclick="hideHealthBanner('${p.key}')">Hide</button></span></div>`).join('');
  const banner = document.getElementById('health-banner');
  if (banner.dataset.html !== html) { banner.innerHTML = html; banner.dataset.html = html; }
}

function hideHealthBanner(key) {
  const kept = healthProblems().map(p => p.key).filter(k => (sessionStorage.getItem('healthHidden') || '').split('|').includes(k));
  sessionStorage.setItem('healthHidden', [...kept, key].join('|'));
  renderHealth();
}

function healthDetailsHtml() {
  const line = (ok, name, text) => `<div class="health-line"><span class="health-dot ${ok}"></span><span><strong>${name}</strong><br>${text}</span></div>`;
  if (healthMissed > 1) return line('is-bad', 'Dream Pipeline', 'Not answering. It may be restarting, or this device is offline.') + againButton();
  if (!health) return '<p class="m-0">Checking...</p>';
  const c = health.comfyui, y = health.youtube;
  let html = c.state === 'ok' ? line('is-ok', 'ComfyUI (the GPU machine)', `Answering<br><span class="muted">${esc(c.url)}</span>`)
    : line('is-bad', 'ComfyUI (the GPU machine)', `Not answering since ${sinceText(c.since)}<br><span class="muted">${esc(c.detail || c.url)}</span>`);
  if (y) {
    html += { ok: () => line('is-ok', 'YouTube', 'Signed in'),
              expired: () => line('is-bad', 'YouTube', 'Sign-in expired. <a href="#" onclick="reconnectYoutube(); return false">Reconnect</a>'),
              not_connected: () => line('', 'YouTube', 'No channel connected to this project. <a href="#" onclick="reconnectYoutube(); return false">Connect one</a>'),
            }[y.state]?.() || line('', 'YouTube', 'Could not be checked just now');
  }
  return html + againButton();
}
function againButton() { return '<button type="button" class="w-full" onclick="checkHealthNow(this)">Check again</button>'; }

async function checkHealthNow(btn) {
  btn.disabled = true;
  btn.textContent = 'Checking...';
  await checkHealth({ force: true });
  if (btn.isConnected) { btn.disabled = false; btn.textContent = 'Check again'; }
}

// To Upload, with the connecting already started: the rest happens in the
// channel's card there. channelAsked shows that tab even when no video is
// waiting to be uploaded.
function reconnectYoutube() {
  closeHelpBubble();
  if (!state.project) return;
  setPhonePane('app');
  state.connectOnLoad = true;
  state.channelAsked = state.project;
  renderMenu('upload');
  window.scrollTo(0, 0);
}

// Before something is drawn or rendered: better to hear it now than from a
// job that failed. Resolves to whether to go ahead. A machine that is off
// takes a few seconds to find out; btn says so meanwhile.
async function comfyuiReady(whatHappens, btn) {
  const label = btn?.textContent;
  if (btn) btn.disabled = true;
  const slow = setTimeout(() => { if (btn) btn.textContent = 'Checking ComfyUI...'; }, 400);
  await checkHealth({ force: true, only: 'comfyui' });
  clearTimeout(slow);
  if (btn) { btn.disabled = false; btn.textContent = label; }
  if (healthMissed || !health || health.comfyui.state === 'ok') return true;   // can't tell: don't stand in the way
  return !!await choiceModal(`ComfyUI (the GPU machine) is not answering.\n\n${whatHappens}`,
    [{ label: 'Start anyway', value: true, primary: true }]);
}

// Work started on another device or by another program shows up by itself.
setInterval(() => { if (!document.hidden) resumeWriteJobs(); }, 5000);
setInterval(() => { if (!document.hidden && Date.now() - healthAt >= HEALTH_EVERY_MS - 1000) checkHealth(); }, 10000);
document.addEventListener('visibilitychange', () => { if (!document.hidden && Date.now() - healthAt > 15000) checkHealth(); });

document.addEventListener('visibilitychange', catchUp);
window.addEventListener('pageshow', ev => { if (ev.persisted) catchUp(); });
setInterval(catchUp, 20000);

renderProjectList();
checkDependenciesOnBoot();
checkHealth();
</script>
</body></html>
"""
