"""What happens when ComfyUI drops out, restarts, fails or is told to stop.

Run from the repo root:  python -m unittest discover -s tests

The cases behind it (December 2026): #144's take 32 lost its connection
three minutes in; the second try started in the same second, while ComfyUI
was still down, so the job failed and the log showed only the second
reason. #143's take 23 failed once without saying why. One 10-second
time-out stopped a batch of four.

A stand-in ComfyUI answers on a local port, so this is the real HTTP code.
"""
import io
import json
import os
import shutil
import sys
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import generate_dream as gd  # noqa: E402

PROJECT = "DropoutTest"
GRAPH = {"1": {"class_type": "KSampler", "inputs": {"noise_seed": 43}}}


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class ComfyUI:
    """Finishes every job after `polls` looks at its history."""

    def __init__(self):
        self.jobs, self.polls = {}, 1
        self.silent = 0          # how many more requests get no answer at all
        self.unavailable = 0     # how many more get a proxy's 502
        self.lose_prompt_answer = False
        self.restart_after = None  # forget all jobs after this many looks
        self.outcome = None      # a failed job's status, None for success
        self.seen = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def answer(self, data, code=200):
                body = data if isinstance(data, bytes) else json.dumps(data).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def out(self):
                fake.seen.append(self.path.split("?")[0])
                if fake.silent:
                    fake.silent -= 1
                    self.close_connection = True
                    self.connection.close()
                    return True
                if fake.unavailable:
                    fake.unavailable -= 1
                    self.answer({}, 502)
                    return True
                return False

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.out():
                    return
                job = json.loads(body)
                job_id = f"job{len(fake.jobs) + 1}"
                fake.jobs[job_id] = {"job": job, "looks": 0}
                if fake.lose_prompt_answer:
                    fake.lose_prompt_answer = False
                    self.connection.close()
                    return
                self.answer({"prompt_id": job_id})

            def do_GET(self):
                if self.out():
                    return
                path = self.path.split("?")[0]
                waiting = {i: j for i, j in fake.jobs.items() if j["looks"] <= fake.polls and not j.get("gone")}
                if path == "/queue":
                    self.answer({"queue_running": [[0, i, {}, j["job"]["extra_data"]] for i, j in waiting.items()],
                                 "queue_pending": []})
                elif path.startswith("/history/"):
                    job_id = path.rsplit("/", 1)[1]
                    job = fake.jobs.get(job_id)
                    if job:
                        job["looks"] += 1
                        if fake.restart_after and job["looks"] >= fake.restart_after:
                            fake.restart_after = None
                            for j in fake.jobs.values():
                                j["gone"] = True
                    if not job or job.get("gone") or job["looks"] <= fake.polls:
                        self.answer({})
                    else:
                        self.answer({job_id: {"status": fake.outcome or {"completed": True, "status_str": "success"},
                                              "outputs": {"9": {"images": [{"filename": "out.png"}]}}}})
                elif path == "/history":
                    self.answer({})
                else:
                    self.answer({})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class _Case(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.project = _ROOT / "projects" / PROJECT
        self.data = self.project / "_data"
        self.data.mkdir(parents=True)
        self.comfyui = ComfyUI()
        self.addCleanup(self.comfyui.close)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "ollama_url": "http://127.0.0.1:9",
            "comfyui_url": self.comfyui.url, "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)
        self.patch(gd, "PING_EVERY_S", 0.01)
        self.patch(gd, "PATIENCE_S", 5)
        self.patch(gd, "CANDIDATE_PORTS", [])
        real_wait = gd.wait_for_history
        self.patch(gd, "wait_for_history", lambda base, job: real_wait(base, job, poll_s=0.01))
        os.environ.pop("DREAM_PIPELINE_STOP_FILE", None)
        self.log = io.StringIO()

    def patch(self, target, name, value):
        self.addCleanup(setattr, target, name, getattr(target, name))
        setattr(target, name, value)

    def run_job(self):
        with redirect_stdout(self.log):
            return gd.run_job(self.comfyui.url, GRAPH)


class DropoutTest(_Case):
    def test_an_outage_while_rendering_is_waited_out_and_the_job_is_not_sent_twice(self):
        self.comfyui.polls = 3
        real = gd.queue_prompt

        def then_drop(*args):
            job_id = real(*args)
            self.comfyui.silent = 6
            return job_id
        self.patch(gd, "queue_prompt", then_drop)
        self.assertTrue(self.run_job()["status"]["completed"])
        self.assertEqual(len(self.comfyui.jobs), 1)
        self.assertIn("ComfyUI is not answering", self.log.getvalue())
        self.assertIn("ComfyUI answers again after", self.log.getvalue())

    def test_a_proxys_502_counts_as_an_outage(self):
        self.comfyui.unavailable = 4
        self.assertTrue(self.run_job()["status"]["completed"])

    def test_a_restart_sends_the_same_job_again_with_the_same_seeds(self):
        self.comfyui.polls, self.comfyui.restart_after = 2, 1
        self.run_job()
        jobs = list(self.comfyui.jobs.values())
        self.assertEqual(len(jobs), 2)
        self.assertEqual(jobs[0]["job"]["prompt"], jobs[1]["job"]["prompt"])
        self.assertIn("same seeds", self.log.getvalue())

    def test_a_job_whose_answer_got_lost_is_found_not_sent_again(self):
        self.comfyui.polls, self.comfyui.lose_prompt_answer = 3, True
        self.run_job()
        self.assertEqual(len(self.comfyui.jobs), 1)

    def test_patience_runs_out_with_a_reason(self):
        self.patch(gd, "PATIENCE_S", 0.05)
        self.comfyui.silent = 10 ** 6
        with self.assertRaises(gd.ComfyUINotAnswering) as failed:
            self.run_job()
        self.assertIn("did not answer", str(failed.exception))

    def test_finding_comfyui_waits_for_it_too(self):
        self.comfyui.silent = 3
        with redirect_stdout(self.log):
            self.assertEqual(gd.find_comfyui_base_url(), self.comfyui.url)

    def another_program(self):
        """On one of the ports ComfyUI often has, counting what it is asked."""
        asked = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                asked.append(self.path)
                self.send_error(404)
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.patch(gd, "CANDIDATE_PORTS", [server.server_address[1]])
        return asked

    def test_other_ports_are_left_alone_while_comfyui_answers(self):
        asked = self.another_program()
        self.assertEqual(gd.probe_comfyui(), self.comfyui.url)
        time.sleep(0.1)
        self.assertEqual(asked, [])

    def test_other_ports_are_asked_when_the_configured_one_fails(self):
        asked = self.another_program()
        self.comfyui.silent = 1
        with self.assertRaises(ConnectionError):
            gd.probe_comfyui()
        self.assertEqual(asked, ["/system_stats"])

    def test_a_slow_comfyui_still_wins(self):
        asked = self.another_program()
        self.patch(gd, "CONFIGURED_PORT_HEAD_START_S", 0)
        self.assertEqual(gd.probe_comfyui(), self.comfyui.url)
        self.assertLessEqual(len(asked), 1)

    def test_a_failed_job_gives_comfyuis_own_reason_and_is_not_waited_for(self):
        self.comfyui.outcome = {"completed": False, "status_str": "error", "messages": [
            ["execution_start", {}],
            ["execution_error", {"node_type": "SamplerCustom", "exception_message": "Sizes of tensors must match"}]]}
        with self.assertRaises(gd.WorkflowFailed) as failed:
            self.run_job()
        self.assertEqual(str(failed.exception), "ComfyUI failed in its SamplerCustom step: Sizes of tensors must match")
        self.assertFalse(failed.exception.out_of_memory)

    def test_out_of_memory_is_said_in_plain_words(self):
        said = "Allocation on device 0 would exceed allowed memory. (out of memory)\nCurrently allocated     : 24.96 GiB"
        self.comfyui.outcome = {"completed": False, "status_str": "error", "messages": [
            ["execution_error", {"node_type": "VAEDecodeTiled", "exception_message": said}]]}
        with self.assertRaises(gd.WorkflowFailed) as failed:
            self.run_job()
        self.assertIn("ran out of memory in the workflow's VAEDecodeTiled step", str(failed.exception))
        self.assertNotIn("GiB", str(failed.exception))
        self.assertTrue(failed.exception.out_of_memory)

    def test_an_interrupted_job_is_a_stop_not_a_failure_to_retry(self):
        self.comfyui.outcome = {"completed": False, "status_str": "error",
                                "messages": [["execution_interrupted", {}]]}
        with self.assertRaises(gd.JobStopped):
            self.run_job()

    def test_cancel_works_while_waiting_for_comfyui(self):
        self.comfyui.silent = 10 ** 6
        stop = _ROOT / "stop"
        os.environ["DREAM_PIPELINE_STOP_FILE"] = str(stop)
        self.addCleanup(os.environ.pop, "DREAM_PIPELINE_STOP_FILE", None)
        threading.Timer(0.1, stop.touch).start()
        started = time.monotonic()
        with self.assertRaises(gd.JobStopped):
            self.run_job()
        self.assertLess(time.monotonic() - started, 3)


class TriesTest(_Case):
    """generate_dream.main, with the video itself replaced by a script of
    what each try does."""

    def setUp(self):
        super().setUp()
        (self.data / "spec_143.json").write_text(json.dumps({
            "number": 143, "title": "T", "premise": "p", "positive_prompt": "p", "negative_prompt": "n",
            "description": "d", "tags": "t", "workflow": "fp8_t2v"}), encoding="utf-8")

    def main(self, *outcomes):
        tries = []


        def run_once(spec, template, cfg, base, out, seeds, randomize, **_kwargs):
            tries.append((seeds, randomize))
            outcome = outcomes[len(tries) - 1]
            if isinstance(outcome, Exception):
                raise outcome
            video = _ROOT / "video.mp4"
            video.write_bytes(b"video")
            return video, 24.0, [1, 2]
        self.patch(gd, "run_once", run_once)
        self.patch(sys, "argv", ["generate_dream.py", "--spec", str(self.data / "spec_143.json"), "--seeds", "43,42"])
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as end:
            gd.main()
        *log, last = out.getvalue().strip().splitlines()
        return tries, "\n".join(log), json.loads(last), end.exception.code

    def test_the_first_tries_reason_is_in_the_log_even_when_the_second_works(self):
        tries, log, result, code = self.main(RuntimeError("out of memory"), None)
        self.assertIn("try 1 of 2 failed after", log)
        self.assertIn("out of memory", log)
        self.assertTrue(result["ok"])
        self.assertEqual(code, 0)
        self.assertEqual(tries, [([43, 42], False), ([43, 42], False)])
        # The model file is written down with the video.
        self.assertEqual(ds._index_lines()[0]["models"], ["ltx-2-3-22b-dev_transformer_only_fp8_input_scaled"])

    def test_only_an_unusable_video_gets_new_seeds(self):
        tries, log, _, _ = self.main(gd.UnusableVideo("too short"), None)
        self.assertEqual(tries, [([43, 42], False), (None, True)])
        self.assertIn("trying again with new seeds", log)

    def test_every_tries_reason_reaches_the_result(self):
        _, _, result, code = self.main(RuntimeError("out of memory"), RuntimeError("node missing"))
        self.assertEqual(result["error"], "try 1 failed: out of memory; try 2 failed: node missing")
        self.assertEqual(code, 1)

    def test_a_workflow_that_failed_is_not_tried_again(self):
        def failed(message):
            return gd.WorkflowFailed({"messages": [["execution_error", {"node_type": "Decode", "exception_message": message}]]})
        for message, memory in (("out of memory", True), ("node missing", False)):
            tries, _, result, code = self.main(failed(message))
            self.assertEqual((len(tries), code, result["ok"], result["out_of_memory"]), (1, 1, False, memory))
            self.assertIn("Decode step", result["error"])

    def test_out_of_memory_while_decoding_stops_and_says_what_may_help(self):
        controls = [{"key": "9|temporal_size", "group": "memory", "label": "Frames at a time", "step_of": "9", "name": "temporal_size",
                     "value": 2048, "node": "9", "field": "temporal_size", "whole": True}]
        graph = {"9": {"class_type": "Decode", "inputs": {"temporal_size": 2048}}}
        self.patch(gd, "load_workflow_template", lambda *a, **k: ({"controls": controls, "seeds": []}, graph))
        tries, _, result, _ = self.main(gd.WorkflowFailed({"messages": [["execution_error", {
            "node_id": "9", "node_type": "Decode", "exception_message": "out of memory"}]]}))
        self.assertEqual((len(tries), result["ok"], result["out_of_memory"]), (1, False, True))
        self.assertIn("a lower Frames at a time (now 2048) may help", result["error"])
        self.assertEqual(ds.project_workflow_settings(), {})       # nothing is changed by itself

    def test_no_second_try_after_waiting_for_comfyui_in_vain(self):
        tries, _, result, _ = self.main(gd.ComfyUINotAnswering("no answer for 10 min"))
        self.assertEqual(len(tries), 1)
        self.assertTrue(result["comfyui_down"])


class BatchTest(_Case):
    def batch(self, numbers, render_one, cancel_check=None):
        with redirect_stdout(self.log):
            return ds._render_batch(numbers, render_one, cancel_check)

    def test_one_failure_does_not_stop_the_rest(self):
        done = []

        def render(number):
            if number == 142:
                raise ds.RenderFailed("out of memory")
            done.append(number)
        with self.assertRaises(ds.RenderFailed) as failed:
            self.batch([141, 142, 143], render)
        self.assertEqual(done, [141, 143])
        self.assertEqual(str(failed.exception), "2 of 3 rendered. #142 was not rendered: out of memory.")

    def test_a_comfyui_that_is_gone_stops_the_batch_and_says_what_was_left(self):
        def render(number):
            raise ds.RenderFailed("ComfyUI did not answer", stop=True)
        with self.assertRaises(ds.RenderFailed) as failed:
            self.batch([141, 142, 143], render)
        self.assertIn("Not started: #142, #143.", str(failed.exception))

    def test_a_refusal_by_exit_is_a_reason_too(self):
        def render(number):
            raise SystemExit("[dream_step] #141: no script")
        with self.assertRaises(ds.RenderFailed) as failed:
            self.batch([141], render)
        self.assertEqual(str(failed.exception), "#141 was not rendered: #141: no script.")

    def test_cancel_stops_before_the_next_one(self):
        done = []
        self.assertTrue(self.batch([141, 142], done.append, cancel_check=lambda: bool(done)))
        self.assertEqual(done, [141])
        self.assertIn("Not started: #142", self.log.getvalue())


class RenderProgramTest(_Case):
    """dream_step talking to a real child process."""

    def child(self, code, cancel_check=None):
        with redirect_stdout(self.log):
            return ds._run_render_command([sys.executable, "-c", code], cancel_check)

    def test_its_result_line_is_read_and_kept_out_of_the_log(self):
        result = self.child("import json; print('working'); print(json.dumps({'ok': False, 'error': 'why'})); exit(1)")
        self.assertEqual(result["error"], "why")
        self.assertEqual(self.log.getvalue(), "working\n")

    def test_a_program_that_dies_silently_is_still_a_failure(self):
        result = self.child("import os; os._exit(3)")
        self.assertFalse(result["ok"])
        self.assertIn("exit code 3", result["error"])

    def test_cancel_reaches_it_and_leaves_nothing_behind(self):
        code = ("import os, time, json\n"
                "for _ in range(400):\n"
                "    if os.path.exists(os.environ['DREAM_PIPELINE_STOP_FILE']): break\n"
                "    time.sleep(0.02)\n"
                "else: exit(9)\n"
                "print(json.dumps({'ok': False, 'error': 'cancelled'})); exit(1)")
        self.assertEqual(self.child(code, cancel_check=lambda: True)["error"], "cancelled")
        self.assertEqual(list(self.data.glob("_stop_*")), [])


if __name__ == "__main__":
    unittest.main()
