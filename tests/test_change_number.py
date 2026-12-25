"""Changing a video's number, and settling with YouTube what holds it there.

Run from the repo root:  python -m unittest discover -s tests

The case behind it: a Christmas video made as #203 had to go out as #116,
where another video was already scheduled on YouTube. Numbers can be
exchanged here at any time, whatever is on YouTube and whether or not it
can be reached; an upload then finds the video in its place and asks.
"""
import contextlib
import io
import json
import shutil
import sys
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402

try:
    import upload_dream  # noqa: E402
except ImportError:
    upload_dream = None

PROJECT = "ChangeNumberTest"
FROG, DEER = "The Frog's Tree", "The Reindeer's Tree"
FROG_ID, DEER_ID = "frogfrogfro", "deerdeerdee"
SCHEDULE = {"enabled": True, "anchor_number": 1, "anchor_date": "2030-01-01", "timezone": "UTC",
            "time_of_day_local": "15:00:00",
            "days_of_week": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]}


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


def date(n):
    return f"2030-01-{n:02d}T15:00:00Z"


def live(video_id, title, n=None, public=False):
    status = {"privacyStatus": "public" if public else "private"}
    if n:
        status["publishAt"] = date(n).replace("Z", ".000Z")
    return {"id": video_id, "snippet": {"title": title}, "status": status}


class Fixture(unittest.TestCase):
    """#2 the frog, approved and on YouTube; #5 the reindeer, to watch;
    #3 an idea only; #4 a script."""

    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.project = _ROOT / "projects" / PROJECT
        self.data = self.project / "_data"
        (self.data / "youtube").mkdir(parents=True)
        (self.project / "Reviewed").mkdir()
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "ollama_url": "http://127.0.0.1:9",
            "comfyui_url": "http://127.0.0.1:9", "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        self.save("youtube/upload_template.json", {"episode_label": "Tale", "schedule": SCHEDULE})
        self.spec(2, FROG)
        self.spec(4, "The Owl")
        self.spec(5, DEER, workflow="fml2v", fml2v_first_image=f"Tale #5 {DEER}/1.png",
                  fml2v_last_image="_data/uploads/5/3.png")
        self.video(2, FROG, "Reviewed")
        deer = self.video(5, DEER)
        (deer / "1.png").write_bytes(b"one")
        (deer / "reserve" / "20300101T000000Z").mkdir(parents=True)
        (self.data / "uploads" / "5").mkdir(parents=True)
        (self.data / "uploads" / "5" / "3.png").write_bytes(b"three")
        (self.data / "earlier_pictures" / "2" / "1").mkdir(parents=True)
        self.save("index.json", [
            {"number": 2, "title": FROG, "folder": f"Tale #2 {FROG}", "published": True,
             "youtube_video_id": FROG_ID, "youtube_url": f"https://youtu.be/{FROG_ID}"},
            {"number": 5, "title": DEER, "folder": f"Tale #5 {DEER}", "published": False}])
        self.save("rework_history.json", [{"number": 5, "title": DEER, "event": "origin"}])
        (self.data / "concepts.md").write_text(
            f"Tale #2: {FROG} — A frog.\nTale #3: The Idea — An idea.\nTale #5: {DEER} — A deer.\n", encoding="utf-8")
        ds.resolve_project_globals(PROJECT)

    def save(self, name, value):
        (self.data / name).write_text(json.dumps(value), encoding="utf-8")

    def load(self, name):
        return json.loads((self.data / name).read_text(encoding="utf-8"))

    def spec(self, n, title, **more):
        self.save(f"spec_{n:03d}.json", {"number": n, "title": title, "premise": "p", "positive_prompt": "p",
                                         "description": "d", "tags": "t", "workflow": "fp8_t2v", **more})

    def video(self, n, title, where="."):
        folder = self.project / where / f"Tale #{n} {title}"
        folder.mkdir()
        for ext in ("mp4", "txt"):
            (folder / f"{folder.name}.{ext}").write_bytes(title.encode())
        return folder

    def lines(self):
        return {e["number"]: e for e in self.load("index.json")}

    def everything(self):
        return {str(p.relative_to(self.project)): p.read_bytes() for p in self.project.rglob("*") if p.is_file()}


class ChangeNumberTest(Fixture):
    def swap(self, a, b=None):
        return web_ui.h_swap_numbers({}, {"project": PROJECT, "number": a, "with": b})

    def test_everything_a_row_has_goes_along(self):
        self.swap(5, 2)
        self.assertEqual((self.load("spec_002.json")["title"], self.load("spec_005.json")["title"]), (DEER, FROG))
        self.assertEqual(self.load("spec_002.json")["number"], 2)
        self.assertEqual(self.load("spec_002.json")["fml2v_first_image"], f"Tale #2 {DEER}/1.png")
        self.assertEqual(self.load("spec_002.json")["fml2v_last_image"], "_data/uploads/2/3.png")
        deer = self.project / f"Tale #2 {DEER}"
        self.assertTrue((deer / f"Tale #2 {DEER}.mp4").is_file())
        self.assertTrue((deer / "reserve" / "20300101T000000Z").is_dir())
        self.assertTrue((self.project / "Reviewed" / f"Tale #5 {FROG}" / f"Tale #5 {FROG}.txt").is_file())
        self.assertTrue((self.data / "uploads" / "2" / "3.png").is_file())
        self.assertFalse((self.data / "uploads" / "5").exists())
        self.assertTrue((self.data / "earlier_pictures" / "5" / "1").is_dir())
        self.assertEqual(self.load("rework_history.json")[0]["number"], 2)
        self.assertEqual((self.data / "concepts.md").read_text(encoding="utf-8"),
                         f"Tale #2: {DEER} — A deer.\nTale #3: The Idea — An idea.\nTale #5: {FROG} — A frog.\n")

    def test_an_uploaded_video_keeps_its_link(self):
        self.swap(5, 2)
        self.assertEqual(self.lines()[5]["youtube_video_id"], FROG_ID)
        self.assertEqual(self.lines()[5]["folder"], f"Tale #5 {FROG}")
        self.assertFalse(self.lines()[2]["published"])
        self.assertTrue(all(v["number_owner"] is None for v in ds.list_media_folders(PROJECT)))

    def test_twice_puts_everything_back(self):
        self.swap(5, 2)
        self.swap(5, 2)
        self.assertEqual(ds.load_json(ds.INDEX_PATH, []), [self.lines()[2], self.lines()[5]])
        self.assertEqual(self.load("spec_005.json")["fml2v_first_image"], f"Tale #5 {DEER}/1.png")
        self.assertTrue((self.project / f"Tale #5 {DEER}" / f"Tale #5 {DEER}.mp4").is_file())

    def test_the_same_title_in_both_rows(self):
        self.spec(4, DEER)
        self.video(4, DEER)
        (self.project / f"Tale #4 {DEER}" / f"Tale #4 {DEER}.mp4").write_bytes(b"four")
        self.swap(4, 5)
        self.assertEqual((self.project / f"Tale #5 {DEER}" / f"Tale #5 {DEER}.mp4").read_bytes(), b"four")

    def test_with_an_idea_that_has_no_script(self):
        self.swap(5, 3)
        self.assertFalse((self.data / "spec_005.json").exists())
        self.assertIn("Tale #5: The Idea — An idea.", (self.data / "concepts.md").read_text(encoding="utf-8"))
        self.assertEqual(self.load("spec_003.json")["title"], DEER)

    def test_to_the_end_leaves_an_empty_slot(self):
        r = self.swap(2)
        self.assertEqual(r, {"numbers": [2, 6], "at_end": True})
        self.assertEqual(self.load("spec_006.json")["title"], FROG)
        self.assertEqual(self.lines()[6]["youtube_video_id"], FROG_ID)
        text = (self.data / "concepts.md").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("Tale #2:\nTale #3: "), text)
        self.assertTrue(text.endswith(f"Tale #6: {FROG} — A frog.\n"), text)
        rows = web_ui.h_manage_rows({"project": [PROJECT], "numbers": ["2"]}, None)["rows"]
        self.assertTrue(rows[0]["empty_slot"])
        self.assertEqual(ds.plan_end_number(), 7)

    def test_a_failed_step_undoes_the_others(self):
        before = self.everything()
        with mock.patch.object(ds, "_write_index", side_effect=OSError("disk full")), self.assertRaises(OSError):
            ds.swap_numbers(5, 2)
        self.assertEqual(self.everything(), before)

    def test_refusals(self):
        for a, b in ((5, 5), (5, 99), (99, None), (5, "x")):
            with self.assertRaises(SystemExit):
                ds.swap_numbers(a, b)
        self.spec(4, "The Owl", source="youtube")
        with self.assertRaises(SystemExit):
            ds.swap_numbers(5, 4)

    def test_a_passed_date_is_fixed(self):
        """#1 to #3 have gone out; #4 has not."""
        self.save("youtube/upload_template.json", {"episode_label": "Tale", "schedule": {
            **SCHEDULE, "anchor_date": (datetime.now(timezone.utc) - timedelta(days=3)).strftime("%Y-%m-%d"),
            "time_of_day_local": "23:59:59"}})
        self.assertEqual([n for n in range(1, 7) if ds.date_passed(n)], [1, 2, 3])
        for a, b in ((2, 5), (5, 2), (2, None)):
            with self.assertRaisesRegex(SystemExit, "#2's date has passed"):
                ds.swap_numbers(a, b)
        self.assertEqual([r["number"] for r in ds.plan_numbers()["rows"] if r["passed"]], [2, 3])
        ds.swap_numbers(4, 5)

    def test_no_schedule_fixes_nothing(self):
        for schedule in (None, {"enabled": False}, {"enabled": True}):
            self.save("youtube/upload_template.json", {"episode_label": "Tale", "schedule": schedule})
            self.assertFalse(ds.date_passed(1))

    @unittest.skipIf(upload_dream is None, "needs the google packages")
    def test_the_date_is_the_uploads_own(self):
        schedule = {**SCHEDULE, "timezone": "Europe/Zurich", "days_of_week": ["Monday", " friday"], "anchor_number": 3}
        self.save("youtube/upload_template.json", {"schedule": schedule})
        for n in (1, 3, 4, 40):
            d = ds.number_date(n)
            self.assertEqual(d and d.strftime("%Y-%m-%dT%H:%M:%SZ"), upload_dream.compute_publish_at(n, {"schedule": schedule}))

    def test_not_while_it_renders(self):
        with mock.patch.dict(web_ui.JOBS, {"j": {"status": "running", "project": PROJECT, "numbers": [5]}}), \
                self.assertRaisesRegex(ValueError, "#5 is being rendered"):
            self.swap(2, 5)

    def test_a_waiting_upload_retry_follows_its_video(self):
        self.save("pending_upload_retry.json", {"numbers": [4, 5], "resume_at": "x"})
        self.swap(5, 2)
        self.assertEqual(self.load("pending_upload_retry.json")["numbers"], [2, 4])

    def test_the_numbers_to_choose_from(self):
        plan = web_ui.h_plan_numbers({"project": [PROJECT]}, None)
        self.assertEqual(plan["end"], 6)
        self.assertEqual([(r["number"], r["title"], r["uploaded"]) for r in plan["rows"]],
                         [(2, FROG, True), (3, "The Idea", False), (4, "The Owl", False), (5, DEER, False)])


    def test_a_new_render_remembers_what_is_on_youtube(self):
        try:
            import generate_dream
        except ImportError:
            self.skipTest("needs the render packages")
        with mock.patch.object(generate_dream, "INDEX_PATH", self.data / "index.json", create=True):
            for _ in range(2):   # and the one after that still does
                generate_dream.update_index({"number": 2, "title": FROG}, f"Tale #2 {FROG}", "fp8_t2v")
        self.assertEqual(self.lines()[2]["replaced_youtube_id"], FROG_ID)
        self.assertFalse(self.lines()[2]["published"])


class ConflictTest(Fixture):
    def find(self, n, videos):
        return ds.upload_conflicts([n], videos, date).get(n, [])

    def test_the_uploaded_video_after_an_exchange(self):
        ds.swap_numbers(5, 2)
        found = self.find(2, [live(FROG_ID, f"Tale #2 {FROG}", 2), live("other123456", "Tale #1 Other", 1)])
        self.assertEqual([(c["id"], c["here"], c["new_date"], c["local_copy"]) for c in found],
                         [(FROG_ID, 5, date(5), True)])

    def test_by_date_by_number_or_by_what_was_there_before(self):
        self.assertEqual(len(self.find(4, [live("a" * 11, "Something else", 4)])), 1)
        self.assertEqual(len(self.find(4, [live("a" * 11, "Tale #4 The Owl", public=True)])), 1)
        self.assertEqual(self.find(4, [live("a" * 11, "Tale #44 Other", 3)]), [])
        lines = self.load("index.json") + [{"number": 4, "published": False, "replaced_youtube_id": "a" * 11}]
        self.save("index.json", lines)
        self.assertEqual(len(self.find(4, [live("a" * 11, "Renamed there")])), 1)

    def test_a_video_from_elsewhere_has_no_row_or_copy(self):
        stranger = self.find(4, [live("a" * 11, "Tale #4 X", 4)])[0]
        self.assertEqual((stranger["here"], stranger["new_date"], stranger["local_copy"]), (None, None, False))

    def test_a_public_video_or_a_past_date_stays(self):
        ds.swap_numbers(5, 2)
        self.assertIsNone(self.find(2, [live(FROG_ID, f"Tale #2 {FROG}", public=True)])[0]["new_date"])
        self.assertIsNone(ds._new_date({"public": False}, "2020-01-01T15:00:00Z"))

    def test_its_own_upload_is_no_conflict(self):
        self.assertEqual(self.find(2, [live(FROG_ID, f"Tale #2 {FROG}", 2)]), [])


class UploadTest(Fixture):
    """do_upload with upload_dream.py's answers played by hand."""

    CONFLICT = {"id": FROG_ID, "title": "Tale #2", "here": 5, "gone_out": False}

    def upload(self, conflicts, answers=None, check=0, renumbered=0):
        calls = []

        def run(*args):
            calls.append(args[2:])
            if "--find-conflicts" in args:
                return check, {"ok": not check, "conflicts": conflicts, "error": "offline"}, "", ""
            if "--renumber" in args:
                return renumbered, {"ok": not renumbered, "error": "it is public"}, "", ""
            return 0, {"ok": True, "url": "u"}, "", ""
        with mock.patch.object(ds, "_upload_dream_subprocess", run), \
                mock.patch.object(ds, "diagnose_upload_video", lambda n: {"status": "ok"}), \
                mock.patch.object(ds, "_print_raw_subprocess_output", lambda *a: None):
            return ds.do_upload([4], False, answers), calls

    def test_nothing_in_the_way(self):
        result, calls = self.upload([])
        self.assertTrue(result["any_uploaded"])
        self.assertEqual(calls, [("--find-conflicts",), ()])

    def test_stops_and_asks(self):
        result, calls = self.upload([self.CONFLICT])
        self.assertEqual(result["pending_confirmation"], {"number": 4, "conflict": [self.CONFLICT], "remaining_numbers": [4]})
        self.assertEqual(len(calls), 1)

    def test_an_answer_counts_only_for_the_videos_it_names(self):
        result, calls = self.upload([self.CONFLICT], {4: {"action": "delete", "ids": ["another1234"]}})
        self.assertIn("conflict", result["pending_confirmation"])
        self.assertEqual(len(calls), 1)

    def test_delete_and_replace(self):
        _, calls = self.upload([self.CONFLICT], {4: {"action": "delete", "ids": [FROG_ID]}})
        self.assertEqual(calls[-1], ("--replace", FROG_ID))

    def test_what_has_gone_out_is_never_replaced(self):
        out = {**self.CONFLICT, "gone_out": True}
        for action in ("delete", "renumber"):
            result, calls = self.upload([out], {4: {"action": action, "ids": [FROG_ID]}})
            self.assertFalse(result["any_uploaded"])
            self.assertEqual(len(calls), 1)
        self.assertTrue(ds.upload_conflicts([2], [live("a" * 11, "Tale #2 X", public=True)], date)[2][0]["gone_out"])

    def test_resend_does_not_replace_what_has_gone_out(self):
        with mock.patch.object(ds, "date_passed", lambda n: True), \
                mock.patch.object(ds, "diagnose_upload_video", lambda n: {"status": "ok"}), \
                mock.patch.object(ds, "_upload_dream_subprocess", side_effect=AssertionError("nothing is sent")):
            self.assertFalse(ds.do_upload([2], True)["any_uploaded"])

    def test_renumber_first_then_upload(self):
        answer = {4: {"action": "renumber", "ids": [FROG_ID]}}
        result, calls = self.upload([self.CONFLICT], answer)
        self.assertEqual(calls[1:], [("--update-metadata", "--reschedule", "--renumber"), ()])
        self.assertTrue(result["any_uploaded"])
        result, calls = self.upload([self.CONFLICT], answer, renumbered=1)
        self.assertFalse(result["any_uploaded"])
        self.assertEqual(len(calls), 2)

    def test_nothing_goes_up_when_youtube_cannot_be_checked(self):
        result, calls = self.upload([], check=1)
        self.assertFalse(result["any_uploaded"])
        self.assertEqual(len(calls), 1)

    def test_a_plain_update_never_changes_the_number_there(self):
        """It leaves that video alone and goes on with the others."""
        def run(*args):
            if args[1] == "2":
                return 0, {"status": "other_number", "error": "it is #5 on YouTube"}, "", ""
            return 0, {"ok": True, "verified": True}, "", ""
        out = io.StringIO()
        with mock.patch.object(ds, "_upload_dream_subprocess", run), contextlib.redirect_stdout(out):
            ds.do_update_metadata([2, 4])
        self.assertIn("#2 was left alone: it is #5 on YouTube", out.getvalue())
        self.assertIn("#4's metadata updated", out.getvalue())

    def test_a_scheduled_retry_waits_for_the_answer(self):
        self.assertIn('pc.get("conflict")', Path(web_ui.__file__).read_text(encoding="utf-8"))


@unittest.skipIf(upload_dream is None, "needs the google packages")
class DeleteReplacedTest(Fixture):
    def client(self, status=None):
        deleted = []

        def delete(id):
            def execute():
                if status:
                    raise upload_dream.HttpError(types.SimpleNamespace(status=status, reason="no"), b"{}")
                deleted.append(id)
            return types.SimpleNamespace(execute=execute)
        return types.SimpleNamespace(videos=lambda: types.SimpleNamespace(delete=delete)), deleted

    def test_the_row_that_had_it_is_not_uploaded_any_more(self):
        client, deleted = self.client()
        self.assertIsNone(upload_dream.delete_replaced(client, self.data, [FROG_ID]))
        self.assertEqual(deleted, [FROG_ID])
        self.assertFalse(self.lines()[2]["published"])
        self.assertNotIn("youtube_video_id", self.lines()[2])

    def test_already_gone_counts_as_deleted_but_a_refusal_keeps_the_row(self):
        client, _ = self.client(403)
        self.assertIn("both are on YouTube", upload_dream.delete_replaced(client, self.data, [FROG_ID]))
        self.assertTrue(self.lines()[2]["published"])
        client, _ = self.client(404)
        self.assertIsNone(upload_dream.delete_replaced(client, self.data, [FROG_ID]))
        self.assertFalse(self.lines()[2]["published"])

    def test_the_new_video_is_up_before_the_old_one_goes(self):
        text = Path(upload_dream.__file__).read_text(encoding="utf-8")
        self.assertLess(text.index("request.next_chunk()"), text.index("= delete_replaced("))


@unittest.skipIf(upload_dream is None, "needs the google packages")
class ScheduledConflictTest(Fixture):
    def test_a_scheduled_video_missing_from_the_channels_list_is_found(self):
        ds.swap_numbers(5, 2)
        frog = live(FROG_ID, f"Tale #2 {FROG}", 2)

        def answer(value):
            return types.SimpleNamespace(execute=lambda: value)
        youtube = types.SimpleNamespace(videos=lambda: types.SimpleNamespace(
            list=lambda part, id: answer({"items": [frog] if FROG_ID in id.split(",") else []})))
        out = io.StringIO()
        argv = ["upload_dream.py", "--project", PROJECT, "--number", "2", "--find-conflicts"]
        import youtube_analytics
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out), self.assertRaises(SystemExit), \
                mock.patch.object(youtube_analytics, "list_all_channel_video_ids", lambda _y: []), \
                mock.patch.object(upload_dream, "get_authenticated_service", lambda *a: youtube):
            upload_dream.main()
        found = json.loads(out.getvalue().splitlines()[-1])["conflicts"]
        self.assertEqual([(c["id"], c["here"], c["new_date"]) for c in found], [(FROG_ID, 5, date(5))])


@unittest.skipIf(upload_dream is None, "needs the google packages")
class RenumberTest(Fixture):
    """upload_dream.py itself, with a stand-in for YouTube."""

    def run_it(self, *args, public=False):
        sent = []

        def answer(value):
            return types.SimpleNamespace(execute=lambda: value)

        def update(part, body):
            sent.append(body)
            return answer(body)
        there = {"items": [live(FROG_ID, f"Tale #2 {FROG}", None if public else 2, public)]}
        youtube = types.SimpleNamespace(videos=lambda: types.SimpleNamespace(
            list=lambda **k: answer(there), update=update))
        ds.swap_numbers(5, 2)
        out = io.StringIO()
        argv = ["upload_dream.py", "--project", PROJECT, "--number", "5", "--update-metadata", *args]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out), self.assertRaises(SystemExit), \
                mock.patch.object(upload_dream, "get_authenticated_service", lambda *a: youtube):
            upload_dream.main()
        return sent, json.loads(out.getvalue().splitlines()[-1])

    def test_number_and_date_change_on_the_same_video(self):
        sent, result = self.run_it("--reschedule", "--renumber")
        self.assertEqual((sent[0]["id"], sent[0]["snippet"]["title"], sent[0]["status"]["publishAt"]),
                         (FROG_ID, f"Tale #5 {FROG}", date(5)))
        self.assertTrue(result["ok"] and result["verified"])

    def test_not_a_public_one_and_not_by_a_plain_update(self):
        self.assertEqual(self.run_it("--reschedule", "--renumber", public=True)[0], [])
        ds.swap_numbers(5, 2)
        self.assertEqual(self.run_it()[0], [])


@unittest.skipIf(upload_dream is None, "needs the google packages")
class CompareTest(Fixture):
    def compare(self, *videos):
        return ds.compare_with_youtube(lambda ids: list(videos))

    def test_in_step(self):
        r = self.compare(live(FROG_ID, f"Tale #2 {FROG}", 2))
        self.assertEqual({k: v for k, v in r.items() if v}, {"checked": 1})

    def test_after_an_exchange_it_has_another_number_there(self):
        ds.swap_numbers(5, 2)
        r = self.compare(live(FROG_ID, f"Tale #2 {FROG}", 2))
        self.assertEqual([(x["number"], x["live_number"], x["want_publish_at"], x["update"]) for x in r["renumbered"]],
                         [(5, 2, date(5), True)])
        public = self.compare(live(FROG_ID, f"Tale #2 {FROG}", public=True))["renumbered"][0]
        self.assertFalse(public["update"])
        self.assertEqual(r["differs"], [])

    def test_another_title_or_date_differs(self):
        row = self.compare(live(FROG_ID, "Tale #2 Old title", 3))["differs"][0]
        self.assertEqual((row["live_title"], row["publish_at"], row["want_publish_at"]),
                         ("Tale #2 Old title", date(3), date(2)))

    def test_a_public_video_has_no_date_to_differ(self):
        self.assertEqual(self.compare(live(FROG_ID, f"Tale #2 {FROG}", public=True))["differs"], [])

    def test_deleted_on_youtube_is_corrected_here(self):
        self.assertEqual(self.compare()["gone"][0]["number"], 2)
        ds.sync_with_youtube([2], {}, lambda ids: [])
        self.assertFalse(self.lines()[2]["published"])
        self.assertTrue(list((self.data / "replaced").glob("index_*.json")))

    def test_only_what_still_holds_is_corrected(self):
        there = [live(FROG_ID, f"Tale #2 {FROG}", 2)]
        self.assertEqual(ds.sync_with_youtube([2, 5], {}, lambda ids: there)["changed"], 0)
        self.assertTrue(self.lines()[2]["published"])

    def test_a_missing_link_is_found_by_number(self):
        line = self.lines()[2]
        del line["youtube_video_id"]
        self.save("index.json", [line])
        there = [live(FROG_ID, f"Tale #2 {FROG}", 2)]
        r = self.compare(*there)
        self.assertEqual((r["no_link"][0]["id"], r["not_here"]), (FROG_ID, []))
        ds.sync_with_youtube([], {"2": FROG_ID}, lambda ids: there)
        self.assertEqual(self.lines()[2]["youtube_video_id"], FROG_ID)

    def test_doubles_and_strangers(self):
        r = self.compare(live(FROG_ID, f"Tale #2 {FROG}", 2), live("a" * 11, "Tale #2 Again", 2))
        self.assertEqual([[v["id"] for v in g] for g in r["doubled"]], [[FROG_ID, "a" * 11]])
        self.assertEqual([v["id"] for v in r["not_here"]], ["a" * 11])


class PageTest(unittest.TestCase):
    page = Path(web_ui.__file__).read_text(encoding="utf-8")

    def test_the_exchange_says_what_is_uploaded(self):
        self.assertIn("You will exchange ${name(row)} with ${name(other)}", self.page)
        self.assertIn("gets its new number there or is deleted", self.page)

    def test_new_comes_before_the_numbers(self):
        part = self.page[self.page.index("async function changeNumber"):]
        self.assertLess(part.index('value="end">New'), part.index("others.map("))

    def test_deleting_is_never_chosen_beforehand(self):
        part = self.page[self.page.index("async function handleUploadConflict"):]
        self.assertNotIn(" checked", part[:part.index("\n}\n")])


if __name__ == "__main__":
    unittest.main()
