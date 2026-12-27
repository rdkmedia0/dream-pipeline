"""The pictures on a video's page are the current ones.

Chrome on Android showed another video's picture in the list, or an old
one: the list used paused <video> elements, of which a phone runs only a
few, and a page that slept through a render never heard of it.
"""
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import av  # noqa: E402
from PIL import Image  # noqa: E402

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402

PAGE = web_ui.INDEX_HTML


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


def make_video(path, colours, fps=4):
    """One second of each colour."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 64, 112, "yuv420p"
        for colour in colours:
            for _ in range(fps):
                out.mux(stream.encode(av.VideoFrame.from_image(Image.new("RGB", (64, 112), colour))))
        out.mux(stream.encode())


class StillTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.path = self.dir / "a.mp4"

    def colour(self, second):
        image = Image.open(io.BytesIO(web_ui.video_still(self.path, second, 32)))
        self.assertEqual(image.width, 32)
        r, g, b = image.getpixel((16, 20))
        return "red" if r > 150 and b < 100 else "blue" if b > 150 and r < 100 else (r, g, b)

    def test_the_frame_asked_for(self):
        make_video(self.path, ["red", "blue", "blue"])
        self.assertEqual(self.colour(0), "red")
        self.assertEqual(self.colour(2), "blue")

    def test_a_short_video_gives_its_last_frame(self):
        make_video(self.path, ["red"])
        self.assertEqual(self.colour(2), "red")

    def test_a_new_render_under_the_same_name_gives_a_new_picture(self):
        make_video(self.path, ["red", "red"])
        self.assertEqual(self.colour(0), "red")
        self.path.unlink()
        make_video(self.path, ["blue", "blue", "blue"])
        self.assertEqual(self.colour(0), "blue")


class StampTest(unittest.TestCase):
    def test_changes_with_the_picture_and_only_then(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        picture = folder / "1.png"
        picture.write_bytes(b"one")
        real = ds.resolve_slot_image_lenient
        self.addCleanup(setattr, ds, "resolve_slot_image_lenient", real)
        ds.resolve_slot_image_lenient = lambda number, workflow, slot: picture if slot == "first" else None
        first = ds.picture_stamps(1)
        self.assertEqual(list(first), ["first"])
        self.assertEqual(ds.picture_stamps(1), first)
        picture.write_bytes(b"another")
        self.assertNotEqual(ds.picture_stamps(1), first)


class PageTest(unittest.TestCase):
    def test_the_list_shows_pictures_not_paused_videos(self):
        self.assertNotIn('<video class="tl-thumb"', PAGE)
        self.assertIn('<img class="tl-thumb"', PAGE)

    def test_the_page_catches_up_when_it_is_looked_at_again(self):
        self.assertIn("document.addEventListener('visibilitychange', catchUp);", PAGE)
        body = PAGE[PAGE.index("async function catchUp()"):]
        body = body[:body.index("\n}\n")]
        # Text typed and not saved is never replaced.
        self.assertLess(body.index("manageEditedNumbers()"), body.index("loadManageTable("))


if __name__ == "__main__":
    unittest.main()
