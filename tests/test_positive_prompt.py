"""The Script is the video model's positive prompt.

Run from the repo root:  python -m unittest discover -s tests

ComfyUI gets positive_prompt word for word as the positive prompt, so a
"no second tail" in it names a second tail to the model. The writer is told
this in the script format sent with every script request, the
help chat is told it, and the Tale page's label says it to the person.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _test_root  # noqa: E402,F401  (sets the data root before dream_step loads)

import dream_step as ds  # noqa: E402

PIPELINE = Path(__file__).resolve().parent.parent / "_pipeline"
DATA_ROOT = _test_root.ROOT  # the throwaway data folder dream_step reads


class PositivePromptTest(unittest.TestCase):
    def test_the_script_format_says_it_is_the_positive_prompt(self):
        self.assertIn("positive prompt", ds.POSITIVE_PROMPT_PURPOSE)
        self.assertIn("negative_prompt", ds.POSITIVE_PROMPT_PURPOSE)
        self.assertIn(ds.POSITIVE_PROMPT_PURPOSE.strip(), ds.script_format_text())

    def test_chat_is_told_too(self):
        self.assertIn("sent to the video model as its positive prompt", ds.CHAT_TOOL_BRIEFING)

    def test_tale_page_label_says_it(self):
        css = (PIPELINE / "static" / "app.css").read_text(encoding="utf-8")
        self.assertIn('#tale-page td[data-field="positive_prompt"]::before { content: "Script = positive prompt', css)


if __name__ == "__main__":
    unittest.main()
