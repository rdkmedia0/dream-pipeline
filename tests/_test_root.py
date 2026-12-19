"""One throwaway root for every test module in a run.

dream_step reads DREAM_PIPELINE_CONFIG_DIR once, when it is first
imported, so two test modules that each made their own temp folder would
leave the second one reading the first one's config. Import this before
dream_step in every test module.
"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(os.environ.setdefault("DREAM_PIPELINE_TEST_ROOT", tempfile.mkdtemp(prefix="dream_pipeline_test_")))
# Must be set before dream_step is imported, so nothing in a test can ever
# read or write a real install's config.
os.environ["DREAM_PIPELINE_CONFIG_DIR"] = str(ROOT / "config")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "_pipeline"))

# Every test's config points its services at port 9, where nothing listens.
# Windows takes two seconds to find that out, for each call; here it is
# refused at once, with the same error.
import socket
_connect = socket.create_connection


def _refuse_at_once(address, *args, **kwargs):
    if address[1] == 9:
        raise ConnectionRefusedError("nothing listens on port 9")
    return _connect(address, *args, **kwargs)


socket.create_connection = _refuse_at_once

# generate_dream imports PyAV at the top, only to read rendered videos,
# which no test does. A stand-in lets the tests run where PyAV isn't
# installed.
import importlib.util
if importlib.util.find_spec("av") is None:
    import types
    sys.modules["av"] = types.ModuleType("av")
