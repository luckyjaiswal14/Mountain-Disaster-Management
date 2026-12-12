"""Runs the dashboard (all tabs render in one script run) under Streamlit's AppTest in a FRESH process and prints a JSON summary.
(Isolated because AppTest's script thread misbehaves after heavy ML libraries have run in the same process.)
usage: python tests/_apptest_runner.py ROOT [click]      ROOT = folder the dashboard reads its data from (LANDSLIDE_ROOT)"""
import json
import os
import sys
from pathlib import Path

root, click = sys.argv[1], len(sys.argv) > 2
os.environ["LANDSLIDE_ROOT"] = root
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
at = AppTest.from_file(APP, default_timeout=180).run()
if click and len(at.button) and not at.button[0].disabled:
    at.button[0].click().run()
out = {"exception": [str(e.value) for e in at.exception],
       "info": [x.value for x in at.info], "warning": [x.value for x in at.warning], "error": [x.value for x in at.error],
       "caption": [x.value for x in at.caption], "markdown": [x.value for x in at.markdown],
       "n_tabs": len(at.tabs), "n_buttons": len(at.button), "n_number_inputs": len(at.number_input),
       "button_disabled": [b.disabled for b in at.button]}
print("JSON:" + json.dumps(out))
