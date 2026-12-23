"""Start file for Streamlit Community Cloud (https://streamlit.io/cloud).

Community Cloud runs this file from the repository root and installs requirements.txt. The
app runs in public-server mode with a cell limit that fits the 2.7 GB of memory Community
Cloud gives an app (an analysis of 5,000 cells peaked at about 1.9 GB in our tests). To
change the limit, add SCHUBFINDER_MAX_CELLS to the app's Secrets in Community Cloud.
On your own computer, use ``schubfinder app`` instead.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

try:  # values from the app's Secrets on Community Cloud, if any
    import streamlit as st

    for _key in ("SCHUBFINDER_HOSTED", "SCHUBFINDER_MAX_CELLS"):
        if _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
except Exception:  # noqa: BLE001 - no secrets file is fine
    pass
os.environ.setdefault("SCHUBFINDER_HOSTED", "1")
os.environ.setdefault("SCHUBFINDER_MAX_CELLS", "5000")

from schubfinder.app import main  # noqa: E402

main()
