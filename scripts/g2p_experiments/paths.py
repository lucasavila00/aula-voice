"""ROOT has the data and the runs of all worktrees."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", Path.home() / "fluff/aula-voice"))
