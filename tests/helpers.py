import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mri_exp.core import Project


SOURCE_ROOT = Path(__file__).resolve().parents[1]


class ProjectTest(unittest.TestCase):
    def setUp(self):
        directory = SOURCE_ROOT / "tmp"
        directory.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=directory)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = json.loads((SOURCE_ROOT / "experiment.json").read_text())
        self.config.pop("execution_policy", None)
        self.project = Project(self.root, copy.deepcopy(self.config))
        disk = shutil._ntuple_diskusage(1_000_000_000_000, 0, 1_000_000_000_000)
        self.free = patch("mri_exp.core.shutil.disk_usage", return_value=disk)
        self.free.start()
        self.addCleanup(self.free.stop)
