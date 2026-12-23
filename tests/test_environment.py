import unittest
import io
import zipfile
from unittest.mock import patch

from packaging.specifiers import SpecifierSet
from packaging.tags import Tag

from mri_exp.core import StopExperiment
from mri_exp.environment import select_release, RemoteZipDirectory, sequential_budget
from helpers import ProjectTest


class WheelSelectionTests(unittest.TestCase):
    def test_older_python_compatible_release_is_selected(self):
        index = {"info": {"name": "networkx", "version": "4.0"}, "urls": [], "releases": {
            "4.0": [{"filename": "networkx-4.0-py3-none-any.whl", "requires_python": ">=3.12"}],
            "3.4": [{"filename": "networkx-3.4-py3-none-any.whl", "requires_python": ">=3.10"}],
        }}
        version, _ = select_release(index, [SpecifierSet(">=3")], {Tag("py3", "none", "any"): 0}, "3.11.10")
        self.assertEqual(version, "3.4")

    def test_fixed_unsupported_version_refuses_source_build(self):
        index = {"info": {"name": "example", "version": "4.0"}, "urls": [
            {"filename": "example-4.0-py3-none-any.whl", "requires_python": ">=3.12"}
        ]}
        with self.assertRaises(StopExperiment):
            select_release(index, [SpecifierSet("==4.0")], {Tag("py3", "none", "any"): 0}, "3.11.10")


class WheelSizeTests(ProjectTest):
    def test_sequential_budget_checks_peak_and_counts_downloads(self):
        plan = {"wheels": [
            {"name": "package-a", "version": "1.0", "filename": "a.whl", "size": 100},
            {"name": "package-b", "version": "1.0", "filename": "b.whl", "size": 200},
        ]}
        sizes = [{"filename": "a.whl", "expanded_bytes": 1000}, {"filename": "b.whl", "expanded_bytes": 2000}]
        with patch("mri_exp.environment.installed_packages", return_value={}):
            result = sequential_budget(self.project, plan, sizes)
        self.assertEqual(result["order"], ["b.whl", "a.whl"])
        self.assertEqual(result["additional_download_bytes"], 300)
        self.assertTrue(result["fits_project_limit"])
        self.assertGreater(result["projected_peak_bytes"], result["projected_final_bytes"])

    def test_sequential_budget_refuses_to_upgrade_existing_packages(self):
        plan = {"wheels": [{"name": "package-a", "version": "1.0", "filename": "a.whl", "size": 100}]}
        with patch("mri_exp.environment.installed_packages", return_value={"package-a": "0.9"}):
            with self.assertRaises(StopExperiment):
                sequential_budget(self.project, plan, [{"filename": "a.whl", "expanded_bytes": 1000}])

    def test_only_range_responses_can_be_used_for_wheel_size(self):
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("package/data", b"abc" * 10000)
        data = payload.getvalue()

        def ranged(_url, headers):
            interval = headers["Range"].split("=")[1]
            start, end = map(int, interval.split("-"))
            response = io.BytesIO(data[start:end + 1])
            response.status = 206
            response.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)}"}
            return response

        with patch("mri_exp.environment.open_url", side_effect=ranged):
            reader = RemoteZipDirectory(self.project, {"filename": "example.whl", "size": len(data), "url": "https://example.org/wheel"})
            with zipfile.ZipFile(reader) as archive:
                self.assertEqual(sum(row.file_size for row in archive.infolist()), 30000)

    def test_non_range_response_aborts_before_reading_payload(self):
        response = io.BytesIO(b"large-body")
        response.status, response.headers = 200, {}
        with patch("mri_exp.environment.open_url", return_value=response):
            with self.assertRaises(StopExperiment):
                RemoteZipDirectory(self.project, {"filename": "example.whl", "size": 1000000, "url": "https://example.org/wheel"})
