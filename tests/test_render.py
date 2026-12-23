import json
import unittest
from unittest.mock import patch

from helpers import ProjectTest

try:
    import nibabel
    import numpy
except ImportError:
    nibabel = None


@unittest.skipIf(nibabel is None, "nibabel/numpy not installed")
class RenderTests(ProjectTest):
    def _nifti(self, path, offset):
        data = numpy.broadcast_to(numpy.linspace(1, 100, 193, dtype=numpy.float32)[:, None, None], (193, 193, 193)).copy()
        data[88:96, 88:96, 100:125] += offset
        affine = numpy.array([[1, 0, 0, -96], [0, 1, 0, -96], [0, 0, 1, -96], [0, 0, 0, 1]], dtype=float)
        path.parent.mkdir(parents=True, exist_ok=True)
        nibabel.save(nibabel.Nifti1Image(data, affine), path)

    def test_render_review_and_freeze(self):
        case_id = "case1"
        self._nifti(self.root / "data/images/t0.nii.gz", 0)
        self._nifti(self.root / "data/images/t1.nii.gz", 2)
        self.project.write_rows("data/private/atlas_cases.jsonl", [{
            "case_id": case_id, "patient_uid": "p1", "study_t0": "s0", "study_t1": "s1",
            "interval_days": 100, "modality": "FLAIR", "partition": "development",
            "prior_report": "A left frontal lesion is present.", "path_t0": "data/images/t0.nii.gz",
            "path_t1": "data/images/t1.nii.gz",
        }])
        self.project.write_rows("data/private/selected_cases.jsonl", [{
            "case_id": case_id, "patient_uid": "p1", "partition": "development", "change": "increased",
            "finding": "lesion", "location": "left frontal lobe",
        }])
        from mri_exp.render import freeze_layout, render_cases, review_images
        self.project.config["render"]["review_change_judgeable_floor"] = 1
        rendered = render_cases(self.project, "development", 1)
        self.assertEqual(rendered["rendered_now"], 1)
        public = self.project.path("data/manifests/public_cases_axial8_mosaic.jsonl")
        row = json.loads(public.read_text().splitlines()[0])
        self.assertTrue(self.project.path(row["images_t0"][0]).is_file())
        self.assertTrue(self.project.path(row["images_t1"][0]).is_file())
        decisions = self.root / "review.jsonl"
        decisions.write_text(json.dumps({
            "case_id": case_id, "reviewer": "test", "coverage": "visible",
            "render_variant": "axial8_mosaic", "layout_digest": row["layout_digest"],
            "change_judgeable": "change_judgeable",
            "time_order_correct": True, "sequence_correct": True, "orientation_correct": True,
        }) + "\n")
        review_images(self.project, decisions)
        with patch("mri_exp.inputs.protocol_digest", return_value="test-protocol"):
            receipt = freeze_layout(self.project, "test")
        self.assertEqual(receipt["status"], "frozen")

    def test_triplane_and_independent_variants_render_without_answer_guided_crops(self):
        case_id = "case1"
        self._nifti(self.root / "data/images/t0.nii.gz", 0)
        self._nifti(self.root / "data/images/t1.nii.gz", 2)
        self.project.write_rows("data/private/atlas_cases.jsonl", [{
            "case_id": case_id, "patient_uid": "p1", "study_t0": "s0", "study_t1": "s1",
            "interval_days": 100, "modality": "FLAIR", "partition": "development",
            "prior_report": "A left frontal lesion is present.", "path_t0": "data/images/t0.nii.gz",
            "path_t1": "data/images/t1.nii.gz",
        }])
        from mri_exp.render import render_cases, render_variant_digest
        triplane = render_cases(self.project, "development", 1, "triplane16_mosaic")
        independent = render_cases(self.project, "development", 1, "axial8_independent")
        self.assertNotEqual(triplane["layout_digest"], independent["layout_digest"])
        tri_row = json.loads(self.project.path(
            "data/manifests/public_cases_triplane16_mosaic.jsonl"
        ).read_text().splitlines()[0])
        ind_row = json.loads(self.project.path(
            "data/manifests/public_cases_axial8_independent.jsonl"
        ).read_text().splitlines()[0])
        self.assertEqual(len(tri_row["images_t0"]), 1)
        self.assertEqual(len(ind_row["images_t0"]), 8)
        self.assertEqual(len(ind_row["images_t1"]), 8)
        self.assertEqual(len(ind_row["sha256s_t0"]), 8)
        before = render_variant_digest(self.project, "axial8_mosaic")
        self.project.config["render"]["variants"]["axial8_mosaic"]["panels"][0]["mm"] += 1
        self.assertNotEqual(before, render_variant_digest(self.project, "axial8_mosaic"))

    def test_r0_is_pixel_identical_to_original_renderer_and_r3_tiles(self):
        from PIL import Image
        from mri_exp.render import mosaic, render_timepoint
        path = self.root / "phantom.nii.gz"
        self._nifti(path, 5)
        image = nibabel.load(path)
        old = mosaic(self.project, image, "legacy.png", "FLAIR")
        new = render_timepoint(self.project, image, "new", "FLAIR", "axial8_mosaic", old["window"])
        independent = render_timepoint(self.project, image, "ind", "FLAIR", "axial8_independent", old["window"])
        self.assertEqual(old["sha256"], new["sha256s"][0])
        with Image.open(self.root / "legacy.png") as source:
            for index, relative in enumerate(independent["images"]):
                left, top = index % 4 * 280, 32 + index // 4 * 280
                with Image.open(self.project.path(relative)) as tile:
                    self.assertEqual(source.crop((left, top, left + 280, top + 280)).tobytes(), tile.tobytes())

    def test_orientation_and_physical_axes(self):
        from mri_exp.render import _plane_slab, _voxel_index
        data = numpy.arange(4 * 5 * 6).reshape(4, 5, 6)
        axial, axes = _plane_slab(data, "axial", 2)
        self.assertEqual(axes, (0, 1))
        self.assertEqual(axial[0, 0], data[0, -1, 2])
        coronal, axes = _plane_slab(data, "coronal", 2)
        self.assertEqual(coronal[0, 0], data[0, 2, -1])
        sagittal, axes = _plane_slab(data, "sagittal", 2)
        self.assertEqual(sagittal[0, 0], data[2, -1, -1])
        image = nibabel.Nifti1Image(data.astype(numpy.float32), numpy.diag([2, 3, 4, 1]))
        self.assertEqual(_voxel_index(image, "coronal", 6), 2)
        with self.assertRaises(Exception):
            _voxel_index(image, "axial", 999)


if __name__ == "__main__":
    unittest.main()
