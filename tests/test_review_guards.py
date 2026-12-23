"""Guard against reading predictions on silently changed data grids."""
import unittest
from types import SimpleNamespace
import numpy as np

from burstsurveyor.review import check_review_grid, fit_checks


class ReviewGuardTests(unittest.TestCase):
    def test_rejected_geometry_is_visible_even_before_export(self):
        selection = {"trials": [{"reason": "native_guard"}, {"reason": "selected"}]}
        primary = {"bounded_review": {"temporal_selection": selection}}
        checks = fit_checks({"status": "provisional"}, {}, primary)
        self.assertIn("reconstruction_requires_extra_terms", checks["flags"])

    def test_saved_masks_noise_and_grid_must_match(self):
        data=SimpleNamespace(indices=np.array([0,2]),var=np.ones(3),rms_var=np.ones(3)*2,
             t=np.arange(10),noise_time=np.ones(10,bool),e=SimpleNamespace(frequency=np.array([400.,500.,600.]),
                                             coords=SimpleNamespace(dt=.01)))
        entry={'source_sha256':'a'*64}
        archive=dict(source_sha256=np.array('a'*64),channels=data.indices.copy(),
                     offburst_time_mask=data.noise_time.copy(),variance=data.var.copy(),rms_variance=data.rms_var.copy(),
                     frequency=data.e.frequency.copy(),time_s=data.t*.01)
        check_review_grid(data,entry,archive)
        data.e.coords.channel_time_offset_bins = np.array([-.2, 0., .25])
        with self.assertRaisesRegex(ValueError, 'grid, mask or noise differ'):
            check_review_grid(data,entry,archive)
        archive['channel_time_offset_s'] = data.e.coords.channel_time_offset_bins * data.e.coords.dt
        check_review_grid(data,entry,archive)
        for key in ('channels','variance','rms_variance','frequency','time_s','channel_time_offset_s','offburst_time_mask'):
            with self.subTest(key=key):
                wrong={k:v.copy() for k,v in archive.items()}
                wrong[key][0] = 0 if key=='offburst_time_mask' else wrong[key][0]+1
                with self.assertRaisesRegex(ValueError,'grid, mask or noise differ'):
                    check_review_grid(data,entry,wrong)
