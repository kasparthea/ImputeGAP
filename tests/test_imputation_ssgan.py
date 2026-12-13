import os
import unittest

import numpy as np

from imputegap.tools import utils
from imputegap.recovery.manager import TimeSeries
from imputegap.recovery.contamination import GenGAP


class TestSSGAN(unittest.TestCase):

    def test_imputation_ssgan(self, name="ssgan", limit=0.10):
        """
        the goal is to test if only the simple imputation with the technique has the expected outcome

        The expected values in toml/imputegap_results.toml are recorded with ImputeGAP's own data (chlorine), not taken
        from the paper: the paper's data (KDD CUP 2018 / ST-MVL, PhysioNet, Activity) is not part of ImputeGAP and
        the KDD data has no redistribution licence. The paper's KDD result is checked outside the repository.
        """
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, "toml/imputegap_results.toml")

        dataset, rmse, mae = utils.get_resuts_unit_tests(algo_name=name, loader=path)

        ts = TimeSeries()
        ts.load_series(dataset, normalizer="z_score")

        incomp_data = GenGAP.mcar(ts.data)
        algo = utils.config_impute_algorithm(incomp_data=incomp_data, algorithm=name, verbose=True)
        algo.impute()
        algo.score(ts.data)
        metrics = algo.metrics

        print(f"{name}:{metrics = }\n")

        utils.print_results(algo.metrics, algo.algorithm)

        expected_metrics = {"RMSE": rmse, "MAE": mae}

        self.assertTrue(abs(metrics["RMSE"] - expected_metrics["RMSE"]) < limit, f"metrics RMSE = {metrics['RMSE']}, expected RMSE = {expected_metrics['RMSE']} ")
        self.assertTrue(abs(metrics["MAE"] - expected_metrics["MAE"]) < limit, f"metrics MAE = {metrics['MAE']}, expected MAE = {expected_metrics['MAE']} ")

        # the default uses sliding windows (as BRITS): every window is trained on, so nothing is held out and
        # test_mask is empty; the paper's held-out protocol (sliding_windows=0) is checked in
        # test_imputation_ssgan_interface.py
        self.assertEqual(algo.test_mask.shape, incomp_data.shape)
        self.assertFalse(algo.test_mask.any(), "sliding windows hold no samples out")
        self.assertFalse(np.isnan(algo.recov_data).any())
