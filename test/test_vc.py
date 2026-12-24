import sys
import unittest
from os.path import join
from subprocess import check_call
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from gpmap.datasets import DataSet
from gpmap.inference import (
    LocalEpistasisRegression,
    SitesVCregression,
    VCregression,
)
from gpmap.linop import (
    LaplacianOperator,
    ProjectionOperator,
    VUProjectionOperator,
)
from gpmap.matrix import rayleigh_quotient
from gpmap.settings import BIN_DIR


class VCTests(unittest.TestCase):
    def test_lambdas_to_variance_p(self):
        lambdas = np.array([0, 1, 0.5, 0.1])
        vc = VCregression(n_alleles=2, seq_length=3, lambdas=lambdas)
        v = vc.lambdas_to_variance(lambdas)
        assert np.allclose(v, [3 / 4.6, 1.5 / 4.6, 0.1 / 4.6])

    def test_simulate_vc(self):
        np.random.seed(1)
        seq_length, n_alleles = 4, 4

        lambdas = np.array([0, 200, 20, 2, 0.2])
        vc = VCregression(
            n_alleles=n_alleles, seq_length=seq_length, lambdas=lambdas
        )

        # Test functioning and size
        y_true, X, y, y_var = vc.simulate(y_var=0.01)
        assert y_true.shape[0] == 256
        assert X.shape[0] == 256
        assert y.shape[0] == 256
        assert y_var.shape[0] == 256

        # Test missing genotypes
        y_true, X, y, y_var = vc.simulate(y_var=0.01, p_missing=0.1)
        assert y_true.shape[0] == 256
        assert X.shape[0] < 256
        assert y.shape[0] < 256
        assert y_var.shape[0] < 256

        # Test pure components
        for k1 in range(seq_length + 1):
            vc.set_lambdas(k=k1)
            f = vc.simulate()[0]

            for k2 in range(seq_length + 1):
                W = ProjectionOperator(n_alleles, seq_length, k=k2)
                f_k_rq = rayleigh_quotient(W, f)
                assert np.allclose(f_k_rq, k1 == k2)

    def test_vc_fit(self):
        # Simulate data
        np.random.seed(0)
        lambdas = np.array([1, 200, 20, 2, 0.2, 0.02])
        exp_lambdas = lambdas[1:] + 1e-6
        n_alleles, seq_length = 4, lambdas.shape[0] - 1
        vc = VCregression(
            n_alleles=n_alleles, seq_length=seq_length, lambdas=lambdas
        )
        _, X, y, y_var = vc.simulate(y_var=0.01)

        # Ensure MSE is within a small range
        vc = VCregression(n_alleles=n_alleles, seq_length=seq_length)
        vc.fit(X, y)
        estimated_lambdas = vc.lambdas[1:] + 1e-6
        sd1 = np.log2(estimated_lambdas / exp_lambdas).std()
        assert sd1 < 2

        # Ensure taking into account experimental variance improves results
        vc = VCregression(
            n_alleles=n_alleles, seq_length=seq_length, lambdas=lambdas
        )
        vc.fit(X, y, y_var)
        estimated_lambdas = vc.lambdas[1:] + 1e-6
        sd2 = np.log2(estimated_lambdas / exp_lambdas).std()
        assert sd2 < sd1

    def test_vc_fit_reg(self):
        # Simulate data
        np.random.seed(0)
        lambdas = np.array([1, 200, 20, 2, 0.2, 0.02])
        exp_lambdas = lambdas[1:] + 1e-6
        n_alleles, seq_length = 4, lambdas.shape[0] - 1
        vc = VCregression(
            n_alleles=n_alleles, seq_length=seq_length, lambdas=lambdas
        )
        _, X, y, y_var = vc.simulate(y_var=0.01)

        vc = VCregression(
            n_alleles=n_alleles,
            seq_length=seq_length,
            cross_validation=True,
        )
        vc.fit(X, y, y_var)
        estimated_lambdas = vc.lambdas[1:] + 1e-6
        sd = np.log2(estimated_lambdas / exp_lambdas).std()
        assert sd < 1
        assert vc.beta > 0

    def test_vc_process_data(self):
        # Simulate data
        np.random.seed(0)
        lambdas = np.array([1, 200, 20, 2, 0.2, 0.02])
        n_alleles, seq_length = 4, lambdas.shape[0] - 1
        vc = VCregression(
            n_alleles=n_alleles, seq_length=seq_length, lambdas=lambdas
        )
        _, X, y, y_var = vc.simulate(y_var=0.01)

        vc = VCregression(n_alleles=n_alleles, seq_length=seq_length)
        X, _, _, _, ns = vc.process_data((X, y, y_var))
        assert np.isclose(X.shape[0] ** 2, ns.sum())

    def test_vc_docs_simulation(self):
        # Simulate data
        np.random.seed(0)
        lambdas_true = np.array([1e3, 1e3, 2e2, 1e0, 1e-1, 3e-3, 1e-5])
        model = VCregression(
            seq_length=6, alphabet_type="dna", lambdas=lambdas_true
        )
        _, X, y, y_var = model.simulate(y_var=0.01, p_missing=0.1)

        # Without regularization
        model.fit(X, y, y_var)

        # Try with regularization and CV
        cvmodel = VCregression(
            seq_length=6,
            alphabet_type="dna",
            lambdas=lambdas_true,
            cross_validation=True,
        )
        cvmodel.fit(X, y, y_var)

        # Try with different CV metric
        cvmodel = VCregression(
            seq_length=6,
            alphabet_type="dna",
            lambdas=lambdas_true,
            cross_validation=True,
            cv_loss_function="logL",
        )
        cvmodel.fit(X, y, y_var)

    def test_vc_docs_gb1(self):
        data = DataSet("gb1").data
        X, y, y_var = data.index.values, data.y.values, data.y_var.values
        model = VCregression(
            seq_length=4,
            alphabet_type="protein",
            diag_preconditioner=True,
            diag_regularizer=5e-2,
        )
        model.fit(X, y, y_var=y_var)
        f = model.predict(X_pred=X)["f"]
        r2 = pearsonr(f, y)[0] ** 2
        print(model.lambdas, r2)
        assert r2 > 0.8

    def test_vc_calc_posterior(self):
        np.random.seed(0)
        lambdas = np.array([1, 200, 20, 2, 0.2])
        n_alleles, seq_length = 4, lambdas.shape[0] - 1
        vc = VCregression(
            seq_length=seq_length,
            n_alleles=n_alleles,
            lambdas=lambdas,
            progress=False,
        )
        f, X, y, y_var = vc.simulate(y_var=0.01, p_missing=0.05)
        idx = vc.likelihood.idx.loc[X]
        X_test = np.delete(vc.genotypes, idx)
        f_test = np.delete(f, idx)
        n = X_test.shape[0]

        # Ensure that the posterior has the right form
        vc.set_data(X, y, y_var)
        m, S = vc.calc_posterior(X_pred=X_test)
        assert m.shape == (n,)
        assert S.shape == (n, n)

        # Ensure good performance on test data
        r = pearsonr(m, f_test)[0]
        assert r > 0.9

        # Test that the diagonal correspond to the posterior variances calculated individually
        y_var1 = np.diag(S @ np.eye(S.shape[1]))
        y_var2 = vc.predict(X_pred=X_test, calc_variance=True)["f_var"]
        assert np.allclose(y_var1, y_var2)

        # Test posterior of linear combination
        B = np.array([[0, 1, -1], [1, -1, 0], [1, 0, -1]])
        m, S = vc.calc_posterior(X_pred=X_test[:3], B=B)
        S = S @ np.eye(S.shape[1])
        idx = vc.likelihood.idx.loc[X_test[:3]]
        r = pearsonr(m, B @ f[idx])[0]
        assert r > 0.9

    def test_vc_contrasts(self):
        np.random.seed(0)
        lambdas = np.array([1, 200, 20, 2, 0.2])
        seq_length = lambdas.shape[0] - 1
        vc = VCregression(
            seq_length=seq_length,
            alphabet_type="dna",
            lambdas=lambdas,
            progress=False,
        )
        _, X, y, y_var = vc.simulate(y_var=0.01, p_missing=0.05)
        vc.set_data(X, y, y_var)
        seqs = ["AGCT", "AGCC", "TGCT"]

        # Test a single contrast
        contrast_matrix = pd.DataFrame({"c1": [0, 1, -1]}, index=seqs)
        results = vc.make_contrasts(contrast_matrix)
        assert results.shape == (1, 5)

        # Make contrasts between random test points
        contrast_matrix = pd.DataFrame(
            {"c1": [0, 1, -1], "c2": [0.5, 0.5, 0]}, index=seqs
        )
        results = vc.make_contrasts(contrast_matrix)
        assert results.shape == (2, 5)

        # Make contrasts for mutational effect and epistatic coefficient
        seqs = ["AGCT", "AGCC", "TGCT", "TGCC"]
        contrast_matrix = pd.DataFrame(
            {"T4C": [0, 0, 1, -1], "T4C:A1T": [1, -1, -1, 1]}, index=seqs
        )
        results = vc.make_contrasts(contrast_matrix)
        assert results.shape == (2, 5)

    def test_vc_predict(self):
        lambdas = np.array([1, 200, 20, 2, 0.2, 0.02])
        n_alleles, seq_length = 4, lambdas.shape[0] - 1
        vc = VCregression(
            seq_length=seq_length, n_alleles=n_alleles, lambdas=lambdas
        )
        f, X, y, y_var = vc.simulate(y_var=0.01, p_missing=0.05)
        vc.set_data(X, y, y_var)
        pred = vc.predict()
        mse = np.mean((pred["f"] - f) ** 2)
        rho = pearsonr(pred["f"], f)[0]
        assert rho > 0.95
        assert mse < 0.05

    def test_vc_predict_var(self):
        lambdas = np.array([1, 200, 20, 2, 0.2, 0.02])
        n_alleles, seq_length = 4, lambdas.shape[0] - 1
        vc = VCregression(
            seq_length=seq_length, n_alleles=n_alleles, lambdas=lambdas
        )
        f, X, y, y_var = vc.simulate(y_var=0.01, p_missing=0.05)
        idx = vc.likelihood.idx.loc[X]
        X_train_sample = np.random.choice(X, size=50, replace=False)
        X_test = np.delete(vc.genotypes, idx)
        f_test = np.delete(f, idx)
        vc.set_data(X, y, y_var)

        # Estimate posterior variances in training set
        train_pred = vc.predict(X_pred=X_train_sample, calc_variance=True)
        assert np.all(train_pred["f_var"] > 0)
        assert np.all(train_pred["f_var"] < 0.01)

        # Estimate posterior variances in test set
        pred = vc.predict(X_pred=X_test, calc_variance=True)
        r = pearsonr(pred["f"], f_test)[0]
        p = np.mean(
            (pred["ci_95_lower"] < f_test) & (f_test < pred["ci_95_upper"])
        )
        assert "f_var" in pred.columns
        assert np.all(pred["f_var"] > 0)

        r = pearsonr(pred["f"], f_test)[0]
        p = np.mean(
            (pred["ci_95_lower"] < f_test) & (f_test < pred["ci_95_upper"])
        )
        assert r > 0.9
        assert p > 0.9

        # Capture error with missing lambdas
        vc = VCregression(seq_length=seq_length, n_alleles=n_alleles)
        try:
            vc.set_data(X, y, y_var)
            pred = vc.predict()
            self.fail()
        except AttributeError:
            pass

    def test_vc_predict_var_heterogeneous_noise(self):
        np.random.seed(0)
        lambdas = np.array([1, 200, 20, 2, 0.2, 0.02])
        n_alleles, seq_length = 4, lambdas.shape[0] - 1
        vc = VCregression(
            seq_length=seq_length,
            n_alleles=n_alleles,
            lambdas=lambdas,
            cg_rtol=1e-6,
            diag_preconditioner=True,
        )
        y_var = np.exp(np.random.normal(-2, 3, size=vc.genotypes.shape[0]))
        f, X, y, y_var = vc.simulate(y_var=y_var, p_missing=0.05)
        idx = vc.likelihood.idx.loc[X]
        X_train_sample = np.random.choice(X, size=50, replace=False)
        X_test = np.delete(vc.genotypes, idx)
        f_test = np.delete(f, idx)
        vc.set_data(X, y, y_var)

        # Estimate posterior variances in training set
        train_pred = vc.predict(X_pred=X_train_sample, calc_variance=True)
        assert np.all(train_pred["f_var"] > 0)

        y_var_sample = pd.Series(y_var, index=X).loc[X_train_sample]
        assert np.all(train_pred["f_var"] < y_var_sample)

        # Estimate posterior variances in test set
        pred = vc.predict(X_pred=X_test, calc_variance=True)
        assert np.all(pred["f_var"] > 0)

        r = pearsonr(pred["f"], f_test)[0]
        p = np.mean(
            (pred["ci_95_lower"] < f_test) & (f_test < pred["ci_95_upper"])
        )
        try:
            assert r > 0.9
            assert p > 0.9
        except AssertionError:
            raise AssertionError(
                f"Failed to meet prediction accuracy or coverage criteria. r={r}, p={p}"
            )

    def xtest_vc_gb1(self):
        data = DataSet("gb1").data
        idx = np.random.uniform(size=data.shape[0]) < 1e-4
        X = data.index.values
        y = data["y"].values
        y_var = data["y_var"].values
        X_pred = X[idx]

        model = VCregression(
            seq_length=4, alphabet_type="protein", cg_rtol=1e-6
        )
        model.fit(X, y, y_var=y_var)
        pred = model.predict(X_pred=X_pred, calc_variance=True)
        pred = pred.join(data)
        assert np.all(pred["f_var"] > 0)
        assert np.all(pred["f_var"] < pred["y_var"])

    def test_vc_regression_bin(self):
        bin_fpath = join(BIN_DIR, "vc_regression.py")

        with NamedTemporaryFile() as fhand:
            data_fpath = f"{fhand.name}.data.csv"
            lambdas_fpath = f"{fhand.name}.lambdas.csv"
            out_fpath = f"{fhand.name}.out.csv"
            xpred_fpath = f"{fhand.name}.xpred.txt"

            # Simulate data
            seq_length = 5
            lambdas = np.exp(-np.arange(0, seq_length + 1))

            vc = VCregression(
                alphabet_type="dna", seq_length=seq_length, lambdas=lambdas
            )
            _, X, y, y_var = vc.simulate(y_var=0.0025, p_missing=0.05)
            X_test = np.delete(vc.genotypes, vc.genotype_idxs.loc[X])
            data = pd.DataFrame({"y": y, "y_var": y_var}, index=X)
            data = pd.DataFrame({"y": y, "y_var": y_var}, index=X)

            # Save simulated data in temporary files
            data.to_csv(data_fpath)
            with open(xpred_fpath, "w") as fhand:
                fhand.writelines(seq + "\n" for seq in X_test)

            with open(lambdas_fpath, "w") as fhand:
                for seq_length in lambdas:
                    fhand.write(f"{seq_length}\n")

            # Direct kernel alignment
            cmd = [sys.executable, bin_fpath, data_fpath, "-o", out_fpath]
            check_call(cmd)

            # With known lambdas
            cmd = [
                sys.executable,
                bin_fpath,
                data_fpath,
                "-o",
                out_fpath,
                "-r",
                "--lambdas",
                lambdas_fpath,
            ]
            check_call(cmd)

            # Run with regularization
            cmd = [
                sys.executable,
                bin_fpath,
                data_fpath,
                "-o",
                out_fpath,
                "-r",
            ]
            check_call(cmd)

            # Predict few sequences and their variances under known lambdas
            cmd = [
                sys.executable,
                bin_fpath,
                data_fpath,
                "-o",
                out_fpath,
                "-r",
                "--var",
                "-p",
                xpred_fpath,
                "--lambdas",
                lambdas_fpath,
            ]
            check_call(cmd)


class SkewedVCTests(unittest.TestCase):
    def xtest_simulate_skewed_vc(self):
        np.random.seed(1)
        seq_length, n_alleles = 2, 2
        vc = VCregression()

        # With p=1
        ps = 1 * np.ones((seq_length, n_alleles))
        L = LaplacianOperator(n_alleles, seq_length)
        vc.init(seq_length, n_alleles, ps=ps)
        W = ProjectionOperator(L=L)
        for k1 in range(seq_length + 1):
            lambdas = np.zeros(seq_length + 1)
            lambdas[k1] = 1

            data = vc.simulate(lambdas)
            f = data["y_true"].values

            for k2 in range(seq_length + 1):
                W.set_lambdas(k=k2)
                f_k_rq = rayleigh_quotient(W, f)
                assert np.allclose(f_k_rq, k1 == k2)

        # with variable ps
        ps = (
            np.random.dirichlet(np.ones(n_alleles), size=seq_length) * n_alleles
        )
        L = LaplacianOperator(n_alleles, seq_length, ps=ps)
        vc.init(seq_length, n_alleles, ps=ps)
        W = ProjectionOperator(L=L)

        for k1 in range(seq_length + 1):
            lambdas = np.zeros(seq_length + 1)
            lambdas[k1] = 1

            data = vc.simulate(lambdas)
            f = data["y_true"].values

            for k2 in range(seq_length + 1):
                W.set_lambdas(k=k2)
                f_k_rq = rayleigh_quotient(W, f)
                assert np.allclose(f_k_rq, k1 == k2)


class SitesVCTests(unittest.TestCase):
    def test_empirical_correlations_survive_processing_a_subset(self):
        gb1 = DataSet("gb1").data
        X = gb1.index.values
        y = gb1.y.values
        y_var = gb1.y_var.values
        ssvc = SitesVCregression(seq_length=4, alphabet_type="protein")
        ler = LocalEpistasisRegression(seq_length=4, alphabet_type="protein")
        ssvc.fit(X, y, y_var)
        ler.fit(X, y, y_var)

        columns = ["D", "n", "emp_cor"]
        pd.testing.assert_frame_equal(
            ssvc.get_empirical_pred_correlations_df()[columns],
            ler.get_empirical_pred_correlations_df()[columns],
        )

    def test_alignment_predictions_and_cv_loss(self):
        X = np.array(["AAA", "AAB", "ABA", "ABB", "BAA", "BAB", "BBA"])
        y = np.array([7.0, 3.0, 5.0, 2.0, 8.0, 1.0, 7.0])
        vc = SitesVCregression(n_alleles=2, seq_length=3, beta=0.5)
        vc.fit(X, y)
        fitted_lambdas = vc.lambdas.copy()
        data = vc.process_data((X, y, np.zeros_like(y)))
        cov, ns = data[3:]
        pred_cov = vc.aligner.predict(fitted_lambdas)

        raw = vc.get_empirical_pred_correlations_df(centered=False)
        np.testing.assert_allclose(raw["emp_cor"], cov / cov[0])
        np.testing.assert_allclose(raw["pred_cor"], pred_cov / pred_cov[0])

        centered = vc.get_empirical_pred_correlations_df()
        centered_cov = cov - y.mean() ** 2
        centered_pred_cov = pred_cov - fitted_lambdas[0] / vc.n_genotypes
        np.testing.assert_allclose(
            centered["emp_cor"], centered_cov / centered_cov[0]
        )
        np.testing.assert_allclose(
            centered["pred_cor"], centered_pred_cov / centered_pred_cov[0]
        )
        np.testing.assert_array_equal(vc.lambdas, fitted_lambdas)

        expected_loss = np.sum(ns * (pred_cov - cov) ** 2)
        np.testing.assert_allclose(
            vc.cv_evaluate(data, fitted_lambdas), expected_loss
        )

    def test_simulate(self):
        np.random.seed(1)
        seq_length, n_alleles = 4, 4

        vc = SitesVCregression(n_alleles=n_alleles, seq_length=seq_length)
        lambda_k = np.array([0, 200, 20, 2, 0.2])
        idx = vc.Us.sum(1).astype(int)
        lambda_U = lambda_k[idx]
        vc.set_lambdas(lambda_U)

        # Test functioning and size
        y_true, X, y, y_var = vc.simulate(y_var=0.01)
        assert y_true.shape[0] == 256
        assert X.shape[0] == 256
        assert y.shape[0] == 256
        assert y_var.shape[0] == 256

        # Test missing genotypes
        y_true, X, y, y_var = vc.simulate(y_var=0.01, p_missing=0.1)
        assert y_true.shape[0] == 256
        assert X.shape[0] < 256
        assert y.shape[0] < 256
        assert y_var.shape[0] < 256

        # Test pure components
        for U_idx in range(2**seq_length):
            lambda_U = np.zeros(vc.Us.shape[0])
            lambda_U[U_idx] = 1.0
            vc.set_lambdas(lambda_U)
            f = vc.simulate()[0]

            for U in vc.Us:
                j = np.where(U)[0]
                W_U = VUProjectionOperator(n_alleles, seq_length, j=j)
                f_U_rq = rayleigh_quotient(W_U, f)
                assert np.allclose(f_U_rq, np.all(U == vc.Us[U_idx]))

    def test_fit(self):
        np.random.seed(1)
        seq_length, n_alleles = 4, 4
        lambda_k = np.array([2000, 200, 20, 2, 0.2])
        vc = SitesVCregression(n_alleles=n_alleles, seq_length=seq_length)
        idx = vc.Us.sum(1).astype(int)
        lambda_U = lambda_k[idx]
        vc.set_lambdas(lambda_U)
        _, X, y, y_var = vc.simulate(y_var=0.01)

        # Ensure MSE is within a small range
        vc = SitesVCregression(n_alleles=n_alleles, seq_length=seq_length)
        vc.fit(X, y, y_var=y_var)
        sd = np.log2((vc.lambdas[1:] + 1e-6) / (lambda_U[1:] + 1e-6)).std()
        assert vc.beta == 0.0
        assert sd < 2

    def test_predict(self):
        np.random.seed(1)
        seq_length, n_alleles = 4, 4
        lambda_k = np.array([2000, 200, 20, 2, 0.2])
        vc = SitesVCregression(n_alleles=n_alleles, seq_length=seq_length)
        idx = vc.Us.sum(1).astype(int)
        lambda_U = lambda_k[idx]
        vc.set_lambdas(lambda_U)
        f, X, y, y_var = vc.simulate(y_var=0.1, p_missing=0.05)

        # Using the a priori known variance components
        vc.set_data(X, y, y_var=y_var)
        pred = vc.predict()
        mse = np.mean((pred["f"] - f) ** 2)
        rho = pearsonr(pred["f"], f)[0]
        assert rho > 0.95
        assert mse < 0.2

        # Ensure estimates are closer than measurements in training set
        idx = vc.likelihood.idx.loc[X]
        mse_meas = np.mean((y - f[idx]) ** 2)
        mse_pred = np.mean((pred.loc[X, "f"] - f[idx]) ** 2)
        assert mse_pred < mse_meas

    def test_predict_var(self):
        np.random.seed(1)
        seq_length, n_alleles = 4, 4
        lambda_k = np.array([2000, 200, 20, 2, 0.2])
        vc = SitesVCregression(n_alleles=n_alleles, seq_length=seq_length)
        idx = vc.Us.sum(1).astype(int)
        lambda_U = lambda_k[idx]
        vc.set_lambdas(lambda_U)
        f, X, y, y_var = vc.simulate(y_var=0.1, p_missing=0.1)
        idx = vc.likelihood.idx.loc[X]
        X_test = np.delete(vc.genotypes, idx)
        f_test = np.delete(f, idx)
        vc.set_data(X, y, y_var=y_var)

        # Estimate posterior variances in train sample
        X_sample = np.random.choice(X, size=30, replace=False)
        y_var_sample = pd.Series(y_var, index=X).loc[X_sample]
        pred = vc.predict(X_pred=X_sample, calc_variance=True)
        assert np.all(pred["f_var"] > 0)
        assert np.all(pred["f_var"] < y_var_sample)

        # Estimate posterior variances in test set
        pred = vc.predict(X_pred=X_test, calc_variance=True)
        assert np.all(pred["f_var"] > 0)

        r = pearsonr(pred["f"], f_test)[0]
        c = (pred["ci_95_lower"] < f_test) & (f_test < pred["ci_95_upper"])
        assert r > 0.9
        assert np.mean(c) > 0.85

    def test_predict_missing_lambdas(self):
        np.random.seed(1)
        seq_length, n_alleles = 4, 4
        lambda_k = np.array([2000, 200, 20, 2, 0.2])
        vc = SitesVCregression(n_alleles=n_alleles, seq_length=seq_length)
        idx = vc.Us.sum(1).astype(int)
        lambda_U = lambda_k[idx]
        vc.set_lambdas(lambda_U)
        _, X, y, y_var = vc.simulate(y_var=0.01, p_missing=0.05)

        # Capture error with missing lambdas
        vc = SitesVCregression(seq_length=seq_length, n_alleles=n_alleles)
        try:
            vc.set_data(X, y, y_var)
            vc.predict()
            self.fail()
        except AttributeError:
            pass


if __name__ == "__main__":
    sys.argv = ["", "VCTests", "SitesVCTests"]
    unittest.main()
