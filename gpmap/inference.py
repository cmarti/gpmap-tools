from copy import copy
from itertools import combinations, product
from time import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm, pearsonr
from tqdm import tqdm

from gpmap.aligner import (
    ConnectednessKernelAligner,
    DeltaUKernelAligner,
    SitesVCKernelAligner,
    VCKernelAligner,
)
from gpmap.gp import (
    GaussianProcessRegressor,
    GeneralizedGaussianProcessRegressor,
    MinimizerRegressor,
)
from gpmap.likelihood import SeqDEFTLikelihood
from gpmap.linop import (
    ConnectednessKernel,
    DeltaKernelBasisOperator,
    DeltaKernelRegularizerOperator,
    DeltaPOperator,
    DeltaUWeighedSumOperator,
    DiagonalOperator,
    ProjectionOperator,
    SelIdxOperator,
    VarianceComponentKernel,
    VUKernel,
    VUProjectionOperator,
)
from gpmap.matrix import quad
from gpmap.summary import GPDataSummarizer
from gpmap.utils import (
    check_error,
    get_cv_iter,
    get_CV_splits,
)


class _DeltaPpriorGP:
    def get_C_lambdas(self):
        a = self.a
        msg = "a needs to be defined"
        check_error(a is not None, msg=msg)
        self.DP.calc_lambdas()
        lambdas = np.zeros(self.DP.lambdas.shape)
        lambdas[self.DP.P :] = (
            self.DP.lambdas[self.DP.P :] * a / self.DP.n_p_faces
        )

        if hasattr(self, "lambdas_P_inv") and self.lambdas_P_inv is not None:
            lambdas[: self.DP.P] = 1 / self.lambdas_P_inv

        return lambdas

    def get_K_sqrt(self):
        lambdas_inv = self.get_C_lambdas()
        lambdas = np.zeros_like(lambdas_inv)
        idx = lambdas_inv != 0
        lambdas[idx] = 1 / lambdas_inv[idx]
        W_sqrt = ProjectionOperator(
            self.n_alleles, self.seq_length, lambdas=lambdas
        ).matrix_sqrt()
        return W_sqrt


class MinimumEpistasisInterpolator(MinimizerRegressor, _DeltaPpriorGP):
    """
    Mininum epistasis interpolation model for sequence-function relationships.

    A class for performing Minimum Epistasis Interpolation (MEI) to infer
    complete genotype-phenotype maps from incomplete and noisy data. This
    model applies a prior that penalizes local epistatic coefficients of
    order P and infers the posterior distribution based on experimental
    data for a subset of sequences.

    Parameters
    ----------
    n_alleles : int, optional
        The number of alleles per site. If not provided, it will be inferred
        from the provided data.

    seq_length : int, optional
        The length of the genotype sequences. If not provided, it will be
        inferred from the provided data.

    genotypes : array-like, optional
        A list or array of genotypes to be used in the interpolation. If not
        provided, the model will infer the genotype space.

    alphabet_type : str, optional
        The type of alphabet used for genotypes. Default is "custom".

    P : int, optional
        The order of epistasis to consider. Default is 2. This determines the
        level of interaction between genetic sites that is penalized.

    a : float, optional
        The regularization parameter. If not provided, it will be inferred
        during the fitting process to best match the observed data.

    cg_rtol : float, optional
        The relative tolerance for the conjugate gradient solver. Default is
        1e-5. This controls the precision of the solver used in computations.
    """

    def __init__(
        self,
        n_alleles=None,
        seq_length=None,
        genotypes=None,
        alphabet_type="custom",
        P=2,
        a=None,
        cg_rtol=1e-4,
    ):
        super().__init__(
            seq_length=seq_length,
            n_alleles=n_alleles,
            genotypes=genotypes,
            alphabet_type=alphabet_type,
            cg_rtol=cg_rtol,
        )
        self.DP = DeltaPOperator(self.n_alleles, self.seq_length, P)
        self.kernel_basis = self.DP.calc_kernel_basis()
        self.s = self.DP.n_p_faces
        self.p = self.DP.n_p_faces_genotype
        self.initialized = True
        self.set_a(a)

    def set_a(self, a):
        self.a = a
        if a is not None:
            self.C = self.a / self.s * self.DP
        else:
            self.C = 1 / self.s * self.DP

    def smooth(self, y_pred):
        y_pred -= 1 / self.p * self.DP @ y_pred
        return y_pred

    def calc_posterior_covariance(self, Zop=None):
        if self.a is None:
            msg = "a must be defined to compute posterior covariance"
            raise ValueError(msg)
        else:
            return super().calc_f_posterior_covariance(Zop=Zop)

    def check_unique_solution(self):
        basis = self.kernel_basis
        r1 = basis.rank
        r2 = np.linalg.matrix_rank(
            self.likelihood.Xop @ basis @ np.eye(basis.shape[1])
        )
        if r2 < r1:
            msg = "Minimum epistasis interpolation does not have a unique solution"
            raise ValueError(msg)

    def calc_posterior(self, X_pred=None, B=None):
        if X_pred is None:
            self.check_unique_solution()
            Zop = None
        else:
            if np.intersect1d(X_pred, self.likelihood.X).shape[0] > 0:
                msg = "X_pred should not contain any of the training genotypes"
                raise ValueError(msg)
            Zop = SelIdxOperator(
                self.n_genotypes, self.likelihood.idx.loc[X_pred]
            )

        mean_post = self.calc_f_posterior_mean(Zop=Zop)
        if self.a is None:
            Sigma_post = None
        else:
            Sigma_post = self.calc_posterior_covariance(Zop=Zop)
        return self.transform_posterior(
            mean_post, Sigma_post, X_pred=X_pred, B=B
        )

    def fit(self, X, y, y_var=None):
        """
        Fits the Minimum Epistasis Interpolation (MEI) model hyperparameter
        to the provided data.

        This method infers the optimal regularization parameter `a` by computing
        the Minimum Epistasis Interpolation solution. It determines the value of `a`
        such that the expected average squared Pth epistatic coefficients match
        those of the MEI solution.

        Parameters
        ----------
        X : array-like of shape (n_obs,)
            Array containing the genotypes for which observations are provided
            in `y`.

        y : array-like of shape (n_obs,)
            Array containing the observed phenotypes corresponding to the
            genotypes in `X`.

        y_var : array-like of shape (n_obs,), optional
            Array containing the empirical or experimental variance for the
            measurements in `y`. If not provided, it is assumed to be uniform
            or unknown.
        """

        self.set_data(X, y)
        mean = self.calc_f_posterior_mean()
        a_star = self.DP.rank * self.s / quad(self.DP, mean)
        self.set_data(X, y, y_var=y_var)
        self.set_a(a_star)


class LocalEpistasisRegression(GaussianProcessRegressor):
    """
    Local epistasis regression model for sequence-function relationships.

    A class for performing Local Epistasis Regression (LER) to infer
    complete genotype-phenotype maps from incomplete and noisy data. This
    model applies a prior that penalizes local epistatic coefficients of
    order P differently depending on the combinations of P sites
    and infers the posterior distribution based on experimental
    data for a subset of sequences.

    Parameters
    ----------
    n_alleles : int, optional
        The number of alleles per site. If not provided, it will be inferred
        from the provided data.

    seq_length : int, optional
        The length of the genotype sequences. If not provided, it will be
        inferred from the provided data.

    genotypes : array-like, optional
        A list or array of genotypes to be used in the model. If not
        provided, the model will infer the genotype space.

    alphabet_type : str, optional
        The type of alphabet used for genotypes. Default is "custom".

    P : int, optional
        The order of epistasis to consider. Default is 2. This determines the
        level of interaction between genetic sites that is penalized.

    a_values : array-like, optional
        The regularization parameters for each interaction order. If not provided,
        they will be inferred during the fitting process to best match the observed data.

    lambda_U_lower_than_P : array-like, optional
        The regularization parameters for interactions with order lower than P.
        If not provided, it will be inferred during fitting.

    cg_rtol : float, optional
        The relative tolerance for the conjugate gradient solver. Default is
        1e-16. This controls the precision of the solver used in computations.

    cg_atol : float, optional
        The absolute tolerance for the conjugate gradient solver. Default is 1e-5.

    diag_preconditioner : bool, optional
        Whether to use the inverse diagonal of the observation covariance, before
        diagonal regularization, as a conjugate gradient preconditioner. Default
        is False.

    diag_regularizer : float, optional
        Value added to the diagonal of the observation covariance before solving,
        which can improve numerical stability but changes the posterior. Default
        is None (no diagonal regularization).

    progress : bool, optional
        Whether to display progress bars during fitting. Default is True.
    """

    def __init__(
        self,
        n_alleles=None,
        seq_length=None,
        genotypes=None,
        alphabet_type="custom",
        P=2,
        a_values=None,
        lambda_U_lower_than_P=None,
        cg_rtol=1e-5,
        cg_atol=0.0,
        diag_preconditioner=False,
        diag_regularizer=None,
        progress=True,
    ):
        self.progress = progress

        self.define_space(
            n_alleles=n_alleles,
            seq_length=seq_length,
            genotypes=genotypes,
            alphabet_type=alphabet_type,
        )
        self.P = P
        self.aligner = DeltaUKernelAligner(self.n_alleles, self.seq_length, P)
        self.all_Us = np.array(
            list(product([False, True], repeat=self.seq_length))
        )
        self.Us = self.aligner.params_to_log_lambda_U.Us
        self.n_U = len(self.Us)
        self.U_lower_than_P = [
            np.where(x)[0] for x in self.all_Us[self.all_Us.sum(1) < P, :]
        ]
        self.n_U_lower_than_P = len(self.U_lower_than_P)
        self.set_lambda_Us(a_values, lambda_U_lower_than_P)
        self.cg_rtol = cg_rtol
        self.cg_atol = cg_atol
        self.diag_preconditioner = diag_preconditioner
        self.diag_regularizer = diag_regularizer

    def get_params(self):
        return np.log(np.append(self.lambda_U_lower_than_P, self.a_values))

    def set_lambda_Us(self, a_values=None, lambda_U_lower_than_P=None):
        if a_values is not None and lambda_U_lower_than_P is not None:
            self.a_values = a_values
            self.lambda_U_lower_than_P = lambda_U_lower_than_P

            x = self.get_params()
            log_lambda = self.aligner.params_to_log_lambda_U(
                x, return_grad=False
            )
            self.lambdas = np.exp(log_lambda)
            self.K = VUKernel(self.n_alleles, self.seq_length, self.lambdas)
            self.C = DeltaUWeighedSumOperator(
                self.n_alleles, self.seq_length, self.P, a=a_values
            )
            for U, lambda_U in zip(self.U_lower_than_P, lambda_U_lower_than_P):
                P_U = VUProjectionOperator(self.n_alleles, self.seq_length, j=U)
                self.C += 1 / lambda_U * P_U

    def calc_posterior(self, X_pred=None, B=None):
        mean_post = self.calc_f_posterior_mean()
        if self.a_values is None:
            Sigma_post = None
        else:
            Sigma_post = self.calc_f_posterior_covariance()
        return self.transform_posterior(
            mean_post, Sigma_post, X_pred=X_pred, B=B
        )

    def fit(self, X, y, y_var=None):
        """
        Fits the Local Epistasis Regression (LER) model hyperparameters
        to the provided data.

        This method infers the optimal regularization parameters `a` via
        kernel alignment of the residuals of a P-1 order interaction model
        fit via maximum likelihood. Thus, we infer the `a` values and `lambda_U`
        that best match the empirical covariance.

        Parameters
        ----------
        X : array-like of shape (n_obs,)
            Array containing the genotypes for which observations are provided
            in `y`.

        y : array-like of shape (n_obs,)
            Array containing the observed phenotypes corresponding to the
            genotypes in `X`.

        y_var : array-like of shape (n_obs,), optional
            Array containing the empirical or experimental variance for the
            measurements in `y`. If not provided, it is assumed to be uniform
            or unknown.
        """
        self.set_data(X, y, y_var=y_var)
        cov, ns = self.gpdata.calc_covariance_U_sites(centered=False)
        x = self.aligner.fit(cov, ns, mean=y.mean())
        lambda_U_lower_than_P = x[: self.n_U_lower_than_P]
        a_values = x[self.n_U_lower_than_P :]

        self.set_lambda_Us(a_values, lambda_U_lower_than_P)

    def get_prior_correlations_df(self, centered=True):
        """
        Compute prior correlations for pairs of sequences
        differing at all possible combinations of sites U.

        Returns
        -------
        pandas.DataFrame
            DataFrame indexed by concatenated site labels with columns
            - D: concatenated site labels
            - d: number of sites in the set
            - pred_cor: predicted autocovariance (from the current aligner) normalized likewise
            - d_jittered: jittered d useful for plotting

        """
        sites = np.array(
            ["".join(x) for x in self.all_Us.astype(int).astype(str)]
        )
        d = self.all_Us.sum(1)

        params = self.get_params()
        if centered:
            params[0] = -32.0
        pred_covs = self.aligner.predict(params)
        pred_corrs = pred_covs / pred_covs[0]

        df = pd.DataFrame(
            {
                "D": sites,
                "d": d,
                "pred_cor": pred_corrs,
                "d_jittered": np.random.normal(d, scale=0.05),
            },
        )
        return df

    def get_empirical_pred_correlations_df(self):
        """
        Compute empirical and predicted correlations for pairs of sequences
        differing at all possible combinations of sites U.

        Returns
        -------
        pandas.DataFrame
            DataFrame indexed by concatenated site labels with columns
            - D: concatenated site labels
            - d: number of sites in the set
            - n: number of observations for that set
            - emp_cor: empirical centered autocovariance normalized by the zero-lag value
            - pred_cor: predicted autocovariance (from the current aligner) normalized likewise
            - d_jittered: jittered d useful for plotting

        """
        obs_covs, ns = self.gpdata.calc_covariance_U_sites(centered=True)
        obs_corrs = obs_covs / obs_covs[0]
        df = self.get_prior_correlations_df()
        df["emp_cor"] = obs_corrs
        df["n"] = ns
        return df

    def get_a_values(self, position_labels=None):
        """
        Return a DataFrame of interaction-specific regularization parameters.

        Parameters
        ----------
        position_labels : array-like of shape (seq_length,), optional
            Labels for sequence positions (ints or strings). If None, defaults
            to np.arange(self.seq_length).

        Returns
        -------
        pandas.DataFrame
            Rows correspond to interactions U. Columns include:
            - 'site{i}' (for i=0..|U|-1): labels of positions in U
            - 'a_U': regularization parameter for interaction U
            - 'interaction_strength': 1.0 / a_U

        """
        if position_labels is None:
            position_labels = np.arange(self.seq_length)
        elif position_labels.shape[0] != self.seq_length:
            msg = f"Site of position_labeles ({position_labels.shape[0]}) "
            msg += f"should match sequence length ({self.seq_length})"
            raise ValueError(msg)

        records = []
        for U, a_U in zip(self.Us, self.a_values):
            U = np.array(U)
            record = {
                f"site{i + 1}": p for i, p in enumerate(position_labels[U])
            }
            record["a_U"] = a_U
            record["interaction_strength"] = 1.0 / a_U
            records.append(record)
        df = pd.DataFrame(records)
        return df

    def get_lambda_U_values(self, position_labels=None):
        """
        Return a DataFrame of interaction-specific lambda values for interactions U
        with order lower than P.

        Parameters
        ----------
        position_labels : array-like of shape (seq_length,), optional
            Labels for sequence positions (ints or strings). If None, defaults
            to np.arange(self.seq_length).

        Returns
        -------
        pandas.DataFrame
            Rows correspond to interactions U (only those with order < P). Columns:
            - 'U': comma-separated position labels in U
            - 'k': number of sites in U
            - 'lambda_U': regularization parameter for interaction U
        """
        if position_labels is None:
            position_labels = np.arange(self.seq_length)
        elif position_labels.shape[0] != self.seq_length:
            msg = f"Site of position_labeles ({position_labels.shape[0]}) "
            msg += f"should match sequence length ({self.seq_length})"
            raise ValueError(msg)

        records = []

        Us = self.all_Us[self.all_Us.sum(1) < self.P, :]
        for U, lambda_U in zip(Us, self.lambda_U_lower_than_P):
            U_label = ",".join([str(p) for p in position_labels[U]])
            record = {"U": U_label, "k": U.sum(), "lambda_U": lambda_U}
            records.append(record)
        df = pd.DataFrame(records)
        return df

    def lambdas_to_variance(self, lambdas):
        variance_components = (lambdas * self.K.m_U)[1:]
        variance_components = variance_components / variance_components.sum()
        return variance_components

    def get_variance_components(self, lambdas=None):
        r"""
        Return the variance components as a DataFrame from :math:`\lambda`s.

        Parameters
        ----------
        lambdas : array-like, optional
            An array of eigenvalues representing the variance components. If not provided,
            the model's current `lambdas` attribute will be used.

        Returns
        -------
        pandas.DataFrame
            A DataFrame containing the following columns:

            - ``U``: Set of site U.
            - ``k``: Number of sites in U (interaction order).
            - ``k_jittered``: jittered k useful for plotting
            - ``lambdas``: The input eigenvalues.
            - ``lambdas_norm``: The input eigenvalues normalized by
              the variance and size of sequence space.
            - ``var_perc``: The percentage of variance explained by each component.
            - ``var_perc_cum``: The cumulative percentage of variance explained.
        """
        if lambdas is None:
            lambdas = self.lambdas
        U = ["".join([str(int(p)) for p in U]) for U in self.all_Us]
        k = self.all_Us.sum(1)
        vc_perc = np.zeros(len(U))
        vc_perc[1:] = self.lambdas_to_variance(lambdas) * 100
        k0 = self.aligner.predict(self.get_params())[0]
        df = pd.DataFrame(
            {
                "U": U,
                "k": k,
                "k_jittered": np.random.normal(k, scale=0.05),
                "lambdas": lambdas,
                "lambdas_norm": lambdas / (k0 * self.n_genotypes),
                "var_perc": vc_perc,
                "var_perc_cum": np.cumsum(vc_perc),
            }
        )
        return df

    def get_Pway_epistatic_coeffs_prior_statistics(self, P=2):
        """
        Return the prior statistics of epistatic coefficients for interactions
        of order P across all possible subsets of P sites.

        Parameters
        ----------
        P : int
            The order of interaction for which to calculate the prior expectation
            for statistics of the distribution of local P-way epistatic coefficients.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the following columns:
            - 'U': Specific combination of sites.
            - 'rmsec': The root mean of the average squared local epistatic coefficient at sites U.
            - 'rmsbgec': The root mean of the average squared background-averaged local epistatic coefficient at sites U.
            - 'rmvec': The root mean of the average variance in local epistatic coefficient at sites U.
        """
        constant = 2**P / self.n_alleles ** (self.seq_length - P)
        Us = np.array(self.all_Us)

        sites = np.arange(self.seq_length)
        records = []
        for U in combinations(sites, P):
            U = np.array(U, dtype=int)

            # Second moments
            lambda_V_idx = np.all(Us[:, U], axis=1)
            V_minus_P = Us[lambda_V_idx].sum(1) - P
            m_V_over_m_U = (self.n_alleles - 1) ** V_minus_P
            lambda_V = self.lambdas[lambda_V_idx]
            msec = constant * np.sum(m_V_over_m_U * lambda_V)

            # Squared background-averaged local epistatic coefficients
            lambda_U = lambda_V[V_minus_P == 0].item()
            msbgec = constant * lambda_U

            # Variance statistics
            mvec = msec - msbgec

            record = {
                "U": ",".join([str(int(p)) for p in U]),
                "rmsec": np.sqrt(msec),
                "rmsbgec": np.sqrt(msbgec),
                "rmvec": np.sqrt(mvec),
            }
            records.append(record)

        df = pd.DataFrame(records)
        return df


class VCregression(GaussianProcessRegressor):
    """
    Variance Component regression model for sequence-function relationships.

    This model enables the inference and prediction of a scalar function in
    sequence spaces under a Gaussian Process prior. The prior is parameterized
    by the contribution of different orders of interaction to the observed
    genetic variability of a continuous phenotype.

    Parameters
    ----------
    n_alleles : int, optional
        The number of alleles per site. If not provided, it will be inferred
        from the data.

    seq_length : int, optional
        The length of the genotype sequences. If not provided, it will be
        inferred from the data.

    genotypes : array-like, optional
        A list or array of genotypes to be used in the interpolation.

    alphabet_type : str, optional
        The type of alphabet used for genotypes. Default is "custom".

    lambdas : array-like, optional
        Variance components for each order of interaction. If not provided,
        they will be inferred during fitting.

    beta : float, optional
        The regularization parameter for the kernel alignment. Default is 0.

    cross_validation : bool, optional
        Whether to perform cross-validation to select the best penalization
        constant for regularized variance component inference. Default is False.

    nfolds : int, optional
        The number of folds for cross-validation. Default is 5.

    cv_loss_function : str, optional
        The loss function to use during cross-validation. Options are
        "frobenius_norm", "logL", or "r2". Default is "frobenius_norm".

    num_beta : int, optional
        The number of beta values to evaluate during cross-validation. Default is 20.

    min_log_beta : float, optional
        The minimum log10(beta) value for cross-validation. Default is -2.

    max_log_beta : float, optional
        The maximum log10(beta) value for cross-validation. Default is 7.

    cg_rtol : float, optional
        The relative tolerance for the conjugate gradient solver. Default is 1e-5.

    cg_atol : float, optional
        The absolute tolerance for the conjugate gradient solver. Default is 1e-5.

    diag_preconditioner : bool, optional
        Whether to use the inverse diagonal of the observation covariance, before
        diagonal regularization, as a conjugate gradient preconditioner. Default
        is False.

    diag_regularizer : float, optional
        Value added to the diagonal of the observation covariance before solving,
        which can improve numerical stability but changes the posterior. Default
        is None (no diagonal regularization).

    progress : bool, optional
        Whether to display progress bars during fitting. Default is True.
    """

    def __init__(
        self,
        n_alleles=None,
        seq_length=None,
        genotypes=None,
        alphabet_type="custom",
        lambdas=None,
        beta=0,
        cross_validation=False,
        nfolds=5,
        cv_loss_function="frobenius_norm",
        num_beta=20,
        min_log_beta=-2,
        max_log_beta=7,
        cg_rtol=1e-5,
        cg_atol=0.0,
        diag_preconditioner=False,
        diag_regularizer=None,
        progress=True,
    ):
        self.progress = progress
        self.beta = beta
        self.nfolds = nfolds
        self.num_reg = num_beta
        self.total_folds = self.nfolds * self.num_reg

        self.min_log_reg = min_log_beta
        self.max_log_reg = max_log_beta
        self.run_cv = cross_validation
        self.set_cv_loss_function(cv_loss_function)

        self.define_space(
            n_alleles=n_alleles,
            seq_length=seq_length,
            genotypes=genotypes,
            alphabet_type=alphabet_type,
        )

        self.cg_rtol = cg_rtol
        self.cg_atol = cg_atol
        self.diag_preconditioner = diag_preconditioner
        self.diag_regularizer = diag_regularizer
        if lambdas is not None:
            self.set_lambdas(lambdas)

    def set_lambdas(self, lambdas=None, k=None):
        K = VarianceComponentKernel(
            self.n_alleles, self.seq_length, lambdas=lambdas, k=k
        )
        self.lambdas = K.lambdas
        super().__init__(
            base_kernel=K,
            progress=self.progress,
            cg_rtol=self.cg_rtol,
            cg_atol=self.cg_atol,
            diag_preconditioner=self.diag_preconditioner,
            diag_regularizer=self.diag_regularizer,
        )
        super().empty_cache()

    def set_data(self, X, y, y_var=None, cov=None, ns=None):
        """
        Set the data for the Variance Component regression model.

        Parameters
        ----------
        X : array-like of shape (n_obs,)
            Array containing the genotypes for which observations are provided.

        y : array-like of shape (n_obs,)
            Array containing the observed phenotypes corresponding to the genotypes in `X`.

        y_var : array-like of shape (n_obs,), optional
            Array containing the empirical or experimental variance for the measurements in `y`.
            If not provided, it is assumed to be uniform or unknown.

        cov : array-like, optional
            Precomputed covariance matrix or related data. If not provided, it will be calculated
            from the input data.

        ns : array-like, optional
            Additional data or parameters related to the model. If not provided, it will be
            calculated from the input data.

        Notes
        -----
        - Providing `cov` and `ns` can save computational resources, as they will not be recalculated
          from the input data.
        """
        super().set_data(X, y, y_var=y_var)
        self.cov = cov
        self.ns = ns

    def lambdas_to_variance(self, lambdas):
        variance_components = (lambdas * self.K.m_k)[1:]
        variance_components = variance_components / variance_components.sum()
        return variance_components

    def get_variance_components(self, lambdas=None):
        r"""
        Return the variance components as a DataFrame from :math:`\lambda`s.

        Parameters
        ----------
        lambdas : array-like, optional
            An array of eigenvalues representing the variance components. If not provided,
            the model's current `lambdas` attribute will be used.

        Returns
        -------
        pandas.DataFrame
            A DataFrame containing the following columns:

            - ``k``: Index of the variance component (ranging from 0 to seq_length).
            - ``lambdas``: The input eigenvalues.
            - ``var_perc``: The percentage of variance explained by each component.
            - ``var_perc_cum``: The cumulative percentage of variance explained.
        """
        if lambdas is None:
            lambdas = self.lambdas
        s = self.seq_length + 1
        k = np.arange(s)
        vc_perc = np.zeros(s)
        vc_perc[1:] = self.lambdas_to_variance(lambdas) * 100
        df = pd.DataFrame(
            {
                "k": k,
                "lambdas": lambdas,
                "var_perc": vc_perc,
                "var_perc_cum": np.cumsum(vc_perc),
            }
        )
        return df

    def process_data(self, data):
        X, y, y_var = data
        if not hasattr(self, "gpdata"):
            self.gpdata = GPDataSummarizer(genotypes=X)

        self.gpdata.set_data(X, y, y_var=y_var)
        cov, ns = self.gpdata.calc_covariance_distance(centered=False)
        return (X, y, y_var, cov, ns)

    def set_cv_loss_function(self, cv_loss_function):
        allowed_functions = ["frobenius_norm", "logL", "r2"]
        if cv_loss_function not in allowed_functions:
            msg = "Loss function {} not allowed. Choose from {}"
            raise ValueError(msg.format(cv_loss_function, allowed_functions))
        self.cv_loss_function = cv_loss_function

    def cv_fit(self, data, beta, method="L-BFGS-B"):
        X, y, y_var, cov, ns = data
        self.set_data(X=X, y=y, y_var=y_var, cov=cov, ns=ns)
        lambdas = self._fit(beta, method=method)
        return lambdas

    def cv_evaluate(self, data, lambdas):
        X, y, y_var, cov, ns = data

        if self.cv_loss_function == "frobenius_norm":
            self.aligner.set_data(cov, ns)
            log_lambdas = np.log(lambdas + 1e-10)
            residuals = self.aligner.calc_residuals(log_lambdas)
            loss = residuals @ residuals

        else:
            self.set_lambdas(lambdas)
            ypred = self.predict(X)["f"].values

            if self.cv_loss_function == "logL":
                loss = -norm.logpdf(y, loc=ypred, scale=np.sqrt(y_var)).sum()
            elif self.cv_loss_function == "r2":
                loss = -(pearsonr(ypred, y)[0] ** 2)
            else:
                msg = "Allowed loss functions are [frobenius_norm, r2, logL]"
                raise ValueError(msg)

        return loss

    def _fit(self, beta=None, method="L-BFGS-B"):
        if beta is None:
            beta = self.beta

        cov, ns = self.cov, self.ns
        if cov is None or ns is None:
            self.gpdata.set_data(
                self.likelihood.X,
                self.likelihood.y,
                y_var=self.likelihood.y_var,
            )
            cov, ns = self.gpdata.calc_covariance_distance(centered=False)

        self.aligner.regularizer.set_beta(beta)
        lambdas = self.aligner.fit(
            cov, ns, mean=self.likelihood.y.mean(), method=method
        )
        return lambdas

    def fit(self, X, y, y_var=None, method="L-BFGS-B"):
        """
        Infers the Variance Components from the provided data.

        This method infers the variance components, which represent the relative
        contribution of different orders of interaction to the variability in the
        sequence-function relationships. Variance components are determined through
        kernel alignment with the empirical distance-covariance function.

        After fitting, the optimal variance components (`lambdas`) are stored in
        the `VCregression.lambdas` attribute for use in predictions.

        Parameters
        ----------
        X : array-like of shape (n_obs,)
            Array containing the genotypes for which observations are provided
            in `y`.

        y : array-like of shape (n_obs,)
            Array containing the observed phenotypes corresponding to the
            genotypes in `X`.

        y_var : array-like of shape (n_obs,), optional
            Array containing the empirical or experimental variance for the
            measurements in `y`. If not provided, it is assumed to be uniform
            or unknown.

        method : str, optional
            Optimization method to use during kernel alignment. Default is 'L-BFGS-B'.
        """

        t0 = time()
        self.define_space(genotypes=X)
        self.aligner = VCKernelAligner(
            n_alleles=self.n_alleles, seq_length=self.seq_length
        )
        self.set_data(X, y, y_var=y_var)

        if self.run_cv:
            self.fit_beta_cv()
            self.set_data(X, y, y_var=y_var)

        lambdas = self._fit(method=method)

        self.fit_time = time() - t0
        self.set_lambdas(lambdas)
        self.vc_df = self.get_variance_components(lambdas)

    def get_prior_correlations_df(self, centered=True):
        """
        Compute prior correlations for pairs of sequences
        at every possible distance d.

        Returns
        -------
        pandas.DataFrame
            DataFrame indexed by concatenated site labels with columns
            - d: distance between a pair of sequences
            - pred_cor: predicted autocovariance (from the current aligner) normalized likewise

        """
        d = np.arange(self.seq_length + 1)
        lambdas = self.lambdas
        if centered:
            lambdas = lambdas.copy()
            lambdas[0] = 0.0
        pred_covs = self.aligner.predict(lambdas)
        pred_corrs = pred_covs / pred_covs[0]

        df = pd.DataFrame(
            {
                "d": d,
                "pred_cor": pred_corrs,
            },
        )
        return df

    def get_empirical_pred_correlations_df(self, centered=True):
        """
        Compute empirical and predicted correlations for pairs of sequences
        at every possible distance d.

        Parameters
        ----------
        centered : bool, optional
            By default, center the observed phenotypes by their sample mean
            and remove the constant component from the predicted kernel.
            Set to False to compare the second moments used in kernel
            alignment, each normalized by its zero-lag value.

        Returns
        -------
        pandas.DataFrame
            DataFrame indexed by concatenated site labels with columns
            - d: distance between a pair of sequences
            - n: number of observations for that distance
            - emp_cor: empirical autocovariance normalized by the zero-lag value
            - pred_cor: predicted autocovariance (from the current aligner) normalized likewise

        """
        obs_covs, ns = self.gpdata.calc_covariance_distance(centered=centered)
        obs_corrs = obs_covs / obs_covs[0]
        df = self.get_prior_correlations_df(centered=centered)
        df["emp_cor"] = obs_corrs
        df["n"] = ns
        return df


class ConnectednessModelRegression(GaussianProcessRegressor):
    """
    Connectedness model regression for sequence-function relationships.

    This model enables the inference and prediction of a scalar function in
    sequence spaces under a Gaussian Process prior. The prior is parameterized
    by parameters controlling the effect of mutations at specific sites on
    the predictability of other mutations.

    Parameters
    ----------
    n_alleles : int, optional
        The number of alleles per site. If not provided, it will be inferred
        from the data.

    seq_length : int, optional
        The length of the genotype sequences. If not provided, it will be
        inferred from the data.

    genotypes : array-like, optional
        A list or array of genotypes to be used in the interpolation.

    alphabet_type : str, optional
        The type of alphabet used for genotypes. Default is "custom".

    mu : array-like, optional
        Factors controlling the site-specific decay factors. If not provided,
        they will be inferred during fitting.

    cg_rtol : float, optional
        The relative tolerance for the conjugate gradient solver. Default is 1e-5.

    cg_atol : float, optional
        The absolute tolerance for the conjugate gradient solver. Default is 1e-5.

    diag_preconditioner : bool, optional
        Whether to use the inverse diagonal of the observation covariance, before
        diagonal regularization, as a conjugate gradient preconditioner. Default
        is False.

    diag_regularizer : float, optional
        Value added to the diagonal of the observation covariance before solving,
        which can improve numerical stability but changes the posterior. Default
        is None (no diagonal regularization).

    progress : bool, optional
        Whether to display progress bars during fitting. Default is True.
    """

    def __init__(
        self,
        n_alleles=None,
        seq_length=None,
        genotypes=None,
        alphabet_type="custom",
        mu=None,
        cg_rtol=1e-5,
        cg_atol=0.0,
        diag_preconditioner=False,
        diag_regularizer=None,
        progress=True,
    ):
        self.progress = progress
        self.define_space(
            n_alleles=n_alleles,
            seq_length=seq_length,
            genotypes=genotypes,
            alphabet_type=alphabet_type,
        )

        self.cg_rtol = cg_rtol
        self.cg_atol = cg_atol
        self.diag_preconditioner = diag_preconditioner
        self.diag_regularizer = diag_regularizer
        if mu is not None:
            self.set_params(mu)

    def set_params(self, mu):
        self.mu = mu
        K = ConnectednessKernel(self.n_alleles, self.seq_length, mu=mu)
        super().__init__(
            base_kernel=K,
            progress=self.progress,
            cg_rtol=self.cg_rtol,
            cg_atol=self.cg_atol,
            diag_preconditioner=self.diag_preconditioner,
            diag_regularizer=self.diag_regularizer,
        )
        super().empty_cache()

    def get_decay_factors(self):
        r"""
        Return the decay factors as a DataFrame from :math:`\mu`s.

        Returns
        -------
        pandas.DataFrame
            A DataFrame containing the following columns:

            - ``p``: 0-indexed position in the sequence.
            - ``mu``: The :math:`\mu` value associated to each position.
            - ``decay_factor``: Decay factor associated to each position.
        """
        sites = np.arange(self.seq_length)
        decay_factors = self.K.get_decay_factors()
        df = pd.DataFrame({"decay_factor": decay_factors}, index=sites)
        return df

    def fit(self, X, y, y_var=None):
        """
        Infers the site-specific decay factors from the provided data.

        This method infers the site-specific decay factors, which represent
        control the expected decrease in the predictability of other mutations
        in the presence of mutations at each site. Decay factors are inferred
        through kernel alignment with the empirical distance-covariance function.

        After fitting, the optimal decay factors are used to build a Gaussian
        process prior for inference.

        Parameters
        ----------
        X : array-like of shape (n_obs,)
            Array containing the genotypes for which observations are provided
            in `y`.

        y : array-like of shape (n_obs,)
            Array containing the observed phenotypes corresponding to the
            genotypes in `X`.

        y_var : array-like of shape (n_obs,), optional
            Array containing the empirical or experimental variance for the
            measurements in `y`. If not provided, it is assumed to be uniform
            or unknown.

        """
        self.define_space(genotypes=X)
        self.aligner = ConnectednessKernelAligner(
            n_alleles=self.n_alleles, seq_length=self.seq_length
        )
        self.set_data(X, y, y_var=y_var)
        cov, ns = self.gpdata.calc_covariance_U_sites(centered=False)
        mu = self.aligner.fit(cov, ns, mean=y.mean())
        self.set_params(mu=mu)


class SSVCregression(GaussianProcessRegressor):
    """
    Site-Structured Variance Component regression model for
    sequence-function relationships.

    This model enables the inference and prediction of a scalar function in
    sequence spaces under a Gaussian Process prior. The prior is parameterized
    by the contribution of different orders of interaction to the observed
    genetic variability of a continuous phenotype.

    Parameters
    ----------
    n_alleles : int, optional
        The number of alleles per site. If not provided, it will be inferred
        from the data.

    seq_length : int, optional
        The length of the genotype sequences. If not provided, it will be
        inferred from the data.

    genotypes : array-like, optional
        A list or array of genotypes to be used in the interpolation.

    alphabet_type : str, optional
        The type of alphabet used for genotypes. Default is "custom".

    lambdas : array-like, optional
        Variance components for each order of interaction. If not provided,
        they will be inferred during fitting.

    beta : float, optional
        The regularization parameter for the kernel alignment. Default is 0.

    cross_validation : bool, optional
        Whether to perform cross-validation to select the best penalization
        constant for regularized variance component inference. Default is False.

    nfolds : int, optional
        The number of folds for cross-validation. Default is 5.

    cv_loss_function : str, optional
        The loss function to use during cross-validation. Options are
        "frobenius_norm", "logL", or "r2". Default is "frobenius_norm".

    num_beta : int, optional
        The number of beta values to evaluate during cross-validation. Default is 20.

    min_log_beta : float, optional
        The minimum log10(beta) value for cross-validation. Default is -2.

    max_log_beta : float, optional
        The maximum log10(beta) value for cross-validation. Default is 7.

    cg_rtol : float, optional
        The relative tolerance for the conjugate gradient solver. Default is 1e-5.

    cg_atol : float, optional
        The absolute tolerance for the conjugate gradient solver. Default is 1e-5.

    diag_preconditioner : bool, optional
        Whether to use the inverse diagonal of the observation covariance, before
        diagonal regularization, as a conjugate gradient preconditioner. Default
        is False.

    diag_regularizer : float, optional
        Value added to the diagonal of the observation covariance before solving,
        which can improve numerical stability but changes the posterior. Default
        is None (no diagonal regularization).

    progress : bool, optional
        Whether to display progress bars during fitting. Default is True.
    """

    def __init__(
        self,
        n_alleles=None,
        seq_length=None,
        genotypes=None,
        alphabet_type="custom",
        lambdas=None,
        beta=0,
        cross_validation=False,
        nfolds=5,
        cv_loss_function="frobenius_norm",
        num_beta=20,
        min_log_beta=-5,
        max_log_beta=10,
        cg_rtol=1e-5,
        cg_atol=0.0,
        diag_preconditioner=False,
        diag_regularizer=None,
        progress=True,
    ):
        self.progress = progress
        self.beta = beta
        self.nfolds = nfolds
        self.num_reg = num_beta
        self.total_folds = self.nfolds * self.num_reg

        self.min_log_reg = min_log_beta
        self.max_log_reg = max_log_beta
        self.run_cv = cross_validation
        self.set_cv_loss_function(cv_loss_function)

        self.define_space(
            n_alleles=n_alleles,
            seq_length=seq_length,
            genotypes=genotypes,
            alphabet_type=alphabet_type,
        )
        self.aligner = SitesVCKernelAligner(
            n_alleles=self.n_alleles,
            seq_length=self.seq_length,
            beta=self.beta,
        )
        self.Us = np.array(list(product([False, True], repeat=self.seq_length)))

        self.cg_rtol = cg_rtol
        self.cg_atol = cg_atol
        self.diag_preconditioner = diag_preconditioner
        self.diag_regularizer = diag_regularizer
        if lambdas is not None:
            self.set_lambdas(lambdas)

    def set_lambdas(self, lambdas=None):
        K = VUKernel(self.n_alleles, self.seq_length, lambdas=lambdas)
        self.lambdas = K.lambdas
        super().__init__(
            base_kernel=K,
            progress=self.progress,
            cg_rtol=self.cg_rtol,
            cg_atol=self.cg_atol,
            diag_preconditioner=self.diag_preconditioner,
            diag_regularizer=self.diag_regularizer,
        )
        super().empty_cache()

    def set_data(self, X, y, y_var=None, cov=None, ns=None):
        """
        Set the data for the Variance Component regression model.

        Parameters
        ----------
        X : array-like of shape (n_obs,)
            Array containing the genotypes for which observations are provided.

        y : array-like of shape (n_obs,)
            Array containing the observed phenotypes corresponding to the genotypes in `X`.

        y_var : array-like of shape (n_obs,), optional
            Array containing the empirical or experimental variance for the measurements in `y`.
            If not provided, it is assumed to be uniform or unknown.

        cov : array-like, optional
            Precomputed covariance matrix or related data. If not provided, it will be calculated
            from the input data.

        ns : array-like, optional
            Additional data or parameters related to the model. If not provided, it will be
            calculated from the input data.

        Notes
        -----
        - Providing `cov` and `ns` can save computational resources, as they will not be recalculated
          from the input data.
        """
        super().set_data(X, y, y_var=y_var)
        self.cov = cov
        self.ns = ns

    def lambdas_to_variance(self, lambdas):
        variance_components = (lambdas * self.K.m_U)[1:]
        variance_components = variance_components / variance_components.sum()
        return variance_components

    def get_variance_components(self, lambdas=None):
        r"""
        Return the variance components as a DataFrame from :math:`\lambda`s.

        Parameters
        ----------
        lambdas : array-like, optional
            An array of eigenvalues representing the variance components. If not provided,
            the model's current `lambdas` attribute will be used.

        Returns
        -------
        pandas.DataFrame
            A DataFrame containing the following columns:

            - ``U``: Set of site U.
            - ``k``: Number of sites in U (interaction order).
            - ``k_jittered``: jittered k useful for plotting
            - ``lambdas``: The input eigenvalues.
            - ``lambdas_norm``: The input eigenvalues normalized by
                the variance and size of sequence space.
            - ``var_perc``: The percentage of variance explained by each component.
            - ``var_perc_cum``: The cumulative percentage of variance explained.
        """
        if lambdas is None:
            lambdas = self.lambdas
        U = ["".join([str(int(p)) for p in U]) for U in self.Us]
        k = self.Us.sum(1)
        vc_perc = np.zeros(len(U))
        vc_perc[1:] = self.lambdas_to_variance(lambdas) * 100
        k0 = self.aligner.predict(lambdas)[0]
        df = pd.DataFrame(
            {
                "U": U,
                "k": k,
                "k_jittered": np.random.normal(k, scale=0.05),
                "lambdas": lambdas,
                "lambdas_norm": lambdas / (k0 * self.n_genotypes),
                "var_perc": vc_perc,
                "var_perc_cum": np.cumsum(vc_perc),
            }
        )
        return df

    def get_Pway_epistatic_coeffs_prior_statistics(self, P=2):
        """
        Return the prior statistics of epistatic coefficients for interactions
        of order P across all possible subsets of P sites.

        Parameters
        ----------
        P : int
            The order of interaction for which to calculate the prior expectation
            for statistics of the distribution of local P-way epistatic coefficients.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the following columns:
            - 'U': Specific combination of sites.
            - 'rmsec': The root mean of the average squared local epistatic coefficient at sites U.
            - 'rmsbgec': The root mean of the average squared background-averaged local epistatic coefficient at sites U.
            - 'rmvec': The root mean of the average variance in local epistatic coefficient at sites U.
        """
        constant = 2**P / self.n_alleles ** (self.seq_length - P)

        sites = np.arange(self.seq_length)
        records = []
        for U in combinations(sites, P):
            U = np.array(U, dtype=int)

            # Second moments
            lambda_V_idx = np.all(self.Us[:, U], axis=1)
            V_minus_P = self.Us[lambda_V_idx].sum(1) - P
            m_V_over_m_U = (self.n_alleles - 1) ** V_minus_P
            lambda_V = self.lambdas[lambda_V_idx]
            msec = constant * np.sum(m_V_over_m_U * lambda_V)

            # Squared background-averaged local epistatic coefficients
            lambda_U = lambda_V[V_minus_P == 0]
            msbgec = constant * lambda_U

            # Variance statistics
            mvec = msec - msbgec

            record = {
                "U": ",".join([str(int(p)) for p in U]),
                "rmsec": np.sqrt(msec),
                "rmsbgec": np.sqrt(msbgec),
                "rmvec": np.sqrt(mvec),
            }
            records.append(record)
        df = pd.DataFrame(records)
        return df

    def get_params(self):
        return np.log(self.lambdas)

    def get_prior_correlations_df(self, centered=True):
        """
        Compute prior correlations for pairs of sequences
        differing at all possible combinations of sites U.

        Returns
        -------
        pandas.DataFrame
            DataFrame indexed by concatenated site labels with columns
            - D: concatenated site labels
            - d: number of sites in the set
            - pred_cor: predicted autocovariance (from the current aligner) normalized likewise
            - d_jittered: jittered d useful for plotting

        """
        sites = np.array(["".join(x) for x in self.Us.astype(int).astype(str)])
        d = self.Us.sum(1)

        lambdas = self.lambdas
        if centered:
            lambdas = lambdas.copy()
            lambdas[0] = 0.0
        pred_covs = self.aligner.predict(lambdas)
        pred_corrs = pred_covs / pred_covs[0]

        df = pd.DataFrame(
            {
                "D": sites,
                "d": d,
                "pred_cor": pred_corrs,
                "d_jittered": np.random.normal(d, scale=0.05),
            },
        )
        return df

    def get_empirical_pred_correlations_df(self, centered=True):
        """
        Compute empirical and predicted correlations for pairs of sequences
        differing at all possible combinations of sites U.

        Parameters
        ----------
        centered : bool, optional
            By default, center the observed phenotypes by their sample mean
            and remove the constant component from the predicted kernel.
            Set to False to compare the second moments used in kernel
            alignment, each normalized by its zero-lag value.

        Returns
        -------
        pandas.DataFrame
            DataFrame indexed by concatenated site labels with columns
            - D: concatenated site labels
            - d: number of sites in the set
            - n: number of observations for that set
            - emp_cor: empirical autocovariance normalized by the zero-lag value
            - pred_cor: predicted autocovariance (from the current aligner) normalized likewise
            - d_jittered: jittered d useful for plotting

        """
        obs_covs, ns = self.gpdata.calc_covariance_U_sites(centered=centered)
        obs_corrs = obs_covs / obs_covs[0]
        df = self.get_prior_correlations_df(centered=centered)
        df["emp_cor"] = obs_corrs
        df["n"] = ns
        return df

    def process_data(self, data):
        X, y, y_var = data
        if hasattr(self, "gpdata"):
            # Reuse the sequence space while keeping the fitted observations.
            gpdata = copy(self.gpdata)
        else:
            gpdata = GPDataSummarizer(genotypes=X)
        gpdata.set_data(X, y, y_var=y_var)
        cov, ns = gpdata.calc_covariance_U_sites(centered=False)
        return (X, y, y_var, cov, ns)

    def set_cv_loss_function(self, cv_loss_function):
        allowed_functions = ["frobenius_norm", "logL", "r2"]
        if cv_loss_function not in allowed_functions:
            msg = "Loss function {} not allowed. Choose from {}"
            raise ValueError(msg.format(cv_loss_function, allowed_functions))
        self.cv_loss_function = cv_loss_function

    def cv_fit(self, data, beta, method="L-BFGS-B"):
        X, y, y_var, cov, ns = data
        self.set_data(X=X, y=y, y_var=y_var, cov=cov, ns=ns)
        lambdas = self._fit(beta, method=method)
        return lambdas

    def cv_evaluate(self, data, lambdas):
        X, y, y_var, cov, ns = data

        if self.cv_loss_function == "frobenius_norm":
            self.aligner.set_data(cov, ns)
            residuals = self.aligner.frobenius_norm.calc_weighted_residuals_from_lambdas(
                lambdas
            )
            loss = residuals @ residuals

        else:
            self.set_lambdas(lambdas)
            ypred = self.predict(X)["f"].values

            if self.cv_loss_function == "logL":
                loss = -norm.logpdf(y, loc=ypred, scale=np.sqrt(y_var)).sum()
            elif self.cv_loss_function == "r2":
                loss = -(pearsonr(ypred, y)[0] ** 2)
            else:
                msg = "Allowed loss functions are [frobenius_norm, r2, logL]"
                raise ValueError(msg)

        return loss

    def _fit(self, beta=None, method="L-BFGS-B"):
        if beta is None:
            beta = self.beta

        cov, ns = self.cov, self.ns
        if cov is None or ns is None:
            cov, ns = self.gpdata.calc_covariance_U_sites(centered=False)

        self.aligner.regularizer.set_beta(beta)
        lambdas = self.aligner.fit(
            cov, ns, mean=self.likelihood.y.mean(), method=method
        )
        return lambdas

    def fit(self, X, y, y_var=None, method="L-BFGS-B"):
        """
        Infers the Site(s) specificVariance Components from the provided data.

        This method infers the variance components, which represent the relative
        contribution of different orders of interaction to the variability in the
        sequence-function relationships. Variance components are determined through
        kernel alignment with the empirical U-site covariance function.

        After fitting, the optimal variance components (`lambdas`) are stored in
        the `VCregression.lambdas` attribute for use in predictions.

        Parameters
        ----------
        X : array-like of shape (n_obs,)
            Array containing the genotypes for which observations are provided
            in `y`.

        y : array-like of shape (n_obs,)
            Array containing the observed phenotypes corresponding to the
            genotypes in `X`.

        y_var : array-like of shape (n_obs,), optional
            Array containing the empirical or experimental variance for the
            measurements in `y`. If not provided, it is assumed to be uniform
            or unknown.

        method : str, optional
            Optimization method to use during kernel alignment. Default is 'L-BFGS-B'.
        """

        t0 = time()
        self.define_space(genotypes=X)
        self.aligner = SitesVCKernelAligner(
            n_alleles=self.n_alleles,
            seq_length=self.seq_length,
            beta=self.beta,
        )
        self.set_data(X, y, y_var=y_var)

        if self.run_cv:
            self.fit_beta_cv()
            self.set_data(X, y, y_var=y_var)

        lambdas = self._fit(method=method)

        self.fit_time = time() - t0
        self.set_lambdas(lambdas)
        self.vc_df = self.get_variance_components(lambdas)


class SeqDEFT(GeneralizedGaussianProcessRegressor, _DeltaPpriorGP):
    """
    Model for inference of a genotype-phenotype map from observations of sequences.

    Sequence Density Estimation using Field Theory (SeqDEFT) model for inferring
    a complete sequence probability distribution under a Gaussian Process prior.
    The prior is parameterized by the variance of local epistatic coefficients
    of order P.

    Parameters
    ----------
    P : int
        The order of local interaction coefficients penalized under the prior.
        For example, `P=2` penalizes local pairwise interactions across all
        possible faces of the Hamming graph, while `P=3` penalizes local
        3-way interactions across all possible cubes.

    a : float, optional, default=None
        A parameter related to the inverse variance of the P-order epistatic
        coefficients being penalized. Larger values induce stronger penalization,
        approximating the Maximum-Entropy model of order P-1. If `a=None`, the
        optimal value of `a` is determined through cross-validation.

    num_reg : int, optional, default=20
        The number of `a` values to evaluate during the cross-validation procedure.

    nfolds : int, optional, default=5
        The number of folds to use in the cross-validation procedure.

    lambdas_P_inv : array-like, optional, default=None
        The inverse of the variance components for the first P orders of interaction.
        If provided, these values are used to regularize the kernel basis.

    a_resolution : float, optional, default=0.1
        The resolution for determining the range of `a` values during cross-validation.

    max_a_max : float, optional, default=1e12
        The maximum value of `a` to consider during cross-validation.

    fac_max : float, optional, default=0.1
        A factor to determine the maximum value of `a` relative to the number of
        P-order faces in the Hamming graph.

    fac_min : float, optional, default=1e-6
        A factor to determine the minimum value of `a` relative to the number of
        P-order faces in the Hamming graph.

    optimization_opts : dict, optional, default={}
        A dictionary of options for the optimization procedure used to calculate
        the maximum entropy model.

    maxiter : int, optional, default=10000
        The maximum number of iterations for the optimization procedure.

    gtol : float, optional, default=1e-6
        The gradient tolerance for the optimization procedure.

    ftol : float, optional, default=1e-8
        The function tolerance for the optimization procedure.
    """

    def __init__(
        self,
        n_alleles=None,
        seq_length=None,
        alphabet_type="custom",
        genotypes=None,
        P=2,
        a=None,
        num_reg=20,
        nfolds=5,
        lambdas_P_inv=None,
        a_resolution=0.1,
        max_a_max=1e12,
        fac_max=0.1,
        fac_min=1e-6,
        optimization_opts={},
        maxiter=10000,
        gtol=1e-6,
        ftol=1e-8,
    ):
        super().__init__(
            seq_length=seq_length,
            n_alleles=n_alleles,
            genotypes=genotypes,
            alphabet_type=alphabet_type,
        )
        self.P = P
        self.nfolds = nfolds

        msg = '"a" can only be None or >= 0'
        check_error(a is None or a >= 0, msg=msg)

        # Attributes to generate a values
        self.num_reg = num_reg
        self.total_folds = self.nfolds * self.num_reg

        # Parameters to generate a grid in SeqDEFT, but should be generalizable
        # by just defining a distance metric for phi
        self.a_resolution = a_resolution
        self.max_a_max = max_a_max
        self.fac_max = fac_max
        self.fac_min = fac_min
        self.baseline_phi = None

        # Optimization attributes
        opts = {"ftol": ftol, "gtol": gtol, "maxiter": maxiter}
        optimization_opts.update(opts)
        self.optimization_opts = optimization_opts
        self.likelihood = SeqDEFTLikelihood(self.genotypes)
        self.DP = DeltaPOperator(self.n_alleles, self.seq_length, self.P)
        self.s = self.DP.n_p_faces
        self.kernel_basis = DeltaKernelBasisOperator(
            self.n_alleles, self.seq_length, self.P
        )
        self.set_lambdas_P_inv(lambdas_P_inv)
        self.set_a(a)

    def set_lambdas_P_inv(self, lambdas_P_inv):
        if lambdas_P_inv is None:
            self.lambdas_P_inv = None
            self.kernel_regularizer = None
        else:
            msg = "lambdas_P_inv={} size is different from P={}"
            msg = msg.format(lambdas_P_inv.shape[0], self.P)
            check_error(lambdas_P_inv.shape[0] == self.P, msg)

            self.lambdas_P_inv = lambdas_P_inv
            self.kernel_regularizer = DeltaKernelRegularizerOperator(
                self.kernel_basis, self.lambdas_P_inv
            )

    def set_a(self, a):
        self.a = a

        if a is not None and np.isfinite(a):
            check_error(
                a >= 0, msg='"a" must be larger or equal than 0 and finite'
            )
            if self.lambdas_P_inv is None:
                self.C = a / self.s * self.DP
            else:
                lambdas = a / self.s * self.DP.lambdas
                lambdas[: self.P] = self.lambdas_P_inv
                self.C = ProjectionOperator(
                    self.n_alleles, self.seq_length, lambdas=lambdas
                )

    def cv_set_data(self, X, y):
        self.likelihood.set_data(
            X,
            y=y,
            offset=self.baseline,
            positions=self.positions,
            phylo_correction=self.phylo_correction,
            adjust_freqs=self.adjust_freqs,
            allele_freqs=self.allele_freqs,
        )

    def cv_fit(self, data, a, phi0=None):
        X, y, _ = data
        self.cv_set_data(X=X, y=y)
        self.set_a(a)
        phi = self.calc_posterior_max(phi0=phi0)
        return phi

    def cv_evaluate(self, data, phi):
        X, y, _ = data
        self.cv_set_data(X=X, y=y)
        logL = self.likelihood.calc_logL(phi)
        return logL

    def get_cv_logL_df(self, cv_logL):
        with np.errstate(divide="ignore"):
            cv_log_L = pd.DataFrame(cv_logL)
            cv_log_L["log_a"] = np.log10(cv_log_L["a"])
            cv_log_L["sd"] = self.a_to_sd(cv_log_L["a"])
            cv_log_L["log_sd"] = np.log10(cv_log_L["sd"])
        return cv_log_L

    def get_ml_a(self, cv_logL_df):
        df = cv_logL_df.groupby("a")["logL"].mean()
        return df.index[np.argmax(df)]

    def calc_cv_loss(self, cv_iter, total_folds):
        phi0_cache = {}
        for a, fold, train, test in tqdm(cv_iter, total=total_folds):
            phi = self.cv_fit(train, a, phi0=phi0_cache.get(fold, None))
            if np.isinf(a):
                phi0_cache[fold] = phi
            loss = self.cv_evaluate(test, phi)
            yield ({"a": a, "fold": fold, "logL": loss})

    def fit_a_cv(self, phi_inf=None):
        a_values = np.append(np.inf, self.get_a_values(phi_inf=phi_inf))
        total_folds = a_values.shape[0] * self.nfolds

        cv_splits = get_CV_splits(
            X=self.likelihood.X,
            y=self.likelihood.y,
            y_var=None,
            nfolds=self.nfolds,
        )
        cv_iter = get_cv_iter(cv_splits, a_values)
        cv_logL = self.calc_cv_loss(cv_iter, total_folds)
        self.logL_df = self.get_cv_logL_df(cv_logL)
        a = self.get_ml_a(self.logL_df)
        return a

    def phi_to_b(self, phi):
        return self.kernel_basis.transpose() @ phi

    def b_to_phi(self, b):
        return self.kernel_basis @ b

    def a_to_sd(self, a):
        return np.sqrt(self.DP.n_p_faces / a)

    def sd_to_a(self, sd):
        return self.DP.n_p_faces / sd**2

    def calc_maximum_entropy_model(self, b0=None):
        res = minimize(
            fun=self.calc_loss,
            jac=True,
            method="L-BFGS-B",
            x0=b0,
            options=self.optimization_opts,
        )

        if not res.success:
            raise ValueError(res.message)

        self.opt_res = res
        return res.x

    def calc_posterior_max(self, phi0=None):
        phi0 = self.get_phi0(phi0=phi0)

        if self.a == 0:
            with np.errstate(divide="ignore"):
                phi = -np.log(self.likelihood.R)
            self.opt_res = None

        elif np.isfinite(self.a):
            phi = self.calc_f_posterior_mean(phi0=phi0)

        else:
            b0 = self.phi_to_b(phi0)
            b = self.calc_maximum_entropy_model(b0=b0)
            phi = self.b_to_phi(b)

        return phi

    def set_baseline(self, X=None, baseline_phi=None):
        if baseline_phi is None:
            self.baseline = None
        else:
            msg = "Sequences `X` associated to the baseline must be provided"
            check_error(X is not None, msg=msg)
            self.baseline = (
                pd.Series(baseline_phi, index=X).loc[self.genotypes].values
            )

    def set_data(
        self,
        X,
        y=None,
        positions=None,
        baseline_X=None,
        baseline_phi=None,
        phylo_correction=False,
        adjust_freqs=False,
        allele_freqs=None,
    ):
        """
        Set the data for the SeqDEFT model, including observed sequences,
        weights, and optional baseline information.

        Parameters
        ----------
        X : array-like of shape (n_obs,)
            Array containing the observed sequences.

        y : array-like of shape (n_obs,), optional
            Array containing the weights for each observed sequence. By default,
            each sequence is assigned a weight of 1. These weights can be computed
            using phylogenetic correction.

        positions : array-like of shape (n_pos,), optional
            If provided, subsequences at these positions in the input sequences
            will be used as input. Default is None.

        baseline_X : array-like of shape (n_genotypes,), optional
            Array containing the sequences associated with `baseline_phi`. Default
            is None.

        baseline_phi : array-like of shape (n_genotypes,), optional
            Array containing the baseline values (`baseline_phi`) to include in
            the model. Default is None.

        phylo_correction : bool, optional, default=False
            Whether to apply phylogenetic correction using the full-length sequences.

        adjust_freqs : bool, optional, default=False
            Whether to adjust densities by the expected allele frequencies in the
            full-length sequences.

        allele_freqs : dict or codon_table, optional
            Dictionary containing the expected allele frequencies for each allele
            in the set of possible sequences, or a codon table to generate expected
            amino acid frequencies. If `None`, these frequencies will be calculated
            from the full-length observed sequences. Default is None.
        """
        self.positions = positions
        self.adjust_freqs = adjust_freqs
        self.phylo_correction = phylo_correction
        self.allele_freqs = allele_freqs
        self.set_baseline(baseline_X, baseline_phi)
        self.likelihood.set_data(
            X,
            y=y,
            offset=self.baseline,
            positions=self.positions,
            phylo_correction=self.phylo_correction,
            adjust_freqs=self.adjust_freqs,
            allele_freqs=self.allele_freqs,
        )

    def fit(
        self,
        X,
        y=None,
        baseline_phi=None,
        baseline_X=None,
        positions=None,
        phylo_correction=False,
        adjust_freqs=False,
        allele_freqs=None,
    ):
        """
        Infers the SeqDEFT model hyperparameter `a` from the provided data.

        This method determines the optimal regularization parameter `a` by evaluating
        the log-likelihood of held-out sequences under a grid search for `a` in
        cross-validation settings.

        Parameters
        ----------
        X : array-like of shape (n_obs,)
            Array containing the observed sequences.

        y : array-like of shape (n_obs,)
            Array containing the weights for each observed sequence.
            By default, each sequence is assigned a weight of 1. These weights
            can be computed using phylogenetic correction.

        baseline_X : array-like of shape (n_genotypes,), optional
            Array containing the sequences associated with `baseline_phi`.

        baseline_phi : array-like of shape (n_genotypes,), optional
            Array containing the baseline values (`baseline_phi`) to include
            in the model.

        positions : array-like of shape (n_pos,), optional
            If provided, subsequences at these positions in the input sequences
            will be used as input.

        phylo_correction : bool, optional, default=False
            Whether to apply phylogenetic correction using the full-length sequences.

        adjust_freqs : bool, optional, default=False
            Whether to adjust densities by the expected allele frequencies in the
            full-length sequences.

        allele_freqs : dict or codon_table, optional
            Dictionary containing the expected allele frequencies for each allele
            in the set of possible sequences, or a codon table to generate expected
            amino acid frequencies. If `None`, these frequencies will be calculated
            from the full-length observed sequences.
        """
        self.set_data(
            X,
            y=y,
            positions=positions,
            baseline_X=baseline_X,
            baseline_phi=baseline_phi,
            phylo_correction=phylo_correction,
            adjust_freqs=adjust_freqs,
            allele_freqs=allele_freqs,
        )

        if self.a is None:
            a = self.fit_a_cv()
            self.set_a(a)
            self.likelihood.set_data(
                X,
                y=y,
                offset=self.baseline,
                positions=self.positions,
                phylo_correction=self.phylo_correction,
                adjust_freqs=self.adjust_freqs,
                allele_freqs=allele_freqs,
            )

    def predict(self, X_pred=None, calc_variance=False):
        """
        Compute the Maximum a Posteriori (MAP) estimate of the phenotype for
        the specified genotypes or the entire genotype space.

        Parameters
        ----------
        X_pred : array-like of shape (n_genotypes,), optional
            Array containing the genotypes for which the phenotype predictions
            are desired. If `X_pred` is None, predictions are computed for the
            entire sequence space.

        calc_variance : bool, optional, default=False
            If True, the posterior variances and standard deviations for each
            genotype are also computed and included in the output.

        Returns
        -------
        pred : pd.DataFrame of shape (n_genotypes, n_columns)
            A DataFrame containing the predicted phenotypes for each input
            genotype in the column ``f``. If ``calc_variance=True``, additional
            columns are included:

            - ``f_var``: Posterior variance for each genotype.
            - ``f_std``: Posterior standard deviation for each genotype.
            - ``ci_95_lower``: Lower bound of the 95% credible interval.
            - ``ci_95_upper``: Upper bound of the 95% credible interval.
            The genotype labels are used as the row index.

            If neither ``X_pred`` nor ``calc_variance`` are provided, the output
            DataFrame includes additional columns:

            - ``freq``: Empirical frequencies of the genotypes.
            - ``Q_star``: Estimated genotype probabilities.

        Examples
        --------
        Predict phenotypes for the entire genotype space:

        >>> pred = model.predict()

        Predict phenotypes for specific genotypes with variance:

        >>> pred = model.predict(X_pred=["AAA", "AAC"], calc_variance=True)
        """

        if X_pred is not None or calc_variance:
            return super().predict(X_pred, calc_variance)
        else:
            phi = self.calc_posterior_max()
            output = self.likelihood.phi_to_output(phi)
            return output

    def calc_loss_inf_a(self, b, return_grad=True, store_hess=True):
        basis = self.kernel_basis
        phi = basis @ b
        res = self.likelihood.calc_loss_grad_hess(phi)
        loss, grad, hess = res

        if self.kernel_regularizer is not None:
            res = self.kernel_regularizer.calc_loss_grad_hess_b(b)
            loss_reg, grad_reg, hess_reg = res
            loss += loss_reg

        if return_grad:
            grad = basis.transpose() @ grad
            if self.kernel_regularizer is not None:
                grad += grad_reg

            if store_hess:
                self.hess = basis.transpose() @ DiagonalOperator(hess) @ basis
                if self.kernel_regularizer is not None:
                    self.hess += hess_reg
            return (loss, grad)
        else:
            return loss

    def calc_loss(self, x, return_grad=True):
        if np.isinf(self.a):
            return self.calc_loss_inf_a(x, return_grad=return_grad)
        else:
            return super().calc_loss(x, return_grad=return_grad)

    # Optional methods
    def calc_a_max(self, phi_inf):
        a_tmp = self.a
        a_max = self.DP.n_p_faces * self.fac_max

        self.set_a(a_max)
        phi_max = self.calc_posterior_max(phi0=phi_inf)
        distance = D_geo(phi_max, phi_inf)

        while distance > self.a_resolution and a_max < self.max_a_max:
            a_max *= 10
            self.set_a(a_max)
            phi_max = self.calc_posterior_max(phi0=phi_inf)
            distance = D_geo(phi_max, phi_inf)

        self.set_a(a_tmp)
        return a_max

    def calc_a_min(self, phi_inf=None):
        a_tmp = self.a
        a_min = self.DP.n_p_faces * self.fac_min

        self.set_a(0)
        phi_0 = self.calc_posterior_max(0)

        self.set_a(a_min)
        phi_min = self.calc_posterior_max(phi0=phi_inf)

        distance = D_geo(phi_min, phi_0)

        while distance > self.a_resolution:
            a_min /= 10
            self.set_a(a_min)
            phi_min = self.calc_posterior_max(phi0=phi_inf)
            distance = D_geo(phi_min, phi_0)

        self.set_a(a_tmp)
        return a_min

    def get_a_values(self, phi_inf=None):
        if phi_inf is None:
            self.set_a(np.inf)
            phi_inf = self.calc_posterior_max()

        a_min = self.calc_a_min(phi_inf)
        a_max = self.calc_a_max(phi_inf)
        a_values = np.geomspace(a_min, a_max, self.num_reg)
        a_values = np.hstack([0, a_values, np.inf])
        self.total_folds = self.nfolds * (self.num_reg + 2)
        return a_values

    def simulate(self, N, seed=None):
        """
        Simulates data under the specified `a` penalization for
        local P-epistatic coefficients.

        Parameters
        ----------
        N : int
            Number of total sequences to sample.

        seed : int, optional (default=None)
            Random seed to use for simulation.

        Returns
        -------
        phi : array-like of shape (N,)
            Vector containing the true phi values from which samples were generated.

        X : array-like of shape (N,)
            Vector containing the sampled sequences from the probability
            distribution.

        Examples
        --------

        >>> model = SeqDEFT(n_alleles=4, seq_length=5, P=2, a=1.0)
        >>> phi, X = model.simulate(N=100, seed=42)
        """
        phi, X = self._simulate(seed=seed, N=N)
        return phi, X


def D_geo(phi1, phi2):
    logQ1 = -phi1 - logsumexp(-phi1)
    logQ2 = -phi2 - logsumexp(-phi2)
    s = np.exp(logsumexp(0.5 * (logQ1 + logQ2)))
    x = min(s, 1)
    return 2 * np.arccos(x)


class HMC:
    def __init__(self, logp, logp_grad, step_size, path_length):
        self.logp = logp
        self.logp_grad = logp_grad

        self.step_size = step_size
        self.path_length = path_length
        self.max_steps = 100
        self.n_steps = min(
            int(self.path_length / self.step_size) - 1, self.max_steps
        )

        # self.m = m
        # self.f = f
        # self.sqrt_1mf2 = np.sqrt(1 - self.f ** 2)
        # self.scales = 1 / np.sqrt(hess_diag)

        # step-size tunning parameters
        self.window = 10
        self.gamma_old = 1
        self.gamma_new = 1

    def sample(self, x0, n_samples=1000):
        # Initiate iteration
        position = x0
        logp, logp_grad = self.logp(position)
        momentum = self.sample_momentum(position)
        energy = self.calc_energy(position, momentum, logp)

        # HMC iterations
        self.acceptance_rates = []
        self.num_acceptance = 0

        # Warmup
        # tunning = DualAveragingStepSize(self.step_size)
        for i in tqdm(range(2 * n_samples)):
            momentum = self.sample_momentum(position)
            new_position, new_logp_grad, new_energy = self.leapfrog(
                position, momentum, logp_grad
            )

            p_accept = min(1, np.exp(new_energy - energy))
            if np.random.uniform() < p_accept:
                position, logp_grad, energy = (
                    new_position,
                    new_logp_grad,
                    new_energy,
                )
                self.num_acceptance += 1

            if i < n_samples:
                if i % self.window == 0:
                    self.tune_step_size()
                # self.step_size = tunning.update(p_accept)
            # elif i == n_samples:
            #     self.num_acceptance = 0
            #     self.step_size = tunning.update(p_accept, smoothed=True)
            else:
                yield (position)

        # # Sampling
        # for _ in tqdm(range(n_samples)):
        #     phi, psi, grad, log_P = self.step(phi, psi, grad, log_P)
        #     psi *= -1
        #     yield(phi)

    def leapfrog(self, position, momentum, logp_grad):
        step_sizes = self.step_size  # * self.scales
        position, momentum = np.copy(position), np.copy(momentum)

        momentum -= step_sizes * self.logp_grad(position) / 2
        for _ in range(self.n_steps):
            position += step_sizes * momentum
            momentum -= step_sizes * self.logp_grad(position)

        position += step_sizes * momentum
        logp, logp_grad = self.logp(position)
        momentum -= step_sizes * logp_grad / 2
        momentum *= -1

        energy = self.calc_energy(position, momentum, logp)
        return (position, logp_grad, energy)

    def sample_momentum(self, position):
        return np.random.normal(size=position.shape)

    def calc_energy(self, position, momentum, logp=None):
        if logp is None:
            logp = self.logp(position)[0]
        return -logp - np.sum(momentum**2) / 2

    def tune_step_size(self):
        acceptance_rate = self.num_acceptance / self.window
        new_step_size = self.update_step_size(self.step_size, acceptance_rate)

        exponent = 1 / (self.gamma_old + self.gamma_new)
        step_size = (
            self.step_size**self.gamma_old * new_step_size**self.gamma_new
        ) ** exponent
        self.n_steps = min(int(self.path_length / step_size) - 1, self.n_steps)
        self.acceptance_rates.append(acceptance_rate)
        self.num_acceptance = 0
        self.step_size = step_size

    def update_step_size(self, step_size, acceptance_rate):
        if acceptance_rate < 0.001:
            step_size *= 0.1
        elif 0.001 <= acceptance_rate < 0.05:
            step_size *= 0.5
        elif 0.05 <= acceptance_rate < 0.2:
            step_size *= 0.7
        elif 0.2 <= acceptance_rate < 0.5:
            step_size *= 0.8
        elif 0.5 <= acceptance_rate < 0.6:
            step_size *= 0.9
        elif 0.6 <= acceptance_rate <= 0.7:
            step_size *= 1
        elif 0.7 < acceptance_rate <= 0.8:
            step_size *= 1.1
        elif 0.8 < acceptance_rate <= 0.9:
            step_size *= 1.5
        elif 0.9 < acceptance_rate <= 0.95:
            step_size *= 2
        elif 0.95 < acceptance_rate:
            step_size *= 3
        return step_size

    def compute_R_hat(self, samples):
        # Copy the multi_phi_samples
        num_chains, G, num_samples_per_chain = samples.shape

        num_subchains, len_subchain = (
            2 * num_chains,
            int(num_samples_per_chain / 2),
        )

        # Re-shape multi_phi_samples into a
        # shape of (num_subchains, G, len_subchain)
        a = []
        for k in range(num_chains):
            a.append(samples[k, :, :len_subchain])
            a.append(samples[k, :, len_subchain:])
        multi_phi_samples_reshaped = np.array(a)

        # Compute R_hat for each component of phi
        R_hats = []
        for i in range(G):
            # Collect the (sub)chains of samples of phi_i
            i_collector = np.zeros([len_subchain, num_subchains])
            for j in range(num_subchains):
                i_collector[:, j] = multi_phi_samples_reshaped[j, i, :]

            # Compute the between-(sub)chain variance
            mean_0 = i_collector.mean(axis=0)
            mean_01 = mean_0.mean()
            B = (
                len_subchain
                / (num_subchains - 1)
                * np.sum((mean_0 - mean_01) ** 2)
            )

            # Compute the within-(sub)chain variance
            s2 = np.zeros(num_subchains)
            for j in range(num_subchains):
                s2[j] = (
                    1
                    / (len_subchain - 1)
                    * np.sum((i_collector[:, j] - mean_0[j]) ** 2)
                )
            W = s2.mean()

            # Estimate the marginal posterior variance
            var = (len_subchain - 1) / len_subchain * W + 1 / len_subchain * B

            # Compute R_hat
            R_hat = np.sqrt(var / W)

            # Save
            R_hats.append(R_hat)

        # Return
        return np.array(R_hats)


class DualAveragingStepSize:
    """update stepsize for the leapfrog function during tuning steps"""

    def __init__(
        self,
        initial_step_size,
        target_accept=0.7,
        gamma=0.05,
        t0=10.0,
        kappa=0.75,
    ):
        # proposals are biased upwards to stay away from 0.
        self.mu = np.log(10 * initial_step_size)
        self.target_accept = target_accept
        self.gamma = gamma
        self.t = t0
        self.kappa = kappa
        self.error_sum = 0
        self.log_averaged_step = 0

    def update(self, p_accept, smoothed=False):
        # Running tally of absolute error. Can be positive or negative. Want to
        # be 0.
        self.error_sum += self.target_accept - p_accept

        # This is the next proposed (log) step size. Note it is biased towards
        # mu.
        log_step = self.mu - self.error_sum / (np.sqrt(self.t) * self.gamma)

        # Forgetting rate. As `t` gets bigger, `eta` gets smaller.
        eta = self.t**-self.kappa

        # Smoothed average step size
        self.log_averaged_step = (
            eta * log_step + (1 - eta) * self.log_averaged_step
        )

        # This is a stateful update, so t keeps updating
        self.t += 1

        # Return both the noisy step size, and the smoothed step size
        if smoothed:
            return np.exp(self.log_averaged_step)
        else:
            return np.exp(log_step)
