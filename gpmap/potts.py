from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from tqdm import tqdm

from gpmap.linop import ProjectionOperator


class PottsModel:
    """
    Potts model defined by the fields and couplings parameters of
    a pairwise interaction model for sequence diversity.

    Parameters
    ----------
    seq_length : int
        Length of the sequences.
    alphabet : list
        List of characters in the alphabet.
    hi : np.ndarray
        Fields parameters of the Potts model. Shape (L, alpha).
    Jij : np.ndarray
        Couplings parameters of the Potts model. Shape (L, L, alpha, alpha).

    """

    def __init__(
        self,
        seq_length: int,
        alphabet: list,
        hi: np.ndarray = None,
        Jij: np.ndarray = None,
    ):
        self.seq_length = seq_length
        self.alphabet = alphabet
        self.n_alleles = len(alphabet)
        self.alphabet_map = {c: i for i, c in enumerate(alphabet)}
        self.hi_shape = (seq_length, self.n_alleles)
        self.J_ij_shape = (
            seq_length,
            seq_length,
            self.n_alleles,
            self.n_alleles,
        )
        self.positions = list(range(seq_length))
        self.set_params(hi, Jij)

    def _check_positions(self, positions):
        if not np.all(np.isin(positions, self.positions)):
            msg = "Positions should be a subset of the model positions"
            raise ValueError(msg)

    def fix_gauge(self, gauge="zero-sum"):
        if gauge != "zero-sum":
            raise ValueError("Only 'zero-sum' gauge is supported")

        for i, j in combinations(self.positions, 2):
            i_marginals = self.Jij[i, j].mean(axis=0, keepdims=True)
            self.Jij[i, j] -= i_marginals
            self.hi[j] += i_marginals.squeeze()

            j_marginals = self.Jij[i, j].mean(axis=1, keepdims=True)
            self.Jij[i, j] -= j_marginals
            self.hi[i] += j_marginals.squeeze()

            # Ensure symmetry
            self.Jij[j, i] = self.Jij[i, j].T

            assert np.allclose(self.Jij[i, j].mean(0), 0)
            assert np.allclose(self.Jij[i, j].mean(1), 0)

        self.hi -= self.hi.mean(axis=1, keepdims=True)
        assert np.allclose(self.hi.mean(axis=1), 0)

    def set_params(self, hi: np.ndarray = None, Jij: np.ndarray = None):
        if hi is not None:
            if hi.shape != self.hi_shape:
                raise ValueError(f"hi must have shape {self.hi_shape}")
        else:
            hi = np.zeros(self.hi_shape)

        if Jij is not None:
            if Jij.shape != self.J_ij_shape:
                raise ValueError(f"Jij must have shape {self.J_ij_shape}")
        else:
            Jij = np.zeros(self.J_ij_shape)

        self.hi = hi
        self.Jij = Jij
        self._check_Jij_symmetry()

    def _check_Jij_symmetry(self):
        for i in range(self.seq_length):
            for j in range(i + 1, self.seq_length):
                if not np.allclose(self.Jij[i, j], self.Jij[j, i].T):
                    raise ValueError(
                        f"Jij[{i}, {j}] is not symmetric with Jij[{j}, {i}]"
                    )

    def set_random_params(self):
        hi = np.random.normal(size=self.hi.shape)
        Jij = np.random.normal(size=self.Jij.shape)

        for i in range(self.seq_length):
            Jij[i, i] = 0
            for j in range(i + 1, self.seq_length):
                Jij[i, j] = Jij[j, i].T

        self.set_params(hi, Jij)

    def sequences_to_allele_idx(self, sequences):
        return np.array(
            [[self.alphabet_map[c] for c in seq] for seq in sequences]
        ).astype(int)

    def calc_additive_energy(self, alleles_idx: np.ndarray, positions: list):
        energy = np.zeros(alleles_idx.shape[0])
        for i, pos in enumerate(positions):
            pos_alleles = alleles_idx[:, i]
            energy += self.hi[pos, pos_alleles]
        return energy

    def calc_pairwise_energy(
        self,
        alleles_idx: np.ndarray,
        position_idx_pairs: list,
        position_pairs: list,
    ):
        energy = np.zeros(alleles_idx.shape[0])
        for (i, j), (pos_i, pos_j) in zip(position_idx_pairs, position_pairs):
            pos_i_alleles = alleles_idx[:, i]
            pos_j_alleles = alleles_idx[:, j]
            energy += self.Jij[pos_i, pos_j, pos_i_alleles, pos_j_alleles]
        return energy

    def normalize_energy(self, energy):
        return energy - logsumexp(energy)

    def calc_energy_alleles_idx(self, alleles_idx: np.ndarray, positions: list):
        position_pairs = combinations(positions, 2)
        position_idx_pairs = combinations(range(len(positions)), 2)
        energy = self.calc_additive_energy(alleles_idx, positions)
        energy += self.calc_pairwise_energy(
            alleles_idx, position_idx_pairs, position_pairs
        )
        return energy

    def calc_energy(self, X: np.ndarray, positions: list = None):
        """Calculate energies of sequences under the Potts model.

        Parameters
        ----------
        X : np.ndarray
            Array of sequences. Shape (N,).
        positions : list, optional
            List of positions to consider in the calculation. If None, all
            positions are considered. Default is None.

        Returns
        -------
        energy : np.ndarray
            Energies of the sequences. Shape (N,).
        """
        if positions is None:
            positions = self.positions
        else:
            self._check_positions(positions)

        alleles_idx = self.sequences_to_allele_idx(X)
        if alleles_idx.shape[1] != self.seq_length:
            msg = "Number of positions in sequences should match model sequence length"
            raise ValueError(msg)

        # Calculate log probabilities
        energy = self.calc_energy_alleles_idx(alleles_idx, positions)
        return energy

    def _get_target_allele_idxs(self, positions: list):
        if not hasattr(self, "allele_idxs") or len(positions) != len(
            self.target_positions
        ):
            w = len(positions)
            allele_idx = range(self.n_alleles)
            allele_idxs = np.array([x for x in product(allele_idx, repeat=w)])
            self.allele_idxs = allele_idxs
        return self.allele_idxs

    def _get_target_energy(self, positions: list):
        if not hasattr(self, "target_energy") or np.all(
            positions != self.target_positions
        ):
            allele_idxs = self._get_target_allele_idxs(positions)
            self.target_energy = self.calc_energy_alleles_idx(
                allele_idxs, positions=positions
            )
            self.target_positions = positions
        return self.target_energy

    def calc_conditional_logp(
        self,
        positions: list,
        background: str,
    ):
        """
        Calculate the conditional log probabilities of every possible sequence
        at the specified positions given a background sequence.

        Parameters
        ----------
        positions : list
            List of positions to consider in the calculation.
        background : str
            Background sequence to condition on. Should have the same
            length as the model sequence length.

        Returns
        -------
        logp : np.ndarray
            Conditional log probabilities of every possible sequence at the
            specified positions.
        """
        self._check_positions(positions)
        if len(background) != self.seq_length:
            msg = "Length of the background sequence should match the model sequence length"
            raise ValueError(msg)

        # Compute contribution of target positions to log probabilities
        energy = self._get_target_energy(positions).copy()

        # Compute contribution of background positions to allelic effects
        background_positions = [i for i in self.positions if i not in positions]
        background_seq = "".join([background[p] for p in background_positions])
        alleles_idx = self.sequences_to_allele_idx([background_seq])[0]
        bc_Jij = self.Jij[:, background_positions, :, alleles_idx].sum(0)

        # Add allelic effects of background to log probabilities
        allele_idxs = self._get_target_allele_idxs(positions)
        for i in self.positions:
            if i in positions:
                energy += bc_Jij[i, allele_idxs[:, positions.index(i)]]

        # Normalize log probabilities
        logp = self.normalize_energy(energy)

        return logp

    def calc_marginal_logp(
        self,
        positions: list,
        backgrounds: np.ndarray,
        backgrounds_logp: np.ndarray = None,
    ):
        """
        Calculate the marginal log probabilities of every possible sequence at
        the specified positions, averaged over background sequences.

        Parameters
        ----------
        positions : list
            List of positions to consider in the calculation.
        backgrounds : np.ndarray
            Array of background sequences to marginalize over. Shape (N,).
        backgrounds_logp : np.ndarray, optional
            Log probabilities of the background sequences. Shape (N,).
            If None, uniform distribution is assumed. Default is None.

        Returns
        -------
        logp : np.ndarray
            Marginal log probabilities of every possible sequence at the
            specified positions.
        """

        n_bcs = backgrounds.shape[0]
        if backgrounds_logp is None:
            backgrounds_logp = np.full(n_bcs, -np.log(n_bcs))

        if n_bcs != backgrounds_logp.shape[0]:
            msg = "Number of sequences should match the number of weights"
            msg += f" ({n_bcs},{backgrounds_logp.shape[0]})"
            raise ValueError(msg)

        # Make sure logp is normalized
        backgrounds_logp = backgrounds_logp - logsumexp(backgrounds_logp)

        # Marginalize conditional log probabilities across backgrounds
        logp = -np.inf
        for bc_logp, bc in tqdm(
            zip(backgrounds_logp, backgrounds), total=n_bcs
        ):
            conditional_logp = self.calc_conditional_logp(positions, bc)
            logp = np.logaddexp(logp, conditional_logp + bc_logp)

        return logp

    def calc_baseline(
        self,
        positions: list,
        backgrounds: np.ndarray,
        backgrounds_logp: np.ndarray = None,
    ):
        """
        Calculate the target, marginal and baseline probability distributions
        at the target positions across the provided backgrounds approximating
        the full-length sequence distribution.

        Parameters
        ----------
        positions : list
            List of positions to consider in the calculation.
        backgrounds : np.ndarray
            Array of background sequences to marginalize over. Shape (N,).
        backgrounds_logp : np.ndarray, optional
            Log probabilities of the background sequences. Shape (N,).
            If None, uniform distribution is assumed. Default is None.

        Returns
        -------
        results : pd.DataFrame
            DataFrame with target_logp, marginal_logp, and baseline_logp
            indexed by sequences.
        """
        n_positions = len(positions)
        seqs = np.array(
            ["".join(x) for x in product(self.alphabet, repeat=n_positions)]
        )

        target_energy = self._get_target_energy(positions)
        marginal_logp = self.calc_marginal_logp(
            positions, backgrounds, backgrounds_logp
        )
        target_background_energy = self.normalize_energy(
            marginal_logp - target_energy
        )

        # Calculate the high-order baseline energy
        lambdas = np.zeros(n_positions + 1)
        lambdas[3:] = 1.0
        P_ho = ProjectionOperator(self.n_alleles, n_positions, lambdas=lambdas)
        baseline_energy_ho = P_ho @ marginal_logp
        baseline_energy_ho = self.normalize_energy(baseline_energy_ho)

        results = pd.DataFrame(
            {
                "target_energy": target_energy,
                "target_background_energy": target_background_energy,
                "baseline_energy_high_order": baseline_energy_ho,
                "marginal_logp": marginal_logp,
            },
            index=seqs,
        )
        return results
