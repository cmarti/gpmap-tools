import unittest
from itertools import product

import numpy as np

from scipy.special import logsumexp
from gpmap.linop import ProjectionOperator
from gpmap.potts import PottsModel


class PottsModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.l = 4
        self.alphabet = list("ACGT")
        self.alpha = len(self.alphabet)

        self.hi = np.zeros((self.l, self.alpha))
        self.Jij = np.zeros((self.l, self.l, self.alpha, self.alpha))
        self.Jij[0, 1, 0, 0] = 1
        self.Jij[1, 0, 0, 0] = 1

        self.model = PottsModel(
            seq_length=self.l,
            alphabet=self.alphabet,
            hi=self.hi.copy(),
            Jij=self.Jij.copy(),
        )
        self.seqs = ["AAAA", "ACGT", "TGCA", "CCCC"]
        self.alleles_idx = self.model.sequences_to_allele_idx(self.seqs)
        self.positions = self.model.positions
        self.genotypes = np.array(
            ["".join(x) for x in product(self.alphabet, repeat=self.l)]
        )

        lambdas = np.zeros(self.l)
        lambdas[2:] = 1.0
        self.W_ho = ProjectionOperator(self.alpha, self.l - 1, lambdas=lambdas)
        return super().setUp()

    def test_potts_model_initialization(self):
        assert self.model.seq_length == self.l
        assert self.model.alphabet == self.alphabet
        assert self.model.hi.shape == (self.l, self.alpha)
        assert self.model.Jij.shape == (self.l, self.l, self.alpha, self.alpha)
        assert self.model.n_alleles == self.alpha
        assert self.model.alphabet_map == {
            c: i for i, c in enumerate(self.alphabet)
        }
        assert self.model.positions == list(range(self.l))

    def test_calc_energy(self):
        energy = self.model.calc_energy(
            self.genotypes, positions=self.positions
        )
        idx = np.array([s[:2] == "AA" for s in self.genotypes])
        e1 = np.expand_dims(energy[idx], axis=1)
        e2 = np.expand_dims(energy[~idx], axis=0)
        assert np.unique(e1).shape[0] == 1
        assert np.allclose(e1 - e2, 1)

    def test_gauge_invariance(self):
        model = PottsModel(seq_length=2, alphabet=self.alphabet)
        energies1 = model.calc_energy(["AA"], positions=[0, 1])

        model.hi[0, 0] += 1
        model.Jij[0, 1, 0, :] -= 1
        model.Jij[1, 0, :, 0] -= 1
        energies2 = model.calc_energy(["AA"], positions=[0, 1])
        assert np.allclose(energies1, energies2)

        model.hi[1, 3] += 1
        model.Jij[0, 1, :, 3] -= 1
        model.Jij[1, 0, 3, :] -= 1
        energies2 = model.calc_energy(["AA"], positions=[0, 1])
        assert np.allclose(energies1, energies2)

    def test_fix_gauge_zero_sum_additive(self):
        hi = np.random.normal(size=(self.l, self.alpha))
        model = PottsModel(
            seq_length=self.l, alphabet=self.alphabet, hi=hi.copy()
        )
        energy1 = model.calc_energy(self.genotypes, positions=self.positions)
        energy1 -= logsumexp(energy1)

        model.hi = hi
        energy2 = model.calc_energy(self.genotypes, positions=self.positions)
        energy2 -= logsumexp(energy2)

        assert np.allclose(energy1, energy2)

    def test_fix_gauge_zero_sum_pairwise(self):
        hi = np.random.normal(size=(self.l, self.alpha))
        Jij = np.random.normal(size=(self.l, self.l, self.alpha, self.alpha))
        Jij += Jij.transpose(1, 0, 3, 2)
        model = PottsModel(
            seq_length=self.l,
            alphabet=self.alphabet,
            hi=hi.copy(),
            Jij=Jij.copy(),
        )
        energy1 = model.calc_energy(self.genotypes, positions=self.positions)
        energy1 -= logsumexp(energy1)

        model.hi = hi
        model.Jij = Jij
        energy2 = model.calc_energy(self.genotypes, positions=self.positions)
        energy2 -= logsumexp(energy2)

        assert np.allclose(energy1, energy2)

    def test_calc_conditional_logp_invalid_input(self):
        positions = [0, 1]
        background = "AAA"  # Invalid length
        try:
            self.model.calc_conditional_logp(
                positions=positions, background=background
            )
        except ValueError:
            pass

    def test_calc_conditional_logp_uniform(self):
        positions = [2, 3]
        background = "AAAA"
        logp = self.model.calc_conditional_logp(
            positions=positions, background=background
        )
        assert np.allclose(logp, -np.log(logp.shape[0]))
        assert np.allclose(np.exp(logp).sum(), 1)

    def test_calc_conditional_logp_uniform_between(self):
        positions = [0, 2]
        background = "CCCC"
        logp = self.model.calc_conditional_logp(
            positions=positions, background=background
        )
        e1 = np.expand_dims(logp[:4], axis=1)
        e2 = np.expand_dims(logp[4:], axis=0)
        assert np.allclose(e1 - e2, 0)
        assert np.allclose(np.exp(logp).sum(), 1)

    def test_calc_conditional_logp_uneven_between(self):
        positions = [0, 2]
        background = "AAAA"
        logp = self.model.calc_conditional_logp(
            positions=positions, background=background
        )
        e1 = np.expand_dims(logp[:4], axis=1)
        e2 = np.expand_dims(logp[4:], axis=0)
        assert np.allclose(e1 - e2, 1)
        assert np.allclose(np.exp(logp).sum(), 1)

    def test_calc_conditional_logp_uneven(self):
        positions = [0, 1]
        background = "AAAA"
        logp = self.model.calc_conditional_logp(
            positions=positions, background=background
        )
        assert np.allclose(logp[0] - logp[1:], 1)
        assert np.allclose(np.exp(logp).sum(), 1)

    def test_calc_conditional_logp_more_couplings_alleles(self):
        self.Jij[0, 1, 1, 2] = 2
        self.Jij[1, 0, 2, 1] = 2
        self.model.set_params(hi=self.hi, Jij=self.Jij)
        positions = [0, 1]
        background = "AAAA"
        logp = self.model.calc_conditional_logp(
            positions=positions, background=background
        )
        idx = np.full_like(logp, True, dtype=bool)
        idx[[0, 6]] = False
        assert np.allclose(logp[0] - logp[idx], 1)
        assert np.allclose(logp[6] - logp[idx], 2)
        assert np.allclose(np.exp(logp).sum(), 1)

    def test_calc_conditional_logp_more_couplings_sites(self):
        self.Jij[0, 2, 0, 0] = 1
        self.Jij[2, 0, 0, 0] = 1
        self.model.set_params(hi=self.hi, Jij=self.Jij)
        positions = [0, 1]
        background = "AAAA"
        logp = self.model.calc_conditional_logp(
            positions=positions, background=background
        )
        assert np.allclose(logp[0] - logp[1:4], 1)
        assert np.allclose(logp[0] - logp[4:], 2)
        assert np.allclose(np.exp(logp).sum(), 1)

    def test_calc_marginal_logp(self):
        positions = [0, 1]
        backgrounds = np.array(["AAAA", "GTAC", "CCCC"])
        logp = self.model.calc_marginal_logp(
            positions=positions, backgrounds=backgrounds
        )
        assert np.allclose(logp[0] - logp[1:], 1)

    def test_calc_marginal_logp_all_genotypes(self):
        full_energy = self.model.calc_energy(self.genotypes)
        full_logp = full_energy - logsumexp(full_energy)
        full_logp = full_logp.reshape([self.alpha] * self.l)
        expected_logp = logsumexp(full_logp, axis=(2, 3)).flatten()

        positions = [0, 1]
        logp = self.model.calc_marginal_logp(
            positions=positions, backgrounds=self.genotypes
        )
        assert np.allclose(logp, expected_logp)

    def test_calc_marginal_logp_all_genotypes_random(self):
        # self.model.set_random_params()
        self.Jij[0, 2, 0, 0] = 1
        self.Jij[2, 0, 0, 0] = 1
        self.model.set_params(hi=self.hi, Jij=self.Jij)
        print(self.model.hi)
        self.model.fix_gauge()
        print(self.model.hi)
        full_energy = self.model.calc_energy(self.genotypes)
        full_logp = full_energy - logsumexp(full_energy)
        full_logp = full_logp.reshape([self.alpha] * self.l)
        expected_logp = logsumexp(full_logp, axis=(2, 3)).flatten()
        print(np.exp(expected_logp).sum())
        print(expected_logp)

        positions = [0, 1]
        logp = self.model.calc_marginal_logp(
            positions=positions, backgrounds=self.genotypes
        )
        print(np.exp(logp).sum())
        print(logp)
        print(logp - expected_logp)
        assert np.allclose(logp, expected_logp)

    def test_calc_marginal_logp_no_higher_order(self):
        self.model.Jij[0, 2, 0, 0] = 1
        self.model.Jij[2, 0, 0, 0] = 1
        positions = [1, 2, 3]
        logp = self.model.calc_marginal_logp(
            positions=positions, backgrounds=self.genotypes
        )
        ho_comp = np.dot(logp, self.W_ho @ logp)
        print(ho_comp)
        assert np.allclose(ho_comp, 0)


if __name__ == "__main__":
    import sys

    sys.argv = ["", "PottsModelTests"]
    unittest.main()
