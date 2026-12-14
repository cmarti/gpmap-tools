import numpy as np

from gpmap.linop import VUProjectionWeightedSumOperator
from gpmap.profiling.cprofile import profile_to_file


def main():
    # Edit these values directly for your profiling runs.
    n_alleles = 4
    seq_length = 7
    n_repeats = 1
    seed = 1
    profile_path = "profiles/vu_projection_weighted_sum.prof"

    rng = np.random.default_rng(seed)
    n = n_alleles**seq_length
    lambdas = np.exp(rng.normal(size=2**seq_length))
    op = VUProjectionWeightedSumOperator(
        n_alleles=n_alleles, seq_length=seq_length, lambdas=lambdas
    )
    v0 = rng.normal(size=n)

    def workload():
        v = v0
        for _ in range(n_repeats):
            v = op @ v
        return v

    result, prof_path = profile_to_file(
        workload,
        profile_path=profile_path,
        print_stats=True,
        sort_by="cumtime",
        top_n=40,
    )

    print(f"Saved profile to: {prof_path}")
    print(f"Output norm: {np.linalg.norm(result):.6f}")
    print(f"SnakeViz: snakeviz {prof_path}")


if __name__ == "__main__":
    main()
