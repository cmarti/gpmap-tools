# gpmap-tools: tools for inference and visualization of complex genotype-phenotype maps

gpmap-tools is a Python library containing a suite of tools for inference and visualization of large and complex genotype-phenotype maps for genotypic spaces containing up to several million genotypes.

gpmap-tools is developed using Python 3.8 and tested on Python 3.8 through 3.11.
It is distributed under the MIT License.
See [Read the Docs](https://gpmap-tools.readthedocs.io) for tutorials, examples and the API reference.

Please do not hesitate to contact us with any questions or suggestions for improvements.

- For technical assistance or to report bugs, please contact Carlos Martí-Gómez (<martigo@cshl.edu>)
- For more general correspondence, please contact David M. McCandlish (<mccandlish@cshl.edu>)


## Installation

### Create a new environment and activate it

The library has only been tested with specific versions of the dependent libraries, so we recommend the same to be used to avoid potential incompatibilities.

```
conda create -n gpmap python=3.8
conda activate gpmap
```

### Install from PyPI

```
pip install gpmap-tools
```

## Development

- [Development, testing and documentation](CONTRIBUTING.md)
- [Release instructions](RELEASE.md)
- [Changelog](CHANGELOG.md)

## References
- Martí-Gómez, C.; Zhou, J.; Chen W.; Kinney J. B.; Mccandlish, D. M. Inference and visualization of complex genotype-phenotype maps. Molecular Biology and Evolution (2026). [doi](https://academic.oup.com/mbe/article/43/2/msag023/8456298)
- Martí-Gómez, C and McCandlish, DM. Inference of fitness landscapes with heterogenous patterns of epistasis across sites (2026). [doi](https://www.biorxiv.org/content/10.64898/2026.06.25.734428v1).
- Zhou, J.; McCandlish D. M.; Minimum epistasis interpolation for sequence-function relationships. Nat. Comm. (2020) [doi](https://www.nature.com/articles/s41467-020-15512-5)
- Zhou, J.; Wong, M. S.; Chen, W.; Krainer, A. R.; Kinney J. B.; Mccandlish, D. M. Higher-Order Epistasis and Phenotypic Prediction. PNAS (2022). [doi](https://doi.org/10.1073/pnas.2204233119).
- Chen WC, Zhou J, Sheltzer JM, Kinney JB, McCandlish DM. Field theoretic density estimation for biological sequence space with applications to 5' splice site diversity and aneuploidy in cancer. PNAS (2021). [doi](https://www.pnas.org/doi/10.1073/pnas.2025782118)
- Mccandlish, D. M. Visualizing fitness landscapes. Evolution (2011). [doi](https://doi.org/10.1111/j.1558-5646.2011.01236.x)

