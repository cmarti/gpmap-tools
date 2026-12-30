=====================================================================================
gpmap-tools: tools for inference and visualization of complex genotype-phenotype maps
=====================================================================================

``gpmap-tools`` was created to integrate and standardize methods developed in the
`McCandlish Lab <https://www.cshl.edu/research/faculty-staff/david-mccandlish/#research>`_
for the inference, analysis, and visualization of complex genotype-phenotype maps
comprising millions of genotypes.

``gpmap-tools`` is developed using Python 3.8 and tested on Python 3.8 through 3.11.

The figure below shows a low-dimensional representation of a
12-nucleotide genotype-phenotype map comprising 16 million genotypes. Fitness
depends on the four-amino-acid sequence encoded by each genotype under the
standard genetic code. The visualization illustrates how the functional
sequences are accessible to one another under a given evolutionary model and
highlights the long, winding mutational paths required to evolve sequences that
differ at only a few amino-acid positions.

.. image:: figures/visualization.png
   :width: 80%

Inference
=========

``gpmap-tools`` implements a suite of Gaussian process models for the
inference and analysis of complete genotype-phenotype maps.

- `Juannan Zhou and David M. McCandlish. Minimum epistasis interpolation for sequence-function relationships (2020) <https://www.nature.com/articles/s41467-020-15512-5>`_
- `Juannan Zhou, Mandy S. Wong, Wei-Chia Chen, Adrian R. Krainer, Justin B. Kinney, David M. McCandlish. Higher order epistasis and phenotypic prediction (2022) <https://pubmed.ncbi.nlm.nih.gov/36129941/>`_
- `Wei-Chia Chen, Juannan Zhou, Jason M. Sheltzer, Justin B. Kinney, David M. McCandlish. Field theoretic density estimation for biological sequence space with applications to 5' splice site diversity and aneuploidy in cancer (2021) <https://pubmed.ncbi.nlm.nih.gov/34599093/>`_
- `Carlos Martí-Gómez and David M. McCandlish. Inference of fitness landscapes with heterogeneous patterns of epistasis across sites (2026) <https://www.biorxiv.org/content/10.64898/2026.06.25.734428v1>`_

These models are implemented in a unified framework inspired by the classical
machine-learning library `scikit-learn <https://scikit-learn.org/>`_. They are
defined as classes with the common methods ``fit`` and ``predict`` for inferring
hyperparameters and making phenotypic predictions, respectively. Among other
things, ``gpmap-tools`` allows users to:

- Estimate the magnitude of genetic interactions of different orders from experimental measurements.
- Infer complete combinatorial genotype-phenotype maps containing millions of sequences from experimental measurements and observations of natural sequences.
- Predict the phenotypes of unobserved genotypes with associated uncertainty.
- Estimate the effects of mutations in specific and possibly unobserved genetic backgrounds with associated uncertainty.
- Compute the variance explained by interactions of different orders involving combinations of sites in a complete genotype-phenotype map.

Visualization
=============

``gpmap-tools`` also provides an accessible implementation of a previously
described, powerful method for visualizing complex genotype-phenotype maps.

- `David M. McCandlish. Visualizing fitness landscapes (2011) <https://pubmed.ncbi.nlm.nih.gov/21644947/>`_

More specifically, ``gpmap-tools`` allows users to:

- Compute the coordinates of the low-dimensional representation of a genotype-phenotype map.
- Read and write intermediate files in the compact, efficient ``parquet`` and ``npz`` formats.
- Plot low-dimensional representations efficiently using different backends that offer varying levels of speed and flexibility. For example, with `datashader <https://datashader.org>`_, we can efficiently render genotype-phenotype maps containing millions of genotypes.
- Identify the sequence features that characterize different regions of the genotype-phenotype map with additional plotting functionalities.

History and applications
========================

We initially designed ``gpmap-tools`` as an internal library to help new lab
members and students analyze high-throughput combinatorial datasets without
requiring advanced expertise in the original code. Since then, we have used it
in several collaborative studies to address a broad range of biological
questions about the structure of high-dimensional genotype-phenotype maps:

- How do mutations in the hydrophobic core of GFP interact, and how can they be leveraged to design proteins with new functionality?
    
    `Jonathan Yaacov Weinstein, Carlos Martí-Gómez, Rosalie Lipsh-Sokolik, Shlomo Yakir Hoch, Demian Liebermann, Reinat Nevo, Haim Weissman, Ekaterina Petrovich-Kopitman, David Margulies, Dmitry Ivankov, David M. McCandlish & Sarel J. Fleishman. Designed active-site library reveals thousands of functional GFP variants (2023) <https://www.nature.com/articles/s41467-023-38099-z>`_
    
- How can functional orthogonality arise in pairs of interacting proteins?
    
    `Ziv Avizemer, Carlos Martí‐Gómez, Shlomo Yakir Hoch, David M. McCandlish, Sarel J. Fleishman. Evolutionary paths that link orthogonal pairs of binding proteins (2025) <https://pubmed.ncbi.nlm.nih.gov/40215973/>`_

- How does the structure of the genetic code influence the navigability of complex protein genotype-phenotype maps?

    `Hana Rozhoňová, Carlos Martí-Gómez, David M McCandlish, Joshua L Payne. Robust genetic codes enhance protein evolvability (2024) <https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3002594>`_

``gpmap-tools`` is now available to the broader scientific community and provides
access to advanced computational techniques in just a few lines of Python code,
while continuing to extend its core functionality. See the documentation and
the published manuscript in *Molecular Biology and Evolution* for more details.

Citation
========

- `Carlos Martí-Gómez, Juannan Zhou, Wei-Chia Chen, Arlin Stoltzfus, Justin B. Kinney, David M. McCandlish. Inference and visualization of complex genotype-phenotype maps (2026) <https://pubmed.ncbi.nlm.nih.gov/41631708/>`_

YouTube Talks
=============

We presented some of this work in a 25-minute talk for the `Variant Effects
Seminar Series <https://www.varianteffect.org/seminar-series>`_. The talk is
available on the series' YouTube channel
`here <https://www.youtube.com/watch?v=glQ0jllgdfY>`__.

.. youtube:: glQ0jllgdfY

We also presented this work at the Broad Institute's `Models, Inference and
Algorithms (MIA) <https://www.broadinstitute.org/talks/fall-2026/mia>`_ seminar
series. The talk is available on YouTube
`here <https://www.youtube.com/watch?v=qsKn0fErNi0>`__.

.. youtube:: qsKn0fErNi0


.. toctree::
    :maxdepth: 2
    :caption: Table of Contents

    installation
    usage/getting_started.ipynb
    inference
    usage/summary_statistics.ipynb
    visualization
    evolution
    usage/datasets.ipynb
    api
