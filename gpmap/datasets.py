#!/usr/bin/env python
from importlib.metadata import version
from os import environ
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
from platformdirs import user_data_dir

import gpmap.plot.mpl as plot
from gpmap.inference import SeqDEFT, VCregression
from gpmap.randwalk import WMWalk
from gpmap.settings import local_data_dir
from gpmap.space import SequenceSpace
from gpmap.utils import (
    check_error,
    read_dataframe,
    read_edges,
    write_dataframe,
    write_edges,
)

# The release tag is the package version. Unchanged files share a cache.
_REGISTRY = pooch.create(
    path=pooch.os_cache("gpmap-tools"),
    base_url=(
        "https://raw.githubusercontent.com/cmarti/gpmap-tools/"
        f"{version('gpmap-tools')}/datasets/"
    ),
)
_REGISTRY.load_registry(
    Path(__file__).parent / "data" / "datasets_registry.txt"
)
_COMPONENTS = {
    "raw_data": ("raw", "", ".pq"),
    "data": ("data", "", ".pq"),
    "landscape": ("landscapes", "", ".pq"),
    "nodes": ("visualizations", ".nodes", ".pq"),
    "edges": ("visualizations", ".edges", ".npz"),
    "relaxation_times": ("visualizations", ".relaxation_times", ".pq"),
}
_BUILTINS = {
    Path(key).stem
    for key in _REGISTRY.registry
    if key.startswith("landscapes/")
}


def _user_dir():
    default = Path(user_data_dir("gpmap-tools")) / "datasets"
    return Path(environ.get("GPMAP_USER_DATA_DIR", default)).expanduser()


def _fetch(key):
    # Treat a checkout or shared data directory as read-only, including on a miss.
    directory = local_data_dir()
    if directory is not None:
        path = directory / key
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing local dataset file: {path} (check GPMAP_DATA_DIR)"
            )
        return str(path)
    return _REGISTRY.fetch(key)


def download_datasets(names=None):
    """Cache all available components of one or more built-in datasets.

    Parameters
    ----------
    names : str or iterable of str, optional
        Dataset name or names. Omit to download all registered files.

    Returns
    -------
    list of str
        Local paths of the requested files.
    """
    if names is None:
        keys = _REGISTRY.registry
    else:
        names = {names} if isinstance(names, str) else set(names)
        unknown = names - _BUILTINS
        if unknown:
            raise ValueError(f"Unknown built-in datasets: {sorted(unknown)}")
        keys = [
            key
            for key in _REGISTRY.registry
            if any(Path(key).name.startswith(name + ".") for name in names)
        ]
    return [_fetch(key) for key in keys]


def list_available_datasets():
    """List built-in and locally saved datasets without downloading files."""
    root = _user_dir()
    local = {p.parent.name for p in root.glob("*/*.pq")}
    local.update(p.parent.name for p in root.glob("*/edges.npz"))
    return sorted(_BUILTINS | local)


class DataSet:
    """
    DataSet object for managing and manipulating various components
    related to a specific dataset. This includes the original data,
    reconstructed landscape, and visualization coordinates.

    Parameters
    ----------
    dataset_name : str
        The name of the dataset to load from the built-in list. If `data`
        or `landscape` are provided, this will be the name assigned to
        the new dataset.

    data : pd.DataFrame, shape (n_obs, n_features), optional
        A DataFrame containing the experimental data with genotypes
        as the index.

    landscape : pd.DataFrame, shape (n_genotypes, 1), optional
        A DataFrame containing the complete combinatorial landscape
        used to build the remaining components of the dataset.
    """

    def __init__(self, dataset_name, data=None, landscape=None):
        self.name = dataset_name

        if data is None and landscape is None:
            datasets = list_available_datasets()
            check_error(
                dataset_name in datasets,
                msg=f"Dataset not available: check {datasets}",
            )
        else:
            if landscape is not None:
                self._landscape = landscape
            if data is not None:
                self._data = data

        self.Ns = None

    def rename(self, dataset_name):
        self.name = dataset_name

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, dataset_name):
        if (
            not dataset_name
            or dataset_name in (".", "..")
            or Path(dataset_name).name != dataset_name
            or "\\" in dataset_name
        ):
            raise ValueError("Dataset name must be a single path component")
        self._name = dataset_name

    def _load(self, component):
        attr = "_" + component
        if not hasattr(self, attr):
            folder, suffix, ext = _COMPONENTS[component]
            if self.name in _BUILTINS:
                key = f"{folder}/{self.name}{suffix}{ext}"
                if key not in _REGISTRY.registry:
                    raise ValueError(
                        f"{component} for dataset {self.name} not found"
                    )
                path = _fetch(key)
            else:
                path = _user_dir() / self.name / (component + ext)
                if not path.is_file():
                    raise ValueError(
                        f"{component} for dataset {self.name} not found"
                    )
            reader = read_edges if component == "edges" else read_dataframe
            setattr(self, attr, reader(str(path)))
        return getattr(self, attr)

    @property
    def landscape(self):
        return self._load("landscape")

    @property
    def raw_data(self):
        return self._load("raw_data")

    @property
    def data(self):
        return self._load("data")

    @property
    def nodes(self):
        return self._load("nodes")

    @property
    def edges(self):
        return self._load("edges")

    @property
    def relaxation_times(self):
        return self._load("relaxation_times")

    def to_sequence_space(self):
        """
        Generate a SequenceSpace object from the dataset's landscape.

        This method constructs a SequenceSpace object using the genotypes
        and their corresponding values from the dataset's landscape.

        Returns
        -------
        SequenceSpace
            A SequenceSpace object representing the dataset's landscape.
        """
        space = SequenceSpace(
            X=self.landscape.index.values, y=self.landscape.iloc[:, 0].values
        )
        return space

    def calc_visualization(
        self,
        Ns=None,
        mean_function=None,
        mean_function_perc=None,
        n_components=20,
    ):
        """
        Calculates the state coordinates to use for visualization
        of the provided discrete space under a given time-reversible
        random walk. The coordinates consist of the right eigenvectors
        of the associated rate matrix `Q`, re-scaled by the corresponding
        quantity so that the embedding is in units of square root of
        time.

        Parameters
        ----------
        Ns : float, optional
            Scaled effective population size to use in the underlying
            evolutionary model. If not provided, it will be derived
            from `mean_function` or `mean_function_perc`.

        mean_function : float, optional
            Mean function at stationarity to derive the associated Ns.
            Either this or `mean_function_perc` must be provided if
            `Ns` is not specified.

        mean_function_perc : float, optional
            Percentile that the mean function at stationarity takes within
            the distribution of function values along sequence space. For
            example, if `mean_function_perc=98`, then the mean function at
            stationarity is set to be at the 98th percentile across all
            the function values. Either this or `mean_function` must be
            provided if `Ns` is not specified.

        n_components : int, default=10
            Number of eigenvectors or Diffusion axes to calculate.
        """
        space = self.to_sequence_space()
        rw = WMWalk(space)
        rw.calc_visualization(
            n_components=n_components,
            Ns=Ns,
            mean_function=mean_function,
            mean_function_perc=mean_function_perc,
        )
        self._nodes = rw.nodes_df
        self._edges = space.get_edges_df()
        self._relaxation_times = rw.decay_rates_df

    def infer_landscape(
        self, P=2, vc_cross_validation=False, vc_cv_loss_function="logL"
    ):
        if "X" in self.data.columns:
            X = self.data.X.values
            model = SeqDEFT(P=P, genotypes=X)
            model.fit(X=X)
            pred = model.predict()
            X, y = pred.index.values, np.log(pred.Q_star.values)
            self.Ns = 1

        elif "y" in self.data.columns:
            X = self.data.index.values
            y = self.data["y"].values
            y_var = (
                self.data["y_var"].values
                if "y_var" in self.data.columns
                else None
            )
            model = VCregression(
                genotypes=X,
                cross_validation=vc_cross_validation,
                cv_loss_function=vc_cv_loss_function,
            )
            model.fit(X=X, y=y, y_var=y_var)
            pred = model.predict()
            X, y = pred.index.values, pred.f.values

        else:
            msg = "Model could not be selected for the provided data table. "
            msg += "Make sure to include a at least column `X` or `y`"
            raise ValueError(msg)

        self._landscape = pd.DataFrame({"y": y}, index=X)

    def build(self):
        """
        Build the dataset by inferring the landscape, calculating visualization,
        and saving the results.

        This method performs the following steps:
        1. Checks if the `landscape` attribute exists. If not, it infers the landscape.
        2. Computes a mean function based on the mean and maximum values of the
           `y` attribute in the landscape.
        3. Calculates visualization data using the specified number of samples (`Ns`)
           and the computed mean function.
        4. Saves the processed data.

        Notes
        -----
        The method assumes that the `landscape` attribute is a dictionary-like object
        with a key `"y"` containing numerical data.

        Raises
        ------
        AttributeError
            If the `landscape` attribute is not properly initialized.
        """
        if not hasattr(self, "_landscape"):
            self.infer_landscape()
        meanv, maxv = self.landscape["y"].mean(), self.landscape["y"].max()
        mean_function = meanv + 0.8 * (maxv - meanv)
        self.calc_visualization(Ns=self.Ns, mean_function=mean_function)
        self.save()

    def save(self, fdir=None):
        """Save loaded components in user storage or export them to ``fdir``.

        Default saves can be reopened by name. To save a modified built-in
        dataset, rename it first or provide an explicit export directory.
        """
        if fdir is None and self.name in _BUILTINS:
            raise ValueError("Rename the built-in dataset or specify fdir")
        target = _user_dir() / self.name if fdir is None else Path(fdir)
        target.mkdir(parents=True, exist_ok=True)
        prefix = "" if fdir is None else self.name + "."
        for component, (_, _, ext) in _COMPONENTS.items():
            value = getattr(self, "_" + component, None)
            if value is not None:
                path = target / (prefix + component + ext)
                writer = (
                    write_edges if component == "edges" else write_dataframe
                )
                writer(value, str(path))

    def plot(self):
        """
        Makes a two panel figure with the relaxation times associated to
        the computed Diffusion axes and a low dimensional representation
        of the complete genotype-phenotype map from this ``DataSet``.
        """
        fig, subplots = plt.subplots(1, 2, figsize=(8, 3.5))
        axes = subplots[0]
        plot.plot_relaxation_times(self.relaxation_times, axes)
        axes.set_ylim(0, None)

        axes = subplots[1]
        plot.plot_visualization(axes, self.nodes, edges_df=self.edges)
        fig.tight_layout()
