import cProfile
import pstats
from contextlib import contextmanager
from pathlib import Path


def profile_to_file(
    func,
    *args,
    profile_path="profile.prof",
    print_stats=False,
    sort_by="cumtime",
    top_n=30,
    strip_dirs=True,
    **kwargs,
):
    """
    Run ``func(*args, **kwargs)`` under cProfile and write stats to disk.

    The generated ``.prof`` file can be visualized with:
    ``snakeviz <profile_path>``.
    """
    profiler = cProfile.Profile()
    result = profiler.runcall(func, *args, **kwargs)

    output_path = Path(profile_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profiler.dump_stats(str(output_path))

    if print_stats:
        stats = pstats.Stats(profiler)
        if strip_dirs:
            stats = stats.strip_dirs()
        stats.sort_stats(sort_by).print_stats(top_n)

    return result, output_path


@contextmanager
def profile_block(
    profile_path="profile.prof",
    print_stats=False,
    sort_by="cumtime",
    top_n=30,
    strip_dirs=True,
):
    """
    Profile a code block and write cProfile stats to ``profile_path``.

    Example:
        with profile_block("runs/my_block.prof"):
            expensive_function()
    """
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        yield profiler
    finally:
        profiler.disable()
        output_path = Path(profile_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        profiler.dump_stats(str(output_path))

        if print_stats:
            stats = pstats.Stats(profiler)
            if strip_dirs:
                stats = stats.strip_dirs()
            stats.sort_stats(sort_by).print_stats(top_n)
