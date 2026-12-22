# Needed for maturin to expose Rust module properly
from .full_page_recommender import *
from .models import RecommendedPage, RecommendedRow

__doc__ = full_page_recommender.__doc__
if hasattr(full_page_recommender, "__all__"):
    __all__ = [*full_page_recommender.__all__, "RecommendedPage", "RecommendedRow"]

# Doctest skips functions from the compiled submodule unless they are listed here
__test__ = {"recommend": recommend}
