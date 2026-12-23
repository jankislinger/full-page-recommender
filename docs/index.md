# Full Page Recommender

The Full Page Recommender (FPR) delivers personalized pages with collections
of items instead of a single list. Relevant collections appear at the top,
using soft de-duplication to showcase the catalog and encourage users to
explore beyond their typical interests. FPR is described in
[_"Full-Page Recommender: A Modular Framework for Multi-Carousel
Recommendations"_](https://dl.acm.org/doi/10.1145/3705328.3748753) (ACM RecSys '25).

## Installation

=== "uv"

    ```shell
    uv add git+https://github.com/jankislinger/full-page-recommender.git
    ```

=== "Poetry"

    ```shell
    poetry add git+https://github.com/jankislinger/full-page-recommender.git
    ```

=== "pip"

    ```shell
    pip install git+https://github.com/jankislinger/full-page-recommender.git
    ```

## Quickstart

```python
from full_page_recommender import PyCollection, recommend

collections = [
    PyCollection(scores=[0.5, 0.1], items=[1, 4]),
    PyCollection(scores=[0.3, 0.2], items=[0, 2], is_sorted=True),
]
page = recommend(collections, position_mask=[0.8, 0.2], num_rows=1)
print(page)
```
