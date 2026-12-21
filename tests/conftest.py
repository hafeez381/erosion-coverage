import os

import pytest


def pytest_collection_modifyitems(items):
    if os.environ.get("EC_ALLOW_LM") == "1":
        return
    skip = pytest.mark.skip(reason="loads a language model; set EC_ALLOW_LM=1 on a GPU machine")
    for it in items:
        if "lm" in it.keywords:
            it.add_marker(skip)
