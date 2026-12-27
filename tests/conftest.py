import polars as pl
import pytest

from credit_stability import prepare

from .fake_data import write_all


@pytest.fixture(scope="session")
def table(tmp_path_factory) -> pl.DataFrame:
    folder = tmp_path_factory.mktemp("raw")
    write_all(folder, loans_per_year=600)
    return prepare.build(folder, log=lambda _: None)
