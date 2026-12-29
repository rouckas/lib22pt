from types import SimpleNamespace

import numpy as np
import pytest

from lib22pt.rate import MultiRate


@pytest.mark.parametrize("normalized, normalize, scale", [
    (False, False, 1),
    (False, True, 1),
    (True, False, 1),
    (True, True, 0.5),
])
def test_save_data_fit_excel(tmp_path, normalized, normalize, scale):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")

    rates = MultiRate([])
    rates.rates = [
        SimpleNamespace(fname=name, time=np.array([0.1]), ionname=["A"],
                        data_mean=np.array([[10.]]), data_std=np.array([[2.]]))
        for name in ("first.dat", "second.dat")
    ]
    rates.normalized = normalized
    rates.norms = [1, 2]

    output = tmp_path / "rates.xlsx"
    rates.save_data_fit_excel(output, normalize=normalize)
    data = pd.read_excel(output, sheet_name="data")

    assert data["rate"].tolist() == ["first.dat", "second.dat"]
    assert data["A"].tolist() == [10, 10*scale]
    assert data["A_err"].tolist() == [2, 2*scale]
    assert ("norm" in data) == normalized
    if normalized:
        assert data["norm"].tolist() == [1, 0.5]
