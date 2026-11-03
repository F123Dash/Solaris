import numpy as np
import pandas as pd
import xarray as xr

from data_io.goes import flare_list


def test_flare_list_imputes_missing_ends(tmp_path):
    t = pd.Timestamp("2025-01-01")
    rows = [
        (1, "EVENT_START", 0, ""),
        (1, "EVENT_PEAK", 10, "C2.0"),
        (2, "EVENT_START", 30, ""),
        (2, "EVENT_PEAK", 40, "M1.5"),
        (2, "EVENT_END", 55, ""),
        (3, "EVENT_START", 300, ""),
        (3, "EVENT_PEAK", 305, "B5.0"),
    ]
    ids, status, minutes, classes = zip(*rows, strict=True)
    path = tmp_path / "flsum.nc"
    xr.Dataset(
        {
            "flare_id": ("time", np.array(ids, dtype=float)),
            "status": ("time", np.array(status, dtype=object)),
            "xrsb_flux": ("time", np.ones(len(rows), dtype="float32")),
            "background_flux": ("time", np.ones(len(rows), dtype="float32")),
            "flare_class": ("time", np.array(classes, dtype=object)),
        },
        coords={"time": [t + pd.Timedelta(m, "min") for m in minutes]},
    ).to_netcdf(path, engine="h5netcdf")

    flares = flare_list(path, "g18").set_index("flare_id")

    assert flares.end.tolist() == [t + pd.Timedelta(m, "min") for m in (30, 55, 365)]
    assert flares.end_imputed.tolist() == [True, False, True]
    assert flares.goes_class.tolist() == ["C2.0", "M1.5", "B5.0"]


def test_flux_to_class_and_swpc_parser():
    from data_io.goes import flux_to_class, swpc_long

    assert flux_to_class(3.24e-6) == "C3.2" and flux_to_class(1.2e-4) == "X1.2" and flux_to_class(5e-9) == "A0.5"
    records = [
        {"time_tag": "2026-12-06T09:20:00Z", "flux": 2e-6, "energy": "0.1-0.8nm"},
        {"time_tag": "2026-12-06T09:19:00Z", "flux": 1e-6, "energy": "0.1-0.8nm"},
        {"time_tag": "2026-12-06T09:19:00Z", "flux": 5e-8, "energy": "0.05-0.4nm"},
        {"time_tag": "bad", "flux": 1e-6, "energy": "0.1-0.8nm"},
        {"time_tag": "2026-12-06T09:21:00Z", "flux": -1, "energy": "0.1-0.8nm"},
        "junk",
    ]
    out = swpc_long(records)
    assert out.tolist() == [1e-6, 2e-6] and str(out.index[0]) == "2026-12-06 09:19:00"
    assert swpc_long([]).empty
