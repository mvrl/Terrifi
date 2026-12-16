"""TerriFi's build steps on the small synthetic field: regions, the ground layer, the climate
layer, and the model assembled from them, then loaded."""

import argparse

import numpy as np
import pytest
import torch

import terrifi.fit.climate as climate_module
import terrifi.fit.ground as ground_module
from terrifi.fit import steps
from terrifi.fit.regions import regions_of
from terrifi.fit.train import landtypes_report, save_field
from terrifi.model import load_file

pd = pytest.importorskip("pandas")  # the `fit` extra

SOUTH, NORTH, WEST, EAST = 35.0, 36.0, -100.0, -98.5


def test_regions_are_order_6_cells_holding_most_of_each_territory(field):
    regions = regions_of(field, order=6)
    assert regions.shape == (field.territories(),)
    assert int(regions.min()) == 0 and len(torch.unique(regions)) == int(regions.max()) + 1


def photo_files(tmp_path, count=3000, seed=0):
    rng = np.random.default_rng(seed)
    lat, lon = rng.uniform(SOUTH, NORTH, count), rng.uniform(WEST, EAST, count)
    pd.DataFrame({"id": np.arange(count), "latitude": lat, "longitude": lon}).to_parquet(
        tmp_path / "manifest.parquet")
    pd.DataFrame({"IMG_ID": np.arange(count), "AUTHOR": rng.integers(0, 300, count).astype(str),
                  "S3_Label": rng.choice([0, 1, 2], count)}).to_csv(tmp_path / "meta.csv")
    embeddings = np.sin(np.outer(lat, np.arange(1, 9))) + np.cos(np.outer(lon, np.arange(1, 9)))
    np.save(tmp_path / "clip.npy", embeddings.astype(np.float16))
    np.save(tmp_path / "usable.npy", np.ones(count, bool))


def chelsa_files(tmp_path, count=4000, seed=1):
    rng = np.random.default_rng(seed)
    folder = tmp_path / "chelsa"
    folder.mkdir()
    latlon = np.column_stack([rng.uniform(SOUTH, NORTH, count), rng.uniform(WEST, EAST, count)])
    np.save(folder / "point_to_coord.npy", latlon.astype(np.float32))
    for month in range(1, 13):
        values = np.sin(latlon[:, :1].T * np.arange(1, 12)[:, None] + month) + 3 + latlon[:, 1] / 100
        np.save(folder / f"{month:02d}_monthly_float16_land_only.npy", values.astype(np.float16))
    return folder


def test_the_steps_build_a_model_that_loads(field, tmp_path, monkeypatch):
    monkeypatch.setattr(ground_module, "EPOCHS", 2)
    monkeypatch.setattr(ground_module, "HELD_OUT_UPLOADERS", 0.2)
    monkeypatch.setattr(climate_module, "STEPS", 20)
    monkeypatch.setattr(climate_module, "SAMPLE", 400)
    work = tmp_path / "work"
    work.mkdir()
    save_field(field, work / "field.safetensors")
    landtypes_report(field, work)
    photo_files(tmp_path)
    args = argparse.Namespace(work=work, manifest=tmp_path / "manifest.parquet",
                              metadata=tmp_path / "meta.csv", usable=tmp_path / "usable.npy",
                              embeddings=tmp_path / "clip.npy", device="cpu",
                              chelsa=chelsa_files(tmp_path), skip_inits=1,
                              output=tmp_path / "model.safetensors")
    steps.ground(args)
    steps.climate(args)
    steps.assemble(args)
    model = load_file(args.output)
    assert model.layout.names == ("satellite", "ground", "climate")
    assert model.width == 24 + 8 + 44
    assert np.isfinite(model.points(np.array([35.5]), np.array([-99.0]))).all()
    assert "held_out_r2" in model.info["fit"]["ground"] and "held_out_r2" in model.info["fit"]["climate"]
    assert model.extras["types"].shape == (field.territories(),)


def test_fit_refuses_chips_cleaned_on_another_holdout(tmp_path):
    import json

    from terrifi.fit.train import CellConfig, check_cleaned_holdout

    (tmp_path / "chips").mkdir()
    (tmp_path / "result.json").write_text(json.dumps({"holdout": "chips", "seed": 0}))
    check_cleaned_holdout(tmp_path / "chips", CellConfig())  # the defaults match
    with pytest.raises(ValueError, match="cleaned with"):
        check_cleaned_holdout(tmp_path / "chips", CellConfig(seed=1))
    with pytest.raises(ValueError, match="cleaned with"):
        check_cleaned_holdout(tmp_path / "chips", CellConfig(holdout="images"))
