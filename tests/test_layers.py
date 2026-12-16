"""Layers (`terrifi.layers`): H of [satellite code; residual codes], their shrinkage
(`terrifi.fit.layers`), and their stored parts."""

import torch

from terrifi.fit.layers import GENERAL, SPARSE, masses, prior
from terrifi.layers import Layer, LayerParts, from_state, state

REGIONS = torch.tensor([0, 0, 1, 1, 1, 2, 2])
WEIGHT = torch.tensor([3.0, 1.0, 2.0, 5.0, 1.0, 1.0, 0.0])  # territory 6 has no data


def fitted(price: float, steps: int = 300) -> tuple[Layer, torch.Tensor]:
    """A layer fitted to targets on territories 0-5, full batch."""
    torch.manual_seed(0)
    codes = torch.randn(len(REGIONS), 4)
    targets = torch.randn(len(REGIONS), 3)
    layer = Layer(4, 3, REGIONS, 2)
    own, region = masses(layer, torch.arange(len(REGIONS)), WEIGHT)
    optimizer = torch.optim.Adam(layer.parameters(), lr=1e-2)
    everything = torch.arange(len(REGIONS))
    for _ in range(steps):
        values = layer.levels(codes, everything)
        data = (WEIGHT * ((values[2] - targets) ** 2).sum(1)).sum()
        share = own / own.clamp_min(1e-12)  # each territory's whole data weight is in
        loss = data + prior(layer, values, everything, share, own / region.clamp_min(1e-12),
                            price)  # fmt: skip
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return layer, codes


def test_a_fresh_layer_is_zero_and_its_levels_agree():
    layer = Layer(4, 3, REGIONS, 2)
    base, regional, full = layer.levels(torch.randn(7, 4), torch.arange(7))
    assert not base.any() and torch.equal(base, regional) and torch.equal(base, full)


def test_a_unit_without_data_keeps_a_zero_code_and_prices_shrink_corrections():
    cheap, codes = fitted(0.01)
    dear, _ = fitted(100.0)
    assert not cheap.territory_codes[6].any()  # no data: no gradient, no prior
    everything = torch.arange(len(REGIONS))

    def correction(layer):
        base, _, full = layer.levels(codes, everything)
        return float(((full - base) ** 2).sum().detach())

    assert correction(dear) < correction(cheap)


def test_parts_round_trip_and_decode_the_layer():
    layer, codes = fitted(1.0, steps=50)
    mean, scale = torch.ones(4), torch.full((4,), 2.0)
    raw = codes * scale + mean  # the satellite codes before standardization
    arrays = state(LayerParts(layer, mean, scale))
    assert arrays["reached_territories"].tolist() == [0, 1, 2, 3, 4, 5]  # 6 has no data
    parts = from_state(arrays, len(REGIONS))
    assert torch.allclose(parts.table(raw), layer.table(codes), atol=1e-6)
    every = torch.arange(len(REGIONS))
    assert torch.allclose(parts.values(raw[every], every), layer.table(codes), atol=1e-6)


def test_a_layer_without_regions_corrects_territories_from_the_satellite_value():
    torch.manual_seed(0)
    layer = Layer(4, 3, REGIONS, 2, regional=False)
    assert layer.region_codes.numel() == 0
    with torch.no_grad():
        layer.territory_codes[:6].normal_()
        layer.decoder.basis.normal_()
    codes, everything = torch.randn(7, 4), torch.arange(7)
    base, regional, full = layer.levels(codes, everything)
    assert torch.equal(base, regional) and not torch.equal(base, full)
    own, region = masses(layer, everything, WEIGHT)
    assert torch.equal(own, WEIGHT) and torch.equal(region, own)
    arrays = state(LayerParts(layer, torch.zeros(4), torch.ones(4)))
    assert "regions" not in arrays
    parts = from_state(arrays, 7)
    assert torch.allclose(parts.table(codes), layer.table(codes), atol=1e-6)


def test_the_general_recipe_has_no_regions_and_no_shrinkage():
    assert not GENERAL.regions and GENERAL.price == 0.0
    assert SPARSE.regions and SPARSE.price == 16.0
