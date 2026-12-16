"""Layers: other modalities (ground-level photos, climate) carried by the satellite territories,
each decoded from the frozen satellite code and a residual code of the layer's own.

    layer(t) = H([z_t ; r_t])

z_t is the territory's satellite code, standardized over the territories (`mean`, `scale`); r_t a
residual code of `width` numbers, zero where the layer had no data, so such a territory keeps
H([z_t ; 0]), the modality predicted from its satellite code alone; and H a decoder of the layer's
own (`terrifi.decoder.Decoder`). A layer is read as the satellite field is: decoded per
territory, then blended at points and summed over regions.

A layer for sparse, uneven data (photos) also has a region level: each territory's region (for
TerriFi's photos, the HEALPix order-6 cell, about 100 km, holding most of its cells) holds a
residual code too, and a territory's residual is its region's plus its own,
H([z_t ; r_region(t) + r_t]), so a territory with few photos borrows its region's. Both levels
were fitted with shrinkage: each keeps about n / (n + price) of what its own data alone would
give, n its photos.

On disk a layer is its parts (`state`, `from_state`): H, the satellite codes' standardization,
each territory's region, and the residual codes of the territories and regions that had data.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from terrifi.decoder import Decoder

HIDDEN = 512  # H's width, as the satellite decoder's
DECODE_CHUNK = 1 << 16  # territories decoded at once


class Layer(nn.Module):
    """H and the residual codes of a layer on a field with `regions` (t,) (each territory's);
    with `regional` False, no region level (`regions` gives only the count)."""

    def __init__(self, code_width: int, outputs: int, regions: torch.Tensor, width: int,  # noqa: PLR0913
                 regional: bool = True):  # fmt: skip
        super().__init__()
        inputs = code_width + width
        self.decoder = Decoder(torch.zeros(inputs, outputs), torch.zeros(outputs), HIDDEN)
        self.register_buffer("regions", torch.as_tensor(regions).long())
        self.regional = regional
        count = int(self.regions.max()) + 1 if regional else 0
        self.region_codes = nn.Parameter(torch.zeros(count, width))
        self.territory_codes = nn.Parameter(torch.zeros(len(self.regions), width))

    def levels(self, codes: torch.Tensor, territory: torch.Tensor) -> tuple:
        """(base, regional, full): the values of the territories `territory` with standardized
        satellite `codes` (k, c), from the satellite code alone, with their region's residual
        code, and with their own too."""
        own = self.territory_codes[territory]
        if self.regional:
            region = self.region_codes[self.regions[territory]]
        else:
            region = torch.zeros_like(own)
        own = region + own
        return tuple(self.decoder(torch.cat([codes, residual], 1))
                     for residual in (torch.zeros_like(region), region, own))  # fmt: skip

    @torch.no_grad()
    def residuals(self) -> torch.Tensor:
        """(t, width) each territory's whole residual code, its region's and its own (what a
        local update carries to new territories, `terrifi.update.updated_layers`)."""
        own = self.territory_codes.detach().clone()
        if self.regional:
            own += self.region_codes.detach()[self.regions]
        return own

    @torch.no_grad()
    def table(self, codes: torch.Tensor) -> torch.Tensor:
        """(t, d) every territory's values, from all the standardized satellite `codes` (t, c)."""
        everything = torch.arange(len(codes), device=codes.device)
        parts = everything.split(DECODE_CHUNK)
        return torch.cat([self.levels(codes[part], part)[2] for part in parts])

    @torch.no_grad()
    def values(self, codes: torch.Tensor, territory: torch.Tensor) -> torch.Tensor:
        """(k, d) the values of the territories `territory` with standardized satellite `codes`
        (k, c)."""
        return self.levels(codes, territory)[2]


class LayerParts(nn.Module):
    """A layer with its satellite codes' standardization (`mean`, `scale`)."""

    def __init__(self, layer: Layer, mean: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.layer = layer
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    @property
    def width(self) -> int:
        """How many values the layer gives."""
        return self.layer.decoder.basis.shape[1]

    def standardized(self, codes: torch.Tensor) -> torch.Tensor:
        """Satellite codes (k, c) as the layer reads them."""
        return (codes.float() - self.mean) / self.scale

    @torch.no_grad()
    def table(self, codes: torch.Tensor) -> torch.Tensor:
        """(t, d) every territory's values from all the satellite codes (t, c)."""
        return self.layer.table(self.standardized(codes))

    @torch.no_grad()
    def values(self, codes: torch.Tensor, territory: torch.Tensor) -> torch.Tensor:
        """(k, d) the values of the territories `territory`, whose satellite codes are `codes`."""
        return self.layer.values(self.standardized(codes), territory)


def state(parts: LayerParts, own: torch.Tensor | None = None) -> dict[str, np.ndarray]:
    """The layer as stored: H, the standardization, and the residual codes of the territories
    (and regions) that had data: those with data weight `own` (t,) > 0 when it is given (as
    fitted), else those whose residual code is not zero."""
    layer = parts.layer
    codes = layer.territory_codes.detach()
    held = own > 0 if own is not None else codes.abs().sum(1) > 0
    reached = torch.nonzero(held).squeeze(1)
    out = {f"decoder.{k}": v.detach().cpu().numpy() for k, v in layer.decoder.state_dict().items()}
    out |= {"code_mean": parts.mean.cpu().numpy(), "code_scale": parts.scale.cpu().numpy(),
            "reached_territories": reached.int().cpu().numpy(),
            "territory_codes": codes[reached].cpu().numpy()}  # fmt: skip
    if layer.regional:
        region_codes = layer.region_codes.detach()
        if own is not None:
            regions = torch.unique(layer.regions[reached])
        else:
            regions = torch.nonzero(region_codes.abs().sum(1) > 0).squeeze(1)
        out |= {"regions": layer.regions.int().cpu().numpy(),
                "reached_regions": regions.int().cpu().numpy(),
                "region_codes": region_codes[regions].cpu().numpy()}  # fmt: skip
    return out


@torch.no_grad()
def from_state(arrays: dict, territories: int, device: str = "cpu") -> LayerParts:
    """The layer of a `state` on a field of `territories` territories, frozen (the residual codes
    not stored at zero)."""
    tensors = {key: torch.as_tensor(np.asarray(value)) for key, value in arrays.items()}
    decoder = {key.removeprefix("decoder."): value for key, value in tensors.items()
               if key.startswith("decoder.")}  # fmt: skip
    width = tensors["territory_codes"].shape[1]
    basis = decoder["basis"]
    regional = "regions" in tensors
    regions = tensors["regions"].long() if regional else torch.zeros(territories)
    layer = Layer(basis.shape[0] - width, basis.shape[1], regions, width, regional)
    layer.decoder.load_state_dict(decoder)
    if regional:
        layer.region_codes[tensors["reached_regions"].long()] = tensors["region_codes"].float()
    reached = tensors["reached_territories"].long()
    layer.territory_codes[reached] = tensors["territory_codes"].float()
    parts = LayerParts(layer, tensors["code_mean"], tensors["code_scale"])
    return parts.to(device).eval().requires_grad_(False)
