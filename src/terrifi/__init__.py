"""TerriFi: Territory Fields of the Earth.

    import terrifi
    model = terrifi.load()                     # TerriFi (145 MB, downloaded once on first use)
    model.points(lat, lon)                     # embeddings at points
    model.disks(lat, lon, radius_km=80)        # exact area means over disks
    model.regions(polygons)                    # exact area means over polygons
    model.region_features(polygons)            # summary features for downstream probing
"""

from __future__ import annotations

from terrifi.model import TerriFi, load_file

__all__ = ["TerriFi", "load", "load_file"]
__version__ = "0.1.0"


def load(path="terrifi", layers=None, device: str = "cpu", cache: bool = True) -> TerriFi:
    """Load a released TerriFi checkpoint or a local `.safetensors` file.

    Args:
        path: `"terrifi"` (default, 145 MB), `"terrifi-plus"` (407 MB, finer urban territories and
            OpenStreetView-5M photos), or a local `.safetensors` path. Released weights download
            automatically from Hugging Face on first use.
        layers: Subset and order of modalities to return (`"satellite"`, `"ground"`, `"climate"`).
            Defaults to all layers present in the file.
        device: PyTorch device (e.g. `"cpu"` or `"cuda"`).
        cache: If True, decode all territories once on load (~2.1 GB RAM for TerriFi, ~6.2 GB for
            TerriFi-Plus) for faster queries; if False, decode territories on demand.
    """
    from terrifi.hub import MODELS, weights

    if path is None:
        path = "terrifi"
    if isinstance(path, str) and path in MODELS:
        filename, sha256 = MODELS[path]
        path = weights(filename=filename, sha256=sha256)
    return load_file(path, layers, device, cache)
