"""The partition: which cells share a code.

A field's cells are grouped into territories, and a territory's cells share one code. Choosing
the groups is clustering the cells, with a price per code (DP-means):

    minimize  sum over chips |field(x_c) - e_c|^2  +  price x (number of territories)

1. **Cell data** (`terrifi.fit.train.cell_statistics`): each cell's blend-weighted count of the
   training chips around it, n, and their weighted sum in code space (the decoder's principal
   components); a territory's data is the sum of its cells'.
2. **Merging, bottom-up** (`merge_territories`): every cell starts as its own territory.
   Merging two territories into one code adds, to the chips' squared error, their Ward cost
   n_a n_b / (n_a + n_b) |mu_a - mu_b|^2 (in chip squared error: the mean over features).
   Candidates are neighboring territories only, so every territory is one connected place. In
   each round, pairs below the price merge cheapest first, each territory at most once (a greedy
   matching). Rounds stop when one merges fewer than `MIN_MERGED_SHARE` of the territories.
3. **Codes** (`territory_means`): each territory's chip mean in code space (training then
   refines them with the decoder, `terrifi.fit.train.train_cells`).
4. **Types and regions as coarser merges** (`merged_types`): the territories merged further
   with code-space candidates only (each territory's `TYPE_CANDIDATES` nearest, anywhere), at
   `type_price`, give the land types (groups of look-alike territories anywhere); the
   territories merged further with neighbouring cells only, at `region_price`, give the regions
   (connected areas, every territory in exactly one), for the ground layer. One mechanism, three
   prices: territories, types, regions.
"""

from __future__ import annotations

import torch

from terrifi.fit.landtypes import patches

MAX_ROUNDS = 10_000
NEIGHBOR_CHUNK = 2048  # territories per step of the code-space nearest-neighbor search
NEIGHBOR_BLOCK = 1 << 30  # at most this many distances at once (4 GB)
COST_ELEMENTS = (1 << 22) * 64  # code entries per step when costing merges or distances:
#   4M pairs at code width 64, fewer at wider codes, so a step's workspace stays the same size
MATCHING_PASSES = 16  # greedy matching passes per merge round
TYPE_CANDIDATES = 16  # code-space candidates per territory in the land types' merge
MIN_MERGED_SHARE = 1e-4  # a merge ends when a round merges fewer territories than this share


def merged_types(config, territories, cell_mass, edges, features: int, log) -> dict:  # noqa: PLR0913
    """Land types and regions as coarser levels of the merge (step 4 of the module): the
    territories merged with code-space candidates only at `type_price` (each group a type,
    anywhere in the world), and, with `region_price`, the territories merged with
    neighbouring cells only at it (connected regions, every territory in one). Both prices are in
    `price`'s units: Ward cost in chip squared error, the mean over the `features` embedding
    features (768 for Panopticon), not over the code's numbers. `info`: each territory's type and
    chips, how many types and type patches there are, and with regions each territory's region
    and how many regions there are."""
    labels, masses, sums = territories
    count = len(masses)
    types, type_masses, _ = merge_territories(
        torch.arange(count, device=masses.device), masses, sums, edges[:0], config.type_price,
        features, _quiet, TYPE_CANDIDATES,
    )  # fmt: skip
    type_patches = int(patches(types[labels], edges).max()) + 1
    info = {"territory_types": types, "territory_masses": masses, "types": len(type_masses),
            "type_patches": type_patches}  # fmt: skip
    log(f"merged types at {config.type_price:g}: {len(type_masses):,} types in "
        f"{type_patches:,} patches, {count:,} territories")  # fmt: skip
    if config.region_price:
        regions, region_masses, _ = merge_territories(
            *territories, edges, config.region_price, features, _quiet, 0
        )
        info["territory_regions"] = _majority(labels, regions, cell_mass, count)
        info["regions"] = len(region_masses)
        log(f"regions at {config.region_price:g}: {len(region_masses):,} regions")
    return info


def _majority(labels, groups, masses, count: int) -> torch.Tensor:
    """(t,) each territory's group holding most of its chips (cells' `groups`)."""
    width = int(groups.max()) + 1
    key = labels * width + groups
    unique, inverse = torch.unique(key, return_inverse=True)
    weight = torch.zeros(len(unique), dtype=torch.float64, device=labels.device)
    weight.index_add_(0, inverse, masses.double() + 1e-9)
    owner, group = unique // width, unique % width
    best = torch.full((count,), -1.0, dtype=torch.float64, device=labels.device)
    best.scatter_reduce_(0, owner, weight, "amax")
    out = torch.zeros(count, dtype=torch.long, device=labels.device)
    pick = weight == best[owner]
    out[owner[pick]] = group[pick]
    return out


def _quiet(message: str) -> None:
    """A log that drops messages: merges and solves inside the partition are not logged."""


def territory_means(labels, masses, sums) -> torch.Tensor:
    """(t, c) float64: each territory's chip mean in code space, its cells' weighted chip sums
    over their mass (0, the decoder's mean, where no chip reaches it)."""
    count = int(labels.max()) + 1
    mass = torch.zeros(count, dtype=torch.float64, device=labels.device)
    mass.index_add_(0, labels, masses.double())
    total = torch.zeros((count, sums.shape[1]), dtype=torch.float64, device=labels.device)
    total.index_add_(0, labels, sums.double())
    reached = mass > 1e-9
    return torch.where(reached[:, None], total / mass.clamp_min(1e-12)[:, None], 0.0)


# --- 2. Merging ----------------------------------------------------------------------------


@torch.no_grad()
def merge_territories(  # noqa: PLR0913
    labels, masses, sums, edges, price: float, features: int, log, candidates: int = 0
):
    """Merge territories while the cheapest merge's Ward cost is below `price`.

    `labels` (v,) give each cell's territory (0..t-1); `masses` (t,) and `sums` (t, c)
    are the territories' chip counts and code sums; `edges` (e, 2) join cells.
    Candidates are neighboring territories and, with `candidates` = k > 0, each territory's
    k nearest in code space. Candidate pairs are kept between territories and relabeled as
    they merge. Merging ends when a round merges fewer than `MIN_MERGED_SHARE` of the
    territories (the code-space pairs are renewed once first). Returns the new labels,
    masses, and sums.
    """
    neighbors = distinct_pairs(labels[edges])  # between territories, relabeled as they merge
    similar, fresh = None, False
    for round_ in range(1, MAX_ROUNDS + 1):  # noqa: B007 (the round count is logged)
        if candidates and similar is None:  # found once, and again only when merging stalls
            means = sums / masses.clamp_min(1e-12)[:, None]
            similar, fresh = _similar_pairs(means, candidates), True
        pairs = neighbors if similar is None else distinct_pairs(torch.cat([neighbors, similar]))
        kept, gone = cheapest_merges(pairs, masses, sums, price, features)
        if len(kept) < max(1, MIN_MERGED_SHARE * len(masses)):
            if candidates and not fresh:  # the code-space pairs predate recent merges: renew them
                similar = None
                continue
            break
        fresh = False
        keys, into = merged(kept, gone, len(masses))
        labels, neighbors = into[labels], distinct_pairs(into[neighbors])
        similar = None if similar is None else distinct_pairs(into[similar])
        masses, sums = summed(into, len(keys), masses), summed(into, len(keys), sums)
    kind = " (code space)" if candidates else ""
    log(f"merged at price {price}{kind}: {len(masses):,} territories after {round_} rounds")
    return labels, masses, sums


def cheapest_merges(pairs, masses, sums, price: float, features: int) -> tuple:
    """One round of merging: the candidate `pairs` (p, 2) of territories that merge, as the
    territories kept (a) and those merged into them (b): a greedy matching of pairs each other's
    cheapest by Ward cost (`_merge_costs`), below `price` (`_cheapest_matching`)."""
    first, second = pairs[:, 0], pairs[:, 1]
    cost = _merge_costs(first, second, masses, sums, features)
    mutual = _cheapest_matching(first, second, cost, cost < price, len(masses))
    return first[mutual], second[mutual]


def merged(kept: torch.Tensor, gone: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """After territories `gone` merge into `kept`: the old labels that remain (keys) and each
    old label's new one (into)."""
    into = torch.arange(count, device=kept.device)
    into[gone] = kept
    return torch.unique(into, return_inverse=True)


def summed(into: torch.Tensor, count: int, values: torch.Tensor) -> torch.Tensor:
    """Values of merged territories added up: row i of `values` goes to row `into[i]`."""
    out = torch.zeros((count, *values.shape[1:]), dtype=values.dtype, device=values.device)
    return out.index_add_(0, into, values)


def _similar_pairs(means: torch.Tensor, k: int) -> torch.Tensor:
    """Each territory paired with its k nearest in code space, as distinct unordered pairs."""
    near = code_neighbors(means, k)
    own = torch.arange(len(means), device=near.device)[:, None].expand_as(near)
    return distinct_pairs(torch.stack([own.reshape(-1), near.reshape(-1)], 1))


def _merge_costs(first, second, masses, sums, features: int) -> torch.Tensor:
    """(p,) the Ward cost of each candidate pair, in chunks (`cost_chunk`); each chunk forms
    only its pairs' means, so wide codes need no (t, c) array of means."""
    cost = torch.empty(len(first), dtype=sums.dtype, device=sums.device)
    chunk = cost_chunk(sums.shape[1])
    for low in range(0, len(first), chunk):
        a, b = first[low : low + chunk], second[low : low + chunk]
        mass_a, mass_b = masses[a], masses[b]
        total = (mass_a + mass_b).clamp_min(1e-12)
        mean_a = sums[a] / mass_a.clamp_min(1e-12)[:, None]
        mean_b = sums[b] / mass_b.clamp_min(1e-12)[:, None]
        cost[low : low + chunk] = (
            mass_a * mass_b / total * ((mean_a - mean_b) ** 2).sum(1) / features
        )  # fmt: skip
    return cost


def cost_chunk(width: int) -> int:
    """Rows per step for a code width: `COST_ELEMENTS` entries."""
    return max(1, COST_ELEMENTS // max(1, width))


def distinct_pairs(pairs: torch.Tensor) -> torch.Tensor:
    """Distinct unordered pairs of different territories, each as (smaller, larger)."""
    pairs = pairs.sort(1).values
    return pairs[pairs[:, 0] < pairs[:, 1]].unique(dim=0)


def _cheapest_matching(first, second, cost, eligible, count: int) -> torch.Tensor:
    """(p,) which candidate pairs merge this round: a greedy matching, cheapest first.

    In each pass, pairs whose territories are both still free and are each other's cheapest
    free option are taken; their territories then leave. Up to `MATCHING_PASSES` passes run
    per round, so a round merges most territories that can merge, instead of only the ends
    of chains of cheapest partners; each territory still merges at most once per round, so
    every taken pair's cost is exact.
    """
    taken = torch.zeros(len(cost), dtype=torch.bool, device=cost.device)
    busy = torch.zeros(count, dtype=torch.bool, device=cost.device)
    for _ in range(MATCHING_PASSES):
        free = eligible & ~busy[first] & ~busy[second]
        if not free.any():
            break
        mutual = free & _mutual_cheapest(
            first, second, torch.where(free, cost, torch.full_like(cost, float("inf"))), free, count
        )
        if not mutual.any():
            break
        taken |= mutual
        busy[first[mutual]] = True
        busy[second[mutual]] = True
    return taken


def _mutual_cheapest(first, second, offered, free, count: int) -> torch.Tensor:
    """(p,) pairs that are each of their territories' cheapest offered pair."""
    cheapest = torch.full((count,), float("inf"), dtype=offered.dtype, device=offered.device)
    cheapest.scatter_reduce_(0, torch.cat([first, second]), torch.cat([offered, offered]), "amin")
    partner = torch.full((count,), count, dtype=torch.long, device=offered.device)
    for mine, other in ((first, second), (second, first)):
        best = free & (offered == cheapest[mine])
        partner.scatter_reduce_(0, mine[best], other[best], "amin")
    return (partner[first] == second) & (partner[second] == first)


@torch.no_grad()
def code_neighbors(means: torch.Tensor, k: int) -> torch.Tensor:
    """(t, k) each territory's k nearest other territories by distance between mean codes."""
    means = means.float()
    squares = (means**2).sum(1)
    found = []
    chunk = max(
        64, min(NEIGHBOR_CHUNK, NEIGHBOR_BLOCK // max(1, len(means)))
    )  # rows per step, so a step's distances stay small
    for part in torch.arange(len(means), device=means.device).split(chunk):
        distance = squares[part, None] - 2 * means[part] @ means.T + squares[None]
        distance[torch.arange(len(part), device=means.device), part] = float("inf")
        found.append(distance.topk(min(k, len(means) - 1), largest=False).indices)
    return torch.cat(found)
