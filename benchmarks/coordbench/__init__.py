"""CoordBench under MIND's protocol for a TerriFi model: the paper's point table, reproduced.

`features` embeds the benchmarks' points with `TerriFi.multiscale` (the point and exact disk
means of 20, 80, and 320 km); `probe` and `choice` score each target under MIND's nested ridge
probe on its chosen scale; `evaluate` writes MIND's sweep rows; `summary` is MIND's summary in the
paper's table layout; `mind` checks and imports MIND's pinned code and the CoordBench tables;
`cli` runs it all (`python -m coordbench`, README.md).
"""
