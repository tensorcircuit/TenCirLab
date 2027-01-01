# 0026. Charge-block layout for reduced transition matrix sweeps

Date: 2026-12-31. Status: accepted.

## Context

[Decision 0018](0018-mps-site-tensors.md) exchanges open-boundary MPSs as `(left, physical, right)` site tensors. The bidirectional sweeps of arXiv:2612.46167 work at bond dimensions where a Z2 spin-flip symmetry halves the memory and shortens the factorizations. [Issue #180](https://github.com/tensorcircuit/TenCirLab/issues/180) asks for these blocks. Converting to dense sites between layers would give up the saving.

## Decision

`tencirlab.rtm` exchanges sites with their charges as leading axes: `(G, G, left, d / G, right)` for an MPS and `(G, G, G, left, d / G, d / G, right)` for an MPO. The right bond carries the sum of the leading charges. `G = 2` stores the parity blocks and `G = 1` is the dense case, so one implementation serves both. All sectors of a bond have the same dimension. `rtm.split_sectors` converts the dense sites of decision 0018, whose bond states must have definite charges. Other components keep the dense convention.

## Alternatives and consequences

A dictionary of blocks with adaptive sector sizes would truncate slightly better, but its shapes change from layer to layer and every change compiles again. Equal sectors allow one batched kernel per site shape. The fixed split restricts the truncated variational space, so parity and dense results at the same total bond dimension agree only when nothing is truncated. A larger additive group needs the charge arithmetic extended beyond a cyclic sum and unequal sectors, and is left until a reproduction uses one.
