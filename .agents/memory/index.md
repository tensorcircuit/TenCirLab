# TenCirLab Memory Index

Short, durable lessons for agents working on TenCirLab. Read this index first, then open only the file closest to the task.

## What belongs here

- Lessons that are non-obvious, expensive to rediscover, and true beyond one task: upstream API pitfalls, performance patterns, component conventions, review outcomes that should change how work is done.
- Not one-off debugging logs, machine details, measured numbers, or anything already stated in `AGENTS.md` and `docs/`.
- One fact in one place. Update an existing file before creating a new one; add a line here for every new file.

TensorCircuit-NG's own `.agents/memory/` covers backend, contraction, autodiff, and performance lessons for TensorCircuit itself; read it there when the task leans on those.

## Memory map

- `environment_and_ci.md`: installation, the nightly build, and CI behaviour.
- `truncated_mps_autodiff.md`: gradients through truncated SVDs, padded MPS layouts, and unitary L-BFGS.
- `upstream_api.md`: TensorCircuit-NG functions whose names or defaults are easy to miss or misuse.
