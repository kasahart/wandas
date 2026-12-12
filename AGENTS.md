# Wandas Repository Contract

- Use `uv` for Python commands. Before editing, run `git status --short` and
  `git worktree list`, and preserve unrelated changes.
- Edit the current checkout only when your task is the only one editing it.
  When another task or agent may edit it, or you cannot tell, create your own
  linked worktree and branch first:
  `git worktree add ../wandas.worktrees/<branch> -b <branch>`.
- Preserve Frame immutability, metadata, lineage, and Dask laziness.
  `operation_history` is a derived compatibility view of lineage.
- Keep orchestration and metadata in `wandas/frames`; keep numerical algorithms
  in `wandas/processing`.
- Set up with the CI extras: `uv sync --frozen --all-groups --extra io --extra effects --extra marimo --extra psychoacoustic`
  (see `docs/src/contributing.md`).
- Update tests when behavior changes. Guard tests that enforce a repository
  rule fail with what broke, `Rule: <rule> (see <doc path>)`, and `Fix: <what to edit>`.
- Run relevant `uv run pytest`, `uv run ruff check`, and `uv run ty check`
  commands before finishing. Run documentation or notebook checks when those
  artifacts change, and report justified skips.

Load the following specialized guidance when the task matches:

- Frame, Operation, Recipe, or signal-processing behavior changes:
  [extension guide](docs/src/contributing/frame-operation-extensions.md)
- I/O format behavior: [I/O contracts](docs/src/contributing/io-contracts.md)
- Public API, deprecation, WDF, or Recipe schema compatibility:
  [public API and schema stability](docs/src/explanation/public-api-stability.md)
- Materialization, Dask graph, RecipePlan, `AudioOperation.process`, benchmark
  semantics, or dependency scalability:
  [`wandas-scalability-benchmark`](.agents/skills/wandas-scalability-benchmark/SKILL.md)
- Executable learning materials and supporting README, tutorial, or API examples:
  [`wandas-learning-material-authoring`](.agents/skills/wandas-learning-material-authoring/SKILL.md)
