# Simulator dependency snapshot

`carlabev-env/` contains the tracked files from the simulator's `alignerr`
branch at commit `fd71e783f72d7d4cee940d4529d3281ffdc012c0`.

Git metadata, GitHub workflows, agent guidance, and the simulator's standalone
lockfile are excluded. Untracked scene databases and other working-tree output
are not bundled. Included files retain their upstream bytes and license notices.
The adjacent JSON manifest records their SHA-256 checksums.

The lab's uv source declaration installs this directory as a non-editable local
dependency. Run `uv sync` from the lab root. The simulator is a fixed dependency
for this task: do not edit its source, tests, assets, configuration, or packaging,
or rewrite the manifest to accept changes. Keep generated output outside this
directory. Report blocking simulator defects separately with a reproduction.

Retain LICENSE.md, NOTICE, LICENSES/, and asset notices when redistributing the
snapshot. The simulator's licensing documentation records the known Town01
asset-provenance limitation; bundling does not resolve it.
