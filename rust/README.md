# Rust workspace (in progress)

Scaffolding for the API/business-logic port of `archive/` (see
`archive/README.md`). All crates are stubs — nothing here is live yet. See
the migration plan for the intended build-out order.

## Toolchain

Requires Rust (`rustup`). Two toolchains matter on Windows:

- **GNU** (`stable-x86_64-pc-windows-gnu`) — works for every crate except
  `ml`. Needs MinGW-w64 on PATH for `dlltool`/`gcc`/`ld` (installed here via
  winget: `BrechtSanders.WinLibs.POSIX.UCRT`).
- **MSVC** (`stable-x86_64-pc-windows-msvc`) — required for the `ml` crate,
  because the `ort` (ONNX runtime) crate only ships prebuilt binaries for
  MSVC, not GNU. Needs Visual Studio Build Tools with the "Desktop
  development with C++" / `Microsoft.VisualStudio.Workload.VCTools`
  component. **The installer requires an interactive UAC prompt** — it can't
  be run non-interactively/headless. Install it yourself
  (`winget install --id Microsoft.VisualStudio.2022.BuildTools -e`, accept
  the UAC prompt, select the "Desktop development with C++" workload), then
  `rustup default stable-x86_64-pc-windows-msvc` and un-comment the `ort`
  dependency in `crates/ml/Cargo.toml`.

`cargo build` from this directory should succeed today under the GNU
toolchain (with MinGW on PATH) for every crate except `ml`, which is
currently excluded from having a real `ort` dependency for that reason.
