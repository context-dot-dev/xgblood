# Release operations

Keep context-dot-dev/xgblood internal. Neither the public site nor the npm
launcher needs access to GitHub release assets.

## GitHub setup

1. Set the default and protected branch to `main`. Allow pinned actions in
   `.github/`. Set workflow permissions to read-only by default. Keep fork
   write tokens and secrets disabled, require fork approvals and review
   workflow changes before running them. Require PRs, code owner review
   (@YahiaBakour needs write access) and **Linux verification** from
   **Verify** (`verify.yml`) after its first run. Protect `v*` tags from
   deletion and updates. Leave default C/C++ and Python CodeQL enabled.
2. Keep `LINUX_RUNNER` unset for GitHub-hosted `ubuntu-24.04`. After Boat
   is installed, set this repository Actions variable to `boat` only if
   that is the confirmed label. Use disposable isolated Linux x86-64
   Ubuntu 24.04 runners with Git, Bash, curl, tar, shasum, sha256sum,
   Clang, GCC, Make, Python 3 with venv and pip, Python 3.12 headers,
   and network access to Actions, GitHub releases, Node and PyPI.
   Never attach persistent credentials, shared workspaces or private
   network access. Fork PRs use hosted Ubuntu regardless of the variable.
   Enforce runner access outside PR-controlled YAML as well. Release builds
   also need hosted macos-15 arm64 with Xcode tools and Homebrew.
3. Create environments `pypi` and `npm`, restricted to the **main branch**
   only, with required independent approvals and no self-approval where
   available. No registry tokens. Both publisher jobs use hosted Ubuntu.
4. Configure PyPI pending trusted publishing for project `xgblood`, owner
   `context-dot-dev`, repository `xgblood`, workflow **release.yml**,
   environment **pypi**. For an existing project use its Publishing settings.
   Configure npm GitHub Actions trusted publishing with the same owner,
   repository and workflow filename and environment **npm**. If npm needs
   an existing package first, bootstrap from the tested launcher artifact
   as described below. Keep provenance and PyPI attestations disabled
   while internal. OIDC authorization is still required.

## Dispatch and verify

- For the first release, confirm the existing `v0.1.0` tag and original
  release remain intact. Merge the reviewed packaging changes to main.
  Run **Release** from main with tag `v0.1.0` and target `pypi` if npm
  still needs registration, otherwise `both`. Equivalent PyPI-only command
  from an authorized checkout follows.

  ```sh
  gh workflow run release.yml --ref main -f tag=v0.1.0 -f target=pypi
  ```

- The bootstrap builds from the dispatch commit and checks predictor
  sources against the existing tag. Later releases must tag that exact
  main commit after bumping both package versions, examples and changelog.
  Both platforms must pass before publishing. Before approval inspect
  the run SHA, tag checks, parity reports and the `wheel-linux`,
  `wheel-macos` and `launcher` artifacts. Expect cp312 manylinux_2_34_x86_64
  and macosx_15_0_arm64. Check registry versions are absent. Do not retry
  an already published target. For a partial wheel upload, inspect PyPI
  hashes and resolve missing files separately rather than overwrite.
- Confirm PyPI shows both files. Compare their SHA256 values with downloaded
  artifacts and the install-check logs. In a clean environment on each
  platform without GitHub credentials, install and run the website example.
  Install libomp on macOS for XGBoost. For npm bootstrap only, download
  the launcher from that approved run and publish from an authorized
  workstation with npm 2FA, then configure the trusted publisher.

  ```sh
  gh run download RUN_ID -n launcher -D launcher
  npm publish ./launcher/xgblood-0.1.0.tgz --access public --ignore-scripts --provenance=false
  ```

- For an npm-only retry use target `npm` after confirming the matching
  PyPI version. Verify public `npx xgblood@0.1.0 --help` and run the
  example's verify and bench commands with uv on PATH outside a venv.
  A release never edits GitHub assets or tags.
- For optional timing use **Verify** → **Run workflow** with benchmark
  enabled. The ordinary gate audits archived results and checks CLI
  behavior without rerunning the large datasets.

## Site and local checks

Deploy after both registries are ready. In Vercel choose production
branch main, root `docs`, framework Other, no install or build step,
output `.` and domain `xgblood.context.dev`. Exclude `port.md` via
`.vercelignore` and verify it is not served. Check the mobile tables,
video, copy buttons, favicon, share.png and support link.

Run `actionlint` and, on a fresh Linux checkout with Node 24 and npm 11,
`bash ci/scan.sh && BENCH=true bash ci/check.sh`. The latter downloads
checksum-pinned Blood 0.0.22 and creates local build environments. Never
reuse a dirty checkout for packaging.
