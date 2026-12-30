# Security

We support the latest 0.1.x release on CPython 3.12 for Linux x86-64
(glibc 2.34+) and Apple silicon (macOS 15+). Older builds and historical
training and GPU experiments are unsupported.

## Report privately

Do not post vulnerabilities in issues, pull requests or public discussions.
While the repository is internal, use [Context](https://context.dev) or
contact the maintainer through [@YahiaBakour](https://github.com/YahiaBakour)
to request a private security channel. Send no details in that request.
If the repository becomes public and private vulnerability reporting is enabled,
use GitHub's Security tab and **Report a vulnerability**.

In private, include versions, platform, impact and a minimal synthetic
reproduction. Never include customer data, credentials or proprietary models.
Maintainers should acknowledge privately, assess affected releases and agree
on disclosure timing with the reporter before publishing a fix.

## Trust boundary

Load only trusted models and arrays, including JSON, UBJSON and sparse
archives. Native Blood and C code runs with your process privileges.
Buffer checks and prediction comparisons are not a sandbox. Isolate
workloads, restrict filesystem access and set resource limits. Keep Python,
NumPy and any comparison libraries patched. Verify model origin, feature
order, missing values and application-specific tolerances before serving.
