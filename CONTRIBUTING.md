# Contributing to CPSO

[Overview](README.md) · [Method](docs/method.md) · [Verification](docs/verification.md)

Keep the public solver focused on the serial analytic method. For an equation change,
open an [issue](https://github.com/GiovanniIacuzzo/cpso/issues) with a minimal state,
an independent expected value and a paper reference. For installation failures,
include operating system, compiler or interpreter, package version and command.

Start from a branch. Keep public behavior, examples and defaults aligned across all
three languages. Add a failing case before correcting numerical behavior. Follow
the [test procedure](docs/verification.md), regenerate the [manual](docs/release.md)
and describe anything left untested in the pull request. Never overwrite reference
data just to pass a failing test. Review each changed row against the independent
equation and show the reason in the change description.

Contributions must be compatible with [Apache-2.0](LICENSE). Keep third-party
datasets, article PDFs, local environments and compiled binaries out of source control.
