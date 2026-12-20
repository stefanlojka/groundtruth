# Contributing

Contributions are welcome: bug reports, fixes, results on new imagery and improvements to
the models, the command-line tool or the demo. For a larger change, open an issue first so
we can agree on the approach.

## Contributor License Agreement

Before a pull request can be merged, you need to accept the
[Contributor License Agreement](CLA.md) by ticking its box in the pull request description.
A check on the pull request stays red until you do.

In short: you keep the copyright in your work, and you allow the maintainer to publish it
under the project's [license](LICENSE) or under other terms. The maintainer, in turn,
commits to keep your contribution publicly available, free of charge, and never to license
it for military use.

The agreement exists so that the project can change its license later, for example to
tighten its conditions, without having to ask every past contributor.

## Checks

Run the same checks as CI before you open a pull request:

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
cargo fmt --all --check && cargo clippy --all-targets -- -D warnings
cargo test
```

The [README](README.md#testing-and-quality) describes what the tests cover.
