# Security policy

## Supported versions

`lrrkit` has no released version yet. Security fixes apply to the current
`main` branch only.

## Report a vulnerability

Please do not open a public issue for a security problem. Until a private
reporting channel is configured, write to the maintainer directly; the
contact address will be added here before the first release.

## Scope

`lrrkit` is a numerical library. It reads no files, opens no network
connections, and runs no subprocesses, and it has no optional dependency
other than `matplotlib` and `torch`, each imported only when the
corresponding helper is called.

The following are relevant all the same:

- Deserialisation of arrays with `numpy.load` or `pickle` is not part of the
  library; do not use it on untrusted data with objects produced by lrrkit.
- Loading a PyTorch module from a file for use with `torch_basis` carries
  the risks of `torch.load`; use `weights_only=True` or load trusted files
  only.
- A malformed operator, for example a callable that returns an array of the
  wrong shape, is a correctness problem and raises `InvalidInputError` where
  the shape can be checked.
