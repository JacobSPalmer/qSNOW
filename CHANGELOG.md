# Changelog

Notable changes to qSNOW are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

The first public beta.

### Added

- `Chip`: a physical chip on a checkerboard or square lattice, with a noise rate on
  every qubit and coupler. Landscapes come from `Uniform`, `RandomUniform`,
  `RandomGaussian`, `NormalContour`, `SkewContour`, `LogSkewContour` or `Custom`, and
  couplers can follow their endpoints or have a landscape of their own.
- `QuiltedChip`: a chip assembled from chiplets, with its own noise on the seams between
  them.
- `LogicalTile`: a Stim circuit placed on a chip, with noise injected from the qubits
  and couplers under it by a `Ruleset` of `InjectionRule`s and `ChannelRule`s.
  `SCTile` is the rotated surface code, with the SI1000 noise model (`si1000()`) by
  default.
- `ProfilingExp`: sweeps a tile across every valid placement on a chip and samples each
  placement's logical error rate with sinter. `ProfilingExp.sweep` runs one experiment
  per code distance.
- Analysis of sweeps: `lambda_fit` for the error-suppression factor Λ, and
  `scaling_summary`.
- Figures in `qsnow.visualize`: interactive chip views (`chip.show()`), noise histograms,
  the spread of logical error rate across placements (`ler_cdf`, `ler_table`), and
  scaling plots against code distance.
- Flakes: JSON exports of chips, tiles and experiments. Older flake formats are
  upgraded when they load. Exports go under `./qsnow_data`, `QSNOW_DATA_DIR` or
  `set_data_dir()`.
- The `qsnow profile` command, which runs a sweep from flags or a config file.
