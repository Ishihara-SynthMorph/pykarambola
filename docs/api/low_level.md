# Core & Low-Level API

These modules mirror the original C++ `karambola` internals and are re-exported at the top level of `pykarambola`.

## Triangulation & surface checks

::: pykarambola.triangulation.Triangulation

::: pykarambola.surface.check_surface

::: pykarambola.results.CalcOptions

::: pykarambola.results.SurfaceStatistics

## Minkowski tensor calculators

::: pykarambola.minkowski
    options:
      members:
        - calculate_w000
        - calculate_w100
        - calculate_w200
        - calculate_w300
        - calculate_w010
        - calculate_w110
        - calculate_w210
        - calculate_w310
        - calculate_w020
        - calculate_w120
        - calculate_w220
        - calculate_w320
        - calculate_w102
        - calculate_w202
        - calculate_w103
        - calculate_w104

## Spherical metrics & eigensystems

::: pykarambola.spherical.calculate_sphmink

::: pykarambola.eigensystem.calculate_eigensystem
