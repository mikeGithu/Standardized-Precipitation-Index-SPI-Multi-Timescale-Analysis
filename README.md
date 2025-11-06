# Standardized-Precipitation-Index-SPI-Multi-Timescale-Analysis
This repository contains Python scripts for computing the Standardized Precipitation Index (SPI) at multiple time scales (SPI-3, SPI-6, SPI-9, SPI-12, and SPI-24) using monthly precipitation datasets. SPI is a widely used drought index that characterizes rainfall anomalies relative to long-term climate conditions, allowing consistent comparison of wet and dry periods across time and space.

Key Features

Loads and processes NetCDF precipitation datasets using xarray.

Computes SPI at multiple temporal accumulation scales:

SPI-3 and SPI-6 for short-term and seasonal drought conditions

SPI-9 and SPI-12 for inter-annual climate variability

SPI-24 for long-term hydrological drought assessment

Fits precipitation data to a Gamma probability distribution and converts cumulative probabilities to standard normal scores.

Generates annual SPI raster datasets for each timescale.

Produces long-term mean SPI maps for spatial drought characterization.

Saves outputs in NetCDF format for compatibility with GIS and climate analysis tools.

Includes quick visualization plots to inspect SPI spatial patterns.

Use Case

This workflow is useful in drought monitoring, climate variability analysis, hydrological modeling, and water resource management.
The multi-scale SPI outputs help identify short-term to long-term drought patterns and assess drought severity impacts on agriculture, ecosystems, and basin-level hydrology.

Dependencies

numpy

xarray

scipy

matplotlib

rioxarray

warnings
