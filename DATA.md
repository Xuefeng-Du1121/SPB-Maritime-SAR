# External Datasets and Oceanographic Forcing

Raw drifter trajectories and gridded ocean/atmosphere forcing fields are not redistributed in this repository; all datasets are publicly available from their original archives:

- **GLAD (Grand Lagrangian Deployment, 2012) surface drifters**: GRIIDC, `doi:10.7266/N7VD6WC8`
- **LASER (LAgrangian Submesoscale ExpeRiment, 2016) surface drifters**: GRIIDC, `doi:10.7266/N7W0940J`
- **Global Drifter Program (hourly product)**: NOAA NCEI, `doi:10.25921/x46c-3620`
- **Surface currents (MULTIOBS, `MULTIOBS_GLO_PHY_MYNRT_015_003`)**: Copernicus Marine Service
- **Independent ocean reanalysis (GLORYS12, `GLOBAL_MULTIYEAR_PHY_001_030`)**: Copernicus Marine Service
- **Surface winds (`WIND_GLO_PHY_L4_MY_012_006`)**: Copernicus Marine Service

All frozen pre-registered plans (`configs/*_frozen_plan.json`), test-set unlock logs (`results/e1/UNLOCK.json`), episode-level run logs (`results/*/runs.jsonl`), aggregated LaTeX result macros (`results/numbers/numbers_spb.tex`), and Appendix C verification scripts (`scripts/verify_appendix_c.py`) are included directly in this repository.
