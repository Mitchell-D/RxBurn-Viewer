# RxBurn-Viewer

Interactive data viewer for RxBurn data products

## preprocessing

1. `init_gefs_store.py` to get region index boundaries
2. `prep_gefs.py`to load a date range of data
3. `prep_config.py` to load configured metadata into the store
4. `prep_windvecs.py` to parse binned wind directions at some points
5. `prep_region_form.py` to load clickable region form boundaries

## todo

- ~~update roads gojson file~~
- ~~add time series plots~~
- bind time series y axis to selected value range
- probability of exceedence time series...
  - global mask thresholds based on statistics, but probability
    of exceedance is per ensemble member. How to handle?
- Map-based region selector (how to handle Alaska?)
- resize text and columns to better fit plots and region raster
- add collapsable menu bar for small screens
