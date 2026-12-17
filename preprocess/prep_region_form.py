import zarr
import numpy as np
import geopandas as gpd
from pathlib import Path
from shapely.geometry import Point
from shapely import contains_xy

import config


def poly_to_pixels(polys, width, height, lon_range, lat_range, fill_val,
        region_numbers:list=None):
    """
    Assign each pixel the index of the polygon containing its center.
    """
    lon_min,lon_max = lon_range
    lat_min,lat_max = lat_range

    lons = lon_min + (np.arange(width) + 0.5) * (lon_max - lon_min) / width
    lats = lat_max - (np.arange(height) + 0.5) * (lat_max - lat_min) / height
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    ## fill pixels belonging to each polygon.
    result = np.full((height, width), fill_val, dtype=np.uint8)
    for i, polygon in enumerate(polys):
        mask = contains_xy(polygon, lon_grid, lat_grid)
        result[mask] = i if region_numbers is None else region_numbers[i]

    return result

if __name__=="__main__":
    regions_geojson = Path("data/vector/usfs_domains.geojson")
    #zarr_out_path = Path("data/store/rxburn_new.zarr")
    zarr_out_path = Path("data/store/rxburn.zarr")
    scale = 10 ## points per degree
    #border_color = np.asarray([[[10, 163, 86, 255]]]) ## RGBA
    border_color = np.asarray([[[158, 91, 41, 255]]]) ## RGBA
    border_fill = np.asarray([[[0, 0, 0, 0]]]) ## RGBA

    get_sample_figs = True
    sample_fig_dir = Path("figures/")

    replace_existing = True

    """ ------------( end normal configuration )------------ """

    zgrp = zarr.open(zarr_out_path, mode="a")

    if "region_map" in zgrp.keys():
        if not replace_existing:
            raise ValueError(
                "'region_map' already exists in:",
                zarr_out_path.as_posix()
                )
        else:
            del zgrp["region_map"]

    '''
    polys = []
    for rk in config.frontend["labels"]["regions"]:
        gjpath = vec_dir.joinpath(domain_template.format(region=rk))
        polys.append(gpd.read_file(gjpath).geometry[0])
    '''


    polys = []
    rnums = []
    doms = gpd.read_file(regions_geojson)
    for r,g in zip(doms.region, doms.geometry):
        rnums.append(int(r))
        polys.append(g)

    lon0,lat0,lonf,latf = doms.total_bounds
    height = int((latf-lat0)*scale)
    width = int((lonf-lon0)*scale)

    raster = poly_to_pixels(
        polys=polys,
        width=width,
        height=height,
        lon_range=(lon0, lonf),
        lat_range=(lat0, latf),
        fill_val=config.cfg_gefs_backend["region_map_form_fill_val"],
        region_numbers=rnums,
        ).astype(np.uint8)

    ny,nx = raster.shape
    m_borders = np.full((ny, nx), False)
    m_borders[:-1] = np.diff(raster, axis=0) != 0
    m_borders[:,:-1] |= np.diff(raster, axis=1) != 0
    m_borders[1:, 1:] |= m_borders[:-1, :-1]
    borders = np.where(
        m_borders[..., np.newaxis],
        border_color,
        border_fill,
        ).astype(np.uint8)

    zgrp.create_group("region_map")
    zgrp["region_map"].create_array("raster", data=raster)
    zgrp["region_map"].create_array("borders", data=borders)
    zgrp["region_map"].attrs.update({
        "width":nx,
        "height":ny,
        "mask_val":config.cfg_gefs_backend["region_map_form_fill_val"],
        });

    if get_sample_figs:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        plt.imsave(sample_fig_dir.joinpath("region_map_borders.png"), borders)

        vals = np.unique(raster)
        colors = plt.cm.tab20(np.linspace(0, 1, len(vals)))
        v_to_ix = {v: i for i, v in enumerate(vals)}
        ixd = np.vectorize(v_to_ix.get)(raster)
        plt.imshow(ixd, cmap=ListedColormap(colors), interpolation="nearest")
        plt.savefig(sample_fig_dir.joinpath("region_map_raster.png"))
    print("finished")
