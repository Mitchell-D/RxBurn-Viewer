"""
For wind direction variables, sparsely choose a fraction of valid indices,
maximizing the distance between points,
"""
import zarr
import numpy as np
from pathlib import Path
import json

import config

def sparse_sample(A, fraction, seed=42):
    """
    Sample the valid array as sparsely as possible given a fraction of valid
    points to choose.
    """
    ## indices of valid elements
    valid = np.argwhere(A)
    n = len(valid)

    # Number of points to select
    k = int(np.ceil(fraction * n))

    if k == 0:
        return np.empty((0, 2), dtype=int)

    if k >= n:
        return valid

    rng = np.random.default_rng(seed)

    # Start with a random valid point
    selected = np.zeros(k, dtype=int)
    selected[0] = rng.integers(n)

    # Minimum distance to any selected point
    min_dist_sq = np.sum((valid - valid[selected[0]])**2, axis=1)

    for i in range(1, k):
        # Select point farthest from its nearest selected point
        selected[i] = np.argmax(min_dist_sq)
        # Update minimum distances
        new_dist_sq = np.sum((valid - valid[selected[i]])**2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, new_dist_sq)

    return valid[selected]

def descale(x, mask_val, norm_res, norm_bounds):
    m_invalid = (x == mask_val)
    x = x.astype(np.float64)
    x[m_invalid] = np.nan
    x /= norm_res - 1
    x = x * (norm_bounds[1] - norm_bounds[0]) + norm_bounds[0]
    return x

if __name__=="__main__":
    out_zarr_path = Path("data/store/rxburn_new.zarr")
    zgrp = zarr.open(out_zarr_path, mode="a")

    overwrite = False
    #point_fraction = 1/10
    point_fractions = [
        (7, 1/5),
        (5, 1/2),
        (3, 1/2),
        ]
    seed = 200007221750

    wspd_wdir_feats = [
        ("wspd10m", "wdir10m"),
        ("wspd80m", "wdir80m"),
        ]
    num_wdir_bins = 16

    """ ------------( end normal configuration )------------ """

    wdir_bin_width = 360 / num_wdir_bins

    mask_val = zgrp.attrs["gefs"]["mask_val"]
    norm_res = zgrp.attrs["gefs"]["norm_res"]
    norm_bounds = zgrp.attrs["gefs"]["norm_bounds"]

    for rk in zgrp["regions"].keys():
        new_wind_ixs = False
        has_wind = "wind_points" in zgrp[f"/regions/{rk}"].keys()
        if overwrite or not has_wind:
            if has_wind:
                del zgrp[f"/regions/{rk}/wind_points"]
            lat = zgrp[f"/regions/{rk}/latitude"][...]
            lon = zgrp[f"/regions/{rk}/longitude"][...]
            m_valid = zgrp[f"/regions/{rk}/m_valid"][...]
            zoom_levels = np.full(m_valid.shape, -1, np.int16)

            m_cur = m_valid.copy()
            m_any = np.full(m_valid.shape, False)
            for i,(zl,frac) in enumerate(point_fractions):
                ix_sel = sparse_sample(m_cur, frac, seed)
                if i == 0:
                    plats = lat[ix_sel[...,0],ix_sel[...,1]][...,None]
                    plons = lon[ix_sel[...,0],ix_sel[...,1]][...,None]
                    m_any[ix_sel[...,0],ix_sel[...,1]] = True
                zoom_levels[ix_sel[...,0],ix_sel[...,1]] = zl
                m_cur = np.full(m_valid.shape, False)
                m_cur[ix_sel[...,0],ix_sel[...,1]] = True

            wpoints = np.concatenate([
                np.argwhere(m_any),
                zoom_levels[m_any][...,None],
                lat[m_any][...,None],
                lon[m_any][...,None],
                ], axis=-1)

            '''
            ix_sel = sparse_sample(m_valid, point_fraction, seed)
            plats = lat[ix_sel[...,0],ix_sel[...,1]][...,None]
            plons = lon[ix_sel[...,0],ix_sel[...,1]][...,None]
            wpoints = np.concatenate([
                ix_sel.astype(np.float64),
                plats.astype(np.float64),
                plons.astype(np.float64),
                ], axis=-1)
            '''

            zgrp[f"/regions/{rk}"].create_array("wind_points", data=wpoints)
            new_wind_ixs = True

        ix_sel = zgrp[f"/regions/{rk}/wind_points"][...,:2].astype(int)

        for dstr in zgrp[f"/regions/{rk}/runs"].keys():
            zrun = zgrp[f"/regions/{rk}/runs/{dstr}"]

            if "wind_vecs" in zrun.keys():
                if not overwrite and not new_wind_ixs:
                    continue
                del zrun["wind_vecs"]
            zrun.create_group("wind_vecs")

            for wix,(wsk,wdk) in enumerate(wspd_wdir_feats):
                #fix_s = zgrp.attrs["gefs"]["labels"]["feats"].index(wsk)
                fix_d = zgrp.attrs["gefs"]["labels"]["feats"].index(wdk)

                #xs = zrun["temporal"][fix_s][...,ix_sel[...,0],ix_sel[...,1]]
                xd = zrun["temporal"][fix_d][...,ix_sel[...,0],ix_sel[...,1]]

                #xs = descale(
                #    x=xs,
                #    mask_val=mask_val,
                #    norm_res=norm_res,
                #    norm_bounds=norm_bounds[wsk]["default"],
                #    )

                ## (ensemble, timestep, point)
                xd = descale(
                    x=xd,
                    mask_val=mask_val,
                    norm_res=norm_res,
                    norm_bounds=norm_bounds[wdk]["default"],
                    )

                xd_shift = (xd + wdir_bin_width / 2) % 360
                bin_ixs = np.floor(xd_shift / wdir_bin_width).astype(int)
                bin_centers = np.arange(num_wdir_bins) * wdir_bin_width

                #print(rk, dstr, xs.shape, xd.shape, bin_centers.shape)

                xd_bin = np.full(
                    (num_wdir_bins, xd.shape[1], xd.shape[2]),
                    0,
                    np.uint16,
                    )

                for i in range(xd.shape[2]):
                    for j in range(xd.shape[1]):
                        for k in range(xd.shape[0]):
                            xd_bin[bin_ixs[k,j,i], j, i] += 1

                zrun["wind_vecs"].create_array(wdk, data=xd_bin)
    print("finished")
