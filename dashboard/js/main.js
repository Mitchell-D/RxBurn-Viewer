import { Map } from "./Map.js";
//import { MenuDate } from "./menu_date.js";
//import { MenuFeat } from "./menu_feat.js";
import { ColorBar } from "./ColorBar.js";
import { Menu } from "./Menu.js";
import { DualRangeSlider } from "./DualRangeSlider.js";
import { KeyedTable } from "./KeyedTable.js";
import { GEFSRasterBuffer } from "./GEFSRasterBuffer.js";
import { BufferSlider } from "./BufferSlider.js";
import { TimeSeries } from "./TimeSeries.js";
//import { vector_anchors, vector_styles, map_anchors } from "./map_styles.js";
import {
    vector_anchors, vector_styles, map_anchors,
    highlight_anchors, highlight_styles,
} from "./map_styles.js";
import { RegionMapForm } from "./RegionMapForm.js";
//import { MenuPoly } from "./menu_pgroup.js";
//import { MenuRaster } from "./menu_raster.js";
//import { ColorMap } from "./color_map.js";
//import {datestring_to_date,date_to_datestring,format_date} from "./utils.js";
//import { default as init_wasm } from "./wasm/wasm_cmap.js";

// more emphatic variable names for modules
//const RASTER = Raster;
//const COLOR = ColorMap
//const FMENU = MenuFeat;
//const DMENU = MenuDate;
//const PMENU = MenuPoly;
//const RMENU = MenuRaster;

const state = {
    dom:{
        text_main_feat:"main_header_text",
        text_main_date:"main_date_text",
        color_mode_button:"color_mode_button",
        color_mode_css:"color_mode_css",
        main_map_container:"main_map_container",
        region_menu_container:"dd_region_name",
        region_menu_button:"dd_button_region_name",
        itime_menu_container:"menu_container_itime",
        feat_menu:"menu_container_feat",
        windvec_menu:"menu_container_windvec",
        metric_menu_value:"menu_container_metric_value",
        metric_menu_spread:"menu_container_metric_spread",
        cmap_dropdown:"dd_cmap_name",
        cmap_dropdown_button:"dd_button_cmap",
        cbar_container:"cbar_container",
        mask_table:"mask_threshold_table",
        mask_update_button:"button_update_mask",
        mask_display_button:"button_display_mask",
        buffer_slider_container:"main_container_buffer_slider",
        vector_toggle_container:"main_container_vector_toggle",
        region_map_canvas_container:"region_map_canvas_container",
        fig_stats_container:"fig_stats_container",
        fig_stats_label_variable:"fig_stats_label_variable",
        fig_stats_label_location:"fig_stats_label_location",

        buffer_button_prev:"buffer_button_prev",
        buffer_button_next:"buffer_button_next",
        buffer_button_toggle:"buffer_button_toggle",
        buffer_input_framedelay:"buffer_input_framedelay",

        cmap_slider_container_id:"cmap_slider_row",
        threshold_slider_container_id:"threshold_slider_row",

        tpl_cbar:"vertical_cbar_template",
        tpl_menu_flex_button:"menu_flex_button_temp",
        tpl_menu_button:"menu_button_temp",
        tpl_menu_dropdown:"dropdown_temp",
        tpl_buffer_slider:"buffer_slider_template",
        tpl_toggle_button:"toggle_button_template",

        button_cmap_settings:"button_cmap_settings",
        button_map_feats:"button_map_feats",
        //pgroup_menu:"menu_container_pgroup",
        //date_picker:"buffer_date_range",
    },
    sel:{
        region:8,
        feat:"temp",
        metric:"mean",
        itime:null,
        vtime:null,
        windvec:"windvec10m",
        //vix:null,
        vix:0,
        cmin:null, // minimum value bound for color map
        cmax:null, // minimum value bound for color map
        vmin:null, // minimum value bound for threshold
        vmax:null, // minimum value bound for threshold
        cmap:null,
        mask:[],
        global_mask_active:false,
        //pgroup:"fulldomain",
        //poly:"fulldomain_0",
        //t0:null,
        //tf:null,
    },
    // promises for current array and mask loaded in WASM
    cur:{
        array:null,
        mask:null,
    },
    urls:{
        raster:"api/gefs/raster",
        menu:"api/gefs/menu",
        cmaps:"api/cmaps",
        vtimes:"api/gefs/vtimes",
        vectors:"api/vector",
        wind_vecs:"api/gefs/wind_vecs",
        dark_mode:"dark_mode.css",
        light_mode:"light_mode.css",
        map_glyphs:"https://fonts.openmaptiles.org/{fontstack}/{range}.pbf",
        region_map_raster:"api/regionmap/raster",
        region_map_borders:"api/regionmap/borders",
        pixel:"api/gefs/pixel",
        plots:"api/plots",
        wind_barb_img:"images/wind_barb_{spd}.png"
    },
    labels:{
        regions:null,
        feats:null,
        metrics:null,
        spread_metrics:null,
        itimes:null,
    },
    long_labels:{
        regions:null,
        feats:null,
        metrics:null,
        units:null,
    },
    short_labels:{
        regions:null,
        feats:null,
        metrics:null,
        units:null,
    },
    vtimes:null, // maps regions to itimes to vtimes as YYYYmmddHH
    regions:null, // maps region numbers to dimensions and coord bounds
    nvtimes:null, // number of valid times per forecast run
    norm:{
        bounds:null,
        resolution:null,
        mask:null,
    },
    cmap:{
        arrays:null,
        default_bounds:null,
        options:null,
        resolution:null,
    },

    main_cbar:{
        orientation:"vertical",
        nticks:8,
        tick_size:5,
        tick_padding:2,
    },

    vector_toggle_state:null,
    vectors:null,

    wind_vecs:{},
    wind_vecs_queue:[],
    max_wind_vecs:6, // maximum number of entries allowed (to preserve memory)

    // degree bounds around selected domain within which to allow panning
    map_bounds_buffer:[6, 6],

    mask_table_header_labels:[
        "Variable",
        "Metric",
        "Min",
        "Max",
        "Delete",
    ],

    // keep track of whether the feature or metric is in the process of
    // changing so that the subsequent color map and slider updates don't
    // trigger a redundant array request.
    feat_or_metric_changing:false,

    // maximum number of arrays to allow in the buffer at once
    max_num_arrays:15,

    // milliseconds between rendering updates to chill rapid buffering
    render_cooldown_ms:50,

    region_map_form: {
        raster:null,
        borders:null,
        width:null,
        height:null,
        mask_val:null,
        highlight_color:[222,141,111,255],
    },
    cur_stats_data:null,
}

// make a promise for when the DOM is loaded
const dom_ready = new Promise(resolve => {
  if (document.readyState === "loading") {
    document.addEventListener('DOMContentLoaded', resolve);
  } else {
    resolve();
  }
});

let MAP = null; // main map
let MENU_REGION = null; // init time menu
let MENU_ITIME = null; // init time menu
let MENU_FEAT = null; // feature button menu
let MENU_METRIC = null; // metric button menu
let MENU_CSLIDER = null; // color map slider forms
let MENU_TSLIDER = null; // threshold slider forms
let MENU_CMAP = null; // color map name forms
let MAIN_CBAR = null;
let MENU_TTABLE = null; // threshold table
let RASTER_BUFFER = null;
let BUFFER_SLIDER = null;
let MAP_REGION = null; // region map form
let PLOT_STATS = null;
let MENU_WINDVEC = null;

function fmt_date_string(dstr) {
    const s = `${dstr.slice(0,4)}-${dstr.slice(4,6)}-${dstr.slice(6,8)}`;
    if (dstr.length > 8) {
        return s + ` ${dstr.slice(8,10)}z`;
    }
    return s;
}

function update_main_labels() {
    const tmf = document.getElementById(state.dom.text_main_feat);
    const tmd = document.getElementById(state.dom.text_main_date);

    tmf.textContent = state.long_labels.feats[state.sel.feat]
        + " " + state.short_labels.metrics[state.sel.metric]
        + ` (${state.short_labels.units[state.sel.feat]})`;
    if (state.sel.vtime !== null) {
        tmd.textContent = fmt_date_string(state.sel.vtime);
    }
}

// explicitly unpack metadata so there's no ambiguity
const meta_loaded = fetch(state.urls.menu)
    .then(r => r.json())
    .then(r => {
        state.labels.regions = r["labels"]["regions"];
        state.labels.feats = r["labels"]["feats"];
        state.labels.metrics = r["labels"]["metrics"];
        state.labels.spread_metrics = r["labels"]["spread_metrics"];
        state.labels.itimes = r["labels"]["itimes"];
        state.labels.vgroups = r["labels"]["vgroups"];

        state.regions = r["regions"];

        state.nvtimes = r["nvtimes"];

        state.norm.bounds = r["norm_bounds"];
        state.norm.resolution = r["norm_res"];
        state.norm.mask = r["mask_val"];

        state.long_labels.regions = r["long_labels"]["regions"];
        state.long_labels.feats = r["long_labels"]["feats"];
        state.long_labels.metrics = r["long_labels"]["metrics"];
        state.long_labels.units = r["long_labels"]["units"];

        state.short_labels.regions = r["short_labels"]["regions"];
        state.short_labels.feats = r["short_labels"]["feats"];
        state.short_labels.metrics = r["short_labels"]["metrics"];
        state.short_labels.units = r["short_labels"]["units"];

        state.region_map_form.width = r["region_map_form"]["width"];
        state.region_map_form.height = r["region_map_form"]["height"];
        state.region_map_form.mask_val = r["region_map_form"]["mask_val"];

        state.vector_toggle_state = r["vector_toggle_state"];
        console.log(state.vector_toggle_state);

        state.vectors = {};
        for (const v of state.labels.vgroups){
            state.vectors[v] = {};
            for (const r of state.labels.regions) {
                state.vectors[v][r] = null;
            }
        }

        // go ahead and set the default itime so the first raster request can
        // issue after this promise resolves. Other fields are global defaults.
        const last_ix = state.labels.itimes[state.sel.region].length - 1
        state.sel.itime = state.labels.itimes[state.sel.region][last_ix];
        update_main_labels();
    });

const region_map_forms_ready = Promise.all([
    fetch(state.urls.region_map_raster).then((r) => r.arrayBuffer()),
    fetch(state.urls.region_map_borders).then((r) => r.arrayBuffer()),
    meta_loaded,
]).then(r => {
    state.region_map_form.raster = new Uint8Array(r[0]);
    state.region_map_form.borders = new Uint8Array(r[1]);
    MAP_REGION = new RegionMapForm({
        canvas_container:state.dom.region_map_canvas_container,
        width:state.region_map_form.width,
        height:state.region_map_form.height,
        pixel_ids:state.region_map_form.raster,
        display_array:state.region_map_form.borders,
        //default_id:state.labels.regions.indexOf(state.sel.region),
        default_id:state.sel.region,
        mask_val:state.region_map_form.mask_val,
        highlight_color:state.region_map_form.highlight_color,
    });

    // no circular dependency here since MAP_REGION terminates when the
    // same value is selected again.
    MAP_REGION.subscribe(new_region => {
        if (new_region == -1) return;
        MENU_REGION.select(new_region);
    });

    MENU_REGION.subscribe(new_region => {
        if (new_region == -1) return;
        MAP_REGION.set_id(state.sel.region);
    });
})

const cmaps_loaded = fetch(state.urls.cmaps)
    .then(r => r.json())
    .then(r => {
        //state.cmap.arrays = r["cmaps"];
        state.cmap.default_bounds = r["default_bounds"];
        state.cmap.default_name = r["default_name"];
        //state.cmap.slices = r["slices"];
        state.cmap.options = r["options"];
        state.cmap.resolution = r["resolution"];

        state.cmap.arrays = {};
        for (const i in r["slices"]) {
            const [ix0,ixf] = r["slices"][i];
            const ck = r["options"][i];
            state.cmap.arrays[ck] = new Uint8ClampedArray(
                r["cmaps"].slice(ix0,ixf));
        }
    });

const vtimes_loaded = fetch(state.urls.vtimes)
    .then(r => r.json())
    .then(r => { state.vtimes = r; })
    .then(async () => {
        BUFFER_SLIDER = new BufferSlider({
            container_id:state.dom.buffer_slider_container,
            template_id:state.dom.tpl_buffer_slider,
            subscription_cooldown:state.render_cooldown_ms,
            playback_forms:{
                btn_prev:state.dom.buffer_button_prev,
                btn_next:state.dom.buffer_button_next,
                btn_toggle:state.dom.buffer_button_toggle,
                input_delay:state.dom.buffer_input_framedelay,
            },
        });
        // make sure the selected itime is defined before proceeding
        await meta_loaded;
        BUFFER_SLIDER.update(state.vtimes[state.sel.region][state.sel.itime]);
    });

const plots_loaded = fetch(state.urls.plots)
    .then(r => r.json())
    .then(r => {
        PLOT_STATS = new TimeSeries({
            container_id:state.dom.fig_stats_container,
            layout:r["stats"]["layout"],
            legends:r["stats"]["legends"],
            elements:r["stats"]["elements"],
            time_template:"%Y%m%d%H",
        });
        console.log("initialized time series");
    });

// initialize the map
const map_started = Promise.all([dom_ready, meta_loaded])
    .then(() => {
        const mcon = document.getElementById(state.dom.main_map_container)
        MAP = new Map({
            map_container:mcon,
            map_anchors:map_anchors,
            glyphs_url:state.urls.map_glyphs,
            pixel_marker_anchor:highlight_anchors["pixel"],
            pixel_marker_layers:highlight_styles["pixel"],
            click_scope:"pixel",
        });
        MAP.set_region({
            bbox:[
                state.regions[state.sel.region]["lon_bounds"][0],
                state.regions[state.sel.region]["lat_bounds"][0],
                state.regions[state.sel.region]["lon_bounds"][1],
                state.regions[state.sel.region]["lat_bounds"][1],
            ],
            bounds_buffer:state.map_bounds_buffer,
            raster_width:state.regions[state.sel.region]["width"],
            raster_height:state.regions[state.sel.region]["height"],
        });
        const wind_barb_reqs = [];
        for (let i = 0; i <= 150 ; i = i + 5) {
            wind_barb_reqs.push(MAP.register_image({
                name:`img_windbarb_${i}`,
                image_url:state.urls.wind_barb_img.replace("{spd}", i),
            }));
        }
        Promise.all(wind_barb_reqs).then(() => { update_wind_vecs(); });
    });

let windvec_sources_ready = null;
function ensure_windvec_sources() {
    if (!windvec_sources_ready) {
        const empty_fc = {type:"FeatureCollection", features:[]};
        windvec_sources_ready = Promise.all([
            MAP.add_geojson({
                name:"windvec10m",
                data:empty_fc,
                layers:vector_styles["windvec10m"],
                anchor:vector_anchors["windvec"],
            }),
            MAP.add_geojson({
                name:"windvec80m",
                data:empty_fc,
                layers:vector_styles["windvec80m"],
                anchor:vector_anchors["windvec"],
            }),
        ]).catch((err) => {
            windvec_sources_ready = null;
            throw err;
        });
    }
    return windvec_sources_ready
}

function format_windvec_timesteps(raw_json) {
    //const nbins = raw_json["nbins"];
    const locs = raw_json["locs"];
    const zlvls = raw_json["zlvls"];
    const wv = {"windvec10m":[], "windvec80m":[]};
    console.log(raw_json);
    for (let tix = 0 ; tix < raw_json["wdir"]["wdir10m"].length ; tix++) {
        wv["windvec10m"].push({
            type:"FeatureCollection",
            features:locs.map((pt,lix) => ({
                type:"Feature",
                geometry:{
                    type:"Point",
                    coordinates:[pt[1], pt[0]],
                },
                properties:{
                    UID:`wv10m_${lix}_${tix}`,
                    id:`wv10m_${lix}_${tix}`,
                    //dir:raw_json["wdir"]["wdir10m"][tix][lix] * nbins,
                    dir:raw_json["wdir"]["wdir10m"][tix][lix],
                    spd:raw_json["wspd"]["wspd10m"][tix][lix],
                    zlvl:zlvls[lix],
                },
            })),
        });
        wv["windvec80m"].push({
            type:"FeatureCollection",
            features:locs.map((pt,lix) => ({
                type:"Feature",
                geometry:{
                    type:"Point",
                    coordinates:[pt[1], pt[0]],
                },
                properties:{
                    UID:`wv80m_${lix}_${tix}`,
                    id:`wv80m_${lix}_${tix}`,
                    //dir:raw_json["wdir"]["wdir80m"][tix][lix] * nbins,
                    dir:raw_json["wdir"]["wdir80m"][tix][lix],
                    spd:raw_json["wspd"]["wspd80m"][tix][lix],
                    zlvl:zlvls[lix],
                },
            })),
        });
    }
    console.log(wv);
    return wv;
}

async function update_wind_vecs() {
    const k = `/${state.sel.region}/${state.sel.itime}`;

    if (state.wind_vecs[k]) {
        // promote the current request in the queue if it already exists
        const rix = state.wind_vecs_queue.indexOf(k);
        state.wind_vecs_queue.push(state.wind_vecs_queue.splice(rix, 1)[0]);
    } else {
        // if this request overflows the queue, remove the least recently used
        if (state.wind_vecs_queue.length >= state.max_wind_vecs) {
            const rm_k = state.wind_vecs_queue.shift();
            delete state.wind_vecs[rm_k];
        }

        // add the new wind vector configuration to the queue
        state.wind_vecs_queue.push(k);

        // make sure the sources exist, request the data, and format it.
        const u = state.urls.wind_vecs + k;
        state.wind_vecs[k] = (async () => {
            const [res] = await Promise.all([
                fetch(u),
                ensure_windvec_sources(),
            ]);

            if (!res.ok) {
                throw new Error(`Failed to fetch wind vecs: ${res.status}`);
            }
            const raw_json = await res.json();
            return format_windvec_timesteps(raw_json);
        })().catch((err) => {
            // remove failed requests to enable re-try
            delete state.wind_vecs[k];
            const ix_bad = state.wind_vecs_queue.indexOf(k);
            if (ix_bad !== -1) state.wind_vecs_queue.splice(ix_bad, 1);
            throw err;
        });
    }

    const wv = await state.wind_vecs[k];

    // bail if user changed selection while asynchronous
    if (`/${state.sel.region}/${state.sel.itime}` !== k) return;

    // update the geojsons with the currently-selected timestep's data.
    await Promise.all([
        MAP.update_geojson({
            name:"windvec10m",
            data:wv["windvec10m"][state.sel.vix],
        }),
        MAP.update_geojson({
            name:"windvec80m",
            data:wv["windvec80m"][state.sel.vix],
        }),
    ]);

    for (const s of ["windvec10m", "windvec80m"]) {
        MAP.set_vector_visibility({
            substring:s,
            visible:state.sel.windvec === s,
        });
    }
}


async function set_current_winds() {
    const k = `/${state.sel.region}/${state.sel.itime}`
    if (state.wind_vecs[k] === undefined) {
        return;
    }
    const wv = await state.wind_vecs[k];
    if (`/${state.sel.region}/${state.sel.itime}` !== k) return;
    await Promise.all([
        MAP.update_geojson({
            name:"windvec10m",
            data:wv["windvec10m"][state.sel.vix],
        }),
        MAP.update_geojson({
            name:"windvec80m",
            data:wv["windvec80m"][state.sel.vix],
        }),
    ]);
}

// load the GEFS menu
const menu_forms_initialized = Promise.all([dom_ready, meta_loaded])
    .then(r => {
        const cmbtn = document.getElementById(state.dom.color_mode_button);
        const ccss = document.getElementById(state.dom.color_mode_css);
        cmbtn.addEventListener("click", (e) => {
            const cur_mode = e.target.getAttribute("mode");
            if (cur_mode === "dark") {
                ccss.href = state.urls.light_mode;
                e.target.setAttribute("mode", "light");
                e.target.innerText = "Use Dark Mode";
            } else {
                ccss.href = state.urls.dark_mode;
                e.target.setAttribute("mode", "dark");
                e.target.innerText = "Use Light Mode";
            }
        });

        // initialize region menu
        MENU_REGION = new Menu({
            container_id:state.dom.region_menu_container,
            button_template_id:state.dom.tpl_menu_dropdown,
            labels:state.labels.regions,
            defaults:state.sel.region,
            initial_conditions:[],
            long_labels:state.long_labels.regions,
            class_active:"btn-primary",
            class_inactive:"btn-secondary",
        });
        const mrbtn = document.getElementById(state.dom.region_menu_button);
        mrbtn.textContent = state.long_labels.regions[state.sel.region];

        const itdef = {};
        for (const r of state.labels.regions) {
            const last_ix = state.labels.itimes[r].length - 1
            itdef[r] = state.labels.itimes[r][last_ix];
        }
        MENU_ITIME = new Menu({
            container_id:state.dom.itime_menu_container,
            button_template_id:state.dom.tpl_menu_flex_button,
            labels:state.labels.itimes,
            defaults:itdef,
            initial_conditions:[state.sel.region],
            class_active:"btn-primary",
            class_inactive:"btn-secondary",
        })

        // initialize feature menu
        MENU_FEAT = new Menu({
            container_id:state.dom.feat_menu,
            button_template_id:state.dom.tpl_menu_button,
            labels:state.labels.feats,
            defaults:state.sel.feat,
            initial_conditions:[],
            long_labels:state.long_labels.feats,
            class_active:"btn-primary",
            class_inactive:"btn-secondary",
        });

        // initialize metric menu
        // for now, assume all feats have all metrics, though the menu
        // class is general enough to handle complex nesting
        const metric_menu_labels = {}
        for (const l of state.labels.feats) {
            metric_menu_labels[l] = state.labels.metrics;
        }
        // condition the container for buttons on whether or not they
        // are spread metrics
        const metric_container_ids = {}
        for (const l of state.labels.metrics) {
            metric_container_ids[l] = state.labels.spread_metrics.includes(l)
                ? state.dom.metric_menu_spread : state.dom.metric_menu_value;
        }
        MENU_METRIC = new Menu({
            container_id:metric_container_ids,
            button_template_id:state.dom.tpl_menu_button,
            labels:metric_menu_labels,
            defaults:state.sel.metric,
            initial_conditions:[state.sel.feat],
            long_labels:state.long_labels.metrics,
            class_active:"btn-primary",
            class_inactive:"btn-secondary",
        });

        MENU_WINDVEC = new Menu({
            container_id:state.dom.windvec_menu,
            button_template_id:state.dom.tpl_menu_button,
            labels:["none", "windvec10m", "windvec80m"],
            defaults:state.sel.windvec,
            initial_conditions:[],
            long_labels:{
                "none":"None",
                "windvec10m":"10m Winds",
                "windvec80m":"80m Winds",
            },
            class_active:"btn-primary",
            class_inactive:"btn-secondary",
        });

        MENU_REGION.subscribe((new_region) => {
            // awkward way of handling loading new selected vector groups
            // when the region changes
            if (MAP !== null) {
                MAP.set_vector_visibility({
                    substring:`region-${state.sel.region}`,
                    visible:false,
                });
            }
            state.sel.region = new_region;

            //update_wind_vecs();

            if (MAP !== null) {
                const tbc = document.getElementById(
                    state.dom.vector_toggle_container);
                for (const cb of tbc.children) {
                    if (cb.classList.contains("btn-primary")) {
                        cb.click();
                        cb.click();
                    }
                }
            }
            const mrbtn = document.getElementById(
                state.dom.region_menu_button);
            mrbtn.textContent = state.long_labels.regions[state.sel.region];
            console.log("new region:", new_region);
        });

        // subscribe the metric menu to update based on the feat menu
        MENU_FEAT.subscribe((new_feat) => {
            // main state needs to be the first to update so that subscribers
            // to the metric menu can be provided an up-to-date feat state
            state.sel.feat = new_feat;
            console.log("new feat:", new_feat);
            MENU_METRIC.update([new_feat]);
        });
        // set subscriptions to menu (and by extension feat) changes
        MENU_METRIC.subscribe((new_metric) => {
            state.sel.metric = new_metric;
            state.feat_or_metric_changing = true;
            update_main_labels();
            console.log("new metric:", new_metric);
        });
        MENU_ITIME.subscribe((new_itime) => {
            state.sel.itime = new_itime;
            update_wind_vecs();
            console.log("new itime", new_itime);
        });

        MENU_WINDVEC.subscribe((new_wv) => {
            state.sel.windvec = new_wv;
            console.log("new windvec", new_wv);

            if (MAP !== null) {
                for (const s of ["windvec10m", "windvec80m"]) {
                    MAP.set_vector_visibility({
                        substring:s,
                        visible:new_wv === s,
                    });
                }
            }
        });
    });

const sliders_initialized = Promise.all([
    dom_ready, menu_forms_initialized, cmaps_loaded])
    .then(() => {
        // initialize the color map slider menu
        MENU_CSLIDER = new DualRangeSlider({
            target_container_id:state.dom.cmap_slider_container_id,
            extrema:state.norm.bounds,
            defaults:state.cmap.default_bounds,
            initial_conditions:[state.sel.feat, state.sel.metric],
        });
        state.sel.cmin = MENU_CSLIDER.min_val_bnd;
        state.sel.cmax = MENU_CSLIDER.max_val_bnd;

        // initialize the threshold slider menu
        MENU_TSLIDER = new DualRangeSlider({
            target_container_id:state.dom.threshold_slider_container_id,
            extrema:state.norm.bounds,
            defaults:structuredClone(state.norm.bounds),
            initial_conditions:[state.sel.feat, state.sel.metric],
        });
        state.sel.tmin = MENU_TSLIDER.min_val_bnd;
        state.sel.tmax = MENU_TSLIDER.max_val_bnd;

        const cmap_options = {};
        for (const fk of state.labels.feats) {
            cmap_options[fk] = {};
            for (const mk of state.labels.metrics) {
                cmap_options[fk][mk] = state.cmap.options;

            }
        }
        MENU_CMAP = new Menu({
            container_id:state.dom.cmap_dropdown,
            button_template_id:state.dom.tpl_menu_dropdown,
            labels:cmap_options,
            defaults:state.cmap.default_name,
            initial_conditions:[state.sel.feat, state.sel.metric],
            long_labels:{},
            class_active:"btn-primary",
            class_inactive:"btn-secondary",
        });
        state.sel.cmap = MENU_CMAP.current_value;

        MENU_TTABLE = new KeyedTable({
            table_id:state.dom.mask_table,
            header_labels:state.mask_table_header_labels,
        });
        const tbtn = document.getElementById(state.dom.mask_update_button);
        tbtn.addEventListener("click", () => {
            MENU_TTABLE.update_row({
                key:[state.sel.feat, state.sel.metric],
                min:state.sel.tmin,
                max:state.sel.tmax,
            });
        });

        const mdbtn = document.getElementById(state.dom.mask_display_button);
        mdbtn.addEventListener("click", () => {
            if (state.sel.global_mask_active) {
                state.sel.global_mask_active = false;
                mdbtn.innerText = "Show Global Mask";
            } else {
                if (state.sel.mask.length === 0) return;
                console.log("getting mask");
                state.sel.global_mask_active = true;
                mdbtn.innerText = "Hide Global Mask";
            }
        });

        MAIN_CBAR = new ColorBar({
            container_id:state.dom.cbar_container,
            template_id:state.dom.tpl_cbar,
            orientation:state.main_cbar.orientation,
            nticks:state.main_cbar.nticks,
            tick_size:state.main_cbar.tick_size,
            tick_padding:state.main_cbar.tick_padding,
        });

        MENU_TSLIDER.subscribe((tmin, tmax) => {
            state.sel.tmin = tmin;
            state.sel.tmax = tmax;
        })

        // set subscriptions to menu (and by extension feat) changes
        MENU_METRIC.subscribe((new_metric) => {
            // new metric runs any time a new feature is selected too since
            // it is conditioned on the feat menu.
            MENU_CSLIDER.set_new_conditions([state.sel.feat,state.sel.metric]);
            MENU_TSLIDER.set_new_conditions([state.sel.feat,state.sel.metric]);
        });

        // set subscriptions to color map bounds changes
        MENU_CSLIDER.subscribe((cmin,cmax) => {
            state.sel.cmin = cmin;
            state.sel.cmax = cmax;
            console.log("new cslider settings");
            MAIN_CBAR.draw({
                cbar:state.cmap.arrays[state.sel.cmap].slice(0,-4),
                vmin:state.sel.cmin,
                vmax:state.sel.cmax,
                nticks:state.main_cbar,
                new_image:false,
            });
        });

        // set subscriptions to threshold bounds changes
        MENU_TSLIDER.subscribe((vmin,vmax) => {
            console.log("new tslider settings");
            state.sel.vmin = vmin;
            state.sel.vmax = vmax;
        });

        MENU_METRIC.subscribe((new_metric) => {
            console.log("new metric");
            MENU_CMAP.update([state.sel.feat, state.sel.metric]);
        });
        const cmap_btn = document.getElementById(
            state.dom.cmap_dropdown_button);
        cmap_btn.textContent = MENU_CMAP.current_value;
        MENU_CMAP.subscribe((new_cmap) => {
            state.sel.cmap = new_cmap;
            console.log("new cmap");
            cmap_btn.textContent = new_cmap;
            MAIN_CBAR.draw({
                cbar:state.cmap.arrays[state.sel.cmap].slice(0,-4),
                vmin:state.sel.cmin,
                vmax:state.sel.cmax,
                nticks:state.main_cbar.nticks,
                new_image:true,
            });
        });

        MAIN_CBAR.draw({
            cbar:state.cmap.arrays[state.sel.cmap].slice(0,-4),
            vmin:state.sel.cmin,
            vmax:state.sel.cmax,
            nticks:state.main_cbar.nticks,
            new_image:true,
        });

    });

const map_regions_bound = Promise.all([map_started, menu_forms_initialized])
    .then(() => {
        MENU_REGION.subscribe((new_region) => {
            MAP.set_region({
                bbox:[
                    state.regions[state.sel.region]["lon_bounds"][0],
                    state.regions[state.sel.region]["lat_bounds"][0],
                    state.regions[state.sel.region]["lon_bounds"][1],
                    state.regions[state.sel.region]["lat_bounds"][1],
                ],
                bounds_buffer:state.map_bounds_buffer,
                raster_width:state.regions[state.sel.region]["width"],
                raster_height:state.regions[state.sel.region]["height"],
            });
            MENU_ITIME.update([state.sel.region]);
        });
    });

const vector_toggles_active = map_regions_bound
    .then(() => {
        const tbc = document.getElementById(state.dom.vector_toggle_container);
        for (const v of state.labels.vgroups) {
            const tb = document.getElementById(state.dom.tpl_toggle_button)
                .content.querySelector(".toggle-button").cloneNode(true);
            const def_state = state.vector_toggle_state[v];
            tb.addEventListener("click", async () => {
                const now_active = tb.classList.contains("btn-secondary");
                tb.classList.toggle("btn-primary");
                tb.classList.toggle("btn-secondary");
                state.vector_toggle_state[v] = !state.vector_toggle_state[v];
                if (now_active) {
                    if (state.vectors[v][state.sel.region] === null) {
                        const u = state.urls.vectors
                            + `/${v}/${state.sel.region}`;
                        state.vectors[v][state.sel.region] = fetch(u)
                            .then(r => r.json())
                        const gj = await state.vectors[v][state.sel.region];
                        await MAP.add_geojson({
                            name:`region-${state.sel.region}_${v}`,
                            data:gj,
                            layers:vector_styles[v],
                            anchor:vector_anchors[v],
                        });
                    }
                }
                await MAP.set_vector_visibility({
                    substring:`region-${state.sel.region}_${v}`,
                    visible:now_active,
                });
            });
            tb.innerText = v;
            tbc.appendChild(tb);
            //console.log(v, state.sel.region, def_state);
            if (def_state) tb.click();
            //tb.classList.toggle("btn-primary", def_state);
            //tb.classList.toggle("btn-secondary", !def_state);
        }
    });

const map_click_active = Promise.all([map_regions_bound, sliders_initialized])
    .then(() => {
        // pgroup change and click scope logic here if added

        // set plot on map click
        MAP.subscribe(click => {
            let u = `/${state.sel.region}/${state.sel.feat}/`+state.sel.itime;
            let p = null;
            const lv = document.getElementById(
                state.dom.fig_stats_label_variable);
            const ll = document.getElementById(
                state.dom.fig_stats_label_location);
            lv.innerHTML = state.short_labels.feats[state.sel.feat]
                + ` (${state.short_labels.units[state.sel.feat]})`;
            if (click.type === "pixel") {
                u += `/${click.pxy}/${click.pxx}`;
                p = fetch(state.urls.pixel + u).then(r => r.json());
                const short_lat = `${click.lat}`.slice(0, 6);
                const short_lon = `${click.lon}`.slice(0, 7);
                ll.innerHTML = `(${short_lat}, ${short_lon})`;
            } else {
                console.error("pgroups not yet supported");
                /*
                u += `/${state.sel.pgroup}/${click.UID}`;
                p = fetch(state.urls.polygon + u).then(r => r.json());
                if (state.sel.pgroup === "states") {
                    ll.innerHTML = click.props.STATE
                        .replace(/\b\w/g, c => c.toUpperCase());
                } else if (state.sel.pgroup === "counties") {
                    const cty_str = click.props.NAME
                    const state_str = click.props.STATE
                        .replace(/\b\w/g, c => c.toUpperCase());
                    ll.innerHTML = `${cty_str}, ${state_str}`;
                }
                */
            }

            Promise.all([p, plots_loaded]).then(r => {
                state.cur_stats_data = r[0];
                if (r[0].length == 0) {
                    return;
                }
                PLOT_STATS.set_new_buffer({
                    dates:state.vtimes[state.sel.region][state.sel.itime],
                    data:state.cur_stats_data,
                });
            });


        });
    })

/*
const vectors_requestable = Promise.all([map_started, meta_loaded])
    .then(() => {
        for (const v of state.labels.vgroups) {
            if (state.vectors[v][state.sel.region] === null) {
                fetch(state.urls.vectors + `/${v}/${state.sel.region}`)
                    .then(r => r.json())
                    .then(r => { state.vectors[v][state.sel.region] = r });
            }
        }
    });
*/

function update_active_array() {
    // de-activate BUFFER_SLIDER as long as array or mask requests are
    // ongoing so that its subscriptions are only notified when the required
    // arrays are present in the RASTER_BUFFER
    if (BUFFER_SLIDER !== null) {
        BUFFER_SLIDER.set_active(false);
        BUFFER_SLIDER.update(state.vtimes[state.sel.region][state.sel.itime]);
    }
    if (MAP !== null) {
        MAP.reclick();
    }
    const {array, masks} = RASTER_BUFFER.update_array({
        array_request:{
            region:state.sel.region,
            feat:state.sel.feat,
            metric:state.sel.metric,
            itime:state.sel.itime,
        },
        width:state.regions[state.sel.region].width,
        height:state.regions[state.sel.region].height,
        ntimes:state.nvtimes,
    });
    state.cur.array = array;
    state.cur.mask = masks;
    return Promise.all([
        state.cur.array, state.cur.mask, vtimes_loaded
    ]).then(() => {
        console.log("setting buffer active");
        BUFFER_SLIDER.set_active(true);
    });
}
const buffer_initialized = meta_loaded.then(async ()=> {
    const rdims = {};
    for (const r in state.regions) {
        const {width, height} = state.regions[r];
        rdims[r] = {width:width, height:height, ntimes:state.nvtimes};
    }
    RASTER_BUFFER = new GEFSRasterBuffer({
        url_formatter:(a) => {
            return state.urls.raster
                + `/${a.region}/${a.feat}/${a.metric}/${a.itime}`;
        },
        max_num_arrays:state.max_num_arrays,
        region_dimensions:rdims,
        norm_bounds:state.norm.bounds,
        data_resolution:state.norm.resolution,
        mask_value:state.norm.mask,
    });
    await update_active_array()
});

const bind_array_requests = Promise.all([
    buffer_initialized, map_regions_bound, sliders_initialized,
]).then(() => {
    MENU_METRIC.subscribe(async () => {
        await update_active_array();
        state.feat_or_metric_changing = false;
    });
    MENU_ITIME.subscribe(update_active_array);
    MENU_REGION.subscribe(update_active_array);
    MENU_TTABLE.subscribe((rows) => {
        state.sel.mask = rows;
        RASTER_BUFFER.update_mask(rows);
    });
});

async function new_active_rgb() {
    await state.cur.array;
    const arr = await RASTER_BUFFER.get_rgb({
        itime:state.sel.itime,
        region:state.sel.region,
        feat:state.sel.feat,
        metric:state.sel.metric,
        time_index:state.sel.vix,
        cmap:state.cmap.arrays[state.sel.cmap],
        threshold_bounds:{
            min:state.sel.tmin,
            max:state.sel.tmax,
        },
        cmap_bounds:{
            min:state.sel.cmin,
            max:state.sel.cmax,
        },
    });
    const rgb = new ImageData(
        new Uint8ClampedArray(arr.buffer),
        state.regions[state.sel.region]["width"],
        state.regions[state.sel.region]["height"],
    );
    return rgb;
}

const render_ready = Promise.all([
    bind_array_requests, vtimes_loaded, map_regions_bound
])
    .then(() => {
        BUFFER_SLIDER.subscribe(async v => {
            state.sel.vtime = v.time;
            state.sel.vix = v.index;
            //console.log(v.index, v.time);
            //console.log("rendering from buffer slider");
            const rgb = new_active_rgb();
            update_main_labels();
            MAP.render(await rgb);
            set_current_winds();
            PLOT_STATS.set_active_index(state.sel.vix);
        });
        // relies on state being updated by previous subscription
        MENU_CSLIDER.subscribe(async v => {
            if (!state.feat_or_metric_changing) {
                const rgb = await new_active_rgb();
                MAP.render(rgb);
            }
        });
        // relies on state being updated by previous subscription
        MENU_TSLIDER.subscribe(async v => {
            if (!state.feat_or_metric_changing) {
                const rgb = await new_active_rgb();
                MAP.render(rgb);
            }
        });
        // relies on state being updated by previous subscription
        MENU_CMAP.subscribe(async v => {
            if (!state.feat_or_metric_changing) {
                const rgb = await new_active_rgb();
                MAP.render(rgb);
            }
        });
    });
