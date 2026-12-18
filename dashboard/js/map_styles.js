export const map_anchors = [
    {
        id: "background-layer",
        type: "background",
        paint: {
            "background-color": "#000000",
            "background-opacity":1,
        },
    },
    {
        id: "bottom-anchor",
        type: "background",
        layout: { visibility: "none" },
    },
    {
        id: "basemap-tiles",
        type: "raster",
        source: "basemap",
        paint: {
            "raster-opacity":.4,
            "raster-contrast": -0.2,
            "raster-saturation": -0.4,
        },
        //layout: {visibility: "none"},
    },
    {
        id: "raster-anchor",
        type: "background",
        layout: { visibility: "none" },
    },
    {
        id: "rivers-anchor",
        type: "background",
        layout: { visibility: "none" },
    },
    {
        id: "roads-anchor",
        type: "background",
        layout: { visibility: "none" },
    },
    {
        id: "forests-anchor",
        type: "background",
        layout: { visibility: "none" },
    },
    {
        id: "states-anchor",
        type: "background",
        layout: { visibility: "none" },
    },
    {
        id:"counties-anchor",
        type:"background",
        layout:{visibility:"none"},
    },
    {
        id: "places-anchor",
        type: "background",
        layout: { visibility: "none" },
    },
    {
        id: "windvec-anchor",
        type: "background",
        layout: { visibility: "none" },
    },
    {
        id: "pixel-highlight-anchor",
        type: "background",
        layout: { visibility: "none" },
    },
    {
        id: "top-anchor",
        type: "background",
        layout: { visibility: "none" },
    }
];

export const vector_anchors = {
    states:"states-anchor",
    rivers:"rivers-anchor",
    forests:"forests-anchor",
    counties:"counties-anchor",
    roads:"roads-anchor",
    places:"places-anchor",
    windvec:"windvec-anchor",
};

export const highlight_anchors = {
    pixel:"pixel-highlight-anchor",
}

export const vector_styles = {
    states:[
        {
            name:"core",
            type:"line",
            paint:{
                "line-color":"#2a2c2e",
                "line-opacity":1,
                "line-width":2,
            },
        },
        {
            name:"case",
            type:"line",
            paint:{
                "line-color":"#d0d0d1",
                "line-opacity":1,
                "line-width":3,
            },
        },
        {
            name:"fill",
            type:"fill",
            paint:{
                "fill-color": "#f0d099",
                "fill-opacity": 0.0 // invisible but clickable
            },
        },
    ],
    counties:[
        {
            name:"core",
            type:"line",
            paint:{
                "line-color":"#3f4245",
                "line-opacity":.3,
                "line-width":.75,
            },
        },
        {
            name:"case",
            type:"line",
            paint:{
                "line-color":"#d0d0d1",
                "line-opacity":.3,
                "line-width":1.25,
            },
        },
        {
            name:"fill",
            type:"fill",
            paint:{
                "fill-color": "#f0d099",
                "fill-opacity": 0.0 // invisible but clickable
            },
        },
    ],
    forests:[
        {
            name:"core",
            type:"line",
            paint:{
                "line-color":"#24783a",
                "line-opacity":1,
                "line-width":1,
            },
        },
        {
            name:"case",
            type:"line",
            paint:{
                "line-color":"#99f2b0",
                "line-opacity":1,
                "line-width":2,
            },
        },
        {
            name:"fill",
            type:"fill",
            paint:{
                "fill-color": "#f0d099",
                "fill-opacity": 0.0 // invisible but clickable
            },
        },
    ],
    roads:[
        {
            name:"core",
            type:"line",
            paint:{
                "line-color":"#6c757d",
                "line-opacity":1,
                "line-width":1,
                //"line-dasharray":[4,8],
            },
        },
        {
            name:"case",
            type:"line",
            paint:{
                "line-color":"#ffffff",
                "line-opacity":.8,
                "line-width":2,
                //"line-dasharray":[2, 4],
            },
        },
    ],
    rivers:[
        {
            name:"core",
            type:"line",
            paint:{
                "line-color":"#4257f5",
                "line-opacity":1,
                "line-width":1,
            },
        },
        {
            name:"case",
            type:"line",
            paint:{
                "line-color":"#adc5ff",
                "line-opacity":.8,
                "line-width":2,
            },
        },
    ],
    windvec10m:[
        {
            name:"vec",
            type:"symbol",
            layout:{
                //"icon-image":"img_windvec_10m",
                "icon-image":["concat", "img_windbarb_", ["get", "spd"]],
                //"icon-rotate":["get", "dir"],
                "icon-rotate":[
                    "case",
                    ["!=", ["get", "spd"], 0],
                    ["get", "dir"],
                    0,
                ],
                "icon-allow-overlap":true,
                //"icon-size":.5,
                "icon-size":[
                    "interpolate",
                    ["exponential", 2],
                    ["zoom"],
                    4, 0.4,
                    8, 1.5,
                ],
                "icon-rotation-alignment":"map",
                "icon-anchor":"center",
            },
            paint:{},
            filter:[">=", ["zoom"], ["get", "zlvl"]],
        },
    ],
    windvec80m:[
        {
            name:"vec",
            type:"symbol",
            layout:{
                //"icon-image":"img_windvec_80m",
                "icon-image":["concat", "img_windbarb_", ["get", "spd"]],
                "icon-rotate":[
                    "case",
                    ["!=", ["get", "spd"], 0],
                    ["get", "dir"],
                    0,
                ],
                "icon-allow-overlap":true,
                //"icon-size":.5,
                "icon-size":[
                    "interpolate",
                    ["exponential", 2],
                    ["zoom"],
                    4, 0.4,
                    8, 1.5,
                ],
                "icon-rotation-alignment":"map",
                "icon-anchor":"center",
            },
            paint:{},
            filter:[">=", ["zoom"], ["get", "zlvl"]],
        },
    ],
    places:[
        {
            name:"label",
            type:"symbol",
            paint:{
                "text-color":"#000000",
                "text-halo-color":"#ffffff",
                "text-halo-width":.5,
            },
            layout:{
                "text-field":"{NAME}",
                "text-font":["Open Sans Bold"],
                "text-size":8,
                "text-anchor":"top",
                "text-allow-overlap":true,
            },
        },
        {
            name:"core",
            type:"circle",
            paint:{
                "circle-radius":1.5,
                "circle-color":"#ffffff",
            },
        },
        {
            name:"case",
            type:"circle",
            paint:{
                "circle-radius":2.5,
            },
        },
    ],
};

export const highlight_styles = {
    pixel:[
        {
            name:"core",
            type:"circle",
            paint:{
                "circle-color":"#02520e",
                "circle-radius":3,
            },
            layout:{},
        },
        {
            name:"case",
            type:"circle",
            paint:{
                "circle-color":"#56b065",
                "circle-radius":4,
            },
            layout:{},
        },
    ],
};
