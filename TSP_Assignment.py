"""
TSP Assignment -- Charleston, SC to Atlanta, GA
================================================
Solves the Traveling Salesman Problem for 30 real cities between
Charleston and Atlanta using two meta-heuristic algorithms:

  1. Simulated Annealing  - explores worse solutions to escape local optima
  2. Hill Climbing         - strictly greedy, only accepts improvements

Outputs:
  tsp_visual.html          - Interactive dark-map visualizer + convergence graph
  tsp_comparison_map.html  - Folium map with toggleable routes

Run inside the virtual environment:
    .\venv\Scripts\python.exe TSP_Assignment.py
"""

import numpy as np
import folium
import json
import os
import webbrowser
import http.server
import threading

# ==============================================================================
# 1. CITY DATA
#    30 real cities/towns along the Charleston, SC -> Atlanta, GA corridor.
#    Index 0 (Charleston) is the start and end point for the round trip.
# ==============================================================================
locations = {
    "Charleston, SC":      (32.7765, -79.9311),   # 0  - START / END
    "Mt Pleasant, SC":     (32.8323, -79.8284),   # 1
    "Summerville, SC":     (33.0185, -80.1757),   # 2
    "Moncks Corner, SC":   (33.1960, -80.0131),   # 3
    "Walterboro, SC":      (32.9052, -80.6666),   # 4
    "Orangeburg, SC":      (33.4918, -80.8556),   # 5
    "Bamberg, SC":         (33.2968, -81.0348),   # 6
    "Aiken, SC":           (33.5604, -81.7196),   # 7
    "N. Augusta, SC":      (33.5019, -81.9651),   # 8
    "Augusta, GA":         (33.4735, -81.9748),   # 9
    "Columbia, SC":        (34.0007, -81.0348),   # 10
    "Lexington, SC":       (33.9813, -81.2364),   # 11
    "Irmo, SC":            (34.0868, -81.1831),   # 12
    "Newberry, SC":        (34.2743, -81.6187),   # 13
    "Clinton, SC":         (34.4724, -81.8805),   # 14
    "Laurens, SC":         (34.4990, -82.0142),   # 15
    "Greenwood, SC":       (34.1954, -82.1618),   # 16
    "Abbeville, SC":       (34.1782, -82.3790),   # 17
    "Anderson, SC":        (34.5034, -82.6501),   # 18
    "Clemson, SC":         (34.6834, -82.8374),   # 19
    "Seneca, SC":          (34.6857, -82.9532),   # 20
    "Greenville, SC":      (34.8526, -82.3940),   # 21
    "Spartanburg, SC":     (34.9496, -81.9320),   # 22
    "Gaffney, SC":         (35.0718, -81.6497),   # 23
    "Toccoa, GA":          (34.5773, -83.3324),   # 24
    "Cornelia, GA":        (34.5115, -83.5271),   # 25
    "Gainesville, GA":     (34.2979, -83.8241),   # 26
    "Athens, GA":          (33.9519, -83.3576),   # 27
    "Lawrenceville, GA":   (33.9562, -83.9880),   # 28
    "Atlanta, GA":         (33.7490, -84.3880),   # 29
}

# Convert to arrays the algorithms can index into
location_names = list(locations.keys())
coords = np.array(list(locations.values()))
num_cities = len(coords)   # 30

# ==============================================================================
# 2. HAVERSINE DISTANCE MATRIX
#    Calculates "as the crow flies" distance (km) between every pair of cities
#    using the Haversine formula for spherical Earth geometry.
# ==============================================================================
def haversine_distance(coord1, coord2):
    """Return great-circle distance in km between two (lat, lon) points."""
    R = 6371.0                              # Earth's radius in km
    lat1, lon1 = np.radians(coord1)
    lat2, lon2 = np.radians(coord2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (np.sin(dlat / 2)**2 +
         np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2)
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

# Build NxN matrix so any pair-wise lookup is O(1)
dist_matrix = np.zeros((num_cities, num_cities))
for i in range(num_cities):
    for j in range(num_cities):
        dist_matrix[i][j] = haversine_distance(coords[i], coords[j])


def calculate_total_distance(route):
    """Sum the total round-trip distance for a given ordering of cities."""
    d = sum(dist_matrix[route[k]][route[k + 1]] for k in range(len(route) - 1))
    d += dist_matrix[route[-1]][route[0]]   # return to start
    return d


# ==============================================================================
# 3. SIMULATED ANNEALING
#    Key idea: use a "temperature" that lets the algorithm accept WORSE solutions
#    early on (to escape local optima), then gradually cool so it converges.
#
#    Records two outputs for the visualizer:
#      curve     - the current (accepted) distance at each temperature step
#                  (this oscillates because SA accepts worse solutions)
#      snapshots - route snapshots whenever the best-ever distance improves
# ==============================================================================
def simulated_annealing(start_route, initial_temp=10000, cooling_rate=0.995,
                        min_temp=0.01, max_iterations=200):
    np.random.seed(42)                  # reproducible results

    # Start from the given random route (same for both algorithms)
    current_route = list(start_route)
    current_dist  = calculate_total_distance(current_route)
    best_route    = list(current_route)
    best_dist     = current_dist
    temp          = initial_temp

    # --- Convergence tracking (do not modify) ---
    curve = [round(current_dist, 2)]
    snapshots = [{"idx": 0, "route": list(current_route),
                  "dist": round(current_dist, 2)}]
    prev_best = best_dist
    step = 0

    # Implement the Simulated Annealing optimization loop.
    #
    # Pseudocode:
    #   while temp > min_temp:
    #       repeat max_iterations times:
    #           1. Pick two random city indices (i, j) from the route
    #           2. Create a new route by swapping cities at positions i and j
    #           3. Calculate the distance of the new route
    #           4. Compute delta = new_distance - current_distance
    #           5. If delta < 0 (improvement), accept the new route
    #              Otherwise, accept with probability exp(-delta / temp)
    #              (use np.exp(-delta / temp) > np.random.rand())
    #           6. If the accepted route is the best seen so far, update best
    #
    #       After the inner loop:
    #           - Increment step by 1
    #           - Append round(current_dist, 2) to the curve list
    #           - If best_dist improved, append a snapshot dict to snapshots:
    #               {"idx": step, "route": list(best_route),
    #                "dist": round(best_dist, 2)}
    #             and update prev_best = best_dist
    #           - Reduce temperature: temp = temp * cooling_rate
    #
    # Available variables:
    #   current_route  - the current ordering of cities (a list of indices)
    #   current_dist   - total distance of current_route
    #   best_route     - the best route found so far
    #   best_dist      - distance of best_route
    #   temp           - current temperature
    #   num_cities     - total number of cities (30)
    #   dist_matrix    - precomputed NxN distance matrix
    #   calculate_total_distance(route) - function to compute route distance
    #
    # Hints:
    #   - Use np.random.choice(num_cities, 2, replace=False) to pick i, j
    #   - To swap: new_route[i], new_route[j] = new_route[j], new_route[i]
    #   - The convergence tracking after the inner loop is needed for the
    #     visualizer to work correctly
    #
    # **************************************************************************

    while temp > min_temp:
        for iteration in range(max_iterations):
            #Pick two random cities
            i,j = np.random.choice(num_cities,2,replace=False)
            new_route = list(current_route)
            #Swap cities at i and j
            new_route[i],new_route[j] = new_route[j],new_route[i]
            #calculate total distance for new route
            new_dist = calculate_total_distance(new_route)

            #calculate delta
            delta = new_dist - current_dist

            #acceptance condition
            if delta < 0:
                current_route = new_route
                current_dist = new_dist
            #if not better accept with probability exp(-delta/temp)
            else:
                accept_prob = np.exp(-delta/temp)
                if np.random.rand() < accept_prob:
                    current_route = new_route
                    current_dist = new_dist
        
        #After inner loop increment step counter 
        step += 1
        #record the current distance (the one SA ended up accepting)
        curve.append(round(current_dist,2))
        #check for improvements
        if current_dist < best_dist:
            #update best distance and route
            best_dist = current_dist
            best_route = list(current_route)
            #append snapshot
            snapshots.append({"idx": step, "route": list(best_route),
                              "dist": round(best_dist, 2)})
            #update prev best if it improved
            prev_best = best_dist
        #reduce temperature
        temp = temp * cooling_rate

    return best_route, best_dist, curve, snapshots


# ==============================================================================
# 4. HILL CLIMBING
#    Key idea: only ever move to a strictly better neighbor.
#    Simple but easily trapped in local optima (no escape mechanism).
#
#    Same recording scheme as SA for the visualizer.
# ==============================================================================
def hill_climbing(start_route, max_iterations=100000, num_curve_points=None):
    np.random.seed(42)                  # same starting point as SA

    # Start from the given random route (same for both algorithms)
    current_route = list(start_route)
    current_dist  = calculate_total_distance(current_route)
    best_route    = list(current_route)
    best_dist     = current_dist

    # Sample every N iterations so curve length matches SA
    target_points = num_curve_points or 2000
    sample_interval = max(1, max_iterations // target_points)

    curve = [round(current_dist, 2)]
    snapshots = [{"idx": 0, "route": list(current_route),
                  "dist": round(current_dist, 2)}]
    prev_best = best_dist
    curve_step = 0

    for iteration in range(max_iterations):
        # Random 2-swap neighbor
        i, j = np.random.choice(num_cities, 2, replace=False)
        new_route = list(current_route)
        new_route[i], new_route[j] = new_route[j], new_route[i]
        new_dist = calculate_total_distance(new_route)

        # ONLY accept strictly better solutions
        if new_dist < current_dist:
            current_route = new_route
            current_dist  = new_dist
            if current_dist < best_dist:
                best_route = list(current_route)
                best_dist  = current_dist

        # Sample the current distance for the convergence graph
        if (iteration + 1) % sample_interval == 0:
            curve_step += 1
            curve.append(round(current_dist, 2))
            if best_dist < prev_best:
                snapshots.append({"idx": curve_step, "route": list(best_route),
                                  "dist": round(best_dist, 2)})
                prev_best = best_dist

    return best_route, best_dist, curve, snapshots


# ==============================================================================
# 5. RUN BOTH ALGORITHMS
# ==============================================================================
# Generate a random starting route (same for both algorithms so the
# comparison is fair).  This produces the "spaghetti" initial layout.
np.random.seed(0)
random_start = [int(x) for x in np.random.permutation(num_cities)]
print(f"Random start distance: {calculate_total_distance(random_start):.2f} km")

print("Running Simulated Annealing ...")
sa_route, sa_dist, sa_curve, sa_snapshots = simulated_annealing(random_start)

print("Running Hill Climbing ...")
hc_route, hc_dist, hc_curve, hc_snapshots = hill_climbing(
    random_start, num_curve_points=len(sa_curve)   # match curve lengths
)

print(f"\nSimulated Annealing  - best distance: {sa_dist:.2f} km")
print(f"Hill Climbing        - best distance: {hc_dist:.2f} km")


def rotate_to_start(route, start=0):
    """Rotate a circular route so it begins at the given city index."""
    idx = route.index(start)
    return route[idx:] + route[:idx]

sa_display = rotate_to_start(sa_route)
hc_display = rotate_to_start(hc_route)

print("\n-- SA Route (from Charleston) --")
for i, idx in enumerate(sa_display):
    print(f"  {i + 1:2d}. {location_names[idx]}")
print(f"  >>  back to {location_names[sa_display[0]]}")

print("\n-- HC Route (from Charleston) --")
for i, idx in enumerate(hc_display):
    print(f"  {i + 1:2d}. {location_names[idx]}")
print(f"  >>  back to {location_names[hc_display[0]]}")


# ==============================================================================
# 6. FOLIUM MAP -- interactive map with toggleable route layers
# ==============================================================================
center = [np.mean(coords[:, 0]), np.mean(coords[:, 1])]
m = folium.Map(location=center, zoom_start=7,
              tiles='https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
              attr='OpenStreetMap contributors')

# City markers
for name, coord in locations.items():
    folium.CircleMarker(
        location=coord, radius=6,
        color="#ff6600", fill=True, fill_color="#4285f4",
        fill_opacity=0.9, popup=name,
    ).add_to(m)

# Simulated Annealing route (red)
sa_layer = folium.FeatureGroup(name=f"Simulated Annealing ({sa_dist:.2f} km)")
sa_latlngs = [coords[i].tolist() for i in sa_display] + [coords[sa_display[0]].tolist()]
folium.PolyLine(sa_latlngs, color="crimson", weight=4, opacity=0.85).add_to(sa_layer)
sa_layer.add_to(m)

# Hill Climbing route (blue dashed)
hc_layer = folium.FeatureGroup(name=f"Hill Climbing ({hc_dist:.2f} km)")
hc_latlngs = [coords[i].tolist() for i in hc_display] + [coords[hc_display[0]].tolist()]
folium.PolyLine(hc_latlngs, color="dodgerblue", weight=3,
                opacity=0.75, dash_array="10,10").add_to(hc_layer)
hc_layer.add_to(m)

folium.LayerControl(collapsed=False).add_to(m)
m.save("tsp_comparison_map.html")
print("\n[OK] Saved tsp_comparison_map.html")


# ==============================================================================
# 7. INTERACTIVE VISUALIZER
#    Generates a self-contained HTML file with:
#      - Leaflet dark-tile map showing both routes (animated)
#      - Chart.js convergence graph (SA vs HC distance over time)
#      - Play / Pause / Step / Reset / Speed controls
#    Served via a tiny local HTTP server so map tiles load correctly.
# ==============================================================================

vis_data = {
    "cities": [
        {"name": name, "lat": float(c[0]), "lon": float(c[1])}
        for name, c in locations.items()
    ],
    "sa": {
        "curve": sa_curve,
        "snapshots": sa_snapshots,
        "best_dist": round(sa_dist, 2),
    },
    "hc": {
        "curve": hc_curve,
        "snapshots": hc_snapshots,
        "best_dist": round(hc_dist, 2),
    },
}

# ---- HTML TEMPLATE (Leaflet + Chart.js) ----
html_template = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TSP Visualizer - Charleston to Atlanta</title>

<!-- Leaflet (map library) -->
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

<!-- Chart.js (graphing library) -->
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>

<style>
/* -- Reset --------------------------------------------------------- */
*,*::before,*::after{margin:0;padding:0;box-sizing:border-box}

/* -- Page layout (dark theme) -------------------------------------- */
body{
  font-family:'Segoe UI',system-ui,-apple-system,sans-serif;
  background:#0d1117; color:#c9d1d9;
  height:100vh; display:flex; flex-direction:column;
  overflow:hidden;
}

/* -- Header -------------------------------------------------------- */
header{text-align:center;padding:10px 16px 4px;border-bottom:1px solid #21262d}
header h1{
  font-size:1.25rem;font-weight:700;
  background:linear-gradient(135deg,#ff6600,#4285f4);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
}
header p{color:#8b949e;font-size:.78rem;margin-top:2px}

/* -- Controls bar -------------------------------------------------- */
.controls{
  display:flex;align-items:center;justify-content:center;
  gap:8px;padding:6px 16px;background:#161b22;
  border-bottom:1px solid #21262d;flex-wrap:wrap;
}
.controls button{
  background:#21262d;color:#c9d1d9;border:1px solid #30363d;
  border-radius:6px;padding:4px 12px;font-size:.78rem;cursor:pointer;
  transition:.2s;
}
.controls button:hover{border-color:#58a6ff;background:#1f2937}
.controls button.active{background:#1a7f37;border-color:#3fb950}

.stats{display:flex;gap:14px;font-size:.78rem;color:#8b949e;margin-left:8px}
.stats .val{font-weight:700;color:#e6edf3}
.stats .sa-val{color:#ff6600}
.stats .hc-val{color:#4285f4}

.speed-wrap{display:flex;align-items:center;gap:4px;font-size:.72rem;color:#8b949e}
.speed-wrap input[type=range]{width:70px;accent-color:#58a6ff}

/* -- Map ----------------------------------------------------------- */
#map{flex:3;min-height:0}

/* -- Chart section ------------------------------------------------- */
.chart-section{
  flex:2;min-height:0;padding:6px 16px 4px;
  background:#0d1117;border-top:1px solid #21262d;
  display:flex;flex-direction:column;
}
.chart-section h2{font-size:.82rem;font-weight:600;color:#8b949e;margin-bottom:2px}
.chart-wrap{flex:1;min-height:0;position:relative}

/* -- Footer -------------------------------------------------------- */
footer{
  text-align:center;padding:5px;font-size:.68rem;
  color:#484f58;border-top:1px solid #21262d;
}
</style>
</head>
<body>

<!-- -- Header ------------------------------------------------------ -->
<header>
  <h1>TSP Visualizer - Charleston, SC to Atlanta, GA</h1>
  <p>30 cities &middot; Simulated Annealing vs Hill Climbing &middot; Round-trip from Charleston</p>
</header>

<!-- -- Controls ---------------------------------------------------- -->
<div class="controls">
  <button id="btnPlay" onclick="togglePlay()">&#9654; Play</button>
  <button onclick="stepForward()">&#9193; Step</button>
  <button onclick="showFinal()">&#9193; Final</button>
  <button onclick="resetAnimation()">&#8634; Reset</button>
  <div class="speed-wrap">
    <label>Speed</label>
    <input type="range" id="speed" min="1" max="30" value="5">
  </div>
  <div class="stats">
    <span>SA: <span class="val sa-val" id="saDist">--</span> km</span>
    <span>HC: <span class="val hc-val" id="hcDist">--</span> km</span>
    <span id="stepLabel">Step 0 / 0</span>
  </div>
</div>

<!-- -- Leaflet map ------------------------------------------------- -->
<div id="map"></div>

<!-- -- Chart.js convergence graph ---------------------------------- -->
<div class="chart-section">
  <h2>TSP Optimization Curve: Hill Climbing vs. Simulated Annealing</h2>
  <div class="chart-wrap">
    <canvas id="chart"></canvas>
  </div>
</div>

<footer>CSCI 270 - TSP Assignment &middot; Data generated by Python (NumPy + Folium)</footer>

<!-- ================================================================ -->
<!-- JAVASCRIPT                                                       -->
<!-- ================================================================ -->
<script>
// ----------------------------------------------------------------
// DATA injected by Python  (cities, convergence curves, snapshots)
// ----------------------------------------------------------------
const DATA = __DATA_JSON__;

// Pad curves to equal length so animation stays synchronized
const maxFrames = Math.max(DATA.sa.curve.length, DATA.hc.curve.length);
while (DATA.sa.curve.length < maxFrames)
  DATA.sa.curve.push(DATA.sa.curve[DATA.sa.curve.length - 1]);
while (DATA.hc.curve.length < maxFrames)
  DATA.hc.curve.push(DATA.hc.curve[DATA.hc.curve.length - 1]);

// ----------------------------------------------------------------
// 1. LEAFLET MAP SETUP
//    Dark tile layer so the route lines stand out visually.
// ----------------------------------------------------------------
const cities = DATA.cities;
const latCenter = cities.reduce((s,c) => s + c.lat, 0) / cities.length;
const lonCenter = cities.reduce((s,c) => s + c.lon, 0) / cities.length;

const map = L.map('map', {center: [latCenter, lonCenter], zoom: 7});

// Esri Dark Gray Canvas -- free, no API key, works from file:// and localhost
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}', {
  attribution: 'Esri, HERE, Garmin &copy; OpenStreetMap contributors',
  maxZoom: 16,
}).addTo(map);
// Labels layer on top for city/state names
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}', {
  maxZoom: 16,
}).addTo(map);

// Fit the map to show all cities with some padding
const bounds = cities.map(c => [c.lat, c.lon]);
map.fitBounds(bounds, {padding: [30, 30]});

// -- City markers --
cities.forEach(function(city, i) {
  var color = (i === 0) ? '#ff4081' : '#4285f4';   // Charleston is pink
  L.circleMarker([city.lat, city.lon], {
    radius: 6,
    fillColor: color,
    color: '#ffffff',
    weight: 1.2,
    fillOpacity: 0.9,
  }).bindTooltip(city.name, {
    permanent: false,
    direction: 'top',
    offset: [0, -8],
    className: 'city-tip',
  }).addTo(map);
});

// -- Route polylines (updated during animation) --
var saLine = L.polyline([], {color: '#ff6600', weight: 3, opacity: 0.85}).addTo(map);
var hcLine = L.polyline([], {color: '#4285f4', weight: 2.5, opacity: 0.65, dashArray: '8,6'}).addTo(map);

function routeToLatLngs(route) {
  var pts = route.map(function(i) { return [cities[i].lat, cities[i].lon]; });
  pts.push(pts[0]);   // close the loop
  return pts;
}

function updateMapRoutes(saRoute, hcRoute) {
  saLine.setLatLngs(routeToLatLngs(saRoute));
  hcLine.setLatLngs(routeToLatLngs(hcRoute));
}

// -- Map legend --
var legend = L.control({position: 'topright'});
legend.onAdd = function() {
  var div = L.DomUtil.create('div');
  div.style.cssText = 'background:rgba(13,17,23,0.88);padding:8px 12px;border-radius:6px;border:1px solid #30363d;font-size:11px;color:#c9d1d9;line-height:1.8';
  div.innerHTML =
    '<div><span style="display:inline-block;width:18px;height:3px;background:#ff6600;vertical-align:middle;margin-right:6px"></span>Simulated Annealing</div>' +
    '<div><span style="display:inline-block;width:18px;height:0;border-top:2px dashed #4285f4;vertical-align:middle;margin-right:6px"></span>Hill Climbing</div>' +
    '<div><span style="display:inline-block;width:8px;height:8px;background:#ff4081;border-radius:50%;vertical-align:middle;margin-right:6px"></span>Start (Charleston)</div>';
  return div;
};
legend.addTo(map);


// ----------------------------------------------------------------
// 2. CHART.JS CONVERGENCE GRAPH
//    Shows how each algorithm's accepted distance changes over time.
//    SA oscillates (accepts worse solutions) then converges.
//    HC drops quickly then flatlines at a local minimum.
// ----------------------------------------------------------------
var ctx = document.getElementById('chart').getContext('2d');
var chart = new Chart(ctx, {
  type: 'line',
  data: {
    labels: [],
    datasets: [
      {
        label: 'Simulated Annealing',
        data: [],
        borderColor: '#ff6600',
        borderWidth: 1.5,
        pointRadius: 0,
        tension: 0,
        fill: false,
      },
      {
        label: 'Hill Climbing',
        data: [],
        borderColor: '#4285f4',
        borderWidth: 2,
        pointRadius: 0,
        tension: 0,
        fill: false,
      }
    ]
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    plugins: {
      legend: {
        labels: {color: '#c9d1d9', font: {size: 11}}
      }
    },
    scales: {
      x: {
        title: {display: true, text: 'Optimization Steps', color: '#8b949e'},
        ticks: {color: '#484f58', maxTicksLimit: 12},
        grid:  {color: 'rgba(48,54,61,0.4)'}
      },
      y: {
        title: {display: true, text: 'Total Loop Distance (km)', color: '#8b949e'},
        ticks: {color: '#484f58'},
        grid:  {color: 'rgba(48,54,61,0.4)'}
      }
    }
  },
  // Custom plugin: draw "HC Local Minimum" annotation
  plugins: [{
    afterDraw: function(chartObj) {
      if (frame < 10) return; // skip until enough data visible
      var yScale = chartObj.scales.y;
      var xScale = chartObj.scales.x;
      var hcFinal = DATA.hc.best_dist;
      var yPixel = yScale.getPixelForValue(hcFinal);
      if (yPixel === undefined || isNaN(yPixel)) return;
      var drawCtx = chartObj.ctx;
      // Dashed horizontal line at HC minimum
      drawCtx.save();
      drawCtx.setLineDash([4, 4]);
      drawCtx.strokeStyle = 'rgba(66,133,244,0.4)';
      drawCtx.lineWidth = 1;
      drawCtx.beginPath();
      drawCtx.moveTo(xScale.left, yPixel);
      drawCtx.lineTo(xScale.right, yPixel);
      drawCtx.stroke();
      // Label
      drawCtx.setLineDash([]);
      drawCtx.font = '10px sans-serif';
      drawCtx.fillStyle = '#4285f4';
      drawCtx.fillText('HC Local Minimum (' + hcFinal + ' km)', xScale.left + 4, yPixel - 5);
      drawCtx.restore();
    }
  }]
});

function updateChart(frameIdx) {
  var sa = DATA.sa.curve.slice(0, frameIdx + 1);
  var hc = DATA.hc.curve.slice(0, frameIdx + 1);
  var labels = [];
  for (var k = 0; k <= frameIdx; k++) labels.push(k);
  chart.data.labels = labels;
  chart.data.datasets[0].data = sa;
  chart.data.datasets[1].data = hc;
  chart.update('none');
}


// ----------------------------------------------------------------
// 3. ANIMATION STATE & CONTROLS
// ----------------------------------------------------------------
var frame = 0;
var playing = false;
var animId = null;

// Find the latest route snapshot whose curve index <= current frame
function getCurrentRoute(snapshots, f) {
  var best = snapshots[0];
  for (var s = 0; s < snapshots.length; s++) {
    if (snapshots[s].idx <= f) best = snapshots[s];
    else break;
  }
  return best;
}

// Render the current animation frame (map + chart + labels)
function renderFrame(doChart) {
  var saSnap = getCurrentRoute(DATA.sa.snapshots, frame);
  var hcSnap = getCurrentRoute(DATA.hc.snapshots, frame);

  // Update map polylines
  updateMapRoutes(saSnap.route, hcSnap.route);

  // Update chart (throttled for performance)
  if (doChart) updateChart(frame);

  // Update distance labels
  document.getElementById('saDist').textContent = saSnap.dist;
  document.getElementById('hcDist').textContent = hcSnap.dist;
  document.getElementById('stepLabel').textContent =
    'Step ' + frame + ' / ' + (maxFrames - 1);
}

// Animation loop -- fires at browser refresh rate (~60 fps)
function animate() {
  if (!playing) return;
  var speed = parseInt(document.getElementById('speed').value);
  frame = Math.min(frame + speed, maxFrames - 1);
  renderFrame(frame % 10 === 0 || frame >= maxFrames - 1);
  if (frame >= maxFrames - 1) {
    playing = false;
    document.getElementById('btnPlay').textContent = '\u25B6 Play';
    document.getElementById('btnPlay').classList.remove('active');
    renderFrame(true);
    return;
  }
  animId = requestAnimationFrame(animate);
}

function togglePlay() {
  playing = !playing;
  var btn = document.getElementById('btnPlay');
  btn.textContent = playing ? '\u23F8 Pause' : '\u25B6 Play';
  btn.classList.toggle('active', playing);
  if (playing) {
    animId = requestAnimationFrame(animate);
  } else if (animId) {
    cancelAnimationFrame(animId);
  }
}

function stepForward() {
  frame = Math.min(frame + 50, maxFrames - 1);
  renderFrame(true);
}

function showFinal() {
  playing = false;
  document.getElementById('btnPlay').textContent = '\u25B6 Play';
  document.getElementById('btnPlay').classList.remove('active');
  if (animId) cancelAnimationFrame(animId);
  frame = maxFrames - 1;
  renderFrame(true);
}

function resetAnimation() {
  playing = false;
  document.getElementById('btnPlay').textContent = '\u25B6 Play';
  document.getElementById('btnPlay').classList.remove('active');
  if (animId) cancelAnimationFrame(animId);
  frame = 0;
  renderFrame(true);
}

// -- Initial render (frame 0 = unoptimized route) --
renderFrame(true);
</script>
</body>
</html>
"""

# Inject the Python data into the HTML template
html_content = html_template.replace("__DATA_JSON__", json.dumps(vis_data))

script_dir = os.path.dirname(os.path.abspath(__file__))
vis_path = os.path.join(script_dir, "tsp_visual.html")
with open(vis_path, "w", encoding="utf-8") as f:
    f.write(html_content)
print("[OK] Saved tsp_visual.html")


# ==============================================================================
# 8. SERVE AND OPEN IN BROWSER
#    Map tiles need HTTP (not file://) to load, so we start a tiny local server.
#    The browser opens automatically. Press Enter in the terminal to stop.
# ==============================================================================
os.chdir(script_dir)
PORT = 8080

# Suppress the default request logging so the terminal stays clean
class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass   # silence per-request logs

httpd = http.server.HTTPServer(("", PORT), QuietHandler)
server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
server_thread.start()

url = f"http://localhost:{PORT}/tsp_visual.html"
webbrowser.open(url)
print(f"\nServer running at http://localhost:{PORT}")
print(f"Visualizer opened at {url}")
print("Press Enter to stop the server...")

try:
    input()
except KeyboardInterrupt:
    pass
finally:
    httpd.shutdown()
    print("Server stopped.")