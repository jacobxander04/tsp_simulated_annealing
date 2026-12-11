# TSP Simulated Annealing

This project compares two approaches to the Traveling Salesman Problem across 30 cities in the Charleston, South Carolina to Atlanta, Georgia corridor:

- **Simulated Annealing** - accepts some worse solutions early to avoid local optima.
- **Hill Climbing** - accepts only improvements.

Both algorithms use a circular route that starts and ends in Charleston. Distances are calculated from latitude and longitude with the Haversine formula.

## Requirements

- Python 3.9 or newer
- Internet access for the map tiles and browser visualizer assets

## Installation

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment and run the script with:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python TSP_Assignment.py
```

## Run

```bash
python TSP_Assignment.py
```

The script prints the starting distance, each algorithm's best distance, and the route beginning in Charleston. It then creates:

- `tsp_comparison_map.html` - a Folium map with switchable simulated-annealing and hill-climbing routes.
- `tsp_visual.html` - an interactive visualizer with a route map and convergence chart.

A local server at `http://localhost:8080` opens `tsp_visual.html` in the default browser. Press Enter in the terminal to stop the server, or press `Ctrl+C` to interrupt it.

## Algorithm Settings

The default simulated-annealing run starts at a temperature of `10000`, uses a cooling rate of `0.995`, and stops below `0.01`. The hill-climbing run performs `100000` iterations.

The random starting route and random-number use are seeded for reproducible output.

## Project Structure

- `TSP_Assignment.py` - city data, distance calculations, algorithms, map generation, and local server.
- `requirements.txt` - Python dependencies.
- `tsp_comparison_map.html` - generated comparison map.
- `tsp_visual.html` - generated interactive visualizer.
