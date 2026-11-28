"""Compact satellite terrain map of India: state borders, state names, study locations.

Leaflet and the state boundaries are stored in dashboard/assets. Only the
satellite pictures come from the internet (Esri World Imagery); without internet
the borders and names are still shown on a plain background.
"""
import json
from pathlib import Path

ASSETS = Path(__file__).parent / "assets"
TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
# Long names are written on two lines
TWO_LINES = {"Dadra & Nagar Haveli and Daman & Diu": "Dadra & Nagar Haveli\nand Daman & Diu",
             "Andaman & Nicobar Islands": "Andaman & Nicobar\nIslands"}

TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><style>__CSS__</style>
<style>
  html, body { margin:0; padding:0; font-family:"Source Sans Pro","Segoe UI",Arial,sans-serif; }
  #map { height:__HEIGHT__px; border-radius:10px; background:#12324a; }
  .state-name { pointer-events:none; }
  .state-name span { display:inline-block; transform:translate(-50%,-50%); white-space:pre; text-align:center;
      font-size:9.5px; line-height:11px; font-weight:300; color:rgba(255,255,255,.95);
      text-shadow:0 0 3px #000, 0 0 2px #000; }
  .legend { background:rgba(255,255,255,.92); padding:6px 9px; border-radius:8px; font-size:11px;
      line-height:1.55; color:#14232E; }
  .legend i { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; }
  .leaflet-control-attribution { font-size:9px; }
  body { position:relative; }
  #offline { display:none; position:absolute; z-index:1000; left:8px; top:482px; background:#fff8e1;
      padding:4px 8px; border-radius:6px; font-size:11px; }
</style></head>
<body><div id="offline">Satellite pictures need an internet connection.</div><div id="map"></div>
<script>__JS__</script>
<script>
const states = __STATES__, places = __PLACES__, colours = __COLOURS__, twoLines = __LINES__;
const map = L.map("map", {center: [22.5, 82], zoom: 4, zoomSnap: 0.1, zoomDelta: 0.5,
                          scrollWheelZoom: false, minZoom: 3, maxZoom: 10});
map.attributionControl.setPrefix("Leaflet");
const tiles = L.tileLayer("__TILES__", {maxZoom: 18, attribution: "Imagery &copy; Esri | Borders: DataMeet"}).addTo(map);
let loaded = false;
tiles.on("tileload", () => { loaded = true; document.getElementById("offline").style.display = "none"; });
tiles.on("tileerror", () => { if (!loaded) document.getElementById("offline").style.display = "block"; });

// dark line underneath and a light yellow line on top keeps borders visible on any terrain
L.geoJSON(states, {interactive: false, style: {color: "#000", weight: 2.8, opacity: 0.55, fill: false}}).addTo(map);
const borders = L.geoJSON(states, {
  style: {color: "#FFE9A8", weight: 1.1, opacity: 1, fillColor: "#fff", fillOpacity: 0},
  onEachFeature: (feature, layer) => {
    layer.bindTooltip(feature.properties.name, {sticky: true});
    layer.on({mouseover: () => layer.setStyle({weight: 2.4, fillOpacity: 0.15}),
              mouseout: () => borders.resetStyle(layer)});
  }}).addTo(map);

places.forEach(p => L.circleMarker([p.latitude, p.longitude],
    {radius: 5, color: "#fff", weight: 1.4, fillColor: colours[p.region], fillOpacity: 0.95})
  .bindTooltip("<b>" + p.name + "</b><br>" + p.region + " India (study location)").addTo(map));

// Place each state name near its centre without covering other names or dots.
// A name that has no free space is hidden until the user zooms in (hovering always shows it).
const labels = L.layerGroup().addTo(map);
const ruler = document.createElement("canvas").getContext("2d");
ruler.font = "9.5px Segoe UI, Arial";
const size = f => { const b = L.geoJSON(f).getBounds();
  return (b.getEast() - b.getWest()) * (b.getNorth() - b.getSouth()); };
const ordered = states.features.slice().sort((a, b) => size(b) - size(a));
const shifts = [[0,0],[0,-9],[0,9],[0,-15],[0,15],[-22,0],[22,0],[-22,-10],[22,-10],[-22,10],[22,10],
                [0,-22],[0,22],[-38,0],[38,0],[-38,14],[38,14],[-38,-14],[38,-14]];
function placeLabels() {
  labels.clearLayers();
  const taken = places.map(p => { const q = map.latLngToContainerPoint([p.latitude, p.longitude]);
    return [q.x - 5, q.y - 5, q.x + 5, q.y + 5]; });
  const frame = document.getElementById("map").getBoundingClientRect();
  const box = document.querySelector(".legend").getBoundingClientRect();  // keep names clear of the legend
  taken.push([box.left - frame.left, box.top - frame.top, box.right - frame.left, box.bottom - frame.top]);
  ordered.forEach(f => {
    const text = twoLines[f.properties.name] || f.properties.name;
    const lines = text.split("\\n");
    const centre = map.latLngToContainerPoint(f.properties.label);
    const w = Math.max(...lines.map(t => ruler.measureText(t).width)), h = 10 * lines.length;
    for (const [dx, dy] of shifts) {
      const box = [centre.x + dx - w / 2, centre.y + dy - h / 2, centre.x + dx + w / 2, centre.y + dy + h / 2];
      if (taken.some(t => box[0] < t[2] && box[2] > t[0] && box[1] < t[3] && box[3] > t[1])) continue;
      taken.push(box);
      L.marker(f.properties.label, {interactive: false, keyboard: false, icon: L.divIcon({
          className: "state-name", html: "<span>" + text + "</span>", iconSize: [0, 0], iconAnchor: [-dx, -dy]})}).addTo(labels);
      break;
    }
  });
}
const legend = L.control({position: "topright"});
legend.onAdd = () => { const panel = L.DomUtil.create("div", "legend");
  panel.innerHTML = "<b>Study locations</b><br>" + Object.entries(colours)
    .map(([region, colour]) => '<i style="background:' + colour + '"></i>' + region).join("<br>");
  return panel; };
legend.addTo(map);
function fit() { map.invalidateSize(); map.fitBounds(borders.getBounds(), {padding: [10, 10]}); placeLabels(); }
map.on("zoomend", placeLabels);
fit();
window.addEventListener("resize", fit);
</script></body></html>"""


def _read(name):
    return (ASSETS / name).read_text(encoding="utf-8")


def build_html(places: list, colours: dict, height: int = 520) -> str:
    """places: list of {name, region, latitude, longitude}; colours: region -> hex."""
    values = {"__CSS__": _read("leaflet.css"), "__JS__": _read("leaflet.js"),
              "__STATES__": _read("india_states.geojson"), "__PLACES__": json.dumps(places),
              "__COLOURS__": json.dumps(colours), "__LINES__": json.dumps(TWO_LINES),
              "__TILES__": TILES, "__HEIGHT__": str(height)}
    html = TEMPLATE
    for key, value in values.items():
        html = html.replace(key, value)
    return html
