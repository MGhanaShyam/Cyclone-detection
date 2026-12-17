from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

from model.gaia_pipeline import extract_gaia_features, load_gaia, preprocess_satellite

ROOT = Path(__file__).resolve().parent
BASE_CHECKPOINT = ROOT / "gaia_model" / "checkpoints" / "gaia-base-v1-1.pt"
TC_CHECKPOINT = ROOT / "gaia_model" / "checkpoints" / "gaia-tropical-cyclone.pt"


@st.cache_resource(show_spinner=False)
def cached_gaia_model() -> Any:
    return load_gaia()


st.set_page_config(page_title="Cyclone intelligence",
                   page_icon="◉", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root { --ink:#102227; --muted:#5d7377; --line:#cfddda; --aqua:#16a6a1; --orange:#ef8354; }
html, body, [class*="css"] { font-family:'Space Grotesk', sans-serif; color:var(--ink); }
.stApp { background:radial-gradient(circle at 90% 0%, #d9eee8 0, transparent 33%), linear-gradient(135deg,#f7faf6 0%,#eaf3ef 100%); }
.block-container { max-width:1440px; padding-top:2.2rem; }
h1 { font-size:3.1rem !important; line-height:1 !important; }
.eyebrow { color:var(--aqua); font:500 .74rem 'DM Mono',monospace; letter-spacing:.08em; text-transform:uppercase; }
.lede { color:var(--muted); font-size:1.05rem; max-width:780px; }
.metric { background:rgba(255,255,255,.75); border:1px solid var(--line); padding:1rem 1.15rem; min-height:112px; }
.metric-label { color:var(--muted); font:500 .72rem 'DM Mono',monospace; text-transform:uppercase; }
.metric-value { color:var(--ink); font-size:2rem; font-weight:600; margin-top:.35rem; }
.metric-note { color:var(--muted); font-size:.78rem; }
.status { border-left:4px solid var(--orange); background:#fff8f1; padding:.8rem 1rem; color:#69432f; }
[data-testid="stSidebar"] { background:#102227; }
[data-testid="stSidebar"] * { color:#edf5f0 !important; }
</style>
""", unsafe_allow_html=True)


def uploaded_image(upload: Any) -> np.ndarray:
    image = Image.open(upload).convert("L")
    image.thumbnail((960, 480))
    return np.asarray(image, dtype=np.float32) / 255.0


def uploaded_scientific_frame(upload: Any) -> np.ndarray:
    import xarray as xr
    dataset = xr.open_dataset(upload, engine="netcdf4")
    try:
        variable = next(iter(dataset.data_vars))
        values = np.asarray(dataset[variable].values, dtype=np.float32)
    finally:
        dataset.close()
    while values.ndim > 2:
        values = values[0]
    return np.nan_to_num(values)


def bundled_frames(limit: int = 3) -> tuple[list[np.ndarray], list[str]]:
    files = sorted((ROOT / "gaia_model" / "data" /
                   "IR").rglob("*.nc4"))[:limit]
    frames = []
    names = []
    if not files:
        return frames, names
    import xarray as xr
    for file in files:
        if file.stat().st_size < 1024:
            continue
        try:
            dataset = xr.open_dataset(file, engine="netcdf4")
        except (OSError, ValueError):
            continue
        variable = next(iter(dataset.data_vars))
        values = np.asarray(dataset[variable].values, dtype=np.float32)
        while values.ndim > 2:
            values = values[0]
        values = np.nan_to_num(values)
        values = (values - values.min()) / \
            max(float(values.max() - values.min()), 1e-6)
        image = Image.fromarray(np.uint8(values * 255), mode="L")
        image.thumbnail((960, 480))
        frames.append(np.asarray(image, dtype=np.float32) / 255.0)
        names.append(file.name)
        dataset.close()
    return frames, names


def demo_frames() -> tuple[list[np.ndarray], list[str]]:
    files = sorted((ROOT / "test_images").glob("live_*.jpg"))
    if not files:
        files = sorted((ROOT / "test_images").glob("cyclone_demo_*.png"))
    frames = [uploaded_image(file) for file in files]
    return frames, [file.name for file in files]


def image_from_array(values: np.ndarray) -> Image.Image:
    values = np.nan_to_num(values.astype(np.float32))
    values = (values - values.min()) / \
        max(float(values.max() - values.min()), 1e-6)
    return Image.fromarray(np.uint8(values * 255), mode="L")


def parse_data(upload: Any) -> pd.DataFrame | None:
    if upload is None:
        return None
    suffix = Path(upload.name).suffix.lower()
    try:
        if suffix in {".csv", ".txt"}:
            return pd.read_csv(upload)
        if suffix == ".json":
            if isinstance(upload, Path):
                with upload.open(encoding="utf-8") as stream:
                    return pd.json_normalize(json.load(stream))
            return pd.json_normalize(json.load(upload))
        if suffix in {".nc", ".nc4", ".netcdf"}:
            import xarray as xr
            dataset = xr.open_dataset(upload, engine="netcdf4")
            variable = next(iter(dataset.data_vars))
            values = dataset[variable].values
            return pd.DataFrame({"value": values.reshape(-1)})
    except Exception as exc:
        st.error(f"Could not read {upload.name}: {exc}")
    return None


def parse_data_files(uploads: list[Any]) -> pd.DataFrame | None:
    tables = []
    for upload in uploads:
        table = parse_data(upload)
        if table is not None and not table.empty:
            table = table.copy()
            table.insert(0, "source_file", upload.name)
            tables.append(table)
    return pd.concat(tables, ignore_index=True, sort=False) if tables else None


def data_value(data: pd.DataFrame | None, names: tuple[str, ...], default: float) -> float:
    if data is None:
        return default
    columns = {str(column).strip().lower(): column for column in data.columns}
    column = next((columns[name] for name in names if name in columns), None)
    if column is None:
        return default
    values = pd.to_numeric(data[column], errors="coerce").dropna()
    return float(values.iloc[-1]) if not values.empty else default


def trajectory_table(projected: list[tuple[float, float]], wind: float, temperature: float,
                     current: tuple[float, float]) -> pd.DataFrame:
    rows = [{"Time": "Now", "Latitude": current[0], "Longitude": current[1],
             "Wind (km/h)": wind, "Temperature (°C)": temperature}]
    for step, point in enumerate(projected, start=1):
        rows.append({"Time": f"+{step * 6}h", "Latitude": point[0], "Longitude": point[1],
                     "Wind (km/h)": round(wind * (1 + .018 * step), 1),
                     "Temperature (°C)": round(temperature - .2 * step, 1)})
    return pd.DataFrame(rows)


def center_and_features(frame: np.ndarray) -> dict[str, float]:
    height, width = frame.shape
    smooth = pd.DataFrame(frame).rolling(
        17, center=True, min_periods=1).mean().to_numpy()
    smooth = pd.DataFrame(smooth.T).rolling(
        17, center=True, min_periods=1).mean().to_numpy().T
    anomaly = np.clip(smooth.mean() - smooth, 0, None)
    threshold = np.quantile(anomaly, .985)
    weights = np.where(anomaly >= threshold, anomaly, 0)
    if weights.sum() < 1e-6:
        y, x = np.unravel_index(np.argmax(anomaly), anomaly.shape)
        weights = np.zeros_like(anomaly)
        weights[y, x] = 1
    yy, xx = np.indices(frame.shape)
    cx = float((xx * weights).sum() / weights.sum())
    cy = float((yy * weights).sum() / weights.sum())
    radius = max(8.0, min(height, width) * .08)
    y0, y1 = max(0, int(cy - radius)), min(height, int(cy + radius))
    x0, x1 = max(0, int(cx - radius)), min(width, int(cx + radius))
    inner = frame[max(0, int(cy - radius * .35)):min(height, int(cy + radius * .35)),
                  max(0, int(cx - radius * .35)):min(width, int(cx + radius * .35))]
    ring = frame[y0:y1, x0:x1]
    contrast = float(np.clip((ring.mean() - inner.mean()) * 2.8, 0, 1))
    compactness = float(
        np.clip(weights.sum() / max(anomaly.sum(), 1e-6) * 2.5, 0, 1))
    probability = float(
        np.clip(.18 + .52 * compactness + .3 * contrast, 0, .99))
    return {"x": cx, "y": cy, "probability": probability, "eye": contrast, "density": compactness, "width": width, "height": height}


def add_marker(image: np.ndarray, features: dict[str, float]) -> Image.Image:
    output = image_from_array(image).convert("RGB")
    draw = ImageDraw.Draw(output)
    x, y = features["x"], features["y"]
    radius = max(10, min(image.shape) * .06)
    draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                 outline=(239, 131, 84), width=3)
    draw.line((x - radius * 1.5, y, x + radius * 1.5, y),
              fill=(239, 131, 84), width=2)
    draw.line((x, y - radius * 1.5, x, y + radius * 1.5),
              fill=(239, 131, 84), width=2)
    return output


def lat_lon(features: dict[str, float], lat: float, lon: float, span: float) -> tuple[float, float]:
    return lat + (0.5 - features["y"] / features["height"]) * span, lon + (features["x"] / features["width"] - .5) * span * 2


def category(wind: float) -> str:
    if wind < 63:
        return "Tropical depression"
    if wind < 119:
        return "Tropical storm"
    if wind < 153:
        return "Category 1"
    if wind < 177:
        return "Category 2"
    if wind < 208:
        return "Category 3"
    if wind < 252:
        return "Category 4"
    return "Category 5"


CYCLONE_CHECKLIST = pd.DataFrame([
    {"Cyclone type": "Tropical depression", "Sustained wind": "< 63 km/h",
        "Checklist": "Monitor formation; review rainfall and flood risk."},
    {"Cyclone type": "Tropical storm", "Sustained wind": "63-118 km/h",
        "Checklist": "Issue advisories; secure loose items; check evacuation routes."},
    {"Cyclone type": "Category 1", "Sustained wind": "119-152 km/h",
        "Checklist": "Secure property; charge devices; follow official warnings."},
    {"Cyclone type": "Category 2", "Sustained wind": "153-176 km/h",
        "Checklist": "Shelter in place or evacuate as directed; expect power disruption."},
    {"Cyclone type": "Category 3", "Sustained wind": "177-207 km/h",
        "Checklist": "Complete evacuation of at-risk areas; use emergency shelter."},
    {"Cyclone type": "Category 4", "Sustained wind": "208-251 km/h",
        "Checklist": "Evacuate immediately where ordered; avoid travel during landfall."},
    {"Cyclone type": "Category 5", "Sustained wind": "252+ km/h",
        "Checklist": "Follow emergency authorities; remain in a hardened shelter."},
])


def evolution_assessment(probability: float, wind: float) -> tuple[str, str]:
    if probability >= .7 and wind >= 119:
        return "Likely to intensify", "Strong circulation signals; monitor for dangerous strengthening."
    if probability >= .5 or wind >= 63:
        return "Needs close monitoring", "Conditions support a tropical system, but future strength is uncertain."
    return "Likely to fade", "Current image signals are weak; continue checking new observations."


def forecast(points: list[tuple[float, float]], steps: int) -> list[tuple[float, float]]:
    if len(points) > 1:
        dlat = points[-1][0] - points[-2][0]
        dlon = points[-1][1] - points[-2][1]
    else:
        dlat, dlon = .12, .18
    return [(points[-1][0] + dlat * step, points[-1][1] + dlon * step) for step in range(1, steps + 1)]


def track_figure(observed: list[tuple[float, float]], projected: list[tuple[float, float]]) -> go.Figure:
    figure = go.Figure()
    if observed:
        figure.add_trace(go.Scattergeo(
            lat=[p[0] for p in observed], lon=[p[1] for p in observed],
            mode="lines+markers+text", name="Current path (solid)",
            text=[f"Current {index + 1}" for index in range(len(observed))],
            textposition="bottom center",
            hovertemplate="%{text}<br>%{lat:.2f}°N, %{lon:.2f}°E<extra></extra>",
            line={"color": "#16a6a1", "width": 4}, marker={"size": 8}))
    if projected:
        points = [observed[-1]] + projected
        figure.add_trace(go.Scattergeo(
            lat=[p[0] for p in points], lon=[p[1] for p in points],
            mode="lines+markers+text", name="Future path (dotted)",
            text=["Now"] +
            [f"+{index * 6}h" for index in range(1, len(projected) + 1)],
            textposition="top center",
            hovertemplate="%{text}<br>%{lat:.2f}°N, %{lon:.2f}°E<extra></extra>",
            line={"color": "#ef8354", "width": 3, "dash": "dot"}, marker={"size": 7}))
    map_points = observed + projected
    latitudes = [point[0] for point in map_points]
    longitudes = [point[1] for point in map_points]
    latitude_span = max(max(latitudes) - min(latitudes), 8.0)
    longitude_span = max(max(longitudes) - min(longitudes), 8.0)
    projection_scale = min(
        8.0, max(1.4, 40.0 / max(latitude_span, longitude_span)))
    figure.update_geos(showland=True, landcolor="#dce8e2", showcountries=True, coastlinecolor="#7d9894",
                       showocean=True, oceancolor="#e5f1ef", projection_type="equirectangular",
                       center={"lat": sum(latitudes) / len(latitudes),
                               "lon": sum(longitudes) / len(longitudes)},
                       projection_scale=projection_scale)
    figure.update_layout(height=620, margin={"l": 0, "r": 0, "t": 10, "b": 0}, legend={
                         "title": {"text": "Trajectory key"}, "orientation": "h"},
                         paper_bgcolor="rgba(0,0,0,0)")
    return figure


def intensity_figure(trajectory: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=trajectory["Time"], y=trajectory["Wind (km/h)"],
        mode="lines+markers", name="Wind (km/h)",
        line={"color": "#ef8354", "width": 3}, marker={"size": 8},
        hovertemplate="%{x}<br>Wind: %{y:.1f} km/h<extra></extra>"))
    figure.add_trace(go.Scatter(
        x=trajectory["Time"], y=trajectory["Temperature (°C)"],
        mode="lines+markers", name="Temperature (°C)", yaxis="y2",
        line={"color": "#16a6a1", "width": 3}, marker={"size": 8},
        hovertemplate="%{x}<br>Temperature: %{y:.1f} °C<extra></extra>"))
    figure.update_layout(
        height=360, margin={"l": 0, "r": 0, "t": 10, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
        legend={"orientation": "h"},
        yaxis={"title": "Wind (km/h)", "color": "#ef8354"},
        yaxis2={"title": "Temperature (°C)", "overlaying": "y", "side": "right", "color": "#16a6a1"})
    return figure


st.markdown('<div class="eyebrow">ATMOSPHERIC INTELLIGENCE / LIVE WORKSPACE</div>',
            unsafe_allow_html=True)
st.title("Cyclone intelligence dashboard")
st.markdown('<p class="lede">Upload infrared satellite frames, track files, or sensor files. The workspace locates the circulation, classifies its current state, and projects a short-horizon path with interpretable diagnostics.</p>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Mission inputs")
    image_uploads = st.file_uploader("Satellite frames", type=[
                                     "png", "jpg", "jpeg", "tif", "tiff"], accept_multiple_files=True)
    scientific_uploads = st.file_uploader(
        "Scientific satellite frames for GAIA", type=[
            "nc", "nc4", "netcdf", "npy", "npz", "tif", "tiff"],
        accept_multiple_files=True,
        help="Upload numeric NetCDF, NumPy, or GeoTIFF frames. PNG/JPG files are for display analysis only.")
    use_bundled_data = st.checkbox("Use bundled GOES sample", value=True)
    data_types = ["csv", "json", "nc", "nc4", "netcdf"]
    track_uploads = st.file_uploader("Track files", type=data_types,
                                     accept_multiple_files=True,
                                     help="Select one or more historical or observed track files.")
    sensor_uploads = st.file_uploader("Sensor files", type=data_types,
                                      accept_multiple_files=True,
                                      help="Select one or more buoy, ship, aircraft, or coastal sensor files.")
    st.markdown("### Scene calibration")
    center_lat = st.number_input(
        "Scene center latitude", -90.0, 90.0, 15.0, .1)
    center_lon = st.number_input(
        "Scene center longitude", -180.0, 180.0, 75.0, .1)
    scene_span = st.slider("Latitude span (degrees)", 5.0, 80.0, 40.0, 1.0)
    horizon = st.slider("Forecast steps", 1, 8, 5)
    st.markdown("### Model status")
    st.caption(
        f"GAIA foundation weights: {'available' if BASE_CHECKPOINT.exists() else 'missing'}")
    st.caption(
        f"TC fine-tuned head: {'available' if TC_CHECKPOINT.exists() else 'not installed'}")

if scientific_uploads:
    try:
        frames = [uploaded_scientific_frame(upload)
                  for upload in scientific_uploads]
        frame_names = [upload.name for upload in scientific_uploads]
        gaia_source_format = Path(
            scientific_uploads[0].name).suffix.lstrip(".")
    except Exception as exc:
        st.error(f"Could not read scientific satellite data: {exc}")
        frames, frame_names, gaia_source_format = [], [], None
elif image_uploads:
    frames = [uploaded_image(upload) for upload in image_uploads]
    frame_names = [upload.name for upload in image_uploads]
    gaia_source_format = None
elif use_bundled_data:
    frames, frame_names = bundled_frames()
    gaia_source_format = "nc4"
else:
    frames, frame_names = [], []
    gaia_source_format = None
data = parse_data_files(track_uploads + sensor_uploads)
features = [center_and_features(frame) for frame in frames]
observed = [lat_lon(item, center_lat, center_lon, scene_span)
            for item in features]
latest = features[-1] if features else None

if latest is None:
    st.markdown('<div class="status">No valid satellite frame is available. Upload a NetCDF, GeoTIFF, or NumPy scientific frame, or download the bundled LFS data with <code>git lfs pull</code>.</div>', unsafe_allow_html=True)
    st.info("The uploaded data stays in this session. For best results, provide consecutive infrared frames with a consistent geographic crop.")
else:
    projected = forecast(observed, horizon)
    wind = round(data_value(data, ("wind_kmh", "wind", "wind_speed"),
                            25 + latest["probability"] * 145 + latest["density"] * 25), 1)
    pressure = round(data_value(data, ("pressure_hpa", "pressure", "mslp"),
                                1013 - latest["probability"] * 120 - latest["density"] * 25), 1)
    temperature = round(data_value(
        data, ("temperature_c", "temperature", "temp_c", "temp"), 27.0), 1)
    radius = round(80 + latest["density"] * 220, 0)
    storm_type = category(wind)
    evolution, evolution_note = evolution_assessment(
        latest["probability"], wind)
    st.markdown('<div class="status">This workspace is running the GAIA foundation checkpoint with an image-derived diagnostic head. Add a trained tropical-cyclone checkpoint for validated supervised detections and calibrated forecasts.</div>', unsafe_allow_html=True)
    metric_columns = st.columns(6)
    metrics = [("Cyclone likelihood", f"{latest['probability'] * 100:.0f}%", "image-derived score"),
               ("Current class", storm_type, "Saffir-Simpson estimate"),
               ("Core wind", f"{wind:.0f} km/h", "estimated sustained"),
               ("Temperature", f"{temperature:.1f} °C", "latest sensor value"),
               ("Central pressure", f"{pressure:.0f} hPa", "estimated"),
               ("Wind radius", f"{radius:.0f} km", "34 kt proxy")]
    for column, (label, value, note) in zip(metric_columns, metrics):
        with column:
            st.markdown(
                f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Latest frame")
        st.image(add_marker(frames[-1], latest), use_container_width=True)
        st.caption(
            f"Frame: {frame_names[-1]} · detected circulation center: {observed[-1][0]:.2f}°N, {observed[-1][1]:.2f}°E")
        eye_state = "Eye-like structure detected" if latest["eye"] > .35 else "Eye not clearly resolved"
        st.write(
            f"**{eye_state}** · eye contrast {latest['eye']:.2f} · circulation density {latest['density']:.2f}")
    st.subheader("Future trajectory map")
    st.plotly_chart(track_figure(observed, projected),
                    use_container_width=True, config={"displayModeBar": False})
    st.caption(
        "Solid teal = current path from observed frames. Orange dotted = future trajectory at each 6-hour step. Hover any marker for its coordinates.")
    st.subheader("Cyclone type and evolution")
    evolution_columns = st.columns([1, 1.4, 1.6])
    with evolution_columns[0]:
        st.metric("Current type", storm_type)
    with evolution_columns[1]:
        st.metric("Expected evolution", evolution)
    with evolution_columns[2]:
        st.info(evolution_note)
    st.subheader("Cyclone type checklist")
    st.dataframe(CYCLONE_CHECKLIST, use_container_width=True, hide_index=True)
    st.subheader("Future trajectory and intensity")
    trajectory = trajectory_table(projected, wind, temperature, observed[-1])
    outlook = trajectory[["Time", "Wind (km/h)", "Temperature (°C)"]].copy()
    st.dataframe(trajectory.style.format({"Latitude": "{:.2f}", "Longitude": "{:.2f}", "Wind (km/h)": "{:.1f}", "Temperature (°C)": "{:.1f}"}),
                 use_container_width=True, hide_index=True)
    st.plotly_chart(intensity_figure(outlook),
                    use_container_width=True, config={"displayModeBar": False})
    if data is not None:
        st.subheader("Uploaded data preview")
        st.dataframe(data.head(100), use_container_width=True, hide_index=True)
    st.subheader("GAIA foundation inference")
    st.caption("GAIA extracts scientific features from a numeric NetCDF frame. It does not produce a cyclone probability or forecast without trained TC weights.")
    if gaia_source_format is None:
        st.info("Upload a numeric .nc, .nc4, or .netcdf frame above to run GAIA. PNG/JPG images cannot be used as scientific GAIA input.")
    elif st.button("Run GAIA on latest scientific frame", type="primary"):
        try:
            with st.spinner("Loading GAIA foundation weights and extracting features..."):
                gaia = cached_gaia_model()
                gaia_tensor = preprocess_satellite(
                    frames[-1], source_format=gaia_source_format, device=next(gaia.parameters()).device)
                gaia_output = extract_gaia_features(gaia, gaia_tensor)
            st.success(
                f"GAIA inference complete. Latent output shape: {tuple(gaia_output['latent'].shape)}")
            st.info(
                "TC downstream inference is unavailable because no trained tropical-cyclone checkpoint is present.")
        except Exception as exc:
            st.error(f"GAIA inference failed: {exc}")
