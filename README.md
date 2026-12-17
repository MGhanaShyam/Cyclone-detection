# Cyclone intelligence interface

## Run

On Windows, double-click `start_dashboard.bat` to start or recover the local
dashboard at `http://localhost:8501`. Keep the launcher window open while using
the interface.

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload one or more infrared satellite images in the sidebar. Consecutive frames produce an observed motion vector; CSV, JSON, or NetCDF files can be uploaded alongside them for inspection.

The downloaded `gaia-base-v1-1.pt` file is the GAIA foundation checkpoint. It is not a supervised tropical-cyclone detector, intensity model, or calibrated forecast model. Until a fine-tuned tropical-cyclone checkpoint is added, the dashboard values are image-derived diagnostics and kinematic estimates and must not be used for safety-critical decisions.

## Model integration

`model/gaia_pipeline.py` uses GAIA's actual `GAIABase` factory and loads the raw checkpoint with `map_location`. For this configuration, valid scientific input is numeric single-channel long-wave infrared data shaped as one frame; it is converted to `[B, 1, 1, 480, 1440]`. The verified GAIA encoder output is latent tokens `[B, 769, 912]`, a mask `[B, 768]`, and restore indices `[B, 768]`.

The supplied `downstream/tropical_cyclone` code builds `CycloneLightning`, a torchvision Mask R-CNN whose inference output is a list of detection dictionaries containing boxes, labels, scores, and masks. No trained TC checkpoint is included in this project, so the dashboard does not run that architecture for cyclone predictions. A valid TC checkpoint trained on labeled satellite frames and `xyxy` cyclone bounding-box targets is required before supervised detection can be enabled.

Run the verification script from `cyclone_ai_interface`:

```powershell
..\.venv\Scripts\python.exe test_gaia_pipeline.py
```

The repository's bundled `.nc4` files are currently Git LFS pointers. Download their payloads before testing them:

```powershell
git lfs pull --include="data/IR"
```
