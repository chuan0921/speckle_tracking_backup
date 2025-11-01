# Modular Plane Wave Speckle Tracking

This directory contains a modularized version of the plane wave ultrasound simulation and speckle tracking analysis.

## File Structure

```
scripts/
├── zipper_structure.py         # Transducer element configuration module
├── generate_images.py           # Image generation (run once)
├── analyze_velocity.py          # Velocity analysis (run multiple times)
├── Laminar_Xdir_PlaneWave.py   # Original monolithic version (reference)
└── Laminar_Xdir.py              # Original focused beam version

results/
└── planewave_YYYYMMDD_HHMMSS/
    ├── images/
    │   └── simulation_data.npz         # Pre-generated images (NPZ)
    ├── metadata/
    │   ├── simulation_params.csv       # Simulation parameters
    │   └── element_config.csv          # Element configuration
    ├── analysis_results/
    │   ├── ncc_data.csv                # NCC values per frame
    │   ├── velocity_profile.csv        # Velocity comparison
    │   └── summary.csv                 # Summary statistics
    └── figures/
        ├── rayleigh_amplitudes.png
        ├── rayleigh_envelope.png
        ├── ncc_curves.png
        └── velocity_profile.png
```

## Workflow

### Step 1: Generate Images (One-time, ~10-30 min)

```bash
cd scripts
python generate_images.py
```

**What it does:**
- Generates scatterers with fixed seed (reproducible)
- Creates reference frame using Element 0
- Creates 50 moving frames using Element 1
- Saves images as NPZ (compressed, fast)
- Saves parameters as CSV
- Generates Rayleigh distribution verification plots

**Output:**
- `results/planewave_YYYYMMDD_HHMMSS/images/simulation_data.npz`
- `results/planewave_YYYYMMDD_HHMMSS/metadata/*.csv`
- `results/planewave_YYYYMMDD_HHMMSS/figures/rayleigh_*.png`

---

### Step 2: Analyze Velocity (Fast, ~seconds)

```bash
python analyze_velocity.py
```

Or specify a specific simulation:
```bash
python analyze_velocity.py ../results/planewave_20250127_143022/images/simulation_data.npz
```

**What it does:**
- Loads pre-generated images from NPZ
- Performs speckle tracking (NCC search)
- Calculates velocities
- Saves results as CSV
- Generates analysis figures

**Output:**
- `analysis_results/ncc_data.csv`
- `analysis_results/velocity_profile.csv`
- `analysis_results/summary.csv`
- `figures/ncc_curves.png`
- `figures/velocity_profile.png`

---

### Step 3: Iterate on Analysis (Instant)

You can modify `analyze_velocity.py` to test different parameters:

```python
# In analyze_velocity.py, modify these parameters:
results = analyze_velocity(
    data_filepath,
    roi_size=1.5,              # Try: 1.0, 2.0, 3.0
    search_window_size=3.0,    # Try: 2.0, 4.0, 5.0
    num_rois=10                # Try: 5, 15, 20
)
```

Then re-run (instantly):
```bash
python analyze_velocity.py
```

**No need to regenerate images!** You can test different algorithms on the same image data.

---

## Module Usage

### zipper_structure.py

```python
from zipper_structure import get_zipper_config, print_element_info

# Get configuration for xz velocity measurement
config = get_zipper_config(mode='xz_velocity')

# Print element information
print_element_info(config)

# Access configuration
element_centers = config['element_centers']
odd_idx = config['odd_idx']    # [0] - Element 0 for reference
even_idx = config['even_idx']  # [1] - Element 1 for moving

# For y-velocity measurement (future):
config_y = get_zipper_config(mode='y_velocity')
# odd_idx = [0], even_idx = [2]
```

---

## Advantages

✅ **Time Saving**
- Generate images once (~20 min)
- Test algorithms multiple times (~10 sec each)
- No waiting for simulation during debugging

✅ **Reproducibility**
- Fixed random seed (42)
- Same scatterers for all tests
- Easy to compare different methods

✅ **Modularity**
- Clean separation of concerns
- Easy to debug individual components
- Reusable transducer configuration

✅ **Data Portability**
- NPZ format: Efficient, compressed
- CSV format: Human-readable, shareable
- Can share results without sharing code

---

## Testing Different Parameters

### Simulation Parameters (in generate_images.py)

```python
num_scatterers = 3000    # Scatterer density
num_frames = 50          # Number of frames
dx = 0.02                # Spatial resolution (mm)
PLANE_WAVE_ANGLES = [-15, 0, 15]  # Compound angles
```

**Note:** Changing these requires re-running `generate_images.py`

### Analysis Parameters (in analyze_velocity.py)

```python
roi_size = 1.5           # ROI size (mm)
search_window_size = 3.0 # Search window (mm)
num_rois = 10            # Number of ROIs
```

**Note:** Changing these is instant, no image regeneration needed!

---

## Quick Start Example

```bash
# 1. Generate images (first time only)
python generate_images.py

# 2. Analyze with default parameters
python analyze_velocity.py

# 3. Check results
cd ../results/planewave_*/analysis_results/
cat summary.csv

# 4. Modify roi_size in analyze_velocity.py and re-run
python analyze_velocity.py

# 5. Compare results
diff planewave_run1/analysis_results/summary.csv \
     planewave_run2/analysis_results/summary.csv
```

---

## Tips

1. **Start small for testing**: In `generate_images.py`, use:
   - `num_scatterers = 500`
   - `num_frames = 10`
   - This generates images in ~2 minutes

2. **Full quality**: Use:
   - `num_scatterers = 3000`
   - `num_frames = 50`

3. **Check NCC values**: In `analysis_results/summary.csv`, look for:
   - `Mean_NCC > 0.7`: Good tracking
   - `Mean_NCC < 0.5`: May need to adjust parameters

4. **Debug mode**: Add print statements in `analyze_velocity.py` to inspect intermediate results

---

## Comparison with Original

| Feature | Original (Laminar_Xdir_PlaneWave.py) | Modular Version |
|---------|--------------------------------------|-----------------|
| Lines of code | ~1000 | ~300 per file |
| Debugging | Hard (monolithic) | Easy (modular) |
| Testing algorithms | Re-run entire simulation | Just re-run analysis |
| Time per test | 20-30 minutes | 10 seconds |
| Reproducibility | Random each time | Fixed seed |
| Code reuse | Hard | Easy (import modules) |

---

## Contact

For questions or issues, please check the original `Laminar_Xdir_PlaneWave.py` for reference implementation.
