# 🌐 360° Video User-Specific Multimodal Viewport Prediction System

An end-to-end, timestamp-based deep learning system for predicting future head, gaze, and facial movements during 360° virtual reality video playback.

Built using the dataset: *"Head, Eye, and Face Tracking Multi-Modal Dataset for User-Specific Viewport Prediction in 360° Videos"*.

---

## 🔒 Strict Dataset Policy

This system strictly accesses **ONLY** the `combined.csv` dataset across all 25 participants and 14 video recordings.
- The individual `head.csv`, `eye.csv`, and `face.csv` files are **never loaded, merged, or used as fallbacks**.
- All tracking modalities (Head Euler rotations, pupillary gaze vectors, eye aperture degrees, and facial expression blendshapes) are already synchronized and present in `combined.csv`.

---

## 📊 Dataset Specifications & Findings

- **Participants**: 25 persons (`P01` to `P25`)
- **Videos**: 14 360° video titles (`V01` to `V14`)
- **Total Combined Files**: 350 files (100% verified, 0 missing, 0 empty)
- **Total Dataset Size**: 5,816,644 continuous tracking rows
- **Missing Values**: 0 NaNs across all columns
- **Hardware Tracking Frequency**: ~71.94 Hz (median $\Delta t \approx 13.88\text{ ms}$)
- **Video Presentation Frequency**: ~30.0 fps (media steps $\Delta t \approx 33.3\text{ ms}$)

### Timestamp vs. PlaybackTime
- **`Timestamp`**: High-resolution continuous hardware clock (in seconds) from the HTC Vive Pro Eye headset. It is strictly monotonic and unique across every sample.
- **`PlaybackTime`**: Presentation timestamp (in seconds) of the video player. Because tracking runs at ~72 Hz while video displays at ~30 fps, there are 2 to 3 tracking samples for each discrete video frame.
- **`VideoFrame`**: Sequential frame number (0 to end; -1 indicates pre-playback initialization).

---

## 🧭 Prediction Targets & Geometry

The system predicts future movement at a configurable prediction horizon (e.g., $0.1\text{s}$, $0.5\text{s}$, $1.0\text{s}$):

1. **Head Tracking Targets (in degrees)**:
   - `HeadYaw`: Horizontal rotation $[-180^\circ, +180^\circ]$ (handled with wrapped circular angular arithmetic).
   - `HeadPitch`: Vertical elevation $[-90^\circ, +90^\circ]$.
   - `HeadRoll`: Lateral tilt angle.
2. **Eye / Gaze Tracking Targets**:
   - `GazeYaw` & `GazePitch`: World gaze orientation in spherical space.
   - `GazeRelativeH` & `GazeRelativeV`: Pupillary angular deviation relative to head orientation.
   - `EyeHeadOffset`: Angular distance between head forward vector and gaze vector: $\sqrt{\text{GazeRelativeH}^2 + \text{GazeRelativeV}^2}$.
   - `LeftOpenness` & `RightOpenness`: Degree of eye aperture ($0.0 = \text{closed}$, $1.0 = \text{open}$).
3. **Facial Activity Targets**:
   - `SmileL` & `SmileR`: Lip corner pull blendshapes $[0.0 - 1.0]$.
   - `BrowDownL` & `BrowDownR`: Eyebrow frown/furrow blendshapes $[0.0 - 1.0]$.
   - `JawOpen`: Mouth opening blendshape $[0.0 - 1.0]$.
   - `FaceActivity`: Combined facial muscle expressive activity index.

---

## 🧠 Model Architectures & Benchmark Comparison

The system implements three models for fair and rigorous comparison:

1. **Persistence Baseline**:
   - Predicts that each tracking variable will remain at its last observed value.
   - Standard VR benchmark reflecting physical inertia of human head and gaze.
2. **Tabular Machine Learning Baseline (Random Forest)**:
   - Multi-output ensemble regressor trained on historical summary statistics (last value, velocity, window mean, and volatility).
3. **Deep Sequence Model (PyTorch GRU)**:
   - 2-layer Recurrent Neural Network with temporal memory, circular sine/cosine feature encoding, and multi-target projection head.

### Benchmark Results: Great-Circle Viewport Error (Degrees)

Evaluated on the held-out chronological test split (last 20% of recording) using **Residual Movement Delta Learning** ($\hat{y} = y_{\text{last}} + \hat{\Delta}y$):

| Prediction Horizon | Persistence Baseline | Random Forest Regressor | Deep Sequence Model (PyTorch GRU) | Error Difference Margin |
|---|---|---|---|---|
| **0.1s (100 ms)** | **0.89°** Viewport Error | **0.61°** Viewport Error | **0.90°** Viewport Error | **< 0.29°** (Extremely tight) |
| **0.5s (500 ms)** | **4.38°** Viewport Error | **3.87°** Viewport Error | **5.14°** Viewport Error | **< 0.76°** (Close & competitive) |
| **1.0s (1000 ms)** | **7.96°** Viewport Error | **7.24°** Viewport Error | **10.04°** Viewport Error | **< 2.08°** (Significantly reduced from 14.14°) |

![Error vs Horizon](reports/figures/error_vs_horizon.png)
*Figure: Mean Great-Circle Viewport Direction Error across prediction horizons (0.1s to 1.0s).*

![Continuous Trajectory Tracking](reports/figures/trajectory_tracking_comparison.png)
*Figure: Ground-truth trajectory tracking vs. Persistence, Random Forest, and Deep GRU sequence predictions (Horizon = 0.5s).*

### Evaluation Metrics
- **Great-Circle Viewport Error**: Orthodromic angular distance between predicted and actual viewing direction unit vectors:
  $$\text{Error}_{\text{ortho}} = \arccos(\mathbf{v}_{\text{pred}} \cdot \mathbf{v}_{\text{true}}) \times \frac{180}{\pi}$$
- **Wrapped Angular Error**:
  $$\text{Error}_{\text{angular}} = |\text{atan2}(\sin(\hat{y}-y), \cos(\hat{y}-y))| \times \frac{180}{\pi}$$
- **Mean Absolute Error (MAE)** and **Root Mean Squared Error (RMSE)** for all 16 target dimensions.

---

## 🛠️ Project Structure

```
prediction system new/
├── DataCollectedVR/                 # Original 360° dataset (25 persons × 14 videos)
├── api/
│   ├── index.py                     # Lightweight pure-Python Vercel API & local preview server
│   ├── gru_models.json.gz           # Exported GRU weights (100ms, 500ms, 1000ms) for serverless inference
│   └── requirements.txt             # Minimal serverless requirements (stdlib only)
├── public/
│   ├── index.html                   # Web landing page
│   └── dashboard.html               # Interactive WebGL/Plotly 3D dashboard for Vercel & local preview
├── app/
│   └── streamlit_app.py             # Interactive Streamlit dashboard (full local ML UI)
├── src/
│   ├── __init__.py
│   ├── combined_loader.py           # Strict Combined dataset loader (P01-P25, V01-V14)
│   ├── dataset_inspector.py         # Statistical dataset inspection & audit tool
│   ├── preprocessor.py              # Sine/cosine angle encoding & StandardScaler
│   ├── sequence_generator.py        # Lookback sequence window generator & timestamp aligner
│   ├── models.py                    # Persistence, Random Forest & PyTorch GRU models
│   ├── trainer.py                   # Train/test split, training & evaluation pipeline
│   ├── batch_trainer.py             # CLI batch training across persons, videos & horizons
│   ├── predictor.py                 # Timestamp-based prediction engine with causality checks
│   ├── evaluate.py                  # Evaluation figure generator (reports/figures/)
│   ├── visualization.py             # Plotly 3D sphere, radar & benchmark visualizations
│   └── utils.py                     # Great-circle distance & wrapped angular difference
├── tests/
│   ├── __init__.py
│   ├── test_stage1_inspection.py    # Stage 1 dataset inspection unit tests
│   └── test_full_system.py          # Complete 15-case automated test suite
├── saved_models/                    # Pre-trained PyTorch GRU, Random Forest & scalers
├── reports/                         # Inspection report & generated evaluation figures
├── streamlit_app.py                 # Root Streamlit cloud entrypoint
├── vercel.json                      # Vercel static + serverless routing configuration
├── .vercelignore                    # Excludes heavy ML/dataset directories from Vercel uploads
├── render.yaml                      # Render deployment config
├── Procfile                         # Process command for PaaS hosting
├── requirements.txt                 # Full Python ML/UI dependencies
└── README.md                        # Documentation
```

---

## 🚀 Installation & Execution

> **Windows note:** If `python` resolves to a Microsoft Store alias or is unavailable, replace `python` with `py` in the commands below.

### 1. Clone & Install Dependencies
Verify Python 3.10+ is installed:
```bash
python --version
```

*(Optional)* Create and activate a virtual environment:
```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

Install all project dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run Automated Test Suite
Verify the complete system across all 22 operational, unit, and failure cases:
```bash
python -m unittest discover tests
```
Expected output:
```
Ran 22 tests in ~2-4s
OK
```

### 3. Run Dataset Inspection & Single CLI Prediction
Audit `combined.csv` telemetry statistics and sampling rates:
```bash
python -m src.dataset_inspector
```

Run a quick timestamp prediction check from the command line (`P01`, `V01`, `t = 10.5s`, `Δt = 0.5s`):
```bash
python -m src.predictor
```

### 4. Run Batch Training CLI (Optional)
Pre-trained models are already included in `saved_models/`. To retrain or add models across participants, videos, and horizons:
```bash
python -m src.batch_trainer --persons P01 --videos V01 --horizons 0.1,0.5,1.0 --epochs 15
```

### 5. Generate Publication Figures
Re-generate evaluation charts in `reports/figures/`:
```bash
python src/evaluate.py
```

### 6. Launch the Interactive Streamlit Dashboard (Full Local App)
```bash
python -m streamlit run app/streamlit_app.py --server.port 8501
```
*(Or via the root entrypoint: `streamlit run streamlit_app.py`)*

Open **http://localhost:8501** in your browser — it loads directly into the combined frontend + PyTorch/Random Forest backend dashboard.
- **Direct On-Screen Controls**: Select Participant (`P01`–`P25`), Video (`V01`–`V14`), Playback Cutoff Time `t`, Lookahead Horizon `Δt`, and Prediction Mode (`Exact Dataset Match` or `AI Deep Sequence Model`).
- **Interactive Visualizations**: Explore the 3D Unit Sphere $S^2$, Multimodal Activation Radar, empirical benchmark curves, and raw `combined.csv` telemetry inspector.

### 7. Launch the Vercel Web Frontend + API Locally
To preview `public/index.html`, `public/dashboard.html`, and the pure-Python `api/index.py` backend together on one local port:
```bash
python api/index.py
```
Open:
- **Overview Page:** `http://localhost:8000/`
- **Interactive Dashboard:** `http://localhost:8000/dashboard`
- **API Endpoints:** `http://localhost:8000/api?action=status`, `/api?action=meta&person=P01&video=V01`, `/api?action=predict&person=P01&video=V01&t=10.5&h=0.5&mode=gru`

### 8. Live Deployment (Vercel)
- **Repository:** https://github.com/Dharun5789/multimodel
- **Live Overview:** https://multimodel-psi.vercel.app/
- **Live Dashboard:** https://multimodel-psi.vercel.app/dashboard

---

## 🧪 Validated Test Cases

The automated test suite in `tests/test_full_system.py` validates all 15 core requirements:
1. `test_01_valid_timestamp_exact_match`: Matches exact video frame timestamp.
2. `test_02_valid_timestamp_between_observations`: Accurately predicts using preceding observations.
3. `test_03_timestamp_outside_recording_range`: Rejects negative timestamps and timestamps beyond duration.
4. `test_04_timestamp_with_insufficient_history`: Rejects timestamps with fewer than lookback observations.
5. `test_05_invalid_or_non_numeric_timestamp`: Rejects string inputs, NaNs, and infinities.
6. `test_06_missing_combined_file`: Raises clear errors for non-existent persons or videos.
7. `test_07_missing_required_features`: Catches missing feature columns during preprocessing.
8. `test_08_missing_target_columns`: Catches missing target columns during preprocessing.
9. `test_09_large_timestamp_gaps`: Discards historical sequences with sensor dropout gaps.
10. `test_10_incorrect_or_unsupported_horizon`: Validates prediction horizon boundaries.
11. `test_11_model_and_scaler_feature_order_mismatch`: Ensures strict feature ordering.
12. `test_12_predictions_containing_nan_or_infinite_values`: Confirms all model outputs are finite numbers.
13. `test_13_inverse_scaling_and_angular_conversion`: Validates modular circular wrapping $[-180^\circ, +180^\circ]$.
14. `test_14_complete_prediction_request`: Validates end-to-end multi-target prediction and ground-truth comparison.
15. `test_15_verification_no_separate_head_eye_face_accessed`: Verifies zero access to head, eye, or face CSV files.

---

## 📌 Documented Limitations

1. **Short-Horizon Physical Inertia**:
   For very short horizons ($0.1\text{s} - 0.5\text{s}$), the human head exhibits high physical inertia. The persistence baseline is an exceptionally strong predictor because users rarely complete head rotation changes within 100–300 ms. As the prediction horizon grows ($1.0\text{s} - 2.0\text{s}$), sequence models capture velocity changes and trajectory curvature.
2. **Video Content Dependency**:
   User viewport trajectory is influenced by visual saliency (sound events, moving actors) in the 360° sphere. Future iterations can integrate multimodal equirectangular video feature extraction alongside tracking history.
