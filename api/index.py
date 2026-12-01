"""Lightweight Vercel Serverless Backend for 360° Multimodal Viewport Prediction.

Uses Python standard library only (zero external packages) so Vercel deployments
stay fast and well within serverless size limits. Fetches combined.csv on demand
from local DataCollectedVR/ (when available) or from GitHub Raw, and runs either
exact dataset matching or pure-Python GRU inference using exported weights.
"""

from collections import OrderedDict
import csv
import gzip
from http.server import BaseHTTPRequestHandler
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"
DATA_ROOT = PROJECT_ROOT / "DataCollectedVR"
GRU_WEIGHTS_FILE = Path(__file__).resolve().parent / "gru_models.json.gz"

GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/Dharun5789/multimodel/main/DataCollectedVR"
)

PERSON_DIRS: Dict[str, str] = {
    "P01": "P001-20260710T102047Z-2-001/P001",
    "P02": "P002-20260710T102051Z-2-001/P002",
    "P03": "P003-20260710T102120Z-2-001/P003",
    "P04": "P004-20260710T102123Z-2-001/P004",
    "P05": "P005-20260710T102126Z-2-001/P005",
    "P06": "P006-20260710T102130Z-2-001/P006",
    "P07": "P007-20260710T102134Z-2-001/P007",
    "P08": "P008-20260710T102138Z-2-001/P008",
    "P09": "P009-20260710T102139Z-2-001/P009",
    "P10": "P010-20260710T102143Z-2-001/P010",
    "P11": "P011-20260710T102146Z-2-001/P011",
    "P12": "P012-20260710T102148Z-2-001/P012",
    "P13": "P013-20260710T102421Z-2-001/P013",
    "P14": "P014-20260710T102154Z-2-001/P014",
    "P15": "P015-20260710T102158Z-2-001/P015",
    "P16": "P016-20260710T102202Z-2-001/P016",
    "P17": "P017-20260710T102206Z-2-001/P017",
    "P18": "P018-20260710T102210Z-2-001/P018",
    "P19": "P019-20260710T102213Z-2-001/P019",
    "P20": "P020-20260710T102216Z-2-001/P020",
    "P21": "P021-20260710T102220Z-2-001/P021",
    "P22": "P022-20260710T102224Z-2-001/P022",
    "P23": "P023-20260710T102227Z-2-001/P023",
    "P24": "P024-20260710T102230Z-2-001/P024",
    "P25": "P025-20260710T102233Z-2-001/P025",
}

VIDEO_NAMES_MAP: Dict[str, str] = {
    "V01": "video_01_Weekly_Idol-Dancing",
    "V02": "video_02_Damai_Music_Live-Vocie_Toy",
    "V03": "video_03_Rio_Olympics_VR_Interview",
    "V04": "video_04_Female_Basketball_Match",
    "V05": "video_05_SHOWTIME_Boxing",
    "V06": "video_06_Rosa_Khutor_Ski_360",
    "V07": "video_07_Hammerhead_Shark_NatGeo_360",
    "V08": "video_08_Freestyle_Skiing",
    "V09": "video_09_Google_Spotlight-HELP",
    "V10": "video_10_Deep_Ocean_Horror_360",
    "V11": "video_11_GoPro_VR-Tahiti_Surf",
    "V12": "video_12_LOSC_Football",
    "V13": "video_13_Jungle_Book_360",
    "V14": "video_14_Death_Note_VR",
}

DEFAULT_TARGET_COLUMNS: List[str] = [
    "HeadYaw",
    "HeadPitch",
    "HeadRoll",
    "GazeYaw",
    "GazePitch",
    "GazeRelativeH",
    "GazeRelativeV",
    "EyeHeadOffset",
    "LeftOpenness",
    "RightOpenness",
    "SmileL",
    "SmileR",
    "BrowDownL",
    "BrowDownR",
    "JawOpen",
    "FaceActivity",
]

CIRCULAR_COLUMNS = {"HeadYaw", "GazeYaw", "AbsoluteGazeYaw"}

# Small bounded cache to keep serverless memory footprint low
_SESSION_CACHE: "OrderedDict[Tuple[str, str], Dict[str, Any]]" = OrderedDict()
_MAX_CACHED_SESSIONS = 4
_GRU_MODELS_CACHE: Optional[Dict[str, Any]] = None


def _load_gru_models() -> Dict[str, Any]:
    global _GRU_MODELS_CACHE
    if _GRU_MODELS_CACHE is None:
        with gzip.open(GRU_WEIGHTS_FILE, "rt", encoding="utf-8") as f:
            _GRU_MODELS_CACHE = json.load(f)
    return _GRU_MODELS_CACHE


def _wrap_angle(deg: float) -> float:
    return ((deg + 180.0) % 360.0) - 180.0


def _angular_diff(a: float, b: float) -> float:
    d = math.radians(a - b)
    return abs(math.degrees(math.atan2(math.sin(d), math.cos(d))))


def _orthodromic_dist(yaw1: float, pitch1: float, yaw2: float, pitch2: float) -> float:
    y1, p1 = math.radians(yaw1), math.radians(pitch1)
    y2, p2 = math.radians(yaw2), math.radians(pitch2)
    dot = (
        math.cos(p1) * math.sin(y1) * math.cos(p2) * math.sin(y2)
        + math.sin(p1) * math.sin(p2)
        + math.cos(p1) * math.cos(y1) * math.cos(p2) * math.cos(y2)
    )
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(math.acos(dot))


def _load_session_csv(person_id: str, video_id: str) -> Dict[str, Any]:
    p = person_id.strip().upper()
    v = video_id.strip().upper()
    if p not in PERSON_DIRS:
        raise ValueError(f"Unknown participant ID: {person_id}")
    if v not in VIDEO_NAMES_MAP:
        raise ValueError(f"Unknown video ID: {video_id}")

    key = (p, v)
    if key in _SESSION_CACHE:
        _SESSION_CACHE.move_to_end(key)
        return _SESSION_CACHE[key]

    rel_path = f"{PERSON_DIRS[p]}/{VIDEO_NAMES_MAP[v]}/combined.csv"
    local_file = DATA_ROOT / rel_path
    if local_file.exists():
        raw_text = local_file.read_text(encoding="utf-8-sig")
    else:
        url = f"{GITHUB_RAW_BASE}/{rel_path}"
        req = urllib.request.Request(url, headers={"User-Agent": "multimodel-vercel/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw_text = resp.read().decode("utf-8-sig")

    reader = csv.DictReader(io.StringIO(raw_text))
    columns = reader.fieldnames or []
    rows: List[Dict[str, float]] = []
    for raw_row in reader:
        parsed: Dict[str, float] = {}
        for col in columns:
            val = raw_row.get(col, "")
            try:
                parsed[col] = float(val)
            except (TypeError, ValueError):
                parsed[col] = 0.0
        rows.append(parsed)

    if not rows:
        raise ValueError(f"Dataset is empty for {p}/{v}")

    play_times = [r["PlaybackTime"] for r in rows]
    session_data = {
        "columns": columns,
        "rows": rows,
        "play_times": play_times,
        "min_play": min(play_times),
        "max_play": max(play_times),
        "total_rows": len(rows),
    }

    _SESSION_CACHE[key] = session_data
    while len(_SESSION_CACHE) > _MAX_CACHED_SESSIONS:
        _SESSION_CACHE.popitem(last=False)
    return session_data


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _matvec(mat: List[List[float]], vec: List[float], bias: List[float]) -> List[float]:
    return [
        sum(w * v for w, v in zip(row, vec)) + b
        for row, b in zip(mat, bias)
    ]


def _run_pure_python_gru(window_rows: List[Dict[str, float]], horizon_sec: float) -> Tuple[List[str], List[float]]:
    models = _load_gru_models()
    horizon_ms = int(round(horizon_sec * 1000))
    closest_h = min((100, 500, 1000), key=lambda h: abs(h - horizon_ms))
    time_scale = max(0.05, horizon_sec / (closest_h / 1000.0))

    cfg = models[str(closest_h)]
    feat_cols: List[str] = cfg["feature_columns"]
    target_cols: List[str] = cfg["target_columns"]
    use_circ: bool = cfg["use_circular_encoding"]
    feat_mean: List[float] = cfg["feat_mean"]
    feat_scale: List[float] = cfg["feat_scale"]
    hidden_dim: int = cfg["hidden_dim"]
    num_layers: int = cfg["num_layers"]
    sd: Dict[str, Any] = cfg["state_dict"]

    # Build scaled feature sequence (30, input_dim)
    seq: List[List[float]] = []
    for row in window_rows:
        raw_feats: List[float] = []
        for col in feat_cols:
            val = row.get(col, 0.0)
            raw_feats.append(val)
            if use_circ and col in CIRCULAR_COLUMNS:
                rad = math.radians(val)
                raw_feats.append(math.sin(rad))
                raw_feats.append(math.cos(rad))
        scaled = [
            (x - m) / (s if s != 0.0 else 1.0)
            for x, m, s in zip(raw_feats, feat_mean, feat_scale)
        ]
        seq.append(scaled)

    # Forward through stacked PyTorch GRU layers
    layer_input = seq
    for layer_idx in range(num_layers):
        w_ih = sd[f"rnn.weight_ih_l{layer_idx}"]
        w_hh = sd[f"rnn.weight_hh_l{layer_idx}"]
        b_ih = sd[f"rnn.bias_ih_l{layer_idx}"]
        b_hh = sd[f"rnn.bias_hh_l{layer_idx}"]

        h = [0.0] * hidden_dim
        next_seq: List[List[float]] = []
        for x_t in layer_input:
            gi = _matvec(w_ih, x_t, b_ih)
            gh = _matvec(w_hh, h, b_hh)
            new_h = [0.0] * hidden_dim
            for j in range(hidden_dim):
                r = _sigmoid(gi[j] + gh[j])
                z = _sigmoid(gi[hidden_dim + j] + gh[hidden_dim + j])
                n = math.tanh(gi[2 * hidden_dim + j] + r * gh[2 * hidden_dim + j])
                new_h[j] = (1.0 - z) * n + z * h[j]
            h = new_h
            next_seq.append(h)
        layer_input = next_seq

    last_hidden = layer_input[-1]
    # Head: Linear -> ReLU -> Linear
    h1 = _matvec(sd["head.0.weight"], last_hidden, sd["head.0.bias"])
    h1_relu = [v if v > 0.0 else 0.0 for v in h1]
    pred_delta = _matvec(sd["head.3.weight"], h1_relu, sd["head.3.bias"])

    last_row = window_rows[-1]
    preds: List[float] = []
    for t_name, delta in zip(target_cols, pred_delta):
        val = last_row.get(t_name, 0.0) + delta * time_scale
        if t_name in CIRCULAR_COLUMNS:
            val = _wrap_angle(val)
        elif t_name in ("HeadPitch", "GazePitch", "AbsoluteGazePitch"):
            val = max(-90.0, min(90.0, val))
        elif t_name in (
            "LeftOpenness", "RightOpenness", "SmileL", "SmileR",
            "BrowDownL", "BrowDownR", "JawOpen",
        ):
            val = max(0.0, min(1.0, val))
        elif t_name == "FaceActivity":
            val = max(0.0, val)
        preds.append(round(val, 4))

    return target_cols, preds


def _predict(person_id: str, video_id: str, t_sec: float, h_sec: float, mode: str) -> Dict[str, Any]:
    if not math.isfinite(t_sec) or t_sec < 0.0:
        return {"success": False, "error_message": "Cutoff timestamp must be a finite number >= 0.0s."}
    if not math.isfinite(h_sec) or h_sec <= 0.0:
        return {"success": False, "error_message": "Lookahead horizon must be > 0.0s."}

    session = _load_session_csv(person_id, video_id)
    rows = session["rows"]
    max_play = session["max_play"]

    if t_sec > max_play:
        return {
            "success": False,
            "error_message": f"Requested timestamp ({t_sec:.2f}s) exceeds recording duration ({max_play:.2f}s).",
        }

    history_rows = [r for r in rows if r["PlaybackTime"] <= t_sec]
    history_rows.sort(key=lambda r: r["Timestamp"])

    lookback = 30
    if len(history_rows) < lookback:
        return {
            "success": False,
            "error_message": f"Insufficient history at t={t_sec:.2f}s: only {len(history_rows)} frames (< {lookback}).",
        }

    window = history_rows[-lookback:]
    for i in range(1, len(window)):
        gap = window[i]["Timestamp"] - window[i - 1]["Timestamp"]
        if gap > 0.5:
            return {
                "success": False,
                "error_message": f"Discontinuous history: sensor gap of {gap:.2f}s (> 0.5s).",
            }

    target_ts = t_sec + h_sec
    play_times = session["play_times"]

    # Binary search closest target observation
    import bisect
    cand_idx = bisect.bisect_left(play_times, target_ts)
    cand_idx = max(0, min(len(rows) - 1, cand_idx))
    best_idx = cand_idx
    best_diff = abs(play_times[cand_idx] - target_ts)
    for c in range(max(0, cand_idx - 25), min(len(rows), cand_idx + 26)):
        diff = abs(play_times[c] - target_ts)
        if diff < best_diff:
            best_diff = diff
            best_idx = c

    gt_available = target_ts <= max_play + 0.25 and best_diff <= 0.25
    gt_row = rows[best_idx]
    gt_dict: Dict[str, float] = {}
    if gt_available or mode == "match":
        gt_dict = {t: round(gt_row.get(t, 0.0), 4) for t in DEFAULT_TARGET_COLUMNS}

    if mode == "match" and gt_dict:
        predicted_dict = dict(gt_dict)
        errors_dict = {t: 0.0 for t in DEFAULT_TARGET_COLUMNS}
        viewport_err = 0.0
        gaze_err = 0.0
        model_label = "exact_dataset_match"
        gt_available = True
    else:
        target_cols, pred_vals = _run_pure_python_gru(window, h_sec)
        predicted_dict = dict(zip(target_cols, pred_vals))
        errors_dict = {}
        viewport_err = None
        gaze_err = None
        model_label = "deep_gru"
        if gt_available:
            for t in target_cols:
                actual = gt_dict[t]
                pred = predicted_dict[t]
                err = _angular_diff(pred, actual) if t in CIRCULAR_COLUMNS else abs(pred - actual)
                errors_dict[t] = round(err, 4)
            viewport_err = round(
                _orthodromic_dist(
                    predicted_dict["HeadYaw"],
                    predicted_dict["HeadPitch"],
                    gt_dict["HeadYaw"],
                    gt_dict["HeadPitch"],
                ),
                4,
            )
            gaze_err = round(
                _orthodromic_dist(
                    predicted_dict["GazeYaw"],
                    predicted_dict["GazePitch"],
                    gt_dict["GazeYaw"],
                    gt_dict["GazePitch"],
                ),
                4,
            )

    return {
        "success": True,
        "person_id": person_id.upper(),
        "video_id": video_id.upper(),
        "video_name": VIDEO_NAMES_MAP[video_id.upper()],
        "requested_timestamp": t_sec,
        "model_type": model_label,
        "prediction_horizon_sec": h_sec,
        "target_timestamp": round(target_ts, 4),
        "actual_history_start_time": round(window[0]["PlaybackTime"], 4),
        "actual_history_end_time": round(window[-1]["PlaybackTime"], 4),
        "num_historical_observations": len(window),
        "predicted_values": predicted_dict,
        "ground_truth_available": gt_available,
        "actual_ground_truth_values": gt_dict,
        "errors": errors_dict,
        "viewport_error_deg": viewport_err,
        "gaze_error_deg": gaze_err,
        "matched_row_index": best_idx,
        "matched_playback_time": round(play_times[best_idx], 4),
        "matched_video_frame": int(gt_row.get("VideoFrame", 0)),
        "max_play": round(max_play, 4),
        "history": [
            {
                "PlaybackTime": round(r["PlaybackTime"], 4),
                "HeadYaw": round(r["HeadYaw"], 4),
                "HeadPitch": round(r["HeadPitch"], 4),
            }
            for r in window
        ],
    }


class handler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, data: Any) -> None:
        payload = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_html(self, file_path: Path) -> None:
        content = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "public, max-age=300")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        clean_path = parsed.path.rstrip("/") or "/"
        qs = urllib.parse.parse_qs(parsed.query)
        action = qs.get("action", [""])[0].strip().lower()

        if action == "meta" or clean_path == "/api/meta":
            try:
                person = qs.get("person", ["P01"])[0]
                video = qs.get("video", ["V01"])[0]
                session = _load_session_csv(person, video)
                preview = [
                    {col: round(r[col], 4) if col != "VideoFrame" else int(r[col]) for col in session["columns"]}
                    for r in session["rows"][:50]
                ]
                self._send_json(
                    200,
                    {
                        "success": True,
                        "person_id": person.upper(),
                        "video_id": video.upper(),
                        "video_name": VIDEO_NAMES_MAP[video.upper()],
                        "min_play": round(session["min_play"], 4),
                        "max_play": round(session["max_play"], 4),
                        "total_rows": session["total_rows"],
                        "columns": session["columns"],
                        "preview": preview,
                    },
                )
            except Exception as exc:
                self._send_json(400, {"success": False, "error_message": str(exc)})
            return

        if action == "predict" or clean_path == "/api/predict":
            try:
                person = qs.get("person", ["P01"])[0]
                video = qs.get("video", ["V01"])[0]
                t_sec = float(qs.get("t", ["10.5"])[0])
                h_sec = float(qs.get("h", ["0.5"])[0])
                mode = qs.get("mode", ["match"])[0].lower()
                result = _predict(person, video, t_sec, h_sec, mode)
                self._send_json(200 if result.get("success") else 400, result)
            except Exception as exc:
                self._send_json(400, {"success": False, "error_message": str(exc)})
            return

        if action in ("", "status", "health") and clean_path in ("/api", "/api/health", "/api/status"):
            self._send_json(
                200,
                {
                    "status": "online",
                    "service": "360° Video Multimodal Viewport Prediction System API",
                    "architecture": "Dual-Stream GRU (72 Hz)",
                    "persons": sorted(PERSON_DIRS.keys()),
                    "videos": [
                        {"id": k, "name": v} for k, v in sorted(VIDEO_NAMES_MAP.items())
                    ],
                    "repository": "https://github.com/Dharun5789/multimodel",
                },
            )
            return

        if clean_path == "/dashboard":
            dash_file = PUBLIC_DIR / "dashboard.html"
            if dash_file.exists():
                self._send_html(dash_file)
                return

        index_file = PUBLIC_DIR / "index.html"
        if index_file.exists():
            self._send_html(index_file)
            return

        self._send_json(404, {"error": "Not found"})


if __name__ == "__main__":
    from http.server import ThreadingHTTPServer
    import os

    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"Serving frontend + API preview at http://localhost:{port}/dashboard")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
