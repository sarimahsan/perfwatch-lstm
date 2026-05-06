# 🛡️ HPC Attack Detector

A production-ready, time-series Virtual Machine attack detection system powered by a **Bidirectional LSTM**. Trained on hardware performance counters (HPCs), this project provides end-to-end functionality: model training, Hugging Face deployment, FastAPI inference backend, and an interactive web dashboard.

---

## 📊 Dataset Overview
Built on the **ShieldVM Dataset**, which captures 200ms performance counter windows under varying workloads (`idle`, `web_server`, `db_queries`).

| Category | Features | Role in Model |
|----------|----------|---------------|
| **Cache Metrics** | `llc_load_misses`, `cache_references` | Primary attack indicators |
| **CPU State** | `instructions`, `cycles`, `branch_misses` | Normalization & secondary signals |
| **Memory** | `mem_loads` | Supporting signal |
| **Temporal** | `llc_miss_rate_change`, `cache_ref_rate_change` | Rate-of-change engineered features |
| **Rolling Stats** | `llc_mean_5w`, `llc_std_5w`, `cache_mean_5w` | Temporal smoothing & spike detection |
| **Target** | `label` (`0` = SAFE, `1` = ATTACK) | Binary classification ground truth |

> ⚠️ **Note:** The included Excel file is a **35-row sample** for validation. The pipeline automatically scales to full-sized datasets with thousands of sequential windows.

---

## ✨ Features
- 🔍 **BiLSTM Architecture**: Captures forward/backward temporal dependencies in 5-window sequences
- ☁️ **Hugging Face Integration**: One-click model push & auto-download on server startup
- 🌐 **Full-Stack Inference**: FastAPI backend + responsive HTML/JS frontend
- 🧪 **Smart Testing**: Realistic `SAFE`/`ATTACK` scenario generators with API validation
- 📈 **Production Ready**: Stateful window buffering, CORS-enabled, and Colab/Docker compatible
- 🔒 **No Client Secrets**: All model artifacts & preprocessing logic stay server-side

---

## 🏗️ Project Structure
```text
ShieldVM-Attack-Detector/
├── ShieldVM_Dataset_Sample (1).xlsx  # Sample dataset for testing
├── train_bilstm.py                   # Colab-ready training & HF upload script
├── backend.py                        # FastAPI inference server
├── index.html                        # Interactive web UI (drag & drop)
├── test_model.py                     # Local model validation script
├── autofill_test.py                  # Realistic payload generator & API tester
├── requirements.txt                  # Python dependencies
└── README.md                         # You are here
```

---

## 🚀 Quick Start

### 1️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 2️⃣ Train & Upload to Hugging Face
Run the training script in Google Colab or locally. Update `HF_REPO_ID` and authenticate:
```python
from huggingface_hub import login
login(token="hf_YOUR_TOKEN_HERE")
# Run training cells → model pushes to HF automatically
```

### 3️⃣ Start Backend Server
```bash
uvicorn backend:app --reload --host 0.0.0.0 --port 8000
```
*Server will auto-download model artifacts from HF on first run if not present locally.*

### 4️⃣ Launch Frontend
Simply double-click `index.html` or serve it:
```bash
python -m http.server 3000
# Open http://localhost:3000
```

---

## 🌐 API Reference

| Endpoint | Method | Description | Payload |
|----------|--------|-------------|---------|
| `/health` | `GET` | Server & model status | None |
| `/predict` | `POST` | Run attack detection | `{"sequence": [{window1}, {window2}, ...]}` (Exactly 5 windows) |

### 📥 Request Example
```json
{
  "sequence": [
    {"workload_type": "idle", "llc_load_misses": 1153, "cache_references": 36912, "branch_misses": 753, "instructions": 1376778, "cycles": 1513575, "mem_loads": 317026, "llc_miss_rate_change": -0.036, "cache_ref_rate_change": -0.0239, "llc_mean_5w": 1181, "llc_std_5w": 61, "cache_mean_5w": 37246},
    ... 4 more sequential windows
  ]
}
```

### 📤 Response Example
```json
{
  "prediction": "SAFE",
  "confidence": 0.942,
  "status": "success"
}
```

---

## 🧪 Testing & Validation

### Local Model Test
```bash
python test_model.py
# Validates architecture, preprocessing, and inference on sample data
```

### API Stress & Scenario Test
```bash
python autofill_test.py
# Generates realistic SAFE/ATTACK payloads, POSTs to /predict, and validates outputs
```

### Web UI Autofill
1. Open `index.html`
2. Select scenario from dropdown (`🟢 SAFE`, `🔴 ATTACK`, `🎲 Random`)
3. Click **📋 Autofill Test Data** → fields populate automatically
4. Hit **🔍 Run Prediction**

---

## ⚙️ Architecture & Data Flow
```
Raw HPCs (200ms windows) 
       ↓
Label Encoding + StandardScaler
       ↓
Sliding Window (SEQ_LEN=5) → Shape: [Batch, 5, 12]
       ↓
Bidirectional LSTM (Hidden: 64, Layers: 2)
       ↓
Last Time-Step → Dropout → Linear(1)
       ↓
Sigmoid → Threshold(0.5) → SAFE / ATTACK
```

---

## 📦 Deployment Guide

### 🔹 Hugging Face Setup
1. Create a public/private model repo: `your-username/shieldvm-attack-detector`
2. Get a `write` token from [hf.co/settings/tokens](https://huggingface.co/settings/tokens)
3. Set environment variable before running backend:
   ```bash
   export HF_TOKEN="hf_..."
   ```

### 🔹 Production Hardening
- Serve static files via FastAPI: `app.mount("/", StaticFiles(directory=".", html=True), name="static")`
- Use `gunicorn` with multiple workers: `gunicorn backend:app -w 4 -k uvicorn.workers.UvicornWorker`
- Add rate limiting & request validation (`pydantic` already included)
- Cache `scaler`, `le`, and model in memory (handled automatically)

---

## 🛠️ Requirements
```text
torch>=2.0.0
pandas>=2.0.0
scikit-learn>=1.3.0
fastapi>=0.100.0
uvicorn>=0.23.0
pydantic>=2.0.0
huggingface_hub>=0.16.0
joblib>=1.3.0
numpy>=1.24.0
```

---

## 📜 License
MIT License. Free for academic, research, and commercial use. Attribution appreciated.

---

## 🤝 Contributing
Pull requests are welcome! Areas for improvement:
- [ ] Real-time WebSocket streaming for live VM monitoring
- [ ] ONNX export for edge deployment
- [ ] Class-weighted loss for imbalanced full datasets
- [ ] Docker Compose setup (backend + frontend + reverse proxy)

---

> 💡 **Pro Tip:** For real-time monitoring, buffer incoming 200ms counter dumps in your web app or agent. Once `len(buffer) == 5`, send to `/predict`, then `buffer.pop(0)` to maintain a rolling window.

**Made with ❤️ for secure cloud infrastructure.** 🌐🔐