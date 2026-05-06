# backend.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import torch, joblib, numpy as np, os
from huggingface_hub import hf_hub_download
from torch import nn

app = FastAPI(title="ShieldVM Attack Detector")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Model definition
class BiLSTMAttackDetector(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.bilstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        out, _ = self.bilstm(x)
        return self.fc(self.dropout(out[:, -1, :])).squeeze(-1)

# Config
SEQ_LEN = 5
FEATURES = ["workload_encoded", "llc_load_misses", "cache_references", "branch_misses", "instructions", "cycles", "mem_loads", "llc_miss_rate_change", "cache_ref_rate_change", "llc_mean_5w", "llc_std_5w", "cache_mean_5w"]
DEVICE = torch.device("cpu")

# Load artifacts (auto-downloads from HF if not local)
def download_if_missing(filename, repo_id="your-username/shieldvm-attack-detector"):
    if not os.path.exists(filename):
        return hf_hub_download(repo_id=repo_id, filename=filename)
    return filename

model_path = download_if_missing("bilstm_model.pth")
scaler_path = download_if_missing("scaler.pkl")
le_path = download_if_missing("label_encoder.pkl")
config_path = download_if_missing("config.pkl")

model = BiLSTMAttackDetector(input_dim=len(FEATURES)).to(DEVICE)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.eval()

scaler = joblib.load(scaler_path)
le = joblib.load(le_path)
config = joblib.load(config_path)

class InputRow(BaseModel):
    workload_type: str
    llc_load_misses: float
    cache_references: float
    branch_misses: float
    instructions: float
    cycles: float
    mem_loads: float
    llc_miss_rate_change: float
    cache_ref_rate_change: float
    llc_mean_5w: float
    llc_std_5w: float
    cache_mean_5w: float

class WindowInput(BaseModel):
    sequence: List[InputRow]

@app.post("/predict")
async def predict_attack(window: WindowInput):
    if len(window.sequence) != SEQ_LEN:
        raise HTTPException(status_code=400, detail=f"Exactly {SEQ_LEN} sequential windows required.")
    
    try:
        # Encode & Scale
        encoded_seq = []
        for row in window.sequence:
            r = row.dict()
            r["workload_encoded"] = le.transform([r.pop("workload_type")])[0]
            encoded_seq.append([r[f] for f in FEATURES])
        
        X = np.array(encoded_seq, dtype=np.float32)
        X_scaled = scaler.transform(X)
        X_tensor = torch.tensor(X_scaled).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            logit = model(X_tensor)
            prob = torch.sigmoid(logit).item()
            pred = 1 if prob > 0.5 else 0
            
        return {"prediction": config["label_map"][pred], "confidence": round(prob, 4), "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "online", "model": "BiLSTM", "seq_len": SEQ_LEN}