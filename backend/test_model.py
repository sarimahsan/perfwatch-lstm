# test_model.py
import torch
import joblib
import pandas as pd
import numpy as np
from torch import nn
import os

# Must match your training architecture exactly
class BiLSTMAttackDetector(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.bilstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        out, _ = self.bilstm(x)
        return self.fc(self.dropout(out[:, -1, :])).squeeze(-1)

def load_artifacts(model_path="./bilstm_model.pth", scaler_path="./scaler.pkl", le_path="./label_encoder.pkl", config_path="./config.pkl"):
    # Convert relative paths to absolute paths based on script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, model_path.lstrip("./"))
    scaler_path = os.path.join(script_dir, scaler_path.lstrip("./"))
    le_path = os.path.join(script_dir, le_path.lstrip("./"))
    config_path = os.path.join(script_dir, config_path.lstrip("./"))
    
    model = BiLSTMAttackDetector(input_dim=12)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model, joblib.load(scaler_path), joblib.load(le_path), joblib.load(config_path)

def predict_window(model, scaler, le, config, raw_rows):
    """Expects a list of SEQ_LEN raw pandas Series/DataFrame rows"""
    seq_len = config["seq_len"]
    if len(raw_rows) != seq_len:
        raise ValueError(f"Expected {seq_len} rows, got {len(raw_rows)}")
    
    # Encode & Scale
    encoded = []
    for row in raw_rows:
        r = row.copy()
        r["workload_encoded"] = le.transform([r["workload_type"]])[0]
        encoded.append(r[config["features"]].values)
    
    X = np.array(encoded, dtype=np.float32)
    X_scaled = scaler.transform(X)
    X_tensor = torch.tensor(X_scaled).unsqueeze(0)  # [1, seq_len, features]
    
    with torch.no_grad():
        logit = model(X_tensor)
        prob = torch.sigmoid(logit).item()
        pred = 1 if prob > 0.5 else 0
    return config["label_map"][pred], prob

if __name__ == "__main__":
    # Load artifacts
    model, scaler, le, config = load_artifacts()
    
    # Load sample data
    script_dir = os.path.dirname(os.path.abspath(__file__))
    excel_file = os.path.join(script_dir, "ShieldVM_Dataset_Sample (1).xlsx")
    df = pd.read_excel(excel_file)
    seq_len = config["seq_len"]
    
    # Test on first window
    window = [df.iloc[i] for i in range(seq_len)]
    pred, conf = predict_window(model, scaler, le, config, window)
    print(f"🔍 Prediction: {pred} | Confidence: {conf:.2%} | Actual: {df.iloc[seq_len-1]['label_text']}")