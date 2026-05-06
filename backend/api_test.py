# autofill_test.py
import json, random, requests
import numpy as np

API_URL = "http://localhost:8000/predict"

PROFILES = {
    "safe": {
        "llc_load_misses": (994, 1489), "cache_references": (36912, 47043),
        "branch_misses": (753, 884), "instructions": (917310, 1846963),
        "cycles": (1153638, 2985685), "mem_loads": (216829, 582272),
        "llc_miss_rate_change": (-0.036, 0.031), "cache_ref_rate_change": (-0.024, 0.022),
        "llc_mean_5w": (952, 1557), "llc_std_5w": (24, 103), "cache_mean_5w": (37246, 45853)
    },
    "attack": {
        "llc_load_misses": (15764, 20746), "cache_references": (293432, 345399),
        "branch_misses": (896, 1008), "instructions": (883344, 1944185),
        "cycles": (1075556, 2574704), "mem_loads": (242001, 599487),
        "llc_miss_rate_change": (0.841, 1.434), "cache_ref_rate_change": (0.723, 1.156),
        "llc_mean_5w": (16088, 20800), "llc_std_5w": (436, 1578), "cache_mean_5w": (284857, 350198)
    }
}
WORKLOADS = ["idle", "web_server", "db_queries"]

def generate_sequence(mode="random"):
    profile_key = mode if mode != "random" else random.choice(["safe", "attack"])
    p = PROFILES[profile_key]
    seq = []
    for _ in range(5):
        seq.append({
            "workload_type": random.choice(WORKLOADS),
            "llc_load_misses": int(np.random.uniform(*p["llc_load_misses"])),
            "cache_references": int(np.random.uniform(*p["cache_references"])),
            "branch_misses": int(np.random.uniform(*p["branch_misses"])),
            "instructions": int(np.random.uniform(*p["instructions"])),
            "cycles": int(np.random.uniform(*p["cycles"])),
            "mem_loads": int(np.random.uniform(*p["mem_loads"])),
            "llc_miss_rate_change": round(float(np.random.uniform(*p["llc_miss_rate_change"])), 4),
            "cache_ref_rate_change": round(float(np.random.uniform(*p["cache_ref_rate_change"])), 4),
            "llc_mean_5w": int(np.random.uniform(*p["llc_mean_5w"])),
            "llc_std_5w": int(np.random.uniform(*p["llc_std_5w"])),
            "cache_mean_5w": int(np.random.uniform(*p["cache_mean_5w"]))
        })
    return seq, profile_key

def test_api(mode="safe", send_request=True):
    seq, actual_mode = generate_sequence(mode)
    print(f"\n📤 Generating {actual_mode.upper()} sequence...")
    print(json.dumps(seq, indent=2))
    
    if send_request:
        try:
            resp = requests.post(API_URL, json={"sequence": seq})
            resp.raise_for_status()
            res = resp.json()
            print(f"\n✅ Backend Response: {res['prediction']} | Confidence: {res['confidence']:.1%}")
            expected = "ATTACK" if actual_mode == "attack" else "SAFE"
            status = "🟢 MATCH" if res["prediction"] == expected else "🔴 MISMATCH (Model may need tuning)"
            print(f"   Expected: {expected} | {status}")
        except requests.exceptions.RequestException as e:
            print(f"\n❌ Backend request failed: {e}")
    return seq

if __name__ == "__main__":
    print("🧪 Testing SAFE sequence...")
    test_api("safe")
    print("\n🧪 Testing ATTACK sequence...")
    test_api("attack")
    print("\n🧪 Testing RANDOM sequence...")
    test_api("random")