import pickle

with open("S2/S2.pkl", "rb") as f:
    data = pickle.load(f, encoding="latin1")

print(data["signal"]["wrist"].keys())
print("BVP shape:", data["signal"]["wrist"]["BVP"].shape)