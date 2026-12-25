
import torch
import matplotlib.pyplot as plt
from pathlib import Path

output_dir = Path("outputs/heatmaps")
output_dir.mkdir(parents=True, exist_ok=True)

features = {}

for sensor in ["sharpa", "xhand"]:
    path = Path(f"outputs/{sensor}/001_left_features.pt")

    if not path.exists():
        print(f"Missing file: {path}")
        continue

    result = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    latent = result["latent"]
    print(sensor, "Shape:", latent.shape)

    features[sensor] = latent[0, :100].float().numpy()

if not features:
    raise RuntimeError("No feature files found.")

limit = max(abs(data).max() for data in features.values())
limit = max(float(limit), 1e-8)

for sensor, data in features.items():

    plt.figure(figsize=(12, 6))

    plt.imshow(
        data,
        aspect="auto",
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit
    )

    plt.colorbar(label="Feature Value")
    plt.xlabel("Feature Dimension")
    plt.ylabel("Tactile Token")
    plt.title(f"LingBot-Touch: {sensor} Features")

    plt.tight_layout()
    plt.savefig(
        output_dir / f"{sensor}_heatmap.png",
        dpi=300
    )
    plt.close()

    print(sensor, "Heatmap saved successfully!")
