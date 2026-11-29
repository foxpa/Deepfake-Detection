from pathlib import Path
from PIL import Image
from prediction import predict_image

folder = Path("my_test")
for p in sorted(folder.iterdir()):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        continue
    img = Image.open(p)
    size, fmt = img.size, img.format
    res = predict_image(img)
    truth = "real" if p.name.lower().startswith("real") else "fake"
    ok = "OK  " if res["prediction"].lower() == truth else "MISS"
    print(f"{ok} {p.name:28s} truth={truth:4s} size={size} fmt={fmt} fake_prob={res['fake_probability']:.4f}")