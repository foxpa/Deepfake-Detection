
from PIL import Image
from prediction import predict_image

# Create a temporary RGB image for testing
test_image = Image.new("RGB", (224, 224), color="white")

# Generate prediction
result = predict_image(test_image)

print("PREDICTION TEST")
print("----------------")

for key, value in result.items():
    print(f"{key}: {value}")
