from ultralytics import YOLO

# 💡 Replace this path with the actual path to YOUR trained model file
model_path = 'yolo11n.pt'

# Load your custom model
model = YOLO(model_path)

# Now you can use your model for inference
results = model("test_images.jpg") 

# Process and display results
results[0].show()