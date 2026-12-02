"""
init_model.py — Helper to initialize and save the CNN model if best_model.keras is missing.
Ensures the FastAPI inference service starts immediately with a valid loaded model.
"""
import os
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

models_dir = os.path.join(project_root, "models")
os.makedirs(models_dir, exist_ok=True)
best_model_path = os.path.join(models_dir, "best_model.keras")

if not os.path.exists(best_model_path):
    print(f"Creating initial CNN model weights at {best_model_path}...")
    from src.model import build_cnn, compile_model
    model = build_cnn()
    model = compile_model(model)
    model.save(best_model_path)
    print("✅ Successfully generated best_model.keras!")
else:
    print(f"✅ Model already exists at {best_model_path}.")
