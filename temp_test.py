from transformers import pipeline
from PIL import Image
import os

# 1. SETUP
local_model = "deepfake_dima"
image_path = "test_img.jpg"  # Make sure this file exists!

print(f"⏳ Loading model from: {local_model}...")
pipe = pipeline("image-classification", model=local_model)

# 2. THE CROP LOGIC (Exact copy of what I gave you)
def center_crop_strategy(image_obj):
    width, height = image_obj.size
    
    # Keep center 60%
    new_width = width * 0.6
    new_height = height * 0.6
    
    left = (width - new_width) / 2
    top = (height - new_height) / 2
    right = (width + new_width) / 2
    bottom = (height + new_height) / 2
    
    cropped_img = image_obj.crop((left, top, right, bottom))
    return cropped_img

# 3. RUN THE TEST
if not os.path.exists(image_path):
    print(f"❌ Error: Could not find {image_path}")
else:
    print(f"📷 Opening {image_path}...")
    original_img = Image.open(image_path).convert("RGB")
    
    # Apply the crop
    print("✂️  Applying Center Crop...")
    zoomed_img = center_crop_strategy(original_img)
    
    # SAVE the crop so you can see what the AI sees
    zoomed_img.save("debug_what_ai_sees.jpg")
    print("💾 Saved cropped view to 'debug_what_ai_sees.jpg'. Check this file!")

    # Run Inference
    print("🧠 Running AI on the cropped image...")
    results = pipe(zoomed_img)
    top = results[0]
    
    label = top['label']
    score = top['score']
    
    print("\n" + "="*30)
    print(f"Label: {label}")
    print(f"Confidence: {score:.4f}")
    print("="*30)
    
    if "FAKE" in label.upper():
        print("🚨 VERDICT: DEEPFAKE (It worked!)")
    else:
        print("✅ VERDICT: REAL (Crop didn't fix it)")