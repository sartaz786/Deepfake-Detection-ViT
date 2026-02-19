from transformers import pipeline
from PIL import Image

def load_deepfake_model():
    """
    Loads the model pipeline.
    """
    print("Loading 'DeepFake-Detector' model from local folder...")
    
    pipe = pipeline("image-classification", model="deepfake_dima")
    return pipe

def center_crop_strategy(image_obj):
    """
    Zooms in on the center 60% of the image.
    This helps the AI see facial artifacts better by removing background noise.
    """
    width, height = image_obj.size
    
    # Calculate the area to keep (Center 60%)
    new_width = width * 0.6
    new_height = height * 0.6
    
    left = (width - new_width) / 2
    top = (height - new_height) / 2
    right = (width + new_width) / 2
    bottom = (height + new_height) / 2
    
    # Perform the crop
    cropped_img = image_obj.crop((left, top, right, bottom))
    return cropped_img

def predict_label(pipe, image_obj):

    try:
        # 1. Apply Center Crop (Zoom in)
        processed_image = center_crop_strategy(image_obj)
        
        # 2. Run inference
        results = pipe(processed_image)
        
        # 3. Get Top Result
        top_result = results[0]
        label = top_result['label']
        score = top_result['score']
        
        # 4. Normalize Labels
        # The model usually returns "Real" or "Fake". We make it standard.
        if "FAKE" in label.upper() or "DEEPFAKE" in label.upper():
            clean_label = "Deepfake"
        else:
            clean_label = "Realism"

        return {
            'label': clean_label,
            'score': score
        }
        
    except Exception as e:
        return {"error": str(e)}