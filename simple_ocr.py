from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image

# 1. Load the image from your folder
image_path = "test_image.jpg" 
print(f"Loading image: {image_path}")
image = Image.open(image_path).convert("RGB")

# 2. Load the AI "Brain" and its Processor
print("Downloading the HANDWRITING model... (this takes a moment the first time)")
# Notice we changed 'printed' to 'handwritten' here:
processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')

# 3. Prepare the image for the AI 
pixel_values = processor(images=image, return_tensors="pt").pixel_values

# 4. Ask the AI to read the text 
# Added max_new_tokens=50 to stop the terminal warning you saw earlier
generated_ids = model.generate(pixel_values, max_new_tokens=50)

# 5. Translate the AI's raw output back into human text
generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("\n--- RESULTS ---")
print("The AI sees:", generated_text)