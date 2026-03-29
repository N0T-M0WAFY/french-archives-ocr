import cv2
import os
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
from spellchecker import SpellChecker

print("System booting up...")

# 1. Initialize Dictionary
spell = SpellChecker(language='fr')

def process_sentence(sentence):
    words = sentence.split()
    final_words = []
    for word in words:
        clean_word = word.strip(".,!?")
        if clean_word.lower() in spell:
            final_words.append(word)
        else:
            suggestions = spell.candidates(clean_word.lower())
            if suggestions:
                top_suggestions = list(suggestions)[:3]
                suggestion_text = ", ".join(top_suggestions)
                final_words.append(f'"{word}" (Try: {suggestion_text})')
            else:
                final_words.append(f'"{word}" (No matches)')
    return " ".join(final_words)

def clean_image_for_ai(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, processed_img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    temp_path = "cleaned_temp.jpg"
    cv2.imwrite(temp_path, processed_img)
    return temp_path

# 2. Load the French AI Brain
print("Loading the FRENCH handwritten OCR model...")
processor = TrOCRProcessor.from_pretrained('agomberto/trocr-large-handwritten-fr')
model = VisionEncoderDecoderModel.from_pretrained('agomberto/trocr-large-handwritten-fr')

# 3. Batch Processing
input_folder = "input_lines"
output_file = "final_transcription.txt"

print(f"\nScanning '{input_folder}' folder for images...")

# Open a text file to save our work
with open(output_file, "w", encoding="utf-8") as f:
    f.write("--- ARCHIVAL TRANSCRIPTION LOG ---\n\n")
    
    # Loop through every image in the folder
    for filename in sorted(os.listdir(input_folder)):
        if filename.endswith((".jpg", ".png", ".jpeg")):
            print(f"Processing line: {filename}...")
            
            image_path = os.path.join(input_folder, filename)
            cleaned_image_path = clean_image_for_ai(image_path)
            
            # Read Image
            image = Image.open(cleaned_image_path).convert("RGB")
            pixel_values = processor(images=image, return_tensors="pt").pixel_values
            generated_ids = model.generate(pixel_values, max_new_tokens=50)
            
            raw_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            final_output = process_sentence(raw_text)
            
            # --- NEW FEATURE: ORGANIZED LOGGING ---
            # Write the filename, then the translated text, then a separator line
            f.write(f"Image File : {filename}\n")
            f.write(f"Transcription: {final_output}\n")
            f.write("-" * 50 + "\n\n")

# Clean up the temporary OpenCV image
if os.path.exists("cleaned_temp.jpg"):
    os.remove("cleaned_temp.jpg")

print(f"\nDONE! Check the '{output_file}' document for your results.")