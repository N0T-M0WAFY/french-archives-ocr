# French Archival OCR Pipeline (v0.1 PoC)

A Machine Learning pipeline designed to transcribe 19th-century handwritten French archival documents. This Proof of Concept (PoC) utilizes a Transformer-based optical character recognition (OCR) model combined with computer vision pre-processing and a human-in-the-loop dictionary validation system.

## 🛠️ Tech Stack
* **Language:** Python
* **Computer Vision:** OpenCV (`cv2`)
* **Machine Learning:** Hugging Face `transformers`, PyTorch
* **OCR Model:** `agomberto/trocr-large-handwritten-fr` (Fine-tuned for French handwriting)
* **Validation:** `pyspellchecker`

## ⚙️ Pipeline Architecture
1. **Input:** Accepts manually cropped images of single-line text from historical archives.
2. **Pre-processing (OpenCV):** Applies grayscale conversion and Otsu's thresholding to strip away yellowed backgrounds, faded ink artifacts, and shadows, producing a high-contrast binary image.
3. **Inference (TrOCR):** Passes the cleaned tensor data into the French-native Vision Encoder-Decoder model to generate text.
4. **Logic Validation:** Runs the raw AI output through a French dictionary filter. Misspelled or hallucinated words are isolated in quotation marks, and top dictionary candidates are automatically appended to assist human reviewers.
5. **Batch Output:** Compiles all transcribed lines into an organized `final_transcription.txt` log.

## 🚀 Future Roadmap (Phase 2)
* **Automated Line Detection:** Integrate a lightweight YOLOv8 object detection model to automatically draw bounding boxes around text lines and crop them, eliminating the need for manual cropping.
* **Model Fine-Tuning:** Train the base model on a custom dataset of specific 18th/19th-century French cursive to improve accuracy on capital letters and overlapping loops.
* **Advanced Filtering:** Implement adaptive Gaussian thresholding to better handle extreme water damage and varied lighting conditions on physical paper.