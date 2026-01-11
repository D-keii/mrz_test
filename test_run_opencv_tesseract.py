import os

import cv2
import numpy as np
import pytesseract
import csv
from mrz_accuracy import mrz_char_accuracy_ignore_padding, clean_mrz_text

pytesseract.pytesseract.tesseract_cmd = r"D:\tesseract_install\tesseract.exe"

print(cv2.__version__)
# img_path = r'sample_passport_pictures/iceland_passport_sample.jpg'
# img_path = r'sample_passport_pictures/indian_passport_sample.jpg'
# img_path = r'sample_passport_pictures/south_africa_passport_sample.png'
# img_path = r'sample_passport_pictures/US_passport_sample.png'

images = [
    "sample_passport_pictures/iceland_passport_sample.jpg",
    "sample_passport_pictures/US_passport_sample.png",
    "sample_passport_pictures/indian_passport_sample.jpg",
    "sample_passport_pictures/south_africa_passport_sample.png"
]

ground_truth_raw = {}
with open("sample_passport_pictures/ground_truth_raw_mrz.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        filename = row["filename"]
        ground_truth_raw[filename] = row["mrz_text"]

for img_path in images:
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape

    # Restrict search to bottom 30% of the image (MRZ usually at bottom)
    roi_y = int(h_img * 0.7)
    roi = gray[roi_y:, :]

    # Threshold to get dark text regions
    _, thresh = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphology to merge letters horizontally
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Horizontal projection
    h_proj = np.sum(morph, axis=1)

    # Rows with enough text pixels
    thresh_proj = 0.7 * np.max(h_proj)
    rows = np.where(h_proj > thresh_proj)[0]

    if len(rows) > 0:
        y1, y2 = rows[0], rows[-1]
        pad = 5  # optional padding
        y1 = max(0, y1 - pad)
        y2 = min(roi.shape[0], y2 + pad)

        # Crop from original image (add roi offset)
        mrz_crop = img[y1 + roi_y:y2 + roi_y, :]

        # Save & show MRZ crop
        cv2.imwrite("mrz_crop_full.png", mrz_crop)
        cv2.imshow("MRZ Crop", mrz_crop)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # OCR the MRZ crop with Tesseract
        mrz_text = pytesseract.image_to_string(mrz_crop, config='--oem 3 --psm 6')
        mrz_text = clean_mrz_text(mrz_text)
        print("Predicted mrz:\n", mrz_text)

        filename = os.path.basename(img_path)  # ensures only the filename, not full path
        gt_text = ground_truth_raw.get(filename)
        print("Ground truth mrz: ", gt_text)
        if not gt_text:
            print("No MRZ ground truth found!")
        else:
            acc = mrz_char_accuracy_ignore_padding(mrz_text, gt_text)
            print(f"MRZ OCR accuracy (ignoring '<'): {acc:.2f}%\n")


    else:
        print("MRZ NOT FOUND via OpenCV")
