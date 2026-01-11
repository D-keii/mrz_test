import cv2
import numpy as np
from passporteye import read_mrz
import pytesseract
import csv
from mrz_accuracy import mrz_accuracy, mrz_char_accuracy_ignore_padding

pytesseract.pytesseract.tesseract_cmd = r"D:\tesseract_install\tesseract.exe"

images = [
    "sample_passport_pictures/iceland_passport_sample.jpg",
    "sample_passport_pictures/US_passport_sample.png",
    "sample_passport_pictures/indian_passport_sample.jpg",
    "sample_passport_pictures/south_africa_passport_sample.png"
]

mrz_result = []

for img_path in images:
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape

    # Restrict to bottom 30% of image
    roi_y = int(h_img * 0.7)
    roi = gray[roi_y:, :]

    # Threshold and morphology
    _, thresh = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Horizontal projection
    h_proj = np.sum(morph, axis=1)
    thresh_proj = 0.7 * np.max(h_proj)
    rows = np.where(h_proj > thresh_proj)[0]

    if len(rows) > 0:
        y1, y2 = rows[0], rows[-1]
        pad = 5
        y1 = max(0, y1 - pad)
        y2 = min(roi.shape[0], y2 + pad)
        mrz_crop = img[y1 + roi_y:y2 + roi_y, :]

        # Save for inspection
        cv2.imwrite(f"mrz_crop_{img_path.split('/')[-1]}", mrz_crop)

        # Pass the cropped MRZ to PassportEye
        temp_path = "temp_mrz.png"
        cv2.imwrite(temp_path, mrz_crop)
        mrz = read_mrz(temp_path)
        mrz_result.append(mrz)
    else:
        mrz_result.append(None)

# Load ground truth
ground_truth = {}
with open("sample_passport_pictures/ground_truth.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        filename = row["filename"]
        ground_truth[filename] = row

# Compare results
for i, mrz in enumerate(mrz_result):
    filename = images[i].split("/")[-1]

    if mrz is None:
        print(f"\n{filename}: MRZ NOT FOUND")
        continue

    predicted = mrz.to_dict()
    gt = ground_truth.get(filename)

    if gt is None:
        print(f"\n{filename}: No ground truth found!")
        continue

    # Field-by-field comparison
    correct_fields = 0
    total_fields = 0
    print(f"\nComparing {filename}:")
    for field in gt.keys():
        if field == "filename":
            continue
        total_fields += 1
        gt_value = gt[field].strip().upper()
        pred_value = predicted.get(field, "").strip().upper()
        match = gt_value == pred_value
        if match:
            correct_fields += 1
        print(f"{field}: predicted='{pred_value}', ground_truth='{gt_value}', match={match}")

    accuracy = correct_fields / total_fields * 100
    print(f"Overall field accuracy: {accuracy:.2f}%")

# --- Compare raw MRZ text accuracy ---
ground_truth_raw = {}
with open("sample_passport_pictures/ground_truth_raw_mrz.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        filename = row["filename"]
        ground_truth_raw[filename] = row["mrz_text"]


# print("\n--- MRZ RAW TEXT ACCURACY ---")
# for i, mrz in enumerate(mrz_result):
#     filename = images[i].split("/")[-1]
#     if mrz is None:
#         print(f"{filename}: MRZ NOT FOUND")
#         continue
#
#     mrz_text_pred = ""
#     if hasattr(mrz, "text"):
#         mrz_text_pred = mrz.text
#     else:
#         # fallback: use PassportEye OCR on the cropped image
#         temp_path = "temp_mrz.png"
#         cv2.imwrite(temp_path, cv2.imread(images[i]))
#         mrz_text_pred = pytesseract.image_to_string(cv2.imread(temp_path), config='--oem 3 --psm 6')
#         # print("Predicted mrz text : ", mrz_text_pred)
#
#     mrz_text_gt = ground_truth_raw.get(filename)
#     if not mrz_text_gt:
#         print(f"{filename}: No raw MRZ ground truth found!")
#         continue
#
#     accuracy = mrz_accuracy(mrz_text_pred, mrz_text_gt)
#     print(f"{filename}: MRZ character accuracy = {accuracy:.2f}%")
#
# print("\n--- MRZ RAW TEXT ACCURACY (ignoring '<') ---")
# for i, mrz in enumerate(mrz_result):
#     filename = images[i].split("/")[-1]
#     if mrz is None:
#         print(f"{filename}: MRZ NOT FOUND")
#         continue
#
#     mrz_text_pred = ""
#     if hasattr(mrz, "text"):
#         mrz_text_pred = mrz.text
#         print("Predicted mrz text: ", mrz_text_pred)
#     else:
#         # fallback: use PassportEye OCR on the cropped image
#         temp_path = "temp_mrz.png"
#         cv2.imwrite(temp_path, cv2.imread(images[i]))
#         mrz_text_pred = pytesseract.image_to_string(cv2.imread(temp_path), config='--oem 3 --psm 6')
#         # print("Predicted mrz text: ", mrz_text_pred)
#
#     mrz_text_gt = ground_truth_raw.get(filename)
#     if not mrz_text_gt:
#         print(f"{filename}: No raw MRZ ground truth found!")
#         continue
#
#     accuracy = mrz_char_accuracy_ignore_padding(mrz_text_pred, mrz_text_gt)
#     print(f"{filename}: MRZ character accuracy (ignoring '<') = {accuracy:.2f}%")


print("\n--- MRZ RAW TEXT ACCURACY (raw_text, ignoring '<') ---")

for i, mrz in enumerate(mrz_result):
    filename = images[i].split("/")[-1]

    if mrz is None:
        print(f"{filename}: MRZ NOT FOUND")
        continue

    d = mrz.to_dict()

    # Get only raw_text
    mrz_text_pred = d.get("raw_text", "")

    if not mrz_text_pred:
        print(f"{filename}: raw_text missing or empty")
        continue

    print("\nPredicted raw_text:")
    print(mrz_text_pred)

    mrz_text_gt = ground_truth_raw.get(filename)
    print("Ground truth mrz: ", mrz_text_gt)

    if not mrz_text_gt:
        print(f"{filename}: No raw MRZ ground truth found!")
        continue

    accuracy = mrz_char_accuracy_ignore_padding(mrz_text_pred, mrz_text_gt)

    print(f"{filename}: MRZ character accuracy (ignoring '<') = {accuracy:.2f}%")
