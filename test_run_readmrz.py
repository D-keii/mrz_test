import json
import cv2
from readmrz import MrzDetector, MrzReader
import pytesseract
import csv

pytesseract.pytesseract.tesseract_cmd = r"D:\tesseract_install\tesseract.exe"
print("Tesseract version:", pytesseract.get_tesseract_version())

ground_truth = {}
with open("sample_passport_pictures/ground_truth.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        ground_truth[row["filename"]] = row

def field_accuracy(pred, gt_row):
    mapping = {
        "document_type": "type",
        "country": "country",
        "surname": "surname",
        "name": "names",
        "document_number": "number",
        "nationality": "nationality",
        "birth_date": "date_of_birth",
        "expiry_date": "expiration_date",
        "sex": "sex"
    }
    #CER WER

    correct = 0
    total = 0

    for pred_key, gt_key in mapping.items():
        p = (pred.get(pred_key) or "").strip().upper()
        g = (gt_row.get(gt_key) or "").strip().upper()

        total += 1

        # Treat unknown sex equivalently
        if pred_key == "sex":
            if (p in ("<", "X")) and (g in ("<", "X")):
                correct += 1
                continue

        if p == g:
            correct += 1

        print(f"{pred_key}: pred={p} | gt={g} | {'OK' if p==g else 'MISS'}")

    return correct / total * 100 if total else 0.0

detector = MrzDetector()
reader = MrzReader()

iceland = detector.read('sample_passport_pictures/iceland_passport_sample.jpg')
cropped = detector.crop_area(iceland)
cv2.imwrite("mrz_crop_iceland.jpg", cropped)
result = reader.process(cropped)
gt_row = ground_truth.get("iceland_passport_sample.jpg")

if gt_row:
    acc = field_accuracy(result, gt_row)
    print(f"Field accuracy: {acc:.2f}%")
else:
    print("No ground truth row found.")

print("keys", result.keys())
print("Iceland:\n")
print(json.dumps(result))

# indian = detector.read('sample_passport_pictures/indian_passport_sample.jpg')
# cropped = detector.crop_area(indian)
# cv2.imwrite("mrz_crop_indian.jpg", cropped)
# result = reader.process(cropped)
# gt_row = ground_truth.get("iceland_passport_sample.jpg")
#
# if gt_row:
#     acc = field_accuracy(result, gt_row)
#     print(f"Field accuracy: {acc:.2f}%")
# else:
#     print("No ground truth row found.")
#
# print("Indian:\n")
# print(json.dumps(result))

sa = detector.read('sample_passport_pictures/south_africa_passport_sample.png')
cropped = detector.crop_area(sa)
cv2.imwrite("mrz_crop_sa.jpg", cropped)
result = reader.process(cropped)
gt_row = ground_truth.get("iceland_passport_sample.jpg")

if gt_row:
    acc = field_accuracy(result, gt_row)
    print(f"Field accuracy: {acc:.2f}%")
else:
    print("No ground truth row found.")

print("SA:\n")
print(json.dumps(result))

# us = detector.read('sample_passport_pictures/US_passport_sample.png')
# cropped = detector.crop_area(us)
# cv2.imwrite("mrz_crop_us.jpg", cropped)
# result = reader.process(cropped)
# gt_row = ground_truth.get("iceland_passport_sample.jpg")
#
# if gt_row:
#     acc = field_accuracy(result, gt_row)
#     print(f"Field accuracy: {acc:.2f}%")
# else:
#     print("No ground truth row found.")
#
# print("US:\n")
# print(json.dumps(result))