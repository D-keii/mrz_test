from passporteye import read_mrz
import pytesseract
import csv

from mrz_accuracy import mrz_char_accuracy_ignore_padding, clean_mrz_text

pytesseract.pytesseract.tesseract_cmd = r"D:\tesseract_install\tesseract.exe"

iceland_mrz = read_mrz('sample_passport_pictures/iceland_passport_sample.jpg')
us_mrz = read_mrz('sample_passport_pictures/US_passport_sample.png')
indian_mrz = read_mrz('sample_passport_pictures/indian_passport_sample.jpg')
sa_mrz = read_mrz('sample_passport_pictures/south_africa_passport_sample.png')

mrz_result = [iceland_mrz, us_mrz, indian_mrz, sa_mrz]

for i, mrz in enumerate(mrz_result):
    if mrz is None:
        print("MRZ NOT FOUND")
    else:
        data = mrz.to_dict()
        print("MRZ DATA ", i)
        for k, v in data.items():
            print(f"{k}: {v}")
        print("\n")

ground_truth = {}
with open("sample_passport_pictures\ground_truth.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)  # DictReader gives dict for each row
    for row in reader:
        filename = row["filename"]
        ground_truth[filename] = row

for i, mrz in enumerate(mrz_result):
    # Get the corresponding filename from your image list
    if i == 0:
        filename = "iceland_passport_sample.jpg"
    elif i == 1:
        filename = "US_passport_sample.png"
    elif i == 2:
        filename = "indian_passport_sample.jpg"
    elif i == 3:
        filename = "south_africa_passport_sample.png"
    else:
        continue

    if mrz is None:
        print(f"\n{filename}: MRZ NOT FOUND")
        continue

    predicted = mrz.to_dict()
    gt = ground_truth.get(filename)

    if gt is None:
        print(f"\n{filename}: No ground truth found!")
        continue

    # Compare field by field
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

    ground_truth_raw = {}
    with open("sample_passport_pictures/ground_truth_raw_mrz.csv", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ground_truth_raw[row["filename"]] = row["mrz_text"]

    gt_raw = ground_truth_raw.get(filename)

    if not gt_raw:
        print("No RAW MRZ ground truth for this file")
        continue

    pred_raw = predicted.get("raw_text", "")
    pred_raw = clean_mrz_text(pred_raw)
    raw_acc = mrz_char_accuracy_ignore_padding(pred_raw, gt_raw)

    print("\nRAW MRZ:")
    print(pred_raw)
    print("\nGround truth RAW MRZ:")
    print(gt_raw)

    print(f"> RAW MRZ accuracy (ignoring <): {raw_acc:.2f}%")

