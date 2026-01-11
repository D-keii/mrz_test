import csv
import os

from dynamsoft_capture_vision_bundle import *
import cv2

from mrz_accuracy import mrz_char_accuracy_ignore_padding, clean_mrz_text

images = [
    "sample_passport_pictures/iceland_passport_sample.jpg",
    "sample_passport_pictures/indian_passport_sample.jpg",
    "sample_passport_pictures/south_africa_passport_sample.png",
    "sample_passport_pictures/US_passport_sample.png"
]

ground_truth_raw = {}
with open("sample_passport_pictures/ground_truth_raw_mrz.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        fname = row["filename"].strip()
        mrz_text = row["mrz_text"].strip().replace(" ", "")  # remove accidental spaces
        ground_truth_raw[fname] = mrz_text

# !!!!!Current license for public trial
errorCode, errorMsg = LicenseManager.init_license("DLS2eyJvcmdhbml6YXRpb25JRCI6IjIwMDAwMSJ9")
if errorCode != EnumErrorCode.EC_OK and errorCode != EnumErrorCode.EC_LICENSE_CACHE_USED:
    print("License initialization failed: ErrorCode:", errorCode, ", ErrorString:", errorMsg)
else:
    for image in images:

        # Chnaged to grayscale (not in official doc)
        img = cv2.imread(image)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        tmp_path = "tmp_gray.jpg"
        cv2.imwrite(tmp_path, gray)

        cvr_instance = CaptureVisionRouter()
        result = cvr_instance.capture(tmp_path, "ReadPassportAndId")
        if result.get_error_code() != EnumErrorCode.EC_OK:
            print("Error:", result.get_error_code(), result.get_error_string())
            continue

        parsed_result = result.get_parsed_result()
        if parsed_result is None or parsed_result.get_items() == 0:
            print("No MRZ detected.")
            continue

        else:
            items = parsed_result.get_items()
            print("\nImage:", image)
            print("Detected", len(items), "MRZ Result(s).")
            for index, item in enumerate(items):
                print("Result", index + 1)

                # docs is retrieving for document type instead
                mrz_text_line1 = item.get_field_value("line1")
                mrz_text_line2 = item.get_field_value("line2")

                # Combine lines for accuracy check
                mrz_pred_text = clean_mrz_text((mrz_text_line1 or "") + (mrz_text_line2 or ""))
                print("Predicted mrz text: ", mrz_pred_text)
                filename = os.path.basename(image)  # ensures only the filename, not full path
                gt_text = ground_truth_raw.get(filename)
                print("Ground truth mrz: ", gt_text)
                if not gt_text:
                    print("No ground truth MRZ found for this image!")
                    continue

                acc = mrz_char_accuracy_ignore_padding(mrz_pred_text, gt_text)
                print(f"MRZ character accuracy (ignoring '<'): {acc:.2f}%")






