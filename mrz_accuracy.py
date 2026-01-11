def mrz_accuracy(pred,gt):
    pred = pred.strip().upper()
    gt = gt.strip().upper()
    matches = sum(1 for p, g in zip(pred,gt) if p==g)
    total = max(len(pred), len(gt))
    return matches / total * 100

# def mrz_char_accuracy_ignore_padding(pred, gt):
#     # Remove spaces, newlines, and padding '<'
#     pred = pred.replace(" ", "").replace("\n", "").replace("<", "").upper()
#     gt = gt.replace(" ", "").replace("\n", "").replace("<", "").upper()
#
#     matches = sum(1 for p, g in zip(pred, gt) if p == g)
#     total = max(len(pred), len(gt))
#     return matches / total * 100 if total > 0 else 0


def clean_mrz_text(text):
    if not text:
        return ""
    # Remove all whitespace, newlines, carriage returns
    return text.replace(" ", "").replace("\n", "").replace("\r", "")

# def mrz_char_accuracy_ignore_padding(predicted, ground_truth):
#     if not predicted or not ground_truth:
#         return 0.0
#
#     # Remove only whitespace and newlines
#     pred_clean = predicted.replace("\n", "").replace(" ", "").upper()
#     gt_clean = ground_truth.replace("\n", "").replace(" ", "").upper()
#
#     # Align by index
#     length = max(len(pred_clean), len(gt_clean))
#     correct = 0
#     for i in range(length):
#         c_pred = pred_clean[i] if i < len(pred_clean) else ""
#         c_gt = gt_clean[i] if i < len(gt_clean) else ""
#         if c_pred == c_gt:
#             correct += 1
#
#     return correct / length * 100 if length > 0 else 0.0

# def mrz_char_accuracy_ignore_padding(predicted, ground_truth):
#     """
#        Sequence-sensitive MRZ accuracy:
#        - compares characters left-to-right
#        - extra predicted characters penalize the score
#        - ignores '<', whitespace, newlines
#        """
#     if not predicted or not ground_truth:
#         return 0.0
#
#     # Clean both strings
#     pred_clean = predicted.replace("<", "").replace("\n", "").replace(" ", "").upper()
#     gt_clean = ground_truth.replace("<", "").replace("\n", "").replace(" ", "").upper()
#
#     # Compare sequentially up to max length of prediction or ground truth
#     max_len = max(len(pred_clean), len(gt_clean))
#     correct = 0
#     for i in range(max_len):
#         c_pred = pred_clean[i] if i < len(pred_clean) else None
#         c_gt = gt_clean[i] if i < len(gt_clean) else None
#         if c_pred == c_gt:
#             correct += 1
#         # mismatch or extra characters count as incorrect
#
#     accuracy = correct / max_len * 100
#     return accuracy
#
#     """
#     Compute MRZ accuracy ignoring '<' as padding.
#     Sequence matters. Extra/missing characters are penalized.
#     """
#     if not predicted or not ground_truth:
#         return 0.0
#
#     # Remove whitespace, newlines, and convert to uppercase
#     pred = predicted.replace(" ", "").replace("\n", "").replace("\r", "").upper()
#     gt = ground_truth.replace(" ", "").replace("\n", "").replace("\r", "").upper()
#
#     # Remove padding '<' for alignment comparison
#     pred = pred.replace("<", "")
#     gt = gt.replace("<", "")
#
#     # Compute LCS
#     m, n = len(pred), len(gt)
#     dp = [[0]*(n+1) for _ in range(m+1)]
#
#     for i in range(m):
#         for j in range(n):
#             if pred[i] == gt[j]:
#                 dp[i+1][j+1] = dp[i][j] + 1
#             else:
#                 dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])
#
#     lcs_length = dp[m][n]
#     max_len = max(len(pred), len(gt))  # total positions including extra/missing
#
#     accuracy = lcs_length / max_len * 100
#     return accuracy

def mrz_char_accuracy_ignore_padding(predicted, ground_truth):
    """
    Compute MRZ accuracy ignoring '<' as padding.
    Sequence matters. Extra/missing characters are penalized.
    """
    if not predicted or not ground_truth:
        return 0.0

    # Remove whitespace, newlines, and convert to uppercase
    pred = predicted.replace(" ", "").replace("\n", "").replace("\r", "").upper()
    gt = ground_truth.replace(" ", "").replace("\n", "").replace("\r", "").upper()

    # Remove padding '<' for alignment comparison
    pred = pred.replace("<", "")
    gt = gt.replace("<", "")

    # Compute LCS
    m, n = len(pred), len(gt)
    dp = [[0]*(n+1) for _ in range(m+1)]

    for i in range(m):
        for j in range(n):
            if pred[i] == gt[j]:
                dp[i+1][j+1] = dp[i][j] + 1
            else:
                dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])

    lcs_length = dp[m][n]
    max_len = max(len(pred), len(gt))  # total positions including extra/missing

    accuracy = lcs_length / max_len * 100
    return accuracy
