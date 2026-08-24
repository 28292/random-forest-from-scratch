"""
Random Forest from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impurity
def impurity(labels):
    """Return a non-negative impurity score for a 1D array of integer class labels."""
    # TODO: score how mixed the labels are; 0 for a pure set, larger for more mixed sets.
    counting_label = {}
    sum_probability = 0
    for label in labels:
        counting_label[label] = counting_label.get(label, 0) + 1
  
    for counting in counting_label.values():
        probability = counting / len(labels)
        probability_squared =  probability ** 2
        sum_probability += probability_squared
    gini_score = 1 - sum_probability
    return gini_score

# Step 2 - split_dataset
import numpy as np

def split_dataset(features, labels, feature_index, threshold):
    # TODO: partition rows into left (feature <= threshold) and right (feature > threshold)
    lX = [] # left_features
    rX = [] # right features
    left_labels = []
    right_labels = []
    for index,row in enumerate(features):
        if row[feature_index] <=threshold:
            lX.append(row)
            left_labels.append(labels[index])
        else:
            rX.append(row)
            right_labels.append(labels[index])
    return (np.array(lX),
            np.array(left_labels),
            np.array(rX),
            np.array(right_labels))

# Step 3 - split_score
def split_score(parent_labels, left_labels, right_labels):
    # TODO: return a score where higher means the children are purer than the parent.
    parent_impurity = impurity(parent_labels)
    left_impurity = impurity(left_labels)
    right_impurity = impurity(right_labels)
    total = len(left_labels) + len(right_labels)
    left_score= left_impurity*len(left_labels)/total
    right_score = right_impurity*len(right_labels)/total
    children_imputirity = left_score + right_score
    score = parent_impurity - children_imputirity
    return score

# Step 4 - best_split
import numpy as np

def best_split(features, labels, feature_indices):
    best = {
        'feature_index': None,
        'threshold': None,
        'score': 0.0
    }
    thresholds = []
    # TODO: search feature_indices for the (feature, threshold) that best improves purity.
    for idx in feature_indices:
        threshold = []
        sorted_features = np.sort(features[:, idx])
        for row_index, value in enumerate(sorted_features):
            if row_index == len(sorted_features) - 1:
                continue
            mean_value = np.mean([sorted_features[row_index], sorted_features[row_index+1]])
            thresholds.append(mean_value)
        for threshold in thresholds:
            left_features, left_labels, right_features, right_labels = split_dataset(features, labels, idx, threshold)
            if len(left_labels) == 0 or len(right_labels) ==0:
                continue
            score = split_score(labels, left_labels, right_labels)
            if score > best['score']:
                best['feature_index'] = idx
                best['threshold'] = threshold
                best['score'] = score
    return best

# Step 5 - should_stop (not yet solved)
# TODO: implement

# Step 6 - leaf_prediction (not yet solved)
# TODO: implement

# Step 7 - build_tree (not yet solved)
# TODO: implement

# Step 8 - predict_example_tree (not yet solved)
# TODO: implement

# Step 9 - predict_tree (not yet solved)
# TODO: implement

# Step 10 - bootstrap_sample (not yet solved)
# TODO: implement

# Step 11 - feature_subset (not yet solved)
# TODO: implement

# Step 12 - train_forest (not yet solved)
# TODO: implement

# Step 13 - combine_predictions (not yet solved)
# TODO: implement

# Step 14 - predict_forest (not yet solved)
# TODO: implement

# Step 15 - accuracy (not yet solved)
# TODO: implement

