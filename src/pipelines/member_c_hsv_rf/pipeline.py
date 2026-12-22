"""Member C Task: HSV Colour Histogram + Random Forest Classifier.

Student: Chen Kai Jian
Report Section: 2.1 HSV Colour Histogram + Random Forest Classifier
Algorithm Overview:
    - Preprocessing: Standardised 224x224 RGB image normalization and foreground extraction.
    - Color Space: RGB to Hue-Saturation-Value (HSV) mapping.
    - Feature Extraction: 16-bin normalized marginal histograms per channel (H, S, V) concatenated into a 48-dimensional feature vector.
    - Classification: 200-tree Random Forest Ensemble with Gini Impurity criterion and balanced class weighting.
"""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.constants import RANDOM_STATE
from src.pipelines.base import BaseBananaPipeline


class HSVHistogramRandomForestPipeline(BaseBananaPipeline):
    # Give this algorithm a unique key so the system can train, save, and load it.
    key = "hsv_rf"

    # Show this readable algorithm name in the application and generated reports.
    display_name = "HSV Histogram + Random Forest"

    # Identify the exact feature design so incompatible saved models are rejected.
    feature_version = "hsv-hist-16x3-shared-preprocess-v3"

    # Resize every input to 224 x 224 so training and prediction use the same format.
    image_size = (224, 224)

    # Record the student responsible for this algorithm pipeline.
    member_name = "Chen Kai Jian"

    # Describe the assigned image-processing and classification task.
    task_description = "HSV Colour Histogram + Random Forest Classifier"

    # Link this implementation to its corresponding report section.
    report_section = "Section 2.1"

    # Receive one banana picture and return the 48 histogram values used by Random Forest.
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Convert one banana image into normalized H, S, and V histograms."""

        # Resize and denoise the picture, then separate the banana from the background.
        rgb, mask = self.preprocess(image)

        # Convert RGB into HSV to separate colour, colour strength, and brightness.
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        # Use banana pixels only, or all image pixels if foreground detection failed.
        pixels = hsv[mask > 0] if np.any(mask) else hsv.reshape(-1, 3)

        # Define OpenCV's complete numeric range for Hue, Saturation, and Value.
        ranges = ((0, 180), (0, 256), (0, 256))

        # Count the banana pixels in 16 bins for each HSV channel, producing 48 values.
        histograms = [np.histogram(pixels[:, channel], bins=16, range=value_range)[0] for channel, value_range in enumerate(ranges)]

        # Join the three histograms into one compact decimal feature vector.
        features = np.concatenate(histograms).astype(np.float32)

        # Count all histogram entries so the vector can be normalized.
        total = float(features.sum())

        # Convert counts into proportions, while safely returning zeros for an empty vector.
        return features / total if total > 0 else features

    # Create the Random Forest model that learns from the 48 histogram features.
    def build_estimator(self) -> RandomForestClassifier:
        """Build the balanced and reproducible Random Forest classifier."""

        # Configure the ensemble of decision trees used to predict ripeness classes.
        return RandomForestClassifier(
            # Combine 200 decision trees to make the final classification more reliable.
            n_estimators=200,

            # Use the same random seed so repeated training is reproducible.
            random_state=RANDOM_STATE,

            # Use all available processor cores when fitting and predicting.
            n_jobs=-1,

            # Give each ripeness class fair importance even when class sizes are unequal.
            class_weight="balanced",
        )
