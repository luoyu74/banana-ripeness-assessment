"""Member D Task: GLCM Texture Feature Extraction + Morphological Processing + Random Forest.

Student: Lee Siu Yee
Report Section: 2.3 Gray-Level Co-occurrence Matrix (GLCM) + Morphological Processing + Random Forest Classifier
Algorithm Overview:
    - Preprocessing: Grayscale conversion, morphological closing and opening for mask cleanup.
    - Texture Analysis: Gray-Level Co-occurrence Matrix (GLCM) across 4 angles (0°, 45°, 90°, 135°) and 3 distances (1, 2, 4).
    - Features: Contrast, Correlation, Energy, Homogeneity (mean and std) combined with morphological area, perimeter, and aspect ratio.
    - Classification: 250-tree Random Forest Classifier with balanced class weights.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn.ensemble import RandomForestClassifier

from src.constants import RANDOM_STATE
from src.pipelines.base import BaseBananaPipeline


class GLCMMorphologyRandomForestPipeline(BaseBananaPipeline):
    # Give this algorithm a unique key so the system can train, save, and load it.
    key = "glcm_rf"

    # Show this readable algorithm name in the application and generated reports.
    display_name = "Morphology + GLCM + Random Forest"

    # Identify the exact feature design so incompatible saved models are rejected.
    feature_version = "glcm-morphology-shared-preprocess-v3"

    # Record the student responsible for this algorithm pipeline.
    member_name = "Lee Siu Yee"

    # Describe the assigned image-processing and classification task.
    task_description = "GLCM Texture Feature Extraction + Morphological Processing + Random Forest"

    # Link this implementation to its corresponding report section.
    report_section = "Section 2.3"

    # Receive one banana picture and return the 14 texture and shape measurements.
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Convert one banana image into GLCM texture and morphology features."""

        # Resize and denoise the picture, then separate the banana from the background.
        rgb, mask = self.preprocess(image)

        # Convert the colour picture to grayscale for texture and intensity analysis.
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # Create a small oval-shaped tool for cleaning the banana foreground mask.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # Close small holes and gaps inside the detected banana area.
        refined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Open the mask once to remove small isolated foreground noise.
        refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, kernel, iterations=1)

        # Keep grayscale banana pixels and replace every background pixel with zero.
        masked_gray = np.where(refined > 0, gray, 0).astype(np.uint8)

        # Reduce 256 brightness values to 16 levels so the GLCM stays compact.
        quantised = (masked_gray // 16).astype(np.uint8)

        # Build co-occurrence matrices that describe neighbouring brightness patterns.
        matrix = graycomatrix(
            # Supply the 16-level grayscale banana picture.
            quantised,
            # Compare pixels separated by one, two, and four positions.
            distances=[1, 2, 4],
            # Measure horizontal, diagonal, vertical, and opposite-diagonal directions.
            angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            # Tell the GLCM that the quantised picture contains 16 brightness levels.
            levels=16,
            # Treat each pixel pair the same in either direction.
            symmetric=True,
            # Normalize every matrix so its entries behave like probabilities.
            normed=True,
        )

        # Start an empty list for the eight summarized GLCM texture measurements.
        texture: list[float] = []

        # Calculate contrast, correlation, energy, and homogeneity from every GLCM.
        for prop in ("contrast", "correlation", "energy", "homogeneity"):

            # Get this texture property's values across all distances and directions.
            values = graycoprops(matrix, prop)

            # Store the property's average and variation while safely ignoring NaN values.
            texture.extend([float(np.nanmean(values)), float(np.nanstd(values))])

        # Find the outside boundaries of all connected shapes in the cleaned mask.
        contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Select the largest boundary as the banana, or use no boundary if none exists.
        largest = max(contours, key=cv2.contourArea) if contours else None

        # Measure the banana's enclosed area, or use zero if detection failed.
        area = float(cv2.contourArea(largest)) if largest is not None else 0.0

        # Measure the length around the banana, or use zero if detection failed.
        perimeter = float(cv2.arcLength(largest, True)) if largest is not None else 0.0

        # Check whether a banana boundary is available for width and height measurement.
        if largest is not None:

            # Fit a rectangle around the banana and keep its width and height.
            _, _, width, height = cv2.boundingRect(largest)

        # Handle a failed boundary detection with safe non-zero dimensions.
        else:

            # Use one pixel for both dimensions so the aspect-ratio division remains safe.
            width = height = 1

        # Collect grayscale brightness values from the cleaned banana area only.
        fruit_pixels = gray[refined > 0]

        # Check whether mask cleaning removed every foreground pixel.
        if not fruit_pixels.size:

            # Fall back to all grayscale pixels so intensity statistics remain available.
            fruit_pixels = gray.ravel()

        # Assemble six normalized measurements describing shape, size, and brightness.
        morphology = [
            # Feature 9: banana contour area as a proportion of the full image.
            area / refined.size,

            # Feature 10: contour perimeter scaled by the image height and width.
            perimeter / (2.0 * sum(refined.shape)),

            # Feature 11: banana width divided by height to describe its overall shape.
            width / max(1.0, float(height)),

            # Feature 12: proportion of image pixels retained in the cleaned mask.
            float(np.count_nonzero(refined)) / refined.size,

            # Feature 13: average banana brightness scaled to the 0–1 range.
            float(fruit_pixels.mean()) / 255.0,

            # Feature 14: banana brightness variation scaled to the 0–1 range.
            float(fruit_pixels.std()) / 255.0,
        ]

        # Combine eight texture values and six morphology values into 14 features.
        return np.asarray([*texture, *morphology], dtype=np.float32)

    # Create the Random Forest model that learns from texture and morphology features.
    def build_estimator(self) -> RandomForestClassifier:
        """Build the balanced and reproducible Random Forest classifier."""

        # Configure the ensemble of decision trees used to predict ripeness classes.
        return RandomForestClassifier(
            # Combine 250 decision trees to make the final classification more reliable.
            n_estimators=250,

            # Let each split consider the square root of the available feature count.
            max_features="sqrt",

            # Require at least two training samples in every leaf to reduce overfitting.
            min_samples_leaf=2,

            # Use the same random seed so repeated training is reproducible.
            random_state=RANDOM_STATE,

            # Use all available processor cores when fitting and predicting.
            n_jobs=-1,

            # Give each ripeness class fair importance even when class sizes are unequal.
            class_weight="balanced",
        )
