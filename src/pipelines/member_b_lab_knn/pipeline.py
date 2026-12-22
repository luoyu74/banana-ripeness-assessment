"""Member B Task: K-Means Clustering in L*a*b* Colour Space + K-Nearest Neighbours.

Student: Lim Tze Chuen
Report Section: 2.2 K-Means Clustering with L*a*b* Colour Space and KNN Classifier
Algorithm Overview:
    - Preprocessing: Perceptual L*a*b* transformation and lightness separation.
    - Color Space: CIE L*a*b* colour model for illumination-invariant chromaticity clustering.
    - Clustering: K-Means (k=4) with K-Means++ initialisation to partition peel colour modes.
    - Feature Extraction: Sorted cluster centres, cluster pixel weights, global L*a*b* means and standard deviations.
    - Classification: Distance-weighted K-Nearest Neighbours (KNN, k=7) with StandardScaler.
"""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.constants import RANDOM_STATE
from src.pipelines.base import BaseBananaPipeline


class LabKMeansKNNPipeline(BaseBananaPipeline):
    # Give this algorithm a unique key so the system can train, save, and load it.
    key = "lab_knn"

    # Show this readable algorithm name in the application and generated reports.
    display_name = "L*a*b* K-Means + KNN"

    # Identify the exact feature design so incompatible saved models are rejected.
    feature_version = "lab-kmeans4-shared-preprocess-v3"

    # Divide the banana pixels into four dominant L*a*b* colour groups.
    cluster_count = 4

    # Record the student responsible for this algorithm pipeline.
    member_name = "Lim Tze Chuen"

    # Describe the assigned image-processing and classification task.
    task_description = "K-Means Clustering with L*a*b* Colour Space + K-Nearest Neighbours"

    # Link this implementation to its corresponding report section.
    report_section = "Section 2.2"

    # Receive one banana picture and return the 22 numbers used by the KNN classifier.
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Convert one banana image into clustered L*a*b* colour measurements."""

        # Resize and denoise the picture, then separate the banana from the background.
        rgb, mask = self.preprocess(image)

        # Convert RGB into L*a*b*, where lightness is separated from the two colour axes.
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

        # Keep only the L*a*b* pixels that belong to the detected banana foreground.
        pixels = lab[mask > 0]

        # Check whether fewer banana pixels were detected than the four required clusters.
        if pixels.shape[0] < self.cluster_count:

            # Fall back to every image pixel so K-Means always has enough data to run.
            pixels = lab.reshape(-1, 3)

        # Limit large pixel collections to 2,048 samples to keep clustering efficient.
        if pixels.shape[0] > 2048:

            # Choose evenly spaced pixel positions so samples cover the full collection.
            indices = np.linspace(0, pixels.shape[0] - 1, 2048, dtype=int)

            # Replace the full collection with the selected representative pixels.
            pixels = pixels[indices]

        # Fix OpenCV's random seed so K-Means produces reproducible clusters.
        cv2.setRNGSeed(RANDOM_STATE)

        # Stop K-Means after 20 iterations or when centres move by less than 0.5.
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)

        # Group the sampled banana pixels into four L*a*b* colour clusters.
        _, labels, centres = cv2.kmeans(
            # Supply the banana pixels that K-Means must group.
            pixels,
            # Request the four colour groups defined for this pipeline.
            self.cluster_count,
            # Let OpenCV create the initial label array automatically.
            None,
            # Apply the iteration and movement stopping rules defined above.
            criteria,
            # Run one reproducible clustering attempt.
            1,
            # Select well-separated starting centres with K-Means++.
            cv2.KMEANS_PP_CENTERS,
        )

        # Count how many sampled pixels were assigned to each of the four clusters.
        counts = np.bincount(labels.ravel(), minlength=self.cluster_count).astype(np.float32)

        # Convert cluster counts into proportions whose total is one.
        weights = counts / max(1.0, counts.sum())

        # Sort clusters from darkest to brightest using their L lightness coordinate.
        order = np.argsort(centres[:, 0])

        # Reorder the centres consistently and scale their values to the 0–1 range.
        centres = centres[order] / 255.0

        # Apply the same dark-to-bright order to the cluster proportions.
        weights = weights[order]

        # Calculate the overall average L, a, and b values and scale them to 0–1.
        global_mean = pixels.mean(axis=0) / 255.0

        # Measure the overall variation of L, a, and b and scale it to 0–1.
        global_std = pixels.std(axis=0) / 255.0

        # Combine 12 centre values, 4 weights, 3 means, and 3 deviations into 22 features.
        return np.asarray([*centres.ravel(), *weights, *global_mean, *global_std], dtype=np.float32)

    # Create the feature scaler and distance-weighted KNN model used for training.
    def build_estimator(self) -> Pipeline:
        """Build the two-step machine-learning model for the L*a*b* features."""

        # Build a two-step model that standardizes all features before KNN classification.
        return Pipeline(
            # Run the listed processing steps in this fixed order.
            [
                # Put differently scaled feature values onto a comparable standard scale.
                ("scale", StandardScaler()),

                # Predict from the seven nearest samples, giving closer neighbours more influence.
                ("classifier", KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)),
            ]
        )
