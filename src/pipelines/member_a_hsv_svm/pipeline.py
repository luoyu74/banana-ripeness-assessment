"""Ronaldo's HSV colour segmentation, brown-spot ratio, and SVM pipeline."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.constants import RANDOM_STATE
from src.pipelines.base import BaseBananaPipeline
from src.preprocessing import colour_masks


class HSVSegmentationSVMPipeline(BaseBananaPipeline):
    # Give this algorithm a unique name so the system can train, save, and display it.
    key = "hsv_svm"
    display_name = "HSV Segmentation + Brown Spot Ratio + SVM"
    feature_version = "hsv-ratios-statistics-shared-preprocess-v3"

    # Resize every input to 224 x 224 so training and prediction use the same format.
    image_size = (224, 224)
    member_name = "Ronaldo Loh Yu Fei"
    task_description = "HSV Colour Segmentation + Brown Spot Ratio + Support Vector Machine"
    report_section = "Section 2.4"

    # Receive one banana picture and return 14 numbers that describe its colour and condition.
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Convert one banana image into the 14 numbers used by the SVM."""

        # Prepare the picture: resize it, reduce visual noise, and separate the banana from the background.
        rgb, mask = self.preprocess(image)

        # Change the picture from RGB to HSV, which separates colour, colour strength, and brightness.
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        # Create four black-and-white maps showing the banana's green, yellow, brown, and dark areas.
        masks = colour_masks(rgb, mask=mask, size=self.image_size)

        # Mark every white area in the banana mask as part of the fruit and ignore the black background.
        fruit = mask > 0

        # Count all banana pixels; use 1 if none are found so the calculations do not divide by zero.
        count = max(1, int(np.count_nonzero(fruit)))

        # Calculate what fraction of the banana is green, where 0 means none and 1 means all green.
        green_ratio = float(np.count_nonzero(masks["green"])) / count

        # Calculate what fraction of the banana is yellow, where a larger value usually means more ripe.
        yellow_ratio = float(np.count_nonzero(masks["yellow"])) / count

        # Calculate what fraction of the banana contains brown spots linked to ageing or damage.
        brown_spot_ratio = float(np.count_nonzero(masks["brown"])) / count

        # Calculate what fraction is very dark, which may indicate shadow or serious decay.
        dark_ratio = float(np.count_nonzero(masks["dark"])) / count

        # Collect the HSV colour values from banana pixels only, leaving out the background.
        pixels = hsv[fruit]

        # Check whether the banana mask failed and produced an empty collection of pixels.
        if not pixels.size:

            # When no banana is found, use every picture pixel so the program can still continue safely.
            pixels = hsv.reshape(-1, 3)

        # Find the average colour, colour strength, and brightness, then change each value to a 0–1 range.
        means = pixels.mean(axis=0) / np.array([180.0, 255.0, 255.0])

        # Measure how much colour and brightness vary; spotted bananas normally have more variation.
        stds = pixels.std(axis=0) / np.array([180.0, 255.0, 255.0])

        # Record a dark, middle, and bright brightness level, then change them to a 0–1 range.
        percentiles = np.percentile(pixels[:, 2], [10, 50, 90]) / 255.0

        # Calculate what fraction of the complete picture is occupied by the detected banana.
        area_ratio = count / mask.size

        # Package all 14 measurements into one fixed-order list for the SVM classifier.
        return np.asarray(
            # Start the list containing all measurements for this banana picture.
            [
                # Feature 1: proportion of green banana pixels.
                green_ratio,

                # Feature 2: proportion of yellow banana pixels.
                yellow_ratio,

                # Feature 3: proportion of brown-spotted banana pixels.
                brown_spot_ratio,

                # Feature 4: proportion of very dark banana pixels.
                dark_ratio,

                # Features 5–7: average Hue, Saturation, and Value.
                *means,

                # Features 8–10: variation of Hue, Saturation, and Value.
                *stds,

                # Features 11–13: dark, middle, and bright Value levels.
                *percentiles,

                # Feature 14: proportion of the whole picture occupied by the banana.
                area_ratio,
            ],

            # Store the measurements as compact decimal numbers suitable for machine learning.
            dtype=np.float32,
        )

    def explain(self, image: np.ndarray) -> dict[str, np.ndarray | float]:
        """Add easy-to-display brown and dark ratios to the shared explanation output."""

        # Get the common fruit mask, blemish mask, measurements, and grade shown in the interface.
        explanation = super().explain(image)
        mask = explanation["fruit_mask"]
        rgb, _ = self.preprocess(image)
        masks = colour_masks(rgb, mask=mask, size=self.image_size)
        fruit_pixels = max(1, int(np.count_nonzero(mask)))

        # Add brown and dark percentages so users can understand the predicted condition.
        explanation["brown_spot_ratio"] = float(np.count_nonzero(masks["brown"])) / fruit_pixels
        explanation["dark_ratio"] = float(np.count_nonzero(masks["dark"])) / fruit_pixels
        return explanation

    def build_estimator(self) -> Pipeline:
        """Create the scaler and nonlinear Support Vector Machine used for training."""

        # Build a two-step model: standardize the 14 features, then classify them with an RBF SVM.
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        # C=10 makes the SVM penalize training mistakes more strongly.
                        C=10.0,
                        # The RBF kernel learns curved boundaries between similar ripeness classes.
                        kernel="rbf",
                        # Calculate gamma automatically from the number and variation of features.
                        gamma="scale",
                        # Give each ripeness class fair importance even when class sizes are unequal.
                        class_weight="balanced",
                        # Generate class probabilities so the application can display confidence.
                        probability=True,
                        # Use the same random seed so repeated training is reproducible.
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
