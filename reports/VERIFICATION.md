# Verification

- Upstream: `KenChen-0708/Banana_Ripeness`, `main`, commit `5984af9` (fetched during portfolio preparation).
- Six uncommitted files from the local working copy were preserved and applied on top of that commit.
- Runtime: Windows, Python 3.13.7, scikit-learn 1.9.0, Streamlit 1.63.0, pandas 2.3.3.
- `python -m pytest -q -p no:cacheprovider`: **69 passed**, two scikit-learn SVC probability deprecation warnings.
- End-to-end training: all four pipelines completed with eight images per class in each train/validation/test split (32 images per split). Results are in `smoke_model_ranking.csv`.
- The smoke check verifies training, evaluation and artifact export. Its small, filename-ordered sample is not a generalization benchmark. Full-dataset scores from existing local artifacts were not reverified and are not advertised here.
- Camera hardware, external lighting conditions and real-world ripening timelines were not validated. Ripening forecasts are heuristic estimates.

Raw images, local models, caches and generated exports are excluded from publication. Download the dataset separately and train to enable assessments.
