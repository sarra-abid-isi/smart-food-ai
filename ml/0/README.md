# Model artifacts

Put the files exported by `ml/notebooks/smartfood_training.ipynb` here:

| File | Content |
|---|---|
| `model.pth` | weights (state_dict) of the selected model |
| `class_names.json` | class names; position = model output index |
| `model_config.json` | architecture, preprocessing, thresholds, model version |
| `training_report.json` | all measured metrics (for the report; not read by the app) |

Without these files the app still works: users choose the food manually.
