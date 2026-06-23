# AI Hand Sign Translator - Random Forest Model

This README documents the Random Forest model used in this project.

Random Forest is the main static hand-sign model. In the terminal menu it is used by option `1. Live Sign Detection (Random Forest)`, and it is also used by the image and interactive video translation paths.

## Project Files

| File | Purpose |
|------|---------|
| `src/preprocessing/create_dataset.py` | Extracts MediaPipe landmarks from raw images and creates the CSV dataset. |
| `src/training/train_rf.py` | Trains and saves the Random Forest classifier. |
| `src/inference/predict.py` | Runs Random Forest live, image, and video inference. |
| `src/feature_extraction/landmark_extractor.py` | Extracts `x` and `y` hand landmark features from images. |
| `models/trained_models/sign_model.pkl` | Saved Random Forest model output. |

## Input Data

The model is trained from:

```text
data/processed/hand_sign_dataset.csv
```

That CSV is created from images in:

```text
data/raw/<label>/
```

For each image, the project extracts:

- `21` MediaPipe hand landmarks
- `x` and `y` coordinates only
- `42` numeric features total
- the class label as the final CSV column

Only the first detected hand is used.

## Model Configuration

Defined in `src/training/train_rf.py`:

```python
RandomForestClassifier(
    n_estimators=500,
    max_depth=30,
    random_state=42,
    n_jobs=-1
)
```

Training uses:

- `80%` training split
- `20%` test split
- stratified labels
- `random_state=42`
- accuracy score
- scikit-learn classification report

## Train the Random Forest Model

Run these commands from the project root.

Create or refresh the landmark CSV:

```powershell
python src/preprocessing/create_dataset.py
```

Train the model:

```powershell
python src/training/train_rf.py
```

Expected output:

```text
models/trained_models/sign_model.pkl
```

## Run Random Forest Detection

Use the main menu:

```powershell
python main.py
```

Choose:

```text
1. Live Sign Detection (Random Forest)
```

You can also run live Random Forest inference directly:

```powershell
python -m src.inference.predict
```

## Image and Video Use

Random Forest is also used by:

- `run_image_translation()` in `src/inference/predict.py`
- `run_video_translation()` in `src/inference/predict.py`
- menu option `4. Image Translation`
- menu option `5. Video Translation` when using interactive mode

## Runtime Behavior

During live detection:

- MediaPipe detects one hand from the webcam frame.
- The `21` landmarks are flattened into `42` features.
- The trained model predicts a label.
- The highest class probability is shown as confidence.
- Predictions below `40%` confidence are changed to `nothing`.
- Accepted predictions are passed to the project `WordBuilder`.

Keyboard controls:

| Key | Action |
|-----|--------|
| `T` | Speak the current sentence |
| `C` | Clear the sentence |
| `S` | Save the current sentence to history |
| `Q` | Quit live mode |

## Common Issues

| Issue | Fix |
|-------|-----|
| `Model not found: models/trained_models/sign_model.pkl` | Train with `python src/training/train_rf.py`. |
| `Dataset not found` or empty training data | Run `python src/preprocessing/create_dataset.py` and check `data/raw/<label>/` image folders. |
| No hand detected in image mode | Use a clear image with one visible hand. |
| Low confidence predictions | Improve lighting, keep one hand visible, and make sure the training images match the live camera conditions. |
