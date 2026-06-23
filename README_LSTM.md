# AI Hand Sign Translator - LSTM Model

This README documents the LSTM sequence model used in this project.

The LSTM model is an additional live-detection mode. It does not replace the Random Forest model. In the terminal menu it is used by option `2. Live Sign Detection (LSTM Sequence)`.

## Project Files

| File | Purpose |
|------|---------|
| `src/preprocessing/create_sequence_dataset.py` | Builds the sequence dataset from the processed static landmark CSV. |
| `src/training/train_lstm.py` | Trains and saves the LSTM model. |
| `src/inference/predict_lstm.py` | Runs live webcam inference with the trained LSTM model. |
| `src/utils/sequence_utils.py` | Maintains the 30-frame rolling sequence buffer used during live prediction. |
| `models/lstm/lstm_sign_model.keras` | Saved LSTM model output. |
| `models/lstm/label_encoder.pkl` | Label encoder used by LSTM and Transformer sequence models. |

## Input Data

The LSTM uses MediaPipe hand landmarks extracted by the project pipeline:

- `21` hand landmarks per frame
- `x` and `y` coordinates only
- `42` features per frame
- `30` frames per sequence
- Input shape: `(30, 42)`

The sequence dataset is generated from:

```text
data/processed/hand_sign_dataset.csv
```

and saved as:

```text
data/processed/sequence_dataset.npy
data/processed/sequence_labels.npy
```

The current sequence creation script groups samples from the same class into sliding windows with a step size of `5`, then adds small random noise to simulate micro-movements.

## Model Architecture

Defined in `src/training/train_lstm.py`:

1. Input: `(30, 42)`
2. LSTM: `128` units, returns sequences
3. Dropout: `0.3`
4. LSTM: `64` units
5. Dropout: `0.3`
6. Dense: `128`, ReLU
7. Dense output: Softmax over the encoded classes

Training uses:

- Adam optimizer
- Exponential learning-rate decay from `1e-3`
- Sparse categorical cross-entropy
- Accuracy metric
- Early stopping with patience `10`
- Model checkpointing
- TensorBoard logs in `models/lstm/logs`
- Mixed precision when a GPU is detected

## Train the LSTM Model

Run these commands from the project root.

First create or refresh the static landmark CSV if needed:

```powershell
python src/preprocessing/create_dataset.py
```

Create the sequence dataset and label encoder:

```powershell
python -m src.preprocessing.create_sequence_dataset
```

Train the LSTM:

```powershell
python -m src.training.train_lstm
```

Expected outputs:

```text
models/lstm/lstm_sign_model.keras
models/lstm/label_encoder.pkl
models/lstm/logs/
```

## Run LSTM Live Detection

Use the main menu:

```powershell
python main.py
```

Choose:

```text
2. Live Sign Detection (LSTM Sequence)
```

You can also run the LSTM inference module directly:

```powershell
python -m src.inference.predict_lstm
```

## Live Mode Behavior

During live detection:

- MediaPipe detects one hand from webcam frames.
- Each valid frame is flattened into `42` features.
- If no hand is detected, an empty zero frame is added to the sequence buffer.
- Prediction starts only after the buffer reaches `30/30` frames.
- Predictions below `40%` confidence are treated as `nothing`.
- Accepted predictions are sent to the project `WordBuilder`.

Keyboard controls:

| Key | Action |
|-----|--------|
| `T` | Speak the current sentence |
| `C` | Clear the sentence and sequence buffer |
| `S` | Save the current sentence to history |
| `Q` | Quit live mode |

## Evaluation

The project includes an LSTM evaluation script:

```powershell
python -m src.training.evaluate_lstm
```

The existing README and training comments indicate this is used to compare Random Forest and LSTM results and generate confusion-matrix outputs under `models/lstm`.

## Common Issues

| Issue | Fix |
|-------|-----|
| `Sequence dataset not found` | Run `python -m src.preprocessing.create_sequence_dataset`. |
| `Label encoder not found` | Run the sequence dataset script; it saves `models/lstm/label_encoder.pkl`. |
| `LSTM model not found` | Train with `python -m src.training.train_lstm`. |
| Prediction stays at `buffering...` | Keep the hand visible until the buffer reaches `30/30`. |
| Low accuracy | The current sequence data is generated from static landmark samples, not true continuous signing videos. |
