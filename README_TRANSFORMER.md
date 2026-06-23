# AI Hand Sign Translator - Transformer Model

This README documents the Transformer sequence model used in this project.

The Transformer model is an additional live-detection mode. It does not replace the Random Forest or LSTM models. In the terminal menu it is used by option `3. Live Sign Detection (Transformer)`.

## Project Files

| File | Purpose |
|------|---------|
| `src/preprocessing/create_sequence_dataset.py` | Builds the sequence dataset used by the Transformer. |
| `src/training/train_transformer.py` | Trains and saves the Transformer model. |
| `src/inference/predict_transformer.py` | Runs live webcam inference with the trained Transformer model. |
| `src/utils/sequence_utils.py` | Maintains the 30-frame rolling sequence buffer used during live prediction. |
| `models/transformers/transformer_sign_model.keras` | Saved Transformer model output. |
| `models/lstm/label_encoder.pkl` | Shared label encoder used by LSTM and Transformer sequence models. |

## Input Data

The Transformer uses the same sequence dataset as the LSTM model:

```text
data/processed/sequence_dataset.npy
data/processed/sequence_labels.npy
```

Those files are generated from:

```text
data/processed/hand_sign_dataset.csv
```

Each sequence contains:

- `30` frames
- `42` features per frame
- `21` MediaPipe landmarks per frame
- `x` and `y` coordinates only
- Input shape: `(30, 42)`

The label encoder is saved at:

```text
models/lstm/label_encoder.pkl
```

The Transformer training script reuses this encoder.

## Model Architecture

Defined in `src/training/train_transformer.py`:

1. Input: `(30, 42)`
2. Dense projection to `D_MODEL = 64`
3. Two Transformer encoder blocks
4. Global average pooling over the sequence
5. Dropout: `0.4`
6. Dense: `128`, ReLU
7. Dense output: Softmax over the encoded classes

Transformer constants:

| Setting | Value |
|---------|-------|
| `SEQUENCE_LENGTH` | `30` |
| `FEATURES_PER_STEP` | `42` |
| `D_MODEL` | `64` |
| `NUM_HEADS` | `4` |
| `FF_DIM` | `128` |

Each encoder block uses:

- Layer normalization
- Multi-head self-attention
- Dropout
- Residual connection
- Feed-forward dense layer
- Second residual connection

Training uses:

- Adam optimizer
- Exponential learning-rate decay from `1e-3`
- Sparse categorical cross-entropy
- Accuracy metric
- Early stopping with patience `10`
- Model checkpointing
- TensorBoard logs in `models/transformers/logs`
- Mixed precision when a GPU is detected

## Train the Transformer Model

Run these commands from the project root.

First create or refresh the static landmark CSV if needed:

```powershell
python src/preprocessing/create_dataset.py
```

Create the sequence dataset and shared label encoder:

```powershell
python -m src.preprocessing.create_sequence_dataset
```

Train the Transformer:

```powershell
python -m src.training.train_transformer
```

Expected outputs:

```text
models/transformers/transformer_sign_model.keras
models/transformers/logs/
models/transformers/transformer_confusion_matrix.png
```

The shared encoder should already exist at:

```text
models/lstm/label_encoder.pkl
```

## Run Transformer Live Detection

Use the main menu:

```powershell
python main.py
```

Choose:

```text
3. Live Sign Detection (Transformer)
```

You can also run the Transformer inference module directly:

```powershell
python -m src.inference.predict_transformer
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

## Model Loading Note

`src/inference/predict_transformer.py` first tries to load the saved Keras model normally. If that fails, it retries with the `TransformerEncoder` custom object imported from `src/training/train_transformer.py`.

If loading still fails, retrain the model:

```powershell
python -m src.training.train_transformer
```

## Common Issues

| Issue | Fix |
|-------|-----|
| `Sequence datasets not found` | Run `python -m src.preprocessing.create_sequence_dataset`. |
| `Label encoder not found` | Run the sequence dataset script; it saves `models/lstm/label_encoder.pkl`. |
| `Transformer model not found` | Train with `python -m src.training.train_transformer`. |
| Model loading failed | Retrain with the current `src/training/train_transformer.py`. |
| Prediction stays at `buffering...` | Keep the hand visible until the buffer reaches `30/30`. |
| Low accuracy | The current sequence data is generated from static landmark samples, not true continuous signing videos. |
