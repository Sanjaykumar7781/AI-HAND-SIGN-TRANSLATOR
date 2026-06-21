# AI Hand Sign Translator - LSTM Upgrade

This project has been upgraded to support sequence-based hand sign recognition using a Long Short-Term Memory (LSTM) network, alongside the original highly-accurate Random Forest model.

## Architecture

The LSTM model evaluates temporal sequences of hand movements rather than static frames. 

**Model Architecture:**
1. **Input:** Sequence of 30 frames (42 landmark features per frame)
2. **LSTM 1:** 128 units + 30% Dropout
3. **LSTM 2:** 64 units + 30% Dropout
4. **Dense 1:** 128 units (ReLU)
5. **Output:** Dense Layer (Softmax) matching the number of classes.

*Note: Mixed Precision Training is enabled by default to optimize GPU memory and speed.*

## Training Steps

1. **Dataset Generation**
   Convert your static CSV dataset into a sequence-based `.npy` dataset.
   ```bash
   python src/preprocessing/create_sequence_dataset.py
   ```
   *This outputs `sequence_dataset.npy` and `sequence_labels.npy` in `data/processed/`.*

2. **Train the LSTM Model**
   ```bash
   python -m src.training.train_lstm
   ```
   *This saves `lstm_sign_model.keras` and `label_encoder.pkl` in `models/lstm/`.*
   *TensorBoard logs are available in `models/lstm/logs/`.*

## Evaluation Metrics

Compare the LSTM sequence model against the static Random Forest model:
```bash
python -m src.training.evaluate_lstm
```
This generates:
- A classification report.
- A comparative accuracy output.
- `cm.png` and `lstm_cm.png` (Confusion Matrix images in `models/lstm/`).

## Inference Steps

The application supports both models seamlessly.

Run the main interactive menu:
```bash
python main.py
```

Choose **Option 1** to run the original Random Forest Live Detection.
Choose **Option 2** to run the new LSTM Sequence-based Live Detection.

The LSTM view provides an on-screen buffer counter showing how many frames have been collected toward the next 30-frame sequence prediction.

## Troubleshooting

- **No module named 'keras' or 'tensorflow':** Make sure you have installed TensorFlow 2.x.
- **Buffer not filling in LSTM mode:** Ensure your hands are clearly visible to the webcam. Empty frames are padded with zeros.
- **Low accuracy in LSTM:** The current dataset was static; sequences are simulated using a sliding window. True motion capture requires a video-based dataset of continuous signing.
- **GPU Not Detected:** Ensure you have the CUDA toolkit and cuDNN correctly installed if you have an NVIDIA GPU. Mixed precision will gracefully fall back to CPU if no GPU is found.
