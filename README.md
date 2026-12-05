# Face Emotion Detector by ResNet50

Deep-learning facial expression recognition using **transfer learning with ResNet50** on the **FER-2013** dataset.
Upload a photo and the system detects each face and predicts one of seven emotions:
`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/Face-Emotion-Detector-ResNet50/blob/main/notebooks/02_test_photo.ipynb)

## Results (FER-2013 test set, 7,178 images)

| Metric | Value |
|---|---|
| **Test accuracy** | **69.2%** |
| Macro F1-score | 0.68 |
| Weighted F1-score | 0.69 |

| Emotion | Precision | Recall | F1 |
|---|---|---|---|
| angry | 0.59 | 0.63 | 0.61 |
| disgust | 0.64 | 0.73 | 0.68 |
| fear | 0.58 | 0.47 | 0.52 |
| happy | 0.89 | 0.88 | 0.89 |
| neutral | 0.61 | 0.71 | 0.66 |
| sad | 0.58 | 0.55 | 0.56 |
| surprise | 0.80 | 0.82 | 0.81 |

Note: the test set was also used to choose the best training epoch, so the accuracy may be slightly optimistic.

## How it works

1. **Face detection:** OpenCV Haar cascade finds faces in the photo.
2. **Preprocessing:** face crop -> grayscale -> 128x128 -> ResNet50 `preprocess_input`.
3. **Model:** ImageNet-pretrained ResNet50 + Global Average Pooling, Dropout 0.3, Dense 256 (ReLU), Dropout 0.3, Dense 7 (softmax).
4. **Training (two stages):** Stage 1 trains only the new head (lr 1e-3, 6 epochs). Stage 2 fine-tunes the whole network with BatchNorm frozen (lr 1e-4, up to 20 epochs). Data augmentation and capped class weights handle overfitting and class imbalance.

> Important: ResNet50 must receive inputs processed with `tensorflow.keras.applications.resnet50.preprocess_input`.
> Scaling images by 1/255 instead made the first version of this project stall at about 14% accuracy (random guessing).

## Repository structure

```
.
├── notebooks/
│   ├── 01_train_and_evaluate.ipynb   # train ResNet50 on FER-2013 (Google Colab, GPU)
│   └── 02_test_photo.ipynb           # load the saved model and test your own photos
├── predict.py                        # command-line prediction on a photo
├── models/                           # put the downloaded model files here
├── report/Project_Report.pdf         # full project report
├── requirements.txt
└── LICENSE
```

## Quick start

### Option A: Google Colab (no installation)
1. Open `notebooks/02_test_photo.ipynb` with the Colab badge above.
2. Run the cells in order and upload a photo.

(To train your own model, run `notebooks/01_train_and_evaluate.ipynb` on a GPU runtime. You will need a Kaggle API token to download FER-2013.)

### Option B: run locally
```bash
git clone https://github.com/YOUR_USERNAME/Face-Emotion-Detector-ResNet50.git
cd Face-Emotion-Detector-ResNet50
pip install -r requirements.txt

# Download the model files from the Releases page into models/, then:
python predict.py path/to/photo.jpg
```
The annotated image is saved next to the input photo as `<photo>_emotion.jpg`.

## Trained model

The model file is too large for a normal git commit. Download `fer2013_resnet50.keras` and
`fer2013_resnet50_meta.json` from the **[Releases](../../releases)** page and place them in `models/`.

## Dataset

[FER-2013](https://www.kaggle.com/datasets/msambare/fer2013): 48x48 grayscale face images, 28,709 for training and 7,178 for testing, 7 classes.

## Limitations

- FER-2013 has low-resolution and noisy labels; fear and sad are the hardest classes.
- Haar cascade detection works best on frontal, well-lit faces.
- The model recognises visible expressions only, not a person's true feelings.

## Team

| Name | Roll No. |
|---|---|
| Kunal Rajput | J240212049 |
| Ujjwal Arya | J240212018 |
| Vansh Gupta | J240212020 |
| Krish Bhardwaj | J240212019 |

Department of CSDS, JSS University, Noida (December 2026).

## References

- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- Goodfellow et al., *Challenges in Representation Learning: A report on three machine learning contests*, 2013.
- Viola and Jones, *Rapid Object Detection Using a Boosted Cascade of Simple Features*, CVPR 2001.

## License

MIT, see [LICENSE](LICENSE).
