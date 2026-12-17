# Steel surface defect classification (NEU surface defect database)

One Colab notebook, `COMPUTER VISION_PHAN LOAI ANH SEM BE MAT THEP.ipynb`, that compares six ImageNet-pretrained
Keras models on the six NEU defect classes. This README reports only what the saved notebook outputs show. Each number
names the notebook cell it comes from (cells counted from 0, in file order).

Vietnamese version: [README_vn.md](README_vn.md).

## Data

- Source: the NEU surface defect database on Kaggle (`kaustubhdikshit/neu-surface-defect-database`), downloaded with
  `kagglehub` (cell 5).
- 1,800 grayscale images, 6 classes, 300 per class: crazing, inclusion, patches, pitted_surface, rolled-in_scale,
  scratches (cells 8, 9, 17).
- Split 70 / 15 / 15, stratified, `random_state=42`: 1,260 train, 270 validation, 270 test (cell 18).

## Method

- Preprocessing (cell 12): CLAHE (clip limit 2.0, 8×8 tiles), 3×3 Gaussian blur, resize to 224×224, gray to 3
  channels, pixel values scaled to [0, 1].
- Augmentation on the training set only (cell 21): rotation up to 20°, horizontal and vertical flips, zoom 0.2.
- Model (cell 23): a frozen pretrained backbone, then global average pooling, batch norm, Dense 256 (dropout 0.5),
  Dense 128 (dropout 0.3) and a 6-way softmax.
- Training (cells 15, 25): Adam, learning rate 1e-4, batch 32, up to 50 epochs, early stopping on validation loss
  (patience 10, best weights restored), learning rate halved after 5 epochs without improvement.

## Results on the test set (270 images)

From the summary table in cell 33 (the per-model logs in cell 27 show the same numbers).

| Model | Accuracy | Precision | Recall | Parameters | Training time (s) |
|---|---|---|---|---|---|
| MobileNetV2 | 0.9963 | 0.9963 | 0.9963 | 2,624,710 | 781.73 |
| MobileNet | 0.9926 | 0.9963 | 0.9926 | 3,529,030 | 770.67 |
| ResNet50V2 | 0.9852 | 0.9888 | 0.9852 | 24,131,206 | 742.01 |
| MobileNetV3Small | 0.9185 | 0.9182 | 0.9148 | 1,122,806 | 776.44 |
| EfficientNetB3 | 0.5852 | 0.7826 | 0.1333 | 11,216,821 | 918.18 |
| EfficientNetB0 | 0.2556 | 0.0000 | 0.0000 | 4,416,297 | 827.50 |

Precision and recall are `keras.metrics.Precision()` and `Recall()` on the one-hot labels (threshold 0.5), not
per-class averages.

## What the results say

- MobileNetV2 is the best model here: 269 of 270 test images correct (0.9963). The test set is small, so one image is
  about 0.4 percentage points; the top three models are close.
- Both EfficientNet models failed. A likely cause, not tested: Keras EfficientNet models rescale their input
  themselves and expect pixel values in [0, 255], but this notebook feeds them values in [0, 1].
- Fine-tuning of the best model (cell 36) ran 6 epochs. Validation accuracy fell from 0.9778 after the first epoch to
  0.9333 after the sixth. No test result for the fine-tuned model is recorded.
- Not in this notebook: inference-speed measurements, a custom CNN, Vision Transformers or ensembles. Per-class
  reports are computed in cell 25 and saved to files, but their numbers are not shown in the notebook.

## Run it

Open the notebook in Google Colab with a GPU runtime and run the cells in order. Cell 5 downloads the dataset with
`kagglehub`; cells 41 and 42 copy the outputs to Google Drive and are optional.

## License

MIT, see [LICENSE](LICENSE). The NEU dataset has its own terms; see its Kaggle page.
