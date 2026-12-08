# Machine Learning Coursework, Fall 2024

Notebooks from my first machine learning course at McMaster University. They go from a linear regression on tabular data to image classifiers with transfer learning, and they are the groundwork for [Fruit-Detection-](https://github.com/Danecono2016/Fruit-Detection-) and, later, [Heat_shield](https://github.com/Danecono2016/Heat_shield).

Every notebook runs in **Google Colab**: open it on GitHub and click the *Open in Colab* badge at the top.

## The problems

| Notebook | Problem | Approach |
|---|---|---|
| `Copy_of_LinearRegressionHoneyProduct_ClassNote.ipynb` | How has US honey production changed over the years, and where is it heading? | Linear regression on `honeyproduction.csv` with scikit-learn, fitted trend line |
| `Another_copy_of_dan_code (1).ipynb` | What does a labelled tabular dataset look like before modelling? | Loads data with pandas, compares feature correlations within one class against the whole dataset |
| `ASSG3.ipynb` | How does one neuron learn? | By hand in NumPy: weighted sum, sigmoid activation, mean squared error and the weight gradient for two training samples |
| `Fruit Quality.ipynb` | Is a piece of fruit fresh or rotten? | Baseline CNN (three Conv2D/MaxPool/Dropout blocks, sigmoid output), then transfer learning, with augmentation and callbacks |
| `fresh-rotten-fruits-improve.ipynb` | Can the fresh/rotten classifier do better? | Same pipeline with stronger augmentation and pre-trained backbones (InceptionV3, Xception tried) |
| `Yet_another_copy_of_..._12_01_(3_sets_(1).ipynb` | Sort food photos into classes from a Kaggle dataset | DenseNet121 transfer learning with train / validation / test sets; the version that became Fruit-Detection- |
| `use_Copy_of_Yet_another_copy_of_Untitled3.ipynb` | Working copy used for experiments | Scratch notebook |

## What the image notebooks do

1. **Download** the dataset from Kaggle (you need your own `kaggle.json` API token; never commit it).
2. **Split** into training, validation and test folders.
3. **Augment** training images (rotation up to 90°, width shift, zoom, horizontal flips) with `ImageDataGenerator`, and preview the result.
4. **Train** a small CNN from scratch as a baseline.
5. **Transfer learning** from an ImageNet backbone with a new dense head.
6. **Plot** loss and accuracy, **evaluate** on the test set, save `model.h5`.
7. **Predict** on uploaded photos.

## Run locally instead of Colab

```bash
pip install tensorflow scikit-learn pandas matplotlib kaggle jupyter
jupyter notebook
```

Remove or skip the `google.colab` cells (file upload, Drive mount) when running locally.

## Tools

Python, pandas, scikit-learn, TensorFlow / Keras, InceptionV3, Xception, DenseNet121, Google Colab.
