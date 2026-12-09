# Iris Flower Classification

**Souvik Rakshit · CodeAlpha Data Science Internship · Task 1**

Can four flower measurements distinguish three Iris species? This Python project uses a K-nearest neighbors (KNN) classifier to identify *Iris setosa*, *Iris versicolor*, and *Iris virginica*.

The model correctly classified **28 of 30 test flowers (93.33% accuracy)**. Both errors followed the same pattern — the model classified two *virginica* flowers as *versicolor*.

## Run the project

From the project folder on Linux or macOS, run the following commands with Python 3 installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python iris_classification.py
```

Keep the included `Iris.csv` beside `iris_classification.py`. The script reads it with pandas and writes all 30 held-out predictions to `test_predictions.csv`. It prints a dataset summary, a classification report, and an example prediction, then saves two charts in `images/`.

## Dataset and approach

The [Kaggle Iris dataset linked in CodeAlpha Task 1](https://www.kaggle.com/datasets/saurabh00007/iriscsv) contains 150 samples, with 50 per species. Each row records sepal length, sepal width, petal length, and petal width in centimeters.

The CSV column `Species` supplies the labels. The row identifier `Id` is used only for tracing results and is excluded from the model. All 150 records are retained. The two errors correspond to IDs 135 and 139.

1. **Explore the data.** Use pandas to check missing values, summarize measurements, and count samples per species. Matplotlib draws both charts.
2. **Split the samples.** Reserve 120 flowers for training and 30 for testing. A stratified split keeps 10 flowers of each species in the test set. The random seed is 42.
3. **Scale the features.** A scikit-learn pipeline fits `StandardScaler` on the training data so that measurements with larger numerical ranges do not dominate the distance calculation.
4. **Classify each flower.** KNN finds the five closest training samples in the scaled feature space. The most common species among those neighbors becomes the prediction.

## What the model learned

![Scatter plot of petal length against petal width, colored by Iris species](images/iris_scatter.png)

*Setosa* forms a distinct cluster of short, narrow petals. *Versicolor* and *virginica* overlap in this view. The chart shows two measurements, while the classifier uses all four.

## Test results

| Species | Precision | Recall | F1-score | Test samples |
| --- | ---: | ---: | ---: | ---: |
| Setosa | 1.00 | 1.00 | 1.00 | 10 |
| Versicolor | 0.83 | 1.00 | 0.91 | 10 |
| Virginica | 1.00 | 0.80 | 0.89 | 10 |
| **Macro average** | **0.94** | **0.93** | **0.93** | **30** |

![Confusion matrix showing 10 correct setosa, 10 correct versicolor, and 8 correct virginica predictions. Two virginica flowers were classified as versicolor.](images/confusion_matrix.png)

Read each row as the actual species and each column as the predicted species. The model found all 10 *versicolor* flowers, but only 10 of its 12 *versicolor* predictions were correct. This explains the difference between recall (100%) and precision (83%) for that species.

These results come from one held-out test split. With only 30 test flowers, a single prediction changes accuracy by about 3.33 percentage points.

## Try another flower

Change `new_flower` in `iris_classification.py` and run the script again. Keep the measurements in this order.

```python
# Sepal length, sepal width, petal length, petal width (cm)
new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=features)
```

Example output for these measurements:

```text
Predicted Flower: setosa
```
