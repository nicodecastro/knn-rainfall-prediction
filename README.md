# 🌧️ KNN Rainfall Prediction

A terminal-based Python application that predicts whether it will rain using the **K-Nearest Neighbors (KNN)** classification algorithm with the **Minkowski distance** metric.

This project was developed as part of an Artificial Intelligence course to demonstrate the implementation of a supervised machine learning algorithm without relying on external machine learning libraries.

## Features

- Predicts rainfall using the K-Nearest Neighbors (KNN) algorithm
- Uses the Minkowski distance metric with customizable **p** values
- Allows users to specify the number of nearest neighbors (**k**)
- Splits the dataset into training and testing sets
- Computes prediction accuracy
- Generates a detailed output file containing classifications and metadata
- Fully terminal-based application

## Dataset

The program expects a CSV file named:

```bash
weather_forecast_data.csv
```

The dataset should contain numerical weather features followed by the target classification (e.g., Rain/No Rain) as the last column.

Example format:

| Temperature | Humidity | Wind Speed | Cloud Cover | Pressure | Rain |
| ----------- | -------- | ---------- | ----------- | -------- | ---- |
| 23.72 | 89.59 | 7.34 | 50.5 | 1032.38 | Yes |
| 27.88 | 46.49 | 5.95 | 4.99 | 992.61 | No |

## Project Structure

```bash
.
├── weather_forecast_data.csv
├── knn-rainfall-prediction.py
├── output.txt
└── README.md
```

## How It Works

1. Reads the weather dataset.
2. Splits the data into training and testing sets.
3. Prompts the user for:
   - **k** (number of nearest neighbors)
   - **p** (Minkowski distance parameter)
4. Computes the distance between each test instance and every training instance.
5. Finds the **k nearest neighbors**.
6. Uses majority voting to determine the predicted class.
7. Calculates prediction accuracy.
8. Writes all predictions to `output.txt`.

## Running the Program

### Requirements

- Python 3.x

No external libraries are required.

### Run

```bash
python knn-rainfall-prediction.py
```

The program will prompt for:

```bash
Enter k (nearest-neighbor) value:
Enter p (minkowski distance) value:
```

Example:

```bash
Enter k (nearest-neighbor) value: 5
Enter p (minkowski distance) value: 2
```

## Output

After execution, the program generates:

```bash
output.txt
```

The output file contains:

- Dataset information
- Training/Test split
- Selected values of **k** and **p**
- Predicted classifications for every test sample
- Overall classification accuracy

---

## Algorithm

For every test sample:

1. Compute the Minkowski distance to every training sample.

```text
d(x, y) = (Σ |xᵢ − yᵢ|ᵖ)^(1/p)
```

2. Sort distances in ascending order.
3. Select the **k nearest neighbors**.
4. Perform majority voting.
5. Assign the most frequent class.

## Experimental Results

### Effect of Training/Test Split (k = 5, p = 2)

| Train/Test Split | Accuracy |
| ---------------- | -------- |
| 75/25 | 96.27% |
| **70/30** | **96.00%** |
| 65/35 | 96.92% |
| **30/70** | **96.97%** |

### Effect of k

| k | Accuracy |
| - | -------- |
| 1 | 95.47% |
| 5 | 96.00% |
| 7 | 96.40% |
| 11 | 96.27% |
| **12–14** | **96.67%** |
| 15 | 96.13% |

The highest observed accuracy occurred when **k = 12–14**.

### Effect of Minkowski Parameter (p)

| p | Accuracy |
| - | -------- |
| 1 | 88.93% |
| 2 | 96.00% |
| **4** | **96.73%** |
| 6 | 95.60% |
| 10 | 94.93% |
| 20 | 95.20% |

Observations:

- Euclidean distance (**p = 2**) performed well.
- **p = 4** produced the highest observed accuracy.
- Odd values of **p** often resulted in significantly lower accuracy.

### Feature Selection

Removing the **Pressure** feature improved the model's performance.

| Configuration | Accuracy |
| ------------- | -------- |
| Original dataset | ~96% |
| Without Pressure | **98%** |

This suggests that the pressure attribute may have introduced noise or contributed less to the classification task.

## Future Improvements

- Implement feature normalization
- Add weighted KNN
- Support cross-validation
- Compute precision, recall, and F1-score
- Generate confusion matrix
- Optimize nearest-neighbor search using KD-Tree or Ball Tree
- Add support for multiple distance metrics
- Provide graphical visualizations of results

## Technologies Used

- Python 3
- K-Nearest Neighbors (KNN)
- Minkowski Distance
- Supervised Machine Learning

## Author

**John Nico T. De Castro**  
UPLB BS Computer Science  
2022-12523

## License

This project is intended for educational and academic purposes.
