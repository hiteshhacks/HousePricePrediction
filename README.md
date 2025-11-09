🏠 House Price Prediction – 5 Hidden Layer Neural Network

📘 Overview

This project predicts house prices using a deep neural network built with Keras (TensorFlow backend).
It takes a dataset of housing features (like number of rooms, area, location, etc.) and predicts the final selling price by learning complex nonlinear relationships.

The model uses a 5-hidden-layer fully connected neural network trained on normalized and one-hot encoded data.

🧩 Key Features

🧠 Deep Neural Network with 5 hidden layers

🔢 Automatic handling of both numeric and categorical features

⚙️ Feature scaling using MinMaxScaler

🧾 One-hot encoding for categorical data

📉 Model training visualization (training vs validation loss)

💰 Price predictions and comparison with actual values

🧱 Model Architecture
Layer Type	Units	Activation
Input	Number of features (auto-detected)	—
Dense	200	ReLU
Dense	150	ReLU
Dense	100	ReLU
Dense	50	ReLU
Dense (Output)	1	Linear
📦 Libraries Used

numpy

pandas

scikit-learn

OneHotEncoder

MinMaxScaler

tensorflow / keras

Sequential, Dense, Input

matplotlib (for visualization)

📂 Project Workflow
1. Import Dependencies

All necessary libraries for data handling, preprocessing, and model building are imported.

2. Data Loading

The dataset (train.csv) is loaded using pandas and split into:

trainX → Input features

trainY → Target variable (House Price)

3. Handling Categorical Variables

Detects categorical columns automatically.

Fills missing categorical values with mode.

Converts them to numerical form using OneHotEncoder.

4. Handling Missing Numerical Values

Replaces missing numeric values with median of respective columns.

5. Normalization

Scales all feature values between 0 and 1 using MinMaxScaler for better gradient flow.

The target (trainY) is also normalized.

6. Model Building

Defines a 5-layer neural network using Sequential model.

Uses ReLU activations for non-linearity and Linear activation for regression output.

7. Model Training

Optimizer: Adam

Loss Function: Mean Squared Error (MSE)

Batch Size: 512

Epochs: 100

20% of data used for validation

8. Model Summary

Displays a structural summary of the network — number of parameters, layers, and output shapes.

9. Prediction & Evaluation

Predicts house prices on the same dataset.

Inverses scaling to return original price values.

Prints sample predicted vs actual prices for quick inspection.

10. Visualization

Plots training vs validation loss across epochs using Matplotlib to show learning performance.

🧾 Sample Output
Sample Predictions:
Predicted: 189000.52 | Actual: 192000.00
Predicted: 215480.34 | Actual: 210000.00
Predicted: 310789.22 | Actual: 315000.00
...


Training Graph:

Blue Line → Training Loss

Orange Line → Validation Loss

🚀 How to Run the Project

Clone or download the project folder.

Place your dataset file as train.csv in the same directory.

Install dependencies:

pip install numpy pandas scikit-learn tensorflow matplotlib


Run the Python script:

python house_price_prediction.py


View training progress, model summary, and predictions in the console.

📈 Future Improvements

Add test dataset evaluation

Implement cross-validation

Save and load the trained model using model.save()

Tune hyperparameters for optimal accuracy

Add Flask/Streamlit UI for user input and live predictions





✍️ Author

Hitesh Parate
B.Tech (AIML), YCCE Nagpur

“Data is the new oil, and deep learning refines it into intelligence.”