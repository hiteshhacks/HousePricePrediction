 # ===============================
# House Price Prediction - 5 Hidden Layer Neural Network
# ===============================

# Importing necessary libraries
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense

# -------------------------------
# 1. Reading the data
# -------------------------------
train = pd.read_csv('train.csv')
trainX, trainY = train.iloc[:, :train.shape[1]-1], train.iloc[:, train.shape[1]-1]

# -------------------------------
# 2. Handling categorical features
# -------------------------------
categoricals = trainX.loc[:, trainX.dtypes == 'O'].columns
cat_features = trainX.loc[:, categoricals]

# Fill NaN with mode
cat_features = cat_features.fillna(cat_features.mode().iloc[0, :])

# One-hot encode categorical features
ohe = OneHotEncoder(handle_unknown='ignore')
res = ohe.fit_transform(cat_features).toarray()

# Creating column names for one-hot features
cols = np.array([])
for i in range(cat_features.shape[1]):
    cols = np.concatenate((cols, categoricals[i] + '_' + np.sort(cat_features.iloc[:, i].unique())))

cat = pd.DataFrame(res, columns=cols)

# Drop original categorical columns and concatenate new one-hot encoded features
trainX = trainX.drop(categoricals, axis=1)
trainX = pd.concat([trainX, cat], axis=1)

# -------------------------------
# 3. Handling numeric NaNs
# -------------------------------
trainX.fillna(trainX.median(), inplace=True)

# -------------------------------
# 4. Normalizing features and target
# -------------------------------
scalar = MinMaxScaler()
norm_train = pd.DataFrame(scalar.fit_transform(trainX), columns=trainX.columns)

scalar_target = MinMaxScaler()
trainY = scalar_target.fit_transform(trainY.values.reshape(-1, 1))

# -------------------------------
# 5. Defining the 5-hidden-layer neural network
# -------------------------------
from keras.layers import Input

model = Sequential([
    Input(shape=(norm_train.shape[1],)),  # automatically uses 288 columns
    Dense(200, activation='relu'),
    Dense(150, activation='relu'),
    Dense(100, activation='relu'),
    Dense(50, activation='relu'),
    Dense(1, activation='linear')
])


# -------------------------------
# 6. Compiling and training the model
# -------------------------------
model.compile(optimizer='adam', loss='mean_squared_error')

history = model.fit(
    norm_train, trainY,
    batch_size=512,
    epochs=100,
    verbose=1,
    validation_split=0.2
)

# -------------------------------
# 7. Model summary
# -------------------------------
model.summary()

# -------------------------------
# 8. Making Predictions
# -------------------------------
# Predict on the same training data or test data (if available)
predictions = model.predict(norm_train)

# Inverse transform the scaled predictions back to original price scale
predicted_prices = scalar_target.inverse_transform(predictions)

# Optional: print first few predicted vs actual prices
print("\nSample Predictions:")
for i in range(5):
    print(f"Predicted: {predicted_prices[i][0]:.2f} | Actual: {scalar_target.inverse_transform(trainY.reshape(-1,1))[i][0]:.2f}")

import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss During Training')
plt.xlabel('Epochs')
plt.ylabel('Mean Squared Error')
plt.legend()
plt.show()
