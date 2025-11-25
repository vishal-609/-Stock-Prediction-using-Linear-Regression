import pandas as pd
import numpy as np
from sklearn import metrics
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix, accuracy_score

company_ticker = input("Enter the stock ticker (e.g., RELIANCE.NS): ")
path = f"./{company_ticker}_30m_data.csv"
print(f"Attempting to read file from: {path}")

try:
    df = pd.read_csv(path)
    print("File read successfully. Data head:")
    print(df.head())
except FileNotFoundError:
    print(f"Error: File not found at {path}")
    print("Please make sure the scraper has run and the file exists in the same directory.")
    exit()
except Exception as e:
    print(f"An error occurred reading the file: {e}")
    exit()

print("Original dtypes:")
print(df.dtypes)
df['Timestamp'] = pd.to_datetime(df.Timestamp)
print(f"\nData shape: {df.shape}")

df['Volume'] = df['Volume'].astype(float)
print("\nUpdated dtypes:")
print(df.dtypes)

print(f"\nNull values per column:\n{df.isnull().sum()}")
df.dropna(inplace=True) 

df_new = df

print(f"Shape after dropping NaNs: {df_new.shape}")

df_new['Open'].plot(figsize=(16,6), title=f"{company_ticker} Open Price")
plt.show()

x = df_new[['Open', 'High', 'Low', 'Volume']]
y = df_new['Close']

x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=0)
print(f"Training data shape: {x_train.shape}")
print(f"Test data shape: {x_test.shape}")

regressor = LinearRegression()

regressor.fit(x_train, y_train)

print("\n--- Model Coefficients ---")
print(f"Coefficients: {regressor.coef_}")
print(f"Intercept: {regressor.intercept_}")

predicted = regressor.predict(x_test)
print("\nFirst 5 predicted values:")
print(predicted[:5])

dfr = pd.DataFrame({'Actual': y_test, 'Predicted': predicted})

print("\n--- Actual vs. Predicted (Sample) ---")
print(dfr.head())

print("\nTop 5 Actual values:")
print(dfr.sort_values("Actual", ascending=False).head())
print("\nTop 5 Predicted values:")
print(dfr.sort_values("Predicted", ascending=False).head())

print("\nDisplaying 'Actual vs. Predicted' scatter plot...")
plt.figure(figsize=(10, 6))
plt.scatter(dfr['Actual'], dfr['Predicted'], alpha=0.5, label='Data Points')

min_val = min(dfr['Actual'].min(), dfr['Predicted'].min())
max_val = max(dfr['Actual'].max(), dfr['Predicted'].max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Fit (Actual = Predicted)')

plt.xlabel("Actual Closing Price")
plt.ylabel("Predicted Closing Price")
plt.title(f"{company_ticker}: Actual vs. Predicted Closing Prices")
plt.legend()
plt.grid(True)
plt.show()

score = regressor.score(x_test, y_test)
print(f"\n--- Model Performance ---")
print(f"R-squared score: {score:.4f}")
print(f"Mean Absolute Error (MAE): {metrics.mean_absolute_error(y_test, predicted):.4f}")
print(f"Root Mean Squared Error (RMSE): {np.sqrt(metrics.mean_squared_error(y_test, predicted)):.4f}")