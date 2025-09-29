import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import matplotlib
from sklearn.model_selection import train_test_split
matplotlib.use('TkAgg')

#read csv
df = pd.read_csv('data1.csv', encoding='ISO-8859-1')
df = df.dropna(subset=['CustomerID'])
df = df.drop_duplicates()

# TotalSales
df['TotalSales'] = df['Quantity'] * df['UnitPrice']

#sum of sale for each country
country_sales = df.groupby('Country')['TotalSales'].sum().sort_values(ascending=False)

# top ten coutries
top10 = country_sales.head(10)

#  Pie Chart
plt.figure(figsize=(8,8))
plt.pie(top10, labels=top10.index, autopct='%1.1f%%', startangle=140)
plt.title("Top 10 Countries by Sales")
plt.show()

# avg price foreach product
avg_price = df.groupby('StockCode')['UnitPrice'].transform('mean')

# create discounted column
df['Discounted'] = (df['UnitPrice'] < 0.9 * avg_price).astype(int)

#for ML
X = df[['Quantity', 'UnitPrice']]
y = df['Discounted']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X, y)
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

#  new sample
new_order = np.array([[5, 8.5]])
prediction = model.predict(new_order)

if prediction[0] == 1:
    print("this is with discount ✅")
else:
    print("this is not with discount ❌")