# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Step 2: Load dataset
df = pd.read_csv("Iris.csv")

# Step 3: View data
print(df.head())

# Step 4: Prepare data
X = df.drop(["Species", "Id"], axis=1)   # input features
y = df["Species"]                        # output (flower type)

# Step 5: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 6: Create model
model = DecisionTreeClassifier()

# Step 7: Train model
model.fit(X_train, y_train)

# Step 8: Check accuracy
accuracy = model.score(X_test, y_test)

print("Accuracy:", accuracy)

