# from sklearn.datasets import load_iris
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier, plot_tree
# from sklearn.metrics import accuracy_score
# import matplotlib.pyplot as plt

# iris = load_iris()
# X, y = iris.data, iris.target

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# model = DecisionTreeClassifier(criterion='entropy', max_depth=3)
# model.fit(X_train, y_train)

# y_pred = model.predict(X_test)
# print("Accuracy:", accuracy_score(y_test, y_pred))
# plot_tree(model)
# plt.show()


import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

df = pd.DataFrame({
    'Preg':[6,1,8,1,0],
    'BP':[148,85,183,89,137],
    'Insulin':[35,29,23,94,35],
    'BMI':[33.6,26.6,28.1,28.1,43.1],
    'Pedigree':[0.627,0.351,0.672,0.167,2.288],
    'Skin':[50,31,32,21,33],
    'Label':[1,0,1,0,1]
})

X = df.drop('Label', axis=1)
y = df['Label']

def calc_entropy(y):
    values, counts = np.unique(y, return_counts=True)
    entropy = 0
    for i in range(len(values)):
        p = counts[i] / np.sum(counts)
        entropy -= p * math.log2(p)
    return entropy

def calc_gini(y):
    values, counts = np.unique(y, return_counts=True)
    total = np.sum(counts)
    probs = counts / total
    return 1 - np.sum(probs ** 2)

def calc_info_gain(data, feature, target='Label'):
    total_entropy = calc_entropy(data[target])
    vals, counts = np.unique(data[feature], return_counts=True)
    weighted_entropy = 0
    for i in range(len(vals)):
        subset = data[data[feature] == vals[i]]
        weighted_entropy += (counts[i] / np.sum(counts)) * calc_entropy(subset[target])
    return total_entropy - weighted_entropy

def calc_gini_gain(data, feature, target='Label'):
    total_gini = calc_gini(data[target])
    vals, counts = np.unique(data[feature], return_counts=True)
    weighted_gini = 0
    for i in range(len(vals)):
        subset = data[data[feature] == vals[i]]
        weighted_gini += (counts[i] / np.sum(counts)) * calc_gini(subset[target])
    return total_gini - weighted_gini

print("Entropy of dataset:", round(calc_entropy(y), 3))
print("Gini of dataset:", round(calc_gini(y), 3))

print("\nInformation Gain for each feature:")
for col in X.columns:
    print(f"{col}: {round(calc_info_gain(df, col), 3)}")

print("\nGini Gain for each feature:")
for col in X.columns:
    print(f"{col}: {round(calc_gini_gain(df, col), 3)}")

model = DecisionTreeClassifier(criterion='entropy', random_state=0)
model.fit(X, y)

plt.figure(figsize=(12,8))
plot_tree(model,
          feature_names=X.columns,
          class_names=['No','Yes'],
          filled=True,
          rounded=True)
plt.title("Decision Tree using ID3 Algorithm (Entropy)")
plt.show()

# import pandas as pd
# import matplotlib.pyplot as plt
# from sklearn.tree import DecisionTreeClassifier, plot_tree

# # Step 1: Create the dataset
# df = pd.DataFrame({
#     'Preg':[6,1,8,1,0],
#     'BP':[148,85,183,89,137],
#     'Insulin':[35,29,23,94,35],
#     'BMI':[33.6,26.6,28.1,28.1,43.1],
#     'Pedigree':[0.627,0.351,0.672,0.167,2.288],
#     'Age':[50,31,32,21,33],
#     'Label':[1,0,1,0,1]
# })

# # Step 2: Split data into features and target
# X = df.drop('Label', axis=1)
# y = df['Label']

# # Step 3: Train a Decision Tree (ID3-like using entropy)
# model = DecisionTreeClassifier(criterion='gini', random_state=0)
# model.fit(X, y)

# # Step 4: Plot the Decision Tree
# plt.figure(figsize=(12,8))
# plot_tree(
#     model, 
#     feature_names=X.columns,
#     class_names=['No', 'Yes'], 
#     filled=True, 
#     rounded=True,
#     fontsize=10
# )
# plt.title("Decision Tree (ID3 Algorithm - Entropy)", fontsize=14)
# plt.show()

