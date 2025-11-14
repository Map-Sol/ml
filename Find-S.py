
import numpy as np


data = np.array([
    ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same', 'Yes'],
    ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change', 'No'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Cool', 'Change', 'Yes']
])


X = data[:, :-1]
y = data[:, -1]


hypothesis = np.array(['0'] * X.shape[1])


for i, example in enumerate(X):
    if y[i] == 'Yes': 
        if np.array_equal(hypothesis, np.array(['0'] * X.shape[1])):
            hypothesis = example.copy()
        else:
            for j in range(len(hypothesis)):
                if hypothesis[j] != example[j]:
                    hypothesis[j] = '?'

print("Final Hypothesis:", hypothesis)