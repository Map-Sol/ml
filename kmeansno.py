import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import pandas as pd

#data = pd.DataFrame({
 #   'Loan_ID': ['LP001002', 'LP001003', 'LP001005', 'LP001006', 'LP001008'],
  #  'Gender': ['Male', 'Male', 'Male', 'Male', 'Male'],                 
   # 'Married': ['No', 'Yes', 'Yes', 'Yes', 'No'],
    #'ApplicantIncome': [5849, 4583, 3000, 2583, 6000],
    #'LoanAmount': [130.0, 128.0, 66.0, 120.0, 141.0],
    #'Loan_Status': ['Y', 'N', 'Y', 'Y', 'Y']
#})
#data['Gender'].map({'Male':0, 'Female':1})
#X=data[['Gender']].values
X = np.array([5849, 4583, 3000, 2583, 6000]).reshape(-1, 1)

kmeans = KMeans(n_clusters=2, random_state=42).fit(X)
print("Cluster Centers:\n", kmeans.cluster_centers_)
print("Labels:\n", kmeans.labels_)

plt.scatter(X[:,0], [0]*len(X), c=kmeans.labels_, label='datapoints', s=120)
plt.scatter(kmeans.cluster_centers_[:,0], [0]*len(kmeans.cluster_centers_), 
            marker='X', label='centroid', s=200)

plt.title('K-Means Clustering (k=2)')
plt.xlabel('Applicant Income')
plt.yticks([])   # removes y axis
plt.legend()
plt.grid(True)
plt.show()
