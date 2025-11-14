# import numpy as np
# import matplotlib.pyplot as plt

# np.random.seed(42)
# true_mean = 50
# true_std = 10

# sample_sizes = np.arange(10, 1001, 10)
# sample_means = []

# for n in sample_sizes:
#     sample = np.random.normal(true_mean, true_std, n)
#     sample_means.append(np.mean(sample))

# plt.plot(sample_sizes, sample_means, label='Sample Mean')
# plt.axhline(y=true_mean, color='r', linestyle='--', label='True Mean')
# plt.xlabel('Sample Size (n)')
# plt.ylabel('Estimator Value')
# plt.title('Consistency of Sample Mean Estimator')
# plt.legend()
# plt.show()
data = [
 ['Sunny','Warm','Normal','Strong','Warm','Same','Yes'],
 ['Sunny','Warm','High','Strong','Warm','Same','Yes'],
 ['Rainy','Cold','High','Strong','Warm','Change','No'],
 ['Sunny','Warm','High','Strong','Cool','Change','Yes']
]
h = ['Sunny','Warm','?','Strong','?','?']

for i,x in enumerate(data):
    print(f"Example {i+1}: {all(a=='?' or a==b for a,b in zip(h,x[:-1]))}")