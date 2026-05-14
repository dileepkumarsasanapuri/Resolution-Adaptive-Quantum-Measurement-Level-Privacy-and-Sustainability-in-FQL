import matplotlib.pyplot as plt

def plot_tradeoff(leakage, accuracy, label):
    plt.scatter(leakage, accuracy, label=label)

def finalize_plot():
    plt.xlabel("Privacy Leakage (Variance)")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Privacy–Utility Tradeoff")
    plt.show()
