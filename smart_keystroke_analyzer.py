import os
import time
import joblib
import getpass
import numpy as np
import matplotlib.pyplot as plt
from pynput import keyboard
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_curve, auc
from cryptography.fernet import Fernet

# Paths
SAMPLES_DIR = "data"
MODEL_FILE = "sk_model.joblib"
KEY_FILE = "secret.key"

# Ensure folders exist
os.makedirs(SAMPLES_DIR, exist_ok=True)
os.makedirs("examples", exist_ok=True)

# Encryption helpers
def load_key(passphrase: str) -> bytes:
    return Fernet.generate_key()

def get_cipher():
    if not os.path.exists(KEY_FILE):
        key = Fernet.generate_key()
        with open(KEY_FILE, "wb") as f:
            f.write(key)
    else:
        with open(KEY_FILE, "rb") as f:
            key = f.read()
    return Fernet(key)

CIPHER = get_cipher()

def save_encrypted(filename, data: bytes):
    token = CIPHER.encrypt(data)
    with open(filename, "wb") as f:
        f.write(token)

def load_encrypted(filename):
    with open(filename, "rb") as f:
        token = f.read()
    return CIPHER.decrypt(token)

# Collect keystroke timings
def capture_sample(prompt="Type a fixed phrase: "):
    print(prompt)
    timings = []
    start_time = None

    def on_press(key):
        nonlocal start_time
        now = time.time()
        if start_time is not None:
            timings.append(now - start_time)
        start_time = now

    def on_release(key):
        if key == keyboard.Key.enter:
            return False

    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        listener.join()

    return np.array(timings)

# Enrollment
def enroll_user(user_id, n_samples=5):
    user_file = os.path.join(SAMPLES_DIR, f"{user_id}.bin")
    all_samples = []

    for i in range(n_samples):
        print(f"Sample {i+1}/{n_samples}")
        timings = capture_sample("Type your passphrase and press Enter:")
        all_samples.append(timings)

    arr = np.array(all_samples, dtype=object)
    save_encrypted(user_file, joblib.dumps(arr))
    print(f"Enrollment complete. Data saved for {user_id}.")

# Training
def train_model():
    X, y = [], []
    for fname in os.listdir(SAMPLES_DIR):
        if fname.endswith(".bin"):
            user_id = fname.split(".")[0]
            data = joblib.loads(load_encrypted(os.path.join(SAMPLES_DIR, fname)))
            for sample in data:
                X.append(np.pad(sample, (0, 20 - len(sample)))[:20])
                y.append(user_id)
    if not X:
        print("No enrollment data found.")
        return
    clf = KNeighborsClassifier(n_neighbors=3)
    clf.fit(X, y)
    joblib.dump(clf, MODEL_FILE)
    print("Model trained and saved.")

# Authentication
def authenticate():
    if not os.path.exists(MODEL_FILE):
        print("Train the model first.")
        return
    clf = joblib.load(MODEL_FILE)
    timings = capture_sample("Enter passphrase to authenticate:")
    feat = np.pad(timings, (0, 20 - len(timings)))[:20]
    pred = clf.predict([feat])[0]
    print(f"Predicted user: {pred}")

# Plot distributions
def plot_distributions():
    X, y = [], []
    for fname in os.listdir(SAMPLES_DIR):
        if fname.endswith(".bin"):
            user_id = fname.split(".")[0]
            data = joblib.loads(load_encrypted(os.path.join(SAMPLES_DIR, fname)))
            for sample in data:
                X.append(np.pad(sample, (0, 20 - len(sample)))[:20])
                y.append(user_id)
    if not X:
        print("No data for plotting.")
        return
    lengths = [len(x) for x in X]
    plt.hist(lengths, bins=10)
    plt.title("Keystroke Timing Lengths")
    plt.savefig("examples/distributions.png")
    plt.show()
    print("Plot saved to examples/distributions.png")

# ROC Curve (binary case demo)
def plot_roc(user1, user2):
    X, y = [], []
    for fname in os.listdir(SAMPLES_DIR):
        if fname.endswith(".bin"):
            user_id = fname.split(".")[0]
            data = joblib.loads(load_encrypted(os.path.join(SAMPLES_DIR, fname)))
            for sample in data:
                X.append(np.pad(sample, (0, 20 - len(sample)))[:20])
                y.append(1 if user_id == user1 else 0)
    if not X:
        print("No data for ROC.")
        return
    clf = KNeighborsClassifier(n_neighbors=3)
    clf.fit(X, y)
    scores = clf.predict_proba(X)[:, 1]
    fpr, tpr, _ = roc_curve(y, scores)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"ROC curve (AUC={roc_auc:.2f})")
    plt.legend()
    plt.savefig("examples/roc.png")
    plt.show()
    print("ROC saved to examples/roc.png")

# CLI Menu
def main():
    while True:
        print("\nSmart Keystroke Analyzer")
        print("1) Enroll User")
        print("2) Train Model")
        print("3) Authenticate")
        print("4) Plot Distributions")
        print("5) ROC Curve (demo)")
        print("0) Exit")
        choice = input("Select option: ")
        if choice == "1":
            uid = input("Enter user id: ")
            enroll_user(uid)
        elif choice == "2":
            train_model()
        elif choice == "3":
            authenticate()
        elif choice == "4":
            plot_distributions()
        elif choice == "5":
            u1 = input("Enter first user id: ")
            u2 = input("Enter second user id: ")
            plot_roc(u1, u2)
        elif choice == "0":
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()
