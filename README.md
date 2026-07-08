# 🔑 Advanced Alphanumeric Password Generator

An interactive, resilient command-line utility built in Python that generates secure, randomized passwords. This project transitions basic conditional logic into a modular, production-ready script.

## 🚀 Key Features
* **Dynamic Character Pooling:** Dynamically scales the character pool using `string.ascii_letters` and `string.digits` to support infinite length requests without crashing.
* **Streamlined UI Pacing:** Leverages the `time` library to create intentional execution delays for an enhanced user experience.
* **Input Validation & Fail-Safes:** Includes robust `try-except` blocks and logical guards to prevent invalid integer crashes (`ValueError`).
* **Persistent Execution Loop:** Features an active control loop allowing users to continuously cycle credentials without script termination.

## 🛠️ Built With
* **Python 3**
* `random` (Sample selection)
* `string` (ASCII & Digit datasets)
* `time` (UX delays)

## 📦 How To Run
1. Clone the repository or download `generator.py`.
2. Run the script via your terminal:
   ```bash
   python generator.py
