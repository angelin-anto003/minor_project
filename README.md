# Smart ML Studio
**An Automated Machine Learning Application**
Smart ML Studio is an end-to-end machine learning application built with Python, utilizing **Streamlit** for the user interface and **PyCaret** for a streamlined machine learning workflow. This application empowers users to manage the complete lifecycle of a classification task, from data exploration to model deployment, all through an intuitive web interface.

---
## Table of Contents

* [Features](#features)
* [Technology Stack](#technology-stack)
* [Installation](#installation)
* [Usage](#usage)
* [Project Structure](#project-structure)
---
## Features
* **Data Upload:** Securely upload a CSV file and interactively select the target variable for your predictive model.
* **Data Exploration:** Gain comprehensive insights into your dataset with automated summary statistics, missing value analysis, correlation matrices, and distribution plots.
* **Automated Training:** Leverage AutoML to efficiently train, tune, and compare multiple state-of-the-art machine learning models. The application automatically identifies the top-performing model based on F1-score or accuracy.
* **Evaluation Dashboard:** Access a detailed performance dashboard that includes a confusion matrix, classification report, and feature importance plots for the selected best model.
* **Prediction Interface:** Make new predictions by either uploading a batch CSV file or manually entering individual data points.
* **Download Options:** Facilitate model operationalization by downloading the cleaned dataset, the finalized trained model (`.pkl`), and a CSV file of the predictions.
---
## Technology Stack

This application is built on the following core frameworks:

* **Streamlit:** The leading open-source framework for building and deploying beautiful, data-driven web applications in Python with minimal code.
* **PyCaret:** A low-code machine learning library that automates the machine learning workflow, from data preparation to model deployment. It simplifies complex tasks and accelerates experimentation.
---
## Installation
To set up and run the application, you need to have Python installed on your system. Using a virtual environment is highly recommended to manage project dependencies.
1. Clone this repository or save the `app.py` file to your local machine.
2. Install the necessary libraries using pip:
   ```bash
   pip install streamlit pandas numpy matplotlib seaborn pycaret
  ```
---
## Usage
1. Navigate to the directory containing the `app.py` file.
2. Run the application from your terminal:

   ```bash
   streamlit run app.py
   ```
3. The Smart ML Studio web application will automatically open in a new browser tab.
## Project Structure
This project is intentionally designed as a single-file application for maximum simplicity and portability.
```
Smart-ML-Studio/
├── app.py   # Main application file (UI + backend)
```

All frontend logic (Streamlit UI) and backend functionality (data processing, model training, and evaluation) are self-contained within the `app.py` file.
