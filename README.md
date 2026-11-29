# Census Income Classification with PyTorch

This project builds a binary classification model with PyTorch to predict whether a person earns more than $50,000 per year.

## Project structure

```text
census-income-classification/
├── income.csv
├── notebooks/
│   └── census_income_workshop.ipynb
├── requirements.txt
└── README.md
```

## Dataset

The project uses the supplied `income.csv` file containing 30,000 records and 10 columns. The notebook uses the `label` column as the target (`0` = income at or below $50K, `1` = income above $50K).

The dataset is based on the Census/Adult Income prediction task. Background dataset reference:
https://archive.ics.uci.edu/dataset/2/adult

Keep `income.csv` in the repository root, next to this README, so the notebook can load it using `../income.csv` from the `notebooks/` folder.

## Model and workflow

- Categorical features: `sex`, `education`, `marital-status`, `workclass`, `occupation`
- Continuous features: `age`, `education-num`, `hours-per-week`
- Target: `label`
- Tensor conversion for categorical, continuous, and target arrays
- Reproducible random split: 25,000 training rows and 5,000 testing rows
- Categorical embeddings and batch normalization for continuous features
- One hidden layer with 50 neurons and dropout probability 0.4
- `CrossEntropyLoss` and Adam optimizer (`lr=0.001`)
- Training for 300 epochs
- Test loss and accuracy evaluation
- Bonus function to predict income for one new individual

## Setup

Python 3.9 or newer is recommended.

1. Clone this repository:

   ```bash
   git clone <your-github-repository-url>
   cd census-income-classification
   ```

2. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv .venv
   ```

   Windows:

   ```bash
   .venv\Scripts\activate
   ```

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open `notebooks/census_income_workshop.ipynb` and run all cells from top to bottom.

The notebook prints the training loss during training, followed by the final test loss and test accuracy. Actual metrics are generated when the notebook is run in your environment.

## GitHub submission

Make sure the repository contains all four items shown in the project structure, including `income.csv`. Push the files to GitHub and submit the public repository URL in the Moodle LMS workshop submission box.
