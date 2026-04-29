
# Stock Prediction GRU (Mini Project 2 CS5990)

## Setup Instructions
Download the Kaggle Dataset "Huge Stock Market Dataset" By Boris Marjanovic:
https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs

### Prerequisites
- Conda environment manager installed (miniconda also works)
- Python 3.10.19+
- Jupiter Notebook (VS Code Extension is preferred)
- Kaggle Dataset

### Before Running the Code

**Important:** You must run the setup.sh script before executing any code in the Jupyter notebooks. Visual Studio Code is highly recommended, as I developed the model using the tool. You may run into unseen issues when using other IDE tools.

1. **Run the setup script:**
    ```bash
    bash setup.sh
    ```
    This script will install all required dependencies and configure your environment.

2. **Create/Activate Conda environment:**
    The setup script will create a conda environment. You only need to activate it with:
    ```bash
    conda activate stock_prediction
    ```

3. **Run Jupyter notebooks:**
    Once the setup is complete, you can run the `.ipynb` files in Jupyter.

### Troubleshooting
If you encounter issues, ensure:
- Conda is properly installed
- You have run `setup.sh` from the project root
- Your conda environment is activated before running notebooks
- Please refer to the setup.sh if there is any unseen bugs, and please adjust the dependencies to match with your system.
