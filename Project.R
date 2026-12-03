#Machine_Learning_Project
# ==============================================================================
# PHASE 1: PROJECT SETUP AND DATA LOADING
# Machine Learning Project - Telco Customer Churn
# Author: Jasamrit Kaur
# Dataset: Kaggle - Telco Customer Churn
# ==============================================================================
# ------------------------------------------------------------------------------
# 1. INSTALL AND LOAD REQUIRED PACKAGES
# ------------------------------------------------------------------------------
required_packages <- c(
  "tidyverse",
  "caret",
  "pROC",
  "randomForest",
  "xgboost",
  "nnet",
  "corrplot",
  "gridExtra"
)
# Identify packages that are not already installed
new_packages <- required_packages[
  !(required_packages %in% installed.packages()[, "Package"])
]
# Install missing packages
if (length(new_packages) > 0) {
  install.packages(new_packages)
}
# Load packages needed in this phase
library(tidyverse)
# ------------------------------------------------------------------------------
# 2. CREATE PROJECT FOLDERS
# ------------------------------------------------------------------------------

dir.create("data", showWarnings = FALSE)
dir.create("plots", showWarnings = FALSE)
dir.create("models", showWarnings = FALSE)
dir.create("results", showWarnings = FALSE)

cat("Project folders created successfully!\n")
# ------------------------------------------------------------------------------
# 3. LOAD THE DATASET
# ------------------------------------------------------------------------------
file.choose()
selected_file <- file.choose()

file.copy(
  selected_file,
  "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
  overwrite = TRUE
)
list.files("data")
file.exists("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
library(tidyverse)
churn_raw <- read_csv(
  "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
  col_types = cols(TotalCharges = col_character()),
  show_col_types = FALSE
)
dim(churn_raw)
