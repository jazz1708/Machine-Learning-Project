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
# ==============================================================================
# 4. DATA CLEANING
# ==============================================================================
# Convert blank TotalCharges values into missing values
churn_clean <- churn_raw %>%
  mutate(
    TotalCharges = na_if(trimws(TotalCharges), "")
  )
# Convert TotalCharges into numeric
churn_clean <- churn_clean %>%
  mutate(
    TotalCharges = as.numeric(TotalCharges)
  )
# Check missing values
colSums(is.na(churn_clean))
# Count missing TotalCharges observations
missing_before <- sum(is.na(churn_clean$TotalCharges))
cat("Missing TotalCharges values:", missing_before, "\n")
# Remove observations with missing TotalCharges
churn_clean <- churn_clean %>%
  drop_na(TotalCharges)
# Remove customerID because it is only an identifier
churn_clean <- churn_clean %>%
  select(-customerID)
# Convert Churn into a factor
# Yes is the first level because it is our positive class
churn_clean <- churn_clean %>%
  mutate(
    Churn = factor(Churn, levels = c("Yes", "No"))
  )
# Convert remaining character predictors into factors
churn_clean <- churn_clean %>%
  mutate(
    across(where(is.character), as.factor)
  )
# Check the cleaned dataset
dim(churn_clean)
str(churn_clean)
# Check remaining missing values
colSums(is.na(churn_clean))
# Display the final number of observations
cat("Final observations:", nrow(churn_clean), "\n")
cat("Final predictors:", ncol(churn_clean) - 1, "\n")
# ==============================================================================
# 5.EXPLORATORY DATA ANALYSIS
# ==============================================================================
# 1. Churn distribution
plot1 <- ggplot(churn_clean, aes(x = Churn, fill = Churn)) +
  geom_bar() +
  labs(
    title = "Distribution of Customer Churn",
    x = "Customer Churn",
    y = "Number of Customers"
  ) +
  theme_minimal() +
  theme(legend.position = "none")
print(plot1)
ggsave(
  "plots/churn_distribution.png",
  plot = plot1,
  width = 7,
  height = 5
)
# 2. Churn by contract type
plot2 <- ggplot(churn_clean, aes(x = Contract, fill = Churn)) +
  geom_bar(position = "fill") +
  labs(
    title = "Customer Churn by Contract Type",
    x = "Contract Type",
    y = "Proportion"
  ) +
  theme_minimal()
print(plot2)
ggsave(
  "plots/churn_by_contract.png",
  plot = plot2,
  width = 7,
  height = 5
)
# 3. Monthly charges by churn
plot3 <- ggplot(churn_clean, aes(x = Churn, y = MonthlyCharges, fill = Churn)) +
  geom_boxplot() +
  labs(
    title = "Monthly Charges by Customer Churn",
    x = "Customer Churn",
    y = "Monthly Charges"
  ) +
  theme_minimal() +
  theme(legend.position = "none")
print(plot3)
ggsave(
  "plots/monthly_charges_by_churn.png",
  plot = plot3,
  width = 7,
  height = 5
)
# 4. Customer tenure by churn
plot4 <- ggplot(churn_clean, aes(x = Churn, y = tenure, fill = Churn)) +
  geom_boxplot() +
  labs(
    title = "Customer Tenure by Churn",
    x = "Customer Churn",
    y = "Tenure in Months"
  ) +
  theme_minimal() +
  theme(legend.position = "none")
print(plot4)
ggsave(
  "plots/tenure_by_churn.png",
  plot = plot4,
  width = 7,
  height = 5
)
# 5. Churn by internet service
plot5 <- ggplot(churn_clean, aes(x = InternetService, fill = Churn)) +
  geom_bar(position = "fill") +
  labs(
    title = "Customer Churn by Internet Service",
    x = "Internet Service",
    y = "Proportion"
  ) +
  theme_minimal()
print(plot5)
ggsave(
  "plots/churn_by_internet_service.png",
  plot = plot5,
  width = 7,
  height = 5
)
# 6. Churn percentage
churn_percentage <- churn_clean %>%
  count(Churn) %>%
  mutate(
    Percentage = round(n / sum(n) * 100, 2)
  )
print(churn_percentage)
cat("Exploratory data analysis completed!\n")
# ==============================================================================
# PHASE 6: TRAINING AND TESTING DATA SPLIT
# ==============================================================================
library(caret)
set.seed(123)
# Split the data while maintaining the churn proportions
train_index <- createDataPartition(
  churn_clean$Churn,
  p = 0.80,
  list = FALSE
)
# Create training and testing datasets
train_data <- churn_clean[train_index, ]
test_data <- churn_clean[-train_index, ]
# Separate predictors and target variable
x_train_raw <- train_data %>% select(-Churn)
x_test_raw <- test_data %>% select(-Churn)
y_train <- train_data$Churn
y_test <- test_data$Churn
# Check dataset sizes and churn distribution
dim(train_data)
dim(test_data)
prop.table(table(y_train))
prop.table(table(y_test))
# ==============================================================================
# PHASE 7: DATA PREPROCESSING
# ==============================================================================
# Convert categorical variables into dummy variables
dummy_model <- dummyVars(
  ~ .,
  data = x_train_raw,
  fullRank = TRUE
)
x_train <- predict(dummy_model, newdata = x_train_raw)
x_test <- predict(dummy_model, newdata = x_test_raw)
# Remove predictors with near-zero variance
nzv <- nearZeroVar(x_train)
if (length(nzv) > 0) {
  x_train <- x_train[, -nzv, drop = FALSE]
  x_test <- x_test[, -nzv, drop = FALSE]
}
# Standardise predictors using training data
scaler <- preProcess(
  x_train,
  method = c("center", "scale")
)
x_train_scaled <- predict(scaler, x_train)
x_test_scaled <- predict(scaler, x_test)
# Check the processed datasets
dim(x_train)
dim(x_test)
summary(x_train_scaled[, 1:min(5, ncol(x_train_scaled))])
# ==============================================================================
# PHASE 8: LOGISTIC REGRESSION MODEL
# ==============================================================================
# Set up five-fold cross-validation
control <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)
set.seed(123)
# Train the logistic regression model
glm_model <- train(
  x = x_train_scaled,
  y = y_train,
  method = "glm",
  family = binomial(),
  metric = "ROC",
  trControl = control
)
# Display model results
print(glm_model)
# Save the trained model
saveRDS(glm_model, "models/glm_model.rds")
# ==============================================================================
# PHASE 9: RANDOM FOREST MODEL
# ==============================================================================
set.seed(123)
# Train the Random Forest model
rf_model <- train(
  x = x_train,
  y = y_train,
  method = "rf",
  metric = "ROC",
  trControl = control,
  tuneLength = 3,
  ntree = 500
)
# Display model results
print(rf_model)
#Save the trained model
saveRDS(rf_model, "models/rf_model.rds")
