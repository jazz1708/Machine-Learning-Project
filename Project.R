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
# ==============================================================================
# PHASE 10:XGBoost
# ==============================================================================
library(xgboost)
library(pROC)
library(caret)
# Convert predictors into numerical matrices
x_train_matrix <- as.matrix(x_train)
x_test_matrix <- as.matrix(x_test)
storage.mode(x_train_matrix) <- "double"
storage.mode(x_test_matrix) <- "double"
# Convert churn labels into binary values
y_train_binary <- ifelse(y_train == "Yes", 1, 0)
# Create five cross-validation folds
set.seed(123)
folds <- createFolds(
  y_train,
  k = 5,
  list = TRUE
)
# Define tuning parameters
xgb_grid <- expand.grid(
  nrounds = c(100, 200),
  max_depth = c(3, 5),
  eta = c(0.05, 0.1)
)
# Store cross-validation results
xgb_cv_results <- data.frame()
# Test each parameter combination
for (i in 1:nrow(xgb_grid)) {
  
  fold_auc <- numeric(5)
  
  for (j in 1:5) {
    
    # Separate training and validation observations
    valid_index <- folds[[j]]
    train_index <- setdiff(seq_len(nrow(x_train_matrix)), valid_index)
    
    # Create XGBoost data objects
    dtrain <- xgb.DMatrix(
      data = x_train_matrix[train_index, , drop = FALSE],
      label = y_train_binary[train_index]
    )
    
    dvalid <- xgb.DMatrix(
      data = x_train_matrix[valid_index, , drop = FALSE],
      label = y_train_binary[valid_index]
    )
    
    # Set model parameters
    params <- list(
      objective = "binary:logistic",
      eval_metric = "auc",
      eta = xgb_grid$eta[i],
      max_depth = xgb_grid$max_depth[i],
      gamma = 0,
      colsample_bytree = 0.8,
      min_child_weight = 1,
      subsample = 0.8,
      nthread = 2
    )
    
    # Train the model
    fold_model <- xgb.train(
      params = params,
      data = dtrain,
      nrounds = xgb_grid$nrounds[i],
      verbose = 0
    )
# Predict validation probabilities
    fold_prob <- predict(fold_model, dvalid)
# Calculate validation ROC
    fold_roc <- roc(
      response = y_train[valid_index],
      predictor = fold_prob,
      levels = c("No", "Yes"),
      direction = "<",
      quiet = TRUE
    )
  
    fold_auc[j] <- as.numeric(auc(fold_roc))
  }
# Store average cross-validation ROC
  xgb_cv_results <- rbind(
    xgb_cv_results,
    data.frame(
      xgb_grid[i, ],
      Mean_ROC = mean(fold_auc)
    )
  )
}
# Display tuning results
print(xgb_cv_results)
# Select the best parameter combination
best_xgb <- xgb_cv_results[
  which.max(xgb_cv_results$Mean_ROC),
]
print(best_xgb)
# Train final XGBoost model using all training data
dtrain_full <- xgb.DMatrix(
  data = x_train_matrix,
  label = y_train_binary
)
best_params <- list(
  objective = "binary:logistic",
  eval_metric = "auc",
  eta = best_xgb$eta,
  max_depth = best_xgb$max_depth,
  gamma = 0,
  colsample_bytree = 0.8,
  min_child_weight = 1,
  subsample = 0.8,
  nthread = 2
)
set.seed(123)
xgb_model <- xgb.train(
  params = best_params,
  data = dtrain_full,
  nrounds = best_xgb$nrounds,
  verbose = 0
)
# Display and save the trained model
print(xgb_model)
saveRDS(
  xgb_model,
  "models/xgb_model.rds"
)
# Save cross-validation results
write.csv(
  xgb_cv_results,
  "results/xgb_cv_results.csv",
  row.names = FALSE
)
# ==============================================================================
# PHASE 11: DEEP LEARNING MODEL
# ==============================================================================
# Install keras3 if it is not already installed
if (!requireNamespace("keras3", quietly = TRUE)) {
  install.packages("keras3")
}
library(keras3)
# If TensorFlow is not installed, run this once:
# keras3::install_keras(backend = "tensorflow")
# Convert churn labels into binary values
y_train_nn <- ifelse(y_train == "Yes", 1, 0)
# Set random seed
set.seed(123)
# Create the neural network
nn_model <- keras_model_sequential() |>
  layer_dense(
    units = 64,
    activation = "relu",
    input_shape = ncol(x_train_scaled)
  ) |>
  layer_dropout(rate = 0.3) |>
  layer_dense(
    units = 32,
    activation = "relu"
  ) |>
  layer_dropout(rate = 0.2) |>
  layer_dense(
    units = 1,
    activation = "sigmoid"
  )
# Configure the model
nn_model |> compile(
  optimizer = optimizer_adam(learning_rate = 0.001),
  loss = "binary_crossentropy",
  metrics = c("accuracy")
)
# Stop training when validation performance stops improving
early_stop <- callback_early_stopping(
  monitor = "val_loss",
  patience = 10,
  restore_best_weights = TRUE
)
# Train the neural network
nn_history <- nn_model |> fit(
  x = x_train_scaled,
  y = y_train_nn,
  epochs = 100,
  batch_size = 32,
  validation_split = 0.2,
  callbacks = list(early_stop),
  verbose = 1
)
# Display training history
plot(nn_history)
plot(nn_history) +
  coord_cartesian(xlim = c(1, 28))
# Save the trained model
save_model(nn_model, "models/neural_network.keras")
# ==============================================================================
# PHASE 12: MODEL EVALUATION ON TEST DATA
# ==============================================================================
library(caret)
library(pROC)
# Generate churn probabilities from each model
glm_prob <- predict(
  glm_model, x_test_scaled, type = "prob"
)[, "Yes"]
rf_prob <- predict(
  rf_model, x_test, type = "prob"
)[, "Yes"]
dtest <- xgb.DMatrix(data = x_test_matrix)
xgb_prob <- predict(xgb_model, dtest)
nn_prob <- as.numeric(
  predict(nn_model, x_test_scaled, verbose = 0)
)
# Store all model probabilities
model_probabilities <- list(
  GLM = glm_prob,
  Random_Forest = rf_prob,
  XGBoost = xgb_prob,
  Neural_Network = nn_prob
)
# Convert probabilities into Yes/No predictions
# A probability of 0.5 or higher is classified as churn
model_predictions <- lapply(model_probabilities, function(prob) {
  factor(
    ifelse(prob >= 0.5, "Yes", "No"),
    levels = levels(y_test)
  )
})
# Calculate confusion matrices
confusion_matrices <- lapply(model_predictions, function(pred) {
  confusionMatrix(
    data = pred,
    reference = y_test,
    positive = "Yes"
  )
})
# Calculate ROC curves
roc_curves <- lapply(model_probabilities, function(prob) {
  roc(
    response = y_test,
    predictor = prob,
    levels = c("No", "Yes"),
    direction = "<",
    quiet = TRUE
  )
})
# Compare model performance
model_results <- data.frame(
  Model = names(model_probabilities),
  Accuracy = sapply(confusion_matrices, function(x)
    x$overall["Accuracy"]),
  Sensitivity = sapply(confusion_matrices, function(x)
    x$byClass["Sensitivity"]),
  Specificity = sapply(confusion_matrices, function(x)
    x$byClass["Specificity"]),
  Precision = sapply(confusion_matrices, function(x)
    x$byClass["Pos Pred Value"]),
  AUC = sapply(roc_curves, function(x)
    as.numeric(auc(x)))
)
# Calculate F1-score
model_results$F1_Score <- with(
  model_results,
  2 * Precision * Sensitivity /
    (Precision + Sensitivity)
)
print(model_results)
# Save comparison results
write.csv(
  model_results,
  "results/model_comparison.csv",
  row.names = FALSE
)
# ==============================================================================
# PHASE 13: ROC CURVE COMPARISON
# ==============================================================================
library(ggplot2)
library(pROC)
# Add AUC values to the model names
roc_names <- paste0(
  names(roc_curves),
  " (AUC = ",
  round(sapply(roc_curves, function(x)
    as.numeric(auc(x))), 3),
  ")"
)
names(roc_curves) <- roc_names
# Create ROC curve plot
roc_plot <- ggroc(
  roc_curves,
  legacy.axes = TRUE
) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed"
  ) +
  labs(
    title = "ROC Curve Comparison",
    x = "False Positive Rate",
    y = "True Positive Rate",
    colour = "Models"
  ) +
  theme_minimal()
print(roc_plot)
# Save ROC plot
ggsave(
  "plots/roc_curve_comparison.png",
  plot = roc_plot,
  width = 8,
  height = 6
)
# ==============================================================================
# PHASE 14: CONFUSION MATRIX COMPARISON
# ==============================================================================
library(ggplot2)
# Combine confusion matrices into one dataset
confusion_data <- do.call(
  rbind,
  lapply(names(confusion_matrices), function(model_name) {
    
    temp <- as.data.frame(
      confusion_matrices[[model_name]]$table
    )
    
    temp$Model <- model_name
    temp
  })
)
# Plot all four confusion matrices
confusion_plot <- ggplot(
  confusion_data,
  aes(x = Reference, y = Prediction, fill = Freq)
) +
  geom_tile(colour = "white") +
  geom_text(aes(label = Freq), size = 5) +
  facet_wrap(~ Model) +
  labs(
    title = "Confusion Matrices for All Models",
    x = "Actual Class",
    y = "Predicted Class",
    fill = "Count"
  ) +
  theme_minimal()
print(confusion_plot)
# Save confusion matrix plot
ggsave(
  "plots/confusion_matrices.png",
  plot = confusion_plot,
  width = 10,
  height = 7
)
# ==============================================================================
# PHASE 15: FEATURE IMPORTANCE
# ==============================================================================
library(ggplot2)
# Random Forest feature importance
rf_importance <- varImp(rf_model, scale = FALSE)
rf_importance_df <- data.frame(
  Feature = rownames(rf_importance$importance),
  Importance = rf_importance$importance$Overall
)
# Sort features by importance
rf_importance_df <- rf_importance_df[
  order(rf_importance_df$Importance, decreasing = TRUE),
]
# Display the top 15 features
rf_top15 <- head(rf_importance_df, 15)
# Plot Random Forest importance
rf_importance_plot <- ggplot(
  rf_top15,
  aes(
    x = reorder(Feature, Importance),
    y = Importance
  )
) +
  geom_col() +
  coord_flip() +
  labs(
    title = "Random Forest Feature Importance",
    x = "Features",
    y = "Importance"
  ) +
  theme_minimal()
print(rf_importance_plot)
# Save Random Forest results
write.csv(
  rf_importance_df,
  "results/random_forest_importance.csv",
  row.names = FALSE
)
ggsave(
  "plots/random_forest_importance.png",
  plot = rf_importance_plot,
  width = 8,
  height = 6
)
# XGBoost feature importance
xgb_importance <- xgb.importance(
  feature_names = colnames(x_train_matrix),
  model = xgb_model
)
print(xgb_importance)
# Save XGBoost importance
write.csv(
  xgb_importance,
  "results/xgboost_importance.csv",
  row.names = FALSE
)
# Plot XGBoost feature importance
png(
  "plots/xgboost_importance.png",
  width = 1000,
  height = 700
)
xgb.plot.importance(
  importance_matrix = xgb_importance,
  top_n = 15
)
dev.off()
# ==============================================================================
# PHASE 16: FINAL MODEL COMPARISON
# ==============================================================================
library(ggplot2)
# Prepare results for plotting
performance_data <- rbind(
  data.frame(
    Model = model_results$Model,
    Metric = "Accuracy",
    Score = model_results$Accuracy
  ),
  data.frame(
    Model = model_results$Model,
    Metric = "AUC",
    Score = model_results$AUC
  )
)
# Create comparison chart
performance_plot <- ggplot(
  performance_data,
  aes(x = Model, y = Score, fill = Metric)
) +
  geom_col(position = "dodge") +
  labs(
    title = "Classification Model Performance Comparison",
    x = "Models",
    y = "Score",
    fill = "Metric"
  ) +
  coord_cartesian(ylim = c(0, 1)) +
  theme_minimal()
print(performance_plot)
# Save final comparison chart
ggsave(
  "plots/final_model_comparison.png",
  plot = performance_plot,
  width = 9,
  height = 6
)
# Save all final evaluation results
saveRDS(
  list(
    model_results = model_results,
    confusion_matrices = confusion_matrices,
    roc_curves = roc_curves,
    model_probabilities = model_probabilities,
    model_predictions = model_predictions
  ),
  "results/final_model_evaluation.rds"
)
print("Final model evaluation completed successfully.")
