# R/03_lasso.R
# Report section: Section 4 — Model 1: Lasso Regression
# No log transformation — target contains negative values

library(glmnet)
library(Metrics)
library(dplyr)

df.training <- readRDS("data/processed/training.rds")
df.test     <- readRDS("data/processed/test.rds")

predictor_cols <- c("stint","tyre_life","air_temp","track_temp",
                    "fuel_load_proxy","compound_soft","compound_medium",
                    "throttle_pct","length_m","altitude_m",
                    "tyre_age_sq","compound_age_soft","compound_age_medium")

x_train <- as.matrix(df.training[, predictor_cols])
y_train <- df.training$lap_time_degradation
x_test  <- as.matrix(df.test[, predictor_cols])
y_test  <- df.test$lap_time_degradation

# Lasso path
lm.lasso <- glmnet(x = x_train, y = y_train, family = "gaussian", alpha = 1)
plot(lm.lasso, xvar = "lambda", label = TRUE)

# Cross-validated lambda selection
set.seed(101)
lm.lasso.cv <- cv.glmnet(x = x_train, y = y_train,
                          nfolds = 5, family = "gaussian", alpha = 1)
plot(lm.lasso.cv)

cat("lambda.min:", lm.lasso.cv$lambda.min, "\n")
cat("lambda.1se:", lm.lasso.cv$lambda.1se, "\n")

# Non-zero coefficients at lambda.1se
coefs_1se <- coef(lm.lasso.cv, s = "lambda.1se")
coef_df <- data.frame(
  predictor   = rownames(coefs_1se),
  coefficient = as.numeric(coefs_1se)
) %>%
  filter(coefficient != 0, predictor != "(Intercept)") %>%
  arrange(desc(abs(coefficient)))

cat("\nNon-zero coefficients at lambda.1se:\n")
print(coef_df)
cat("Predictors surviving regularisation:", nrow(coef_df), "of", length(predictor_cols), "\n")
cat("Predictors zeroed out:\n")
print(setdiff(predictor_cols, coef_df$predictor))

# Evaluation helpers
genError <- function(pred, actual)
  list(MAE  = signif(Metrics::mae(actual, pred), 4),
       RMSE = signif(Metrics::rmse(actual, pred), 4))

actionability <- function(rmse) {
  if (rmse < 0.5) "ACTIONABLE" else if (rmse < 1.0) "MARGINAL" else "NOT ACTIONABLE"
}

# Evaluate both lambdas on test set
pred.1se <- as.numeric(predict(lm.lasso.cv, newx = x_test, s = "lambda.1se"))
pred.min <- as.numeric(predict(lm.lasso.cv, newx = x_test, s = "lambda.min"))

e_1se <- genError(pred.1se, y_test)
e_min <- genError(pred.min, y_test)

cat("\nlambda.1se — MAE:", e_1se$MAE, "| RMSE:", e_1se$RMSE,
    "|", actionability(e_1se$RMSE), "\n")
cat("lambda.min  — MAE:", e_min$MAE, "| RMSE:", e_min$RMSE,
    "|", actionability(e_min$RMSE), "\n")

saveRDS(list(model    = lm.lasso.cv,
             pred_1se = pred.1se,
             pred_min = pred.min,
             coefs    = coef_df,
             e_1se    = e_1se,
             e_min    = e_min),
        "data/processed/lasso_results.rds")

cat("\nSaved data/processed/lasso_results.rds\n")
