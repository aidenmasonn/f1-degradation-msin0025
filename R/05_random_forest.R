# R/05_random_forest.R
# Report section: Section 4 — Model 3: Random Forest (ensemble)
# No log transformation — target contains negative values

library(caret)
library(doParallel)
library(Metrics)
library(ggplot2)

df.training <- readRDS("data/processed/training.rds")
df.test     <- readRDS("data/processed/test.rds")

predictor_cols <- c("stint","tyre_life","air_temp","track_temp",
                    "fuel_load_proxy","compound_soft","compound_medium",
                    "throttle_pct","length_m","altitude_m",
                    "tyre_age_sq","compound_age_soft","compound_age_medium")

y_test <- df.test$lap_time_degradation

set.seed(201)
control <- trainControl(method = 'repeatedcv', number = 10, repeats = 3)

p <- length(predictor_cols)
tune_grid <- expand.grid(.mtry = c(floor(sqrt(p)), 4, 6, 9, p))

cl <- makePSOCKcluster(detectCores() - 1)
registerDoParallel(cl)

model_rf <- train(
  lap_time_degradation ~ .,
  data      = df.training[, c(predictor_cols, "lap_time_degradation")],
  method    = 'rf',
  tuneGrid  = tune_grid,
  trControl = control,
  ntree     = 300
)

stopCluster(cl)

print(model_rf)
cat("Best mtry:", model_rf$bestTune$mtry, "\n")

pred.rf <- predict(model_rf, df.test[, predictor_cols])

genError <- function(pred, actual)
  list(MAE  = signif(Metrics::mae(actual, pred), 4),
       RMSE = signif(Metrics::rmse(actual, pred), 4))

actionability <- function(rmse) {
  if (rmse < 0.5) "ACTIONABLE" else if (rmse < 1.0) "MARGINAL" else "NOT ACTIONABLE"
}

e_rf <- genError(pred.rf, y_test)
cat("\nRandom Forest — MAE:", e_rf$MAE, "| RMSE:", e_rf$RMSE,
    "|", actionability(e_rf$RMSE), "\n")

vi <- varImp(model_rf)$importance
vi$predictor <- rownames(vi)
vi <- vi[order(vi$Overall, decreasing = TRUE), ]
cat("\nVariable importance (RF):\n")
print(vi)

p_vi <- ggplot(vi, aes(x = reorder(predictor, Overall), y = Overall)) +
  geom_col(fill = "#457B9D") +
  coord_flip() +
  theme_minimal() +
  theme(panel.background  = element_rect(fill = "white"),
        plot.background   = element_rect(fill = "white")) +
  labs(title = "Random Forest — Variable Importance",
       x = "Predictor", y = "Importance (Mean Decrease in Node Impurity)")

ggsave("outputs/figures/viz6_rf_variable_importance.png", p_vi,
       width = 8, height = 6, dpi = 150)
cat("Viz 6 saved: viz6_rf_variable_importance.png\n")

saveRDS(list(model = model_rf,
             pred  = pred.rf,
             vi    = vi,
             e     = e_rf),
        "data/processed/rf_results.rds")

cat("Saved data/processed/rf_results.rds\n")
