# Report section: Section 4: Model 4: XGBoost (ensemble)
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

xgb_grid <- expand.grid(
  nrounds          = c(100, 200),
  max_depth        = c(3, 6),
  eta              = c(0.05, 0.1, 0.3),
  gamma            = 0,
  colsample_bytree = 1,
  min_child_weight = 1,
  subsample        = 1
)

cl <- makePSOCKcluster(detectCores() - 1)
registerDoParallel(cl)

model_xgb <- train(
  lap_time_degradation ~ .,
  data      = df.training[, c(predictor_cols, "lap_time_degradation")],
  method    = 'xgbTree',
  tuneGrid  = xgb_grid,
  trControl = control
)

stopCluster(cl)

print(model_xgb)
cat("Best params:\n")
print(model_xgb$bestTune)

pred.xgb <- predict(model_xgb, df.test[, predictor_cols])

genError <- function(pred, actual)
  list(MAE  = signif(Metrics::mae(actual, pred), 4),
       RMSE = signif(Metrics::rmse(actual, pred), 4))

actionability <- function(rmse) {
  if (rmse < 0.5) "ACTIONABLE" else if (rmse < 1.0) "MARGINAL" else "NOT ACTIONABLE"
}

e_xgb <- genError(pred.xgb, y_test)
cat("\nXGBoost — MAE:", e_xgb$MAE, "| RMSE:", e_xgb$RMSE,
    "|", actionability(e_xgb$RMSE), "\n")

vi_xgb <- varImp(model_xgb)$importance
vi_xgb$predictor <- rownames(vi_xgb)
vi_xgb <- vi_xgb[order(vi_xgb$Overall, decreasing = TRUE), ]
cat("\nVariable importance (XGBoost):\n")
print(vi_xgb)

p_vi_xgb <- ggplot(vi_xgb, aes(x = reorder(predictor, Overall), y = Overall)) +
  geom_col(fill = "#E63946") +
  coord_flip() +
  theme_minimal() +
  theme(panel.background  = element_rect(fill = "white"),
        plot.background   = element_rect(fill = "white")) +
  labs(title = "XGBoost — Variable Importance",
       x = "Predictor", y = "Importance")

ggsave("outputs/figures/viz7_xgb_variable_importance.png", p_vi_xgb,
       width = 8, height = 6, dpi = 150)
cat("Viz 7 saved: viz7_xgb_variable_importance.png\n")

saveRDS(list(model = model_xgb,
             pred  = pred.xgb,
             vi    = vi_xgb,
             e     = e_xgb),
        "data/processed/xgb_results.rds")

cat("Saved data/processed/xgb_results.rds\n")
