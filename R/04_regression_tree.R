# Report section: Section 4: Model 2: Regression Tree
# No log transformation — target contains negative values

library(rpart)
library(rpart.plot)
library(Metrics)

df.training <- readRDS("data/processed/training.rds")
df.test     <- readRDS("data/processed/test.rds")

predictor_cols <- c("stint","tyre_life","air_temp","track_temp",
                    "fuel_load_proxy","compound_soft","compound_medium",
                    "throttle_pct","length_m","altitude_m",
                    "tyre_age_sq","compound_age_soft","compound_age_medium")

y_test <- df.test$lap_time_degradation

set.seed(999)
rt.all <- rpart(lap_time_degradation ~ .,
                data = df.training[, c(predictor_cols, "lap_time_degradation")],
                cp = 0.001)

plotcp(rt.all, upper = "splits")

cp.min.fct <- function(rt) {
  tbl <- as.data.frame(rt$cptable)
  tbl$CP[which.min(tbl$xerror)]
}
cp.min    <- cp.min.fct(rt.all)
rt.pruned <- prune(rt.all, cp = cp.min)

cat("Optimal cp:", cp.min, "\n")
cat("Tree splits:", rt.pruned$cptable[nrow(rt.pruned$cptable), "nsplit"], "\n")

rpart.plot(rt.pruned, type = 1, extra = 1,
           main = "Regression Tree — Lap Time Degradation")

cat("\nVariable importance (top 5):\n")
print(sort(rt.pruned$variable.importance, decreasing = TRUE)[1:5])

pred.rt <- predict(rt.pruned, df.test[, predictor_cols])

genError <- function(pred, actual)
  list(MAE  = signif(Metrics::mae(actual, pred), 4),
       RMSE = signif(Metrics::rmse(actual, pred), 4))

actionability <- function(rmse) {
  if (rmse < 0.5) "ACTIONABLE" else if (rmse < 1.0) "MARGINAL" else "NOT ACTIONABLE"
}

e_rt <- genError(pred.rt, y_test)
cat("\nRegression Tree — MAE:", e_rt$MAE, "| RMSE:", e_rt$RMSE,
    "|", actionability(e_rt$RMSE), "\n")

saveRDS(list(model = rt.pruned,
             pred  = pred.rt,
             e     = e_rt),
        "data/processed/rt_results.rds")

cat("Saved data/processed/rt_results.rds\n")
