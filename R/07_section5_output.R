# Report section: Section 5: Conclusions and Recommendations
# Refits best model (RF) to full data, produces scenario table and viz

library(caret)
library(doParallel)
library(dplyr)
library(ggplot2)

df.training <- readRDS("data/processed/training.rds")
df.test     <- readRDS("data/processed/test.rds")
rf_results  <- readRDS("data/processed/rf_results.rds")

predictor_cols <- c("stint","tyre_life","air_temp","track_temp",
                    "fuel_load_proxy","compound_soft","compound_medium",
                    "throttle_pct","length_m","altitude_m",
                    "tyre_age_sq","compound_age_soft","compound_age_medium")

# Step 1: Refit RF to full dataset

df.full <- rbind(df.training, df.test)
cat("Full dataset rows:", nrow(df.full), "\n")

set.seed(201)
control <- trainControl(method = 'repeatedcv', number = 10, repeats = 3)

cl <- makePSOCKcluster(detectCores() - 1)
registerDoParallel(cl)

final_model <- train(
  lap_time_degradation ~ .,
  data      = df.full[, c(predictor_cols, "lap_time_degradation")],
  method    = 'rf',
  tuneGrid  = expand.grid(.mtry = 3),
  trControl = control,
  ntree     = 300
)

stopCluster(cl)
cat("Final model fitted on", nrow(df.full), "observations\n")
saveRDS(final_model, "data/processed/final_rf_model.rds")

# Step 2: Get Silverstone circuit features from external CSVs 

throttle <- read.csv("data/external/circuit_throttle_pct.csv") %>%
  group_by(circuit_short_name) %>%
  summarise(throttle_pct = mean(throttle_pct, na.rm = TRUE), .groups = "drop")

characteristics <- read.csv("data/external/circuit_characteristics.csv")

cat("Throttle candidates:\n")
print(throttle[grepl("ilver|Silver", throttle$circuit_short_name, ignore.case = TRUE), ])
cat("Characteristics candidates:\n")
print(characteristics[grepl("ilver|Silver", characteristics$circuit_name, ignore.case = TRUE), ])

# Read values programmatically from the CSVs
silverstone_throttle <- throttle$throttle_pct[grepl("Silverstone", throttle$circuit_short_name, ignore.case = TRUE)][1]
sil_row              <- characteristics[grepl("Silverstone", characteristics$circuit_name, ignore.case = TRUE), ][1, ]
silverstone_length   <- sil_row$length_m
silverstone_altitude <- sil_row$altitude_m

cat("Using: throttle_pct =", silverstone_throttle,
    "| length_m =", silverstone_length,
    "| altitude_m =", silverstone_altitude, "\n")

# Step 3: Build scenario grid

scenarios <- expand.grid(
  tyre_life      = c(5, 10, 15, 20, 25, 30),
  compound_label = c("SOFT", "MEDIUM", "HARD")
) %>%
  mutate(
    compound_soft       = as.integer(compound_label == "SOFT"),
    compound_medium     = as.integer(compound_label == "MEDIUM"),
    track_temp          = 35,
    air_temp            = 28,
    stint               = 1,
    fuel_load_proxy     = 60,
    throttle_pct        = silverstone_throttle,
    length_m            = silverstone_length,
    altitude_m          = silverstone_altitude,
    tyre_age_sq         = tyre_life^2,
    compound_age_soft   = tyre_life * compound_soft,
    compound_age_medium = tyre_life * compound_medium
  )

pred_scenarios <- predict(final_model, scenarios[, predictor_cols])
scenarios$predicted_degradation <- round(pred_scenarios, 3)

scenario_table <- scenarios %>%
  select(tyre_life, compound_label, predicted_degradation) %>%
  tidyr::pivot_wider(names_from  = compound_label,
                     values_from = predicted_degradation)

cat("\nScenario table — Silverstone (track_temp=35°C, air_temp=28°C, stint 1):\n")
cat("Predicted lap_time_degradation (seconds vs first flying lap)\n\n")
print(scenario_table)

# Step 4: Plot predicted degradation curves 

p_scenario <- ggplot(scenarios,
                     aes(x      = tyre_life,
                         y      = predicted_degradation,
                         colour = compound_label,
                         group  = compound_label)) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 2) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
  scale_colour_manual(values = c("SOFT"   = "#E63946",
                                  "MEDIUM" = "#F4A261",
                                  "HARD"   = "#457B9D")) +
  scale_x_continuous(breaks = c(5, 10, 15, 20, 25, 30)) +
  theme_minimal() +
  theme(panel.background = element_rect(fill = "white"),
        plot.background  = element_rect(fill = "white")) +
  labs(title    = "Predicted Lap Time Degradation at Silverstone",
       subtitle = "Track temp 35°C, Air temp 28°C, Stint 1, Fuel load 60%",
       x        = "Tyre Age (laps)",
       y        = "Predicted Degradation vs First Flying Lap (s)",
       colour   = "Compound")

ggsave("outputs/figures/viz8_silverstone_scenario.png", p_scenario,
       width = 9, height = 6, dpi = 150)
cat("Viz 8 saved: viz8_silverstone_scenario.png\n")

# Step 5: Print variable importance summary for Section 5 

cat("\n=== CROSS-MODEL VARIABLE IMPORTANCE SUMMARY ===\n")
cat("For use in Section 5 recommendations\n\n")

rf_vi            <- varImp(final_model)$importance
rf_vi$predictor  <- rownames(rf_vi)
rf_vi            <- rf_vi[order(rf_vi$Overall, decreasing = TRUE), ]
cat("Final RF variable importance (top 8):\n")
print(head(rf_vi, 8))

xgb_results <- readRDS("data/processed/xgb_results.rds")
cat("\nXGBoost variable importance (top 8):\n")
print(head(xgb_results$vi, 8))

cat("\nLasso non-zero coefficients:\n")
lasso_results <- readRDS("data/processed/lasso_results.rds")
print(lasso_results$coefs)

# Step 6: Print scenario table in report-ready format 

cat("\n=== REPORT-READY SCENARIO TABLE ===\n")
cat("Circuit: Silverstone | Track: 35°C | Air: 28°C | Stint 1 | Fuel 60%\n\n")
cat(sprintf("%-12s %8s %10s %8s\n", "Tyre Age", "SOFT", "MEDIUM", "HARD"))
cat(rep("-", 42), "\n", sep = "")
for (i in seq_len(nrow(scenario_table))) {
  cat(sprintf("Lap %-8d %8.3f %10.3f %8.3f\n",
              scenario_table$tyre_life[i],
              scenario_table$SOFT[i],
              scenario_table$MEDIUM[i],
              scenario_table$HARD[i]))
}

# Zero-crossing: first lap at which degradation turns positive 

cat("\n=== ZERO-CROSSING ANALYSIS ===\n")
cat("Tyre age at which predicted degradation first exceeds zero (pit window signal)\n\n")
for (comp in c("SOFT", "MEDIUM", "HARD")) {
  comp_data     <- scenarios[scenarios$compound_label == comp, ]
  positive_laps <- comp_data$tyre_life[comp_data$predicted_degradation > 0]
  if (length(positive_laps) > 0) {
    cat(sprintf("%s: degradation turns positive at tyre_life = %d\n",
                comp, min(positive_laps)))
  } else {
    cat(sprintf("%s: degradation remains negative across all modelled ages\n", comp))
  }
}
