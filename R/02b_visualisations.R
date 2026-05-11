# Report section: Section 2: Understand the Data
# Produces 5 R-generated visualisations for the report

library(dplyr)
library(ggplot2)
library(ellipse)
library(RColorBrewer)
library(wordcloud2)
library(htmlwidgets)
library(f1dataR)

dir.create("outputs/figures", recursive = TRUE, showWarnings = FALSE)

df.training <- readRDS("data/processed/training.rds")
df.raw      <- readRDS("data/processed/df_raw.rds")

# Viz 1 — Correlogram 

numeric_cols <- c("tyre_life","air_temp","track_temp","fuel_load_proxy",
                  "throttle_pct","length_m","altitude_m","tyre_age_sq",
                  "compound_soft","compound_medium","compound_age_soft",
                  "compound_age_medium","stint","lap_time_degradation")

cor_matrix <- cor(df.training[, numeric_cols], use = "complete.obs")

png("outputs/figures/viz1_correlogram.png", width = 1200, height = 1000, res = 120)
my_colors <- colorRampPalette(brewer.pal(5, "Spectral"))(100)
plotcorr(cor_matrix,
         col     = my_colors[as.integer(cor_matrix * 49 + 50)],
         mar     = c(0, 0, 2, 0),
         cex.lab = 0.7,
         main    = "Correlogram — Predictors and Target")
dev.off()
cat("Viz 1 saved: viz1_correlogram.png\n")

# Viz 2 — Correlation bar chart (predictors vs target) 

predictor_cols <- setdiff(numeric_cols, "lap_time_degradation")

cor_target <- cor(df.training[, predictor_cols],
                  df.training$lap_time_degradation,
                  use = "complete.obs")

cor_df <- data.frame(
  predictor = rownames(cor_target),
  r         = as.numeric(cor_target)
) %>% arrange(desc(abs(r)))

p2 <- ggplot(cor_df, aes(x = reorder(predictor, -abs(r)), y = r, fill = r)) +
  geom_col() +
  scale_fill_gradient2(low = "red", mid = "white", high = "darkgreen", midpoint = 0) +
  geom_hline(yintercept = 0, linewidth = 0.5) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1),
        panel.background = element_rect(fill = "white"),
        plot.background  = element_rect(fill = "white")) +
  labs(title = "Pearson Correlation with Lap Time Degradation",
       x = "Predictor", y = "Correlation (r)", fill = "r")

ggsave("outputs/figures/viz2_correlation_bar.png", p2,
       width = 10, height = 6, dpi = 150)
cat("Viz 2 saved: viz2_correlation_bar.png\n")
cat("Strongest positive predictor:", cor_df$predictor[which.max(cor_df$r)], "\n")
cat("Strongest negative predictor:", cor_df$predictor[which.min(cor_df$r)], "\n")

# Viz 3 — Word cloud of circuit names weighted by lap count
# df.raw has no circuit_short_name — join schedule to get circuit_name/locality

scheds <- suppressMessages(bind_rows(
  load_schedule(2023),
  load_schedule(2024),
  load_schedule(2025)
))

circuit_ref <- scheds %>%
  mutate(round = as.integer(round), season = as.integer(season)) %>%
  distinct(season, round, circuit_name, locality)

df_with_circuit <- df.raw %>%
  left_join(circuit_ref, by = c("season", "round"))

circuit_freq <- df_with_circuit %>%
  filter(!is.na(locality)) %>%
  count(locality, name = "freq") %>%
  rename(word = locality)

wc <- wordcloud2(data = circuit_freq, size = 0.5,
                 color = "random-light", backgroundColor = "black")

saveWidget(wc, "outputs/figures/viz3_circuit_wordcloud.html", selfcontained = TRUE)
# NOTE: wordcloud2 outputs HTML — screenshot in browser before adding to PDF report.
cat("Viz 3 saved: viz3_circuit_wordcloud.html\n")
cat("Most represented circuit:", circuit_freq$word[which.max(circuit_freq$freq)],
    "(", max(circuit_freq$freq), "laps)\n")

# Viz 4 — Degradation trajectory by compound (data-driven x-axis cutoff) 

df.training <- df.training %>%
  mutate(compound_label = case_when(
    compound_soft   == 1 ~ "SOFT",
    compound_medium == 1 ~ "MEDIUM",
    TRUE                 ~ "HARD"
  ))

# Compute trajectory with n counts; filter to cells with n > 30
traj <- df.training %>%
  group_by(compound_label, tyre_life) %>%
  summarise(
    mean_deg = mean(lap_time_degradation, na.rm = TRUE),
    se_deg   = sd(lap_time_degradation, na.rm = TRUE) / sqrt(n()),
    n        = n(),
    .groups  = "drop"
  ) %>%
  filter(n > 30)

# x-axis limit: max tyre_life with n > 30, conservative across all 3 compounds
x_max <- traj %>%
  group_by(compound_label) %>%
  summarise(max_tl = max(tyre_life)) %>%
  pull(max_tl) %>%
  min()

min_n_at_cutoff <- traj %>%
  filter(tyre_life == x_max) %>%
  pull(n) %>%
  min()

cat("x-axis limit used:", x_max, "\n")
cat("Minimum n at cutoff:", min_n_at_cutoff, "\n")

traj_plot <- traj %>% filter(tyre_life <= x_max)

p4 <- ggplot(traj_plot, aes(x = tyre_life, y = mean_deg,
                              colour = compound_label, fill = compound_label)) +
  geom_ribbon(aes(ymin = mean_deg - se_deg, ymax = mean_deg + se_deg),
              alpha = 0.15, colour = NA) +
  geom_line(linewidth = 1) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey40") +
  scale_colour_manual(values = c("SOFT" = "#E63946", "MEDIUM" = "#F4A261", "HARD" = "#457B9D")) +
  scale_fill_manual(values   = c("SOFT" = "#E63946", "MEDIUM" = "#F4A261", "HARD" = "#457B9D")) +
  coord_cartesian(xlim = c(2, x_max)) +
  theme_minimal() +
  theme(panel.background = element_rect(fill = "white"),
        plot.background  = element_rect(fill = "white")) +
  labs(title   = "Mean Lap Time Degradation by Tyre Compound and Age",
       x       = "Tyre Life (laps)",
       y       = "Degradation vs First Flying Lap (s)",
       colour  = "Compound", fill = "Compound")

ggsave("outputs/figures/viz4_degradation_trajectory.png", p4,
       width = 10, height = 6, dpi = 150)
cat("Viz 4 saved: viz4_degradation_trajectory.png\n")

cat("\nMean degradation at tyre_life == 20 per compound:\n")
traj %>% filter(tyre_life == 20) %>%
  select(compound_label, mean_deg) %>%
  print()

# Viz 5 — Boxplot of degradation by compound 

p5 <- ggplot(df.training %>% filter(tyre_life >= 5, tyre_life <= 35),
             aes(x = compound_label, y = lap_time_degradation,
                 fill = compound_label)) +
  geom_boxplot(outlier.alpha = 0.2, outlier.size = 0.5) +
  scale_fill_manual(values = c("SOFT" = "#E63946", "MEDIUM" = "#F4A261", "HARD" = "#457B9D")) +
  scale_y_continuous(limits = c(-5, 10)) +
  theme_minimal() +
  theme(panel.background = element_rect(fill = "white"),
        plot.background  = element_rect(fill = "white")) +
  labs(title  = "Distribution of Lap Time Degradation by Compound (tyre_life 5–35)",
       x      = "Compound",
       y      = "Degradation vs First Flying Lap (s)",
       fill   = "Compound")

ggsave("outputs/figures/viz5_boxplot_compound.png", p5,
       width = 8, height = 6, dpi = 150)
cat("Viz 5 saved: viz5_boxplot_compound.png\n")

cat("\nMedian degradation per compound (tyre_life 5–35):\n")
df.training %>%
  filter(tyre_life >= 5, tyre_life <= 35) %>%
  group_by(compound_label) %>%
  summarise(median_deg = median(lap_time_degradation)) %>%
  print()
