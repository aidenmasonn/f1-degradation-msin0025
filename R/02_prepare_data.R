# filtering, feature engineering, target derivation, train/test split.
# Reads  df_raw.rds
# Writes training.rds and test.rds

library(dplyr)
library(caret)

# Step 1: Load raw data 

df_raw <- readRDS("data/processed/df_raw.rds")
cat("Loaded:", nrow(df_raw), "rows ×", ncol(df_raw), "cols\n")

# Join circuit_id from f1dataR schedule so we have a circuit key for later joins.
# The schedule provides circuit_id (snake_case), circuit_name, and locality.
library(f1dataR)

scheds <- suppressMessages(bind_rows(
  load_schedule(2023),
  load_schedule(2024),
  load_schedule(2025)
))

circuit_ref <- scheds %>%
  mutate(round = as.integer(round), season = as.integer(season)) %>%
  distinct(season, round, circuit_id, circuit_name, locality)

df <- df_raw %>%
  left_join(circuit_ref, by = c("season", "round"))

cat("Rows after schedule join:", nrow(df), "\n")
cat("circuit_id NAs:", sum(is.na(df$circuit_id)), "\n")

# Step 2: Lap filters (PRD §5, in order) 

filter_log <- data.frame(filter = character(), rows_removed = integer(),
                         stringsAsFactors = FALSE)

log_filter <- function(df_before, df_after, label) {
  removed <- nrow(df_before) - nrow(df_after)
  cat(sprintf("  [%s] removed %d rows\n", label, removed))
  filter_log <<- rbind(filter_log,
    data.frame(filter = label, rows_removed = removed, stringsAsFactors = FALSE))
  df_after
}

cat("\n--- Applying lap filters ---\n")

df <- log_filter(df, df %>% dplyr::filter(!is.na(lap_time)),    "lap_time NA")
df <- log_filter(df, df %>% dplyr::filter(!is.na(tyre_life)),   "tyre_life NA")
df <- log_filter(df, df %>% dplyr::filter(is.na(pit_out_time)), "out-laps")
df <- log_filter(df, df %>% dplyr::filter(is.na(pit_in_time)),  "in-laps")
df <- log_filter(df, df %>% dplyr::filter(track_status == "1"), "SC/VSC laps")
df <- log_filter(df, df %>% dplyr::filter(!compound %in% c("INTERMEDIATE", "WET")),
                 "wet/inter")
df <- log_filter(df, df %>% dplyr::filter(lap_number != 1),     "race lap 1")
df <- log_filter(df, df %>% dplyr::filter(tyre_life != 1),      "tyre_life == 1")
df <- log_filter(df, df %>% dplyr::filter(!rainfall | is.na(rainfall)),
                 "rainfall laps")

# Outlier filter: lap_time > 1.5 × session median (per season + round)
session_medians <- df %>%
  group_by(season, round) %>%
  summarise(median_lap = median(lap_time, na.rm = TRUE), .groups = "drop")

df <- df %>%
  left_join(session_medians, by = c("season", "round"))

n_before_outlier <- nrow(df)
df <- df %>% dplyr::filter(lap_time <= 1.5 * median_lap)
filter_log <- rbind(filter_log,
  data.frame(filter = "outlier lap times",
             rows_removed = n_before_outlier - nrow(df),
             stringsAsFactors = FALSE))
cat(sprintf("  [outlier lap times] removed %d rows\n", n_before_outlier - nrow(df)))

df <- df %>% select(-median_lap)

cat("\n--- Filter log ---\n")
filter_log$pct_of_raw <- round(filter_log$rows_removed / nrow(df_raw) * 100, 2)
print(filter_log)
cat("Rows remaining after filtering:", nrow(df), "\n\n")

# Step 3: Derive fuel_load_proxy 

total_laps_per_race <- df %>%
  group_by(season, round) %>%
  summarise(total_race_laps = max(lap_number, na.rm = TRUE), .groups = "drop")

df <- df %>%
  left_join(total_laps_per_race, by = c("season", "round")) %>%
  mutate(fuel_load_proxy = 100 - (lap_number / total_race_laps * 100))

# Step 4: Derive target attribute (PRD §4) 
# First flying lap = tyre_life == 2 within each driver-stint group.
# tyre_life == 1 is the out-lap and is inflated by slow pit exit.

df <- df %>%
  group_by(season, round, driver, stint) %>%
  arrange(tyre_life, .by_group = TRUE) %>%
  mutate(
    stint_first_flying_time = lap_time[tyre_life == 2][1],
    lap_time_degradation    = lap_time - stint_first_flying_time
  ) %>%
  ungroup() %>%
  dplyr::filter(!is.na(lap_time_degradation))

# Drop stints where the tyre_life==2 reference lap was itself corrupted.
# Corrupt reference: stint_first_flying_time > 1.3 × median race lap for that session.
# This handles slow formation relaps / un-flagged yellow sectors that inflate the reference
# and produce implausibly large negative degradation for the rest of the stint.
corrupt_ref <- df %>%
  left_join(session_medians, by = c("season", "round")) %>%
  group_by(season, round, driver, stint) %>%
  summarise(
    ref_corrupt = first(stint_first_flying_time) > 1.3 * first(median_lap),
    .groups = "drop"
  ) %>%
  dplyr::filter(ref_corrupt)

n_corrupt_stints <- nrow(corrupt_ref)
n_corrupt_rows   <- df %>%
  semi_join(corrupt_ref, by = c("season","round","driver","stint")) %>%
  nrow()

df <- df %>%
  anti_join(corrupt_ref, by = c("season","round","driver","stint"))

cat(sprintf("Dropped %d stints (%d rows) with corrupted reference lap (tyre_life==2 > 1.3× session median)\n",
            n_corrupt_stints, n_corrupt_rows))

filter_log <- rbind(filter_log,
  data.frame(filter = "corrupted reference lap",
             rows_removed = n_corrupt_rows,
             pct_of_raw   = round(n_corrupt_rows / nrow(df_raw) * 100, 2),
             stringsAsFactors = FALSE))

cat("Rows after target derivation:", nrow(df), "\n")
cat("Target range:", round(min(df$lap_time_degradation), 3),
    "to", round(max(df$lap_time_degradation), 3), "seconds\n")
cat("Target mean:", round(mean(df$lap_time_degradation), 3), "\n")
cat("Target SD:  ", round(sd(df$lap_time_degradation), 3), "\n\n")

# Step 5: One-hot encode compound (HARD = reference, dropped) 
# C6 (2025 ultra-soft): treated as SOFT — compound_soft = 1, compound_medium = 0.
# Any other unknown compound falls to HARD reference (both = 0).

df$compound_soft   <- as.integer(df$compound == "SOFT"   | df$compound == "C6")
df$compound_medium <- as.integer(df$compound == "MEDIUM")

cat("Compound distribution:\n")
print(table(df$compound))
cat("compound_soft:", sum(df$compound_soft),
    "| compound_medium:", sum(df$compound_medium), "\n\n")

# Step 6: Join throttle_pct (deduplicate duplicates first) 
# circuit_throttle_pct.csv has duplicate circuit_short_name rows (multiple seasons).
# Average throttle_pct per circuit before joining.

throttle_raw <- read.csv("data/external/circuit_throttle_pct.csv",
                         stringsAsFactors = FALSE)

# Build a bridge: throttle uses OpenF1 locality names; map to circuit_id
throttle_name_map <- data.frame(
  circuit_short_name = c("Sakhir", "Jeddah", "Melbourne", "Baku", "Miami",
                         "Imola", "Monte Carlo", "Catalunya", "Montreal",
                         "Spielberg", "Silverstone", "Hungaroring",
                         "Spa-Francorchamps", "Zandvoort", "Monza",
                         "Singapore", "Suzuka", "Lusail", "Austin",
                         "Mexico City", "Interlagos", "Las Vegas",
                         "Yas Marina Circuit"),
  circuit_id         = c("bahrain", "jeddah", "albert_park", "baku", "miami",
                         "imola", "monaco", "catalunya", "villeneuve",
                         "red_bull_ring", "silverstone", "hungaroring",
                         "spa", "zandvoort", "monza",
                         "marina_bay", "suzuka", "losail", "americas",
                         "rodriguez", "interlagos", "vegas",
                         "yas_marina"),
  stringsAsFactors = FALSE
)

throttle <- throttle_raw %>%
  left_join(throttle_name_map, by = "circuit_short_name") %>%
  group_by(circuit_id) %>%
  summarise(throttle_pct = mean(throttle_pct, na.rm = TRUE), .groups = "drop")

df <- left_join(df, throttle, by = "circuit_id")

na_throttle <- sum(is.na(df$throttle_pct))
cat("NAs in throttle_pct after join:", na_throttle, "\n")
if (na_throttle > 0) {
  missing_circs <- df %>%
    dplyr::filter(is.na(throttle_pct)) %>%
    distinct(circuit_id) %>%
    pull(circuit_id)
  cat("  Circuits missing throttle_pct:", paste(missing_circs, collapse = ", "), "\n")
  med_throttle <- median(df$throttle_pct, na.rm = TRUE)
  df$throttle_pct[is.na(df$throttle_pct)] <- med_throttle
  cat(sprintf("  Imputed %d NAs with median %.3f\n", na_throttle, med_throttle))
}
cat("\n")

# Step 7: Join circuit_characteristics.csv with name harmonisation
# bacinger circuit_name differs slightly from f1dataR schedule circuit_name.
# Build a lookup mapping circuit_id → bacinger circuit_name.

bacinger_name_map <- data.frame(
  circuit_id   = c("albert_park", "americas", "bahrain", "baku", "catalunya",
                   "hungaroring", "imola", "interlagos", "jeddah", "losail",
                   "marina_bay", "miami", "monaco", "monza", "red_bull_ring",
                   "rodriguez", "shanghai", "silverstone", "spa", "suzuka",
                   "vegas", "villeneuve", "yas_marina", "zandvoort"),
  bacinger_name = c("Albert Park Circuit",
                    "Circuit of the Americas",
                    "Bahrain International Circuit",
                    "Baku City Circuit",
                    "Circuit de Barcelona-Catalunya",
                    "Hungaroring",
                    "Autodromo Enzo e Dino Ferrari",
                    "Autódromo José Carlos Pace - Interlagos",
                    "Jeddah Corniche Circuit",
                    "Losail International Circuit",
                    "Marina Bay Street Circuit",
                    "Miami International Autodrome",
                    "Circuit de Monaco",
                    "Autodromo Nazionale Monza",
                    "Red Bull Ring",
                    "Autódromo Hermanos Rodríguez",
                    "Shanghai International Circuit",
                    "Silverstone Circuit",
                    "Circuit de Spa-Francorchamps",
                    "Suzuka International Racing Course",
                    "Las Vegas Street Circuit",
                    "Circuit Gilles-Villeneuve",
                    "Yas Marina Circuit",
                    "Circuit Zandvoort"),
  stringsAsFactors = FALSE
)

bacinger <- read.csv("data/external/circuit_characteristics.csv",
                     stringsAsFactors = FALSE)

bacinger_joined <- bacinger_name_map %>%
  left_join(bacinger, by = c("bacinger_name" = "circuit_name"))

df <- left_join(df, bacinger_joined, by = "circuit_id")

na_length   <- sum(is.na(df$length_m))
na_altitude <- sum(is.na(df$altitude_m))
cat("NAs in length_m after join:  ", na_length, "\n")
cat("NAs in altitude_m after join:", na_altitude, "\n")

if (na_length > 0 || na_altitude > 0) {
  missing_circs <- df %>%
    dplyr::filter(is.na(length_m) | is.na(altitude_m)) %>%
    distinct(circuit_id) %>%
    pull(circuit_id)
  cat("  Circuits missing geometry:", paste(missing_circs, collapse = ", "), "\n")
  if (na_length > 0) {
    med_len <- median(df$length_m, na.rm = TRUE)
    df$length_m[is.na(df$length_m)] <- med_len
    cat(sprintf("  Imputed %d length_m NAs with median %.0f\n", na_length, med_len))
  }
  if (na_altitude > 0) {
    med_alt <- median(df$altitude_m, na.rm = TRUE)
    df$altitude_m[is.na(df$altitude_m)] <- med_alt
    cat(sprintf("  Imputed %d altitude_m NAs with median %.0f\n", na_altitude, med_alt))
  }
}
cat("\n")

# Step 8: Derive interaction terms 

df$tyre_age_sq         <- df$tyre_life^2
df$compound_age_soft   <- df$tyre_life * df$compound_soft
df$compound_age_medium <- df$tyre_life * df$compound_medium

# Step 9: Drop excluded columns (PRD §6) 
# Leakage: lap_time, stint_first_flying_time
# Redundant with fuel_load_proxy: lap_number, total_race_laps
# Filtering artefacts: track_status, pit_out_time, pit_in_time, rainfall
# Identifiers / not a predictor: driver, driver_number, team, season, round,
#   circuit_id, circuit_name, bacinger_name, locality
# Sector / speed columns (not in PRD feature set)
# Other timing artefacts

drop_cols <- c(
  "lap_time", "stint_first_flying_time",
  "lap_number", "total_race_laps",
  "compound", "pit_out_time", "pit_in_time", "rainfall", "track_status",
  "driver", "driver_number", "team",
  "circuit_id", "circuit_name", "bacinger_name", "locality",
  "season", "round",
  "lap_start_date", "lap_start_time", "deleted", "deleted_reason",
  "is_personal_best", "time",
  "sector1time", "sector2time", "sector3time",
  "sector1session_time", "sector2session_time", "sector3session_time",
  "speed_i1", "speed_i2", "speed_fl", "speed_st",
  "fresh_tyre", "position",
  "humidity", "pressure", "wind_direction", "wind_speed",
  "fast_f1generated", "is_accurate", "session_type"
)

df <- df[, !names(df) %in% drop_cols]

cat("Columns remaining:", ncol(df), "\n")
cat("Column names:\n")
print(names(df))
cat("\n")

# Step 10: Final NA check and imputation 

cat("--- Pre-imputation NA summary ---\n")
na_counts <- colSums(is.na(df))
print(na_counts[na_counts > 0])

for (col in names(df)) {
  if (is.numeric(df[[col]]) && any(is.na(df[[col]]))) {
    med <- median(df[[col]], na.rm = TRUE)
    n_imp <- sum(is.na(df[[col]]))
    df[[col]][is.na(df[[col]])] <- med
    cat(sprintf("Imputed %d NAs in %s with median %.3f\n", n_imp, col, med))
  }
}

cat("Rows after imputation:", nrow(df), "\n\n")

# Step 11: Train/test split and save 

set.seed(201)
inTraining  <- createDataPartition(df$lap_time_degradation, p = 0.75, list = FALSE)
df.training <- df[inTraining,  ]
df.test     <- df[-inTraining, ]

saveRDS(df.training, "data/processed/training.rds")
saveRDS(df.test,     "data/processed/test.rds")

cat("Training rows:", nrow(df.training), "\n")
cat("Test rows:    ", nrow(df.test),     "\n")
cat("Predictors:   ", ncol(df.training) - 1, "\n")
cat("Target mean:", round(mean(df.training$lap_time_degradation), 3), "\n")
cat("Target SD:  ", round(sd(df.training$lap_time_degradation),   3), "\n")

cat("\nTarget distribution (training set):\n")
cat("Min:  ", round(min(df.training$lap_time_degradation), 3), "\n")
cat("Q1:   ", round(quantile(df.training$lap_time_degradation, 0.25), 3), "\n")
cat("Med:  ", round(median(df.training$lap_time_degradation), 3), "\n")
cat("Q3:   ", round(quantile(df.training$lap_time_degradation, 0.75), 3), "\n")
cat("Max:  ", round(max(df.training$lap_time_degradation), 3), "\n")

hist(df.training$lap_time_degradation, breaks = 50,
     main = "Target distribution (training set)",
     xlab = "lap_time_degradation (seconds)")

cat("\nSaved data/processed/training.rds and data/processed/test.rds\n")
