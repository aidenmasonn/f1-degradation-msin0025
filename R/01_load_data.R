# 01_load_data.R
# Pipeline steps 1-3 from PRD §7:
#   1. load_schedule() for 2023, 2024, 2025
#   2. For each (season, round): cache load_session_laps(..., add_weather=TRUE) to RDS
#   3. Bind cached files into df_raw and save to data/processed/df_raw.rds
# Filtering, target derivation, feature engineering, train/test split are
# deferred to 02_prepare_data.R.

library(f1dataR)
library(dplyr)
library(purrr)
f1dataR::setup_fastf1()

dir.create("data/raw",       recursive = TRUE, showWarnings = FALSE)
dir.create("data/processed", recursive = TRUE, showWarnings = FALSE)

seasons <- 2023:2025
load_failures <- character()

for (s in seasons) {
  sched <- tryCatch(load_schedule(s), error = function(e) {
    message("FAIL load_schedule(", s, "): ", e$message); NULL
  })
  if (is.null(sched)) next

  rounds <- suppressWarnings(as.integer(sched$round))
  rounds <- rounds[!is.na(rounds)]
  message(sprintf("Season %d: %d rounds in schedule", s, length(rounds)))

  for (r in rounds) {
    path <- sprintf("data/raw/laps_%d_%d.rds", s, r)
    if (file.exists(path)) {
      message(sprintf("SKIP %s (already cached)", path))
      next
    }
    out <- tryCatch(
      load_session_laps(season = s, round = r, session = "R", add_weather = TRUE),
      error = function(e) { message("FAIL ", s, "-", r, ": ", e$message); NULL }
    )
    if (is.null(out) || nrow(out) == 0) {
      load_failures <- c(load_failures, sprintf("%d-%d", s, r))
      next
    }
    out$season <- s
    out$round  <- r
    # is_personal_best is <list> in some seasons and <logical> in others — coerce
    # to logical before saving so bind_rows() across seasons doesn't type-conflict.
    if ("is_personal_best" %in% names(out)) {
      out$is_personal_best <- as.logical(out$is_personal_best)
    }
    saveRDS(out, path)
    message(sprintf("Cached %s (%d rows)", path, nrow(out)))
    Sys.sleep(2)  # FastF1 free tier: 500 calls/hour; 2s gap keeps us at ~360/hour
  }
}

# Bind all cached files; normalise is_personal_best to logical in each file before binding
files <- list.files("data/raw", pattern = "^laps_.*\\.rds$", full.names = TRUE)
if (length(files) == 0) stop("No laps_*.rds files found in data/raw")
read_normalise <- function(path) {
  df <- readRDS(path)
  if ("is_personal_best" %in% names(df)) df$is_personal_best <- as.logical(df$is_personal_best)
  df
}
df_raw <- map_dfr(files, read_normalise)
saveRDS(df_raw, "data/processed/df_raw.rds")

# Summary table
cat("\n========== df_raw summary ==========\n")
cat("Total rows:                  ", nrow(df_raw), "\n")
cat("Total columns:               ", ncol(df_raw), "\n")
cat("Seasons covered:             ", paste(sort(unique(df_raw$season)), collapse = ", "), "\n")
cat("Cached files bound:          ", length(files), "\n\n")

rounds_per_season <- df_raw %>%
  distinct(season, round) %>%
  count(season, name = "rounds_loaded")
print(rounds_per_season)

cat("\nNA counts:\n")
for (col in c("tyre_life", "track_temp", "air_temp", "compound", "lap_time")) {
  if (col %in% names(df_raw)) {
    cat(sprintf("  %-12s %d\n", paste0(col, ":"), sum(is.na(df_raw[[col]]))))
  } else {
    cat(sprintf("  %-12s COLUMN MISSING\n", paste0(col, ":")))
  }
}

if (length(load_failures) > 0) {
  cat("\nFailed (season-round): ", paste(load_failures, collapse = ", "), "\n")
} else {
  cat("\nAll scheduled rounds loaded successfully.\n")
}
cat("Saved data/processed/df_raw.rds\n")
