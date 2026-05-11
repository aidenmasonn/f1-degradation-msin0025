# Compute per-circuit full-throttle percentage from OpenF1 qualifying telemetry.
# Run ONCE. Output: data/external/circuit_throttle_pct.csv
# The main analysis pipeline reads from this CSV — it never calls OpenF1 directly.

library(httr)
library(jsonlite)
library(dplyr)
library(lubridate)

dir.create("data/external", recursive = TRUE, showWarnings = FALSE)

# 1. Fetch all 2023 qualifying sessions
sessions_url <- "https://api.openf1.org/v1/sessions?year=2023&session_type=Qualifying"
sessions <- fromJSON(content(GET(sessions_url), "text", encoding = "UTF-8"))
message(sprintf("Fetched %d qualifying sessions for 2023", nrow(sessions)))
message("Columns: ", paste(names(sessions), collapse = ", "))

# Choose the session-start column (prefer date_start; fall back to other time-like columns)
start_col <- if ("date_start" %in% names(sessions)) {
  "date_start"
} else {
  cands <- intersect(c("date", "session_start", "start_date"), names(sessions))
  if (length(cands) == 0) stop("No start-time column found in /sessions response")
  cands[1]
}
message("Using start-time column: ", start_col)

# OpenF1 returns ISO 8601 with offset (e.g. 2023-03-04T15:00:00+00:00); base R's
# as.POSIXct(..., tz="UTC") silently fails on the offset, so use lubridate::ymd_hms.
iso <- function(t) format(ymd_hms(t, tz = "UTC"), "%Y-%m-%dT%H:%M:%S")

# 2. Fetch the first 10 minutes of car_data for a session and compute mean(throttle > 95)
# Limiting to 10 minutes avoids 200k+ row responses that time out or exhaust memory.
get_throttle_pct <- function(session_key, start_time) {
  start <- ymd_hms(start_time, tz = "UTC")
  end   <- start + 10 * 60  # 10 minutes
  url <- sprintf(
    "https://api.openf1.org/v1/car_data?session_key=%s&date%%3E=%s&date%%3C=%s",
    session_key, iso(start), iso(end)
  )
  resp <- tryCatch(GET(url, timeout(180)), error = function(e) NULL)
  if (is.null(resp) || status_code(resp) != 200) return(NA_real_)
  body <- content(resp, "text", encoding = "UTF-8")
  if (is.null(body) || !nzchar(body) || body == "[]") return(NA_real_)
  data <- tryCatch(fromJSON(body), error = function(e) NULL)
  if (is.null(data) || length(data) == 0 || !"throttle" %in% names(data)) return(NA_real_)
  mean(data$throttle > 95, na.rm = TRUE)
}

# 3. Loop over sessions with progress, rate-limit, and failure logging
results  <- vector("list", nrow(sessions))
failures <- character()
for (i in seq_len(nrow(sessions))) {
  circuit <- sessions$circuit_short_name[i]
  key     <- sessions$session_key[i]
  start_t <- sessions[[start_col]][i]
  pct     <- get_throttle_pct(key, start_t)
  if (is.na(pct)) failures <- c(failures, circuit)
  results[[i]] <- data.frame(
    circuit_short_name = circuit,
    throttle_pct       = pct
  )
  message(sprintf(
    "[%d/%d] %s (key=%s) -> %s",
    i, nrow(sessions), circuit, key,
    ifelse(is.na(pct), "FAILED", signif(pct, 3))
  ))
  Sys.sleep(0.4)  # respect OpenF1 free-tier rate limit (3 req/s)
}

circuit_throttle <- do.call(rbind, results)
write.csv(circuit_throttle, "data/external/circuit_throttle_pct.csv", row.names = FALSE)
message(sprintf("Wrote data/external/circuit_throttle_pct.csv with %d rows", nrow(circuit_throttle)))

if (length(failures) > 0) {
  message("FAILED circuits: ", paste(failures, collapse = ", "))
} else {
  message("All circuits succeeded.")
}
