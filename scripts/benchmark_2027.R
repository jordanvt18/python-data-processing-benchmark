args <- commandArgs(trailingOnly = TRUE)
options <- list()
if (length(args) %% 2 != 0) {
  stop("Expected flag/value pairs.")
}
for (i in seq(1, length(args), by = 2)) {
  options[[sub("^--", "", args[[i]])]] <- args[[i + 1]]
}
required <- c("dataset", "operation", "threads", "output")
missing <- setdiff(required, names(options))
if (length(missing)) {
  stop(paste("Missing options:", paste(missing, collapse = ", ")))
}
if (!requireNamespace("data.table", quietly = TRUE)) {
  stop("Install R package data.table from CRAN before running this scenario.")
}
if (as.character(utils::packageVersion("data.table")) != "1.18.6.1") {
  stop("This benchmark requires CRAN data.table 1.18.6.1.")
}
data.table::setDTthreads(as.integer(options$threads))

dataset <- options$dataset
output <- options$output
operation <- options$operation
read_benchmark_csv <- function(path) {
  data.table::fread(
    path,
    na.strings = "",
    colClasses = list(character = c("category", "event_time"))
  )
}
columns <- c("id", "join_key", "value", "category", "event_time", "quantity")
x <- read_benchmark_csv(dataset)
if (operation != "csv_read") {
  if (!identical(names(x), columns)) {
    stop("Unexpected input schema.")
  }
}

dimension <- data.table::data.table(
  join_key = 0:256,
  join_label = paste0("group-", (0:256) %% 8)
)
started <- proc.time()[["elapsed"]]
if (operation == "csv_read") {
  result <- read_benchmark_csv(dataset)
} else if (operation == "csv_write") {
  temporary <- tempfile(fileext = ".csv")
  data.table::fwrite(x, temporary, na = "")
  result <- x
} else if (operation == "join") {
  result <- merge(x, dimension, by = "join_key", all.x = TRUE, sort = FALSE)
  data.table::setorder(result, id)
  data.table::setcolorder(result, c("id", "join_key", "value", "category", "event_time", "quantity", "join_label"))
} else if (operation == "filter_aggregate") {
  result <- x[!is.na(value) & value >= 0, .(total = sum(value), count = .N), by = .(category)]
  data.table::setorder(result, category, na.last = TRUE)
} else if (operation == "sort") {
  result <- data.table::copy(x)
  data.table::setorderv(result, c("value", "id"), c(1L, 1L), na.last = TRUE)
} else if (operation == "pipeline") {
  selected <- x[!is.na(value) & value >= 0]
  joined <- merge(selected, dimension, by = "join_key", all.x = TRUE, sort = FALSE)
  result <- joined[, .(
    total = sum(value),
    average = mean(value),
    count = .N
  ), by = .(category)]
  data.table::setorderv(result, c("total", "category"), c(-1L, 1L), na.last = TRUE)
} else {
  stop(paste("Unsupported operation:", operation))
}
elapsed <- proc.time()[["elapsed"]] - started
if (exists("temporary")) {
  unlink(temporary)
}
data.table::fwrite(result, output, na = "")
cat(sprintf(
  '{"seconds":%.12g,"rows":%d,"data_table_version":"%s","r_version":"%s"}\n',
  elapsed,
  nrow(result),
  as.character(utils::packageVersion("data.table")),
  as.character(getRversion())
))
