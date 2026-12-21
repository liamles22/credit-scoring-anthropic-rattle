# Export the original R implementation's trained boosting models and category levels.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: Rscript scripts/export_r_tree_models.R RUN_DIR NEW_EXPORT_DIR")
run <- normalizePath(args[[1]], mustWork = TRUE)
out <- args[[2]]
if (file.exists(out)) stop("Choose a new export directory")
dir.create(out, recursive = TRUE)
for (name in c("lightgbm", "lightgbm_monotone", "catboost", "catboost_monotone")) {
  path <- file.path(run, "models", name)
  meta <- readRDS(paste0(path, ".rds"))
  if (meta$engine == "lightgbm") {
    fitted <- lightgbm::lgb.load(paste0(path, ".txt"))
    writeLines(lightgbm::lgb.dump(fitted), file.path(out, paste0(name, ".json")))
    jsonlite::write_json(meta$levels, file.path(out, paste0(name, ".levels.json")), auto_unbox = FALSE)
  } else if (meta$engine == "catboost") {
    fitted <- catboost::catboost.load_model(paste0(path, ".cbm"))
    catboost::catboost.save_model(fitted, file.path(out, paste0(name, ".json")), file_format = "json")
  } else stop("Unexpected model type: ", meta$engine)
}
