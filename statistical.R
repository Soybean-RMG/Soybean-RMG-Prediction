# Train the requested statistical models on one split prepared by run.py.
args <- commandArgs(trailingOnly = TRUE)
models <- strsplit(args[1], ",", fixed = TRUE)[[1]]
seed <- as.integer(args[2])
iterations <- as.integer(args[3])
X <- as.matrix(read.csv("train.csv", header = FALSE))
Z <- as.matrix(read.csv("test.csv", header = FALSE))
y <- scan("target.txt", quiet = TRUE)

# Both BLUP formulations use the same training-standardized marker matrix.
blup <- function(model) {
    if (model == "rrBLUP") {
        fit <- rrBLUP::mixed.solve(y, Z = X, method = "REML")
        return(as.numeric(fit$beta) + drop(Z %*% fit$u))
    }
    G <- tcrossprod(X) / ncol(X)
    fit <- rrBLUP::mixed.solve(y, K = G, method = "REML")
    intercept <- as.numeric(fit$beta)
    alpha <- solve(G + diag(fit$Ve / fit$Vu, nrow(G)), y - intercept)
    intercept + drop(tcrossprod(Z, X) %*% alpha) / ncol(X)
}

bayes <- function(model) {
    set.seed(seed)
    mixture <- model %in% c("BayesB", "BayesC")
    term <- list(X = X, model = model, R2 = 0.5, saveEffects = mixture,
                 thin = 5L, storageMode = "double")
    if (model != "BL") term$df0 <- 5
    if (mixture) term <- c(term, list(probIn = 0.5, counts = 10))
    if (model %in% c("BayesA", "BayesB")) term$shape0 <- 1.1
    if (model == "BL") term <- c(term, list(type = "gamma", shape = 1.1, minAbsBeta = 1e-9))
    fit <- BGLR::BGLR(y = y, ETA = list(term), nIter = iterations,
                      burnIn = iterations %/% 2, thin = 5L, R2 = 0.5,
                      saveAt = paste0(model, "_"), verbose = FALSE)
    # For mixture priors, average the draws after applying inclusion indicators.
    beta <- if (mixture) {
        colMeans(BGLR::readBinMat(paste0(model, "_ETA_1_b.bin")))
    } else fit$ETA[[1]]$b
    fitted <- fit$mu + drop(X %*% beta)
    stopifnot(max(abs(fitted - fit$yHat)) < 1e-6)
    fit$mu + drop(Z %*% beta)
}

predict_model <- function(model) {
    if (model %in% c("rrBLUP", "GBLUP")) blup(model) else bayes(model)
}
predictions <- lapply(setNames(models, models), predict_model)
write.csv(as.data.frame(predictions), "predictions.csv", row.names = FALSE)
