library(glmnet)
library(ggplot2)
library(reshape2)

set.seed(42)
data(longley)

y <- longley$Employed
X <- as.matrix(longley[, -which(names(longley) == "Employed")])
X_scaled <- scale(X)

ols_model <- lm(Employed ~ ., data = longley)


#OLS diagnostics 
par(mfrow = c(1, 2), mar = c(5, 5, 4, 2))

plot(
  ols_model$fitted.values, ols_model$residuals,
  xlab = "Fitted Values", ylab = "Residuals",
  main = "Residuals vs. Fitted Values",
  pch = 19, col = "steelblue", cex = 1.2
)
abline(h = 0, col = "red", lty = 2, lwd = 1.5)
grid(col = "gray90")

qqnorm(ols_model$residuals, main = "Normal Q-Q Plot",
       pch = 19, col = "steelblue", cex = 1.2)
qqline(ols_model$residuals, col = "red", lty = 2, lwd = 1.5)
grid(col = "gray90")

par(mfrow = c(1, 1))
print(summary(ols_model))


#finding lambda via LOOCV
n <- nrow(longley)
lambdas <- 10^seq(-6, 4, length.out = 200)
loo_cv_errors <- numeric(length(lambdas))

for (j in seq_along(lambdas)) {
  fold_errors <- numeric(n)
  for (i in 1:n) {
    X_train <- scale(X[-i, ])
    y_train <- y[-i]
    
    train_means <- attr(X_train, "scaled:center")
    train_sds   <- attr(X_train, "scaled:scale")
    
    X_test <- scale(X[i, , drop = FALSE],
                    center = train_means,
                    scale  = train_sds)
    y_test <- y[i]
    
    ridge_fit  <- glmnet(X_train, y_train, alpha = 0, lambda = lambdas[j])
    ridge_pred <- predict(ridge_fit, newx = X_test)
    fold_errors[i] <- (y_test - ridge_pred)^2
  }
  loo_cv_errors[j] <- mean(fold_errors)
}

lambda_opt <- lambdas[which.min(loo_cv_errors)]
cat("Optimal lambda (LOO CV):", round(lambda_opt, 6), "\n")


#ridge trace 
ridge_trace <- glmnet(X_scaled, y, alpha = 0, lambda = lambdas)

coef_matrix <- as.matrix(coef(ridge_trace))[-1, ]
coef_df <- as.data.frame(t(coef_matrix))
coef_df$log_lambda <- log10(lambdas)

coef_long <- melt(coef_df, id.vars = "log_lambda",
                  variable.name = "Predictor",
                  value.name = "Coefficient")

ggplot(coef_long, aes(x = log_lambda, y = Coefficient, color = Predictor)) +
  geom_line(linewidth = 1.1) +
  geom_vline(xintercept = log10(lambda_opt),
             linetype = "dashed", color = "black", linewidth = 0.9) +
  annotate("text", x = log10(lambda_opt) + 0.15,
           y = max(coef_long$Coefficient) * 0.9,
           label = paste0("lambda* = ", round(lambda_opt, 6)),
           hjust = 0, size = 3.5) +
  labs(
    title = "Ridge Trace",
    subtitle = "Dashed line = optimal lambda (LOO CV)",
    x = "log10(lambda)",
    y = "Standardized Coefficient"
  ) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "right")


#LOO-MSE comparison
ols_loo_errors   <- numeric(n)
ridge_loo_errors <- numeric(n)

for (i in 1:n) {
  train_data <- longley[-i, ]
  test_data  <- longley[i, , drop = FALSE]
  
  X_train <- scale(as.matrix(train_data[, -which(names(train_data) == "Employed")]))
  y_train <- train_data$Employed
  
  train_means <- attr(X_train, "scaled:center")
  train_sds   <- attr(X_train, "scaled:scale")
  
  X_test <- scale(
    as.matrix(test_data[, -which(names(test_data) == "Employed")]),
    center = train_means, scale = train_sds
  )
  y_test <- test_data$Employed
  
  ols_loo  <- lm(Employed ~ ., data = train_data)
  ols_pred <- predict(ols_loo, newdata = test_data)
  ols_loo_errors[i] <- (y_test - ols_pred)^2
  
  ridge_loo  <- glmnet(X_train, y_train, alpha = 0, lambda = lambda_opt)
  ridge_pred <- predict(ridge_loo, newx = X_test)
  ridge_loo_errors[i] <- (y_test - ridge_pred)^2
}

ols_loo_mse   <- mean(ols_loo_errors)
ridge_loo_mse <- mean(ridge_loo_errors)

cat("=== Leave-One-Out MSE ===\n")
cat("OLS   LOO-MSE:", round(ols_loo_mse, 4), "\n")
cat("Ridge LOO-MSE:", round(ridge_loo_mse, 4), "\n")
cat("Reduction:    ", round((1 - ridge_loo_mse / ols_loo_mse) * 100, 1), "%\n\n")

loo_df <- data.frame(
  Model   = c("OLS", "Ridge"),
  LOO_MSE = c(ols_loo_mse, ridge_loo_mse)
)

ggplot(loo_df, aes(x = Model, y = LOO_MSE, fill = Model)) +
  geom_bar(stat = "identity", width = 0.5) +
  geom_text(aes(label = signif(LOO_MSE, 4)),
            vjust = -0.5, size = 4.5) +
  expand_limits(y = max(loo_df$LOO_MSE) * 1.15) +
  scale_fill_manual(values = c("OLS" = "#E8735A", "Ridge" = "#2EC4B6")) +
  labs(
    title = "Leave-One-Out Cross-Validated MSE",
    subtitle = "Lower is better",
    y = "LOO-MSE", x = ""
  ) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none")


#repeated 70/30 split mse comparison
n_splits <- 500
ols_test_mse   <- numeric(n_splits)
ridge_test_mse <- numeric(n_splits)

for (i in 1:n_splits) {
  train_idx  <- sample(1:n, size = floor(0.7 * n), replace = FALSE)
  train_data <- longley[train_idx, ]
  test_data  <- longley[-train_idx, ]
  
  X_train <- scale(as.matrix(train_data[, -which(names(train_data) == "Employed")]))
  y_train <- train_data$Employed
  
  train_means <- attr(X_train, "scaled:center")
  train_sds   <- attr(X_train, "scaled:scale")
  
  X_test <- scale(
    as.matrix(test_data[, -which(names(test_data) == "Employed")]),
    center = train_means, scale = train_sds
  )
  y_test <- test_data$Employed
  
  ols_fit  <- lm(Employed ~ ., data = train_data)
  ols_pred <- predict(ols_fit, newdata = test_data)
  ols_test_mse[i] <- mean((y_test - ols_pred)^2)
  
  ridge_fit  <- glmnet(X_train, y_train, alpha = 0, lambda = lambda_opt)
  ridge_pred <- predict(ridge_fit, newx = X_test)
  ridge_test_mse[i] <- mean((y_test - ridge_pred)^2)
}

cat("=== Repeated 70/30 Split Results (500 splits) ===\n")
cat("OLS   -- Median MSE:", round(median(ols_test_mse), 4),
    " | Mean MSE:", round(mean(ols_test_mse), 4), "\n")
cat("Ridge -- Median MSE:", round(median(ridge_test_mse), 4),
    " | Mean MSE:", round(mean(ridge_test_mse), 4), "\n\n")

split_df <- data.frame(
  Model    = rep(c("OLS", "Ridge"), each = n_splits),
  Test_MSE = c(ols_test_mse, ridge_test_mse)
)

ggplot(split_df, aes(x = Model, y = Test_MSE, fill = Model)) +
  geom_boxplot(outlier.shape = 16, outlier.size = 1.5, width = 0.5) +
  scale_fill_manual(values = c("OLS" = "#E8735A", "Ridge" = "#2EC4B6")) +
  labs(
    title = "Repeated Test MSE Comparison",
    subtitle = "Longley data, 500 random (11 train, 5 test)",
    y = "Test MSE", x = ""
  ) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none")


#Coefficient variance comparison
ols_coef_splits   <- matrix(NA, nrow = n_splits, ncol = 6)
ridge_coef_splits <- matrix(NA, nrow = n_splits, ncol = 6)
colnames(ols_coef_splits)   <- colnames(X)
colnames(ridge_coef_splits) <- colnames(X)

for (i in 1:n_splits) {
  train_idx  <- sample(1:n, size = floor(0.7 * n), replace = FALSE)
  train_data <- longley[train_idx, ]
  
  X_train <- scale(as.matrix(train_data[, -which(names(train_data) == "Employed")]))
  y_train <- train_data$Employed
  
  train_std <- as.data.frame(X_train)
  train_std$Employed <- y_train
  ols_fit <- lm(Employed ~ ., data = train_std)
  ols_coef_splits[i, ] <- coef(ols_fit)[-1]
  
  ridge_fit <- glmnet(X_train, y_train, alpha = 0, lambda = lambda_opt)
  ridge_coef_splits[i, ] <- as.vector(coef(ridge_fit))[-1]
}

ols_var   <- apply(ols_coef_splits,   2, var)
ridge_var <- apply(ridge_coef_splits, 2, var)

print(data.frame(
  Predictor = colnames(X),
  OLS_Var   = round(ols_var, 4),
  Ridge_Var = round(ridge_var, 4),
  Reduction = paste0(round((1 - ridge_var / ols_var) * 100, 1), "%")
))

var_df <- data.frame(
  Predictor = colnames(X),
  OLS_Var   = ols_var,
  Ridge_Var = ridge_var
)

var_long <- melt(var_df, id.vars = "Predictor",
                 variable.name = "Model",
                 value.name = "Variance")
var_long$Model <- ifelse(var_long$Model == "OLS_Var", "OLS", "Ridge")

ggplot(var_long, aes(x = reorder(Predictor, -Variance),
                     y = Variance, color = Model, group = Model)) +
  geom_line(aes(group = Predictor), color = "gray70", linewidth = 0.8) +
  geom_point(size = 5) +
  scale_color_manual(values = c("OLS" = "#E8735A", "Ridge" = "#2EC4B6")) +
  scale_y_log10() +
  labs(
    title = "Coefficient Variance Across 500 Random Splits",
    y = "Variance (log scale)", x = ""
  ) +
  theme_minimal(base_size = 13) +
  theme(axis.text.x = element_text(angle = 15, hjust = 1),
        legend.position = "right")