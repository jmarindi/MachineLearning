# Load libraries
library(survival)

# Create data
set.seed(123)
surv_data <- data.frame(
  time = c(12, 24, 36, 48, 60, 72, 84, 96, 108, 120),
  event = c(1, 0, 1, 1, 0, 1, 0, 1, 1, 0),
  age = round(rnorm(10, 60, 10)),
  treatment = sample(c("A", "B"), 10, replace = TRUE)
)

# Kaplan-Meier
surv_obj <- Surv(surv_data$time, surv_data$event)
km_fit <- survfit(surv_obj ~ 1)
plot(km_fit, conf.int = TRUE, mark.time = TRUE, main = "KM Curve", xlab = "Time", ylab = "Survival")

# Cox Regression
cox_fit <- coxph(surv_obj ~ age + treatment, data = surv_data)
summary(cox_fit)
