library(tidyverse)
library(tibble)

anscombes <- tibble(
  x= c(10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5),
  y= c(8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.86, 4.82, 5.68 )
)

anscombes

### STEP 1: Calculate X*Y, X*X and Y*Y

anscombes <- anscombes %>%
  mutate(XY = x * y,
         XX = x^2,
         YY = y^2 )
anscombes

## STEP 2: Calculate sums of X, y, X*Y, X^2 and Y^2

sum_anscombes <- anscombes %>%
  summarise(sum_X = sum(x),
            sum_Y = sum(y),
            sum_XY = sum(XY),
            sum_XX = sum(XX),
            sum_YY = sum(YY)
            
    )
sum_anscombes