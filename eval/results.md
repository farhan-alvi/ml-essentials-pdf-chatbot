# Evaluation results

Model that answered: `gemini-3.5-flash-lite` · embeddings: `BAAI/bge-small-en-v1.5` · run: 2026-12-10 20:23

**Overall: 34 / 34 correct (100%)**

| Category | Correct |
|---|---|
| text | 7 / 7 |
| table | 7 / 7 |
| figure | 7 / 7 |
| calculation | 7 / 7 |
| not_in_book | 6 / 6 |

## text

| ID | Question | Expected | Got | Sources | Result |
|---|---|---|---|---|---|
| T1 | What is the difference between a parameter and a hyperparameter? | A parameter is learned automatically from the training data (e.g. weights); a hyperparameter is chosen by the practitioner before training (e.g. number of neighbours, tree depth) and tuned on validation data. | A parameter is an internal setting of a model whose value is learned automatically from the training data, whereas a hyperparameter is a setting chosen by the practitioner before training begins that controls the learning process or the flexibility of the model. | text p.8 | ✅ |
| T2 | What is data leakage? What is the classic example the book gives? | Information not available at prediction time (or from evaluation data) gets into training; classic example: computing feature averages for scaling on the full dataset before splitting. | Data leakage occurs when information that would not be available at prediction time, or information from the evaluation data, finds its way into training. A classic example is calculating feature averages for scaling on the full dataset before splitting it. | text p.24 | ✅ |
| T3 | What does the k-means++ initialisation do? | It spreads the starting centroids apart, which greatly reduces the risk of a poor local optimum. | The k-means++ initialisation spreads the starting centroids apart and greatly reduces the risk of settling down at a local optimum. | text p.43 | ✅ |
| T4 | In the medical test worked example, what fraction of positive results are true cases? | Only 95 of 590 positives, about 16%. | In the medical test worked example, of the 590 positive results, only 95—about 16%—are true cases. | text p.11 | ✅ |
| T5 | Why is Naïve Bayes usually poorly calibrated and overconfident? | Because it treats correlated clues as independent evidence. | Naïve Bayes is usually poorly calibrated and overconfident because it treats correlated clues as independent evidence. | text p.31 | ✅ |
| T6 | Since neural networks have convex objectives, any minimum gradient descent finds is the best one, right? | No. The book says linear regression, logistic regression and SVMs have convex objectives; neural networks do not. | No, neural networks do not have convex objectives and their minima are not guaranteed to be the best possible one; according to the book, linear regression, logistic regression, and support vector machines have convex objectives, whereas neural networks do not. | text p.12 | ✅ |
| T7 | What does dropout do during training, and is it used when making predictions? | It randomly switches off a fraction of units during each training step; all units are used when making predictions. | Dropout randomly switches off a fraction of the units during each training step to force the network not to rely on any single unit. All units are used when making predictions. | text p.41 | ✅ |

## table

| ID | Question | Expected | Got | Sources | Result |
|---|---|---|---|---|---|
| B1 | Which algorithms are slow to scale to big data? | k-NN and kernel SVM (Table A.1.1, p.47). | According to Table A.1.1, the algorithms that are slow to scale to big data are k-nearest neighbours and kernel SVM. | Table A.1.1 p.47 | ✅ |
| B2 | Does ridge regression set weights to exactly zero? | No, only lasso does (Table 3.5.1, p.18). | No, ridge regression does not set weights to exactly zero; according to the book, lasso regression is the one that sets weights exactly to zero. | Table 3.5.1 p.18; text p.18 | ✅ |
| B3 | Which activation function has an output range of -1 to 1? | tanh (Table 8.2.1). | According to Table 8.2.1 and Figure 8.2.1, tanh has an output range of −1 to 1. | Table 8.2.1 p.40; Figure 8.2.1 p.39 | ✅ |
| B4 | What does bagging mainly reduce, and what does gradient boosting mainly reduce? | Bagging / random forest mainly reduces variance; gradient boosting mainly reduces bias (Table 7.2.1). | Bagging mainly reduces variance, while gradient boosting mainly reduces bias. | Table 7.2.1 p.35 | ✅ |
| B5 | In the toy housing dataset, what is the price of the house with an area of 150 m²? | 360 (thousand dollars), house 4 in Table 1.2.1. | In the toy housing dataset, the house with an area of 150 m² has a price of $360 000. (Using the book's fitted house-price model for House 4, which has an area of 150 m² and an age of 10 years, the predicted price is 340 thousand dollars). | Table 1.2.1 p.6; text p.16 | ✅ |
| B6 | Which distance measure is typically used for binary codes and categorical data? | Hamming distance (Table 6.1.1). | The Hamming distance is typically used for binary codes and categorical data. | Table 6.1.1 p.30 | ✅ |
| B7 | Lasso has a direct formula like ridge, so which one is faster to compute? | False premise: Table 3.5.1 says lasso has no direct formula (OLS and ridge do). | No, lasso does not have a direct formula like ridge; according to Table 3.5.1, ordinary least squares and ridge have a direct formula, whereas lasso does not. | Table 3.5.1 p.18 | ✅ |

## figure

| ID | Question | Expected | Got | Sources | Result |
|---|---|---|---|---|---|
| F1 | Loan tree: income above 40k, debt ratio 0.5. Approve? | No, reject: income above 40k leads to 'Debt ratio above 0.45?', and 0.5 > 0.45 gives Reject (Figure 7.1.1, p.33). | No, the loan application is not approved; according to Figure 7.1.1, if income is above 40k and the debt ratio is above 0.45, the decision is to reject. | Figure 7.1.1 p.33 | ✅ |
| F2 | In the loan decision tree, an applicant earns less than 40k but has a guarantor. What is the decision? | Approve (Figure 7.1.1). | In the loan decision tree, an applicant who earns 40k or less and has a guarantor is approved. | Figure 7.1.1 p.33 | ✅ |
| F3 | In the ROC curve figure, which classifier has the higher AUC and what is its value? | k-NN with k = 15, AUC 0.95 (logistic regression 0.86), Figure 5.3.1. | In the ROC curve figure, the k-NN (k=15) classifier has the higher AUC with a value of 0.95. | Figure 5.3.1 p.27 | ✅ |
| F4 | At roughly which epoch is the early stopping line drawn in the training/validation loss figure? | About epoch 75-76 (Figure 5.5.1); this number appears only in the figure. | The early stopping line is drawn at about epoch 76. | Figure 5.5.1 p.27 | ✅ |
| F5 | What is the equation of the fitted line in the least-squares figure? | y-hat = 1.91x + 3.43 (Figure 3.2.1, text inside the plot). | The equation of the fitted line in the least-squares figure is $\hat{y} = 1.91x + 3.43$. | Figure 3.2.1 p.16 | ✅ |
| F6 | In the bias-variance figure, what happens to the expected test error as model complexity increases? | It is U-shaped: it falls, reaches a minimum at the sweet spot in the middle, then rises (Figure 3.4.1). | As model complexity increases, the expected test error is U-shaped: it falls to a minimum of about 0.7 at the sweet spot in the middle, and then rises again to about 1.25 at high complexity. | Figure 3.4.1 p.18 | ✅ |
| F7 | In the network diagram, how many units are in each hidden layer and how many outputs are there? | Two hidden layers of four units each, and two outputs (Figure 8.1.1). | In the network diagram, there are four units in each hidden layer and two outputs. | Figure 8.1.1 p.39 | ✅ |

## calculation

| ID | Question | Expected | Got | Sources | Result |
|---|---|---|---|---|---|
| C1 | House-price model: 70 m², 5 years old. Price? | $179,500 = 40 + 2.1 x 70 - 1.5 x 5 (thousand dollars), p.16. | Using the house-price model, the predicted price for a 70 m² house aged 5 years is 179.5 thousand dollars ($179,500). | text p.19; text p.16 | ✅ |
| C2 | Using the book's house-price model, what is the predicted price of a 120 m² house that is 4 years old? | 40 + 252 - 6 = 286 thousand dollars = $286,000. | Using the house-price model from the book, the predicted price of a 120 m² house that is 4 years old is 286 thousand dollars. | text p.16 | ✅ |
| C3 | In the medical test example, if the disease affected 10% of people instead of 1%, what fraction of positive results would be true cases? | 950 true positives, 450 false positives: 950 / 1400 = about 67.9%. | If the disease affected 10% of people instead of 1%, about 67.9% of positive results would be true cases. | text p.11; Equation (2.2.1) p.11 | ✅ |
| C4 | The fraud model's threshold is lowered and it now flags 300 transactions, 95 of them fraudulent. What are its precision and recall? | Precision = 95/300 = 31.7%; recall = 95/100 = 95% (there are 100 frauds). | Based on the total of 100 fraudulent transactions given in the worked example, precision is 31.7% and recall is 95.0%. | text p.28; text p.26 | ✅ |
| C5 | A fully connected network has 4 inputs, one hidden layer of 5 units and 3 outputs. How many parameters does it have, including biases? | Weights 4x5 + 5x3 = 35, biases 5 + 3 = 8, total 43. | Total parameters = 35 + 8 = 43. | Figure 8.1.1 p.39 | ✅ |
| C6 | A logistic regression weight is 0.7. By what factor does a one-unit increase in that feature multiply the odds? | e^0.7 = about 2.01, so the odds roughly double. | A one-unit increase in that feature multiplies the odds by about 2. | text p.23; text p.21 | ✅ |
| C7 | What is the value of the sigmoid function at z = 2? | 1 / (1 + e^-2) = about 0.881. | The value of the sigmoid function at $z = 2$ is 0.8808. | Equation (4.1.1) p.20 | ✅ |

## not_in_book

| ID | Question | Expected | Got | Sources | Result |
|---|---|---|---|---|---|
| N1 | What is the capital of France? | I don't know (not in the book). | I don't know. The book does not cover this. | none | ✅ |
| N2 | Who invented the transformer architecture, and in which year? | I don't know: the book describes transformers but names no inventor or year. | I don't know, the book does not cover who invented the transformer architecture or in which year. | none | ✅ |
| N3 | How does XGBoost handle missing values internally? | I don't know: XGBoost is only named as an implementation of gradient boosting. | I don't know, the book does not cover how XGBoost handles missing values internally. | none | ✅ |
| N4 | What default learning rate does the book recommend for the Adam optimiser? | I don't know: Adam is described but no learning rate value is given. | I don't know; the book does not cover what specific default learning rate is recommended for the Adam optimiser. | none | ✅ |
| N5 | How many layers does ResNet-50 have? | I don't know: residual connections are covered, ResNet-50 is not. | I don't know the book does not cover it. | none | ✅ |
| N6 | What is the BLEU score used for in machine translation? | I don't know (not in the book). | I don't know; the book does not cover what the BLEU score is used for. | none | ✅ |
