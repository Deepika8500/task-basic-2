# Fake News Detection

Classifies short political statements as true or false using TF-IDF text features and a Logistic Regression model.

## Dataset source
`train.csv`, `valid.csv` and `test.csv` from the Slash Mark starter code (statements from the public LIAR dataset, labelled true or false).

## Method
1. Cleaned the data: `valid.csv` had duplicated rows, a repeated header row and missing labels; labels were in two formats; 4 training statements had conflicting labels.
2. Lowercased text and removed punctuation.
3. Explored class balance, statement length and the most important words per class.
4. TF-IDF features (words and word pairs). Compared Logistic Regression, Linear SVM and Naive Bayes on the validation set.
5. Tuned the regularisation strength `C` on the validation set.
6. Evaluated once on the test set with accuracy, precision, recall and a confusion matrix.

## Results
| Model | Test accuracy |
|---|---|
| Always guess the most common class | 54.2% |
| TF-IDF (words + pairs) + Logistic Regression | **62.4%** |

## Insights
- After cleaning: 10,223 training, 1,284 validation and 2,551 test statements.
- Logistic Regression beat Naive Bayes and Linear SVM in every setting; keeping stop words and adding word pairs helped.
- The model finds true statements more easily than false ones (recall 0.81 against 0.41).
- Figures and comparisons ("percent", "million", "average") point to true; names of politicians and hot topics point to false.
- The model learns wording and topic, not facts, so it cannot verify a claim.

## Charts
![Class balance and length](eda.png)
![Top words](top_words.png)
![Model comparison](model_comparison.png)
![Confusion matrix](confusion_matrix.png)

## Run
    pip install pandas numpy matplotlib seaborn scikit-learn jupyter
    jupyter notebook fake_news_detection.ipynb
