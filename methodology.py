from processing_data import X_train_tfidf, X_test_tfidf, y_train, y_test
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

print("\n========== STEP 12: MULTINOMIAL NAIVE BAYES ==========")

nb_model = MultinomialNB()

nb_model.fit(X_train_tfidf, y_train)

y_pred_nb = nb_model.predict(X_test_tfidf)

print("Naive Bayes training completed successfully!")
print("First five predictions:")
print(y_pred_nb[:5])

print("\n========== STEP 13: LOGISTIC REGRESSION ==========")

lr_model = LogisticRegression()

lr_model.fit(X_train_tfidf, y_train)

y_pred_lr = lr_model.predict(X_test_tfidf)

print("Logistic Regression training completed successfully!")
print("First five predictions:")
print(y_pred_lr[:5])

print("\n========== STEP 14: SUPPORT VECTOR MACHINE ==========")

svm_model = SVC(kernel='linear')

svm_model.fit(X_train_tfidf, y_train)

y_pred_svm = svm_model.predict(X_test_tfidf)

print("SVM training completed successfully!")
print("First five predictions:")
print(y_pred_svm[:5])
