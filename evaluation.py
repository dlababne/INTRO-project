# -*- coding: utf-8 -*-
#evaluation
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,

)

result=[]

def evaluate_model(y_test, y_pred, modelname):
  accuracy = accuracy_score(y_test, y_pred)
  precision = precision_score(y_test, y_pred,pos_label="spam",zero_division=0)
  recall = recall_score(y_test, y_pred,pos_label="spam",zero_division=0)
  f1 = f1_score(y_test, y_pred,pos_label="spam",zero_division=0)


  print("Model : ", modelname)
  print("Accuracy : ", accuracy)
  print("Precision : ", precision)
  print("Recall : ", recall)
  print("F1 Score : ", f1)

  result.append({
    "Model":modelname,
    "Accuracy":accuracy,
    "Precision":precision,
    "Recall":recall,
    "F1 Score":f1,
    })


#Naive bayes
y_pred_nb = nb_model.predict(X_test_tfidf)
evaluate_model(y_test, y_pred_nb, "Naive Bayes")
#logistic regression
y_pred_lr = lr_model.predict(X_test_tfidf)
evaluate_model(y_test, y_pred_lr, "Logistic Regression")
#SVM
y_pred_svm = svm_model.predict(X_test_tfidf)
evaluate_model(y_test, y_pred_svm, "SVM")


result_df = pd.Dataframe(result)
print("\nModel Comparison: ")
print(result_df)


print("\nModel evaluation completed successfully!")
print("All models have been evaluated and compared.")
