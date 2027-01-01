# -*- coding: utf-8 -*-
#evaluation
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from google.colab import drive
drive.mount('/content/drive')

df = pd.read_csv('data/SMS_Spam_Collection (1).csv')

df.head()

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,

)

def evaluate_model(y_test, y_pred, modelname):
  accuracy = accuracy_score(y_test, y_pred)
  precision = precision_score(y_test, y_pred,pos_label="spam")
  recall = recall_score(y_test, y_pred,pos_label="spam")
  f1 = f1_score(y_test, y_pred,pos_label="spam")


  print("Model : ", modelname)
  print("Accuracy : ", accuracy)
  print("Precision : ", precision)
  print("Recall : ", recall)
  print("F1 Score : ", f1)

#Naive bayes
y_pred_nb = nb_model.predict(X_test_tfidf)
evaluate_model(y_test, y_pred_nb, "Naive Bayes")
#logistic regression
y_pred_lr = lr_model.predict(X_test_tfidf)
evaluate_model(y_test, y_pred_lr, "Logistic Regression")
#SVM
y_pred_svm = svm_model.predict(X_test_tfidf)
evaluate_model(y_test, y_pred_svm, "SVM")

result=[]

result.append({
    "Model":model_name,
    "Accuracy":accuracy,
    "Precision":precision,
    "Recall":recall,
    "F1 Score":f1,
})
#

result_df=pd.DataFrame(result)
result_df
print("\nModel evaluation completed successfully!")
print("All models have been evaluated and compared.")
