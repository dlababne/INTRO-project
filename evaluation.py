#evaluation
import pandas as pd
from methodology import nb_model, lr_model, svm_model
from processing_data import X_test_tfidf, y_test

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

result=[]

print("\n")
print("=" * 60)
print("             MODEL EVALUATION RESULTS")
print("=" * 60)
print("Evaluating three machine learning algorithms:")
print("1. Multinomial Naive Bayes")
print("2. Logistic Regression")
print("3. Support Vector Machine (SVM)")
print("=" * 60)

def evaluate_model(y_test, y_pred, modelname):
  print("\n" + "=" * 50)
  print(f"MODEL EVALUATION RESULTS: {modelname}")
  print("=" * 50)
  accuracy = accuracy_score(y_test, y_pred)
  precision = precision_score(y_test, y_pred,pos_label="spam",zero_division=0)
  recall = recall_score(y_test, y_pred,pos_label="spam",zero_division=0)
  f1 = f1_score(y_test, y_pred,pos_label="spam",zero_division=0)
  cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

  cm_df = pd.DataFrame(
    cm,
    index=["Actual Ham", "Actual Spam"],
    columns=["Predicted Ham", "Predicted Spam"]
  )
  
  
  print("Model : ", modelname)
  print("Accuracy : ", accuracy)
  print("Precision : ", precision)
  print("Recall : ", recall)
  print("F1 Score : ", f1)
  print("\nConfusion Matrix:")
  print(cm_df)
  
  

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


result_df = pd.DataFrame(result)
print("\nModel Comparison: ")
print(result_df)

best_model = result_df.loc[result_df["F1 Score"].idxmax()]

print("\nBest Performing Algorithm:")
print("Model:", best_model["Model"])
print("F1 Score:", best_model["F1 Score"])

print("\nModel evaluation completed successfully!")
print("All models have been evaluated and compared.")
