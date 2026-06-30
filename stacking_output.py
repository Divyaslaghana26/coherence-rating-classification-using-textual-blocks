Python 3.13.5 (tags/v3.13.5:6cb20a2, Jun 11 2025, 16:15:46) [MSC v.1943 64 bit (AMD64)] on win32
Enter "help" below or click "Help" above for more information.
>>> 
= RESTART: C:\Users\Divya Rangumudri\Downloads\SEM-4\ML\stacking_classifier.py =

Loading PCA98 dataset...
Dataset Shape : (4197, 421)

Training Stacking Classifier...

========== STACKING CLASSIFIER RESULT ==========

Dataset Used : PCA 98%

Base Models :
1. Random Forest
2. Extra Trees
3. SVM
4. MLP

Meta Classifier : Logistic Regression

Stacking Accuracy : 0.7548

===== CLASSIFICATION REPORT =====
              precision    recall  f1-score   support

           1       0.67      0.71      0.69       295
           2       0.62      0.63      0.63       261
           3       0.99      0.92      0.95       284

    accuracy                           0.75       840
   macro avg       0.76      0.75      0.76       840
weighted avg       0.76      0.75      0.76       840

