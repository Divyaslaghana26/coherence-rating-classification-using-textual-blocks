Python 3.13.5 (tags/v3.13.5:6cb20a2, Jun 11 2025, 16:15:46) [MSC v.1943 64 bit (AMD64)] on win32
Enter "help" below or click "Help" above for more information.

====== RESTART: C:\Users\Divya Rangumudri\Downloads\SEM-4\ML\var_95_98.py ======

========== LOADING DATA ==========
Original Dataset Shape : (4197, 768)

Creating PCA 95 dataset...
PCA 95 Dataset Shape : (4197, 276)

Creating PCA 98 dataset...
PCA 98 Dataset Shape : (4197, 421)

========== TRAINING ORIGINAL ==========
Training: KNN
Training: Logistic Regression
Training: SVM
Training: Linear SVM
Training: Decision Tree
Training: Random Forest
Training: Extra Trees
Training: Gradient Boosting
Training: AdaBoost
Training: Naive Bayes
Training: MLP
Training: SGD

========== TRAINING PCA 95 ==========
Training: KNN
Training: Logistic Regression
Training: SVM
Training: Linear SVM
Training: Decision Tree
Training: Random Forest
Training: Extra Trees
Training: Gradient Boosting
Training: AdaBoost
Training: Naive Bayes
Training: MLP
Training: SGD

========== TRAINING PCA 98 ==========
Training: KNN
Training: Logistic Regression
Training: SVM
Training: Linear SVM
Training: Decision Tree
Training: Random Forest
Training: Extra Trees
Training: Gradient Boosting
Training: AdaBoost
Training: Naive Bayes
Training: MLP
Training: SGD

========== FINAL PCA COMPARISON ==========
                  Model  Original Accuracy  PCA95 Features  PCA95 Accuracy  PCA95 Change  PCA98 Features  PCA98 Accuracy  PCA98 Change
0                   KNN             0.5619             276          0.5643        0.0024             421          0.5667        0.0048
1   Logistic Regression             0.6214             276          0.5393       -0.0821             421          0.5571       -0.0643
2                   SVM             0.5214             276          0.6810        0.1595             421          0.6881        0.1667
3            Linear SVM             0.6214             276          0.5440       -0.0774             421          0.5536       -0.0679
4         Decision Tree             0.6964             276          0.6845       -0.0119             421          0.6833       -0.0131
5         Random Forest             0.7333             276          0.7714        0.0381             421          0.7595        0.0262
6           Extra Trees             0.7798             276          0.7726       -0.0071             421          0.7571       -0.0226
7     Gradient Boosting             0.6774             276          0.6845        0.0071             421          0.7083        0.0310
8              AdaBoost             0.5238             276          0.5095       -0.0143             421          0.4893       -0.0345
9           Naive Bayes             0.4417             276          0.5393        0.0976             421          0.5488        0.1071
10                  MLP             0.7333             276          0.7405        0.0071             421          0.7345        0.0012
11                  SGD             0.5845             276          0.5036       -0.0810             421          0.5202       -0.0643

Comparison table saved as:
final_model_comparison.csv

========== BEST MODELS ==========
Best Original Model : Extra Trees 0.7798
Best PCA95 Model : Extra Trees 0.7726
Best PCA98 Model : Random Forest 0.7595
