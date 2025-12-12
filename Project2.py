import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler,MinMaxScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
#=================Initial Exploration================
df = sns.load_dataset("titanic")
print("\n FIRST 5 ROWS:")
print(df.head())
print("\nInformations :")
print(df.info())
print("\nStatistiques descriptives :")
print(df.describe(include='all'))
print("\nValeurs manquantes :")
print(df.isnull().sum())
numerical_cols = ['age','sibsp','parch', 'fare']
for col in numerical_cols:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col],kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()

categorical_cols = ['survived','pclass','sex','embarked','class','who','adult_male', 'deck','embark_town','alive','alone']

for col in categorical_cols:
    plt.figure(figsize=(6,4))
    sns.countplot(x=df[col])
    plt.title(f"Distribution of {col}")
    plt.show()


num_cols = ['survived','pclass','age','sibsp','parch','fare']

corr = df[num_cols].corr()
print(corr['survived'])
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.show()


#================Data Cleaning===============
df_clean = df.copy()
df_clean['age']=df_clean['age'].fillna(df_clean['age'].mean())
df_clean['deck']=df_clean['deck'].fillna(df_clean['deck'].mode()[0])
df_clean['embarked']=df_clean['embarked'].fillna(df_clean['embarked'].mode()[0])
df_clean['embark_town']=df_clean['embark_town'].fillna(df_clean['embark_town'].mode()[0])

duplicates = df_clean.duplicated().sum()
print(f'Duplicates: {duplicates}')
df_clean = df_clean.drop_duplicates()
print(f"Removed {duplicates} duplicates")
df_clean.drop(columns=['deck', 'embark_town', 'alive', 'who', 'adult_male'], inplace=True)
#==================Feature Engineering===================

df_clean['FamilySize'] = df_clean['sibsp'] + df_clean['parch'] + 1
df_clean['IsAlone'] = df_clean['FamilySize'] == 1
df_clean['AgeGroup'] = pd.cut(df_clean['age'],bins=[0, 12, 19, 50, 100],labels=['child', 'teen', 'adult', 'senior'])
df_clean.drop(columns=['class', 'alone',], inplace=True)

#===============Categorical Encoding================
Q1 = df_clean['fare'].quantile(0.25)
Q3 = df_clean['fare'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df_clean = df_clean[(df_clean['fare'] >= lower_bound) & (df_clean['fare'] <= upper_bound)]
#=========Outlier Handling=============
df_clean['FareLog'] = np.log1p(df_clean['fare'])
df_clean.drop(columns=['fare'], inplace=True)
#====================Scaling / Normalization================
numeric_standard = ['age', 'FareLog']
numeric_minmax = ['sibsp', 'parch', 'FamilySize']

categorical_cols = ['sex', 'embarked', 'pclass', 'AgeGroup', 'IsAlone']

preprocessor = ColumnTransformer(
    transformers=[
        ('standard', StandardScaler(), numeric_standard),
        ('minmax', MinMaxScaler(), numeric_minmax),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)

    ]
)
#==============Train/Test split==================
X = df_clean.drop(columns=['survived'])
y = df_clean['survived']
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

#==================Modeling==============
pipe_lr = Pipeline([
    ('pre', preprocessor),
    ('clf', LogisticRegression(max_iter=500, random_state=42))
])

pipe_knn = Pipeline([
    ('pre', preprocessor),
    ('clf', KNeighborsClassifier(n_neighbors=5))
])

pipe_lr.fit(X_train, y_train)
pipe_knn.fit(X_train, y_train)

y_pred_lr = pipe_lr.predict(X_test)
y_pred_knn = pipe_knn.predict(X_test)

#=============================Evaluation=================
acc_lr = accuracy_score(y_test, y_pred_lr)
acc_knn = accuracy_score(y_test, y_pred_knn)

print("\n===== Accuracy =====")
print(f"Logistic Regression Accuracy: {acc_lr:.4f}")
print(f"KNN Accuracy: {acc_knn:.4f}")

print("\n===== Confusion Matrix: Logistic Regression =====")
print(confusion_matrix(y_test, y_pred_lr))

print("\n===== Confusion Matrix: KNN =====")
print(confusion_matrix(y_test, y_pred_knn))

print("\n===== Classification Report: Logistic Regression =====")
print(classification_report(y_test, y_pred_lr))

print("\n===== Classification Report: KNN =====")
print(classification_report(y_test, y_pred_knn))


print("\n================ Model Comparison ================")
if acc_lr > acc_knn:
    print(f" Logistic Regression performs better with accuracy {acc_lr:.4f}.")
elif acc_knn > acc_lr:
    print(f" KNN performs better with accuracy {acc_knn:.4f}.")
else:
    print(f" Both models have identical accuracy: {acc_lr:.4f}.")