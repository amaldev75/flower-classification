import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

df=pd.read_csv("dataset/iris.csv")
# print(df.head())
# print(df.shape)
# print(df.columns)
x=df[["SepalLengthCm",
      "SepalWidthCm",
      "PetalLengthCm",
      "PetalWidthCm"]]
y=df["Species"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

# model = LogisticRegression()

# model.fit(x_train,y_train)
# y_pred=model.predict(x_test)
# print("Accuracy: ",accuracy_score(y_test,y_pred))

# print(confusion_matrix(y_test,y_pred))
# print(classification_report(y_test,y_pred))
models = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC()
}


best_model = None
best_accuracy = 0


for name, model in models.items():

    model.fit(x_train, y_train)

    prediction = model.predict(x_test)

    accuracy = accuracy_score(y_test, prediction)

    print(name)
    print("Accuracy:", accuracy)
    print()


    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model


with open("model/flower_model.pkl", "wb") as file:
    pickle.dump(best_model, file)


print("Best model saved successfully")