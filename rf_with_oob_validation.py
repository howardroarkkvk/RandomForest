from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

iris=load_iris()
X_train,X_test,y_train,y_test=train_test_split(iris.data,iris.target,test_size=0.3,random_state=42)

rf=RandomForestClassifier(n_estimators=100,
                       oob_score=True, # enables, OOB validation
                       bootstrap=True, # this is required for OOB
                    random_state=42)

rf.fit(X_train,y_train)

print('OOB score of the random forest:',rf.oob_score_)

test_acc=rf.score(X_test,y_test) # it's like performing predict on X_test and comparing it with y_test....
print(f"Test Accuracy : {test_acc:.4f} ")