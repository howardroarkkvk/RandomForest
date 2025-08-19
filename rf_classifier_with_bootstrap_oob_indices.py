from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import tree

iris=load_iris()
X=iris.data # gives the data with the source features
y=iris.target # gives the data of the target feature.

print(X,X.shape)
print(y,y.shape)

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)
print(X_train.shape,y_train.shape)
print(X_test.shape,y_test.shape)

model=RandomForestClassifier(n_estimators=100,max_depth=1,max_features='sqrt',bootstrap=True,random_state=42)
model.fit(X_train,y_train)

y_pred=model.predict(X_test)

accuracy=accuracy_score(y_test,y_pred)
print(f'Accuracy - {accuracy:.2f}')

y_test_pred=np.c_[y_test,y_pred]
print(y_test_pred)

y_test_pred_df=pd.DataFrame(y_test_pred,columns=['y_test','y_pred'])


y_test_pred_df['comparsion']=y_test==y_pred
print(y_test_pred_df)
print("Feature Importances", model.feature_importances_)


# In the multilabel case with binary label indicators:

# >>> import numpy as np
# >>> accuracy_score(np.array([[0, 1], [1, 1]]), np.ones((2, 2)))
# 0.5

print(model.estimators_[:3])
n_samples=X_train.shape[0]

for i , est in enumerate(model.estimators_[:3]):
    seed=est.random_state # here to create random state an integer is used, that integer is fetched....
    rng=np.random.RandomState(seed) # that integer is used to create the random number generator object with the seed provided...
    sample_indices=rng.randint(0,n_samples,size=n_samples)
    print('sample indices:\n',np.sort(sample_indices))
    unique_indices=np.unique(sample_indices)
    print('Unique indices:\n',unique_indices)
    oob_indices=np.setdiff1d(np.arange(n_samples),unique_indices)
    print('OOB indices:\n',oob_indices)


fig,axes=plt.subplots(1,1,figsize=(20,5),dpi=120)
for i, estimator in enumerate(model.estimators_[:1]):
    tree.plot_tree(estimator,feature_names=iris.feature_names,class_names=iris.target_names,filled=True)#,ax=axes[i]
    axes.set_title(f'Tree {i+1}')#axes[i]

plt.tight_layout()
plt.show()