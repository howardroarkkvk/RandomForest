from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import tree
import os
from sklearn.tree import export_graphviz
import subprocess
from PIL import Image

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


fpath=r'D:\DataFiles\machine_learning\random_forest'
os.makedirs(os.path.join(fpath,'rf_trees'),exist_ok=True)

png_files=[]

# this process is used to create the .dot file and convert it to .png file...
for i,estimator in enumerate(model.estimators_):
    dot_path=os.path.join(fpath,f'rf_trees/tree_{i}.dot')
    png_path=os.path.join(fpath,f'rf_trees/tree_{i}.png')
    export_graphviz(estimator,out_file=dot_path,feature_names=iris.feature_names,class_names=iris.target_names,filled=True,rounded=True,special_characters=True)
    subprocess.run(["dot","-Tpng",dot_path,"-o",png_path],check=True)
    png_files.append(png_path)


# this process it to create pdfs of png files created in the above step

images=[Image.open(p) for p in png_files]#convert('RGB')
print(images)
pdf_path=os.path.join(fpath,'rf_trees/all_trees_1.pdf')
images[0].save(pdf_path,save_all=True,append_images=images[1:])







