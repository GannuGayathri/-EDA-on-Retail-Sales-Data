#CRISP-[MQ]-Cross Industry Standard Process for Machine Learning Quality
#6 stages:
    #1.Business and data understanding
    #2.Data preparation
    #2.1 exploratory data analysis
    #2.2 data cleaning
    #2.3 feature engineering
    #3. Model Building
    #4.evaluation
    #5.deployment
    #6.monitoring and maintanance
#=====================================RETAIL SALES====================================#
#Exploratory Data Analysis
import pandas as pd #Used for Data Manupulation
#Reads the Dataset
sales_data = pd.read_(r"C:/Users/HP/Downloads/retail_sales_dataset.csv")


#Display the shape of the Data
sales_data.shape
#Displays the Top Records
sales_data.head()
#Display the Bottom Records
sales_data.tail()
#Displays the number of rows, index
sales_data.info()
#Displays discriptive statistics and wont work for non-numeric columns
sales_data.describe()

#first moment business decisions(Returns the center value of the data)
#Display the center value
print("Mean") 
sales_data.TransactionID.mean()
sales_data.Date.mean()
sales_data.CustomerID.mean()
sales_data.Age.mean()
sales_data.Quantity.mean()
sales_data.PriceperUnit.mean()
sales_data.TotalAmount.mean()

#Displays Middle Most Value
print("Median")
sales_data.TransactionID.median()
sales_data.Date.median()
sales_data.CustomerID.median()
sales_data.Age.median()
sales_data.Quantity.median()
sales_data.PriceperUnit.median()
sales_data.TotalAmount.median()

#Displays Most Frequently occured value
print("Mode")
sales_data.TransactionID.mode()
sales_data.Date.mode()
sales_data.CustomerID.mode()
sales_data.Gender.mode()
sales_data.Age.mode()
sales_data.ProductCategory.mode()
sales_data.Quantity.mode()
sales_data.PriceperUnit.mode()
sales_data.TotalAmount.mode()

#second moment Business Decision(Spread from the center)
# Variance Doesn't show the actual spread
print("Variance")
sales_data.TransactionID.var()
sales_data.Date.var()
sales_data.CustomerID.var()
sales_data.Age.var()
sales_data.Quantity.var()
sales_data.PriceperUnit.var()
sales_data.TotalAmount.var()

#Displays the square root of variance
print("Standard Deviation")
sales_data.TransactionID.std()
sales_data.Date.std()
sales_data.CustomerID.std()
sales_data.Age.std()
sales_data.Quantity.std()
sales_data.PriceperUnit.std()
sales_data.TotalAmount.std()

#Difference Between minimum and maximum values
print("Range")
max(sales_data.Age)-min(sales_data.Age)
max(sales_data.Quantity)-min(sales_data.Quantity)
max(sales_data.PriceperUnit)-min(sales_data.PriceperUnit)
max(sales_data.TotalAmount)-min(sales_data.TotalAmount)

#Third moment Business Decision(Direction of spread of business)
# Skewness is of 3 types
# 1. Positive Skew(Right Skew)-When long tail is at right side
# 2. Negative Skew(Left Skew)-when long tail is at left side
# 3. N0 skew- when data is normally distributed
print("skewness")
sales_data.Age.skew()
sales_data.Quantity.skew()
sales_data.PriceperUnit.skew()
sales_data.TotalAmount.skew()

#Fourth moment Business Decision(Captures the peakedness of the Distribution)
# Kurtosis is of 3 types
# 1. Positive Kurtosis- If the peak is sharp & data is concentrated at single point
# 2. Negative Kurtosis-If peak is wide and data is not concentrated at single pont
# 3. It Represents Normal Distribution
print("Kurtosis")
sales_data.Age.kurtosis()
sales_data.Quantity.kurtosis()
sales_data.PriceperUnit.kurtosis()
sales_data.TotalAmount.kurtosis()

#========Graphical Representation==========
#importing necessary Packages
import pandas as pd
import matplotlib.pyplot as plt # It is the basic package used for data visualization
import seaborn as sns #It is an advanced package,Built on top of matplotlib

#Reading the dataset
sales_data=pd.read_csv(r"C:/Users/HP/Downloads/retail_sales_dataset.csv")
   
#Univariate plots
# 1.Univarieate-visiualizing single column at a time
# 2.Bivarieate-Two columns at a time

#Histogram for data distribution #we visualization understand data distribution
plt.hist(sales_data.Age)
plt.hist(sales_data.Quantity)
plt.hist(sales_data.PriceperUnit)
plt.hist(sales_data.TotalAmount)

#Boxplot is used to Display outlayers
# Lower limit[Q1]=Q1-1.5(IQR)
# Higher limit[Q2]=Q3+1.5(IQR)
# IQR=Q3-Q1
plt.boxplot(sales_data.Age)
plt.boxplot(sales_data.Quantity)
plt.boxplot(sales_data.PriceperUnit)
plt.boxplot(sales_data.TotalAmount)

#Scatter plot is used to understand the relation between 2 variables
# The strength of the scatter plot lies on the distance between the plots
# If r>0.85 Strength is strong
# If r<0.4 Strength is weak
# If r lies between 0.4 to 0.85 strength is moderate
plt.figure(figsize=(10,8))#set figure size
plt.scatter(x=sales_data.Quantity,y=sales_data.TotalAmount,color="Blue")
plt.xlabel("Quantity") #x-Axis
plt.ylabel("TotalAmount") #y-Axis
plt.show()

plt.figure(figsize=(10,8))#set figure size
plt.scatter(x=sales_data.Quantity,y=sales_data.Age,color="Blue")
plt.xlabel("Quantity") #x-Axis
plt.ylabel("Age") #y-Axis
plt.show()

plt.figure(figsize=(10,8))#set figure size
plt.scatter(x=sales_data.Quantity,y=sales_data.PriceperUnit,color="Blue")
plt.xlabel("Quantity") #x-Axis
plt.ylabel("PriceperUnit") #y-Axis
plt.show()

plt.figure(figsize=(10,8))#set figure size
plt.scatter(x=sales_data.Age,y=sales_data.PriceperUnit,color="Blue")
plt.xlabel("Age") #x-Axis
plt.ylabel("PriceperUnit") #y-Axis
plt.show()

plt.figure(figsize=(10,8))#set figure size
plt.scatter(x=sales_data.Age,y=sales_data.TotalAmount,color="Blue")
plt.xlabel("Age") #x-Axis
plt.ylabel("TotalAmount") #y-Axis
plt.show()

plt.figure(figsize=(10,8))#set figure size
plt.scatter(x=sales_data.PriceperUnit,y=sales_data.TotalAmount,color="Blue")
plt.xlabel("PriceperUnit") #x-Axis
plt.ylabel("TotalAmount") #y-Axis
plt.show()

#data cleaning-5-sub-phases
   #1.Handling Duplicates
   #2.OuterLayer Treatment/Treating the outlayers
   #3.Dummy variable craetion/encoding
   #4.Handling missing values
   #5.Feature scaling/Feature shrinking
#Importing necessary Packages

import pandas as pd
#Finding duplicates rows in the DataFrame
duplicate=sales_data.duplicated()
#Identifies Whether they are duplicates or not
duplicate
#counting the total number of duplicate row
total_duplicates=sum(duplicate)
total_duplicates
#Removing duplicates rows from the dataframe
data_first=sales_data.drop_duplicates()
data_first

#outlayer Treatment
#outlayer treatmet can significantly affect model performance
#Handling outlayer ensures
#Importng necessary libraries

import pandas as pd
#To calculate complex mathematical problems
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df= pd.read_csv(r"C:/Users/HP/Downloads/retail_sales_dataset.csv")
plt.boxplot(df.Age)
plt.boxplot(df.Quantity)
plt.boxplot(df.PriceperUnit)
plt.boxplot(df.TotalAmount)

#winsorization
#pip install feature-engine
from feature_engine.outliers import Winsorizer
#IQR method for Winsorization
winsor = Winsorizer(capping_method='iqr', tail='both', fold=1.5, variables=['Age'])
df['Age_IQR'] = winsor.fit_transform(df[['Age']]).ravel()
sns.boxplot(df['Age_IQR'])
plt.show()
winsor = Winsorizer(capping_method='iqr', tail='both', fold=1.5, variables=['Quantity'])
df['Quantity_IQR'] = winsor.fit_transform(df[['Quantity']]).ravel()
sns.boxplot(df['Quantity_IQR'])
plt.show()
winsor = Winsorizer(capping_method='iqr', tail='both', fold=1.5, variables=['PriceperUnit'])
df['PriceperUnit_IQR'] = winsor.fit_transform(df[['PriceperUnit']]).ravel()
sns.boxplot(df['PriceperUnit_IQR'])
plt.show()
winsor = Winsorizer(capping_method='iqr', tail='both', fold=1.5, variables=['TotalAmount'])
df['TotalAmount_IQR'] = winsor.fit_transform(df[['TotalAmount']]).ravel()
sns.boxplot(df['TotalAmount_IQR'])
plt.show()

#creating the Boxplot to visualize the distribution
#pypi-centralized repository
#If feature_engine is not found go to the console and type pip install feature_engine
#DUMY VARIABLES-converting non-numeric to numeric
#importing necessary packages

import pandas as pd
df= pd.read_csv(r"C:/Users/HP/Downloads/retail_sales_dataset.csv")
#dropping make ,model
df.drop(['label'],axis=1,inplace=True)
#Creating dummy variables for categorial columns
df_new=pd.get_dummies(df)
df_new_1=pd.get_dummies(df,drop_first=True)


#HANDLING MISSING VALUES
#importing necessary libraries
import pandas as pd
import numpy as np
df= pd.read_csv(r"C:/Users/HP/Downloads/retail_sales_dataset.csv")
#Displaying the dataset information
df.info()
#Checking for the count of missing values
print(df.isna().sum())
from sklearn.impute import SimpleImputer

#Mean Imputation

mean_imputer=SimpleImputer(missing_values=np.nan,strategy='mean')
df["Age"]=mean_imputer.fit_transform(df[["Age"]]).ravel()
df["Age"].isna().sum()
mean_imputer=SimpleImputer(missing_values=np.nan,strategy='mean')
df["Quantity"]=mean_imputer.fit_transform(df[["Quantity"]]).ravel()
df["Quantity"].isna().sum()
mean_imputer=SimpleImputer(missing_values=np.nan,strategy='mean')
df["PriceperUnit"]=mean_imputer.fit_transform(df[["PriceperUnit"]]).ravel()
df["PriceperUnit"].isna().sum()
mean_imputer=SimpleImputer(missing_values=np.nan,strategy='mean')
df["TotalAmount"]=mean_imputer.fit_transform(df[["TotalAmount"]]).ravel()
df["TotalAmount"].isna().sum()

#Median Imputation

median_imputer=SimpleImputer(missing_values=np.nan,strategy='median')
df["Age"]=median_imputer.fit_transform(df[["Age"]]).ravel()
df["Age"].isna().sum()
median_imputer=SimpleImputer(missing_values=np.nan,strategy='median')
df["Quantity"]=median_imputer.fit_transform(df[["Quantity"]]).ravel()
df["Quantity"].isna().sum()
median_imputer=SimpleImputer(missing_values=np.nan,strategy='median')
df["PriceperUnit"]=median_imputer.fit_transform(df[["PriceperUnit"]]).ravel()
df["PriceperUnit"].isna().sum()
median_imputer=SimpleImputer(missing_values=np.nan,strategy='median')
df["TotalAmount"]=median_imputer.fit_transform(df[["TotalAmount"]]).ravel()
df["TotalAmount"].isna().sum()

#Mode Imputation

mode_imputer=SimpleImputer(missing_values=np.nan,strategy='most_frequent')
df["Gender"]=mode_imputer.fit_transform(df[["Gender"]]).ravel()
df["Gender"].isna().sum()
df["ProductCategory"]=mode_imputer.fit_transform(df[["ProductCategory"]]).ravel()
df["ProductCategory"].isna().sum()

#feature scaling(or) Feature Shrinking
#import necessary packages

import pandas as pd
data=pd.read_csv(r"C:/Users/HP/Downloads/retail_sales_dataset.csv")   
#Generating descriptive statistics  
des=data.describe()
data1=data.loc[:,['Age','Quantity','PriceperUnit','TotalAmount']]
#Standardization
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
#scaling the data using standardscaler
df_sales=scaler.fit_transform(data1)
#converting the scaled array back to a DataFrame
dataset_sales=pd.DataFrame(df_sales)
#Assigning the column names to the dataframe
# converting the scaled array back to a DataFrame
dataset_sales = pd.DataFrame(df_sales, columns=['Age','Quantity','PriceperUnit','TotalAmount'])

# descriptive stats
res_sales = data.describe()  # note the parentheses

# concatenate original and scaled data
scaled_data_sales = pd.concat([data.loc[:, ['Age','Quantity','PriceperUnit','TotalAmount']], dataset_sales], axis=1)

res_sales=scaled_data_sales.describe()

#normalization
from sklearn.preprocessing import MinMaxScaler
#initialise the minmaxscaler
minmaxScale=MinMaxScaler()
df_norm=minmaxScale.fit_transform(data1)
#converting the scaled array
dataset_norm=pd.DataFrame(df_norm)
dataset_norm.columns=['Age','Quantity','PriceperUnit','TotalAmount']
res_std=dataset_norm.describe()
scaled_data_norm=pd.concat([data.loc[:, ['Age','Quantity','PriceperUnit','TotalAmount']],dataset_norm],axis=1)
res_norm=scaled_data_norm.describe()
