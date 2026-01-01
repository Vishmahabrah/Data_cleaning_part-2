#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# In[2]:


dataset_path=r"/Users/pritamkumarsaha/Downloads/House_price_pred/train.csv"
df=pd.read_csv(dataset_path)
df


# In[3]:


pd.set_option("display.max_columns",None)
pd.set_option("display.max_rows",None)


# In[4]:


df.shape


# In[5]:


df.head(6)


# In[6]:


df.tail(6)


# In[7]:


df.info()


# In[8]:


df.isnull().sum()


# In[9]:


missing_value_per=df.isnull().sum()/df.shape[0]*100
missing_value_per


# In[10]:


missing_value_clm_gre_20 = missing_value_per[missing_value_per>20].keys()
missing_value_clm_gre_20


# In[11]:


df2_drop_clm=df.drop(columns=missing_value_clm_gre_20)


# In[12]:


df2_drop_clm.shape


# In[13]:


dr3_num = df2_drop_clm.select_dtypes(include=["int64","float64"])
dr3_num.head()


# In[18]:


plt.figure(figsize=(25,25))
sns.heatmap(dr3_num.isnull())
plt.show()


# In[19]:


dr3_num[dr3_num.isnull().any(axis=1)]


# In[20]:


dr3_num.isnull().sum()


# In[22]:


missing_num_var=[var for var in dr3_num.columns
                if dr3_num[var].isnull().sum()>0]
missing_num_var


# In[23]:


plt.figure(figsize=(10,10))
sns.set()


# In[26]:


for i, var in enumerate(missing_num_var):
 plt.subplot(2,2,i+1)
 sns.displot(dr3_num[var],bins=20,kde_kws={'linewidth':5,'color':'#DC143C'})


# In[31]:


df4_num_mean=dr3_num.fillna(dr3_num.fillna(dr3_num.mean()))
df4_num_mean.isnull().sum().sum()


# In[58]:


plt.figure(figsize=(25,25))
sns.set()
for i, var in enumerate(missing_num_var):
    plt.subplot(2,2,i+1)
    sns.displot(dr3_num[var],bins=20,kde_kws={'linewidth':8,'color':'red'},label='original')
    sns.displot(df4_num_mean[var],bins=20,kde_kws={'linewidth':5,'color':'green'},label="mean")
    plt.legend()


# In[37]:


df5_num_median=dr3_num.fillna(dr3_num.median())
df5_num_median.isnull().sum().sum()


# In[45]:


plt.figure(figsize=(10,10))
sns.set()
for i,var in enumerate(missing_num_var):
    plt.subplot(2,2,i+1)
    sns.displot(dr3_num[var],kde_kws={'linewidth':8,'color':'red'},label='original')
    sns.displot(df4_num_mean[var],kde_kws={'linewidth':5,'color':'green'},label='mean')
    sns.displot(df5_num_median[var],kde_kws={'linewidth':3,'color':'k'},label='median')
plt.legend()



# In[54]:


for i, var in enumerate(missing_num_var):
    plt.figure(figsize=(10,10))
    
    plt.subplot(3, 1, 1)
    sns.boxplot(x=df[var])
    plt.title(f"Original: {var}")
    
    plt.subplot(3, 1, 2)
    sns.boxplot(x=df4_num_mean[var])
    plt.title(f"Mean Imputed: {var}")
    
    plt.subplot(3, 1, 3)
    sns.boxplot(x=df5_num_median[var])
    plt.title(f"Median Imputed: {var}")
    
   # plt.tight_layout()
    plt.show()


# In[56]:


df_concat=pd.concat([dr3_num[missing_num_var],
                     df4_num_mean[missing_num_var],
                     df5_num_median[missing_num_var]],axis=1)


# In[57]:


df_concat[df_concat.isnull().any(axis=1)]


# In[ ]:




