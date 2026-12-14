#!/usr/bin/env python
# coding: utf-8

# In[1]:


import matplotlib.pyplot as plt


# In[144]:


import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


# In[3]:


import pandas as pd
import numpy as np
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


# In[4]:


transaction=pd.read_excel("Transaction.xlsx")
user = pd.read_excel("User.xlsx")
city = pd.read_excel("City.xlsx")
region = pd.read_excel("Region.xlsx")
continent = pd.read_excel("Continent.xlsx")
country = pd.read_excel("Country.xlsx")
type_data = pd.read_excel("Type.xlsx")
mode = pd.read_excel("Mode.xlsx")
item = pd.read_excel("Updated_Item.xlsx")


# In[5]:


datasets = {
    "Transaction": transaction,
    "User": user,
    "City": city,
    "Region": region,
    "Continent": continent,
    "Country": country,
    "Type": type_data,
    "Mode": mode,
    "Item": item
}


# In[6]:


for name, df in datasets.items():
    print("\nDataset:", name)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("-" * 50)


# In[7]:


for name, df in datasets.items():

    print("Dataset:", name)
    print("Shape:", df.shape)
    print("-" * 40)


# In[8]:


transaction.shape


# In[9]:


transaction.head()


# In[10]:


transaction.tail()


# In[11]:


transaction.sample(5)


# In[12]:


transaction.info()


# In[13]:


cleaned = {}
for name, df in datasets.items():
    cleaned[name] = df.copy()
print("Dataset copies created successfully!")


# In[14]:


for name, df in cleaned.items():

    print("\nDataset:", name)

    print(df.isnull().sum())


# In[15]:


for name, df in cleaned.items():

    total_missing = df.isnull().sum().sum()

    print(name, ":", total_missing)


# In[16]:


cleaned["User"][
    cleaned["User"]["CityId"].isnull()
]


# In[17]:


cleaned["User"]["CityId"] = (
    cleaned["User"]["CityId"].astype("Int64")
)


# In[18]:


cleaned["City"][
    cleaned["City"]["CityName"].isnull()
]


# In[19]:


cleaned["City"]["CityName"] = (
    cleaned["City"]["CityName"].fillna("Unknown")
)


# In[20]:


cleaned["Transaction"].isnull().sum()


# In[21]:


for name, df in cleaned.items():

    print(
        name,
        "Duplicate rows:",
        df.duplicated().sum()
    )


# In[22]:


for name in cleaned:

    cleaned[name] = (
        cleaned[name].drop_duplicates()
    )

print("Duplicate checking completed!")


# In[23]:


print(
    "Duplicate User IDs:",
    cleaned["User"]["UserId"].duplicated().sum()
)

print(
    "Duplicate Transaction IDs:",
    cleaned["Transaction"]["TransactionId"].duplicated().sum()
)

print(
    "Duplicate Attraction IDs:",
    cleaned["Item"]["AttractionId"].duplicated().sum()
)


# In[24]:


for name, df in cleaned.items():

    print("\nDataset:", name)

    print(df.dtypes)


# In[25]:


# Keep the original values
cleaned["Item"]["AttractionTypeId_Raw"] = (
    cleaned["Item"]["AttractionTypeId"].astype("string").str.strip()
)

# Extract numeric IDs separately
cleaned["Item"]["AttractionTypeId_Numeric"] = (
    pd.to_numeric(
        cleaned["Item"]["AttractionTypeId_Raw"],
        errors="coerce"
    ).astype("Int64")
)

# Extract text categories separately
cleaned["Item"]["AttractionType_Label"] = (
    cleaned["Item"]["AttractionTypeId_Raw"].where(
        cleaned["Item"]["AttractionTypeId_Numeric"].isna()
    )
)


# In[26]:


cleaned["Mode"]


# In[27]:


mode_mapping = dict(
    zip(
        cleaned["Mode"]["VisitModeId"],
        cleaned["Mode"]["VisitMode"]
    )
)

cleaned["Transaction"]["VisitMode_Label"] = (
    cleaned["Transaction"]["VisitMode"].map(mode_mapping)
)


# In[28]:


cleaned["Transaction"][
    ["VisitMode", "VisitMode_Label"]
].head(10)


# In[29]:


type_mapping = dict(
    zip(
        cleaned["Type"]["AttractionTypeId"],
        cleaned["Type"]["AttractionType"]
    )
)

def get_attraction_type(row):

    numeric_id = row["AttractionTypeId_Numeric"]

    if pd.notna(numeric_id):
        return type_mapping.get(int(numeric_id), "Unknown")

    return row["AttractionType_Label"]

cleaned["Item"]["AttractionType"] = (
    cleaned["Item"].apply(get_attraction_type, axis=1)
)


# In[30]:


invalid_month = cleaned["Transaction"][
    ~cleaned["Transaction"]["VisitMonth"].between(1, 12)
]

print("Invalid months:", len(invalid_month))


# In[31]:


print(
    cleaned["Transaction"]["VisitYear"].value_counts().sort_index()
)


# In[32]:


invalid_rating = cleaned["Transaction"][
    ~cleaned["Transaction"]["Rating"].between(1, 5)
]

print("Invalid ratings:", len(invalid_rating))


# In[33]:


cleaned["Transaction"]["Rating"].describe()


# In[34]:


# Check Transaction UserId
print(
    "Unmatched User IDs:",
    (~cleaned["Transaction"]["UserId"].isin(
        cleaned["User"]["UserId"]
    )).sum()
)

# Check Transaction AttractionId
print(
    "Unmatched Attraction IDs:",
    (~cleaned["Transaction"]["AttractionId"].isin(
        cleaned["Item"]["AttractionId"]
    )).sum()
)

# Check Transaction VisitMode
print(
    "Unmatched VisitMode IDs:",
    (~cleaned["Transaction"]["VisitMode"].isin(
        cleaned["Mode"]["VisitModeId"]
    )).sum()
)

# Check User CityId
print(
    "Unmatched City IDs:",
    (~cleaned["User"]["CityId"].dropna().isin(
        cleaned["City"]["CityId"]
    )).sum()
)


# In[35]:


import os

# Create output folder
os.makedirs("Cleaned_Tourism_Data", exist_ok=True)

# Save each dataset
for name, df in cleaned.items():

    df.to_excel(
        f"Cleaned_Tourism_Data/{name}_Cleaned.xlsx",
        index=False
    )

print("All cleaned datasets saved successfully!")


# In[36]:


# Access cleaned transaction data

transaction_df = cleaned["Transaction"].copy()

# Check the dataset
transaction_df.head()


# In[37]:


user_visits = transaction_df.groupby("UserId").agg(
    TotalVisits=("TransactionId", "count")
).reset_index()

user_visits.head()


# In[38]:


user_avg_rating = transaction_df.groupby("UserId").agg(
    AverageRating=("Rating", "mean")
).reset_index()

user_avg_rating.head()


# In[39]:


user_unique_attractions = transaction_df.groupby("UserId").agg(
    UniqueAttractions=("AttractionId", "nunique")
).reset_index()

user_unique_attractions.head()


# In[40]:


user_features = user_visits.merge(
    user_avg_rating,
    on="UserId",
    how="left"
)

user_features = user_features.merge(
    user_unique_attractions,
    on="UserId",
    how="left"
)

user_features.head()


# In[41]:


mode_df = cleaned["Mode"].copy()

transaction_df = transaction_df.merge(
    mode_df,
    left_on="VisitMode",
    right_on="VisitModeId",
    how="left",
    validate="many_to_one"
)

transaction_df.head()


# In[42]:


print(transaction_df.columns.tolist())


# In[43]:


mode_rating = transaction_df.groupby(
    ["UserId", "VisitModeId"]
).agg(
    AverageRatingByMode=("Rating", "mean")
).reset_index()

mode_rating.head()


# In[44]:


mode_mapping = dict(zip(
    cleaned["Mode"]["VisitModeId"],
    cleaned["Mode"]["VisitMode"]
))

transaction_df["VisitModeName"] = (
    transaction_df["VisitModeId"].map(mode_mapping)
)


# In[45]:


mode_rating = transaction_df.groupby(
    ["UserId", "VisitModeName"]
).agg(
    AverageRatingByMode=("Rating", "mean")
).reset_index()

mode_rating.head()


# In[46]:


print(mode_rating.shape)
print(mode_rating.head(10))


# In[47]:


print(transaction_df.columns.tolist())


# In[48]:


print(mode_rating.columns.tolist())


# In[49]:


print("TRANSACTION DATAFRAME:")
print(transaction_df.columns.tolist())

print("\nMODE RATING DATAFRAME:")
print(mode_rating.columns.tolist())

print("\nFIRST 5 ROWS:")
display(mode_rating.head())


# In[50]:


# Find the correct visit mode column
mode_col = next(
    (col for col in ["VisitMode", "VisitModeId", "VisitMode_x"]
     if col in transaction_df.columns),
    None
)

if mode_col is None:
    print("Visit mode column not found!")
else:
    mode_rating = transaction_df.groupby(
        ["UserId", mode_col]
    ).agg(
        AverageRatingByMode=("Rating", "mean")
    ).reset_index()

    print(mode_rating.head())


# In[51]:


mode_rating_pivot = mode_rating.pivot_table(
    index="UserId",
    columns=mode_col,
    values="AverageRatingByMode"
).reset_index()

display(mode_rating_pivot.head())


# In[52]:


from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

mode_encoded = le.fit_transform(
    transaction_df["VisitMode_y"].astype(str)
)

print(mode_encoded[:10])


# In[53]:


transaction_df = transaction_df.rename(
    columns={"VisitMode_y": "VisitMode_Name"}
)


# In[54]:


mode_encoded = le.fit_transform(
    transaction_df["VisitMode_Name"].astype(str)
)


# In[55]:


# Example One-Hot Encoding

mode_onehot = pd.get_dummies(
    transaction_df["VisitMode_Name"],
    prefix="Mode",
    dtype=int
)

mode_onehot.head()


# In[56]:


item_df = cleaned["Item"].copy()

attraction_encoded = pd.get_dummies(
    item_df["AttractionType"],
    prefix="Attraction",
    dtype=int
)

attraction_encoded.head()


# In[57]:


transaction_df = cleaned["Transaction"].copy()
user_df = cleaned["User"].copy()
city_df = cleaned["City"].copy()
country_df = cleaned["Country"].copy()
region_df = cleaned["Region"].copy()
continent_df = cleaned["Continent"].copy()
mode_df = cleaned["Mode"].copy()
type_df = cleaned["Type"].copy()
item_df = cleaned["Item"].copy()


# In[58]:


user_geo = user_df.merge(
    city_df[["CityId", "CityName"]],
    left_on="CityId",
    right_on="CityId",
    how="left",
    validate="many_to_one"
)

user_geo = user_geo.rename(
    columns={"CityName": "UserCity"}
)


# In[59]:


user_geo = user_geo.merge(
    country_df[["CountryId", "Country"]],
    on="CountryId",
    how="left",
    validate="many_to_one"
)

user_geo = user_geo.rename(
    columns={"Country": "UserCountry"}
)


# In[60]:


user_geo = user_geo.merge(
    region_df[["RegionId", "Region"]],
    on="RegionId",
    how="left",
    validate="many_to_one"
)

user_geo = user_geo.rename(
    columns={"Region": "UserRegion"}
)


# In[61]:


user_geo = user_geo.merge(
    continent_df[["ContinentId", "Continent"]],
    on="ContinentId",
    how="left",
    validate="many_to_one"
)

user_geo = user_geo.rename(
    columns={"Continent": "UserContinent"}
)


# In[62]:


user_geo.head()


# In[63]:


item_geo = item_df.merge(
    city_df[["CityId", "CityName", "CountryId"]].rename(
        columns={
            "CityId": "AttractionCityId",
            "CityName": "AttractionCity",
            "CountryId": "AttractionCountryId"
        }
    ),
    on="AttractionCityId",
    how="left",
    validate="many_to_one"
)


# In[64]:


item_geo = item_geo.merge(
    country_df[["CountryId", "Country"]].rename(
        columns={
            "CountryId": "AttractionCountryId",
            "Country": "AttractionCountry"
        }
    ),
    on="AttractionCountryId",
    how="left",
    validate="many_to_one"
)


# In[65]:


item_type_map = dict(
    zip(
        type_df["AttractionTypeId"],
        type_df["AttractionType"]
    )
)

item_geo["AttractionTypeName"] = (
    item_geo["AttractionTypeId_Numeric"]
    .map(item_type_map)
    .fillna(item_geo["AttractionType_Label"])
)


# In[66]:


item_geo.head()


# In[67]:


transaction_base = transaction_df.rename(
    columns={"VisitMode": "VisitModeId"}
)

transaction_base = transaction_base.merge(
    mode_df,
    on="VisitModeId",
    how="left",
    validate="many_to_one"
)

transaction_base = transaction_base.rename(
    columns={"VisitMode": "VisitModeName"}
)


# In[68]:


final_df = transaction_base.merge(
    user_geo,
    on="UserId",
    how="left",
    validate="many_to_one"
)


# In[69]:


final_df = final_df.merge(
    item_geo,
    on="AttractionId",
    how="left",
    validate="many_to_one"
)


# In[70]:


print("Final Dataset Shape:", final_df.shape)

print("\nColumns:")
print(final_df.columns.tolist())

print("\nFirst Five Records:")
display(final_df.head())


# In[71]:


print("Original transactions:", len(transaction_base))
print("Final transactions:", len(final_df))

print(
    "Missing attraction names:",
    final_df["Attraction"].isnull().sum()
)

print(
    "Missing visit modes:",
    final_df["VisitModeName"].isnull().sum()
)


# In[72]:


from sklearn.preprocessing import StandardScaler

# Select numerical features
numeric_features = [
    "TotalVisits",
    "UniqueAttractions"
]

# Create scaler
scaler = StandardScaler()

# Create a copy
scaled_features = user_features.copy()

# Apply scaling
scaled_features[numeric_features] = scaler.fit_transform(
    scaled_features[numeric_features]
)

print(scaled_features.head())


# In[73]:


print("Before Scaling:")

print(
    user_features[numeric_features].head()
)

print("\nAfter Scaling:")

print(
    scaled_features[numeric_features].head()
)


# In[74]:


from sklearn.preprocessing import MinMaxScaler

minmax = MinMaxScaler()

minmax_features = user_features.copy()

minmax_features[numeric_features] = minmax.fit_transform(
    minmax_features[numeric_features]
)

print(minmax_features.head())


# In[75]:


X = final_df.drop('Rating', axis=1)
y = final_df['Rating']


# In[77]:


x.select_dtypes(include=['object', 'string']).columns


# In[ ]:


x = pd.get_dummies(x, drop_first=True)


# In[ ]:


print("X shape:", x.shape)
print("Training shape:", X_train.shape)
print("Memory usage:")
print(x.memory_usage(deep=True).sum() / (1024**2), "MB")


# In[ ]:


print(x.columns.tolist())


# In[ ]:


# Select numerical columns
x = final_df.select_dtypes(include=['number'])

# Remove target column
x = x.drop(columns=['Rating'], errors='ignore')

y = final_df['Rating']


# In[ ]:


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.20,
    random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# In[ ]:


print(X_train_scaled.shape)
print(X_test_scaled.shape)


# In[ ]:


print(final_df.shape)


# In[ ]:


print(final_df.dtypes)


# In[ ]:


print(final_df.head(3))


# In[ ]:


print("Final Dataset Information")
print("=" * 40)

print("Shape:", final_df.shape)

print("\nMissing Values:")
print(final_df.isnull().sum())

print("\nDuplicate Rows:")
print(final_df.duplicated().sum())

print("\nData Types:")
print(final_df.dtypes)


# In[ ]:


assert len(final_df) == len(transaction_base)

assert final_df["TransactionId"].is_unique

print("Final dataset validation successful!")


# In[ ]:


import os

os.makedirs("Tourism_Final_Data", exist_ok=True)

# Save consolidated dataset
final_df.to_csv(
    "Tourism_Final_Data/Tourism_Consolidated.csv",
    index=False
)

# Save user features
user_features.to_csv(
    "Tourism_Final_Data/User_Features.csv",
    index=False
)

# Save attraction information
item_geo.to_csv(
    "Tourism_Final_Data/Attraction_Features.csv",
    index=False
)

print("All final datasets saved successfully!")


# In[ ]:


for col in transaction_df.columns:
    if 'mode' in col.lower():
        print(col)


# In[ ]:


transaction_df.columns = transaction_df.columns.str.strip()


# In[ ]:


print(transaction_df.head())


# In[ ]:


print(transaction.columns)
print(mode.columns)


# In[ ]:


print(transaction_df.columns.tolist())


# In[ ]:


print(mode.head())
print(mode.columns.tolist())


# In[78]:


print("Transaction DataFrame:")
print(transaction_df.shape)
print(transaction_df.columns.tolist())

print("\nMode DataFrame:")
print(mode.shape)
print(mode.columns.tolist())


# In[79]:


for col in transaction_df.columns:
    print(repr(col))


# In[80]:


[col for col in transaction_df.columns if 'visitmode' in col.lower().replace('_', '').replace(' ', '')]


# In[81]:


mode_col = [col for col in transaction_df.columns
            if 'visitmode' in col.lower().replace('_', '').replace(' ', '')][0]

mode_rating_pivot = transaction_df.pivot_table(
    index='UserId',
    columns=mode_col,
    values='Rating',
    aggfunc='mean'
).reset_index()


# In[82]:


mode_rating_pivot.head()


# In[83]:


mode_rating_pivot.shape


# In[ ]:





# In[ ]:





# In[84]:


import seaborn as sns

# Set visualization style
sns.set_style("whitegrid")

# Display all columns
pd.set_option("display.max_columns", None)

# Display up to 100 rows
pd.set_option("display.max_rows", 100)


# In[85]:


print(final_df.shape)
print(final_df.columns.tolist())


# In[86]:


final_df = pd.read_csv(
    "Tourism_Final_Data/Tourism_Consolidated.csv"
)


# In[87]:


display(final_df.head())

print("Rows:", final_df.shape[0])
print("Columns:", final_df.shape[1])


# In[88]:


final_df.info()


# In[89]:


final_df.describe()


# In[90]:


final_df.describe(include="object")


# In[91]:


final_df.isnull().sum().sort_values(ascending=False)


# In[92]:


print("Duplicate rows:", final_df.duplicated().sum())


# In[93]:


continent_visits = final_df["UserContinent"].value_counts()

print(continent_visits)


# In[94]:


plt.figure(figsize=(10, 5))

sns.barplot(
    x=continent_visits.index,
    y=continent_visits.values
)

plt.title("Tourist Visits by Continent")
plt.xlabel("Continent")
plt.ylabel("Number of Visits")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# In[95]:


continent_users = (
    final_df.groupby("UserContinent")["UserId"]
    .nunique()
    .sort_values(ascending=False)
)

print(continent_users)


# In[96]:


country_visits = (
    final_df["UserCountry"]
    .value_counts()
    .head(10)
)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=country_visits.values,
    y=country_visits.index
)

plt.title("Top 10 Countries by Tourist Visits")
plt.xlabel("Number of Visits")
plt.ylabel("Country")
plt.tight_layout()
plt.show()


# In[97]:


country_users = (
    final_df.groupby("UserCountry")["UserId"]
    .nunique()
    .sort_values(ascending=False)
    .head(10)
)

display(country_users)


# In[98]:


region_visits = (
    final_df["UserRegion"]
    .value_counts()
    .head(10)
)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=region_visits.values,
    y=region_visits.index
)

plt.title("Top 10 Regions by Tourist Visits")
plt.xlabel("Number of Visits")
plt.ylabel("Region")
plt.tight_layout()
plt.show()


# In[99]:


type_visits = (
    final_df["AttractionTypeName"]
    .value_counts()
)

print(type_visits)


# In[100]:


plt.figure(figsize=(10, 5))

sns.barplot(
    x=type_visits.values,
    y=type_visits.index
)

plt.title("Popularity of Attraction Types")
plt.xlabel("Number of Visits")
plt.ylabel("Attraction Type")
plt.tight_layout()
plt.show()


# In[101]:


type_ratings = (
    final_df.groupby("AttractionTypeName")
    .agg(
        TotalVisits=("TransactionId", "count"),
        AverageRating=("Rating", "mean"),
        UniqueAttractions=("AttractionId", "nunique")
    )
    .sort_values("AverageRating", ascending=False)
    .reset_index()
)

display(type_ratings)


# In[102]:


plt.figure(figsize=(10, 5))

sns.barplot(
    data=type_ratings,
    x="AverageRating",
    y="AttractionTypeName"
)

plt.title("Average Rating by Attraction Type")
plt.xlabel("Average Rating")
plt.ylabel("Attraction Type")
plt.xlim(0, 5)
plt.tight_layout()
plt.show()


# In[103]:


top_attractions = (
    final_df.groupby("Attraction")
    .agg(
        TotalVisits=("TransactionId", "count"),
        AverageRating=("Rating", "mean"),
        UniqueVisitors=("UserId", "nunique")
    )
    .sort_values("TotalVisits", ascending=False)
    .head(10)
    .reset_index()
)

display(top_attractions)


# In[104]:


plt.figure(figsize=(12, 6))

sns.barplot(
    data=top_attractions,
    x="TotalVisits",
    y="Attraction"
)

plt.title("Top 10 Most Visited Tourist Attractions")
plt.xlabel("Total Visits")
plt.ylabel("Attraction")
plt.tight_layout()
plt.show()


# In[105]:


attraction_ratings = (
    final_df.groupby("Attraction")
    .agg(
        TotalVisits=("TransactionId", "count"),
        AverageRating=("Rating", "mean")
    )
    .reset_index()
)

top_rated_attractions = (
    attraction_ratings[
        attraction_ratings["TotalVisits"] >= 10
    ]
    .sort_values("AverageRating", ascending=False)
    .head(10)
)

display(top_rated_attractions)


# In[106]:


mode_visits = final_df["VisitModeName"].value_counts()

print(mode_visits)


# In[107]:


plt.figure(figsize=(9, 5))

sns.barplot(
    x=mode_visits.index,
    y=mode_visits.values
)

plt.title("Tourist Visits by Visit Mode")
plt.xlabel("Visit Mode")
plt.ylabel("Number of Visits")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


# In[108]:


mode_ratings = (
    final_df.groupby("VisitModeName")
    .agg(
        TotalVisits=("TransactionId", "count"),
        AverageRating=("Rating", "mean"),
        UniqueUsers=("UserId", "nunique")
    )
    .reset_index()
    .sort_values("AverageRating", ascending=False)
)

display(mode_ratings)


# In[109]:


plt.figure(figsize=(9, 5))

sns.barplot(
    data=mode_ratings,
    x="VisitModeName",
    y="AverageRating"
)

plt.title("Average Rating by Visit Mode")
plt.xlabel("Visit Mode")
plt.ylabel("Average Rating")
plt.ylim(0, 5)
plt.tight_layout()
plt.show()


# In[110]:


continent_mode = pd.crosstab(
    final_df["UserContinent"],
    final_df["VisitModeName"]
)

display(continent_mode)


# In[111]:


plt.figure(figsize=(12, 6))

sns.heatmap(
    continent_mode,
    annot=True,
    fmt="d",
    cmap="YlGnBu"
)

plt.title("Visit Mode Distribution Across Continents")
plt.xlabel("Visit Mode")
plt.ylabel("Continent")
plt.tight_layout()
plt.show()


# In[112]:


continent_mode_percentage = pd.crosstab(
    final_df["UserContinent"],
    final_df["VisitModeName"],
    normalize="index"
) * 100

display(continent_mode_percentage.round(2))


# In[113]:


plt.figure(figsize=(12, 6))

sns.heatmap(
    continent_mode_percentage,
    annot=True,
    fmt=".1f",
    cmap="Blues"
)

plt.title("Visit Mode Percentage by Continent")
plt.xlabel("Visit Mode")
plt.ylabel("Continent")
plt.tight_layout()
plt.show()


# In[114]:


country_mode = pd.crosstab(
    final_df["UserCountry"],
    final_df["VisitModeName"]
)

display(country_mode.head(15))


# In[115]:


rating_counts = final_df["Rating"].value_counts().sort_index()

print(rating_counts)


# In[116]:


plt.figure(figsize=(8, 5))

sns.countplot(
    data=final_df,
    x="Rating"
)

plt.title("Distribution of Tourist Ratings")
plt.xlabel("Rating")
plt.ylabel("Number of Ratings")
plt.tight_layout()
plt.show()


# In[117]:


print("Average Rating:", final_df["Rating"].mean())
print("Median Rating:", final_df["Rating"].median())
print("Minimum Rating:", final_df["Rating"].min())
print("Maximum Rating:", final_df["Rating"].max())
print("Standard Deviation:", final_df["Rating"].std())


# In[118]:


region_ratings = (
    final_df.groupby("UserRegion")
    .agg(
        TotalVisits=("TransactionId", "count"),
        AverageRating=("Rating", "mean"),
        UniqueUsers=("UserId", "nunique")
    )
    .reset_index()
    .sort_values("AverageRating", ascending=False)
)

display(region_ratings)


# In[119]:


top_regions = region_ratings.head(10)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=top_regions,
    x="AverageRating",
    y="UserRegion"
)

plt.title("Top 10 Regions by Average Tourist Rating")
plt.xlabel("Average Rating")
plt.ylabel("Region")
plt.xlim(0, 5)
plt.tight_layout()
plt.show()


# In[120]:


yearly_visits = (
    final_df.groupby("VisitYear")
    .agg(
        TotalVisits=("TransactionId", "count"),
        AverageRating=("Rating", "mean")
    )
    .reset_index()
)

display(yearly_visits)


# In[121]:


plt.figure(figsize=(12, 5))

sns.lineplot(
    data=yearly_visits,
    x="VisitYear",
    y="TotalVisits",
    marker="o"
)

plt.title("Year-wise Tourism Visits")
plt.xlabel("Year")
plt.ylabel("Total Visits")
plt.xticks(yearly_visits["VisitYear"])
plt.tight_layout()
plt.show()


# In[122]:


monthly_visits = (
    final_df.groupby("VisitMonth")
    .size()
    .reset_index(name="TotalVisits")
    .sort_values("VisitMonth")
)

display(monthly_visits)


# In[123]:


plt.figure(figsize=(10, 5))

sns.lineplot(
    data=monthly_visits,
    x="VisitMonth",
    y="TotalVisits",
    marker="o"
)

plt.title("Month-wise Tourism Visits")
plt.xlabel("Month")
plt.ylabel("Total Visits")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.show()


# In[124]:


year_month = pd.pivot_table(
    final_df,
    index="VisitYear",
    columns="VisitMonth",
    values="TransactionId",
    aggfunc="count",
    fill_value=0
)

display(year_month)


# In[125]:


plt.figure(figsize=(14, 6))

sns.heatmap(
    year_month,
    annot=True,
    fmt="d",
    cmap="YlOrRd"
)

plt.title("Tourism Visits: Year-wise and Month-wise")
plt.xlabel("Month")
plt.ylabel("Year")
plt.tight_layout()
plt.show()


# In[126]:


numeric_df = final_df.select_dtypes(
    include=["number"]
)

correlation = numeric_df.corr()

display(correlation)


# In[127]:


plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# In[128]:


selected_columns = [
    "VisitYear",
    "VisitMonth",
    "Rating"
]

useful_correlation = final_df[
    selected_columns
].corr()

plt.figure(figsize=(7, 5))

sns.heatmap(
    useful_correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Tourism Variables")
plt.tight_layout()
plt.show()


# In[129]:


plt.figure(figsize=(8, 5))

sns.boxplot(
    x=final_df["Rating"]
)

plt.title("Outlier Detection in Tourist Ratings")
plt.xlabel("Rating")
plt.tight_layout()
plt.show()


# In[130]:


print("Minimum:", final_df["Rating"].min())
print("Maximum:", final_df["Rating"].max())

print(
    final_df.loc[
        ~final_df["Rating"].between(1, 5),
        ["TransactionId", "Rating"]
    ]
)


# In[131]:


eda_summary = {
    "Total Transactions": final_df["TransactionId"].nunique(),
    "Total Users": final_df["UserId"].nunique(),
    "Total Attractions": final_df["AttractionId"].nunique(),
    "Total Countries": final_df["UserCountry"].nunique(),
    "Total Continents": final_df["UserContinent"].nunique(),
    "Average Rating": round(final_df["Rating"].mean(), 2),
    "Highest Rating": final_df["Rating"].max(),
    "Lowest Rating": final_df["Rating"].min()
}

eda_summary_df = pd.DataFrame(
    list(eda_summary.items()),
    columns=["Metric", "Value"]
)

display(eda_summary_df)


# In[132]:


print(
    "Most popular attraction:",
    final_df["Attraction"].value_counts().idxmax()
)

print(
    "Most common visit mode:",
    final_df["VisitModeName"].value_counts().idxmax()
)

print(
    "Most common user continent:",
    final_df["UserContinent"].value_counts().idxmax()
)

print(
    "Most common user country:",
    final_df["UserCountry"].value_counts().idxmax()
)


# In[133]:


print(mode_rating_pivot.isnull().sum())


# In[ ]:





# In[134]:


print("Total Missing Values:",
      mode_rating_pivot.isnull().sum().sum())


# In[135]:


missing_percentage = (
    mode_rating_pivot.isnull().sum().sum()
    / mode_rating_pivot.size
) * 100

print("Missing Percentage:", missing_percentage)


# In[136]:


user_ids = mode_rating_pivot["UserId"]

rating_matrix = mode_rating_pivot.drop(
    columns=["UserId"]
)


# In[137]:


rating_matrix = rating_matrix.fillna(0)


# In[138]:


print(rating_matrix.isnull().sum().sum())


# In[139]:


print(rating_matrix.head())


# In[140]:


print("Final Rating Matrix Shape:", rating_matrix.shape)
print("Total Users:", len(user_ids))
print("Total Visit Modes:", rating_matrix.shape[1])


# In[ ]:





# In[141]:


from sklearn.metrics.pairwise import cosine_similarity


# In[145]:


# Convert missing values into 0
rating_matrix = rating_matrix.fillna(0)

# Convert rating matrix into sparse matrix
rating_sparse = csr_matrix(rating_matrix.values)

# Create KNN model using cosine distance
knn_model = NearestNeighbors(
    metric='cosine',
    algorithm='brute',
    n_neighbors=6,
    n_jobs=-1
)

# Train the model
knn_model.fit(rating_sparse)

print("User similarity model created successfully!")


# In[146]:


distances, indices = knn_model.kneighbors(
    rating_sparse,
    n_neighbors=6
)

print("Similar users calculated successfully!")


# In[147]:


similar_users_list = []

for i in range(len(rating_matrix)):

    for j in range(5):

        similar_users_list.append({
            'UserId': rating_matrix.index[i],
            'Similar_UserId': rating_matrix.index[indices[i][j]],
            'Similarity_Score': 1 - distances[i][j]
        })

similar_users_df = pd.DataFrame(similar_users_list)

similar_users_df.head(10)


# In[148]:


target_user = rating_matrix.index[0]

print("Target User:", target_user)


# In[149]:


# Find position of target user

target_user_position = rating_matrix.index.get_loc(target_user)

# Get similar user positions (excluding target user itself)

similar_user_positions = indices[target_user_position][1:]

# Get similar user IDs

similar_user_ids = rating_matrix.index[similar_user_positions]

print("Target User:", target_user)

print("\nSimilar Users:")
print(similar_user_ids)


# In[150]:


# Get ratings of similar users

similar_users_ratings = rating_matrix.iloc[similar_user_positions]

# Display ratings

similar_users_ratings.head()


# In[151]:


# Calculate average rating, ignoring unrated (zero) values

recommended_ratings = similar_users_ratings.replace(
    0, np.nan
).mean(axis=0)

# Display recommendation scores

recommended_ratings.sort_values(ascending=False).head(10)


# In[152]:


# Get target user's ratings

target_user_ratings = rating_matrix.loc[target_user]

# Find unrated experiences

unrated_modes = target_user_ratings[
    target_user_ratings == 0
].index

# Keep only unrated experiences

recommendations = recommended_ratings.loc[unrated_modes]

# Display recommendations

recommendations.head(10)


# In[153]:


# Sort recommendations by score

top_5_recommendations = recommendations.sort_values(
    ascending=False
).head(5)

# Display final recommendations

print("Target User:", target_user)

print("\nTop 5 Tourism Recommendations:")

display(top_5_recommendations)


# In[154]:


# Get actual ratings of target user

actual_ratings = rating_matrix.loc[target_user]

# Consider ratings of 4 or above as relevant

relevant_items = actual_ratings[
    actual_ratings >= 4
].index.tolist()

print("Target User:", target_user)
print("Number of Relevant Experiences:", len(relevant_items))
print("\nRelevant Experiences:")
print(relevant_items[:10])


# In[155]:


train_matrix = rating_matrix.copy()

# Get items rated by target user
rated_items = train_matrix.loc[target_user]
rated_items = rated_items[rated_items > 0].index

# Check sufficient ratings
print("Total rated items:", len(rated_items))

# Select 20% ratings for testing
np.random.seed(42)

test_size = max(1, int(len(rated_items) * 0.20))

test_items = np.random.choice(
    rated_items,
    size=test_size,
    replace=False
)

# Store actual test ratings
test_ratings = rating_matrix.loc[target_user, test_items]

# Hide test ratings from training data
train_matrix.loc[target_user, test_items] = 0

print("Training data prepared!")
print("Testing items:", len(test_items))


# In[156]:


# Convert training data into sparse matrix

train_sparse = csr_matrix(train_matrix.values)

# Create KNN model

evaluation_model = NearestNeighbors(
    metric='cosine',
    algorithm='brute',
    n_neighbors=6,
    n_jobs=-1
)

# Train model

evaluation_model.fit(train_sparse)

print("Evaluation model trained successfully!")


# In[157]:


# Find target user position

target_position = train_matrix.index.get_loc(target_user)

# Find similar users

distances, neighbor_indices = evaluation_model.kneighbors(
    train_sparse[target_position],
    n_neighbors=6
)

# Remove target user itself

neighbor_positions = neighbor_indices[0][1:]
neighbor_distances = distances[0][1:]

# Calculate similarity weights

weights = 1 - neighbor_distances

# Get neighbor ratings

neighbor_ratings = train_matrix.iloc[neighbor_positions].to_numpy(dtype=float)

# Ignore unrated experiences

rated_mask = neighbor_ratings > 0

# Calculate weighted recommendation scores

weighted_sum = (neighbor_ratings * weights[:, None]).sum(axis=0)

weight_sum = (rated_mask * weights[:, None]).sum(axis=0)

recommendation_scores = np.divide(
    weighted_sum,
    weight_sum,
    out=np.zeros_like(weighted_sum),
    where=weight_sum > 0
)

# Create recommendation Series

recommendation_scores = pd.Series(
    recommendation_scores,
    index=train_matrix.columns
)

# Recommend only items not rated in training

unrated_items = train_matrix.loc[target_user] == 0

recommendation_scores = recommendation_scores[
    unrated_items & (weight_sum > 0)
]

# Top 5 recommendations

evaluation_recommendations = recommendation_scores.nlargest(5)

display(evaluation_recommendations)


# In[158]:


# Actual relevant test experiences (rating >= 4)

relevant_test_items = set(
    test_ratings[test_ratings >= 4].index
)

# Recommended experiences

recommended_items = set(evaluation_recommendations.index)

# Find correct recommendations

correct_recommendations = (
    recommended_items & relevant_test_items
)

# Calculate metrics

precision_at_5 = len(correct_recommendations) / 5

recall_at_5 = (
    len(correct_recommendations) / len(relevant_test_items)
    if len(relevant_test_items) > 0 else 0
)

print("Precision@5:", precision_at_5)
print("Recall@5:", recall_at_5)
print("Correct Recommendations:", len(correct_recommendations))


# In[159]:


# Calculate F1 Score

if precision_at_5 + recall_at_5 > 0:

    f1_score_at_5 = (
        2 * precision_at_5 * recall_at_5
    ) / (
        precision_at_5 + recall_at_5
    )

else:
    f1_score_at_5 = 0

print("F1-Score@5:", f1_score_at_5)


# In[160]:


total_items = rating_matrix.shape[1]

recommended_count = len(evaluation_recommendations)

catalog_coverage = recommended_count / total_items

print("Total Tourism Experiences:", total_items)

print("Recommended Experiences:", recommended_count)

print("Catalog Coverage:", catalog_coverage)

print("Catalog Coverage (%):", catalog_coverage * 100)


# In[161]:


evaluation_report = pd.DataFrame({
    'Metric': [
        'Precision@5',
        'Recall@5',
        'F1-Score@5',
        'Catalog Coverage'
    ],

    'Score': [
        precision_at_5,
        recall_at_5,
        f1_score_at_5,
        catalog_coverage
    ]
})

display(evaluation_report)


# In[162]:


sns.set_style("whitegrid")

plt.rcParams['figure.figsize'] = (10, 6)

print("Visualization libraries imported successfully!")


# In[168]:


print("Precision:", precision_at_5)
print("Recall:", recall_at_5)
print("F1 Score:", f1_score_at_5)


# In[171]:


get_ipython().run_line_magic('matplotlib', 'inline')

import matplotlib.pyplot as plt

print("Matplotlib is working!")
print("Recommendations:", len(top_5_recommendations))

print(top_5_recommendations)


# In[172]:


plt.figure(figsize=(6, 4))

plt.bar(
    ['A', 'B', 'C'],
    [10, 20, 30]
)

plt.title("Chart Display Test")
plt.show()


# In[173]:


print("Recommendation data:")
print(top_5_recommendations)

print("\nData type:")
print(type(top_5_recommendations))

print("\nMissing values:")
print(top_5_recommendations.isna().sum())


# In[174]:


chart_data = top_5_recommendations.dropna()

if not chart_data.empty:

    plt.figure(figsize=(12, 6))

    plt.barh(
        chart_data.index.astype(str),
        chart_data.values
    )

    plt.title("Top 5 Tourism Recommendations")
    plt.xlabel("Recommendation Score")
    plt.ylabel("Tourism Experience")

    plt.gca().invert_yaxis()

    for i, value in enumerate(chart_data.values):
        plt.text(value, i, f" {value:.2f}")

    plt.tight_layout()
    plt.show()

else:
    print("No recommendations available. We need to check Step 6.")


# In[175]:


metrics_df = pd.DataFrame({
    'Metric': [
        'Precision@5',
        'Recall@5',
        'F1-Score@5'
    ],
    'Score': [
        precision_at_5,
        recall_at_5,
        f1_score_at_5
    ]
})

# Convert scores to numeric values
metrics_df['Score'] = pd.to_numeric(
    metrics_df['Score'],
    errors='coerce'
)

print(metrics_df)

# Draw chart
plt.figure(figsize=(10, 6))

plt.bar(
    metrics_df['Metric'],
    metrics_df['Score'].fillna(0)
)

plt.title("Tourism Recommendation System Evaluation")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score")

plt.ylim(0, 1)

for i, value in enumerate(metrics_df['Score']):
    if pd.notna(value):
        plt.text(i, value + 0.02, f"{value:.2f}", ha='center')

plt.tight_layout()
plt.show()


# In[176]:


similarity_df = pd.DataFrame({
    'Similar_User': similar_user_ids,
    'Similarity_Score': 1 - distances[0][1:]
})

plt.figure(figsize=(10, 5))

sns.barplot(
    data=similarity_df,
    x='Similar_User',
    y='Similarity_Score',
    hue='Similar_User',
    palette='coolwarm',
    legend=False
)

plt.title("Top 5 Similar Users")
plt.xlabel("Similar Users")
plt.ylabel("Cosine Similarity")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# In[177]:


final_recommendations = pd.DataFrame({
    'Tourism_Experience': top_5_recommendations.index,
    'Recommendation_Score': top_5_recommendations.values
})

final_recommendations.index = range(1, len(final_recommendations) + 1)

display(final_recommendations)


# In[178]:


final_recommendations.to_csv(
    'Tourism_Recommendations.csv',
    index_label='Rank'
)

print("Recommendations exported successfully!")


# In[179]:


project_summary = pd.DataFrame({
    'Project_Metric': [
        'Total Users',
        'Total Tourism Experiences',
        'Target User',
        'Similar Users',
        'Recommended Experiences',
        'Precision@5',
        'Recall@5',
        'F1-Score@5'
    ],

    'Value': [
        rating_matrix.shape[0],
        rating_matrix.shape[1],
        target_user,
        len(similar_user_ids),
        len(top_5_recommendations),
        precision_at_5,
        recall_at_5,
        f1_score_at_5
    ]
})

display(project_summary)


# In[180]:


project_summary.to_csv(
    'Tourism_Project_Summary.csv',
    index=False
)

evaluation_report.to_csv(
    'Tourism_Evaluation_Report.csv',
    index=False
)

print("All project reports exported successfully!")


# In[181]:


# Find original target user's nearest neighbors

original_distances, original_indices = knn_model.kneighbors(
    rating_sparse[target_user_position],
    n_neighbors=6
)

similarity_df = pd.DataFrame({
    'Similar_User': rating_matrix.index[
        original_indices[0][1:]
    ],
    'Similarity_Score': 1 - original_distances[0][1:]
})

plt.figure(figsize=(10, 5))

sns.barplot(
    data=similarity_df,
    x='Similar_User',
    y='Similarity_Score'
)

plt.title("Top 5 Similar Users")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# In[182]:


import pickle

# Save rating matrix
with open("tourism_rating_matrix.pkl", "wb") as file:
    pickle.dump(rating_matrix, file)

print("Rating matrix saved successfully!")


# In[ ]:




