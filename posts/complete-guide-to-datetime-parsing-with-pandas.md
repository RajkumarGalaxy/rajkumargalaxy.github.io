---
title: "Complete Guide To Datetime Parsing With Pandas"
date: 2021-04-30
description: "Time-series analysis and forecasting is one of the most widely applied machine learning problems. It finds applications in weather forecasting, earthquake prediction, space science, e-commerce,..."
tags: ["python", "pandas", "time-series"]
category: "Time-series"
kind: "Tutorial"
publication: Analytics India Magazine
aim_url: "https://analyticsindiamag.com/datetime-parsing-with-pandas/"
cover: /assets/blog/complete-guide-to-datetime-parsing-with-pandas/img1.webp
source_docx: "DateTime-Parsing With Pandas.docx"
---
Time-series analysis and forecasting is one of the most widely applied machine learning problems. It finds applications in weather forecasting, earthquake prediction, space science, e-commerce, stock market prediction, medical sciences, and signal processing. While dealing with a time-series dataset, the data may contain the date, month, day, and time in any format. This is because people tend to use different date and time formats. Moreover, Python assumes a non-numbered entry as an object and a numbered entry as an integer or float. Hence, it is important to inform Python about the date and time entries.

In this tutorial, we learn how to parse datetime using the Pandas library. Pandas is famous for its datetime parsing, processing, analysis and plotting functions.

Import necessary libraries.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
```

Download time-series data.

```python
url = 'https://raw.githubusercontent.com/RajkumarGalaxy/dataset/master/TimeSeries/Algerian_forest_fires.csv'
forestfire = pd.read_csv(url)
forestfire.sample(10)
```

Output:

![Figure 2](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img2.webp)

We observe that there are three separate columns for day, month and year. Let’s look at the data type of these attributes.

```python
forestfire.info()
```

Output:

![Figure 3](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img3.webp)

Day, month and year values are in integers. We have to convert them to the ‘datetime64’ data type.

```python
forestfire['date'] = pd.to_datetime(forestfire[['day', 'month', 'year']])
forestfire.head()
```

Output:

![Figure 4](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img4.webp)

We used the ‘to\_datetime’ method available in Pandas to parse the day, month and year columns into a single date column. We can drop the first three columns as they are redundant. Further, we can check attributes’ data types.

```python
forestfire.drop(columns=['day','month','year'], inplace=True)
forestfire.info()
```

Output:

![Figure 5](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img5.webp)

The parsed date can be broken down into elements, i.e., day, month and year back.

```python
days = forestfire['date'].dt.day
months = forestfire['date'].dt.month
years = forestfire['date'].dt.year

recon = pd.DataFrame(zip(days,months,years), columns = ['DAY','MONTH','YEAR'])
recon.head()
```

Output:

![Figure 6](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img6.webp)

Let’s load another dataset that contains both date and time.

```python
airquality_url = 'https://raw.githubusercontent.com/RajkumarGalaxy/dataset/master/TimeSeries/AirQualityUCI.csv'
# read first 5 columns for better visual clarity
airquality = pd.read_csv(airquality_url, sep=';').iloc[:,:5]
airquality.sample(5)
```

Output:

![Figure 7](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img7.webp)

This dataset contains Date in one column and Time in another column. Check the data types of the attributes.

```python
airquality.info()
```

Output:

![Figure 8](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img8.webp)

As expected, both Date and Time columns are in object data type. In contrast to our previous example, the Date attribute is the DD/MM/YYYY format and the Time attribute is in the HH.MM.SS format. Whenever we know the format of either date or time, we should pass it as an argument to the ‘to\_datetime’ method. Refer to the official documentation [here](https://docs.python.org/3/library/datetime.html#strftime-and-strptime-behavior) for more information about different formats.

```python
airquality['DATE'] = pd.to_datetime(airquality['Date'], format='%d/%m/%Y')
airquality['TIME'] = pd.to_datetime(airquality['Time'], format='%H.%M.%S')
airquality.drop(columns=['Date', 'Time'], inplace=True)
airquality.info()
```

Output:

![Figure 9](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img9.webp)

We removed the original Date and Time columns as they were redundant to the new ones. The new attributes ‘DATE’ and ‘TIME’ are of datetime64 data type. As we have split the date in the previous example, we can split the time into an hour, minute and second elements using the ‘dt’ method.

```python
airquality['DAY'] = airquality['DATE'].dt.day
airquality['MONTH'] = airquality['DATE'].dt.month
airquality['YEAR'] = airquality['DATE'].dt.year

airquality['HOUR'] = airquality['TIME'].dt.hour
airquality['MINUTE'] = airquality['TIME'].dt.minute
airquality['SECOND'] = airquality['TIME'].dt.second

airquality.drop(columns=['DATE', 'TIME'], inplace=True)
airquality.head()
```

Output:

![Figure 10](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img10.webp)

We can recall this example from the origin. The original dataset had 2 datetime columns: date (as object), time (as object). We converted them into 2 columns of datetime data type. In the last step, we split each element to form 6 new columns. However, we can merge all these split elements into a single feature of datetime data type to have every detail of date and time.

```python
airquality['parsed'] = pd.to_datetime(airquality[['DAY','MONTH','YEAR','HOUR','MINUTE','SECOND']])
airquality.head()
```

Output:

![Figure 11](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img11.webp)

In the above step, the default format ‘YYYY-mm-dd HH:MM:SS’ is presented. But, we can have parsed datetime in the format we wish using the ‘strftime’ method. Refer to the official documentation [here](https://docs.python.org/3/library/datetime.html#strftime-strptime-behavior) for more formats.

```python
airquality['formatted_date'] = pd.to_datetime(airquality[['DAY','MONTH','YEAR','HOUR','MINUTE','SECOND']]).dt.strftime('%d %b %Y, %I.%M.%S %p')
# display last 8 columns only for better visual clarity
airquality.head().iloc[:,-8:]
```

Output:

![Figure 12](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img12.webp)

We discuss some more interesting things about datetime parsing with a complex dataset.

```python
url = 'https://raw.githubusercontent.com/RajkumarGalaxy/dataset/master/TimeSeries/landslides_data.csv'
# load limited features only - for better visual clarity
landslides = pd.read_csv(url).loc[:,['date', 'country_code', 'state/province', 'hazard_type']]
landslides.head()
```

Output:

![Figure 13](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img13.webp)

It is observed that the feature ‘date’ has different formats. Hence, we can not parse it with a predefined format. Let’s have a thorough check for any other formats.

```python
length = landslides['date'].str.len()
length.value_counts()
```

Output:

![Figure 14](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img14.webp)

Date is presented in five different lengths. Lengths 7 and 8 may refer to a common format. Length 10 may refer to another format. Lengths 16 and 17 may refer to some other format.

Let’s do some analysis to find the hidden truth!

```python
ind_7 = np.where([length==7])[1][0]
ind_8 = np.where([length==8])[1][0]
ind_10 = np.where([length==10])[1][0]
ind_16 = np.where([length==16])[1][0]
ind_17 = np.where([length==17])[1][0]

# load one example row for each date length
landslides.loc[[ind_7,ind_8,ind_10,ind_16,ind_17]]
```

Output:

![Figure 15](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img15.webp)

As we guessed, there are three different date formats in the dataset. The date presented along with time is the least available format with just 4 rows. Hence, we drop these 4 rows for the sake of simplicity.

```python
drop_ind = np.where([length>=16])[1]
# drop rows where date length is greater than 15
landslides.drop(index=drop_ind, inplace=True)
# check for date lengths
length = landslides['date'].str.len()
length.value_counts()
```

Output:

![Figure 16](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img16.webp)

We need not worry about different formats in date. Pandas’ to\_datetime method takes an optional boolean argument ‘infer\_datetime\_format’. If we pass ‘True’ as the argument, Pandas will analyze the format and convert it suitably.

```python
landslides['parsed_date'] = pd.to_datetime(landslides['date'], infer_datetime_format=True)
landslides.head()
```

Output:

![Figure 17](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img17.webp)

Let’s remove the original column to avoid redundancy. We can explore some more features that Pandas provide along with datetime parsing.

```python
landslides.drop(columns=['date'], inplace=True)
landslides.head()
```

Output:

![Figure 18](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img18.webp)

We can calculate the number of landslides per day by analyzing the parsed\_date.

```python
plt.figure(figsize=(8,5))
landslides['parsed_date'].value_counts().sort_values().plot.line()
plt.show()
```

Output:

![Figure 19](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img19.webp)

Pandas provides a powerful analysis method, named ‘resample’ for datetime64 features. This method permits different analysis year-wise, month-wise, day-wise, and so on. This helps us find the pattern among the time-series data.

The total number of yearly landslides can be calculated as follows.

```python
plt.figure(figsize=(8,5))
landslides['parsed_date'].value_counts().resample('Y').sum().plot.line(color=’g’)
plt.show()
```

Output:

![Figure 20](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img20.webp)

Year-wise mean slides can be calculated as follows.

```python
plt.figure(figsize=(8,5))
landslides['parsed_date'].value_counts().resample('Y').mean().plot.bar(color='r')
plt.show()
```

Output:

![Figure 21](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img21.webp)

According to the plot, the year 2010 had more landslides than any other year (as per the dataset).

The total number of landslides calculated in a month-wise manner is as follows.

```python
plt.figure(figsize=(8,5))
landslides['parsed_date'].value_counts().resample('M').sum().plot.area(color='b')
plt.show()
```

Output:

![Figure 22](/assets/blog/complete-guide-to-datetime-parsing-with-pandas/img22.webp)

## Wrapping Up

In this tutorial, we discussed how to parse datetime with Pandas library. Further, we explored some practical examples and performed various datetime transformations. Finally, we discussed the analysis and visualization tools available exclusively for the datetime features.

The datasets used in this tutorial are collected open-source and can be found [here](https://github.com/RajkumarGalaxy/dataset/tree/master/TimeSeries).

The notebook with above code implementation can be found [here](https://github.com/RajkumarGalaxy/StructuredData/blob/master/Datetime_Parsing_Pandas.ipynb).

References:

- [Official Documentation](https://pandas.pydata.org/docs/reference/api/pandas.to_datetime.html)
- [Datetime Formatting methods](https://docs.python.org/3/library/datetime.html#strftime-and-strptime-behavior)
- [Air Quality Dataset](https://archive.ics.uci.edu/ml/datasets/Air+Quality)
- [Pandas Basics](https://analyticsindiamag.com/comprehensive-guide-to-pandas-dataframes-with-python-codes/)
