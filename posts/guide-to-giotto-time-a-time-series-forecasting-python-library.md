---
title: "Guide to Giotto-Time: A Time-Series Forecasting Python Library"
date: 2021-04-20
description: "Giotto-Time is an open-source Python library for performing time-series forecasting in machine learning. It is built on top of SciKit-Learn with a few modifications and wrappings to do end-to-end..."
tags: ["time-series", "python", "machine-learning", "pandas"]
category: "Time-series"
kind: "Review Article"
publication: Analytics India Magazine
aim_url: "https://analyticsindiamag.com/guide-to-giotto-time-a-time-series-forecasting-python-library/"
source_docx: "giotto-time.docx"
---
Giotto-Time is an open-source Python library for performing time-series forecasting in machine learning. It is built on top of SciKit-Learn with a few modifications and wrappings to do end-to-end time-series analysis in a single go. Giotto-Time gives importance to every task associated with the time-series analysis.

Time-series forecasting is a centuries-old method of predicting the future with past data in hand. It finds applications in a variety of domains, including e-commerce, finance, space science, weather forecasting and medical sciences. Unlike time-insensitive structured data, time-series data do need more care in every stage of problem solving. Preprocessing time-series data is one of the difficult tasks that needs field expertise to perform.

Giotto-Time is introduced to make the time-series modeling tasks simple. This library presents data preprocessing, data cleaning, data extraction, data analysis, forecast modeling and causality testing with very few lines of code. Data analysis in Giotto-Time is associated with data visualization, for which the library introduces special plots. The data visualization module is built on top of the MatPlotLib library.

We explore the Giotto-Time library in the sequel with some examples and hands-on codes. Giotto-Time is available as a PyPi package. We can simply pip install it.

```python
!pip install giotto-time
```

## Time-Series Forecasting with Giotto-Time

Import the necessary libraries and modules.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

from gtime.preprocessing import TimeSeriesPreparation
from gtime.compose import FeatureCreation
from gtime.feature_extraction import Shift, MovingAverage
from gtime.feature_generation import PeriodicSeasonal, Constant, Calendar
from gtime.model_selection import horizon_shift, FeatureSplitter
from gtime.forecasting import GAR
```

Define a function to generate some synthetic time-series data using Pandas’ testing module.

```python
def test_time_series():
    from pandas.util import testing as testing

    testing.N, testing.K = 500, 1
    df = testing.makeTimeDataFrame( freq="D" )
    return df
```

Generate synthetic time-series data

```python
time_series = test_time_series()
print(f'Time series shape: {time_series.shape}')
print(f'Time series index type: {time_series.index.__class__}')
```

Output`:`

![Figure 1](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img1.webp)

The time-series data should be in PeriodIndex format to proceed further. The Giotto-Time library offers a time-series preprocessing module using which we can transform the data from DatetimeIndex to PeriodIndex.

```python
time_series_preparation = TimeSeriesPreparation()
period_index_time_series = time_series_preparation.transform(time_series)
print(f'Time series index type after the preprocessing: \n{period_index_time_series.index.__class__}')
```

Output:

![Figure 2](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img2.webp)

Let’s visualize the time-series data.

```python
period_index_time_series.plot(figsize=(10, 5))
plt.show()
```

![Figure 3](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img3.webp)

Extract features and generate new features using the FeatureCreation API of Giotto-Time. Here, moving average of time period is determined and appended as a feature. In addition, a temporal shift is performed to generate two new features.

```python
# Feature generation pipeline
dft = FeatureCreation(
    [('s0', Shift(0), ['time_series']), 
     ('s1', Shift(1), ['time_series']),
     ('ma3', MovingAverage(window_size=3), ['time_series']),
    ])
```

Fit the time-series data into the feature generation pipeline.

```python
X = dft.fit_transform(period_index_time_series)
X.head(6)
```

Output:

![Figure 4](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img4.webp)

Generate the ground truth (output variable) using horizon\_shift method.

```python
y = horizon_shift(period_index_time_series, horizon=3)
y.head()
```

Output:

![Figure 5](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img5.webp)

Next, split the data into train and test sets using the FeatureSplitter method. Sample some data from each split part.

```python
feature_splitter = FeatureSplitter()
X_train, y_train, X_test, y_test = feature_splitter.transform(X, y)
X_train.tail()
```

Output:

![Figure 6](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img6.webp)

```python
X_test
```

Output:

![Figure 7](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img7.webp)

```python
y_train.tail()
```

Output:

![Figure 8](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img8.webp)

```python
y_test
```

Output:

![Figure 9](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img9.webp)

Develop a simple linear regression model from the SciKit-Learn library. Build a Generalized Auto-Regressive (GAR) model on top of the linear regression model to perform a simple time-series forecasting, and train the model with the training dataset.

```python
lr = LinearRegression()
model = GAR(lr)
model = model.fit(X_train, y_train)
```

Once the model is trained, infer the future by predicting it.

```python
predictions = model.predict(X_test)
predictions
```

Output:

![Figure 10](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img10.webp)

Find the Colab Notebook [here](https://github.com/RajkumarGalaxy/StructuredData/blob/master/Giotto_Time_1.ipynb) with above code implementation.

## Time-Series Plotting with Giotto-Time

Import the necessary libraries and modules.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline  
from gtime.preprocessing import TimeSeriesPreparation
from gtime.plotting import seasonal_plot, seasonal_subplots, lag_plot, acf_plot
```

Load the Kansas Wheat Index data from the Giotta-Time’s official google cloud storage.

```python
df_sp = pd.read_csv('https://storage.googleapis.com/l2f-open-models/giotto-time/examples/data/WheatTr.csv', sep='\t')
df_column = df_sp.set_index('Effective date ')['S&P GSCI Kansas Wheat']
```

Transform the data into PeriodIndex format and fill the missing values.

```python
df_column.index = pd.to_datetime(df_column.index)
time_series_preparation = TimeSeriesPreparation(output_name='Wheat price index')
period_index_time_series = time_series_preparation.transform(df_column)
df = period_index_time_series.resample('D').fillna(method='ffill')
```

Calculate logarithmic value of sales returns and generate a returns data.

```python
returns = (np.log(df / df.shift(1))).dropna()
returns.columns = ['Wheat price returns']
```

Plot the Wheat price and returns to visualize the data.

```python
ax = df.plot(figsize=(10, 5))
ax = returns.plot(ax=ax, secondary_y=True)
```

Output:

![Figure 11](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img11.webp)

Seasonal plots are powerful tools in Giotto-Time library that give an overall picture of how the time-series data vary over seasons such as yearly, monthly, weekly, etc. The following codes generate seasonal plots for price index data.

```python
fig = plt.figure(figsize=(6,6))
m1 = fig.add_subplot(111, title='Seasonal plot (year/monthly)')
seasonal_plot(df, 'year', freq='M', agg='last', ax=m1)
plt.plot()
```

Output:

![Figure 12](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img12.webp)

Plot monthly returns with seasonal plot in polar form.

```python
fig = plt.figure(figsize=(6, 6))
m2 = fig.add_subplot(111, projection='polar')
seasonal_plot(returns, 'year', freq='M', agg='last', ax=m2, polar=True)
m2.set_title('Monthly returns')
plt.plot()
```

Output:

![Figure 13](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img13.webp)

Seasonal plots can also be realized through Whisker’s box plot. This plot gives the basic statistical summary such as mean, mode, quartiles, minimum and maximum entries.

```python
seasonal_subplots(returns, 'year', 'M', agg='last', box=True);
plt.show()
```

Output:

![Figure 14](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img14.webp)

Lag plots have a prominent place in time-series analysis. It compares the data with its own temporal lags. Giotto-Time’s lag plots are simple to execute. Let’s visualize the price index data in a lag plot with three different lags, one day, one month and one year.

```python
lag_plot(df, lags=[1, 30, 365])
plt.show()
```

Output:

![Figure 15](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img15.webp)

![Figure 16](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img16.webp)

![Figure 17](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img17.webp)

Let’s visualize the lag plot for the returns data.

```python
ag_plot(returns, lags=[1, 30, 365])
plt.show()
```

Output:

![Figure 18](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img18.webp)

![Figure 19](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img19.webp)

![Figure 20](/assets/blog/guide-to-giotto-time-a-time-series-forecasting-python-library/img20.webp)

Autocorrelation of price index seems good even up to a lag of one month. But, in the case of returns, the plot is random irrespective of the lag.

Find the Colab Notebook [here](https://github.com/RajkumarGalaxy/StructuredData/blob/master/Giotto_Time_2.ipynb) with the above code implementation.

## Wrapping up

We discussed the open-source time-series forecasting Python library, Giotto-Time. We went through hands-on practice with Python codes on two tasks.

1. Time-series forecasting
2. Time-series data plotting

Giotto-Time’s full potential can be explored with real-world time-series problems consisting of data cleaning, data analysis, feature generation, forecasting and causality testing.

### Further reading:

- [Github repository](https://github.com/giotto-ai/giotto-time)
- [Official documentation](https://docs-time.giotto.ai/)
- [Simple models with Giotto-Time](https://github.com/giotto-ai/giotto-time/blob/master/examples/simple_models.ipynb)
- [Hierarchical models with Giotto-Time](https://github.com/giotto-ai/giotto-time/blob/master/examples/hierarchical_model.ipynb)
- [Slack Community Workplace](https://slack.giotto.ai/)
