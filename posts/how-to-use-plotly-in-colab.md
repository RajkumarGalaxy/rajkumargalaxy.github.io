---
title: "How To Use Plotly In Colab"
date: 2021-03-01
description: "Plotly is now more powerful than ever with a new open source library named JupyterDash. JupyterDash is developed on top of the Dash framework to make it completely suitable for notebook..."
tags: ["python"]
category: "Data Analytics"
kind: "Tutorial"
publication: Analytics India Magazine
aim_url: "https://analyticsindiamag.com/how-to-use-plotly-in-colab/"
cover: /assets/blog/how-to-use-plotly-in-colab/img1.webp
source_docx: "An intensive guide to use Plotly for beautiful plots in Colab.docx"
---
[Plotly](https://analyticsindiamag.com/beginners-guide-to-data-visualisation-with-plotly-cufflinks/) is now more powerful than ever with a new open source library named JupyterDash. JupyterDash is developed on top of the Dash framework to make it completely suitable for notebook environments such as Colab. The open source JupyterDash library makes the plots real-time interactive in Colab with hovers, handles, and other good controls. Changes in data or code causes immediate effect in visualizations, making Plotly a handy solution to streaming data. Furthermore, it makes Colab visualizations be displayed on a separate web page with hot reloading and input/output interactions.

Visualizations talk better than words! Let’s start exploring some cool and beautiful plots made using Plotly along with JupyterDash.

## Set up the environment in Colab

Requirements: Python 3.6 or above, Plotly 4.4.0 or above

It is recommended that Plotly be upgraded to its latest version using following command

```python
!pip install --upgrade plotly
```

JupyterDash can be installed in Colab using the following command

```python
!pip install jupyter-dash
```

Plotly offers most of its attractive plotting methods with two major interfaces namely, express and graph-objects. JupyterDash works with dependency modules such as dash\_core\_components, dash\_html\_components, and dependencies class from dash library.

Let us begin plotting by importing the frameworks and libraries.

```python
import plotly.graph_objects as go
import plotly.express as px
from jupyter_dash import JupyterDash
import dash_core_components as dcc
import dash_html_components as html
from dash.dependencies import Input, Output
```

## Sunburst Plot

Sunburst plots in Plotly is one among the famous and interactive plots. It follows a path to burst out data in the form that looks like the solar system. It helps in identifying categories of data based on one or more features. With the famous in-built gapminder dataset, we can have a sunburst plot using the code below:

```python
# load data from builtin Plotly data
df = px.data.gapminder()
# prepare a sunburst figure
fig = px.sunburst(df, path=['continent', 'country', 'year'], values='pop',
                  color='lifeExp', hover_data=['iso_alpha'],
                  color_continuous_scale='twilight',
                  color_continuous_midpoint=np.average(df['lifeExp'], weights=df['pop']))
# build jupyter dash app 
app = JupyterDash(__name__)
# add html components and figure to app
app.layout = html.Div([dcc.Graph(figure=fig)])
# run app inline
app.run_server(mode='inline')
```

![Figure 2](/assets/blog/how-to-use-plotly-in-colab/img2.webp)

We can notice that the mode provided in run\_server command is ‘inline’. Leaving it to default will let us open the JupyterDash visualization in a browser. If the notebook is prepared in JupyterLab, mode can be set to ‘jupyterlab’, which will open the visualization in a new tab of JupyterLab.

We can look at how the plot can be read or well utilized by hovering over the plot or tapping any region of the plot. If we tap on the continent region ‘Europe’, the plot will burst out of that particular ‘Europe’ family by hiding all other regions and their families. As said, we can further explore a particular country to learn how population or life\_expectancy has changed over years.

The two plots are first-level and second-level burst-out explorations of ‘Europe’ and ‘Turkey’ respectively.

![Figure 3](/assets/blog/how-to-use-plotly-in-colab/img3.webp)

![Figure 4](/assets/blog/how-to-use-plotly-in-colab/img4.webp)

To know all the necessary details of a particular block in the plot, we can hover the mouse pointer over it.

## Bubble Chart

Bubble charts of Plotly are the simple scatter plots. They are so popular than scatter plot versions of Matplotlib library or [Seaborn library](https://analyticsindiamag.com/plotly-vs-seaborn-compari/) in such a way that they can be plotted quickly, differentiate features easily with colors and size without hassle. On top of all, these plots are more interactive. We can understand its interactivity through an example. The following codes develop a JupyterDash visualization with ‘GDP per capita’ in x-axis and ‘Population expectancy’ in y-axis. Size of bubbles are determined by ‘Population’ and the color of bubbles are determined by ‘Continent’.

```python
data = df.query('year==2002')
fig = px.scatter(data, x="gdpPercap", y="lifeExp", size="pop", color='continent', hover_name="country", size_max=60)
# build jupyter dash app 
app = JupyterDash(__name__)
# add html components and figure to app
app.layout = html.Div([dcc.Graph(figure=fig)])
# run app inline
app.run_server(mode='inline')
```

![Figure 5](/assets/blog/how-to-use-plotly-in-colab/img5.webp)

More number of bubbles make the plot difficult to read. This is where Plotly proves its plots are interactive. By clicking or double-clicking on any one or more of legends, here ‘Continent’, we can visualize bubbles belonging to desired ‘Continent’ only. The following plot shows Asian countries alone by hiding all other continents.

![Figure 6](/assets/blog/how-to-use-plotly-in-colab/img6.webp)

Further, as discussed in Sunburst plots, hovering over bubbles yields more details about them.

These bubble charts can be explored as 3D plots with the following codes:

```python
data = df.query('year==2002')
fig = px.scatter_3d(data, z="gdpPercap", y="lifeExp", x='continent', color="gdpPercap", size='pop', hover_name="country", size_max=60)
# build jupyter dash app 
app = JupyterDash(__name__)
# add html components and figure to app
app.layout = html.Div([dcc.Graph(figure=fig)])
# run app inline
app.run_server(mode='inline')
```

![Figure 7](/assets/blog/how-to-use-plotly-in-colab/img7.webp)

3D plots can be panned, zoomed, rotated along one or more axes to get better insights of data.

## Sankey Diagrams

Sankey diagrams are well suited for data which has features interacting at multiple levels. Sankey diagrams essentially have three important parameters: source, target, value. Source and target can be grouped together as nodes. Size of a node is determined by the value it holds. Sources and targets are connected through ribbon-like connectors. These nodes and ribbon-like links can be moved within the diagram to visualize the plot conveniently or to focus on certain details. The following codes generate a JupyterDash based Plotly Sankey diagram. In order to explore one of the greatest features of JupyterDash, receiving real-time inputs through plots, a slider bar is incorporated. It helps adjusting the opacity of chart by sliding the pointer left or right.

import json

import urllib

url = 'https://raw.githubusercontent.com/plotly/plotly.js/master/test/image/mocks/sankey\_energy.json'

response = urllib.request.urlopen(url)

data = json.loads(response.read())

app = JupyterDash(\_\_name\_\_)

app.layout = html.Div(\[

dcc.Graph(id="graph"),

html.P("Opacity"),

dcc.Slider(id='opacity', min=0, max=1,

value=0.5, step=0.1)

\])

@app.callback(

Output("graph", "figure"),

\[Input("opacity", "value")\])

def display\_sankey(opacity):

opacity = str(opacity)

# override gray link colors with 'source' colors

node = data\['data'\]\[0\]\['node'\]

link = data\['data'\]\[0\]\['link'\]

# Change opacity

node\['color'\] = \[

'rgba(255,0,255,{})'.format(opacity)

if c == "magenta" else c.replace('0.8', opacity)

for c in node\['color'\]\]

link\['color'\] = \[

node\['color'\]\[src\] for src in link\['source'\]\]

fig = go.Figure(go.Sankey(link=link, node=node))

fig.update\_layout(font\_size=10)

return fig

# open in Colab itself

app.run\_server( mode='inline')

![Figure 8](/assets/blog/how-to-use-plotly-in-colab/img8.webp)

Plotly has different types of plots with a far numerous options to improve them. JupyterDash makes those plots production-ready by embedding web-browser or app based real-time interactions. This article has attempted to give a kick-start to Plotly and its beauty, chiefly along with JupyterDash library. Readers can explore more interactive plots and better data insights by giving these libraries a try.

### To learn more about Plotly in JupyterDash:

- [Plotly plots - Official page](https://plotly.com/python/)
- [Plotly plots in Github](https://github.com/plotly/plotly.py)
- [JupyterDash in Github](https://github.com/plotly/jupyter-dash)
- [Notebook with codes and plots in this article](https://github.com/RajkumarGalaxy/ML-Tabular-Data/blob/master/Plotly_with_JupyterDash.ipynb)
- [10 free resources to learn Plotly](https://analyticsindiamag.com/10-free-resources-to-learn-plotly/)
