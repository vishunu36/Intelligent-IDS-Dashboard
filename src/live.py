from dash import Dash, html, dcc
from dash.dependencies import Input, Output
import plotly.express as px
import numpy as np
from collections import Counter
from adml import AdvancedIDSModel
import datetime

# -------------------------------
# 🚀 Initialize App & Model
# -------------------------------
app = Dash(__name__)
ids_model = AdvancedIDSModel()

alerts = []
timestamps = []
total_flows = 0

# -------------------------------
# 🎨 Layout
# -------------------------------
app.layout = html.Div([
    html.H1("🚀 IDS Live Dashboard", style={"textAlign": "center"}),

    html.Div([
        html.H3(id="flow-count"),
        html.H3(id="alert-count")
    ], style={"display": "flex", "justifyContent": "space-around"}),

    dcc.Graph(id="attack-pie"),

    dcc.Interval(
        id='interval-component',
        interval=2000,  # every 2 seconds
        n_intervals=0
    )
])

# -------------------------------
# 🧠 Fake Data Generator (SAFE DEMO)
# -------------------------------
def generate_fake_data():
    return np.random.rand(1, 78)

# -------------------------------
# 🔄 Update Dashboard
# -------------------------------
@app.callback(
    [Output("flow-count", "children"),
     Output("alert-count", "children"),
     Output("attack-pie", "figure")],
    [Input("interval-component", "n_intervals")]
)
def update_dashboard(n):

    global alerts, timestamps, total_flows

    # Generate fake network data
    X = generate_fake_data()

    # Predict using model
    pred = ids_model.predict(X)[0]

    # Update counters
    total_flows += 1
    timestamps.append(datetime.datetime.now().strftime("%H:%M:%S"))

    # If not benign → alert
    if pred != "BENIGN":
        alerts.append(pred)
    else:
        alerts.append("BENIGN")

    # Count attack types
    count = Counter(alerts)

    # Pie chart
    fig = px.pie(
        names=list(count.keys()),
        values=list(count.values()),
        title="Attack Distribution"
    )

    return (
        f"📦 Total flows: {total_flows}",
        f"⚠️ Alerts: {len([a for a in alerts if a != 'BENIGN'])}",
        fig
    )

# -------------------------------
# ▶️ Run App
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)