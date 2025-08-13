from flask import Flask, render_template, request
from flask import request
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import joblib
import numpy as np
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import pandas as pd

sns.set(style="whitegrid")

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

class Classifier(nn.Module):
    def __init__(self, input_dim):
        super(Classifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)

class GNNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super(GNNClassifier, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.fc(x)
        return F.log_softmax(x, dim=1)

def predict_custom_ae_classifier(input_data_list):
    scaler = joblib.load('Autoencoder/ae_classifier_scaler.pkl')
    input_scaled = scaler.transform([input_data_list])
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

    ae_model = Autoencoder(input_dim=len(input_data_list))
    ae_model.load_state_dict(torch.load("Autoencoder/ae_model_best.pth"))
    ae_model.eval()

    classifier = Classifier(input_dim=32)
    classifier.load_state_dict(torch.load("Autoencoder/ae_classifier_best.pth"))
    classifier.eval()

    with torch.no_grad():
        encoded = ae_model.encoder(input_tensor)
        output = classifier(encoded)
        pred = torch.argmax(output, dim=1).item()

    return pred

def predict_custom(input_data_list):
    scaler = joblib.load('gnn/gnn_scaler.pkl')
    input_scaled = scaler.transform([input_data_list])
    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)

    edge_index = torch.tensor([[0], [0]], dtype=torch.long)

    model = GNNClassifier(input_dim=len(input_data_list), hidden_dim=64, num_classes=2)
    model.load_state_dict(torch.load("gnn/gnn_model.pth"))
    model.eval()

    with torch.no_grad():
        out = model(input_tensor, edge_index)
        pred = out.argmax(dim=1).item()

    return pred


@app.route('/detection', methods=['GET', 'POST'])
def detection():
    ae_result = None
    gnn_result = None

    if request.method == 'POST':
        try:
            input_str = request.form['input_data']
            input_list = [float(x.strip()) for x in input_str.split(',')]

            if len(input_list) != 36:
                raise ValueError("Input must contain exactly 36 values.")

            ae_result = predict_custom_ae_classifier(input_list)
            gnn_result = predict_custom(input_list)

            conn = sqlite3.connect('results.db')
            c = conn.cursor()
            c.execute('''
                INSERT INTO predictions (input_data, ae_result, gnn_result)
                VALUES (?, ?, ?)
            ''', (input_str, str(ae_result), str(gnn_result)))
            conn.commit()
            conn.close()

        except Exception as e:
            ae_result = f"Error: {e}"
            gnn_result = f"Error: {e}"

    return render_template('detection.html', ae_result=ae_result, gnn_result=gnn_result)

@app.route('/records')
def records():
    page = request.args.get('page', 1, type=int)  
    per_page = 10
    offset = (page - 1) * per_page

    conn = sqlite3.connect('results.db')
    c = conn.cursor()

    c.execute('SELECT COUNT(*) FROM predictions')
    total_records = c.fetchone()[0]
    total_pages = (total_records + per_page - 1) // per_page

    c.execute('''
        SELECT * FROM predictions
        ORDER BY timestamp DESC
        LIMIT ? OFFSET ?
    ''', (per_page, offset))
    rows = c.fetchall()
    conn.close()

    return render_template('records.html', rows=rows, page=page, total_pages=total_pages)

@app.route('/user_analysis')
def user_analysis():
    conn = sqlite3.connect('results.db')
    df = pd.read_sql_query("SELECT * FROM predictions", conn)
    conn.close()

    df['ae_result'] = df['ae_result'].astype(int)
    df['gnn_result'] = df['gnn_result'].astype(int)
    df['final_result'] = df.apply(lambda row: 'Malicious' if row['ae_result'] == 1 and row['gnn_result'] == 1 else 'Benign', axis=1)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    pie_buf = io.BytesIO()
    pie_counts = df['final_result'].value_counts()
    plt.figure(figsize=(4, 4))
    plt.pie(pie_counts, labels=pie_counts.index, autopct='%1.1f%%', startangle=140, colors=['#EF4444', '#10B981'])
    plt.title('Malicious vs Benign')
    plt.tight_layout()
    plt.savefig(pie_buf, format='png')
    pie_buf.seek(0)
    pie_data = base64.b64encode(pie_buf.getvalue()).decode('utf-8')
    plt.close()

    line_buf = io.BytesIO()
    df['date'] = df['timestamp'].dt.date
    daily_counts = df.groupby(['date', 'final_result']).size().unstack(fill_value=0)
    daily_counts.plot(kind='line', marker='o', figsize=(6, 4), color=['#10B981', '#EF4444'])
    plt.title('Daily Prediction Count')
    plt.xlabel('Date')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(line_buf, format='png')
    line_buf.seek(0)
    line_data = base64.b64encode(line_buf.getvalue()).decode('utf-8')
    plt.close()

    scatter_buf = io.BytesIO()
    plt.figure(figsize=(5, 4))
    sns.scatterplot(data=df, x='ae_result', y='gnn_result', hue='final_result', palette={'Malicious': '#EF4444', 'Benign': '#10B981'}, s=100)
    plt.title('AE vs GNN Results')
    plt.xlabel('AE Result')
    plt.ylabel('GNN Result')
    plt.tight_layout()
    plt.savefig(scatter_buf, format='png')
    scatter_buf.seek(0)
    scatter_data = base64.b64encode(scatter_buf.getvalue()).decode('utf-8')
    plt.close()

    return render_template('user_analysis.html',
                           pie_chart=pie_data,
                           line_chart=line_data,
                           scatter_plot=scatter_data)

@app.route('/analysis')
def analysis():
    return render_template('analysis.html')

@app.route('/gnn')
def gnn():
    return render_template('gnn.html')

@app.route('/autoencoder')
def autoencoder():
    return render_template('autoencoder.html')

@app.route('/ensemble')
def ensemble():
    return render_template('ensemble.html')

if __name__ == '__main__':
    app.run(debug=True)
