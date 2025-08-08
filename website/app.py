from flask import Flask,render_template,request
import pickle
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

app  =  Flask(__name__)
Model_Path = 'model/cancer_model.pkl'
History_File = 'prediction_history.csv'
Plot_Path =  'static/plot.png'

with open(Model_Path, 'rb') as f:
    model = pickle.load(f)

feature_result = [
    'mean radius', 'mean texture', 'mean perimeter', 'mean area',
    'mean smoothness', 'mean compactness', 'mean concavity', 'mean symmetry'
]


if not os.path.exists(History_File):
    pd.DataFrame(columns=feature_result + ['prediction']).to_csv(History_File, index=False)


@app.route('/')

def index():
    return render_template('index.html')



@app.route('/predict', methods=['POST'])
def predict():
    # Get input data
    input_data = [float(request.form[f]) for f in feature_result]
    prediction = model.predict([input_data])[0]
    result = "Benign ✅" if prediction == 1 else "Malignant ⚠️"

    # Log to CSV
    new_row = pd.DataFrame([input_data + [prediction]], columns=feature_result + ['prediction'])
    history = pd.read_csv(History_File)
    history = pd.concat([history, new_row], ignore_index=True)
    history.to_csv(History_File, index=False)

    # Create scatter plot
    plt.figure(figsize=(7, 5))
    sample = history.tail(20)
    colors = ['red' if x == 0 else 'green' for x in sample['prediction']]
    plt.scatter(sample['mean radius'], sample['mean texture'], c=colors, s=100, edgecolors='k')
    plt.xlabel('Mean Radius')
    plt.ylabel('Mean Texture')
    plt.title('Prediction Scatter Plot (last 20)')
    plt.grid(True)
    plt.savefig(Plot_Path)
    plt.close()

    # Bar chart: Benign vs Malignant count
    plt.figure(figsize=(5, 4))
    history['prediction'].value_counts().sort_index().plot(kind='bar', color=['red', 'green'])
    plt.xticks(ticks=[0, 1], labels=['Malignant', 'Benign'], rotation=0)
    plt.title("Prediction Count")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig('static/bar_chart.png')
    plt.close()

    # Pie chartS
    plt.figure(figsize=(4, 4))
    counts = history['prediction'].value_counts()
    labels = ['Malignant', 'Benign']
    plt.pie(counts, labels=labels, autopct='%1.1f%%', colors=['red', 'green'])
    plt.title("Prediction Proportion")
    plt.savefig('static/pie_chart.png')
    plt.close()

    plt.figure(figsize=(10, 6))
    corr = history[feature_result].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig('static/heatmap.png')
    plt.close()

    return render_template('result.html', result=result)
if __name__ == '__main__':
    app.run(debug=True)
