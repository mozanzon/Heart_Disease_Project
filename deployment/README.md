# Heart Disease Prediction System Deployment

## Overview
This directory contains deployment configurations and scripts for the Heart Disease Prediction System.

## Streamlit Web Application

### Local Development
To run the Streamlit app locally:

```bash
# Navigate to the project root directory
cd Heart_Disease_Project

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run ui/streamlit_app.py
```

### Docker Deployment

#### Build Docker Image
```bash
docker build -t heart-disease-predictor .
```

#### Run Docker Container
```bash
docker run -p 8501:8501 heart-disease-predictor
```

### Streamlit Cloud Deployment

1. Push your code to GitHub
2. Go to [Streamlit Cloud](https://streamlit.io/cloud)
3. Connect your GitHub repository
4. Select the main branch
5. Set the main file path: `ui/streamlit_app.py`
6. Deploy

## Features

### 🔮 Prediction Interface
- Interactive form for patient data input
- Real-time heart disease risk prediction
- Multiple model predictions comparison
- Probability scores and confidence intervals
- Clinical recommendations based on results

### 📊 Data Analysis Dashboard
- Comprehensive dataset visualization
- Distribution analysis by demographic factors
- Feature correlation heatmaps
- Risk factor analysis
- Interactive plots with Plotly

### 🏆 Model Performance
- Model comparison metrics
- ROC-AUC scores and performance analysis
- Feature importance visualization
- Hyperparameter tuning results

## Application Structure

```
ui/
├── streamlit_app.py          # Main Streamlit application
└── requirements.txt          # Streamlit-specific dependencies

deployment/
├── README.md                 # This file
├── Dockerfile               # Docker configuration
├── docker-compose.yml       # Docker Compose setup
└── streamlit_config.toml    # Streamlit configuration
```

## Security and Privacy

### Data Protection
- No patient data is stored permanently
- All predictions are processed locally
- Input data is cleared after each session

### Medical Disclaimer
⚠️ **Important**: This application is for educational and research purposes only. 
It should NOT be used as a substitute for professional medical advice, diagnosis, or treatment. 
Always consult with qualified healthcare professionals for medical decisions.

## Troubleshooting

### Common Issues

1. **Models not loading**
   - Ensure all notebooks have been executed successfully
   - Check that model files exist in the `models/` directory

2. **Data files missing**
   - Run the data preprocessing notebook first
   - Ensure processed data files are in `data/processed/`

3. **Dependency conflicts**
   - Create a fresh virtual environment
   - Install requirements from `requirements.txt`

### Performance Optimization

1. **Model Loading**
   - Models are cached using `@st.cache_resource`
   - Data is cached using `@st.cache_data`

2. **Large Datasets**
   - Consider data sampling for visualization
   - Use lazy loading for large files

## API Integration (Future Enhancement)

The application is designed to be easily extendable with REST API endpoints:

```python
# Example FastAPI integration
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class PatientData(BaseModel):
    age: int
    sex: int
    cp: int
    # ... other features

@app.post("/predict")
def predict_heart_disease(patient: PatientData):
    # Use the same prediction logic
    return {"prediction": prediction, "probability": probability}
```

## Monitoring and Analytics

For production deployment, consider adding:
- Usage analytics
- Model performance monitoring
- Error logging and alerting
- A/B testing for model improvements

## Contributing

To contribute to the deployment:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test locally
5. Submit a pull request

## License

This project is for educational purposes. Please ensure appropriate licensing for production use.

## Support

For deployment issues or questions:
1. Check the troubleshooting section
2. Review the application logs
3. Create an issue in the repository