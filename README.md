# Ocean AI Verification System

A comprehensive system for detecting AI-generated content and classifying hazardous material using machine learning models.

## Features

- **AI Detection**: Detects whether content is AI-generated or human-generated
- **Hazard Classification**: Classifies content into hazard categories
- **Model Versioning**: Supports multiple model versions (v1, v2, etc.)
- **Streamlit Interface**: User-friendly web interface for predictions
- **Evaluation Metrics**: Comprehensive metrics for model evaluation

## Project Structure

```
ocean_ai_verification_system/
├── configs/              # Configuration files for models
├── data/                 # Data storage (raw, processed, external)
├── models/               # Trained model files
├── notebooks/            # Jupyter notebooks for analysis
├── src/                  # Source code
│   ├── data/            # Data loading and preprocessing
│   ├── models/          # Model architectures
│   ├── training/        # Training scripts
│   ├── evaluation/       # Evaluation metrics
│   ├── inference/       # Inference pipeline
│   └── utils/           # Utility functions
├── logs/                # Training and application logs
├── reports/             # Generated reports and analysis
├── app/                 # Streamlit application
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ocean_ai_verification_system
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Streamlit App

```bash
streamlit run app/streamlit_app.py
```

### Training Models

```bash
# Train AI Detector
python src/training/train_ai_detector.py

# Train Hazard Model
python src/training/train_hazard_model.py
```

### Making Predictions

```python
from src.inference.pipeline import InferencePipeline

pipeline = InferencePipeline(
    ai_detector_path="models/ai_detector/v1",
    hazard_model_path="models/hazard_classifier/v1"
)

predictions = pipeline.predict(input_data)
```

## Configuration

Model configurations are stored in `configs/`:
- `ai_detector_config.yaml`: AI detector model settings
- `hazard_model_config.yaml`: Hazard classifier settings

## Data Structure

### Raw Data
- `data/raw/ai_detector/`: Raw data for AI detection
- `data/raw/hazard/`: Raw data for hazard classification

### Processed Data
- `data/processed/ai_detector/{train,val,test}/`: Processed AI detector data
- `data/processed/hazard/{train,val,test}/`: Processed hazard data

## Model Versions

Models are organized by type and version:
- `models/ai_detector/v1/`: AI detector version 1
- `models/ai_detector/v2/`: AI detector version 2
- `models/hazard_classifier/v1/`: Hazard classifier version 1
- `models/hazard_classifier/v2/`: Hazard classifier version 2

## Evaluation Metrics

The system computes:
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Contributing

Please follow these guidelines:
1. Create a branch for your feature
2. Write unit tests
3. Ensure code passes linting with flake8
4. Format code with black

## License

[Add your license information here]

## Contact

For questions or issues, please contact the development team.
