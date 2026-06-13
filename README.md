# End-to-End MLOps Pipeline

## Project Overview

This project demonstrates a complete MLOps pipeline using:

- Olivetti Faces Dataset
- Decision Tree Classifier
- Flask Web Application
- GitHub Actions CI/CD
- Docker
- Docker Hub
- Kubernetes

---

## Dataset

Dataset Used:

Olivetti Faces Dataset from Scikit-Learn

Properties:

- 400 face images
- 40 individuals
- 10 images per individual
- Image size: 64 × 64

---

## Model

Algorithm:

DecisionTreeClassifier

Train-Test Split:

- Training: 70%
- Testing: 30%

Model File:

savedmodel.pth

---

## Project Workflow

Dataset
→ Training
→ Testing
→ Flask Application
→ Docker
→ Docker Hub
→ Kubernetes Deployment
→ Self-Healing

---

## Repository Structure

```text
MLOps-Major-Assignment
│
├── train.py
├── test.py
├── app.py
├── requirements.txt
├── Dockerfile
├── deployment.yaml
├── service.yaml
│
├── templates
│   └── index.html
│
└── .github
    └── workflows
        └── ci.yml
```

## Running the Project

Install Dependencies

```bash
pip install -r requirements.txt
```

Train Model

```bash
python train.py
```

Test Model

```bash
python test.py
```

Run Flask Application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

---

## Docker Commands

Build Docker Image

```bash
docker build -t face-classifier .
```

Run Container

```bash
docker run -p 5000:5000 face-classifier
```

---

## Kubernetes Commands

Deploy

```bash
kubectl apply -f deployment.yaml
kubectl apply -f service.yaml
```

Check Pods

```bash
kubectl get pods
```

---

## Features

- Model Training
- Model Testing
- CI/CD Automation
- Docker Containerization
- Docker Hub Integration
- Kubernetes Deployment
- High Availability
- Self-Healing

---

## Author

Shaik sanaullah 