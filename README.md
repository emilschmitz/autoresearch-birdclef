# BirdCLEF 2026 AutoResearch

An automated machine learning research pipeline for the BirdCLEF 2026 Kaggle competition.

## Project Overview

This repository contains an AI-driven research loop that autonomously explores model architectures, hyperparameters, and augmentation strategies to optimize bird species identification from acoustic data.

## Key Features

- **Automated Research Loop**: Systematically explores and logs experiments.
- **CPU Inference Benchmarking**: Ensures models meet Kaggle's 90-minute CPU-only inference constraint.
- **Advanced Training Pipeline**: Supports AMP, SED (Sound Event Detection), and various loss functions (Asymmetric, BCE).
- **Extensive Augmentation**: Includes SpecAugment, Mixup, Pink Noise, and real background noise integration.
- **Kaggle Integration**: Automates kernel submissions and weight management.

## Results

Achieved a best validation macro-averaged ROC-AUC of **0.9523** using a ResNet-34 backbone with offline augmented data.

## Usage

1. **Prepare Data**: `python prepare_data.py`
2. **Benchmark**: `python train.py --benchmark`
3. **Run Experiment**: `python run_experiment.py --name my_experiment`
