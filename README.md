# Flow Matching in Small-Data Regimes

This repository contains code and analysis for investigating memorization and generalization in flow-based generative models when training data is limited.

## Overview

Flow matching models learn to transform a simple base distribution into complex target distributions by estimating time-dependent vector fields. While these models perform well with abundant data, they tend to memorize training samples rather than learn smooth generative distributions when data is scarce.

This project systematically explores this failure mode and evaluates potential mitigation strategies.

## Research Questions

- How do flow matching models behave when trained on small datasets?
- Can Optimal Transport coupling reduce memorization compared to standard conditional flow matching?
- Do ensemble methods improve generalization and provide meaningful uncertainty estimates?
- What is the relationship between dataset size and model performance across different metrics?

## Methods

The project implements and compares several approaches:

- **Conditional Flow Matching (CFM)**: Standard implementation with independent coupling
- **Optimal Transport CFM**: Using OT-based coupling to structure flow paths
- **Bootstrap Ensembles**: Training multiple models on resampled data
- **Jackknife Ensembles**: Leave-one-out ensemble strategy
- **Closed-Form Solution**: Non-parametric baseline representing maximum memorization

All models are evaluated on synthetic datasets including Two Moons and Gaussian mixtures.

## Key Findings

Models trained on fewer than 100 samples exhibit strong memorization, generating tight clusters around training points rather than smooth distributions. Ensemble methods provide improved coverage and reliable uncertainty quantification, correctly identifying regions of low data density. Optimal Transport coupling offers marginal benefits but does not fundamentally solve the small-data problem. Neural network regularization, particularly dropout, is essential for any degree of generalization beyond the exact solution.

## Evaluation Metrics

- **Memorization Score**: Average minimum distance from generated samples to training data
- **Coverage**: Proportion of training distribution support covered by generated samples
- **Diversity**: Spread and variance within generated samples
- **Uncertainty Maps**: Ensemble disagreement as a proxy for epistemic uncertainty

## Repository Structure

- Jupyter notebooks containing implementation and experiments
- Visualization code for generating figures and uncertainty maps
- Utility functions for dataset generation and metric computation
- LaTeX report documenting theoretical background and comprehensive results

## Requirements

The code uses standard scientific Python libraries including PyTorch for neural network training, NumPy and SciPy for numerical computations, and Matplotlib for visualization.

## Usage

Notebooks are designed to be run sequentially. Each notebook focuses on a specific aspect of the analysis, from basic CFM implementation through ensemble methods and scaling experiments.

## Citation

If you find this work useful, please reference the accompanying technical report which provides detailed theoretical background and experimental analysis.
