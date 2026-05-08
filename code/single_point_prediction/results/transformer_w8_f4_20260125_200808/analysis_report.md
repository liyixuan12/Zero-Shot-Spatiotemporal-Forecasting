# Transformer Model Training Analysis Report

**Model**: transformer_w8_f4_20260125_200808  
**Date**: January 25, 2026  

---

## 1. Model Configuration

### Architecture Parameters

| Parameter | Value |
|-----------|-------|
| Model Type | Transformer |
| Historical Window | 8 time slots (120 minutes) |
| Prediction Targets | 4 future time points (15/30/45/60 min) |
| Hidden Dimension | 32 |
| Attention Heads | 4 |
| Encoder Layers | 4 |
| Feed-Forward Dimension | 256 |
| Dropout Rate | 0.1 |
| Positional Encoding | Time2Vec |
| Total Parameters | 206,209 |

### Feature Dimensions

| Feature Type | Dimension |
|--------------|-----------|
| Trajectory Features | 4 |
| Additional Features | 10 |

---

## 2. Training Configuration

| Parameter | Value |
|-----------|-------|
| Maximum Epochs | 100 |
| Actual Epochs Trained | 47 (0-46) |
| Batch Size | 128 |
| Initial Learning Rate | 0.0005 |
| Positive Class Weight | 2.0 |
| Training Samples | 419,864 |
| Validation Samples | 99,506 |
| Train/Val Split | 80% / 20% |

---

## 3. Final Performance Metrics (Epoch 46)

### Validation Set Performance

| Prediction Horizon | Accuracy | F1 Score | Precision | Recall |
|--------------------|----------|----------|-----------|--------|
| **15 minutes** | 97.02% | 96.51% | 96.34% | 96.69% |
| **30 minutes** | 95.28% | 94.51% | 93.73% | 95.31% |
| **45 minutes** | 93.93% | 92.96% | 91.91% | 94.04% |
| **60 minutes** | 92.64% | 91.49% | 90.17% | 92.86% |

### Summary Statistics

| Metric | Value |
|--------|-------|
| Average F1 Score | 93.87% |
| Validation Loss | 0.232 |
| Training Loss | 0.205 |

---

## 4. Training Progress Analysis

### Loss Curves

| Metric | Initial (Epoch 0) | Final (Epoch 46) | Reduction |
|--------|-------------------|------------------|-----------|
| Training Loss | 0.375 | 0.205 | 45.3% |
| Validation Loss | 0.297 | 0.232 | 21.9% |

### Learning Rate Schedule

The model employed a cosine annealing learning rate schedule:
- **Initial LR**: 0.0005
- **Minimum LR**: ~4×10⁻⁶
- **Schedule**: Cosine decay with warm restarts (period = 30 epochs)

### Convergence Behavior

- The model showed stable convergence without significant overfitting
- Training and validation losses decreased consistently throughout training
- No divergence between training and validation metrics was observed

---

## 5. Key Observations

### Strengths ✅

1. **Excellent Short-term Prediction**: 15-minute and 30-minute predictions achieve accuracy above 95%
2. **Balanced Metrics**: F1 scores indicate good balance between precision and recall
3. **Appropriate Model Complexity**: ~200K parameters provide sufficient capacity without overfitting
4. **Higher Recall than Precision**: The model tends to prioritize detection over false alarm reduction, which is desirable for early warning systems

### Areas for Improvement ⚠️

1. **Long-term Prediction**: 60-minute prediction accuracy (92.64%) could potentially be improved
2. **Early Stopping**: Training stopped at epoch 46 instead of completing 100 epochs
3. **Precision Gap**: Precision drops more significantly than recall for longer horizons

---

## 6. Performance Degradation Analysis

The prediction performance decreases as the prediction horizon increases:

| Horizon Transition | Accuracy Drop | F1 Drop |
|--------------------|---------------|---------|
| 15 min → 30 min | -1.74% | -2.00% |
| 30 min → 45 min | -1.35% | -1.55% |
| 45 min → 60 min | -1.29% | -1.47% |

This degradation pattern is expected and follows a reasonable trend, with diminishing drops at longer horizons.

---

## 7. Recommendations

### For Higher Long-term Accuracy
- Increase model depth (more transformer layers)
- Expand hidden dimension
- Consider attention mechanisms specifically designed for long-range dependencies

### For Reduced False Negatives
- Increase `pos_weight` parameter beyond 2.0
- Implement focal loss for handling class imbalance

### For Further Training
- Continue training to 100 epochs to evaluate potential improvements
- Implement early stopping based on validation F1 score plateau

### For Production Deployment
- Use the `best_model.ckpt` checkpoint for inference
- Monitor prediction confidence scores for uncertainty quantification

---

## 8. Conclusion

The Transformer model demonstrates strong performance across all prediction horizons, with particularly excellent results for short-term (15-30 minute) predictions. The model architecture with Time2Vec positional encoding effectively captures temporal patterns in the trajectory data.

**Overall Assessment**: The model is suitable for deployment in multi-horizon prediction tasks, especially where short-term accuracy is prioritized.

---

## Appendix: File Structure

```
transformer_w8_f4_20260125_200808/
├── best_model.ckpt      # Best performing checkpoint
├── last_model.ckpt      # Final epoch checkpoint
├── last.ckpt            # Alternative final checkpoint
├── config.json          # Model configuration
├── analysis_report.md   # This report
└── logs/
    └── version_0/
        ├── hparams.yaml # Hyperparameters
        └── metrics.csv  # Training metrics log
```
