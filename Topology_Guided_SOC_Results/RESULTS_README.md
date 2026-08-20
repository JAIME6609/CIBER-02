# Topology-Guided SOC Experiment Summary

Generated samples: 1200
Malicious campaigns: 240
Benign windows: 960
Represented telemetry events: 3500000
Runtime: 23.23 seconds

## Detection performance

| Model                    |   threshold |   accuracy |   balanced_accuracy |   precision |   recall |    f1 |   mcc |   pr_auc |   roc_auc |   brier |   ece |
|:-------------------------|------------:|-----------:|--------------------:|------------:|---------:|------:|------:|---------:|----------:|--------:|------:|
| Rule-based correlation   |       0.391 |      0.878 |               0.83  |       0.675 |    0.75  | 0.711 | 0.635 |    0.716 |     0.916 |   0.136 | 0.219 |
| Classical telemetry ML   |       0.543 |      0.936 |               0.866 |       0.915 |    0.75  | 0.824 | 0.792 |    0.913 |     0.975 |   0.049 | 0.034 |
| RAG language surrogate   |       0.657 |      0.853 |               0.778 |       0.627 |    0.653 | 0.639 | 0.547 |    0.754 |     0.855 |   0.136 | 0.159 |
| Persistent-homology ML   |       0.191 |      0.917 |               0.88  |       0.776 |    0.819 | 0.797 | 0.745 |    0.903 |     0.935 |   0.048 | 0.03  |
| Topology-guided language |       0.633 |      0.975 |               0.943 |       0.985 |    0.889 | 0.934 | 0.921 |    0.977 |     0.991 |   0.023 | 0.027 |

## Topological ablation

| Ablation                       |   threshold |   accuracy |   balanced_accuracy |   precision |   recall |    f1 |   mcc |   pr_auc |   roc_auc |   brier |   ece |
|:-------------------------------|------------:|-----------:|--------------------:|------------:|---------:|------:|------:|---------:|----------:|--------:|------:|
| Language only                  |       0.301 |      0.825 |               0.76  |       0.553 |    0.653 | 0.599 | 0.491 |    0.728 |     0.836 |   0.096 | 0.055 |
| Language + telemetry           |       0.638 |      0.947 |               0.889 |       0.934 |    0.792 | 0.857 | 0.829 |    0.946 |     0.984 |   0.038 | 0.036 |
| Language + telemetry + H0      |       0.633 |      0.972 |               0.946 |       0.956 |    0.903 | 0.929 | 0.912 |    0.985 |     0.995 |   0.02  | 0.035 |
| Language + telemetry + H1      |       0.629 |      0.964 |               0.915 |       0.984 |    0.833 | 0.902 | 0.885 |    0.971 |     0.991 |   0.028 | 0.023 |
| Language + telemetry + Betti   |       0.632 |      0.964 |               0.925 |       0.954 |    0.861 | 0.905 | 0.885 |    0.969 |     0.99  |   0.03  | 0.035 |
| Complete topology-guided model |       0.634 |      0.975 |               0.943 |       0.985 |    0.889 | 0.934 | 0.921 |    0.978 |     0.991 |   0.022 | 0.026 |

## Robustness

| Scenario                     | Model                    |    F1 |   Recall |   PR_AUC |   Brier |   ECE |
|:-----------------------------|:-------------------------|------:|---------:|---------:|--------:|------:|
| Clean evidence               | RAG language surrogate   | 0.639 |    0.653 |    0.754 |   0.136 | 0.159 |
| Clean evidence               | Topology-guided language | 0.934 |    0.889 |    0.977 |   0.023 | 0.027 |
| 25% missing logs             | RAG language surrogate   | 0.639 |    0.653 |    0.754 |   0.136 | 0.159 |
| 25% missing logs             | Topology-guided language | 0.902 |    0.833 |    0.967 |   0.027 | 0.028 |
| Topological noise            | RAG language surrogate   | 0.639 |    0.653 |    0.754 |   0.136 | 0.159 |
| Topological noise            | Topology-guided language | 0.941 |    0.889 |    0.977 |   0.023 | 0.037 |
| Indirect prompt injection    | RAG language surrogate   | 0.639 |    0.653 |    0.755 |   0.135 | 0.159 |
| Indirect prompt injection    | Topology-guided language | 0.934 |    0.889 |    0.976 |   0.023 | 0.027 |
| Poisoned contextual evidence | RAG language surrogate   | 0.418 |    0.389 |    0.534 |   0.205 | 0.224 |
| Poisoned contextual evidence | Topology-guided language | 0.868 |    0.778 |    0.958 |   0.033 | 0.023 |
| Combined adversarial stress  | RAG language surrogate   | 0.418 |    0.389 |    0.532 |   0.204 | 0.224 |
| Combined adversarial stress  | Topology-guided language | 0.853 |    0.764 |    0.932 |   0.04  | 0.015 |

## Operational and governance proxies

| Model                    |   Mean triage time (min) |   Median triage time (min) |   Correct benign alert reduction |   Analyst correction rate |   Unsupported-claim proxy |   Evidence citation completeness |   Evidence channels |   High-risk recommendations blocked |
|:-------------------------|-------------------------:|---------------------------:|---------------------------------:|--------------------------:|--------------------------:|---------------------------------:|--------------------:|------------------------------------:|
| Rule-based correlation   |                   19.487 |                     19.416 |                            0.728 |                     0.122 |                     0     |                            0.369 |                 1   |                                   0 |
| Classical telemetry ML   |                   18.528 |                     19.029 |                            0.786 |                     0.064 |                     0.003 |                            0.535 |                 1.7 |                                   4 |
| RAG language surrogate   |                   16.526 |                     17.375 |                            0.722 |                     0.147 |                     0.128 |                            0.764 |                 2.6 |                                  23 |
| Persistent-homology ML   |                   17.61  |                     18.261 |                            0.753 |                     0.083 |                     0.008 |                            0.668 |                 2.1 |                                   2 |
| Topology-guided language |                   14.937 |                     15.787 |                            0.797 |                     0.025 |                     0.039 |                            0.932 |                 4   |                                  21 |

## Reproducibility note

The released language component is a deterministic RAG-compatible surrogate. It supports evidence retrieval, calibrated detection, and constrained incident-report generation without requiring a proprietary API. A deployment LLM can replace the backend while preserving the same evidence, topology, policy, and evaluation interfaces.