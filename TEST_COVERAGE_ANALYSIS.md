# Test Coverage Analysis and Recommendations

## Executive Summary

This codebase (`labml.ai Annotated Deep Learning Paper Implementations`) currently has **virtually no formal test coverage**. The project contains 204+ Python files implementing deep learning algorithms, but only 1 test file exists (a performance benchmark). This analysis identifies priority areas for test development.

---

## Current State of Testing

### Test Files Found: 1

| File | Type | Purpose |
|------|------|---------|
| `labml_nn/optimizers/performance_test.py` | Benchmark | Compares custom Adam vs PyTorch Adam performance |

### Existing "Test-like" Code

Some modules contain `_test()` functions that run when executed directly:
- `labml_nn/normalization/layer_norm/__init__.py:134` - Simple shape verification
- `labml_nn/normalization/batch_norm/__init__.py:210` - Simple shape verification
- `labml_nn/transformers/positional_encoding.py:64` - Visual plot test

These are **not proper unit tests** - they lack assertions and only verify shapes or produce visualizations.

### What's Missing

- No `pytest` or `unittest` framework configured
- No `tests/` directory
- No CI/CD pipeline (GitHub Actions)
- No code coverage tools
- No `pytest.ini`, `setup.cfg`, or `pyproject.toml` with test config

---

## Priority Recommendations

### Priority 1: Core Mathematical Implementations (HIGH IMPACT)

These modules contain critical mathematical operations that could have subtle bugs. Tests should verify numerical correctness against PyTorch's reference implementations.

#### 1.1 Optimizers (`labml_nn/optimizers/`)

**Files to test:**
- `adam.py` - Adam optimizer
- `amsgrad.py` - AMSGrad variant
- `radam.py` - Rectified Adam
- `ada_belief.py` - AdaBelief optimizer
- `noam.py` - Noam learning rate scheduler

**Recommended tests:**
```python
# Example test structure for optimizers
def test_adam_matches_pytorch():
    """Verify custom Adam produces same results as torch.optim.Adam"""
    # Same model, same gradients, same hyperparameters
    # Assert parameter updates are numerically equivalent

def test_adam_weight_decay_modes():
    """Test decoupled vs coupled weight decay"""

def test_adam_hyperparameter_validation():
    """Test that invalid hyperparameters raise ValueError"""

def test_adam_sparse_gradient_error():
    """Test that sparse gradients raise RuntimeError"""
```

**Why critical:** Optimizer bugs silently degrade training performance and are extremely hard to debug.

#### 1.2 Normalization Layers (`labml_nn/normalization/`)

**Files to test:**
- `batch_norm/__init__.py` - Batch normalization
- `layer_norm/__init__.py` - Layer normalization
- `group_norm/__init__.py` - Group normalization
- `instance_norm/__init__.py` - Instance normalization

**Recommended tests:**
```python
def test_batch_norm_matches_pytorch():
    """Compare against nn.BatchNorm2d"""

def test_batch_norm_training_vs_eval():
    """Verify running stats update in training mode only"""

def test_batch_norm_running_stats():
    """Verify exponential moving average calculation"""

def test_layer_norm_matches_pytorch():
    """Compare against nn.LayerNorm"""

def test_layer_norm_various_shapes():
    """Test [B, C], [L, B, C], [B, C, H, W] input shapes"""
```

**Why critical:** Normalization issues cause training instability and are hard to diagnose.

---

### Priority 2: Transformer Components (HIGH IMPACT)

Transformers are central to modern deep learning. Bugs here affect many downstream implementations.

#### 2.1 Attention Mechanisms (`labml_nn/transformers/`)

**Files to test:**
- `mha.py` - Multi-head attention
- `positional_encoding.py` - Sinusoidal positional encoding
- `feed_forward.py` - Feed-forward networks
- `xl/relative_mha.py` - Relative positional attention

**Recommended tests:**
```python
def test_mha_attention_scores():
    """Verify attention computation: softmax(QK^T / sqrt(d_k))V"""

def test_mha_mask_application():
    """Verify masked positions get -inf before softmax"""

def test_mha_output_shape():
    """Verify output shape matches input shape"""

def test_positional_encoding_values():
    """Verify sin/cos encoding formula implementation"""

def test_positional_encoding_periodicity():
    """Verify encoding patterns follow expected periodicity"""
```

#### 2.2 Transformer Variants

**Files to test:**
- `rope/__init__.py` - Rotary positional embeddings
- `alibi/__init__.py` - ALiBi attention bias
- `flash/__init__.py` - Flash attention
- `glu_variants/__init__.py` - GLU activation variants (SwiGLU, GeGLU)
- `knn/__init__.py` - kNN attention

**Why critical:** Transformer bugs affect all NLP/vision tasks using these implementations.

---

### Priority 3: Diffusion Models (MEDIUM-HIGH IMPACT)

Diffusion models are complex and have many moving parts.

#### 3.1 DDPM/DDIM (`labml_nn/diffusion/`)

**Files to test:**
- `ddpm/__init__.py` - Denoising Diffusion Probabilistic Models
- `stable_diffusion/sampler/ddpm.py` - DDPM sampler
- `stable_diffusion/sampler/ddim.py` - DDIM sampler

**Recommended tests:**
```python
def test_noise_schedule():
    """Verify beta schedule calculation"""

def test_forward_diffusion():
    """Test q(x_t | x_0) sampling"""

def test_reverse_step():
    """Test single denoising step"""

def test_ddim_deterministic():
    """Verify DDIM is deterministic with eta=0"""
```

---

### Priority 4: GAN Components (MEDIUM IMPACT)

**Files to test:**
- `gan/original/__init__.py` - Original GAN loss
- `gan/wasserstein/__init__.py` - Wasserstein loss
- `gan/wasserstein/gradient_penalty/__init__.py` - GP implementation

**Recommended tests:**
```python
def test_wasserstein_critic_loss():
    """Verify W-GAN critic loss calculation"""

def test_gradient_penalty():
    """Verify gradient penalty computation"""
```

---

### Priority 5: Reinforcement Learning (MEDIUM IMPACT)

**Files to test:**
- `rl/ppo/__init__.py` - PPO algorithm
- `rl/dqn/__init__.py` - DQN algorithm

**Recommended tests:**
```python
def test_ppo_clipped_objective():
    """Verify PPO clipping implementation"""

def test_gae_calculation():
    """Verify Generalized Advantage Estimation"""
```

---

### Priority 6: Utility Functions (LOW-MEDIUM IMPACT)

**Files to test:**
- `neox/tokenizer.py` - Tokenizer utilities
- `neox/utils/cache.py` - Caching utilities
- `sampling/*.py` - Sampling utilities (top-k, nucleus, temperature)

**Recommended tests:**
```python
def test_top_k_sampling():
    """Verify only top-k tokens have non-zero probability"""

def test_nucleus_sampling():
    """Verify probability mass cutoff"""
```

---

## Recommended Testing Infrastructure

### 1. Create `tests/` Directory Structure

```
tests/
├── conftest.py              # Shared fixtures
├── test_optimizers/
│   ├── test_adam.py
│   ├── test_amsgrad.py
│   └── test_radam.py
├── test_normalization/
│   ├── test_batch_norm.py
│   └── test_layer_norm.py
├── test_transformers/
│   ├── test_mha.py
│   └── test_positional_encoding.py
├── test_diffusion/
│   └── test_ddpm.py
└── test_utils/
    └── test_sampling.py
```

### 2. Add `pytest.ini`

```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts = -v --tb=short
filterwarnings = ignore::DeprecationWarning
```

### 3. Add Test Dependencies to `requirements.txt`

```
pytest>=7.0.0
pytest-cov>=4.0.0
torch>=1.9.0
numpy>=1.20.0
```

### 4. Add GitHub Actions Workflow

Create `.github/workflows/tests.yml`:

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install pytest pytest-cov
      - name: Run tests
        run: pytest --cov=labml_nn --cov-report=xml
```

---

## Example Test Implementations

### Example 1: Testing Adam Optimizer

```python
# tests/test_optimizers/test_adam.py
import pytest
import torch
import torch.nn as nn
from torch.optim import Adam as TorchAdam
from labml_nn.optimizers.adam import Adam as LabmlAdam

class TestAdam:
    def test_adam_matches_pytorch_basic(self):
        """Custom Adam should produce same updates as PyTorch Adam"""
        torch.manual_seed(42)

        # Create identical models
        model1 = nn.Linear(10, 5)
        model2 = nn.Linear(10, 5)
        model2.load_state_dict(model1.state_dict())

        opt1 = LabmlAdam(model1.parameters(), lr=0.001, betas=(0.9, 0.999))
        opt2 = TorchAdam(model2.parameters(), lr=0.001, betas=(0.9, 0.999))

        x = torch.randn(4, 10)
        target = torch.randn(4, 5)

        # Take 10 optimization steps
        for _ in range(10):
            loss1 = ((model1(x) - target) ** 2).mean()
            loss2 = ((model2(x) - target) ** 2).mean()

            opt1.zero_grad()
            opt2.zero_grad()
            loss1.backward()
            loss2.backward()
            opt1.step()
            opt2.step()

        # Parameters should be nearly identical
        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            assert torch.allclose(p1, p2, rtol=1e-4, atol=1e-6)

    def test_invalid_lr_raises(self):
        """Negative learning rate should raise ValueError"""
        model = nn.Linear(10, 5)
        with pytest.raises(ValueError, match="Invalid learning rate"):
            LabmlAdam(model.parameters(), lr=-0.001)

    def test_invalid_beta_raises(self):
        """Beta outside [0, 1) should raise ValueError"""
        model = nn.Linear(10, 5)
        with pytest.raises(ValueError, match="Invalid beta"):
            LabmlAdam(model.parameters(), betas=(1.5, 0.999))
```

### Example 2: Testing Layer Normalization

```python
# tests/test_normalization/test_layer_norm.py
import pytest
import torch
import torch.nn as nn
from labml_nn.normalization.layer_norm import LayerNorm as LabmlLayerNorm

class TestLayerNorm:
    def test_matches_pytorch_2d(self):
        """Test [batch, features] input"""
        torch.manual_seed(42)
        x = torch.randn(8, 64)

        ln1 = LabmlLayerNorm(64)
        ln2 = nn.LayerNorm(64)

        # Copy parameters
        ln1.gain.data = ln2.weight.data.clone()
        ln1.bias.data = ln2.bias.data.clone()

        y1 = ln1(x)
        y2 = ln2(x)

        assert torch.allclose(y1, y2, rtol=1e-4, atol=1e-6)

    def test_matches_pytorch_3d(self):
        """Test [seq_len, batch, features] input"""
        torch.manual_seed(42)
        x = torch.randn(32, 8, 64)

        ln1 = LabmlLayerNorm(64)
        ln2 = nn.LayerNorm(64)

        ln1.gain.data = ln2.weight.data.clone()
        ln1.bias.data = ln2.bias.data.clone()

        y1 = ln1(x)
        y2 = ln2(x)

        assert torch.allclose(y1, y2, rtol=1e-4, atol=1e-6)

    def test_output_normalized(self):
        """Output should have ~zero mean and ~unit variance"""
        torch.manual_seed(42)
        x = torch.randn(8, 64) * 10 + 5  # Non-zero mean, non-unit var

        ln = LabmlLayerNorm(64, elementwise_affine=False)
        y = ln(x)

        # Check mean ~0 and var ~1 along feature dimension
        assert torch.allclose(y.mean(dim=-1), torch.zeros(8), atol=1e-5)
        assert torch.allclose(y.var(dim=-1), torch.ones(8), atol=1e-4)
```

### Example 3: Testing Multi-Head Attention

```python
# tests/test_transformers/test_mha.py
import pytest
import torch
from labml_nn.transformers.mha import MultiHeadAttention

class TestMultiHeadAttention:
    def test_output_shape(self):
        """Output shape should match input shape"""
        mha = MultiHeadAttention(heads=8, d_model=512)
        x = torch.randn(32, 16, 512)  # [seq_len, batch, d_model]

        out = mha(query=x, key=x, value=x)
        assert out.shape == x.shape

    def test_attention_with_mask(self):
        """Masked positions should not influence output"""
        mha = MultiHeadAttention(heads=4, d_model=64, dropout_prob=0.0)
        mha.eval()

        # Create input where first position is masked
        x = torch.randn(4, 2, 64)  # [seq_len, batch, d_model]

        # Causal mask: position i can only attend to positions <= i
        mask = torch.tril(torch.ones(4, 4, 1))

        out = mha(query=x, key=x, value=x, mask=mask)

        # First position output should only depend on first position
        # (verify by checking attention weights stored in mha.attn)
        assert mha.attn[0, 0, 0, :].sum() == pytest.approx(1.0, rel=1e-4)

    def test_attention_scale(self):
        """Attention should be scaled by sqrt(d_k)"""
        mha = MultiHeadAttention(heads=4, d_model=64)
        expected_scale = 1 / (64 // 4) ** 0.5
        assert mha.scale == pytest.approx(expected_scale)
```

---

## Estimated Coverage After Implementation

| Priority | Modules | Est. Test Files | Est. Test Cases |
|----------|---------|-----------------|-----------------|
| P1: Optimizers | 6 | 6 | 30+ |
| P1: Normalization | 4 | 4 | 20+ |
| P2: Transformers | 10+ | 8 | 40+ |
| P3: Diffusion | 3 | 3 | 15+ |
| P4: GANs | 4 | 3 | 12+ |
| P5: RL | 2 | 2 | 10+ |
| P6: Utils | 5 | 3 | 10+ |
| **Total** | **34+** | **29** | **137+** |

This would bring test coverage from ~0% to an estimated **40-60%** of critical code paths.

---

## Summary

The codebase would benefit significantly from implementing tests in the following order:

1. **Optimizers** - Critical for training correctness
2. **Normalization layers** - Critical for training stability
3. **Transformer attention** - Core to many implementations
4. **Diffusion samplers** - Complex math, easy to make mistakes
5. **GAN losses** - Specific mathematical formulas
6. **RL algorithms** - Complex state management

Starting with Priority 1 items would provide the highest return on investment by catching bugs in the most foundational and widely-used components.
