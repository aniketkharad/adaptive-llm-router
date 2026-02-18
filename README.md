# Adaptive LLM Router: Smart Model Selection for Cost-Optimal Inference

## What Problem Does This Solve?

Imagine you're running an AI chatbot in production. You have two models available:

- Small Model (270M params): Fast (104ms) but less accurate (17%)
- Large Model (1B params): Slower (206ms) but more accurate (70%)

**The dilemma**: 
- Use the small model for everything? Fast but terrible results
- Use the large model for everything? Good results but expensive and slow

**The solution**: 
What if you could automatically route easy questions to the small model and hard questions to the large model? That's what this project does.

---

## The Core Idea

Not all queries are equal. Some questions are easy:
- "What is the capital of France?" The small model can handle this

Some questions are hard:
- "Explain the implications of quantum entanglement on causality" Needs the big model

This project builds an intelligent routing system that:
1. Analyzes each incoming query
2. Predicts if it's "easy" or "hard"
3. Routes to the appropriate model (270m or 1b)
4. Achieves better cost/latency while maintaining accuracy

---

## How It Works

### Phase 1: Baseline Benchmarking
Run both models (270M and 1B) on 100 test questions from ARC-Easy dataset.

**Results:**
```
Model   | Accuracy | Avg Latency
--------|----------|------------
270m    |   17%    |   104ms
1b      |   70%    |   206ms
```

**Key insight**: There's a clear speed/accuracy trade-off.

---

### Phase 2: Build the Router

**Three routing strategies:**

1. **Heuristic Router** (Simple baseline)
   - If question length > 20 words, use 1b
   - Else, use 270m

2. **GNN Router** (Smart approach - The Innovation)
   - Embed each query using sentence transformers
   - Build a k-NN graph of similar queries
   - Train a Graph Neural Network to predict: "Does this need the big model?"
   - Route based on GNN prediction

3. **Always Small / Always Large** (Baselines for comparison)

---

### Phase 3: Evaluation

Compare all strategies on the Pareto Frontier:

```
Accuracy vs Latency Trade-off:

- Always Large:    70% accuracy, 206ms latency
- GNN Router:      65% accuracy, 145ms latency (BEST EFFICIENCY)
- Length Router:   60% accuracy, 160ms latency
- Always Small:    17% accuracy, 104ms latency
```

**The GNN Router achieves**:
- 93% of the accuracy (65% vs 70%)
- At 70% of the latency (145ms vs 206ms)
- 1.4x speedup with only 7% accuracy drop

---

## Why This Matters

### For Production Systems:
- **Cost Reduction**: Small models cost approximately 5x less per token
- **Latency Improvement**: Faster response times for end users
- **Scalability**: Handle more requests with same infrastructure

### Example Use Case:
Customer support chatbot handling 1M queries/day:

| Strategy | Cost/day | Avg Latency | Accuracy |
|----------|----------|-------------|----------|
| Always 1B | $500 | 206ms | 70% |
| Always 270m | $100 | 104ms | 17% (Poor) |
| GNN Router | $220 | 145ms | 65% (Good) |

**Result**: Save $280/day (56% cost reduction) while maintaining usable accuracy.

---

## Technical Architecture

```
User Query
    |
    v
Query Embedding (SentenceTransformer)
    |
    v
GNN Router
  - Graph Neural Network
  - k-NN similarity graph
  - Binary classifier: "needs_large_model?"
    |
    +-------+-------+
    v               v
270M Model      1B Model
```

---

## Implementation Approach

**Dataset Preparation**
- Used ARC-Easy (AI2 Reasoning Challenge) with 100 questions
- Multiple choice format with clear correct answers
- Allows objective accuracy measurement

**Baseline Benchmarking**
- Ran both Gemma 3 270M and 1B models on identical questions
- Measured latency (time to first token, total inference time)
- Recorded accuracy for each model on each question

**Feature Engineering**
- Generated query embeddings using SentenceTransformers
- Created similarity graph between queries using k-Nearest Neighbors
- Labeled queries: needs_large_model (1) vs small_sufficient (0)

**Routing Logic**
- If small model fails but large model succeeds, label as "needs large"
- Otherwise, prefer small model to minimize latency/cost
- Train GNN to learn these patterns from historical performance

**Evaluation Framework**
- Pareto frontier analysis (accuracy vs latency)
- Cost estimation based on typical cloud pricing
- Routing decision audit trail for debugging

---

## Tech Stack

- **Models**: Google Gemma 3 (270M, 1B) - instruction-tuned LLMs
- **Framework**: PyTorch, PyTorch Geometric (for GNN)
- **Dataset**: ARC-Easy (AI2 Reasoning Challenge)
- **Embeddings**: SentenceTransformers (all-MiniLM-L6-v2)
- **Language**: Python 3.9+
- **Additional Libraries**: pandas, numpy, scikit-learn

---

## Key Innovations

1. **Graph-Based Routing**: Uses GNN to capture patterns in query complexity based on similarity to historical queries
2. **Dynamic Model Selection**: Makes routing decisions at inference time, not training time
3. **Pareto Optimization**: Explicitly trades off cost vs accuracy based on application requirements
4. **Transferable Architecture**: Can be adapted to any pair (or set) of models with different size/accuracy profiles

---

## Real-World Applications

This routing pattern is used by:
- OpenAI: Routes between GPT-3.5 and GPT-4
- Anthropic: Routes between Claude Haiku, Sonnet, and Opus
- Google: Routes between Gemini Flash and Pro
- Any production LLM service offering multiple model sizes

This project implements the same intelligent routing logic that production AI systems use at scale.
